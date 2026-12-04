#include "models/h3/dit_sampler_internal.h"
#include "models/h3/dit_weights_internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/cuda_raii.h"
#include "core/log.h"
#include "core/math.h"
#include "core/perf.h"
#include "kernels/attn/attn.h"
#include "kernels/attn/chunked.h"
#include "kernels/embed/embed.h"
#include "models/h3/dit_graph.h"
#include "models/common/sampler.h"
#include "plan/cache.h"

#include <algorithm>
#include <format>
#include <functional>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace h3::plan {
void rel_l1_accum_gpu(const float* curr, const float* prev, std::size_t count, double* out_pair, cudaStream_t stream);
void forecast_x0_gpu(const float* prev, const float* prev2, float* out, std::size_t count, float alpha, cudaStream_t stream);
}

namespace h3::model {

int noise_count_for(StepKind kind, int steps) {
  if (steps < 1) throw std::runtime_error("sampler: steps must be at least 1, got " + std::to_string(steps));
  switch (kind) {
    case StepKind::lcm: return steps - 1;
    case StepKind::euler:
    case StepKind::piflow: return 0;
  }
  throw std::runtime_error("sampler: unknown step kind");
}

namespace detail {

StepKind step_kind_of(Sampler sampler) {
  switch (sampler) {
    case Sampler::lcm: return StepKind::lcm;
    case Sampler::euler: return StepKind::euler;
    case Sampler::piflow: return StepKind::piflow;
  }
  throw std::runtime_error("sampler: unknown sampler");
}

int text_rows(const Request& request) { return int(request.text.size() / text_dim); }

bool is_all(const std::vector<float>& values, float value) {
  return std::all_of(values.begin(), values.end(), [&](float v) { return v == value; });
}

void init_text_tables(Model& model, int n_text, cudaStream_t stream) {
  Buffers& b = model.buffers;
  CUDA_CHECK(cudaMemsetAsync(b.positions, 0, std::size_t(n_text) * 3 * sizeof(double), stream));
  embed::build_rope(b.positions, n_text, model.weights.inv_freq, b.text_rope, stream);
  std::vector<std::int32_t> order(std::size_t(heads) * n_text);
  for (int head = 0; head < heads; ++head)
    std::iota(order.begin() + std::size_t(head) * n_text, order.begin() + std::size_t(head + 1) * n_text, 0);
  upload(b.text_order, order, stream);
  upload(b.text_range, std::vector<norm::Range>{{0, n_text, 0}}, stream);
}

void init_render_tables(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  const layout::Layout& layout = request.layout;
  const int steps = int(request.sigmas.size()) - 1;
  Buffers& b = model.buffers;

  upload(b.positions, layout.positions, stream);
  embed::build_rope(b.positions, layout.rows, model.weights.inv_freq, b.rope, stream);
  init_text_tables(model, text_rows(request), stream);

  std::vector<float> t(std::size_t(steps) * b.timesteps, 0.f);
  std::vector<norm::Range> ranges(std::size_t(steps) * b.range_count);
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(request, request.sigmas[step]);
    std::copy(mod.timesteps.begin(), mod.timesteps.end(), t.begin() + std::size_t(step) * b.timesteps);
    std::copy(mod.ranges.begin(), mod.ranges.end(), ranges.begin() + std::size_t(step) * b.range_count);
  }
  upload(b.curve_t, t, stream);
  embed::sample_curve(model.weights.curve_table, b.curve_t, int(t.size()), b.curve, stream);
  upload(b.ranges, ranges, stream);
  CUDA_CHECK(cudaMemsetAsync(b.zeros, 0, hidden * sizeof(float), stream));
  upload(b.ones, std::vector<float>(hidden, 1.f), stream);
  plan::begin(attention, layout, heads, model.plan, b.plan_state, stream);
}

}

int noise_count(Sampler sampler, int steps) { return noise_count_for(detail::step_kind_of(sampler), steps); }

namespace {

float sigma_at(const Request& request, int index) {
  if (index < 0 || std::size_t(index) >= request.sigmas.size())
    throw std::runtime_error("sampler: no sigma " + std::to_string(index) + " (the request has " +
                             std::to_string(request.sigmas.size()) + ")");
  return request.sigmas[index];
}

bool has_request_cfg(const Request& req) {
  return req.cfg_scale > 1.0f && !req.text_uncond.empty() && req.layout_uncond.rows > 0;
}

void run_step(StepKind kind, const Request& request, const Latents& latents, int step, const float* denoised, float* x,
              cudaStream_t stream) {
  switch (kind) {
    case StepKind::lcm: step_lcm(request, latents, step, denoised, x, stream); return;
    case StepKind::euler:
    case StepKind::piflow: step_euler(request, latents, step, denoised, x, stream); return;
  }
}

enum Phase : int { setup, inputs, attention_in, attend, attention_out, mlp, head };

class Slots {
 public:
  template <class T>
  void add(T*& pointer, std::size_t count, Phase first, Phase last) {
    slots_.push_back({count * sizeof(std::conditional_t<std::is_void_v<T>, std::byte, T>), first, last});
    targets_.push_back([&pointer](std::byte* at) { pointer = static_cast<T*>(static_cast<void*>(at)); });
  }
  std::size_t peak() const { return arena::pack_slots(slots_).peak; }
  void place_into(Arena& arena, std::size_t floor) const {
    const Placement placement = arena::pack_slots(slots_);
    arena.resize(std::max(placement.peak, floor));
    for (std::size_t i = 0; i < slots_.size(); ++i) targets_[i](arena.at(placement.offsets[i]));
  }

 private:
  std::vector<Slot> slots_;
  std::vector<std::function<void(std::byte*)>> targets_;
};

std::size_t refiner_stage_bytes(const Model& model, int text) {
  if (!model.refiner_pinned) return 0;
  const std::size_t n1 = round_up(std::size_t(hidden) * sizeof(__nv_bfloat16), std::size_t(256));
  const std::size_t qk = round_up(std::size_t(head_dim) * sizeof(__nv_bfloat16), std::size_t(256));
  std::size_t max_lin = 0, max_mlp_pair = 0;
  for (const RefinerBlock& block : model.weights.refiner) {
    const std::size_t fc1 = round_up(linear::weight_bytes(linear::Format::bf16, block.fc1.rows, block.fc1.cols), std::size_t(256));
    const std::size_t fc2 = round_up(linear::weight_bytes(linear::Format::bf16, block.fc2.rows, block.fc2.cols), std::size_t(256));
    max_mlp_pair = std::max(max_mlp_pair, fc1 + fc2);
    for (const linear::Weight* lw : {&block.qkv, &block.out, &block.fc1, &block.fc2})
      max_lin = std::max(max_lin, linear::weight_bytes(linear::Format::bf16, lw->rows, lw->cols));
  }
  return 2 * n1 + 2 * qk + (text > mlp_rows ? max_mlp_pair : max_lin);
}

int video_segment_rows(const layout::Layout& layout) {
  const auto it = std::find_if(layout.segments.begin(), layout.segments.end(),
                               [](const layout::Segment& s) { return s.kind == layout::Kind::video; });
  return it != layout.segments.end() ? (it->end - it->begin) : 0;
}

std::size_t dwd_capture_bytes(const layout::Layout& layout, bool enabled) {
  if (!enabled) return 0;
  const int v_rows = video_segment_rows(layout);
  if (v_rows <= 0) return 0;
  Bump dm = Bump::measure();
  dm.alloc<__nv_bfloat16>(std::size_t(v_rows) * hidden, 256);
  dm.alloc<float>(curve_dim, 256);
  return dm.bytes();
}

struct TimerEvents {
  gpu::Event begin = gpu::Event::create(0);
  gpu::Event end = gpu::Event::create(0);

  template <class Fn>
  double elapsed_ms(cudaStream_t stream, Fn&& work) const {
    begin.record(stream);
    work();
    end.record(stream);
    end.sync();
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, begin, end));
    return double(ms);
  }
};

struct CfgGraphGuard {
  Model& model;
  bool active = false;
  CfgGraphGuard(Model& m, bool a) noexcept : model(m), active(a) {}
  ~CfgGraphGuard() noexcept {
    if (active && model.graph_cache) model.graph_cache->evict_branch(1);
  }
  CfgGraphGuard(const CfgGraphGuard&) = delete;
  CfgGraphGuard& operator=(const CfgGraphGuard&) = delete;
};

struct CfgState {
  Arena arena;
  plan::Resources plan;
  bool plan_open = false;
  float* denoised = nullptr;
  __nv_bfloat16* text = nullptr;
  __nv_bfloat16* rope = nullptr;
  norm::Range* ranges = nullptr;
  void* plan_state = nullptr;
  int range_count = 0;
  Request req;

  ~CfgState() {
    if (plan_open) plan::close(plan);
  }
};

struct CfgSwapGuard {
  Model& model;
  CfgState& cfg;
  void swap_all() const noexcept {
    Buffers& b = model.buffers;
    std::swap(b.text, cfg.text);
    std::swap(b.rope, cfg.rope);
    std::swap(b.ranges, cfg.ranges);
    std::swap(b.range_count, cfg.range_count);
    std::swap(b.plan_state, cfg.plan_state);
    std::swap(model.plan, cfg.plan);
  }
  CfgSwapGuard(Model& m, CfgState& c) noexcept : model(m), cfg(c) {
    swap_all();
    model.buffers.qkv_cfg_branch = 1;
  }
  ~CfgSwapGuard() noexcept {
    model.buffers.qkv_cfg_branch = 0;
    swap_all();
  }
};

void carve_cfg_arena(Bump& b, CfgState& cfg, std::size_t floats, int text_u, int u_rows, int steps,
                     std::size_t plan_state_bytes) {
  cfg.denoised = b.alloc<float>(floats, 256);
  cfg.text = b.alloc<__nv_bfloat16>(std::size_t(text_u) * hidden, 256);
  cfg.rope = b.alloc<__nv_bfloat16>(std::size_t(u_rows) * 3 * rope_freqs * 4, 256);
  cfg.ranges = b.alloc<norm::Range>(std::size_t(steps) * cfg.range_count, 256);
  cfg.plan_state = b.alloc<std::byte>(plan_state_bytes, 256);
}

std::size_t measure_cfg_arena(const Request& u_req, const plan::Settings& attention, int steps, int text_u,
                              std::size_t floats, int& range_count_out, std::size_t& state_bytes_out) {
  range_count_out = 0;
  for (int step = 0; step < steps; ++step)
    range_count_out = std::max(range_count_out, int(assign_modulation(u_req, u_req.sigmas[step]).ranges.size()));
  state_bytes_out = plan::state_bytes(attention, u_req.layout, heads);
  CfgState probe;
  probe.range_count = range_count_out;
  Bump cm = Bump::measure();
  carve_cfg_arena(cm, probe, floats, text_u, u_req.layout.rows, steps, state_bytes_out);
  return cm.bytes();
}

std::size_t cfg_vram_bytes(const Request& request, const plan::Settings& attention, int steps, std::size_t floats) {
  if (!has_request_cfg(request)) return 0;
  Request u_req = request;
  u_req.layout = request.layout_uncond;
  int range_count = 0;
  std::size_t u_state = 0;
  const std::size_t arena_b =
      measure_cfg_arena(u_req, attention, steps, int(request.text_uncond.size() / text_dim), floats, range_count, u_state);
  const std::size_t u_reblock_stage =
      (attention.variant == plan::Variant::spark && plan::scratch_bytes(attention, u_req.layout, heads) > 0)
          ? std::size_t(heads) * plan::spark_sparse_rows(u_req.layout) * sizeof(std::int32_t)
          : 0;
  return arena_b + u_reblock_stage;
}

void prepare_cfg_state(Model& model, const Request& request, const RenderExtra& extra, const plan::Settings& attention,
                       int steps, int text_u, std::size_t floats, CfgState& cfg, cudaStream_t stream) {
  using detail::upload;
  cfg.req = request;
  cfg.req.layout = *extra.layout_uncond;
  cfg.req.text.assign(extra.text_uncond.begin(), extra.text_uncond.end());
  const layout::Layout& u_layout = cfg.req.layout;

  std::size_t u_plan_state_bytes = 0;
  cfg.arena.resize(measure_cfg_arena(cfg.req, attention, steps, text_u, floats, cfg.range_count, u_plan_state_bytes));
  Bump ca = Bump::over(cfg.arena.at(0), cfg.arena.capacity());
  carve_cfg_arena(ca, cfg, floats, text_u, u_layout.rows, steps, u_plan_state_bytes);

  upload(model.buffers.positions, u_layout.positions, stream);
  embed::build_rope(model.buffers.positions, u_layout.rows, model.weights.inv_freq, cfg.rope, stream);
  std::vector<norm::Range> u_ranges(std::size_t(steps) * cfg.range_count);
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(cfg.req, request.sigmas[step]);
    std::copy(mod.ranges.begin(), mod.ranges.end(), u_ranges.begin() + std::size_t(step) * cfg.range_count);
  }
  upload(cfg.ranges, u_ranges, stream);
  cfg.plan = plan::open(attention);
  cfg.plan_open = true;
  plan::begin(attention, u_layout, heads, cfg.plan, cfg.plan_state, stream);
}

void upload_request_inputs(Model& model, const Request& request, StepKind step_kind, int steps, cudaStream_t stream) {
  using detail::upload;
  Buffers& b = model.buffers;
  const Latents& latents = b.latents;
  const std::size_t video_floats = latents.video_floats, floats = latents.floats;
  auto upload_va = [&](float* dst, const std::vector<float>& v, const std::vector<float>& a) {
    upload(dst, v, stream);
    if (floats > video_floats) upload(dst + video_floats, a, stream);
  };
  upload_va(b.x, request.video, request.audio);
  upload_va(latents.noise, request.noise_video, request.noise_audio);
  upload_va(latents.clean, request.clean_video, request.clean_audio);
  if (latents.mask != nullptr) {
    upload_va(latents.mask,
              request.mask_video.empty() ? std::vector<float>(video_floats, 1.f) : request.mask_video,
              request.mask_audio.empty() ? std::vector<float>(floats - video_floats, 1.f) : request.mask_audio);
  }
  const int needed_noises = noise_count_for(step_kind, steps);
  for (int i = 0; i < needed_noises && std::size_t(i) < request.step_noise_video.size(); ++i) {
    const std::vector<float> empty_a;
    upload_va(latents.step_noise + std::size_t(i) * floats, request.step_noise_video[i],
              std::size_t(i) < request.step_noise_audio.size() ? request.step_noise_audio[i] : empty_a);
  }
  upload(b.text_states, request.text, stream);
  upload(b.cond_video, request.cond_video, stream);
  upload(b.cond_audio, request.cond_audio, stream);
}

struct StepCacheRunner {
  bool use_tea = false, use_taylor = false, active = false, cache_audio = false;
  float* prev_dev = nullptr;
  float* prev2_dev = nullptr;
  double* sums_dev = nullptr;
  double h_sums[4] = {};
  std::size_t video_floats = 0, audio_floats = 0, active_floats = 0;
  bool have_prev = false, have_prev2 = false, have_metric = false, pending_metric = false;
  int consec_skips = 0;
  float last_rel_l1 = std::numeric_limits<float>::infinity();
  float last_audio_rel_l1 = 0.f;

  void init(const Model& model, const Request& request, const plan::Settings& attention) {
    use_tea = attention.step_cache == plan::StepCache::tea;
    use_taylor = attention.step_cache == plan::StepCache::taylor;
    active = use_tea || use_taylor;
    if (!active) return;

    video_floats = model.buffers.latents.video_floats;
    const std::size_t total_floats = model.buffers.latents.floats;
    audio_floats = total_floats - video_floats;
    prev_dev = model.plan.step_cache.prev_denoised;
    prev2_dev = use_taylor ? model.plan.step_cache.prev2_denoised : nullptr;
    if (!prev_dev || model.plan.step_cache.video_floats != video_floats)
      throw std::runtime_error("sampler: step_cache device buffer was not prepared");
    if (use_taylor && !prev2_dev)
      throw std::runtime_error("sampler: taylor prev2 device buffer was not prepared");

    sums_dev = reinterpret_cast<double*>(prev_dev + round_up(total_floats, std::size_t(2)));
    const bool audio_forced = !request.mask_audio.empty() && detail::is_all(request.mask_audio, 0.f);
    cache_audio = !audio_forced && audio_floats > 0;
    active_floats = cache_audio ? total_floats : video_floats;
  }

  bool should_skip(const plan::Settings& attention, int step, int steps) const {
    return active && plan::should_skip_step(attention, step, steps, last_rel_l1, have_metric, have_prev2,
                                            consec_skips, last_audio_rel_l1, cache_audio);
  }

  void run_cached_step(const plan::Settings& attention, StepKind step_kind, const Request& request, Buffers& b,
                       int step, cudaStream_t stream) {
    if (use_tea) {
      CUDA_CHECK(cudaMemcpyAsync(b.denoised, prev_dev, active_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    } else {
      plan::forecast_x0_gpu(prev_dev, prev2_dev, b.denoised, active_floats, attention.taylor_alpha, stream);
    }
    mask_output(b.latents, b.denoised, stream);
    run_step(step_kind, request, b.latents, step, b.denoised, b.x, stream);
    ++consec_skips;
  }

  void snapshot(const Buffers& b, cudaStream_t stream) {
    if (!active) return;
    if (have_prev) {
      plan::rel_l1_accum_gpu(b.denoised, prev_dev, video_floats, sums_dev, stream);
      if (cache_audio)
        plan::rel_l1_accum_gpu(b.denoised + video_floats, prev_dev + video_floats, audio_floats, sums_dev + 2, stream);
      CUDA_CHECK(cudaMemcpyAsync(h_sums, sums_dev, (cache_audio ? 4 : 2) * sizeof(double), cudaMemcpyDeviceToHost, stream));
      pending_metric = true;
      if (use_taylor) {
        std::swap(prev_dev, prev2_dev);
        have_prev2 = true;
      }
    } else {
      have_prev = true;
    }
    CUDA_CHECK(cudaMemcpyAsync(prev_dev, b.denoised, active_floats * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }

  void finish_snapshot() {
    if (!pending_metric) return;
    last_rel_l1 = float(h_sums[0] / (h_sums[1] + 1e-8));
    if (cache_audio) last_audio_rel_l1 = float(h_sums[2] / (h_sums[3] + 1e-8));
    have_metric = true;
    pending_metric = false;
  }

  void log_step(const plan::Settings& attention, int step, int steps, bool skip, double ms) const {
    if (!active) return;
    if (skip) {
      log("step_cache",
          use_tea ? std::format("step={}/{} mode=tea action=skip rel_l1={:.4f} thresh={:.4f} ms={:.2f}",
                                step, steps, last_rel_l1, attention.tea_threshold, ms)
                  : std::format("step={}/{} mode=taylor action=forecast alpha={:.3f} ms={:.2f}",
                                step, steps, attention.taylor_alpha, ms));
    } else if (have_metric && step + 1 < steps) {
      log("step_cache",
          std::format("step={}/{} mode={} action=compute v_l1={:.4f} a_l1={:.4f} thresh={:.4f} ms={:.1f}",
                      step, steps, use_tea ? "tea" : "taylor", last_rel_l1, last_audio_rel_l1,
                      attention.tea_threshold, ms));
    }
  }
};

void run_dwd_head(Model& model, const Request& request, const RenderExtra& extra, const DwdCapture& capture,
                  CfgState& cfg, Result& result, cudaStream_t stream) {
  if (model.graph_cache) model.graph_cache->clear();
  cfg.arena.release();
  model.arena.release();
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const bool tight_dwd =
      (model.vram_budget > 0 && model.vram_budget <= (std::size_t(12) << 30)) || (free_b < (std::size_t(4) << 30));
  if (tight_dwd) {
    bool parked = false;
    if (model.heap.used() > 0 && !model.heap.is_parked()) { model.heap.park(stream); parked = true; }
    if (model.branch_heap.used() > 0 && !model.branch_heap.is_parked()) { model.branch_heap.park(stream); parked = true; }
    if (parked) perf::state().record_heap_park("dwd_vram");
  }
  std::unique_ptr<SolH3DWDHead> owned_head;
  const SolH3DWDHead* head = extra.dwd_head;
  if (!head) {
    owned_head = SolH3DWDHead::open(extra.dwd_adapter, stream);
    head = owned_head.get();
  }
  DwdOutput dwd = head->decode(capture.video_h, capture.t_emb, request.video_t, request.video_h, request.video_w,
                               model.arena, stream);
  if (extra.dwd_out) {
    *extra.dwd_out = std::move(dwd);
  } else {
    result.dwd_frames = std::move(dwd.frames);
    result.dwd_frame_count = dwd.frame_count;
    result.dwd_width = dwd.width;
    result.dwd_height = dwd.height;
  }
}

struct PreparedLayout {
  std::size_t ref_stage_bytes = 0, floats = 0;
  int steps = 0;
  bool has_mask = false;
};

PreparedLayout size_dit_buffers(Model& model, const Request& request, const plan::Settings& attention, Slots& slots) {
  const layout::Layout& layout = request.layout;
  const bool req_cfg = has_request_cfg(request);
  const int rows = req_cfg ? std::max(layout.rows, request.layout_uncond.rows) : layout.rows;
  const int text = req_cfg ? std::max(detail::text_rows(request), int(request.text_uncond.size() / text_dim))
                           : detail::text_rows(request);
  const int steps = int(request.sigmas.size()) - 1;
  const std::size_t video_floats = request.video.size(), floats = video_floats + request.audio.size();
  if (request.video_h % 2 || request.video_w % 2)
    throw std::runtime_error("request: the video latent's h and w must be even");

  int timesteps = 0, range_count = 0;
  for (int step = 0; step < steps; ++step) {
    const Modulation mod = assign_modulation(request, request.sigmas[step]);
    timesteps = std::max(timesteps, int(mod.timesteps.size()));
    range_count = std::max(range_count, int(mod.ranges.size()));
  }
  int step_ranges_cap = range_count;
  if (req_cfg) {
    Request u_req = request;
    u_req.layout = request.layout_uncond;
    for (int step = 0; step < steps; ++step)
      step_ranges_cap = std::max(step_ranges_cap, int(assign_modulation(u_req, request.sigmas[step]).ranges.size()));
  }

  const int ref_rows = std::max(0, req_cfg
                                       ? std::max(layout.ref_video_end - layout.ref_video_begin,
                                                  request.layout_uncond.ref_video_end - request.layout_uncond.ref_video_begin)
                                       : layout.ref_video_end - layout.ref_video_begin);
  const detail::DitScratchBytes sc =
      detail::measure_dit_scratch(model, rows, text, ref_rows, attention, layout,
                                  req_cfg ? &request.layout_uncond : nullptr);

  const int inner = heads * head_dim;
  Buffers& b = model.buffers;
  b = {};
  b.timesteps = timesteps;
  b.range_count = range_count;
  b.step_ranges_cap = step_ranges_cap;
  b.swiglu_chunk = sc.swiglu_chunk;
  b.qkv_chunk = sc.qkv_chunk;
  b.attn_scratch_bytes = sc.attn_scratch;
  b.out_scratch_bytes = sc.out_scratch;
  b.mlp_scratch_bytes = sc.mlp_scratch;
  b.attn_ws_bytes = sc.attn_ws;
  b.latents.video_floats = video_floats;
  b.latents.floats = floats;
  b.qkv_cfg_branch = 0;
  b.qkv_stats_valid.fill(false);

  const bool has_mask = !request.mask_audio.empty() || !request.mask_video.empty();
  slots.add(b.latents.noise, floats, setup, head);
  slots.add(b.latents.clean, floats, setup, head);
  slots.add(b.latents.mask, has_mask ? floats : 0, setup, head);
  slots.add(b.latents.step_noise, std::size_t(noise_count(request.sampler, steps)) * floats, setup, head);
  slots.add(b.text_states, std::size_t(text) * text_dim, setup, inputs);
  slots.add(b.cond_video, request.cond_video.size(), setup, head);
  slots.add(b.cond_audio, request.cond_audio.size(), setup, head);
  slots.add(b.positions, std::size_t(rows) * 3, setup, setup);
  slots.add(b.curve_t, std::size_t(steps) * timesteps, setup, setup);
  slots.add(b.x, floats, setup, head);
  slots.add(b.x_in, floats, setup, head);
  slots.add(b.denoised, floats, setup, head);
  slots.add(b.text, std::size_t(text) * hidden, setup, head);
  slots.add(b.rope, std::size_t(rows) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.curve, std::size_t(steps) * timesteps * curve_dim, setup, head);
  slots.add(b.ranges, std::size_t(steps) * range_count, setup, head);
  slots.add(b.step_curve, std::size_t(timesteps) * curve_dim, setup, head);
  slots.add(b.step_ranges, std::size_t(step_ranges_cap), setup, head);
  slots.add(b.plan_state, plan::state_bytes(attention, layout, heads), setup, head);
  slots.add(b.text_rope, std::size_t(text) * 3 * rope_freqs * 4, setup, head);
  slots.add(b.text_order, std::size_t(heads) * text, setup, head);
  slots.add(b.text_range, 1, setup, head);
  slots.add(b.zeros, hidden, setup, head);
  slots.add(b.ones, hidden, setup, head);
  if (b.qkv_chunk > 0) {
    slots.add(b.qkv_stats, std::size_t(block_count * 2) * attn::chunked::stats_floats_per_slot(heads), setup, head);
    slots.add(b.qkv_v_peak_next, std::size_t(heads) * attn::head_dim, attention_in, attend);
  }

  model.plan.step_cache = {};
  if (attention.step_cache == plan::StepCache::tea || attention.step_cache == plan::StepCache::taylor) {
    slots.add(model.plan.step_cache.prev_denoised, round_up(floats, std::size_t(2)) + 8, setup, head);
    if (attention.step_cache == plan::StepCache::taylor)
      slots.add(model.plan.step_cache.prev2_denoised, floats, setup, head);
    model.plan.step_cache.video_floats = video_floats;
  }

  slots.add(b.h, std::size_t(rows) * hidden, inputs, head);
  slots.add(b.video_rows, std::size_t(video_floats), inputs, inputs);
  slots.add(b.audio_rows, request.audio.size(), inputs, inputs);
  slots.add(b.adaln, std::size_t(timesteps) * modalities * 6 * hidden, attention_in, mlp);
  const std::size_t plan_scratch_n = req_cfg
      ? std::max(plan::scratch_bytes(attention, layout, heads), plan::scratch_bytes(attention, request.layout_uncond, heads))
      : plan::scratch_bytes(attention, layout, heads);
  slots.add(b.plan_scratch, plan_scratch_n, attention_in, attend);
  slots.add(b.attn, std::size_t(rows) * inner, attend, attention_out);
  slots.add(b.y, std::size_t(sc.needs_full_y ? rows : text) * hidden, attention_out, mlp);
  slots.add(b.attn_scratch, b.attn_scratch_bytes, inputs, attend);
  slots.add(b.out_scratch, b.out_scratch_bytes, attention_out, attention_out);
  slots.add(b.mlp_scratch, b.mlp_scratch_bytes, mlp, mlp);
  slots.add(b.ref_branch_scratch, model.ref_lora ? model.ref_lora->scratch_bytes(ref_rows) : 0, attention_in, mlp);
  slots.add(b.head_adaln, std::size_t(timesteps) * 2 * hidden, head, head);
  slots.add(b.head_rows, std::max(std::size_t(video_floats), request.audio.size()), head, head);
  return {refiner_stage_bytes(model, text), floats, steps, has_mask};
}

void allocate_dit_heap(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
                       const PreparedLayout& pl, Slots& slots, cudaStream_t stream) {
  Buffers& b = model.buffers;
  const std::size_t dit_peak = slots.peak() + round_up(pl.ref_stage_bytes, std::size_t(256));
  const std::size_t extra_vram =
      cfg_vram_bytes(request, attention, pl.steps, pl.floats) + dwd_capture_bytes(request.layout, !request.dwd_adapter.empty());
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
  const std::size_t hw_budget_bytes = free_vram + model.arena.capacity() + model.heap.mapped();
  constexpr std::size_t ctx_overhead = std::size_t(450) << 20;
  const std::size_t fixed_vram = ctx_overhead + model.branch_heap.mapped();
  const std::size_t cap = model.vram_budget > fixed_vram ? model.vram_budget - fixed_vram : 0;
#ifdef _WIN32
  constexpr std::size_t k_wddm_auto_headroom = std::size_t(2304) << 20;
  const std::size_t auto_hw_budget = hw_budget_bytes > k_wddm_auto_headroom ? hw_budget_bytes - k_wddm_auto_headroom : 0;
  const std::size_t raw_budget_bytes = model.vram_budget > 0 ? std::min(hw_budget_bytes, cap) : auto_hw_budget;
#else
  const std::size_t raw_budget_bytes = model.vram_budget > 0 ? std::min(hw_budget_bytes, cap) : hw_budget_bytes;
#endif
  const std::size_t budget_bytes = raw_budget_bytes > extra_vram ? raw_budget_bytes - extra_vram : 0;
  constexpr std::size_t safety_bytes = std::size_t(512) << 20;
  const std::size_t heap_used = model.heap.used();
  const auto* tail = detail::tail_backing_of(model);
  const bool has_unpinned_tail = (tail != nullptr && tail->tail_start_block < block_count);

  auto commit_resident = [&](std::size_t keep_bytes, std::size_t floor_bytes) {
    const std::size_t need_arena = std::max(slots.peak(), floor_bytes);
    const bool residency_changed =
        (keep_bytes == heap_used) ? (model.heap.mapped() < heap_used) : (model.heap.mapped() != keep_bytes);
    if (model.graph_cache && (residency_changed || model.arena.capacity() != need_arena)) {
      model.graph_cache->clear();
    }
    if (residency_changed) {
      model.arena.release();
      model.heap.set_resident(keep_bytes, stream);
      gpu::sync_setup(stream);
    }
    model.heap.pin_host_tail(keep_bytes);
    slots.place_into(model.arena, floor_bytes);
  };
  const bool fits_with_stage = heap_used == 0 || heap_used + std::max(dit_peak, stage_bytes) + safety_bytes <= budget_bytes;
  if (!has_unpinned_tail && (fits_with_stage || heap_used + dit_peak + safety_bytes <= budget_bytes)) {
    model.resident_blocks = block_count;
    model.stream_pieces = {};
    if (pl.ref_stage_bytes > 0) {
      const std::size_t slot_b = round_up(pl.ref_stage_bytes, std::size_t(512)) / 2;
      slots.add(b.stream_ring, 2 * slot_b, setup, head);
      model.stream_pieces.slot_bytes = slot_b;
    }
    commit_resident(heap_used, fits_with_stage ? stage_bytes : 0);
  } else {
    const Weights& w = model.weights;
    std::size_t max_block = 0;
    for (int i = 0; i < block_count; ++i) max_block = std::max(max_block, w.block_bytes[i]);
    const std::size_t slot_bytes = std::max(round_up(max_block, std::size_t(256)), round_up(pl.ref_stage_bytes, std::size_t(512)) / 2);
    const std::size_t ring_bytes = 2 * slot_bytes;
    slots.add(b.stream_ring, ring_bytes, setup, head);
    const std::size_t arena_bytes = slots.peak();

    int resident = 0;
    const int r_top = has_unpinned_tail ? tail->tail_start_block : (block_count - 1);
    for (int r = r_top; r >= 0; --r) {
      const std::size_t keep = r > 0 ? w.block_offset[r] : w.non_block_bytes;
      if (keep + arena_bytes + safety_bytes <= budget_bytes) { resident = r; break; }
    }
    const std::size_t keep_bytes = resident > 0 ? w.block_offset[resident] : w.non_block_bytes;
    if (keep_bytes + arena_bytes + safety_bytes > budget_bytes) {
      log("dit_stream",
          std::format("warning: tight VRAM even at resident=0 (keep_mib={:.1f} arena_mib={:.1f} safety_mib={:.1f} budget_mib={:.1f})",
                      double(keep_bytes) / (1024.0 * 1024.0), double(arena_bytes) / (1024.0 * 1024.0),
                      double(safety_bytes) / (1024.0 * 1024.0), double(budget_bytes) / (1024.0 * 1024.0)));
    }
    model.resident_blocks = resident;
    commit_resident(keep_bytes, 0);

    model.stream_pieces.slot_bytes = slot_bytes;
    model.stream_pieces.copies.clear();
    model.stream_pieces.copies.reserve(block_count - resident);
    for (int blk = resident; blk < block_count; ++blk) {
      if (has_unpinned_tail && blk >= tail->tail_start_block) {
        model.stream_pieces.copies.push_back(tail->block_copies[blk]);
      } else {
        model.stream_pieces.copies.push_back({Copy{.host = model.heap.host_at(w.block_offset[blk]), .offset = 0, .bytes = w.block_bytes[blk]}});
      }
    }
    model.stream_pieces.staged = has_unpinned_tail;
    log("dit_stream",
        std::format("resident={}/{} streamed={} staged={} ring_mib={:.1f} arena_mib={:.1f} heap_mib={:.1f}",
                    resident, block_count, block_count - resident, has_unpinned_tail ? "yes" : "no",
                    double(ring_bytes) / (1024.0 * 1024.0), double(model.arena.capacity()) / (1024.0 * 1024.0),
                    double(model.heap.mapped()) / (1024.0 * 1024.0)));
  }
  if (!pl.has_mask) b.latents.mask = nullptr;
}

void init_sampler_state(Model& model, const Request& request, const RenderExtra& extra, const plan::Settings& attention,
                        StepKind step_kind, bool has_cfg, int text_u, bool has_dwd, CfgState& cfg, cudaStream_t stream) {
  const int steps = int(request.sigmas.size()) - 1;
  const bool cfg_unsized = has_cfg && (!has_request_cfg(request) ||
                                       request.layout_uncond.rows != extra.layout_uncond->rows ||
                                       int(request.text_uncond.size() / text_dim) != text_u);
  bool dwd_unsized = false;
  if (has_dwd && request.dwd_adapter.empty()) {
    const std::size_t need_dwd = dwd_capture_bytes(request.layout, true);
    std::size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    dwd_unsized = free_b < need_dwd + (std::size_t(256) << 20);
  }
  if (cfg_unsized || dwd_unsized) {
    Request sized = request;
    if (has_cfg) {
      sized.cfg_scale = extra.cfg_scale;
      sized.layout_uncond = *extra.layout_uncond;
      sized.text_uncond.assign(extra.text_uncond.begin(), extra.text_uncond.end());
    }
    if (has_dwd && sized.dwd_adapter.empty())
      sized.dwd_adapter = extra.dwd_adapter.empty() ? std::filesystem::path("dwd") : extra.dwd_adapter;
    prepare(model, sized, attention, 0, stream);
  }

  model.buffers.qkv_stats_valid.fill(false);
  model.buffers.qkv_cfg_branch = 0;
  upload_request_inputs(model, request, step_kind, steps, stream);
  detail::init_render_tables(model, request, attention, stream);
  if (has_cfg) prepare_cfg_state(model, request, extra, attention, steps, text_u, model.buffers.latents.floats, cfg, stream);
}

void run_denoise_loop(Model& model, const Request& request, const RenderExtra& extra, const plan::Settings& attention,
                      StepKind step_kind, bool has_cfg, bool has_dwd, CfgState& cfg, Arena& dwd_cap_arena,
                      DwdCapture& dwd_capture, Result& result, const TimerEvents& timer, cudaStream_t stream) {
  Buffers& b = model.buffers;
  const int steps = int(request.sigmas.size()) - 1;
  const int dwd_video_rows = video_segment_rows(request.layout);
  const std::size_t floats = b.latents.floats;

  StepCacheRunner cache;
  cache.init(model, request, attention);

  auto run_one_step = [&](int step, bool skip) {
    if (skip) {
      cache.run_cached_step(attention, step_kind, request, b, step, stream);
      return;
    }
    mask_input(request, b.latents, step, b.x, b.x_in, stream);
    const DwdCapture* cap_ptr = nullptr;
    if (has_dwd && step == steps - 1 && dwd_video_rows > 0) {
      dwd_cap_arena.resize(dwd_capture_bytes(request.layout, true));
      Bump da = Bump::over(dwd_cap_arena.at(0), dwd_cap_arena.capacity());
      dwd_capture.video_h = da.alloc<__nv_bfloat16>(std::size_t(dwd_video_rows) * hidden, 256);
      dwd_capture.t_emb = da.alloc<float>(curve_dim, 256);
      cap_ptr = &dwd_capture;
    }
    evaluate_with_capture(model, request, step, attention, b.x_in, b.denoised, cap_ptr, stream);
    if (has_cfg) {
      {
        CfgSwapGuard guard(model, cfg);
        evaluate(model, cfg.req, step, attention, b.x_in, cfg.denoised, stream);
      }
      steps::cfg_combine(b.denoised, cfg.denoised, extra.cfg_scale, floats, stream);
    }
    mask_output(b.latents, b.denoised, stream);
    if (step + 1 < steps) cache.snapshot(b, stream);
    run_step(step_kind, request, b.latents, step, b.denoised, b.x, stream);
    cache.consec_skips = 0;
  };

  const bool defer_sync = attention.cuda_graph != plan::CudaGraph::off && steps > 1 && !cache.active &&
                          !(model.progress && model.progress->on_step_x0);
  if (defer_sync) {
    std::vector<gpu::Event> marks;
    marks.reserve(std::size_t(steps + 1));
    for (int i = 0; i <= steps; ++i) marks.push_back(gpu::Event::create(0));
    marks[0].record(stream);
    for (int step = 0; step < steps; ++step) {
      perf::Range nvtx_step("dit_step");
      run_one_step(step, false);
      marks[std::size_t(step + 1)].record(stream);
    }
    marks[std::size_t(steps)].sync();
    result.step_ms.reserve(std::size_t(steps));
    for (int step = 0; step < steps; ++step) {
      float ms = 0.f;
      CUDA_CHECK(cudaEventElapsedTime(&ms, marks[std::size_t(step)], marks[std::size_t(step + 1)]));
      result.step_ms.push_back(double(ms));
    }
    return;
  }

  for (int step = 0; step < steps; ++step) {
    perf::Range nvtx_step("dit_step");
    const bool skip = cache.should_skip(attention, step, steps);
    result.step_ms.push_back(timer.elapsed_ms(stream, [&] { run_one_step(step, skip); }));
    cache.finish_snapshot();
    if (model.progress && model.progress->on_step_x0) {
      model.progress->on_step_x0(model.progress->ctx, step, steps, b.denoised, true,
                                 request.video_t, request.video_h, request.video_w, result.step_ms.back(), stream);
    }
    cache.log_step(attention, step, steps, skip, result.step_ms.back());
  }
}

}

void mask_input(const Request& request, const Latents& latents, int step, const float* x, float* x_in,
                cudaStream_t stream) {
  float audio_factor = 1.f;
  if (latents.mask != nullptr) {
    const float sigma = sigma_at(request, step);
    if (request.audio_scale != 1.f) {
      const float sigma_v = std::max(sigma, 1e-6f);
      audio_factor = (sigma_v / shift_sigma(sigma_v, request.shift_video, request.shift_audio)) / request.audio_scale;
    }
  }
  steps::mask_input(x, latents.noise, latents.clean, latents.mask, x_in, latents.video_floats, latents.floats,
                    request.visual_aug, audio_factor, stream);
}

void mask_output(const Latents& latents, float* denoised, cudaStream_t stream) {
  steps::mask_output(latents.clean, latents.mask, denoised, latents.floats, stream);
}

void step_lcm(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
              cudaStream_t stream) {
  const float sigma_next = sigma_at(request, step + 1);
  if (sigma_next <= 0.f) {
    steps::lcm(denoised, nullptr, x, latents.floats, sigma_next, stream);
    return;
  }
  if (step < 0 || std::size_t(step) >= request.step_noise_video.size())
    throw std::runtime_error("step_lcm: step " + std::to_string(step) + " has no step noise (the request has " +
                             std::to_string(request.step_noise_video.size()) + ")");
  steps::lcm(denoised, latents.step_noise + std::size_t(step) * latents.floats, x, latents.floats, sigma_next, stream);
}

void step_euler(const Request& request, const Latents& latents, int step, const float* denoised, float* x,
                cudaStream_t stream) {
  const float sigma = sigma_at(request, step);
  const float sigma_next = sigma_at(request, step + 1);
  steps::euler(denoised, x, latents.floats, sigma, sigma_next, stream);
}

void prepare(Model& model, const Request& request, const plan::Settings& attention, std::size_t stage_bytes,
             cudaStream_t stream) {
  Slots slots;
  const PreparedLayout pl = size_dit_buffers(model, request, attention, slots);
  allocate_dit_heap(model, request, attention, stage_bytes, pl, slots, stream);
}

Result render(Model& model, const Request& request, const plan::Settings& attention, cudaStream_t stream) {
  RenderExtra extra;
  if (has_request_cfg(request)) {
    extra.text_uncond = request.text_uncond;
    extra.layout_uncond = &request.layout_uncond;
    extra.cfg_scale = request.cfg_scale;
  }
  if (!request.dwd_adapter.empty()) extra.dwd_adapter = request.dwd_adapter;
  return render_ext(model, request, attention, extra, stream);
}

Result render_ext(Model& model, const Request& request, const plan::Settings& attention, const RenderExtra& extra,
                  cudaStream_t stream) {
  const int text = detail::text_rows(request);
  const StepKind step_kind = extra.step_override.value_or(detail::step_kind_of(request.sampler));
  const bool has_cfg =
      extra.cfg_scale > 1.0f && !extra.text_uncond.empty() && extra.layout_uncond != nullptr && extra.layout_uncond->rows > 0;
  const int text_u = has_cfg ? int(extra.text_uncond.size() / text_dim) : 0;
  const bool has_dwd = extra.dwd_head != nullptr || !extra.dwd_adapter.empty();

  CfgState cfg;
  CfgGraphGuard cfg_graph_guard{model, has_cfg};
  init_sampler_state(model, request, extra, attention, step_kind, has_cfg, text_u, has_dwd, cfg, stream);

  Buffers& b = model.buffers;
  const std::size_t video_floats = b.latents.video_floats, floats = b.latents.floats;
  Result result;
  TimerEvents timer;
  result.refiner_ms = timer.elapsed_ms(stream, [&] {
    run_refiner(model, b.text_states, text, b.text, stream);
    if (has_cfg) {
      if (text_u != text) detail::init_text_tables(model, text_u, stream);
      CUDA_CHECK(cudaMemcpyAsync(b.text_states, extra.text_uncond.data(),
                                 extra.text_uncond.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
      run_refiner(model, b.text_states, text_u, cfg.text, stream);
    }
  });

  Arena dwd_cap_arena;
  DwdCapture dwd_capture{};
  run_denoise_loop(model, request, extra, attention, step_kind, has_cfg, has_dwd, cfg, dwd_cap_arena, dwd_capture,
                   result, timer, stream);

  result.video.resize(video_floats);
  result.audio.resize(floats - video_floats);
  {
    gpu::StreamSyncGuard d2h_guard{stream};
    CUDA_CHECK(cudaMemcpyAsync(result.video.data(), b.x, video_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
    if (!result.audio.empty())
      CUDA_CHECK(cudaMemcpyAsync(result.audio.data(), b.x + video_floats, result.audio.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    plan::sync(model.plan);
    if (model.ref_lora) model.ref_lora->sync();
    gpu::sync_download(stream);
    d2h_guard.dismiss();
  }

  if (has_dwd && dwd_capture.video_h != nullptr)
    run_dwd_head(model, request, extra, dwd_capture, cfg, result, stream);
  return result;
}

}
