#include "engine/engine_internal.h"

#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "engine/banner.h"
#include "engine/media.h"
#include "engine/pack.h"
#include "engine/request.h"
#include "engine/stages.h"
#include "kernels/linear/calibrate_int4.h"
#include "models/h3/dit_graph.h"
#include "models/common/hessian.h"
#include "models/h3/dit_sampler.h"
#include "models/h3/video_vae.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <format>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::engine::detail {

namespace fs = std::filesystem;

const char* quant_label(const gpu::Precision& p) {
  switch (p.weights) {
    case linear::Format::int4: return p.linear == linear::Path::w4a8 ? "W4A8" : "W4A4";
    case linear::Format::int8: return "W8A8";
    case linear::Format::bf16: return "BF16";
    case linear::Format::nvfp4: return p.linear == linear::Path::w4a8 ? "NVFP4A8" : "NVFP4";
  }
  return "W4A4";
}

namespace {

using Clock = std::chrono::steady_clock;

double since_ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

std::size_t effective_budget_bytes(const h3_engine& e) {
  std::size_t free_b = 0, total_b = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  const std::size_t hw = free_b + e.model.arena.capacity() + e.model.heap.mapped() + e.model.branch_heap.mapped();
  constexpr std::size_t ctx_overhead = std::size_t(450) << 20;
  if (e.options.vram_budget == 0) {
#ifdef _WIN32
    constexpr std::size_t k_wddm_headroom = std::size_t(2304) << 20;
    return hw > k_wddm_headroom ? hw - k_wddm_headroom : 0;
#else
    return hw;
#endif
  }
  return std::min(hw, e.options.vram_budget > ctx_overhead ? e.options.vram_budget - ctx_overhead : 0);
}

void park_heaps(h3_engine& e, const char* reason = nullptr) {
  e.model.arena.release();
  bool parked = false;
  if (e.model.heap.used() > 0 && !e.model.heap.is_parked()) { e.model.heap.park(e.stream); parked = true; }
  if (e.model.branch_heap.used() > 0 && !e.model.branch_heap.is_parked()) { e.model.branch_heap.park(e.stream); parked = true; }
  if (parked && reason) perf::state().record_heap_park(reason);
}

void unload_dit(h3_engine& e, const char* reason = nullptr) {
  if (e.stream) CUDA_CHECK(cudaStreamSynchronize(e.stream));
  const bool had_dit = e.model.heap.used() > 0 || e.model.branch_heap.used() > 0 ||
                       e.model.refiner_pinned != nullptr || e.model.stream_pieces.backing != nullptr;
  if (e.model.graph_cache) e.model.graph_cache->clear();
  e.model.arena.release();
  e.model.heap.reset();
  e.model.branch_heap.reset();
  e.model.refiner_pinned.reset();
  e.model.ref_lora.reset();
  e.model.stream_pieces = {};
  e.stack = {};
  if (had_dit && reason) {
    perf::state().record_heap_park(reason);
    log("lifecycle", std::string("unloaded DiT weights (") + reason + ")");
  }
}

void ensure_vram(h3_engine& e, std::size_t need_bytes, std::size_t headroom_bytes, const char* reason = "ensure_vram") {
  const std::size_t budget = effective_budget_bytes(e);
  const std::size_t mapped = e.model.heap.mapped() + e.model.branch_heap.mapped();
  if (mapped + need_bytes + headroom_bytes <= budget) {
    if (e.model.arena.capacity() > need_bytes) e.model.arena.release();
    return;
  }
  e.model.arena.release();
  const std::size_t keep_budget_bytes = budget > need_bytes + headroom_bytes ? budget - need_bytes - headroom_bytes : 0;
  bool evicted = false;
  if (e.model.branch_heap.mapped() > 0 && mapped > keep_budget_bytes && !e.model.branch_heap.is_parked()) {
    e.model.branch_heap.park(e.stream);
    evicted = true;
  }
  const std::size_t branch_mapped = e.model.branch_heap.mapped();
  const std::size_t heap_budget_bytes = keep_budget_bytes > branch_mapped ? keep_budget_bytes - branch_mapped : 0;
  if (e.model.heap.mapped() <= heap_budget_bytes) {
    if (evicted && reason) perf::state().record_heap_park(reason);
    return;
  }

  const auto& w = e.model.weights;
  std::size_t keep_bytes = 0;
  const std::size_t heap_used = e.model.heap.used();
  if (heap_budget_bytes > 0 && heap_used > 0) {
    for (int r = model::block_count - 1; r >= 1; --r) {
      if (w.block_offset[r] > 0 && w.block_offset[r] <= heap_used && w.block_offset[r] <= heap_budget_bytes) {
        keep_bytes = w.block_offset[r];
        break;
      }
    }
    if (keep_bytes == 0 && w.non_block_bytes > 0 && w.non_block_bytes <= heap_budget_bytes) keep_bytes = w.non_block_bytes;
  }
  e.model.heap.set_resident(keep_bytes, e.stream);
  if (reason) perf::state().record_heap_park(reason);
}

template <class Fn>
struct ScopeGuard {
  Fn fn;
  ~ScopeGuard() { fn(); }
};

void write_text(const std::string& text) {
  const std::string line = text + "\n";
  std::fwrite(line.data(), 1, line.size(), stderr);
}

fs::path resolve(const fs::path& file, const fs::path& models, const char* folder) {
  return file.is_relative() && !models.empty() ? models / folder / file : file;
}

std::string_view picture_label_of(const h3_engine& e) {
  return e.model.weights.has_audio ? "<Picture %d>: " : "Picture %d: ";
}

bool is_ref_lora_active(const CodecOpsdSettings& co) { return !co.lora.empty(); }

Options resolved(Options options) {
  apply_env_defaults(options);
  if (options.checkpoint.empty()) {
    cudaDeviceProp prop{};
    const bool has_fp4 = cudaGetDeviceProperties(&prop, options.device) == cudaSuccess &&
                         (prop.major * 10 + prop.minor == 120 || prop.major * 10 + prop.minor == 121);
    options.checkpoint = find_default_checkpoint(options.models, has_fp4);
  }
  if (options.checkpoint.empty()) throw std::runtime_error("the checkpoint is not set (--checkpoint, or a preset that names it)");
  options.checkpoint = resolve(options.checkpoint, options.models, "diffusion_models");
  options.text_encoder = resolve(options.text_encoder, options.models, "text_encoders");
  options.video_vae = resolve(options.video_vae, options.models, "vae");
  options.video_vae_decode = resolve(options.video_vae_decode, options.models, "vae");
  if (options.image_vae == "auto") options.image_vae = find_default_image_vae(options.models);
  else if (!options.image_vae.empty() && !fs::exists(options.image_vae))
    options.image_vae = resolve(options.image_vae, options.models, "vae");
  options.audio_vae = resolve(options.audio_vae, options.models, "vae");
  if (!options.tokenizer.empty()) options.tokenizer = resolve(options.tokenizer, options.models, "text_encoders");
  if (!options.dwd_adapter.empty() && !fs::exists(options.dwd_adapter)) {
    const fs::path dm = resolve(options.dwd_adapter, options.models, "diffusion_models");
    options.dwd_adapter = fs::exists(dm) ? dm : resolve(options.dwd_adapter, options.models, "loras");
  }
  for (lora::File& file : options.loras) file.path = resolve(file.path, options.models, "loras");
  if (!options.codec_opsd.lora.empty()) options.codec_opsd.lora = resolve(options.codec_opsd.lora, options.models, "loras");
  if (options.pack.knots.empty()) {
    if (options.pack.sampler == model::Sampler::piflow) {
      options.pack.knots = piflow_sigmas(options.steps > 0 ? options.steps : 4, options.pack.shift_video);
    } else if (options.steps > 0) {
      options.pack.knots.reserve(std::size_t(options.steps) + 1);
      const float s = options.pack.shift_video;
      for (int i = 0; i < options.steps; ++i) {
        const float t = 1.f - float(i) / float(options.steps);
        options.pack.knots.push_back((s * t) / (1.f + (s - 1.f) * t));
      }
      options.pack.knots.push_back(0.f);
    } else {
      options.pack.knots = {1.0f, 0.972973f, 0.923077f, 0.8f, 0.571429f, 0.333333f, 0.0f};
    }
  }
  return options;
}

Options parse_options(const char* const* pairs, int count, const Options& base) {
  if (count < 0 || (count > 0 && !pairs)) throw std::runtime_error("options: a negative count or a missing list");
  int scan_from = 0;
  bool has_reset = false;
  for (int i = 0; i < count; ++i) {
    if (!pairs[i]) throw std::runtime_error("options: null entry at " + std::to_string(i));
    if (const std::string_view p(pairs[i]); p.substr(0, p.find('=')) == "reset") { has_reset = true; scan_from = i + 1; }
  }
  bool has_preset_or_ckpt = (!has_reset && !base.checkpoint.empty());
  for (int i = scan_from; !has_preset_or_ckpt && i < count; ++i) {
    const std::string_view p(pairs[i]), k = p.substr(0, p.find('='));
    if (k == "preset" || k == "checkpoint") has_preset_or_ckpt = true;
  }
  std::string auto_preset;
  if (!has_preset_or_ckpt) {
    if (const fs::path p = find_default_preset(os::executable_dir()); !p.empty()) auto_preset = "preset=" + p.string();
  }
  std::vector<std::string_view> view;
  view.reserve(std::size_t(count) + 1);
  for (int i = 0; i < count; ++i) {
    if (i == scan_from && !auto_preset.empty()) view.emplace_back(auto_preset);
    view.emplace_back(pairs[i]);
  }
  if (scan_from == count && !auto_preset.empty()) view.emplace_back(auto_preset);
  return resolved(parse(view, base));
}

bool has_dit_adapter_tensors(const fs::path& path) {
  if (path.empty() || !fs::exists(path)) return false;
  try {
    const Safetensors st(path);
    for (const std::string& name : st.names()) {
      if (name.starts_with("blocks.") || name.starts_with("diffusion_model.blocks.") ||
          name.starts_with("model.diffusion_model.blocks.") || name.starts_with("final_layer.") ||
          name.starts_with("model.diffusion_model.final_layer.")) {
        return true;
      }
    }
  } catch (...) {}
  return false;
}

bool same_file_path(const fs::path& a, const fs::path& b) {
  if (a == b) return true;
  std::error_code ec;
  return fs::equivalent(a, b, ec) && !ec;
}

std::vector<lora::File> effective_loras(const Options& options, bool dwd_has_dit) {
  std::vector<lora::File> files = options.loras;
  if (dwd_has_dit && std::none_of(files.begin(), files.end(),
                                  [&](const lora::File& f) { return same_file_path(f.path, options.dwd_adapter); })) {
    files.push_back({.path = options.dwd_adapter, .strength = 1.f, .apply = lora::Apply::fold});
  }
  return files;
}

bool should_promote_bf16_fold(const gpu::Profile& profile, std::size_t vram_budget) {
  if (profile.precision.weights != linear::Format::bf16) return false;
  constexpr std::size_t k_bf16_dit_bytes = std::size_t(38) << 30;
  std::size_t free_b = 0, total_b = 0;
  if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
  const std::size_t budget = vram_budget > 0 ? std::min(vram_budget, total_b) : total_b;
  if (budget >= k_bf16_dit_bytes + (std::size_t(4) << 30)) return false;
  const std::size_t est_tail = k_bf16_dit_bytes > budget ? k_bf16_dit_bytes - budget : 0;
#ifdef _WIN32
  constexpr std::size_t k_max_tail_pin = std::size_t(12) << 30;
#else
  constexpr std::size_t k_max_tail_pin = std::size_t(24) << 30;
#endif
  const std::size_t total_ram = os::host_mem_total_bytes();
  return est_tail > k_max_tail_pin || (total_ram > 0 && k_bf16_dit_bytes + (std::size_t(16) << 30) > total_ram);
}

std::vector<lora::File> resolved_loras(const Options& options, const gpu::Profile& profile, bool dwd_has_dit,
                                       bool* promoted_out = nullptr) {
  std::vector<lora::File> files = effective_loras(options, dwd_has_dit);
  bool promoted = false;
  if (should_promote_bf16_fold(profile, options.vram_budget)) {
    for (lora::File& f : files) {
      if (f.apply == lora::Apply::fold) {
        f.apply = lora::Apply::branch;
        promoted = true;
      }
    }
  }
  if (promoted_out) *promoted_out = promoted;
  return files;
}

std::size_t engine_held_host_bytes(const h3_engine& e) {
  std::size_t held = 0;
  if (e.model.heap.used() > e.model.heap.mapped()) held += e.model.heap.used();
  if (e.model.refiner_pinned) held += e.model.refiner_pinned->size();
  return held;
}

bool compute_staged_lifecycle(const Options& options, const gpu::Profile& profile, std::size_t already_held_host_bytes = 0) {
  std::error_code ec;
  std::size_t dit_bytes =
      (!options.checkpoint.empty() && fs::is_regular_file(options.checkpoint, ec) && !ec)
          ? fs::file_size(options.checkpoint, ec)
          : 0;
  if (profile.precision.weights == linear::Format::bf16)
    dit_bytes = std::max(dit_bytes, std::size_t(38) << 30);
  else if (profile.precision.weights == linear::Format::int8)
    dit_bytes = std::max(dit_bytes, std::size_t(20) << 30);
  const std::size_t te_bytes =
      (!options.text_encoder.empty() && fs::is_regular_file(options.text_encoder, ec) && !ec)
          ? fs::file_size(options.text_encoder, ec)
          : (std::size_t(16) << 30);
  const std::size_t need = dit_bytes + std::max(te_bytes, std::size_t(16) << 30);
  const std::size_t total_ram = os::host_mem_total_bytes();
  const std::size_t avail_ram = os::host_mem_available_bytes();
  const std::size_t eff_avail_ram = avail_ram > 0 ? avail_ram + already_held_host_bytes : 0;
  if (eff_avail_ram > 0 && need > eff_avail_ram) return true;
  if (total_ram > 0 && need + (std::size_t(12) << 30) > total_ram) return true;
  return false;
}

std::vector<lora::File> loras_with(std::span<const lora::File> all, lora::Apply apply) {
  std::vector<lora::File> files;
  for (const lora::File& f : all) if (f.apply == apply) files.push_back(f);
  return files;
}

bool same(const std::vector<lora::File>& a, const std::vector<lora::File>& b) {
  if (a.size() != b.size()) return false;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (a[i].path != b[i].path || a[i].strength != b[i].strength) return false;
  return true;
}

bool same_codecs(const Options& a, const Options& b) {
  return a.text_encoder == b.text_encoder && a.video_vae == b.video_vae && a.video_vae_decode == b.video_vae_decode &&
         a.image_vae == b.image_vae && a.audio_vae == b.audio_vae && a.tokenizer == b.tokenizer &&
         a.is_vae_encode_int8 == b.is_vae_encode_int8 && a.is_vae_decode_int4 == b.is_vae_decode_int4 &&
         a.is_text_int4 == b.is_text_int4 && a.vram_budget == b.vram_budget;
}

plan::Settings effective_attention(const Options& options) {
  plan::Settings s = options.attention;
  if (options.codec_opsd.mode == RefTokensMode::pcrg && s.reuse_blocks == 0 && !s.reuse_explicit) {
    s.step_cache = plan::StepCache::reuse, s.reuse_blocks = model::block_count, s.reuse_anchor = 0, s.reuse_adaptive = false;
  }
  return s;
}

std::vector<float> p95_norm(std::span<const float> x) {
  std::vector<float> sorted(x.begin(), x.end());
  std::sort(sorted.begin(), sorted.end());
  const std::size_t n = sorted.size();
  const float lo = sorted[std::min(n - 1, (n * 5) / 100)], hi = sorted[std::min(n - 1, (n * 95) / 100)], span = hi - lo;
  std::vector<float> out(n, 0.f);
  if (span > 1e-12f) for (std::size_t i = 0; i < n; ++i) out[i] = std::clamp((x[i] - lo) / span, 0.f, 1.f);
  return out;
}

void check_file(const fs::path& file, const char* what) {
  if (!fs::exists(file)) throw std::runtime_error(std::string(what) + " not found: " + file.string());
}

std::string identity_of(const Options& o) {
  std::string id = o.checkpoint.string() + "|" + o.models.string() + "|" + o.text_encoder.string() + "|" +
                   o.video_vae.string() + "|" + o.video_vae_decode.string() + "|" + o.image_vae.string() + "|" +
                   o.audio_vae.string() + "|" + o.tokenizer.string();
  if (o.is_vae_encode_int8) id += "|vae_enc_int8=1";
  if (o.is_vae_decode_int4) id += "|vae_dec_int4=1";
  if (o.is_text_int4) id += "|text_int4=1";
  if (o.window_frames != 0) id += "|wf=" + std::to_string(o.window_frames);
  if (o.window_overlap != 0) id += "|wo=" + std::to_string(o.window_overlap);
  if (!o.codec_opsd.ref_mask.empty()) id += "|ref_mask=" + o.codec_opsd.ref_mask.string();
  if (o.codec_opsd.mode == RefTokensMode::pcrg) id += "|pcrg=1";
  else if (o.codec_opsd.is_enabled) {
    id += "|codec_opsd=" + (o.codec_opsd.video_drop ? std::to_string(*o.codec_opsd.video_drop) : std::string("threshold"));
    id += o.codec_opsd.is_vlm_drop ? "|vlm=1" : "|vlm=0";
  }
  return id;
}

Codecs& ensure_codecs(h3_engine& e) {
  if (!e.codecs) {
    e.codecs = std::make_unique<Codecs>(CodecPaths{
        .text_encoder = e.options.text_encoder, .video_vae = e.options.video_vae,
        .video_vae_decode = e.options.video_vae_decode, .image_vae = e.options.image_vae,
        .audio_vae = e.options.audio_vae, .tokenizer = e.options.tokenizer, .models = e.options.models,
        .is_vae_encode_int8 = e.options.is_vae_encode_int8, .is_vae_decode_int4 = e.options.is_vae_decode_int4,
        .is_text_int4 = e.options.is_text_int4, .vram_budget = e.options.vram_budget,
        .is_preload_codecs = e.staged_lifecycle ? false : e.options.is_preload_codecs,
    });
  }
  return *e.codecs;
}

Cache make_cache(h3_engine& e) {
  Encoders encoders{
      .prepare = [&e](const h3_inputs& in, const Geometry& g, bool np, bool nsh, bool ng, bool ns, bool nkf) {
        if (e.staged_lifecycle && np && e.model.heap.used() > 0) unload_dit(e, "staged_encode");
        Codecs& codecs = ensure_codecs(e);
        const int pf = (e.active_prompt_frames > 0) ? std::min(g.guide_frames, e.active_prompt_frames) : g.guide_frames;
        const std::size_t need = codecs.encode_scratch_bytes(g, np, nsh, ng, ns, nkf);
        const std::size_t floor = np ? ((std::size_t(2200) << 20) + std::size_t(pf / 24) * (std::size_t(40) << 20)) : 0;
        ensure_vram(e, std::max(need, floor), std::size_t(512) << 20);
        codecs.start_prep(in, g, ng, ns);
      },
      .prompt = [&e](const h3_inputs& in, const Geometry& g) {
        const bool cap = (e.active_prompt_frames == 0) && (e.options.codec_opsd.mode == RefTokensMode::pcrg);
        Geometry pg = g;
        if (e.active_prompt_frames > 0 && pg.guide_frames > e.active_prompt_frames) pg.guide_frames = e.active_prompt_frames;
        return ensure_codecs(e).encode_prompt(in, pg, e.model.arena, e.stream, e.options.is_cache, e.active_gazes, cap,
                                              picture_label_of(e), e.active_keyframes);
      },
      .sheets = [&e](const h3_inputs& in, const Geometry& g) { return ensure_codecs(e).encode_sheets(in, g, e.model.arena, e.stream); },
      .guide = [&e](const h3_inputs& in, const Geometry& g) { return ensure_codecs(e).encode_guide(in, g, e.model.arena, e.stream); },
      .sound = [&e](const h3_inputs& in, const Geometry& g) { return ensure_codecs(e).encode_sound(in, g, e.model.arena, e.stream); },
      .keyframes = [&e](const KeyframeInputs& kf, const Geometry& g) { return ensure_codecs(e).encode_keyframes(kf, g, e.model.arena, e.stream); },
  };
  return Cache(identity_of(e.options), std::move(encoders));
}

model::CalibrateProgress make_calibrate_cb(h3_progress_fn fn, void* ctx, int cc, std::string gpu_name,
                                           const char* quant, std::size_t vram_budget, cudaStream_t stream,
                                           std::string fallback_label) {
  if (!fn) return {};
  return [fn, ctx, cc, gpu_name = std::move(gpu_name), quant, vram_budget, stream,
          fallback_label = std::move(fallback_label)](int done, int total, double elapsed_ms, std::string_view label) {
    const std::string lbl = label.empty() ? fallback_label : std::string(label);
    h3_progress_event ev{};
    ev.stage = H3_STAGE_CALIBRATE, ev.block = done, ev.blocks = ev.total_blocks = total, ev.cc = cc;
    ev.gpu_name = gpu_name.c_str(), ev.quant = quant, ev.vram_budget = vram_budget, ev.stage_ms = elapsed_ms;
    ev.encode_ms = ev.dit_ms = ev.decode_ms = -1.0, ev.cuda_stream = stream;
    ev.label = lbl.empty() ? nullptr : lbl.c_str();
    fn(ctx, &ev);
  };
}

void load_ref_lora(h3_engine& e) {
  std::unique_ptr<lora::RefBranch> next_ref;
  if (is_ref_lora_active(e.options.codec_opsd)) {
    check_file(e.options.codec_opsd.lora, "Ref LoRA");
    next_ref = lora::RefBranch::open(e.options.codec_opsd.lora, e.options.codec_opsd.lora_strength);
    log("codec_opsd", std::format("ref_lora={} pinned_mib={:.1f}", e.options.codec_opsd.lora.filename().string(),
                                  double(next_ref->host_bytes()) / (1024.0 * 1024.0)));
  }
  e.model.ref_lora = std::move(next_ref);
}

void prepare_deferred_dit(h3_engine& e) {
  check_file(e.options.checkpoint, "checkpoint");
  for (const lora::File& f : e.options.loras) check_file(f.path, "LoRA");
  if (!e.options.dwd_adapter.empty()) check_file(e.options.dwd_adapter, "DWD adapter");
  e.is_ready = false;
  const Safetensors file(e.options.checkpoint);
  const std::string root = file.has("adaln_t_table") ? "" : "model.diffusion_model.";
  std::optional<Safetensors> overlay;
  std::string overlay_root;
  if (has_dit_adapter_tensors(e.options.dwd_adapter)) {
    overlay.emplace(e.options.dwd_adapter);
    for (const std::string& name : overlay->names()) {
      if (name.starts_with("model.diffusion_model.")) { overlay_root = "model.diffusion_model."; break; }
      if (name.starts_with("diffusion_model.")) { overlay_root = "diffusion_model."; break; }
    }
  }
  auto has_rel = [&](std::string_view rel) {
    return (overlay && overlay->has(overlay_root + std::string(rel))) || file.has(root + std::string(rel));
  };
  e.model.weights = {};
  e.model.weights.has_audio = has_rel("audio_patch_proj.weight");
  const auto cfg_it = file.metadata().find("config");
  const std::string_view cfg_json = (cfg_it != file.metadata().end()) ? std::string_view(cfg_it->second) : std::string_view{};
  std::int64_t vh_rows = 0;
  if (overlay && overlay->has(overlay_root + "final_layer.video_out.weight")) {
    const TensorView& vh = overlay->at(overlay_root + "final_layer.video_out.weight");
    if (vh.shape.size() == 2) vh_rows = vh.shape[0];
  } else if (file.has(root + "final_layer.video_out.weight")) {
    const TensorView& vh = file.at(root + "final_layer.video_out.weight");
    if (vh.shape.size() == 2) vh_rows = vh.shape[0];
  }
  const model::PddConfig pdd = model::parse_pdd_config(cfg_json, vh_rows);
  e.model.weights.pdd_steps = pdd.steps;
  e.model.weights.pdd_sigmas = pdd.sigmas;
  apply_pdd_defaults(e.options, e.model.weights.pdd_steps, e.model.weights.pdd_sigmas, e.model.weights.has_audio);
  e.model.vram_budget = e.options.vram_budget;
  e.cache = make_cache(e);
  e.is_ready = true;
}

void load_weights(h3_engine& e, bool reset_cache = true) {
  check_file(e.options.checkpoint, "checkpoint");
  for (const lora::File& f : e.options.loras) check_file(f.path, "LoRA");
  if (!e.options.dwd_adapter.empty()) check_file(e.options.dwd_adapter, "DWD adapter");
  e.is_ready = false;
  const bool dwd_has_dit = has_dit_adapter_tensors(e.options.dwd_adapter);
  bool promoted_bf16_branch = false;
  const std::vector<lora::File> eff = resolved_loras(e.options, e.model.profile, dwd_has_dit, &promoted_bf16_branch);
  if (promoted_bf16_branch) {
    log("lora", "bf16 low-pin streaming: applying fold LoRA(s) via branch path to preserve zero-copy mmap");
  }
  e.stack = lora::open(eff, model::linears());
  e.model.vram_budget = e.options.vram_budget;
  const std::vector<lora::File> fold_loras = loras_with(eff, lora::Apply::fold);
  model::W4A4LoadOptions w4a4_opts{
      .act_scales = e.options.act_scales, .hessians_dir = e.options.hessians,
      .fold_loras = fold_loras, .adapter_overlay = dwd_has_dit ? e.options.dwd_adapter : fs::path{},
      .vram_budget = e.options.vram_budget, .nvfp4_hadamard = e.options.is_nvfp4_hadamard, .on_calibrate = {},
  };
  if (dwd_has_dit) log("dwd_adapter", std::format("folding DiT adapter overlay + LoRA from {}", e.options.dwd_adapter.filename().string()));
  if (e.progress_fn) {
    w4a4_opts.on_calibrate = make_calibrate_cb(e.progress_fn, e.progress_ctx, e.model.profile.facts.cc, e.gpu_name,
                                               quant_label(e.model.profile.precision), e.options.vram_budget, e.stream, {});
    w4a4_opts.on_calibrate(0, model::block_count, 0.0, "load:" + e.options.checkpoint.filename().string());
  }
  model::load(e.model, e.options.checkpoint, e.stack, e.stream, w4a4_opts);
  apply_pdd_defaults(e.options, e.model.weights.pdd_steps, e.model.weights.pdd_sigmas, e.model.weights.has_audio);
  if (e.model.weights.pdd_steps > 1) {
    log("pdd", std::format("active config: steps={} sampler={} cfg={:.1f} mp={:.2f} audio={} image_vae={}",
                           e.options.pack.knots.size() > 1 ? int(e.options.pack.knots.size()) - 1 : 0,
                           e.options.sampler_name, e.options.cfg_scale, e.options.pack.megapixels,
                           e.options.pack.audio_mode == AudioMode::none ? "none" : "on",
                           e.options.image_vae.empty() ? "off" : e.options.image_vae.filename().string()));
    if (!e.model.weights.has_audio && e.options.image_vae.empty() && !e.options.has_explicit_image_vae) {
      write_text("tela: hint: no 2D Image VAE found in models/vae/ (falling back to 3D video VAE); "
                 "download minimax_h3_image_vae_fp16.safetensors from Comfy-Org/MiniMax-H3-Image "
                 "(vae/minimax_h3_image_vae_fp16.safetensors)");
    }
  }
  if (!loras_with(eff, lora::Apply::branch).empty()) model::attach_branches(e.model, e.stack, e.stream);
  else e.model.branch_heap.reset();
  load_ref_lora(e);
  if (reset_cache) e.cache = make_cache(e);
  e.is_ready = true;
}

std::string short_gpu_name(int device) {
  cudaDeviceProp props{};
  CUDA_CHECK(cudaGetDeviceProperties(&props, device));
  return parse::clean_gpu_name(props.name);
}

void switch_device_and_plan(h3_engine& e, int from_device, int to_device, const plan::Settings& attn) {
  CUDA_CHECK(cudaSetDevice(from_device));
  e.model.graph_cache.reset();
  e.codecs.reset();
  e.model.arena.release();
  plan::close(e.model.plan);
  if (e.stream) { CUDA_CHECK(cudaStreamDestroy(e.stream)); e.stream = nullptr; }
  CUDA_CHECK(cudaSetDevice(to_device));
  e.gpu_name = short_gpu_name(to_device);
  CUDA_CHECK(cudaStreamCreate(&e.stream));
  e.model.plan = plan::open(attn);
}

std::size_t streamed_bytes(const model::Model& m) {
  if (m.resident_blocks >= model::block_count) return 0;
  std::size_t total = 0;
  for (const auto& copies : m.stream_pieces.copies) for (const Copy& c : copies) total += c.bytes;
  return total;
}

void write_banner(const h3_engine& e, double ready_s) {
  const PackSettings& pack = e.options.pack;
  write_text(banner({.model = e.options.checkpoint.stem().string(), .ready_s = ready_s, .gpu = e.gpu_name,
                     .profile = e.model.profile, .power_limit_w = {}, .loras = e.options.loras, .attention = e.options.attention,
                     .dense_steps = pack.knots.empty() ? 0 : plan::warmup_steps(e.options.attention, int(pack.knots.size()) - 1),
                     .weights_bytes = e.model.heap.used(), .arena_bytes = e.model.arena.capacity(),
                     .peak_bytes = e.model.heap.mapped() + e.model.branch_heap.mapped() + e.model.arena.capacity(),
                     .vram_bytes = e.model.profile.facts.vram, .is_colour = has_colour(2),
                     .resident_blocks = e.model.resident_blocks, .total_blocks = model::block_count}));
}

model::Request pack_with_pcrg(const Encoded& encoded, const h3_inputs& eff, const Geometry& geometry, const Options& options) {
  Encoded pruned = encoded;
  const int ph = pruned.guide.h / 2, pw = pruned.guide.w / 2, cells = ph * pw;
  const std::vector<float> r_map = pcrg_redundancy_scores(pruned.guide.latent, pruned.guide.t, pruned.guide.h, pruned.guide.w);
  std::vector<float> g24(cells, 0.f), g40(cells, 0.f), g_map(cells, 0.f);
  const int blocks = std::max(1, pruned.prompt.guide_blocks), sv = pruned.prompt.sheet_vision_count;
  if (int(pruned.prompt.vision_rows.size()) >= sv + blocks * cells && !pruned.prompt.attn_l24.empty()) {
    for (int b = 0; b < blocks; ++b)
      for (int k = 0; k < cells; ++k) {
        const int row = pruned.prompt.vision_rows[sv + b * cells + k];
        g24[k] += pruned.prompt.attn_l24[row] / float(blocks);
        g40[k] += pruned.prompt.attn_l40[row] / float(blocks);
      }
  }
  const std::vector<float> n24 = p95_norm(g24), n40 = p95_norm(g40);
  for (int k = 0; k < cells; ++k) g_map[k] = 0.5f * (n24[k] + n40[k]);

  const float rho = options.codec_opsd.video_drop.value_or(0.70f), sigma = options.codec_opsd.pcrg_sigma;
  const PcrgAssignment asgn = pcrg_assign(r_map, g_map, ph, pw, rho, sigma);
  pruned.guide.keep.resize(std::size_t(pruned.guide.t) * cells);
  pruned.guide.cache.resize(std::size_t(pruned.guide.t) * cells);
  for (int tf = 0; tf < pruned.guide.t; ++tf) {
    std::copy(asgn.keep_mask.begin(), asgn.keep_mask.end(), pruned.guide.keep.begin() + std::size_t(tf) * cells);
    std::copy(asgn.cache_mask.begin(), asgn.cache_mask.end(), pruned.guide.cache.begin() + std::size_t(tf) * cells);
  }
  if (!options.codec_opsd.ref_mask.empty()) {
    const std::vector<std::uint8_t> rmask = load_ref_mask(options.codec_opsd.ref_mask, pruned.guide.t, ph, pw, geometry.guide_frames);
    for (std::size_t i = 0; i < rmask.size(); ++i) if (rmask[i] && !pruned.guide.keep[i]) pruned.guide.keep[i] = pruned.guide.cache[i] = 1;
  }
  model::Request req = pack(pruned, eff, options.pack);
  log("pcrg", std::format("grid={}x{} rho={:.2f} sigma={:.2f} keep={} ({:.1f}%) cache={} ({:.1f}%) prune={} ({:.1f}%) rows={} reusable_begin={}",
                          ph, pw, rho, sigma, asgn.keep_count, 100.0 * asgn.keep_count / cells,
                          asgn.cache_count, 100.0 * asgn.cache_count / cells,
                          asgn.prune_count, 100.0 * asgn.prune_count / cells, req.layout.rows, req.layout.reusable_begin));
  return req;
}

model::Request pack_with_codec_gaze(const Encoded& encoded, const GazeSet& gazes, double gaze_ms,
                                    const h3_inputs& eff, const Geometry& geometry, const Options& options) {
  Encoded pruned = encoded;
  if (pruned.sheets.empty()) {
    if (!gazes.sheets.empty()) pruned.sheet.keep = gazes.sheets[0].keep;
  } else {
    for (std::size_t i = 0; i < std::min(pruned.sheets.size(), gazes.sheets.size()); ++i)
      pruned.sheets[i].keep = gazes.sheets[i].keep;
  }
  pruned.guide.keep = gazes.guide.keep;
  if (!options.codec_opsd.ref_mask.empty()) {
    const auto rmask = load_ref_mask(options.codec_opsd.ref_mask, pruned.guide.t, pruned.guide.h / 2, pruned.guide.w / 2, geometry.guide_frames);
    for (std::size_t i = 0; i < std::min(rmask.size(), pruned.guide.keep.size()); ++i) if (rmask[i]) pruned.guide.keep[i] = 1;
  }
  model::Request req = pack(pruned, eff, options.pack);
  int sh_kept = 0, sh_tot = 0;
  for (const Gaze& gz : gazes.sheets) sh_kept += gz.kept_count(), sh_tot += gz.total_count();
  log("codec_opsd", std::format("gaze_ms={:.1f} sheet={}/{} guide={}/{} text={} total_rows={} ref=[{},{})",
                                gaze_ms, sh_kept, sh_tot, gazes.guide.kept_count(), gazes.guide.total_count(),
                                int(pruned.prompt.tags.size()), req.layout.rows, req.layout.ref_video_begin, req.layout.ref_video_end));
  return req;
}

void check_inputs(const h3_inputs& in) {
  if (in.request) return;
  if ((in.guide || in.guide_frames > 0) && (!in.guide || in.guide_frames <= 0 || in.guide_width <= 0 || in.guide_height <= 0))
    throw std::runtime_error("inputs: the guide is missing or empty");
  if (in.sheet_count < 0) throw std::runtime_error("inputs: sheet_count must be non-negative");
  if (in.sheet_count > 0 || in.sheet || in.sheet_width > 0 || in.sheet_height > 0) {
    if (in.sheet_count > 0 && !in.sheets) throw std::runtime_error("inputs: sheets pointer is null");
    const std::vector<h3_picture> sheets = input_sheets(in);
    for (std::size_t i = 0; i < sheets.size(); ++i)
      if (!sheets[i].rgb || sheets[i].width <= 0 || sheets[i].height <= 0)
        throw std::runtime_error(sheets.size() == 1 ? "inputs: the sheet is missing or empty"
                                                    : "inputs: sheet " + std::to_string(i + 1) + " is missing or empty");
  }
  if (!in.prompt) throw std::runtime_error("inputs: the prompt is missing");
  if (in.audio && (in.audio_samples <= 0 || in.audio_rate <= 0 || in.audio_channels <= 0))
    throw std::runtime_error("inputs: the audio has no samples, rate or channels");
  if (!std::isfinite(in.cfg_scale) || in.cfg_scale < 0.f) throw std::runtime_error("inputs: cfg_scale must be finite and >= 0");
}

struct ProgressRelay {
  h3_progress_fn fn = nullptr;
  void* ctx = nullptr;
  h3_progress_event base{};
  void emit(h3_stage stage, double stage_ms = 0.0) {
    if (!fn) return;
    h3_progress_event ev = base;
    ev.stage = stage, ev.stage_ms = stage_ms;
    fn(ctx, &ev);
  }
};

struct RenderState {
  h3_inputs eff{};
  PackSettings eff_pack;
  plan::Settings eff_attn;
  model::Request request;
  Geometry geometry;
  WindowPlan wplan;
  WindowPackContext wpacked;
  std::vector<model::ContextWindow> ctx_windows;
  ProgressRelay relay;
  Picture first_frame_pic;
  Picture last_frame_pic;
  KeyframeInputs keyframes;
  std::string name = "render";
  double prompt_ms = 0, sheet_ms = 0, guide_ms = 0, sound_ms = 0, keyframe_ms = 0;
  std::size_t dit_peak_bytes = 0;
};

struct ConditioningResult {
  const Encoded* cached_encoded = nullptr;
  std::optional<Encoded> cfg_encoded;
  std::optional<GazeSet> gazes;
  double gaze_ms = 0.0;
  bool has_guide = false;
  bool is_pcrg = false;

  const Encoded& source() const { return cfg_encoded ? *cfg_encoded : *cached_encoded; }
};

ConditioningResult encode_conditioning(h3_engine& e, RenderState& s, Codecs& codecs, h3_outputs& out) {
  ConditioningResult cond;
  cond.has_guide = s.geometry.guide_frames > 0;
  cond.is_pcrg = cond.has_guide && (e.options.codec_opsd.mode == RefTokensMode::pcrg);

  const auto mark = Clock::now();
  if (!s.wplan.is_windowed() && cond.has_guide && e.options.codec_opsd.is_enabled && !cond.is_pcrg) {
    const auto g0 = Clock::now();
    cond.gazes = codecs.gaze(s.eff, s.geometry, e.options.codec_opsd);
    cond.gaze_ms = since_ms(g0);
  }

  e.active_gazes = (cond.gazes && e.options.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr;
  e.active_keyframes = s.keyframes.empty() ? nullptr : &s.keyframes;
  e.active_prompt_frames = s.wplan.is_windowed() ? window_pixel_frames(s.wplan.window_t) : 0;
  const Cache::Result encoded = e.cache.refresh(s.eff, s.geometry, !e.options.is_cache, e.active_keyframes);
  out.encode_ms = since_ms(mark), out.is_cache_hit = encoded.is_hit;
  if (s.relay.fn) { s.relay.base.encode_ms = out.encode_ms; s.relay.emit(H3_STAGE_ENCODE_DONE, out.encode_ms); }
  s.prompt_ms = encoded.prompt_ms, s.sheet_ms = encoded.sheet_ms, s.guide_ms = encoded.guide_ms, s.sound_ms = encoded.sound_ms,
  s.keyframe_ms = encoded.keyframe_ms;
  cond.cached_encoded = &encoded.encoded;

  if (s.eff.cfg_scale > 1.0f) {
    const auto neg_t0 = Clock::now();
    h3_inputs neg_in = s.eff;
    neg_in.prompt = s.eff.prompt_neg ? s.eff.prompt_neg : "";
    Geometry neg_geom = s.geometry;
    if (s.wplan.is_windowed()) neg_geom.guide_frames = std::min(neg_geom.guide_frames, window_pixel_frames(s.wplan.window_t));
    ensure_vram(e, codecs.encode_scratch_bytes(neg_geom, true, false, false, false, false), std::size_t(512) << 20);
    cond.cfg_encoded = encoded.encoded;
    cond.cfg_encoded->prompt_neg = codecs.encode_prompt(
        neg_in, neg_geom, e.model.arena, e.stream, e.options.is_cache,
        (cond.gazes && e.options.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr, false, picture_label_of(e),
        e.active_keyframes);
    const double neg_ms = since_ms(neg_t0);
    s.prompt_ms += neg_ms, out.encode_ms += neg_ms;
  }
  return cond;
}

std::vector<Prompt> encode_window_prompts(h3_engine& e, RenderState& s, Codecs& codecs,
                                          const ConditioningResult& cond, h3_outputs& out) {
  std::vector<Prompt> win_prompts;
  if (cond.has_guide || !s.eff.prompt) return win_prompts;
  if (e.options.is_window_rope_global && std::string_view(s.eff.prompt).find(" || ") == std::string_view::npos) return win_prompts;
  const std::vector<std::string> split_texts = split_prompt_for_windows(s.eff.prompt, s.wplan);
  if (split_texts.size() != s.wplan.windows.size()) return win_prompts;

  const auto sp_t0 = Clock::now();
  win_prompts.reserve(split_texts.size());
  Geometry wp_geom = s.geometry;
  wp_geom.guide_frames = std::min(wp_geom.guide_frames, window_pixel_frames(s.wplan.window_t));
  ensure_vram(e, codecs.encode_scratch_bytes(wp_geom, true, false, false, false, false), std::size_t(512) << 20);
  for (const std::string& wp_str : split_texts) {
    h3_inputs wp_in = s.eff;
    wp_in.prompt = wp_str.c_str();
    win_prompts.push_back(codecs.encode_prompt(
        wp_in, wp_geom, e.model.arena, e.stream, e.options.is_cache,
        (cond.gazes && e.options.codec_opsd.is_vlm_drop) ? &*cond.gazes : nullptr, false, picture_label_of(e),
        e.active_keyframes));
  }
  const double sp_ms = since_ms(sp_t0);
  s.prompt_ms += sp_ms, out.encode_ms += sp_ms;
  log("context_window_prompts", std::format("windows={} ms={:.1f}", win_prompts.size(), sp_ms));
  return win_prompts;
}

void pack_dit_request(h3_engine& e, RenderState& s, Codecs& codecs, const ConditioningResult& cond,
                      std::size_t eff_budget_bytes, h3_outputs& out) {
  const auto mark = Clock::now();
  if (!s.wplan.is_windowed()) {
    Options pack_opts = e.options;
    pack_opts.pack = s.eff_pack;
    s.request = cond.is_pcrg ? pack_with_pcrg(cond.source(), s.eff, s.geometry, pack_opts)
                             : (cond.gazes ? pack_with_codec_gaze(cond.source(), *cond.gazes, cond.gaze_ms, s.eff, s.geometry, pack_opts)
                                           : pack(cond.source(), s.eff, s.eff_pack));
    s.request.dwd_adapter = e.options.dwd_adapter;
    out.pack_ms = since_ms(mark);
    return;
  }

  const bool use_pin = (e.options.window_blend == WindowBlend::pin) ||
                       (e.options.window_blend == WindowBlend::auto_ && !cond.has_guide);
  log("context_window",
      std::format("mode={} total_t={} ({}f) W={} ({}f) S={} O={} windows={} rope={} blend={}",
                  s.wplan.auto_windowed ? "auto" : "explicit", s.geometry.video_t, s.geometry.frames,
                  s.wplan.window_t, window_pixel_frames(s.wplan.window_t), s.wplan.stride_t, s.wplan.overlap_t,
                  s.wplan.windows.size(), e.options.is_window_rope_global ? "global" : "local",
                  use_pin ? "pin" : "average"));
  if (s.wplan.auto_windowed) {
    const double need_gb = double(s.wplan.est_single_pass_bytes) / double(std::size_t(1) << 30);
    const double bud_gb = double(eff_budget_bytes) / double(std::size_t(1) << 30);
    const bool is_int4 = e.model.profile.precision.weights == linear::Format::int4 ||
                         e.model.profile.precision.weights == linear::Format::nvfp4;
    std::fprintf(stderr,
                 "tela: context windowing enabled (single-pass needs ~%.1f GiB > %.1f GiB VRAM budget; %zu windows of %df, blend=%s).%s%s\n",
                 need_gb, bud_gb, s.wplan.windows.size(), window_pixel_frames(s.wplan.window_t),
                 use_pin ? "pin" : "average",
                 cond.has_guide ? "" : " Tip: separate per-window prompt beats with `||` (or `|`) so each window gets its own prompt.",
                 is_int4 ? " Lower --size/--frames or raise --vram-budget for single-pass."
                         : " Consider --quant dit=w4a8 with an INT4/W4A4 checkpoint (~11.8 GB) or lower --size/--frames for single-pass.");
  }

  const std::vector<Prompt> win_prompts = encode_window_prompts(e, s, codecs, cond, out);
  s.wpacked = pack_windows(cond.source(), s.eff, s.eff_pack, s.wplan, e.options.is_window_rope_global, win_prompts);
  s.wpacked.base_request.dwd_adapter = e.options.dwd_adapter;
  s.ctx_windows.reserve(s.wplan.windows.size());
  for (std::size_t wi = 0; wi < s.wplan.windows.size(); ++wi) {
    const auto& w = s.wplan.windows[wi];
    int pin_v = 0, pin_a = 0;
    if (use_pin && wi > 0) {
      const auto& prev = s.wplan.windows[wi - 1];
      pin_v = std::clamp(prev.video_begin + prev.video_len - w.video_begin, 0, w.video_len - 1);
      if (w.audio_len > 0)
        pin_a = std::clamp(prev.audio_begin + prev.audio_len - w.audio_begin, 0, w.audio_len - 1);
    }
    s.ctx_windows.push_back({std::move(s.wpacked.windows[wi].layout), std::move(s.wpacked.windows[wi].cond_video),
                             std::move(s.wpacked.windows[wi].cond_audio), w.video_begin, w.video_len,
                             w.audio_begin, w.audio_len, w.video_weights, w.audio_weights,
                             std::move(s.wpacked.windows[wi].text), pin_v, pin_a});
  }
  const auto& br = s.wpacked.base_request;
  s.request.video_t = br.video_t, s.request.video_h = br.video_h, s.request.video_w = br.video_w;
  s.request.audio_t = br.audio_t, s.request.audio_scale = br.audio_scale;
  out.pack_ms = since_ms(mark);
}

void encode_and_pack(h3_engine& e, RenderState& s, h3_outputs& out) {
  perf::Range nvtx_encode("encode");
  if (s.eff.request) {
    s.request = read_request(s.eff.request);
    s.name = fs::path(s.eff.request).parent_path().filename().string();
    return;
  }
  if (!e.options.first_frame.empty()) {
    check_file(e.options.first_frame, "first_frame");
    s.first_frame_pic = read_picture(e.options.first_frame);
    s.keyframes.first = {s.first_frame_pic.rgb.data(), s.first_frame_pic.width, s.first_frame_pic.height, 0.0};
  }
  if (!e.options.last_frame.empty()) {
    check_file(e.options.last_frame, "last_frame");
    if (!e.options.first_frame.empty() && same_file_path(e.options.first_frame, e.options.last_frame)) {
      s.keyframes.last = s.keyframes.first;
    } else {
      s.last_frame_pic = read_picture(e.options.last_frame);
      s.keyframes.last = {s.last_frame_pic.rgb.data(), s.last_frame_pic.width, s.last_frame_pic.height, 0.0};
    }
  }
  s.geometry = engine::geometry(s.eff, s.eff_pack, s.keyframes.empty() ? nullptr : &s.keyframes);
  if (s.geometry.frames == 1) {
    s.eff_pack.audio_mode = AudioMode::none;
    s.eff.audio = nullptr, s.eff.audio_samples = 0, s.eff.audio_rate = 0, s.eff.audio_channels = 0;
  }
  if (s.relay.fn) {
    s.relay.base.frames = s.geometry.frames, s.relay.base.width = s.geometry.width, s.relay.base.height = s.geometry.height;
    s.relay.base.video_t = s.geometry.video_t, s.relay.base.video_h = s.geometry.height / 16, s.relay.base.video_w = s.geometry.width / 16;
    s.relay.emit(H3_STAGE_ENCODE_START);
  }

  const bool staged = e.staged_lifecycle;
  if (staged && e.model.heap.used() > 0) unload_dit(e, "staged_encode");
  {
    Codecs& codecs = ensure_codecs(e);
    const std::size_t eff_budget_bytes = effective_budget_bytes(e);
    s.wplan = plan_windows(s.geometry.video_t, s.geometry.audio_t, s.geometry.reference_t, e.options.window_frames,
                           e.options.window_overlap, eff_budget_bytes, s.geometry.height / 16, s.geometry.width / 16);
    if (s.wplan.is_windowed() && s.eff.cfg_scale > 1.0f)
      throw std::runtime_error("pack_windows: CFG (--cfg > 1.0) is not supported with windowed MultiDiffusion; use --cfg 1.0 or increase --window-frames");
    if (s.wplan.is_windowed() && !e.options.dwd_adapter.empty())
      throw std::runtime_error("sampler: render_windowed does not support --dwd-adapter; disable --dwd-adapter or increase --window-frames");

    ScopeGuard finish_codecs{[&] {
      e.active_gazes = nullptr;
      e.active_keyframes = nullptr;
      e.active_prompt_frames = 0;
      codecs.finish_encode();
    }};
    const ConditioningResult cond = encode_conditioning(e, s, codecs, out);
    pack_dit_request(e, s, codecs, cond, eff_budget_bytes, out);
  }
  if (staged) {
    e.codecs.reset();
    e.model.arena.release();
    log("lifecycle", "released encoder codecs after Stage 1 encode");
  }
}

void run_dit(h3_engine& e, RenderState& s, const h3_inputs& in, h3_outputs& out) {
  auto mark = Clock::now();
  const bool staged = e.staged_lifecycle;
  if (e.model.heap.used() == 0) {
    const auto load_t0 = Clock::now();
    load_weights(e, false);
    if (s.relay.fn) s.relay.base.resident_blocks = e.model.resident_blocks;
    log("lifecycle", std::format("loaded DiT weights for Stage 2 in {:.2f} s", since_ms(load_t0) / 1000.0));
  }
  if (e.model.branch_heap.is_parked()) e.model.branch_heap.restore(e.stream);
  model::Progress dit_progress{};
  auto attach_progress = [&](int packed_rows, int steps) {
    if (!s.relay.fn) return;
    auto& b = s.relay.base;
    b.steps = steps, b.frames = vae::Decoder::output_frames(s.request.video_t);
    b.width = s.request.video_w * 16, b.height = s.request.video_h * 16;
    b.video_t = s.request.video_t, b.video_h = s.request.video_h, b.video_w = s.request.video_w;
    b.packed_rows = packed_rows, b.resident_blocks = e.model.resident_blocks, b.stream_bytes = streamed_bytes(e.model);
    s.relay.emit(H3_STAGE_SAMPLE_START);
    dit_progress.ctx = &s.relay;
    dit_progress.on_block = [](void* ctx, int step, int steps_, int block, int blocks, cudaStream_t st) {
      auto* r = static_cast<ProgressRelay*>(ctx);
      h3_progress_event ev = r->base;
      ev.stage = H3_STAGE_BLOCK, ev.step = step, ev.steps = steps_, ev.block = block, ev.blocks = blocks, ev.cuda_stream = st;
      r->fn(r->ctx, &ev);
    };
    dit_progress.on_step_x0 = [](void* ctx, int step, int steps_, const float* denoised, bool is_device,
                                 int vt, int vh, int vw, double step_ms, cudaStream_t st) {
      auto* r = static_cast<ProgressRelay*>(ctx);
      r->base.dit_ms = (r->base.dit_ms < 0.0 ? 0.0 : r->base.dit_ms) + step_ms;
      h3_progress_event ev = r->base;
      ev.stage = H3_STAGE_STEP_X0, ev.step = step, ev.steps = steps_, ev.video_t = vt, ev.video_h = vh, ev.video_w = vw;
      ev.stage_ms = step_ms, ev.denoised = denoised, ev.is_device = is_device ? 1 : 0, ev.cuda_stream = st;
      r->fn(r->ctx, &ev);
    };
    e.model.progress = &dit_progress;
  };
  ScopeGuard detach_progress{[&] { e.model.progress = nullptr; }};
  std::unique_ptr<model::hessian::Capture> hessian_cap;
  if (!e.options.capture_hessians.empty()) {
    model::hessian::CaptureConfig hcfg{
        .out_dir = e.options.capture_hessians,
        .layers = model::default_dit_layers(model::block_count),
        .scales_filename = "h3-act-scales.safetensors",
    };
    hessian_cap = std::make_unique<model::hessian::Capture>(hcfg);
    e.model.hessian_capture = hessian_cap.get();
    log("hessian", std::format("capturing 200 DiT layers -> {} (vram={:.0f} MiB)",
                               e.options.capture_hessians.string(), double(hessian_cap->vram_bytes()) / (1024.0 * 1024.0)));
  }
  ScopeGuard detach_hessian{[&] { e.model.hessian_capture = nullptr; }};

  if (!s.wplan.is_windowed()) {
    const std::size_t stage_bytes =
        (staged || in.request || !s.request.dwd_adapter.empty())
            ? 0
            : ensure_codecs(e).decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w,
                                                    s.request.audio_t, s.eff_pack.audio_mode);
    model::prepare(e.model, s.request, s.eff_attn, stage_bytes, e.stream);
    CUDA_CHECK(cudaStreamSynchronize(e.stream));
    out.restore_ms = since_ms(mark);
    attach_progress(s.request.layout.rows, std::max(1, int(s.request.sigmas.size()) - 1));
    mark = Clock::now();
    e.result = model::render(e.model, s.request, s.eff_attn, e.stream);
  } else {
    plan::Settings win_attn = s.eff_attn;
    win_attn.reuse_blocks = 0, win_attn.reuse_adaptive = false;
    if (win_attn.step_cache == plan::StepCache::reuse) win_attn.step_cache = plan::StepCache::off;
    model::prepare(e.model, model::make_window_request(s.wpacked.base_request, s.ctx_windows), win_attn, 0, e.stream);
    CUDA_CHECK(cudaStreamSynchronize(e.stream));
    out.restore_ms = since_ms(mark);
    attach_progress(s.ctx_windows[0].layout.rows, std::max(1, int(s.wpacked.base_request.sigmas.size()) - 1));
    mark = Clock::now();
    e.result = model::render_windowed(e.model, s.wpacked.base_request, s.ctx_windows, win_attn, e.stream);
  }
  out.sample_ms = since_ms(mark);
  if (hessian_cap) {
    gpu::sync_download(e.stream);
    hessian_cap->finalize();
    log("hessian", std::format("finalized Hessians in {}", e.options.capture_hessians.string()));
  }
  s.dit_peak_bytes = e.model.heap.mapped() + e.model.branch_heap.mapped() + e.model.arena.capacity();
}

void decode_outputs(h3_engine& e, RenderState& s, h3_outputs& out) {
  if (e.staged_lifecycle && e.model.heap.used() > 0) unload_dit(e, "staged_decode");
  Codecs& codecs = ensure_codecs(e);
  const std::size_t decode_scratch =
      e.result.dwd_frames.empty()
          ? codecs.decode_scratch_bytes(s.request.video_t, s.request.video_h, s.request.video_w, s.request.audio_t, s.eff_pack.audio_mode)
          : ((s.eff_pack.audio_mode == AudioMode::generate && s.request.audio_t > 0) ? (std::size_t(512) << 20) : 0);
  if (decode_scratch > e.model.arena.capacity())
    ensure_vram(e, decode_scratch, std::size_t(256) << 20, "decode_vram");
  if (s.relay.fn) {
    s.relay.base.dit_ms = e.result.refiner_ms + std::accumulate(e.result.step_ms.begin(), e.result.step_ms.end(), 0.0);
    s.relay.emit(H3_STAGE_DECODE_START);
  }
  const auto mark = Clock::now();
  {
    perf::Range nvtx_vae("vae_decode");
    e.decoded = codecs.decode(e.result, s.request, s.eff, s.geometry, e.model.arena, e.stream, s.eff_pack.audio_mode);
  }
  out.decode_ms = since_ms(mark);
  if (s.relay.fn) {
    s.relay.base.decode_ms = out.decode_ms;
    if (!e.decoded.frames.empty() && e.decoded.frame_count > 0 && e.decoded.width > 0 && e.decoded.height > 0) {
      const int idx = e.decoded.frame_count / 2;
      const std::size_t fbytes = std::size_t(e.decoded.width) * std::size_t(e.decoded.height) * 3;
      if (std::size_t(idx + 1) * fbytes <= e.decoded.frames.size()) {
        s.relay.base.decoded_rgb = e.decoded.frames.data() + std::size_t(idx) * fbytes;
        s.relay.base.decoded_w = e.decoded.width, s.relay.base.decoded_h = e.decoded.height;
      }
    }
    s.relay.emit(H3_STAGE_DECODE_DONE, out.decode_ms);
  }
  out.frames = e.decoded.frames.empty() ? nullptr : e.decoded.frames.data();
  out.frame_count = e.decoded.frame_count, out.width = e.decoded.width, out.height = e.decoded.height;
  out.audio = e.decoded.audio.empty() ? nullptr : e.decoded.audio.data();
  out.audio_samples = int(e.decoded.audio.size() / 2), out.audio_rate = e.decoded.audio_rate;
}

}

h3_engine* open(const char* const* pairs, int count, h3_progress_fn progress_fn, void* progress_ctx) {
  const auto start = Clock::now();
  auto e = std::make_unique<h3_engine>();
  e->options = parse_options(pairs, count, {});
  e->progress_fn = progress_fn, e->progress_ctx = progress_ctx;
  require_free_vram(e->options.device);
  check_device_select(cudaSetDevice(e->options.device), e->options.device, "cudaSetDevice", __FILE__, __LINE__);
  e->gpu_name = short_gpu_name(e->options.device);
  e->model.profile = pick_profile(gpu::read(e->options.device), e->options);
  CUDA_CHECK(cudaStreamCreate(&e->stream));
  e->model.plan = plan::open(effective_attention(e->options));
  e->staged_lifecycle = compute_staged_lifecycle(e->options, e->model.profile, 0);
  if (e->staged_lifecycle) {
    prepare_deferred_dit(*e);
    log("lifecycle", "staged RAM lifecycle active: deferring DiT load until after Stage 1 encode");
  } else {
    load_weights(*e);
    if (e->options.is_preload_codecs) ensure_codecs(*e);
  }
  if (e->options.preview != PreviewMode::on && !progress_fn) write_banner(*e, since_ms(start) / 1000);
  return e.release();
}

bool needs_weight_reload(bool is_ready, const Options& cur, const Options& next, const gpu::Precision& cur_precision,
                         const gpu::Precision& next_precision, const std::vector<lora::File>& cur_eff,
                         const std::vector<lora::File>& next_eff) {
  return !is_ready || next.checkpoint != cur.checkpoint || next.device != cur.device ||
         next.dwd_adapter != cur.dwd_adapter ||
         next.vram_budget != cur.vram_budget || next.act_scales != cur.act_scales ||
         next.hessians != cur.hessians || next.is_nvfp4_hadamard != cur.is_nvfp4_hadamard ||
         next_precision.weights != cur_precision.weights ||
         !same(loras_with(next_eff, lora::Apply::fold), loras_with(cur_eff, lora::Apply::fold));
}

void set(h3_engine& e, const char* const* pairs, int count) {
  const Options next = parse_options(pairs, count, e.options);
  if (next.device != e.options.device) require_free_vram(next.device);
  check_device_select(cudaSetDevice(next.device), next.device, "cudaSetDevice", __FILE__, __LINE__);
  const gpu::Profile profile = pick_profile(gpu::read(next.device), next);

  const std::vector<lora::File> next_eff = resolved_loras(next, profile, has_dit_adapter_tensors(next.dwd_adapter));
  const std::vector<lora::File> cur_eff = resolved_loras(e.options, e.model.profile, has_dit_adapter_tensors(e.options.dwd_adapter));

  const bool device_changed = next.device != e.options.device;
  const bool is_reload =
      needs_weight_reload(e.is_ready, e.options, next, e.model.profile.precision, profile.precision, cur_eff, next_eff);
  const bool is_rebranch = !same(loras_with(next_eff, lora::Apply::branch), loras_with(cur_eff, lora::Apply::branch));
  const bool is_replan = !(effective_attention(next) == effective_attention(e.options));
  const bool is_recodecs = !same_codecs(next, e.options);
  const bool is_preload_changed = next.is_preload_codecs != e.options.is_preload_codecs;
  const bool is_ref_lora_changed = next.codec_opsd.is_enabled != e.options.codec_opsd.is_enabled ||
                                   next.codec_opsd.lora != e.options.codec_opsd.lora ||
                                   next.codec_opsd.lora_strength != e.options.codec_opsd.lora_strength;
  const bool is_recache = is_recodecs || identity_of(next) != identity_of(e.options);
  const bool next_staged = (is_reload || is_recodecs)
                               ? compute_staged_lifecycle(next, profile, engine_held_host_bytes(e))
                               : e.staged_lifecycle;

  const Options before = e.options;
  const gpu::Profile prev_profile = e.model.profile;
  const std::string prev_gpu = e.gpu_name;
  const bool prev_staged = e.staged_lifecycle;
  bool switched_device = false, replaced_plan = false;

  try {
    e.model.profile = profile;
    e.staged_lifecycle = next_staged;
    if (device_changed) {
      switch_device_and_plan(e, before.device, next.device, effective_attention(next));
      switched_device = replaced_plan = true;
    } else {
      if (is_replan) { plan::close(e.model.plan); e.model.plan = plan::open(effective_attention(next)); replaced_plan = true; }
      if (is_recodecs) e.codecs.reset();
    }
    e.options = next, e.model.vram_budget = next.vram_budget;
    if (is_reload) {
      if (next_staged) {
        unload_dit(e);
        prepare_deferred_dit(e);
      } else {
        load_weights(e);
      }
    } else {
      if (e.model.heap.used() > 0) {
        if (is_rebranch) { e.stack = lora::open(next_eff, model::linears()); model::attach_branches(e.model, e.stack, e.stream); }
        if (is_ref_lora_changed) load_ref_lora(e);
      } else if (!next_staged) {
        load_weights(e);
      }
      if (is_recache) e.cache = make_cache(e);
    }
    if (!next_staged) {
      if (!is_recodecs && is_preload_changed) {
        if (e.codecs) e.codecs->configure(e.options.vram_budget, e.options.is_preload_codecs);
        else if (e.options.is_preload_codecs) ensure_codecs(e);
      } else if (is_recodecs && e.options.is_preload_codecs) {
        ensure_codecs(e);
      }
    }
  } catch (...) {
    e.options = before, e.model.vram_budget = before.vram_budget, e.model.profile = prev_profile, e.gpu_name = prev_gpu;
    e.staged_lifecycle = prev_staged;
    if (is_reload) e.is_ready = false;
    try {
      if (switched_device) switch_device_and_plan(e, next.device, before.device, effective_attention(before));
      else if (replaced_plan) { plan::close(e.model.plan); e.model.plan = plan::open(effective_attention(before)); }
    } catch (...) { e.is_ready = false; }
    throw;
  }
}

void render(h3_engine& e, const h3_inputs& in, h3_outputs& out) {
  if (!e.is_ready) throw std::runtime_error("the engine has no weights loaded: the last h3_set failed, set valid options again");
  check_inputs(in);
  CUDA_CHECK(cudaSetDevice(e.options.device));
  const auto start = Clock::now();
  out = {};
  perf::state().reset();

  RenderState s;
  s.eff = in, s.eff_pack = e.options.pack, s.eff_attn = effective_attention(e.options);
  if (s.eff.frames == 0 && (e.model.weights.pdd_steps > 1 || !e.model.weights.has_audio)) s.eff.frames = 1;
  if (s.eff.cfg_scale <= 0.f && e.options.cfg_scale > 0.f) s.eff.cfg_scale = e.options.cfg_scale;
  if (!s.eff.prompt_neg && !e.options.prompt_neg.empty()) s.eff.prompt_neg = e.options.prompt_neg.c_str();
  if (s.eff_pack.audio_mode == AudioMode::forced && !s.eff.audio && !e.options.has_explicit_audio_mode) s.eff_pack.audio_mode = AudioMode::generate;
  if (s.eff_pack.audio_mode == AudioMode::none) s.eff.audio = nullptr, s.eff.audio_samples = s.eff.audio_rate = s.eff.audio_channels = 0;

  if (e.progress_fn) {
    s.relay.fn = e.progress_fn, s.relay.ctx = e.progress_ctx;
    auto& b = s.relay.base;
    b.steps = e.options.pack.knots.size() > 1 ? int(e.options.pack.knots.size()) - 1 : 6;
    b.blocks = b.total_blocks = model::block_count, b.resident_blocks = e.model.resident_blocks;
    b.is_spark = s.eff_attn.variant == plan::Variant::spark ? 1 : 0, b.spark_topk = s.eff_attn.topk;
    b.cc = e.model.profile.facts.cc, b.gpu_name = e.gpu_name.c_str(), b.quant = quant_label(e.model.profile.precision);
    b.vram_budget = e.options.vram_budget, b.encode_ms = b.dit_ms = b.decode_ms = -1.0, b.cuda_stream = e.stream;
  }

  encode_and_pack(e, s, out);
  run_dit(e, s, in, out);
  if (!in.request) decode_outputs(e, s, out);

  out.peak_bytes = std::max(s.dit_peak_bytes, e.model.heap.mapped() + e.model.branch_heap.mapped() + e.model.arena.capacity());
  if (e.model.profile.residency == gpu::Residency::park) park_heaps(e);

  out.latent = e.result.video.empty() ? nullptr : e.result.video.data(), out.latent_floats = e.result.video.size();
  out.step_ms = e.result.step_ms.empty() ? nullptr : e.result.step_ms.data(), out.steps = int(e.result.step_ms.size());

  const double dit_ms = e.result.refiner_ms + std::accumulate(e.result.step_ms.begin(), e.result.step_ms.end(), 0.0);
  const double total_ms = since_ms(start);
  if (!in.request && !s.relay.fn) {
    log("stages", std::format("prompt_ms={:.1f} sheet_ms={:.1f} keyframe_ms={:.1f} guide_ms={:.1f} sound_ms={:.1f} pack_ms={:.1f} "
                              "restore_ms={:.1f} sample_ms={:.1f} decode_ms={:.1f}",
                              s.prompt_ms, s.sheet_ms, s.keyframe_ms, s.guide_ms, s.sound_ms, out.pack_ms, out.restore_ms, out.sample_ms, out.decode_ms));
  }
  if (s.relay.fn) { s.relay.base.dit_ms = dit_ms; s.relay.emit(H3_STAGE_DONE, total_ms); }

  const int frames = vae::Decoder::output_frames(s.request.video_t);
  RenderLine line{.name = s.name, .output_s = frames <= 1 ? 0.0 : frames / 24.0,
                  .megapixels = double(s.request.video_h) * 16 * s.request.video_w * 16 / (1024.0 * 1024.0),
                  .total_s = total_ms / 1000, .dit_s = dit_ms / 1000, .encode_s = {}, .decode_s = {}, .joules = {}, .frames = frames};
  if (!in.request) line.encode_s = out.encode_ms / 1000, line.decode_s = out.decode_ms / 1000, line.vae = e.decoded.vae_label;
  write_text(render_line(line));
  perf::state().emit(model::block_count - e.model.resident_blocks, model::block_count,
                     in.request ? 0.0 : out.encode_ms, dit_ms, in.request ? 0.0 : out.decode_ms, total_ms);
}

void free_vram(h3_engine& e) {
  CUDA_CHECK(cudaSetDevice(e.options.device));
  if (e.stream) CUDA_CHECK(cudaStreamSynchronize(e.stream));
  if (e.staged_lifecycle || e.model.stream_pieces.staged) unload_dit(e, "free_vram");
  else park_heaps(e);
  e.codecs.reset();
  if (e.stream) CUDA_CHECK(cudaStreamSynchronize(e.stream));
}

void quantize_checkpoint(const char* const* options, int count, const char* out_path, h3_progress_fn fn, void* ctx) {
  if (!out_path || !*out_path) throw std::runtime_error("h3_quantize_checkpoint: out_path must not be empty");
  const Options opts = parse_options(options, count, {});
  check_file(opts.checkpoint, "checkpoint");
  for (const lora::File& lf : opts.loras) check_file(lf.path, "LoRA");
  if (!opts.dwd_adapter.empty()) check_file(opts.dwd_adapter, "DWD adapter");
  require_free_vram(opts.device);
  check_device_select(cudaSetDevice(opts.device), opts.device, "cudaSetDevice", __FILE__, __LINE__);
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, opts.device));
  cudaStream_t stream = nullptr;
  CUDA_CHECK(cudaStreamCreate(&stream));
  ScopeGuard destroy_stream{[&] { if (stream) cudaStreamDestroy(stream); }};
  const bool dwd_has_dit = has_dit_adapter_tensors(opts.dwd_adapter);
  const std::vector<lora::File> eff_loras = effective_loras(opts, dwd_has_dit);
  for (const lora::File& lf : eff_loras) {
    if (lf.apply == lora::Apply::branch) {
      throw std::runtime_error("tela quantize folds LoRAs into exported weights; drop ':branch' from --lora " +
                               lf.path.filename().string());
    }
  }
  const lora::Stack stack = lora::open(eff_loras, model::linears());
  model::W4A4LoadOptions w4a4_opts{
      .act_scales = opts.act_scales, .hessians_dir = opts.hessians,
      .fold_loras = loras_with(eff_loras, lora::Apply::fold),
      .adapter_overlay = dwd_has_dit ? opts.dwd_adapter : fs::path{}, .vram_budget = opts.vram_budget,
      .nvfp4_hadamard = opts.is_nvfp4_hadamard,
      .on_calibrate = make_calibrate_cb(fn, ctx, prop.major * 10 + prop.minor, parse::clean_gpu_name(prop.name),
                                        opts.quantize_format == linear::Format::nvfp4 ? "NVFP4" : "W4A4",
                                        opts.vram_budget, stream, fs::path(out_path).filename().string()),
  };
  if (opts.quantize_format == linear::Format::nvfp4)
    model::export_self_contained_nvfp4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
  else
    model::export_self_contained_w4a4(opts.checkpoint, stack, out_path, stream, w4a4_opts);
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

}
