#include "models/h3/dit_graph.h"
#include "models/h3/dit_weights_internal.h"

#include "core/bump.h"
#include "core/check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/math.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"

#include <cuda_fp16.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace h3::model {
namespace detail {
namespace {

using linear::Format;

constexpr std::string_view k_quant_text = R"({"format": "int8_tensorwise", "convrot": true, "convrot_groupsize": 256})";
constexpr std::int64_t k_adaln_rows = 6 * modalities * hidden;
constexpr std::size_t k_pin_headroom_bytes = std::size_t(512) << 20;

void upload_linear_stored(const Load& l, const lora::Linear& linear, Format stored, linear::Weight& dst) {
  const std::string rel = strip_diffusion_prefix(linear.key);
  const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
  const TensorView& codes = res.file->at(res.name);
  if (stored == Format::bf16 && codes.dtype != Dtype::bf16) {
    const std::size_t count = std::size_t(linear.rows) * linear.cols;
    std::vector<__nv_bfloat16> converted(count);
    read_into(*res.file, res.name, converted.data(), count);
    upload(l, dst.codes, converted.data(), count * sizeof(__nv_bfloat16));
  } else {
    upload(l, dst.codes, codes.data, codes.bytes);
  }
  if (dst.scale) {
    const TensorView& scale = res.file->at(res.name + "_scale");
    upload(l, dst.scale, scale.data, scale.bytes);
  }
}

linear::Weight load_linear(const Load& l, const lora::Linear& linear, Format target) {
  const Format stored = check_linear(l, linear);
  const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, linear.key) > 0;
  const bool is_copy = !is_patched && stored == target;
  linear::Weight in = wrap_weight(is_copy ? l.alloc(linear::weight_bytes(stored, linear.rows, linear.cols)) : l.stage,
                                  stored, linear.rows, linear.cols);
  upload_linear_stored(l, linear, stored, in);
  if (is_copy) return in;
  linear::dequantize_weight(stored, in, l.values, l.stream);
  const std::vector<lora::Factors> factors = lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream);
  lora::fold(l.values, linear.rows, linear.cols, factors, l.stream);
  const linear::Weight out = wrap_weight(l.alloc(linear::weight_bytes(target, linear.rows, linear.cols)), target, linear.rows, linear.cols);
  linear::quantize_weight(target, l.values, is_patched ? std::optional<std::uint64_t>(lora::seed_of(linear.key)) : std::nullopt,
                          out, l.stream);
  return out;
}

void load_refiner_pinned(Model& model, const Load& l, const std::vector<lora::Linear>& linears,
                         std::size_t& refiner_idx, void* out_stage) {
  using bf16 = __nv_bfloat16;
  Bump measure = Bump::measure();
  std::size_t idx = refiner_idx;
  for (int i = 0; i < refiner_block_count; ++i) {
    measure.alloc<bf16>(hidden);
    measure.alloc<bf16>(hidden);
    measure.alloc<bf16>(head_dim);
    measure.alloc<bf16>(head_dim);
    for (int j = 0; j < 4; ++j, ++idx)
      measure.alloc<std::byte>(linear::weight_bytes(Format::bf16, linears[idx].rows, linears[idx].cols));
  }
  model.refiner_pinned = try_pin(measure.bytes(), k_pin_headroom_bytes);
  Bump host = Bump::over(model.refiner_pinned->data(), model.refiner_pinned->size());
  auto alloc_host = [&](std::size_t b) { return host.alloc<std::byte>(b); };
  auto copy_tensor_to_host = [&](const std::string& name, std::initializer_list<std::int64_t> shape) -> const bf16* {
    const ResolvedTensor res = resolve_tensor(l, name);
    const TensorView& view = ::h3::expect_float(*res.file, res.name, shape);
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
    std::byte* dst = alloc_host(count * sizeof(bf16));
    if (view.dtype == Dtype::bf16) std::memcpy(dst, view.data, view.bytes);
    else read_into(*res.file, res.name, reinterpret_cast<bf16*>(dst), count);
    return reinterpret_cast<const bf16*>(dst);
  };

  for (int i = 0; i < refiner_block_count; ++i) {
    const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
    RefinerBlock& block = model.weights.refiner[i];
    block.norm1 = copy_tensor_to_host(at + "norm1.weight", {hidden});
    block.norm2 = copy_tensor_to_host(at + "norm2.weight", {hidden});
    block.q_norm = copy_tensor_to_host(at + "attn.q_norm.weight", {head_dim});
    block.k_norm = copy_tensor_to_host(at + "attn.k_norm.weight", {head_dim});
    for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2}) {
      const lora::Linear& lin = linears[refiner_idx++];
      const Format stored = check_linear(l, lin);
      const std::string rel = strip_diffusion_prefix(lin.key);
      const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key) > 0;
      const std::size_t bytes = linear::weight_bytes(Format::bf16, lin.rows, lin.cols);
      std::byte* dst = alloc_host(bytes);
      if (!is_patched && stored == Format::bf16) {
        const ResolvedTensor res = resolve_tensor(l, rel + ".weight");
        const TensorView& codes = res.file->at(res.name);
        if (codes.dtype == Dtype::bf16) std::memcpy(dst, codes.data, codes.bytes);
        else read_into(*res.file, res.name, reinterpret_cast<bf16*>(dst), std::size_t(lin.rows) * lin.cols);
      } else {
        load_folded_fp32(l, lin);
        const linear::Weight dev_out = wrap_weight(out_stage, Format::bf16, lin.rows, lin.cols);
        linear::quantize_weight(Format::bf16, l.values,
                                is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt,
                                dev_out, l.stream);
        CUDA_CHECK(cudaMemcpyAsync(dst, dev_out.codes, bytes, cudaMemcpyDeviceToHost, l.stream));
        gpu::sync_download(l.stream);
      }
      *weight = wrap_weight(dst, Format::bf16, lin.rows, lin.cols);
    }
  }
}

}

std::string_view detect_root(const Safetensors& file) {
  return file.has("adaln_t_table") ? std::string_view("") : detail::root;
}

std::string_view detect_overlay_root(const Safetensors& file) {
  for (const std::string& name : file.names()) {
    if (name.starts_with(detail::root)) return detail::root;
    if (name.starts_with("diffusion_model.")) return "diffusion_model.";
  }
  return "";
}

std::string strip_diffusion_prefix(std::string_view key) {
  constexpr std::string_view pfx = "diffusion_model.";
  return std::string(key.starts_with(pfx) ? key.substr(pfx.size()) : key);
}

Load make_load(const std::filesystem::path& checkpoint, const Safetensors& file, const lora::Stack& stack,
               Heap& heap, cudaStream_t stream, const std::filesystem::path& adapter_overlay,
               std::optional<Safetensors>& overlay_owner, ::h3::PinnedUploader* uploader) {
  if (!adapter_overlay.empty()) overlay_owner.emplace(adapter_overlay);
  Load l{
      .path = checkpoint,
      .file = file,
      .stack = stack,
      .heap = heap,
      .stream = stream,
      .uploader = uploader,
      .root = detect_root(file),
      .overlay_path = overlay_owner ? &adapter_overlay : nullptr,
      .overlay = overlay_owner ? &*overlay_owner : nullptr,
      .overlay_root = overlay_owner ? detect_overlay_root(*overlay_owner) : std::string_view(""),
  };
  check_counts(l);
  return l;
}

ResolvedTensor resolve_tensor(const Load& l, std::string_view rel_name, bool count_hit) {
  if (l.overlay != nullptr) {
    std::string oname = std::string(l.overlay_root) + std::string(rel_name);
    if (l.overlay->has(oname)) {
      if (count_hit) ++l.overlay_hits;
      return {l.overlay, l.overlay_path, std::move(oname)};
    }
  }
  return {&l.file, &l.path, std::string(l.root) + std::string(rel_name)};
}

bool has_tensor(const Load& l, std::string_view rel_name) {
  if (l.overlay != nullptr && l.overlay->has(std::string(l.overlay_root) + std::string(rel_name))) return true;
  return l.file.has(std::string(l.root) + std::string(rel_name));
}

void upload(const Load& l, void* to, const void* from, std::size_t bytes) {
  if (l.uploader) l.uploader->upload(to, from, bytes, l.stream);
  else CUDA_CHECK(cudaMemcpyAsync(to, from, bytes, cudaMemcpyHostToDevice, l.stream));
}

void drain_uploader(const Load& l) {
  if (l.uploader) l.uploader->drain();
}

const float* upload_adaln_bias(const Load& l, const std::string& name, std::int64_t count) {
  const ResolvedTensor res = resolve_tensor(l, name);
  ::h3::expect_float(*res.file, res.name, {count});
  std::vector<float> values(static_cast<std::size_t>(count));
  read_into(*res.file, res.name, values.data(), static_cast<std::size_t>(count));
  for (std::int64_t i = 0; i < count; ++i) values[i] = __bfloat162float(__float2bfloat16_rn(values[i]));
  void* to = l.alloc(static_cast<std::size_t>(count) * sizeof(float));
  CUDA_CHECK(cudaMemcpyAsync(to, values.data(), static_cast<std::size_t>(count) * sizeof(float), cudaMemcpyHostToDevice,
                             l.stream));
  return static_cast<const float*>(to);
}

linear::Weight wrap_weight(void* memory, Format format, int rows, int cols) {
  const std::size_t scales = linear::weight_bytes(format, rows, 0);
  const std::size_t codes = linear::weight_bytes(format, rows, cols) - scales;
  auto* bytes = static_cast<std::byte*>(memory);
  return {.codes = bytes, .scale = scales ? reinterpret_cast<float*>(bytes + codes) : nullptr, .rows = rows, .cols = cols};
}

Format check_linear(const Load& l, const lora::Linear& linear) {
  const std::string rel = strip_diffusion_prefix(linear.key);
  const ResolvedTensor res = resolve_tensor(l, rel + ".weight", false);
  const std::string stem = res.name.substr(0, res.name.size() - std::string_view(".weight").size());
  const std::int64_t shape[2] = {linear.rows, linear.cols};
  const Dtype dtype = res.file->at(res.name).dtype;
  if (dtype == Dtype::bf16 || dtype == Dtype::f16 || dtype == Dtype::f32) {
    ::h3::expect_float(*res.file, res.name, shape);
    return Format::bf16;
  }
  ::h3::expect_tensor(*res.file, res.name, Dtype::i8, shape);
  ::h3::expect_tensor(*res.file, stem + ".weight_scale", Dtype::f32, {linear.rows, 1});
  const TensorView& quant = res.file->at(stem + ".comfy_quant");
  if (std::string_view(reinterpret_cast<const char*>(quant.data), quant.bytes) != k_quant_text)
    throw std::runtime_error(res.path->string() + ": " + stem + ".comfy_quant is not " + std::string(k_quant_text));
  return Format::int8;
}

void check_counts(const Load& l) {
  const std::pair<std::string_view, int> counts[] = {{"blocks.", block_count}, {"token_refiner.blocks.", refiner_block_count}};
  for (const auto& [name, count] : counts) {
    const std::string extra = std::string(l.root) + std::string(name) + std::to_string(count) + ".";
    for (const std::string& tensor : l.file.names())
      if (tensor.starts_with(extra))
        throw std::runtime_error(l.path.string() + ": " + tensor + ": the model has " + std::to_string(count) + " of '" +
                                 std::string(name) + "'");
  }
}

void load_folded_fp32(const Load& l, const lora::Linear& linear) {
  const Format stored = check_linear(l, linear);
  linear::Weight in = wrap_weight(l.stage, stored, linear.rows, linear.cols);
  upload_linear_stored(l, linear, stored, in);
  linear::dequantize_weight(stored, in, l.values, l.stream);
  const std::vector<lora::Factors> factors = lora::read_factors(l.stack, lora::Apply::fold, linear.key, l.factors, l.stream);
  if (!factors.empty()) lora::fold(l.values, linear.rows, linear.cols, factors, l.stream);
}

std::size_t block_header_bytes() {
  std::size_t off = 0;
  auto add = [&](std::size_t b) { off = round_up(off, std::size_t(256)) + b; };
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(hidden) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  add(std::size_t(head_dim) * sizeof(__nv_bfloat16));
  add(std::size_t(k_adaln_rows) * curve_dim * sizeof(__nv_bfloat16));
  add(std::size_t(k_adaln_rows) * sizeof(float));
  return off;
}

void load_block_header(const Load& l, int i, Block& block) {
  using bf16 = __nv_bfloat16;
  const std::string at = "blocks." + std::to_string(i) + ".";
  block.norm1 = upload<bf16>(l, at + "norm1.weight", {hidden});
  block.norm2 = upload<bf16>(l, at + "norm2.weight", {hidden});
  block.q_norm = upload<bf16>(l, at + "attn.q_norm.weight", {head_dim});
  block.k_norm = upload<bf16>(l, at + "attn.k_norm.weight", {head_dim});
  block.adaln = upload<bf16>(l, at + "adaln_proj.linear.weight", {k_adaln_rows, curve_dim});
  block.adaln_bias = upload_adaln_bias(l, at + "adaln_proj.linear.bias", k_adaln_rows);
}

void finish_block(Model& model, Load& l, int i, std::byte* stage_buf) {
  Weights& w = model.weights;
  w.block_bytes[i] = model.heap.used() - w.block_offset[i];
  if (l.block_stage) {
    CUDA_CHECK(cudaMemcpyAsync(model.heap.host_mut_at(w.block_offset[i]), stage_buf, w.block_bytes[i],
                               cudaMemcpyDeviceToHost, l.stream));
    gpu::sync_download(l.stream);
    w.blocks[i] = rebase_block(w.blocks[i], std::uintptr_t(stage_buf), model.heap.base_address() + w.block_offset[i]);
    l.block_stage = nullptr;
  }
  os::trim_working_set();
}

int pick_resident_blocks(std::size_t effective_budget_bytes, std::size_t non_block_bytes,
                         const std::array<std::size_t, block_count>& aligned_block_bytes,
                         std::size_t max_block_raw, std::size_t scratch_full, std::size_t scratch_stream) {
  std::size_t total_blocks = 0;
  for (std::size_t b : aligned_block_bytes) total_blocks += b;
  const std::size_t estimated_arena = effective_budget_bytes <= (std::size_t(18) << 30)
                                          ? (std::size_t(3277) << 20)
                                          : (std::size_t(1536) << 20);
  if (non_block_bytes + total_blocks + std::max(estimated_arena, scratch_full) <= effective_budget_bytes)
    return block_count;
  const std::size_t ring_2slot = 2 * round_up(max_block_raw, std::size_t(256));
  const std::size_t reserve = std::max(estimated_arena + ring_2slot, scratch_stream);
  std::size_t acc = non_block_bytes;
  int resident = 0;
  for (int i = 0; i < block_count; ++i) {
    if (acc + aligned_block_bytes[i] + reserve > effective_budget_bytes) break;
    acc += aligned_block_bytes[i];
    resident = i + 1;
  }
  return resident;
}

bool should_use_low_pin_tail(std::size_t total_logical_bytes, std::size_t tail_bytes) {
  if (tail_bytes == 0) return false;
  if (const std::string lim = os::env_var("H3_HOST_PIN_LIMIT_MB"); !lim.empty()) {
    const long long mb = std::strtoll(lim.c_str(), nullptr, 10);
    if (mb > 0) return tail_bytes > (std::size_t(mb) << 20);
  }
#ifdef _WIN32
  constexpr std::size_t k_max_tail_pin = std::size_t(12) << 30;
#else
  constexpr std::size_t k_max_tail_pin = std::size_t(24) << 30;
#endif
  if (tail_bytes > k_max_tail_pin) return true;
  const std::size_t total_ram = os::host_mem_total_bytes();
  const std::size_t avail_ram = os::host_mem_available_bytes();
  if (total_ram > 0 && total_logical_bytes + (std::size_t(16) << 30) > total_ram) return true;
  if (avail_ram > 0 && tail_bytes + (std::size_t(8) << 30) > avail_ram) return true;
  return false;
}

}

PddConfig parse_pdd_config(std::string_view config_json, std::int64_t video_out_rows) {
  PddConfig out;
  if (!config_json.empty()) {
    const nlohmann::json root = nlohmann::json::parse(config_json);
    const nlohmann::json* node = &root;
    if (root.is_object() && root.contains("transformer") && root.at("transformer").is_object())
      node = &root.at("transformer");
    if (node->is_object()) {
      if (node->contains("pdd_steps") && !node->at("pdd_steps").is_null())
        out.steps = node->at("pdd_steps").get<int>();
      if (node->contains("pdd_sigmas") && node->at("pdd_sigmas").is_array())
        for (const auto& v : node->at("pdd_sigmas")) out.sigmas.push_back(v.get<float>());
    }
  }
  if (out.steps < 1) throw std::runtime_error("pdd: pdd_steps must be at least 1");
  if (out.steps == 1 && out.sigmas.size() >= 3) out.steps = int(out.sigmas.size()) - 1;
  if (video_out_rows > 0) {
    if (video_out_rows % video_in != 0)
      throw std::runtime_error("pdd: final_layer.video_out rows (" + std::to_string(video_out_rows) +
                               ") is not a multiple of " + std::to_string(video_in));
    const int inferred = int(video_out_rows / video_in);
    if (out.steps == 1 && inferred > 1) out.steps = inferred;
    else if (inferred != out.steps)
      throw std::runtime_error("pdd: metadata pdd_steps (" + std::to_string(out.steps) +
                               ") disagrees with final_layer.video_out rows (" + std::to_string(video_out_rows) + ")");
  }
  if (!out.sigmas.empty()) {
    if (int(out.sigmas.size()) != out.steps + 1)
      throw std::runtime_error("pdd: pdd_sigmas has " + std::to_string(out.sigmas.size()) +
                               " values, need pdd_steps + 1 (" + std::to_string(out.steps + 1) + ")");
    for (std::size_t i = 1; i < out.sigmas.size(); ++i)
      if (!(out.sigmas[i] < out.sigmas[i - 1]))
        throw std::runtime_error("pdd: pdd_sigmas must strictly decrease");
  }
  return out;
}

PddSpan pdd_span(std::span<const float> grid, int pdd_steps, float sigma, float sigma_next) {
  if (pdd_steps < 1) throw std::runtime_error("pdd_span: pdd_steps must be positive");
  const int gsz = std::min(pdd_steps + 1, int(grid.size()));
  if (gsz < 2) throw std::runtime_error("pdd_span: grid needs at least 2 sigmas");
  auto nearest = [&](float s) {
    int best = 0;
    float best_d = std::fabs(grid[0] - s);
    for (int k = 1; k < gsz; ++k) {
      const float d = std::fabs(grid[k] - s);
      if (d < best_d) { best_d = d; best = k; }
    }
    return best;
  };
  const int start = std::min(nearest(sigma), pdd_steps - 1);
  const int stop = std::min(std::max(nearest(sigma_next), start + 1), pdd_steps);
  return {start, stop};
}

void blend_pdd_head(std::span<const float> raw, std::size_t stride, std::span<const float> grid,
                    int start, int stop, float* out) {
  if (start < 0 || stop <= start || stride == 0 || std::size_t(stop) * stride > raw.size() ||
      std::size_t(stop) >= grid.size())
    throw std::runtime_error("blend_pdd_head: invalid span or buffer size");
  std::vector<float> weights(static_cast<std::size_t>(stop - start));
  float dt_sum = 0.f;
  for (int k = start; k < stop; ++k) {
    const float dt = grid[k] - grid[k + 1];
    weights[std::size_t(k - start)] = dt;
    dt_sum += dt;
  }
  if (!(dt_sum > 0.f)) throw std::runtime_error("blend_pdd_head: non-positive dt span");
  for (float& w : weights) w /= dt_sum;
  const int first = std::max(start, 1);
  for (std::size_t i = 0; i < stride; ++i) {
    float acc = raw[i];
    for (int k = first; k < stop; ++k)
      acc += weights[std::size_t(k - start)] * raw[std::size_t(k) * stride + i];
    out[i] = acc;
  }
}

namespace {

struct ResidencyPlan {
  std::size_t effective_budget_bytes = 0;
  bool offload_refiner = false;
  std::size_t ref_value_bytes = 0, ref_stage_bytes = 0, ref_factor_bytes = 0, ref_out_bytes = 0;
  std::size_t blk_value_bytes = 0, blk_stage_bytes = 0, blk_factor_bytes = 0;
  bool blk_needs_fold_or_convert = false;
};

void validate_quantized_checkpoint(const std::filesystem::path& checkpoint, const Safetensors& file, const Model& model,
                                   const lora::Stack& stack, const W4A4LoadOptions& w4a4, bool self_contained_w4a4,
                                   bool self_contained_nvfp4) {
  if (has_w4a4_blocks(file) && !self_contained_w4a4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": this file is a W4A4 block sidecar (missing non-block tensors such as model.diffusion_model.adaln_t_table); "
        "export a self-contained INT4 checkpoint via `tela quantize --format int4`");
  }
  if (has_nvfp4_blocks(file) && !self_contained_nvfp4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": this file is an NVFP4 block sidecar (missing non-block tensors such as model.diffusion_model.adaln_t_table); "
        "export a self-contained NVFP4 checkpoint via `tela quantize --format nvfp4`");
  }
  if (!self_contained_w4a4 && !self_contained_nvfp4) return;
  if (self_contained_w4a4 && model.profile.precision.weights != linear::Format::int4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": checkpoint is a pre-quantized self-contained INT4 model; pass --quant dit=w4a8 or --quant dit=w4a4");
  }
  if (self_contained_nvfp4 && model.profile.precision.weights != linear::Format::nvfp4) {
    throw std::runtime_error(
        checkpoint.string() +
        ": checkpoint is a pre-quantized self-contained NVFP4 model; pass --quant dit=nvfp4 or --quant dit=nvfp4a8");
  }
  std::string fold_name;
  for (const lora::File& lf : stack.files)
    if (lf.apply == lora::Apply::fold) { fold_name = lf.path.filename().string(); break; }
  if (fold_name.empty() && !w4a4.fold_loras.empty()) fold_name = w4a4.fold_loras[0].path.filename().string();
  const char* kind_name = self_contained_nvfp4 ? "NVFP4" : "W4A4";
  if (!fold_name.empty()) {
    throw std::runtime_error(
        checkpoint.string() +
        ": :fold LoRAs cannot be applied to a pre-quantized self-contained " + kind_name + " checkpoint; "
        "use :branch instead (e.g. --lora " + fold_name +
        ":1.0:branch) or pass an unquantized INT8/BF16 base checkpoint for :fold");
  }
  if (!w4a4.adapter_overlay.empty()) {
    throw std::runtime_error(
        checkpoint.string() +
        ": adapter overlays (e.g. pi-H3 DWD) cannot be applied to a pre-quantized self-contained " + kind_name +
        " checkpoint; pass the unquantized INT8/BF16 base checkpoint");
  }
}

void load_non_block_weights(const Safetensors& file, const detail::Load& l, Weights& w) {
  using bf16 = __nv_bfloat16;
  w.curve_table = detail::upload<float>(l, "adaln_t_table", {curve_rows, curve_dim});
  w.inv_freq = detail::upload<float>(l, "rope.inv_freq", {rope_freqs});
  w.has_audio = detail::has_tensor(l, "audio_patch_proj.weight");
  {
    const auto cfg_it = file.metadata().find("config");
    const std::string_view cfg_json = (cfg_it != file.metadata().end()) ? std::string_view(cfg_it->second) : std::string_view{};
    const detail::ResolvedTensor vh_res = detail::resolve_tensor(l, "final_layer.video_out.weight", false);
    const TensorView& vh_v = vh_res.file->at(vh_res.name);
    const std::int64_t vh_rows = vh_v.shape.size() == 2 ? vh_v.shape[0] : 0;
    const PddConfig pdd = parse_pdd_config(cfg_json, vh_rows);
    w.pdd_steps = pdd.steps;
    w.pdd_sigmas = pdd.sigmas;
  }
  w.video_patch = detail::upload<bf16>(l, "video_patch_proj.weight", {hidden, video_in});
  w.video_patch_bias = detail::upload<float>(l, "video_patch_proj.bias", {hidden});
  if (w.has_audio) {
    w.audio_patch = detail::upload<bf16>(l, "audio_patch_proj.weight", {hidden, audio_in});
    w.audio_patch_bias = detail::upload<float>(l, "audio_patch_proj.bias", {hidden});
  }
  w.head_norm = detail::upload<bf16>(l, "final_layer.norm.weight", {hidden});
  w.head_adaln = detail::upload<bf16>(l, "final_layer.adaln_proj.linear.weight", {2 * hidden, curve_dim});
  w.head_adaln_bias = detail::upload_adaln_bias(l, "final_layer.adaln_proj.linear.bias", 2 * hidden);
  if (w.pdd_steps <= 1) {
    w.video_head = detail::upload<bf16>(l, "final_layer.video_out.weight", {video_in, hidden});
    w.video_head_bias = detail::upload<float>(l, "final_layer.video_out.bias", {video_in});
  } else {
    const std::size_t one_w = std::size_t(video_in) * hidden, one_b = std::size_t(video_in);
    const std::size_t total_w = std::size_t(w.pdd_steps) * one_w, total_b = std::size_t(w.pdd_steps) * one_b;
    const detail::ResolvedTensor rw = detail::resolve_tensor(l, "final_layer.video_out.weight");
    expect_float(*rw.file, rw.name, {std::int64_t(w.pdd_steps) * video_in, hidden});
    w.video_head_raw_w.resize(total_w);
    read_into(*rw.file, rw.name, w.video_head_raw_w.data(), total_w);
    const detail::ResolvedTensor rb = detail::resolve_tensor(l, "final_layer.video_out.bias");
    expect_float(*rb.file, rb.name, {std::int64_t(w.pdd_steps) * video_in});
    w.video_head_raw_b.resize(total_b);
    read_into(*rb.file, rb.name, w.video_head_raw_b.data(), total_b);

    std::vector<bf16> bank_w(total_w);
    std::vector<float> bank_b(total_b);
    for (int k = 0; k < w.pdd_steps; ++k) {
      for (std::size_t i = 0; i < one_w; ++i) {
        const float val = k == 0 ? w.video_head_raw_w[i] : (w.video_head_raw_w[i] + w.video_head_raw_w[std::size_t(k) * one_w + i]);
        bank_w[std::size_t(k) * one_w + i] = __float2bfloat16_rn(val);
      }
      for (std::size_t i = 0; i < one_b; ++i)
        bank_b[std::size_t(k) * one_b + i] = k == 0 ? w.video_head_raw_b[i] : (w.video_head_raw_b[i] + w.video_head_raw_b[std::size_t(k) * one_b + i]);
    }
    void* dev_w = l.alloc(total_w * sizeof(bf16));
    void* dev_b = l.alloc(total_b * sizeof(float));
    detail::upload(l, dev_w, bank_w.data(), total_w * sizeof(bf16));
    detail::upload(l, dev_b, bank_b.data(), total_b * sizeof(float));
    w.video_head = static_cast<const bf16*>(dev_w);
    w.video_head_bias = static_cast<const float*>(dev_b);
    w.video_head_dyn = static_cast<bf16*>(l.alloc(one_w * sizeof(bf16)));
    w.video_head_dyn_bias = static_cast<float*>(l.alloc(one_b * sizeof(float)));
    log("pdd", std::format("loaded PDD video head bank: steps={} sigmas={} has_audio={}",
                           w.pdd_steps, w.pdd_sigmas.size(), w.has_audio ? "yes" : "no"));
  }
  if (w.has_audio) {
    w.audio_head = detail::upload<bf16>(l, "final_layer.audio_out.weight", {audio_in, hidden});
    w.audio_head_bias = detail::upload<float>(l, "final_layer.audio_out.bias", {audio_in});
  }
  w.refiner_norm = detail::upload<bf16>(l, "token_refiner.final_norm.weight", {hidden});
}

ResidencyPlan plan_dit_residency(const Model& model, const detail::Load& l, const std::vector<lora::Linear>& linears,
                                 const lora::Stack& stack, const W4A4LoadOptions& w4a4, bool self_contained) {
  using linear::Format;
  ResidencyPlan plan;
  std::size_t free_vram = 0, total_vram = 0;
  CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
#ifdef _WIN32
  constexpr std::size_t k_auto_headroom = std::size_t(2816) << 20;
  constexpr std::size_t k_explicit_headroom = std::size_t(768) << 20;
  const std::size_t auto_budget_bytes = free_vram > k_auto_headroom ? free_vram - k_auto_headroom : 0;
  const std::size_t explicit_cap_bytes = free_vram > k_explicit_headroom ? free_vram - k_explicit_headroom : free_vram;
  plan.effective_budget_bytes = w4a4.vram_budget > 0 ? std::min(w4a4.vram_budget, explicit_cap_bytes) : auto_budget_bytes;
#else
  constexpr std::size_t os_headroom = std::size_t(768) << 20;
  const std::size_t auto_budget_bytes = free_vram > os_headroom ? free_vram - os_headroom : free_vram;
  plan.effective_budget_bytes = w4a4.vram_budget > 0 ? std::min(w4a4.vram_budget, auto_budget_bytes) : auto_budget_bytes;
#endif
  plan.offload_refiner = plan.effective_budget_bytes < (std::size_t(18) << 30);

  const std::size_t block_linear_count = std::size_t(block_count) * 4;
  std::size_t branch_vram_bytes = 0;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    branch_vram_bytes += lora::factor_bytes(stack, lora::Apply::branch, linears[i].key);
    if (self_contained && i < block_linear_count) continue;
    const lora::Linear& linear = linears[i];
    const Format stored = detail::check_linear(l, linear);
    const std::size_t vbytes = std::size_t(linear.rows) * linear.cols * sizeof(float);
    const std::size_t sbytes = linear::weight_bytes(stored, linear.rows, linear.cols);
    const std::size_t fbytes = lora::factor_bytes(stack, lora::Apply::fold, linear.key);
    if (i < block_linear_count) {
      plan.blk_value_bytes = std::max(plan.blk_value_bytes, vbytes);
      plan.blk_stage_bytes = std::max(plan.blk_stage_bytes, sbytes);
      plan.blk_factor_bytes = std::max(plan.blk_factor_bytes, fbytes);
      if (fbytes > 0 || stored != model.profile.precision.weights) plan.blk_needs_fold_or_convert = true;
    } else if (fbytes > 0 || stored != Format::bf16) {
      plan.ref_value_bytes = std::max(plan.ref_value_bytes, vbytes);
      plan.ref_stage_bytes = std::max(plan.ref_stage_bytes, sbytes);
      plan.ref_factor_bytes = std::max(plan.ref_factor_bytes, fbytes);
      plan.ref_out_bytes = std::max(plan.ref_out_bytes, linear::weight_bytes(Format::bf16, linear.rows, linear.cols));
    }
  }
  if (branch_vram_bytes > 0) {
    plan.effective_budget_bytes =
        plan.effective_budget_bytes > branch_vram_bytes ? plan.effective_budget_bytes - branch_vram_bytes : 0;
  }
  return plan;
}

struct TailBlockPacker {
  detail::DitTailBacking& tail;
  std::vector<Copy>& copies;
  std::uintptr_t blk_base = 0;
  std::size_t intra = 0;
  std::size_t& mmap_bytes;
  std::size_t& pageable_bytes;

  std::size_t place(std::size_t bytes) {
    intra = round_up(intra, std::size_t(256));
    const std::size_t off = intra;
    intra += bytes;
    return off;
  }

  void append(const std::byte* host_ptr, std::size_t off, std::size_t bytes) {
    if (bytes == 0) return;
    if (!copies.empty() && copies.back().host + copies.back().bytes == host_ptr &&
        copies.back().offset + copies.back().bytes == off) {
      copies.back().bytes += bytes;
    } else {
      copies.push_back({host_ptr, off, bytes});
    }
  }

  std::byte* alloc_pageable(std::size_t bytes) {
    tail.owned_buffers.emplace_back(bytes);
    pageable_bytes += bytes;
    return tail.owned_buffers.back().data();
  }

  const __nv_bfloat16* place_bf16(const detail::Load& l, const std::string& rel_name,
                                  const std::vector<std::int64_t>& shape) {
    const detail::ResolvedTensor res = detail::resolve_tensor(l, rel_name);
    const TensorView& view = ::h3::expect_float(*res.file, res.name, shape);
    std::size_t count = 1;
    for (std::int64_t d : shape) count *= static_cast<std::size_t>(d);
    const std::size_t bytes = count * sizeof(__nv_bfloat16);
    const std::size_t off = place(bytes);
    if (view.dtype == Dtype::bf16) {
      append(view.data, off, view.bytes);
      mmap_bytes += view.bytes;
    } else {
      std::byte* dst = alloc_pageable(bytes);
      read_into(*res.file, res.name, reinterpret_cast<__nv_bfloat16*>(dst), count);
      append(dst, off, bytes);
    }
    return reinterpret_cast<const __nv_bfloat16*>(blk_base + off);
  }
};

void pack_tail_block_header(const detail::Load& l, int i, Block& block, TailBlockPacker& pk) {
  constexpr std::int64_t k_adaln_rows = 6 * modalities * hidden;
  const std::string at = "blocks." + std::to_string(i) + ".";
  block.norm1 = pk.place_bf16(l, at + "norm1.weight", {hidden});
  block.norm2 = pk.place_bf16(l, at + "norm2.weight", {hidden});
  block.q_norm = pk.place_bf16(l, at + "attn.q_norm.weight", {head_dim});
  block.k_norm = pk.place_bf16(l, at + "attn.k_norm.weight", {head_dim});
  block.adaln = pk.place_bf16(l, at + "adaln_proj.linear.weight", {k_adaln_rows, curve_dim});
  const detail::ResolvedTensor res = detail::resolve_tensor(l, at + "adaln_proj.linear.bias");
  ::h3::expect_float(*res.file, res.name, {k_adaln_rows});
  const std::size_t bytes = std::size_t(k_adaln_rows) * sizeof(float);
  std::byte* dst = pk.alloc_pageable(bytes);
  auto* vals = reinterpret_cast<float*>(dst);
  read_into(*res.file, res.name, vals, std::size_t(k_adaln_rows));
  for (std::int64_t k = 0; k < k_adaln_rows; ++k) vals[k] = __bfloat162float(__float2bfloat16_rn(vals[k]));
  const std::size_t off = pk.place(bytes);
  pk.append(dst, off, bytes);
  block.adaln_bias = reinterpret_cast<const float*>(pk.blk_base + off);
}

void pack_tail_block_linears(const detail::Load& l, int i, linear::Format target, void* dev_out_stage,
                             const std::vector<lora::Linear>& linears, Block& block, TailBlockPacker& pk) {
  using linear::Format;
  linear::Weight* slots[4] = {&block.qkv, &block.out, &block.fc1, &block.fc2};
  for (int j = 0; j < 4; ++j) {
    const lora::Linear& lin = linears[std::size_t(i) * 4 + j];
    const Format stored = detail::check_linear(l, lin);
    const bool is_patched = lora::factor_bytes(l.stack, lora::Apply::fold, lin.key) > 0;
    const std::size_t wbytes = linear::weight_bytes(target, lin.rows, lin.cols);
    const std::size_t off = pk.place(wbytes);
    const linear::Weight wt = detail::wrap_weight(reinterpret_cast<void*>(pk.blk_base + off), target, lin.rows, lin.cols);
    if (!is_patched && stored == target) {
      const detail::ResolvedTensor res = detail::resolve_tensor(l, detail::strip_diffusion_prefix(lin.key) + ".weight");
      const TensorView& codes = res.file->at(res.name);
      if (target == Format::bf16 && codes.dtype != Dtype::bf16) {
        const std::size_t count = std::size_t(lin.rows) * lin.cols;
        std::byte* dst = pk.alloc_pageable(count * sizeof(__nv_bfloat16));
        read_into(*res.file, res.name, reinterpret_cast<__nv_bfloat16*>(dst), count);
        pk.append(dst, off, count * sizeof(__nv_bfloat16));
      } else {
        pk.append(codes.data, off, codes.bytes);
        pk.mmap_bytes += codes.bytes;
      }
      if (wt.scale) {
        const TensorView& scale = res.file->at(res.name + "_scale");
        const std::size_t scale_off = off + (reinterpret_cast<std::uintptr_t>(wt.scale) - (pk.blk_base + off));
        pk.append(scale.data, scale_off, scale.bytes);
        pk.mmap_bytes += scale.bytes;
      }
    } else {
      detail::load_folded_fp32(l, lin);
      const linear::Weight dev_out = detail::wrap_weight(dev_out_stage, target, lin.rows, lin.cols);
      linear::quantize_weight(target, l.values,
                              is_patched ? std::optional<std::uint64_t>(lora::seed_of(lin.key)) : std::nullopt,
                              dev_out, l.stream);
      std::byte* dst = pk.alloc_pageable(wbytes);
      CUDA_CHECK(cudaMemcpyAsync(dst, dev_out_stage, wbytes, cudaMemcpyDeviceToHost, l.stream));
      gpu::sync_download(l.stream);
      pk.append(dst, off, wbytes);
    }
    *slots[j] = wt;
  }
}

void load_dit_blocks_low_pin(Model& model, detail::Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                             const W4A4LoadOptions& w4a4, const std::vector<lora::Linear>& linears,
                             const ResidencyPlan& plan, int resident,
                             std::chrono::steady_clock::time_point t_load_start,
                             std::shared_ptr<Safetensors> file_ptr, std::shared_ptr<Safetensors> overlay_ptr) {
  Weights& w = model.weights;
  const linear::Format target = model.profile.precision.weights;
  const std::size_t gran = model.heap.granularity();
  const std::string load_label = "load:" + checkpoint.filename().string();
  auto report = [&](int i) {
    if (!w4a4.on_calibrate) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load_start).count();
    w4a4.on_calibrate(i + 1, block_count, ms, load_label);
  };

  void* dev_out_stage = nullptr;
  if (plan.blk_needs_fold_or_convert) {
    l.values = static_cast<float*>(scratch.alloc(plan.blk_value_bytes));
    l.stage = scratch.alloc(plan.blk_stage_bytes);
    if (plan.blk_factor_bytes > 0) l.factors = scratch.alloc(plan.blk_factor_bytes);
    std::size_t max_lin_bytes = 0;
    for (std::size_t idx = 0; idx < std::size_t(block_count) * 4; ++idx)
      max_lin_bytes = std::max(max_lin_bytes, linear::weight_bytes(target, linears[idx].rows, linears[idx].cols));
    dev_out_stage = scratch.alloc(max_lin_bytes);
  }

  for (int i = 0; i < resident; ++i) {
    model.heap.align_granularity();
    w.block_offset[i] = model.heap.used();
    Block& block = w.blocks[i];
    detail::load_block_header(l, i, block);
    linear::Weight* slots[4] = {&block.qkv, &block.out, &block.fc1, &block.fc2};
    for (int j = 0; j < 4; ++j) *slots[j] = detail::load_linear(l, linears[std::size_t(i) * 4 + j], target);
    w.block_bytes[i] = model.heap.used() - w.block_offset[i];
    report(i);
  }

  model.heap.align_granularity();
  std::size_t virtual_cursor = model.heap.used();
  auto tail = std::make_shared<detail::DitTailBacking>();
  tail->checkpoint = std::move(file_ptr);
  tail->overlay = std::move(overlay_ptr);
  tail->tail_start_block = resident;

  std::size_t pageable_aux_bytes = 0, mmap_bytes = 0;
  for (int i = resident; i < block_count; ++i) {
    w.block_offset[i] = virtual_cursor;
    TailBlockPacker pk{*tail, tail->block_copies[i], model.heap.base_address() + virtual_cursor, 0, mmap_bytes,
                       pageable_aux_bytes};
    pack_tail_block_header(l, i, w.blocks[i], pk);
    pack_tail_block_linears(l, i, target, dev_out_stage, linears, w.blocks[i], pk);
    w.block_bytes[i] = pk.intra;
    virtual_cursor += round_up(pk.intra, gran);
    report(i);
  }

  std::size_t max_blk = 0;
  for (int i = 0; i < block_count; ++i) max_blk = std::max(max_blk, w.block_bytes[i]);
  model.resident_blocks = resident;
  model.stream_pieces = {};
  model.stream_pieces.slot_bytes = round_up(max_blk, std::size_t(256));
  model.stream_pieces.staged = true;
  model.stream_pieces.uploader = std::make_shared<PinnedUploader>("dit_stream_unpinned");
  model.stream_pieces.backing = std::move(tail);
  model.stream_pieces.copies.reserve(block_count - resident);
  const auto* backing = detail::tail_backing_of(model);
  for (int i = resident; i < block_count; ++i) model.stream_pieces.copies.push_back(backing->block_copies[i]);

  log("dit_load",
      std::format("low_pin_stream budget_mib={:.0f} refiner={} resident={}/{} mmap_mib={:.1f} pageable_mib={:.1f} "
                  "uploader_mib={:.1f} heap_mapped_mib={:.1f}",
                  double(plan.effective_budget_bytes) / (1024.0 * 1024.0), plan.offload_refiner ? "pinned" : "gpu",
                  resident, block_count, double(mmap_bytes) / (1024.0 * 1024.0),
                  double(pageable_aux_bytes) / (1024.0 * 1024.0),
                  double(2 * PinnedUploader::k_default_slot_bytes) / (1024.0 * 1024.0),
                  double(model.heap.mapped()) / (1024.0 * 1024.0)));
}

void stream_dit_blocks(Model& model, detail::Load& l, Heap& scratch, const std::filesystem::path& checkpoint,
                       bool self_contained_w4a4, bool self_contained_nvfp4, const W4A4LoadOptions& w4a4,
                       const std::vector<lora::Linear>& linears, const ResidencyPlan& plan,
                       std::chrono::steady_clock::time_point t_load_start,
                       std::shared_ptr<Safetensors> file_ptr, std::shared_ptr<Safetensors> overlay_ptr) {
  using linear::Format;
  Weights& w = model.weights;
  int resident = block_count;
  if (model.profile.precision.weights == Format::int4 || model.profile.precision.weights == Format::nvfp4) {
    const bool is_nvfp4 = model.profile.precision.weights == Format::nvfp4;
    resident = detail::load_quantized_blocks(
        is_nvfp4 ? quant::Format::nvfp4 : quant::Format::w4a4, model, l, scratch, checkpoint,
        is_nvfp4 ? self_contained_nvfp4 : self_contained_w4a4, w4a4, linears, plan.effective_budget_bytes,
        plan.blk_value_bytes, plan.blk_stage_bytes, plan.blk_factor_bytes, t_load_start);
  } else {
    const Format target = model.profile.precision.weights;
    const std::size_t fold_scratch =
        plan.blk_needs_fold_or_convert ? (plan.blk_value_bytes + plan.blk_stage_bytes + plan.blk_factor_bytes) : 0;
    const std::size_t gran = model.heap.granularity();
    const std::size_t hdr_bytes = detail::block_header_bytes();
    std::array<std::size_t, block_count> aligned_bytes{};
    std::size_t max_block_raw = 0, total_logical = w.non_block_bytes;
    for (int i = 0; i < block_count; ++i) {
      std::size_t raw = hdr_bytes;
      for (int j = 0; j < 4; ++j) {
        const lora::Linear& lin = linears[std::size_t(i) * 4 + j];
        raw = round_up(raw, std::size_t(256)) + linear::weight_bytes(target, lin.rows, lin.cols);
      }
      max_block_raw = std::max(max_block_raw, raw);
      aligned_bytes[i] = round_up(raw, gran);
      total_logical += aligned_bytes[i];
    }
    const int planned_resident = detail::pick_resident_blocks(
        plan.effective_budget_bytes, w.non_block_bytes, aligned_bytes, max_block_raw, fold_scratch,
        fold_scratch + round_up(max_block_raw, gran));
    std::size_t resident_bytes = w.non_block_bytes;
    for (int i = 0; i < planned_resident; ++i) resident_bytes += aligned_bytes[i];
    const std::size_t tail_bytes = total_logical > resident_bytes ? total_logical - resident_bytes : 0;
    if (planned_resident < block_count && detail::should_use_low_pin_tail(total_logical, tail_bytes)) {
      load_dit_blocks_low_pin(model, l, scratch, checkpoint, w4a4, linears, plan, planned_resident, t_load_start,
                              std::move(file_ptr), std::move(overlay_ptr));
      return;
    }

    const std::string load_label = "load:" + checkpoint.filename().string();
    resident = detail::load_dit_blocks(
        model, l, scratch, plan.effective_budget_bytes, fold_scratch,
        [&](int i, int j) {
          const lora::Linear& lin = linears[std::size_t(i) * 4 + j];
          return linear::weight_bytes(target, lin.rows, lin.cols);
        },
        [&](int) {
          if (plan.blk_needs_fold_or_convert) {
            l.values = static_cast<float*>(scratch.alloc(plan.blk_value_bytes));
            l.stage = scratch.alloc(plan.blk_stage_bytes);
            if (plan.blk_factor_bytes > 0) l.factors = scratch.alloc(plan.blk_factor_bytes);
          }
        },
        [&](int, int, std::size_t idx) { return detail::load_linear(l, linears[idx], target); },
        [&](int i) {
          if (w4a4.on_calibrate) {
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_load_start).count();
            w4a4.on_calibrate(i + 1, block_count, ms, load_label);
          }
        });
  }

  model.resident_blocks = resident;
  model.stream_pieces = {};
  if (resident < block_count) {
    std::size_t max_blk = 0;
    for (int i = 0; i < block_count; ++i) max_blk = std::max(max_blk, w.block_bytes[i]);
    model.stream_pieces.slot_bytes = round_up(max_blk, std::size_t(256));
    model.stream_pieces.copies.reserve(block_count - resident);
    for (int i = resident; i < block_count; ++i)
      model.stream_pieces.copies.push_back({Copy{.host = model.heap.host_at(w.block_offset[i]), .offset = 0, .bytes = w.block_bytes[i]}});
  }
  if (plan.offload_refiner || resident < block_count) {
    log("dit_load",
        std::format("budget_mib={:.0f} refiner={} resident={}/{} heap_mapped_mib={:.1f} heap_used_mib={:.1f}",
                    double(plan.effective_budget_bytes) / (1024.0 * 1024.0), plan.offload_refiner ? "pinned" : "gpu",
                    resident, block_count, double(model.heap.mapped()) / (1024.0 * 1024.0),
                    double(model.heap.used()) / (1024.0 * 1024.0)));
  }
}

}

void load(Model& model, const std::filesystem::path& checkpoint, const lora::Stack& stack, cudaStream_t stream,
          const W4A4LoadOptions& w4a4) {
  using bf16 = __nv_bfloat16;
  using linear::Format;

  const auto t_load_start = std::chrono::steady_clock::now();
  auto file_ptr = std::make_shared<Safetensors>(checkpoint);
  const Safetensors& file = *file_ptr;
  const bool self_contained_w4a4 = is_self_contained_w4a4(file);
  const bool self_contained_nvfp4 = is_self_contained_nvfp4(file);
  validate_quantized_checkpoint(checkpoint, file, model, stack, w4a4, self_contained_w4a4, self_contained_nvfp4);

  std::shared_ptr<Safetensors> overlay_owner;
  if (!w4a4.adapter_overlay.empty()) overlay_owner = std::make_shared<Safetensors>(w4a4.adapter_overlay);
  PinnedUploader uploader("dit_uploader_unpinned");
  detail::Load l{
      .path = checkpoint,
      .file = file,
      .stack = stack,
      .heap = model.heap,
      .stream = stream,
      .uploader = &uploader,
      .root = detail::detect_root(file),
      .overlay_path = overlay_owner ? &w4a4.adapter_overlay : nullptr,
      .overlay = overlay_owner ? overlay_owner.get() : nullptr,
      .overlay_root = overlay_owner ? detail::detect_overlay_root(*overlay_owner) : std::string_view(""),
  };
  detail::check_counts(l);
  if (model.graph_cache) model.graph_cache->clear();
  model.stream_pieces = {};
  model.heap.reset();
  model.refiner_pinned.reset();
  model.vram_budget = w4a4.vram_budget;
  Weights& w = model.weights = {};

  const std::vector<lora::Linear> linears = model::linears();
  const ResidencyPlan plan =
      plan_dit_residency(model, l, linears, stack, w4a4, self_contained_w4a4 || self_contained_nvfp4);
  load_non_block_weights(file, l, w);

  Heap scratch;
  void* ref_out_stage = nullptr;
  if (plan.ref_value_bytes > 0) {
    l.values = static_cast<float*>(scratch.alloc(plan.ref_value_bytes));
    l.stage = scratch.alloc(plan.ref_stage_bytes);
    if (plan.ref_factor_bytes > 0) l.factors = scratch.alloc(plan.ref_factor_bytes);
    if (plan.offload_refiner) ref_out_stage = scratch.alloc(plan.ref_out_bytes);
  }

  std::size_t refiner_idx = std::size_t(block_count) * 4;
  if (plan.offload_refiner) {
    detail::load_refiner_pinned(model, l, linears, refiner_idx, ref_out_stage);
  } else {
    for (int i = 0; i < refiner_block_count; ++i) {
      const std::string at = "token_refiner.blocks." + std::to_string(i) + ".";
      RefinerBlock& block = w.refiner[i];
      block.norm1 = detail::upload<bf16>(l, at + "norm1.weight", {hidden});
      block.norm2 = detail::upload<bf16>(l, at + "norm2.weight", {hidden});
      block.q_norm = detail::upload<bf16>(l, at + "attn.q_norm.weight", {head_dim});
      block.k_norm = detail::upload<bf16>(l, at + "attn.k_norm.weight", {head_dim});
      for (linear::Weight* weight : {&block.qkv, &block.out, &block.fc1, &block.fc2})
        *weight = detail::load_linear(l, linears[refiner_idx++], Format::bf16);
    }
  }
  w.condition = detail::load_linear(l, linears[refiner_idx++], Format::bf16);
  w.condition.bias = detail::upload<bf16>(l, "condition_proj.bias", {hidden});

  if (scratch.used() > 0) {
    gpu::sync_setup(stream);
    scratch.reset();
    l.values = nullptr, l.stage = nullptr, l.factors = nullptr;
  }

  model.heap.align_granularity();
  w.non_block_bytes = model.heap.used();

  stream_dit_blocks(model, l, scratch, checkpoint, self_contained_w4a4, self_contained_nvfp4, w4a4, linears, plan,
                    t_load_start, std::move(file_ptr), std::move(overlay_owner));
  if (l.overlay && l.overlay_hits > 0) {
    log("adapter_overlay", std::format("applied {} weight overrides from {}", l.overlay_hits,
                                       w4a4.adapter_overlay.filename().string()));
  }
  uploader.drain();
  gpu::sync_setup(stream);
}

void attach_branches(Model& model, const lora::Stack& stack, cudaStream_t stream) {
  if (model.graph_cache) model.graph_cache->clear();
  Weights& w = model.weights;
  w.branch_factors.clear();
  for (Block& blk : w.blocks) blk.branch = {};
  for (RefinerBlock& blk : w.refiner) blk.branch = {};
  w.condition_branch = {};
  model.branch_heap.reset();

  const std::vector<lora::Linear> linears = model::linears();
  struct Slice { std::size_t begin = 0, count = 0; };
  std::vector<Slice> slices(linears.size());

  std::size_t total_bytes = 0;
  for (std::size_t i = 0; i < linears.size(); ++i) {
    const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::branch, linears[i].key);
    if (bytes == 0) continue;
    void* mem = model.branch_heap.alloc(bytes, 256);
    std::vector<lora::Factors> factors = lora::read_factors(stack, lora::Apply::branch, linears[i].key, mem, stream);
    slices[i] = {w.branch_factors.size(), factors.size()};
    w.branch_factors.insert(w.branch_factors.end(), factors.begin(), factors.end());
    total_bytes += bytes;
  }

  std::size_t idx = 0;
  auto span_at = [&](std::size_t k) -> std::span<const lora::Factors> {
    if (slices[k].count == 0) return {};
    return {w.branch_factors.data() + slices[k].begin, slices[k].count};
  };
  for (int i = 0; i < block_count; ++i)
    for (int j = 0; j < 4; ++j) w.blocks[i].branch[j] = span_at(idx++);
  for (int i = 0; i < refiner_block_count; ++i)
    for (int j = 0; j < 4; ++j) w.refiner[i].branch[j] = span_at(idx++);
  w.condition_branch = span_at(idx++);

  gpu::sync_setup(stream);
  if (!w.branch_factors.empty()) {
    log("lora_branch", std::format("attached {} factor pairs ({:.1f} MiB VRAM)", w.branch_factors.size(),
                                   double(total_bytes) / (1024.0 * 1024.0)));
  }
}

}
