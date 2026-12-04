#pragma once

#include "engine/cache.h"
#include "engine/codecs.h"
#include "engine/options.h"
#include "h3/engine.h"
#include "lora/lora.h"
#include "models/h3/dit.h"

#include <cuda_runtime.h>

#include <memory>
#include <string>

struct h3_engine {
  h3::engine::Options options;
  h3::model::Model model;
  h3::lora::Stack stack;
  cudaStream_t stream = nullptr;
  std::unique_ptr<h3::engine::Codecs> codecs;
  h3::engine::Cache cache;
  const h3::engine::GazeSet* active_gazes = nullptr;
  const h3::engine::KeyframeInputs* active_keyframes = nullptr;
  int active_prompt_frames = 0;
  bool is_ready = false;
  bool staged_lifecycle = false;
  std::string gpu_name;
  h3_progress_fn progress_fn = nullptr;
  void* progress_ctx = nullptr;
  std::string error;
  h3::model::Result result;
  h3::engine::Decoded decoded;

  h3_engine() = default;
  h3_engine(const h3_engine&) = delete;
  ~h3_engine() {
    h3::plan::close(model.plan);
    if (stream) cudaStreamDestroy(stream);
  }
};

namespace h3::engine::detail {

h3_engine* open(const char* const* options, int count, h3_progress_fn fn, void* ctx);
void set(h3_engine& e, const char* const* options, int count);
void render(h3_engine& e, const h3_inputs& in, h3_outputs& out);
void free_vram(h3_engine& e);
void quantize_checkpoint(const char* const* options, int count, const char* out_path,
                         h3_progress_fn fn, void* ctx);

}
