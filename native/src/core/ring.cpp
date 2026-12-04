#include "core/ring.h"

#include "core/check.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"

#include <algorithm>
#include <condition_variable>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

namespace h3 {
namespace {
constexpr std::size_t k_huge_page = std::size_t(2) << 20;

bool within_pin_limit(std::size_t bytes) {
  const std::string env = os::env_var("H3_HOST_PIN_LIMIT_MB");
  if (env.empty()) return true;
  char* end = nullptr;
  const long long mb = std::strtoll(env.c_str(), &end, 10);
  if (end == env.c_str()) return true;
  return mb > 0 && bytes <= (std::size_t(mb) << 20);
}
}

struct Ring::Staged {
  int cuda_dev = 0;
  std::shared_ptr<PinnedUploader> uploader;
  std::mutex mu;
  std::condition_variable cv;
  int enqueued = 0;
  int released = 0;
  bool started = false;
  bool stop = false;
  std::exception_ptr err;
  std::thread worker;
};

Pinned::Pinned(std::size_t bytes, UnpinnedTag) {
  if (bytes == 0) throw std::invalid_argument("Pinned: size must be nonzero");
  size_ = (bytes + k_huge_page - 1) / k_huge_page * k_huge_page;
  data_ = static_cast<std::byte*>(os::alloc_hugepage(size_));
}

std::unique_ptr<Pinned> Pinned::unpinned(std::size_t bytes) {
  return std::unique_ptr<Pinned>(new Pinned(bytes, UnpinnedTag{}));
}

Pinned::Pinned(std::size_t bytes, std::size_t headroom_bytes) : Pinned(bytes, UnpinnedTag{}) {
  (void)pin(0, size_, headroom_bytes, "host_pin_pageable");
}

bool Pinned::pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes, const char* perf_key) {
  unpin();
  if (!data_ || bytes == 0 || offset_bytes >= size_) return true;
  const std::size_t clamped_bytes = std::min(bytes, size_ - offset_bytes);
  const std::size_t page = os::page_size_bytes();
  const std::size_t start = (offset_bytes / page) * page;
  const std::size_t end = std::min(size_, ((offset_bytes + clamped_bytes + page - 1) / page) * page);
  const std::size_t span = end - start;
  if (span == 0) return true;
  const std::size_t avail = os::host_mem_available_bytes();
  if (avail > 0 && (span > avail || headroom_bytes > avail - span)) {
    if (perf_key) perf::state().note(perf_key, "low_host_ram");
    return false;
  }
  if (!within_pin_limit(span)) {
    if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
    return false;
  }
  const cudaError_t error = cudaHostRegister(data_ + start, span, cudaHostRegisterPortable);
  if (error == cudaSuccess) {
    pinned_base_ = data_ + start;
    pinned_bytes_ = span;
    is_pinned_ = true;
    return true;
  }
  (void)cudaGetLastError();
  if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
  return false;
}

void Pinned::unpin() noexcept {
  if (is_pinned_ && pinned_base_) {
    cudaHostUnregister(pinned_base_);
  }
  pinned_base_ = nullptr;
  pinned_bytes_ = 0;
  is_pinned_ = false;
}

Pinned::~Pinned() noexcept {
  unpin();
  if (data_) os::free_hugepage(data_, size_);
}

Ring::Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute)
    : pieces_(pieces), slots_(slots), device_(device), compute_(compute), copy_(nullptr) {
  if (slots < 1 || pieces.copies.empty() || pieces.slot_bytes == 0)
    throw std::invalid_argument("Ring: needs slots, pieces and a slot size");
  for (const auto& copies : pieces.copies)
    for (const Copy& copy : copies)
      if (copy.offset > pieces.slot_bytes || copy.bytes > pieces.slot_bytes - copy.offset)
        throw std::invalid_argument("Ring: a copy does not fit its slot");
  cudaEvent_t start = nullptr;
  try {
    if (pieces_.staged) {
      if (!pieces_.uploader) pieces_.uploader = std::make_shared<PinnedUploader>("ring_staged_unpinned");
      staged_ = std::make_unique<Staged>();
      CUDA_CHECK(cudaGetDevice(&staged_->cuda_dev));
      staged_->uploader = pieces_.uploader;
    }
    CUDA_CHECK(cudaStreamCreateWithFlags(&copy_, cudaStreamNonBlocking));
    copied_.assign(pieces.copies.size(), nullptr);
    freed_.assign(pieces.copies.size(), nullptr);
    for (auto* events : {&copied_, &freed_})
      for (cudaEvent_t& event : *events) CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    CUDA_CHECK(cudaEventCreateWithFlags(&start, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventRecord(start, compute_));
    CUDA_CHECK(cudaStreamWaitEvent(copy_, start));
    const cudaError_t err = cudaEventDestroy(start);
    start = nullptr;
    CUDA_CHECK(err);
  } catch (...) {
    staged_.reset();
    if (start) cudaEventDestroy(start);
    for (auto* events : {&copied_, &freed_})
      for (cudaEvent_t event : *events)
        if (event) cudaEventDestroy(event);
    if (copy_) cudaStreamDestroy(copy_);
    throw;
  }
}

Ring::~Ring() noexcept {
  if (staged_) {
    {
      std::lock_guard<std::mutex> lk(staged_->mu);
      staged_->stop = true;
    }
    staged_->cv.notify_all();
    if (staged_->worker.joinable()) staged_->worker.join();
    if (staged_->uploader) staged_->uploader->drain();
    staged_.reset();
  }
  gpu::drain_teardown(copy_);
  for (auto* events : {&copied_, &freed_})
    for (cudaEvent_t event : *events)
      if (event) cudaEventDestroy(event);
  if (copy_) cudaStreamDestroy(copy_);
}

void Ring::start_staged() {
  if (!staged_ || staged_->started) return;
  staged_->started = true;
  staged_->worker = std::thread([this] { run_staged_uploader(); });
}

void Ring::run_staged_uploader() {
  Staged& st = *staged_;
  try {
    CUDA_CHECK(cudaSetDevice(st.cuda_dev));
    const int count = int(pieces_.copies.size());
    for (int piece = 0; piece < count; ++piece) {
      if (piece >= slots_) {
        {
          std::unique_lock<std::mutex> lk(st.mu);
          st.cv.wait(lk, [&] { return st.released > piece - slots_ || st.stop; });
          if (st.stop) return;
        }
        CUDA_CHECK(cudaStreamWaitEvent(copy_, freed_[piece - slots_]));
      }
      std::byte* dev_slot = device_ + std::size_t(piece % slots_) * pieces_.slot_bytes;
      for (const Copy& copy : pieces_.copies[piece]) {
        st.uploader->upload(dev_slot + copy.offset, copy.host, copy.bytes, copy_);
      }
      CUDA_CHECK(cudaEventRecord(copied_[piece], copy_));
      {
        std::lock_guard<std::mutex> lk(st.mu);
        st.enqueued = piece + 1;
      }
      st.cv.notify_all();
    }
  } catch (...) {
    {
      std::lock_guard<std::mutex> lk(st.mu);
      st.err = std::current_exception();
      st.stop = true;
    }
    st.cv.notify_all();
  }
}

void Ring::prefetch() {
  if (staged_) start_staged();
  else issue();
}

void Ring::issue() {
  const int count = int(pieces_.copies.size());
  for (; issued_ < count && issued_ < released_ + slots_; ++issued_) {
    const int piece = issued_;
    if (piece >= slots_) CUDA_CHECK(cudaStreamWaitEvent(copy_, freed_[piece - slots_]));
    std::byte* dst = device_ + std::size_t(piece % slots_) * pieces_.slot_bytes;
    for (const Copy& copy : pieces_.copies[piece])
      CUDA_CHECK(cudaMemcpyAsync(dst + copy.offset, copy.host, copy.bytes, cudaMemcpyHostToDevice, copy_));
    CUDA_CHECK(cudaEventRecord(copied_[piece], copy_));
  }
}

void Ring::issue_nothrow() noexcept {
  const int count = int(pieces_.copies.size());
  for (; issued_ < count && issued_ < released_ + slots_; ++issued_) {
    const int piece = issued_;
    if (piece >= slots_ && cudaStreamWaitEvent(copy_, freed_[piece - slots_]) != cudaSuccess) return;
    std::byte* dst = device_ + std::size_t(piece % slots_) * pieces_.slot_bytes;
    for (const Copy& copy : pieces_.copies[piece])
      if (cudaMemcpyAsync(dst + copy.offset, copy.host, copy.bytes, cudaMemcpyHostToDevice, copy_) != cudaSuccess) return;
    if (cudaEventRecord(copied_[piece], copy_) != cudaSuccess) return;
  }
}

const std::byte* Ring::acquire(int piece) {
  if (piece < 0 || piece >= int(pieces_.copies.size()))
    throw std::out_of_range("Ring::acquire: no piece " + std::to_string(piece));
  if (staged_) {
    if (piece >= released_ + slots_)
      throw std::logic_error("Ring::acquire: piece " + std::to_string(piece) + " waits for piece " +
                             std::to_string(piece - slots_) + " to be released");
    start_staged();
    {
      std::unique_lock<std::mutex> lk(staged_->mu);
      staged_->cv.wait(lk, [&] { return staged_->enqueued > piece || staged_->err != nullptr; });
      if (staged_->err) std::rethrow_exception(staged_->err);
    }
    CUDA_CHECK(cudaStreamWaitEvent(compute_, copied_[piece]));
    return slot(piece);
  }
  issue();
  if (piece >= issued_)
    throw std::logic_error("Ring::acquire: piece " + std::to_string(piece) + " waits for piece " +
                           std::to_string(piece - slots_) + " to be released");
  CUDA_CHECK(cudaStreamWaitEvent(compute_, copied_[piece]));
  return slot(piece);
}

void Ring::release(int piece) {
  if (piece != released_)
    throw std::logic_error("Ring::release: pieces are released in order, expected " + std::to_string(released_));
  CUDA_CHECK(cudaEventRecord(freed_[piece], compute_));
  ++released_;
  if (staged_) {
    {
      std::lock_guard<std::mutex> lk(staged_->mu);
      staged_->released = released_;
    }
    staged_->cv.notify_all();
  } else {
    issue();
  }
}

void Ring::release_nothrow(int piece) noexcept {
  if (piece != released_) return;
  if (cudaEventRecord(freed_[piece], compute_) != cudaSuccess) return;
  ++released_;
  if (staged_) {
    {
      std::lock_guard<std::mutex> lk(staged_->mu);
      staged_->released = released_;
    }
    staged_->cv.notify_all();
  } else {
    issue_nothrow();
  }
}

}
