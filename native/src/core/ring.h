#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace h3 {

class PinnedUploader;

struct Copy {
  const std::byte* host = nullptr;
  std::size_t offset = 0, bytes = 0;
};

class Pinned {
 public:
  explicit Pinned(std::size_t bytes, std::size_t headroom_bytes = 0);
  ~Pinned() noexcept;
  Pinned(const Pinned&) = delete;
  Pinned& operator=(const Pinned&) = delete;

  static std::unique_ptr<Pinned> unpinned(std::size_t bytes);
  bool pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes = 0,
           const char* perf_key = "host_pin_pageable");
  void unpin() noexcept;

  std::byte* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return size_; }
  bool is_pinned() const noexcept { return is_pinned_; }
  std::size_t pinned_bytes() const noexcept { return pinned_bytes_; }
  std::size_t pinned_offset() const noexcept {
    return pinned_base_ ? std::size_t(pinned_base_ - data_) : 0;
  }

 private:
  struct UnpinnedTag {};
  Pinned(std::size_t bytes, UnpinnedTag);

  std::byte* data_ = nullptr;
  std::size_t size_ = 0;
  std::byte* pinned_base_ = nullptr;
  std::size_t pinned_bytes_ = 0;
  bool is_pinned_ = false;
};

inline std::unique_ptr<Pinned> try_pin(std::size_t bytes, std::size_t headroom_bytes = 0) {
  return bytes > 0 ? std::make_unique<Pinned>(bytes, headroom_bytes) : nullptr;
}

struct Pieces {
  std::vector<std::vector<Copy>> copies;
  std::size_t slot_bytes = 0;
  bool staged = false;
  mutable std::shared_ptr<PinnedUploader> uploader;
  std::shared_ptr<void> backing;

  static Pieces uniform(const std::byte* base, std::size_t piece_bytes, int count, int passes = 1) {
    Pieces p;
    p.slot_bytes = piece_bytes;
    if (count <= 0 || passes <= 0 || piece_bytes == 0) return p;
    p.copies.reserve(std::size_t(passes) * std::size_t(count));
    for (int pass = 0; pass < passes; ++pass)
      for (int i = 0; i < count; ++i)
        p.copies.push_back({Copy{base + std::size_t(i) * piece_bytes, 0, piece_bytes}});
    return p;
  }
};

class Ring {
 public:
  class Guard {
   public:
    Guard() = default;
    Guard(Ring* ring, int piece, const std::byte* p) noexcept : ptr(p), ring_(ring), piece_(piece) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;
    Guard(Guard&& o) noexcept
        : ptr(std::exchange(o.ptr, nullptr)), ring_(std::exchange(o.ring_, nullptr)), piece_(o.piece_) {}
    Guard& operator=(Guard&& o) noexcept {
      if (this != &o) {
        if (ring_) ring_->release_nothrow(piece_);
        ptr = std::exchange(o.ptr, nullptr);
        ring_ = std::exchange(o.ring_, nullptr);
        piece_ = o.piece_;
      }
      return *this;
    }
    ~Guard() noexcept {
      if (ring_) ring_->release_nothrow(piece_);
    }

    void release() {
      if (Ring* r = std::exchange(ring_, nullptr)) {
        ptr = nullptr;
        r->release(piece_);
      }
    }

    const std::byte* ptr = nullptr;

   private:
    Ring* ring_ = nullptr;
    int piece_ = -1;
  };

  Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute);
  ~Ring() noexcept;
  Ring(const Ring&) = delete;
  Ring& operator=(const Ring&) = delete;
  const std::byte* slot(int piece) const { return device_ + std::size_t(piece % slots_) * pieces_.slot_bytes; }
  void prefetch();
  const std::byte* acquire(int piece);
  [[nodiscard]] Guard lease(int piece) { return Guard(this, piece, acquire(piece)); }
  void release(int piece);
  void release_nothrow(int piece) noexcept;

 private:
  struct Staged;
  const Pieces& pieces_;
  int slots_;
  std::byte* device_;
  cudaStream_t compute_, copy_ = nullptr;
  std::vector<cudaEvent_t> copied_, freed_;
  int issued_ = 0, released_ = 0;
  std::unique_ptr<Staged> staged_;
  void issue();
  void issue_nothrow() noexcept;
  void start_staged();
  void run_staged_uploader();
};

}
