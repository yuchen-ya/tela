// Ring on the card with synthetic pieces: every copied byte lands in its slot (also while the compute is slower than
// the copy, which is when a slot-reuse race shows), and a copy-bound and a compute-bound stream run in the time of the
// slower side. The rate is printed; the real pieces' rate bar is in text_encoder_weights.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <cstring>
#include <random>
#include <vector>

#include "check.h"
#include "core/arena.h"
#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/ring.h"

namespace {

using check::require;
using h3::Copy;
using h3::Pieces;
using h3::Ring;

constexpr std::size_t MiB = std::size_t(1) << 20;

// Busy for `ns` of wall time on one thread, read from the global timer so the SM clock does not matter.
__global__ void spin(unsigned long long ns) {
  unsigned long long start, now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
  do asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  while (now - start < ns);
}

void check_bytes(int spin_ms) {
  constexpr int count = 24, slots = 3;
  constexpr std::size_t slot_bytes = 4 * MiB;
  h3::Pinned host(64 * MiB);
  std::mt19937_64 random(7);
  for (std::size_t i = 0; i < host.size() / 8; ++i) reinterpret_cast<std::uint64_t*>(host.data())[i] = random();
  Pieces pieces;
  pieces.slot_bytes = slot_bytes;
  for (int p = 0; p < count; ++p) {
    std::vector<Copy> copies;  // three disjoint copies per piece, from anywhere in the region
    for (std::size_t offset = 0; offset + 512 * 1024 < slot_bytes;) {
      const std::size_t bytes = (random() % (slot_bytes / 3) + 4096) / 256 * 256;
      if (offset + bytes > slot_bytes) break;
      copies.push_back({host.data() + random() % (host.size() - bytes), offset, bytes});
      offset += bytes + 4096;
    }
    pieces.copies.push_back(copies);
  }
  h3::Arena device_arena;
  device_arena.resize(slots * slot_bytes);
  auto* device = static_cast<std::byte*>(device_arena.at(0));
  auto stream = h3::gpu::Stream::create(false, true);
  std::vector<std::unique_ptr<h3::Pinned>> got;
  got.reserve(count);
  for (int p = 0; p < count; ++p) got.push_back(std::make_unique<h3::Pinned>(slot_bytes));
  {
    Ring ring(pieces, slots, device, stream);
    for (int p = 0; p < count; ++p) {
      const std::byte* slot = ring.acquire(p);
      if (spin_ms) spin<<<1, 1, 0, stream>>>(spin_ms * 1000000ull);
      for (const Copy& c : pieces.copies[p])
        CUDA_CHECK(cudaMemcpyAsync(got[p]->data() + c.offset, slot + c.offset, c.bytes, cudaMemcpyDeviceToHost, stream));
      ring.release(p);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  int wrong = 0;
  for (int p = 0; p < count; ++p)
    for (const Copy& c : pieces.copies[p]) wrong += std::memcmp(got[p]->data() + c.offset, c.host, c.bytes) != 0;
  std::printf("bytes: compute %d ms per piece, %d copies wrong\n", spin_ms, wrong);
  require(wrong == 0, "a piece's bytes in its slot differ from the host copy");
}

double stream_seconds(const Pieces& pieces, std::byte* device, int spin_ms, cudaStream_t stream) {
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const auto start = std::chrono::steady_clock::now();
  {
    Ring ring(pieces, 3, device, stream);
    for (int p = 0; p < int(pieces.copies.size()); ++p) {
      ring.acquire(p);
      if (spin_ms) spin<<<1, 1, 0, stream>>>(spin_ms * 1000000ull);
      ring.release(p);
    }
  }
  CUDA_CHECK(cudaStreamSynchronize(stream));
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

void check_overlap() {
  constexpr int count = 32, distinct = 4;
  constexpr std::size_t slot_bytes = 480 * MiB;
  h3::Pinned host(distinct * slot_bytes);
  Pieces pieces;
  pieces.slot_bytes = slot_bytes;
  for (int p = 0; p < count; ++p) pieces.copies.push_back({{host.data() + p % distinct * slot_bytes, 0, slot_bytes}});
  h3::Arena device_arena;
  device_arena.resize(3 * slot_bytes);
  auto* device = static_cast<std::byte*>(device_arena.at(0));
  auto stream = h3::gpu::Stream::create(false, true);
  stream_seconds(pieces, device, 0, stream);
  const double copy = stream_seconds(pieces, device, 0, stream) / count;
  std::printf("rate: %.2f GB/s (%.2f ms per %zu MiB piece)\n", slot_bytes / copy / 1e9, copy * 1e3, slot_bytes / MiB);
  for (int ms : {10, 30}) {
    const double total = stream_seconds(pieces, device, ms, stream), expected = std::max(copy, ms * 1e-3) * count;
    std::printf("overlap: compute %d ms: %.3f s, max(copy, compute) x pieces %.3f s, ratio %.3f\n", ms, total, expected, total / expected);
    require(std::abs(total / expected - 1) <= 0.05, "stream time is not within 5 % of max(copy, compute) x pieces");
  }
}

void check_staged_bytes(int spin_ms) {
  constexpr int count = 16, slots = 2;
  constexpr std::size_t slot_bytes = 8 * MiB;
  std::vector<std::byte> host(64 * MiB);
  std::mt19937_64 random(19);
  for (std::size_t i = 0; i < host.size() / 8; ++i) reinterpret_cast<std::uint64_t*>(host.data())[i] = random();
  Pieces pieces;
  pieces.slot_bytes = slot_bytes;
  pieces.staged = true;
  for (int p = 0; p < count; ++p) {
    std::vector<Copy> copies;
    for (std::size_t offset = 0; offset + 512 * 1024 < slot_bytes;) {
      const std::size_t bytes = (random() % (slot_bytes / 3) + 4096) / 256 * 256;
      if (offset + bytes > slot_bytes) break;
      copies.push_back({host.data() + random() % (host.size() - bytes), offset, bytes});
      offset += bytes + 4096;
    }
    pieces.copies.push_back(copies);
  }
  h3::Arena device_arena;
  device_arena.resize(slots * slot_bytes);
  auto* device = static_cast<std::byte*>(device_arena.at(0));
  auto stream = h3::gpu::Stream::create(false, true);
  std::vector<std::vector<std::byte>> got(count, std::vector<std::byte>(slot_bytes));
  {
    Ring ring(pieces, slots, device, stream);
    ring.prefetch();
    for (int p = 0; p < count; ++p) {
      auto guard = ring.lease(p);
      if (spin_ms) spin<<<1, 1, 0, stream>>>(spin_ms * 1000000ull);
      for (const Copy& c : pieces.copies[p])
        CUDA_CHECK(cudaMemcpyAsync(got[p].data() + c.offset, guard.ptr + c.offset, c.bytes, cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  int wrong = 0;
  for (int p = 0; p < count; ++p)
    for (const Copy& c : pieces.copies[p]) wrong += std::memcmp(got[p].data() + c.offset, c.host, c.bytes) != 0;
  std::printf("staged bytes: compute %d ms per piece, %d copies wrong\n", spin_ms, wrong);
  require(wrong == 0, "a staged piece's bytes in its slot differ from the pageable host copy");
}

}  // namespace

int main() {
  return check::run("core_ring", [] {
    check_bytes(0);
    check_bytes(30);
    check_overlap();
    check_staged_bytes(0);
    check_staged_bytes(30);
  });
}
