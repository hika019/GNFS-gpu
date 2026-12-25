#pragma once
#include "core.hpp"
#include "tile_reorder.hpp"
#include "wide.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <iomanip>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gnfs {

// Separate logical work identity (deterministic seed & persistence order) from
// physical GPU chunk execution identity (horizontal stripes / retries / worker slots).
using LogicalTileId = U;
using PhysicalChunkId = U;

// Deterministic seed strictly bound to logical_tile_id (never physical chunk order or worker).
inline U logical_tile_seed(LogicalTileId logical_tile_id) {
  U z = logical_tile_id + 0x9e3779b97f4a7c15ULL;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

struct PhysicalChunkDescriptor {
  LogicalTileId logical_tile_id = 0;
  PhysicalChunkId physical_chunk_id = 0;
  V stripe_index = 0;
  V stripe_count = 1;
  V pos_offset = 0;
  Tile tile_slice{};
  U logical_seed = 0;
};

inline std::vector<PhysicalChunkDescriptor> plan_physical_chunks(
    LogicalTileId logical_tile_id,
    Tile logical_tile,
    V stripes,
    std::atomic<PhysicalChunkId>& next_chunk_id) {
  auto parts = split_tile_stripes(logical_tile, stripes);
  const V count = static_cast<V>(parts.size());
  const U seed = logical_tile_seed(logical_tile_id);
  const PhysicalChunkId first_chunk_id =
      next_chunk_id.fetch_add(static_cast<PhysicalChunkId>(count), std::memory_order_relaxed);
  std::vector<PhysicalChunkDescriptor> out;
  out.reserve(count);
  V pos_offset = 0;
  for (V s = 0; s < count; ++s) {
    PhysicalChunkDescriptor desc;
    desc.logical_tile_id = logical_tile_id;
    desc.physical_chunk_id = first_chunk_id + static_cast<PhysicalChunkId>(s);
    desc.stripe_index = s;
    desc.stripe_count = count;
    desc.pos_offset = pos_offset;
    desc.tile_slice = parts[s];
    desc.logical_seed = seed;
    out.push_back(desc);
    pos_offset += V(U(parts[s].w) * parts[s].h);
  }
  return out;
}

inline std::vector<PhysicalChunkDescriptor> plan_physical_chunks(
    LogicalTileId logical_tile_id,
    Tile logical_tile,
    V stripes,
    PhysicalChunkId& next_chunk_id) {
  auto parts = split_tile_stripes(logical_tile, stripes);
  const V count = static_cast<V>(parts.size());
  const U seed = logical_tile_seed(logical_tile_id);
  std::vector<PhysicalChunkDescriptor> out;
  out.reserve(count);
  V pos_offset = 0;
  for (V s = 0; s < count; ++s) {
    PhysicalChunkDescriptor desc;
    desc.logical_tile_id = logical_tile_id;
    desc.physical_chunk_id = next_chunk_id++;
    desc.stripe_index = s;
    desc.stripe_count = count;
    desc.pos_offset = pos_offset;
    desc.tile_slice = parts[s];
    desc.logical_seed = seed;
    out.push_back(desc);
    pos_offset += V(U(parts[s].w) * parts[s].h);
  }
  return out;
}

// Merge a physical chunk's WideBatch into the logical tile's WideBatch using the
// exact same semantics as merge_wide_batch (preserving pos_offset, residuals,
// cofactor certificates, and CSR hit lists).
inline void merge_chunk_wide_batch(WideBatch& dst, const WideBatch& src, V pos_offset) {
  if (dst.points == 0) {
    dst.res_limbs = src.res_limbs;
    dst.has_hits = src.has_hits;
    dst.factor_stride = src.factor_stride;
    dst.factors_are_32 = src.factors_are_32;
    if (src.has_hits) {
      dst.hit_offsets[0] = {0};
      dst.hit_offsets[1] = {0};
    }
  } else {
    if (dst.res_limbs != src.res_limbs)
      throw std::logic_error("stripe residual width mismatch");
    if (dst.has_hits != src.has_hits)
      throw std::logic_error("stripe hit certificate layout mismatch");
    if (!dst.candidates.empty() && !src.candidates.empty() &&
        dst.factor_status.empty() != src.factor_status.empty())
      throw std::logic_error("stripe cofactor status layout mismatch");
    if (!dst.factor_status.empty() && !src.factor_status.empty() &&
        dst.factor_stride != src.factor_stride)
      throw std::logic_error("stripe cofactor stride mismatch");
    if (dst.candidates.empty() && !src.candidates.empty() && !src.factor_status.empty()) {
      dst.factor_stride = src.factor_stride;
      dst.factors_are_32 = src.factors_are_32;
    }
  }
  dst.points += src.points;
  dst.rejected += src.rejected;
  dst.filtered_candidates += src.filtered_candidates;
  dst.gpu_cofactor_sides += src.gpu_cofactor_sides;
  dst.gpu_rejected_sides += src.gpu_rejected_sides;
  for (auto c : src.candidates) {
    c.pos += pos_offset;
    dst.candidates.push_back(c);
  }
  dst.residuals.insert(dst.residuals.end(), src.residuals.begin(), src.residuals.end());
  if (!src.factor_status.empty()) {
    dst.factor_status.insert(dst.factor_status.end(), src.factor_status.begin(),
                             src.factor_status.end());
    if (dst.factors_are_32 && src.factors_are_32) {
      dst.factors32.insert(dst.factors32.end(), src.factors32.begin(), src.factors32.end());
    } else {
      if (dst.factors_are_32) {
        dst.factors.reserve(dst.factors32.size() + src.factor_count());
        for (V x : dst.factors32) dst.factors.push_back(U(x));
        dst.factors32.clear();
        dst.factors_are_32 = false;
      }
      for (size_t i = 0; i < src.factor_count(); i++) dst.factors.push_back(src.factor_at(i));
    }
  }
  if (src.has_hits) {
    for (int s = 0; s < 2; s++) {
      U base = dst.hit_offsets[s].back();
      for (size_t i = 1; i < src.hit_offsets[s].size(); i++)
        dst.hit_offsets[s].push_back(base + src.hit_offsets[s][i]);
      dst.hit_primes[s].insert(dst.hit_primes[s].end(), src.hit_primes[s].begin(),
                               src.hit_primes[s].end());
    }
  }
}

struct CompletedPhysicalChunk {
  PhysicalChunkDescriptor desc{};
  WideBatch batch;
  double gpu_service_ms = 0.0;
};

struct AssembledLogicalTile {
  LogicalTileId logical_tile_id = 0;
  U logical_seed = 0;
  V stripe_count = 1;
  std::vector<PhysicalChunkId> physical_chunk_ids;
  WideBatch batch;
  double total_gpu_service_ms = 0.0;
};

// Reassembles completed physical chunks belonging to a logical tile into a single
// canonical logical WideBatch ordered strictly by stripe_index (0..stripe_count-1),
// regardless of physical chunk completion order across workers.
class ChunkAggregator {
 public:
  std::optional<AssembledLogicalTile> add_chunk(CompletedPhysicalChunk&& chunk) {
    const auto& d = chunk.desc;
    if (d.stripe_count == 0 || d.stripe_index >= d.stripe_count) {
      throw std::logic_error("invalid physical chunk stripe metadata");
    }
    if (d.stripe_count == 1) {
      AssembledLogicalTile out;
      out.logical_tile_id = d.logical_tile_id;
      out.logical_seed = d.logical_seed;
      out.stripe_count = 1;
      out.physical_chunk_ids.push_back(d.physical_chunk_id);
      if (d.pos_offset == 0) {
        out.batch = std::move(chunk.batch);
      } else {
        merge_chunk_wide_batch(out.batch, chunk.batch, d.pos_offset);
      }
      out.total_gpu_service_ms = chunk.gpu_service_ms;
      return out;
    }

    PendingTile completed_tile;
    bool ready = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = pending_.find(d.logical_tile_id);
      if (it == pending_.end()) {
        PendingTile pt;
        pt.logical_tile_id = d.logical_tile_id;
        pt.logical_seed = d.logical_seed;
        pt.stripe_count = d.stripe_count;
        pt.slots.resize(d.stripe_count);
        it = pending_.emplace(d.logical_tile_id, std::move(pt)).first;
      }
      PendingTile& pt = it->second;
      if (pt.stripe_count != d.stripe_count || pt.logical_seed != d.logical_seed) {
        throw std::logic_error("inconsistent stripe metadata for logical tile");
      }
      if (pt.slots[d.stripe_index].has_value()) {
        throw std::logic_error("duplicate physical chunk stripe for logical tile");
      }
      pt.slots[d.stripe_index].emplace(std::move(chunk));
      ++pt.received;
      if (pt.received == pt.stripe_count) {
        completed_tile = std::move(pt);
        pending_.erase(it);
        ready = true;
      }
    }

    if (!ready) return std::nullopt;

    AssembledLogicalTile out;
    out.logical_tile_id = completed_tile.logical_tile_id;
    out.logical_seed = completed_tile.logical_seed;
    out.stripe_count = completed_tile.stripe_count;
    out.physical_chunk_ids.reserve(completed_tile.stripe_count);
    for (V s = 0; s < completed_tile.stripe_count; ++s) {
      auto& slot = *completed_tile.slots[s];
      out.physical_chunk_ids.push_back(slot.desc.physical_chunk_id);
      out.total_gpu_service_ms += slot.gpu_service_ms;
      merge_chunk_wide_batch(out.batch, slot.batch, slot.desc.pos_offset);
    }
    return out;
  }

  void discard(LogicalTileId logical_tile_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    pending_.erase(logical_tile_id);
  }

  size_t pending_logical_tiles() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return pending_.size();
  }

  size_t pending_chunks() const {
    std::lock_guard<std::mutex> lock(mutex_);
    size_t total = 0;
    for (const auto& kv : pending_) total += kv.second.received;
    return total;
  }

 private:
  struct PendingTile {
    LogicalTileId logical_tile_id = 0;
    U logical_seed = 0;
    V stripe_count = 0;
    V received = 0;
    std::vector<std::optional<CompletedPhysicalChunk>> slots;
  };

  mutable std::mutex mutex_;
  std::map<LogicalTileId, PendingTile> pending_;
};

// Multi-tile candidate batch aggregation window for batched verification when
// multiple small/skewed tiles arrive together, preserving per-tile ownership
// and canonical candidate order.
struct CandidateIndexRef {
  size_t tile_idx = 0;
  size_t cand_idx = 0;
};

template <class TileItem>
class CandidateBatchWindow {
 public:
  struct Entry {
    LogicalTileId logical_tile_id = 0;
    size_t candidate_count = 0;
    TileItem item;
  };

  explicit CandidateBatchWindow(size_t max_tiles = 4, size_t max_candidates = 1024)
      : max_tiles_(std::max<size_t>(1, max_tiles)),
        max_candidates_(std::max<size_t>(1, max_candidates)) {}

  // Returns true when the window has reached max_tiles or max_candidates.
  bool push(LogicalTileId logical_tile_id, size_t candidate_count, TileItem item) {
    entries_.push_back(Entry{logical_tile_id, candidate_count, std::move(item)});
    total_candidates_ += candidate_count;
    return ready_to_flush();
  }

  bool can_accept(size_t next_candidate_count) const {
    if (entries_.empty()) return true;
    if (entries_.size() >= max_tiles_) return false;
    return total_candidates_ + next_candidate_count <= max_candidates_;
  }

  bool ready_to_flush() const {
    return entries_.size() >= max_tiles_ || total_candidates_ >= max_candidates_;
  }

  bool empty() const { return entries_.empty(); }
  size_t tile_count() const { return entries_.size(); }
  size_t candidate_count() const { return total_candidates_; }
  size_t max_tiles() const { return max_tiles_; }
  size_t max_candidates() const { return max_candidates_; }

  std::vector<Entry> flush() {
    std::vector<Entry> out;
    out.swap(entries_);
    total_candidates_ = 0;
    return out;
  }

  static std::vector<CandidateIndexRef> build_flat_index(const std::vector<Entry>& batch) {
    size_t total = 0;
    for (const auto& e : batch) total += e.candidate_count;
    std::vector<CandidateIndexRef> refs;
    refs.reserve(total);
    for (size_t t = 0; t < batch.size(); ++t) {
      for (size_t c = 0; c < batch[t].candidate_count; ++c) {
        refs.push_back(CandidateIndexRef{t, c});
      }
    }
    return refs;
  }

 private:
  size_t max_tiles_ = 4;
  size_t max_candidates_ = 1024;
  size_t total_candidates_ = 0;
  std::vector<Entry> entries_;
};

// Compact O(1)-memory log2 histogram with 8 linear sub-buckets per octave
// (exact for 0..15 us, <6.25% max quantization error up to 2^55 us) for
// tracking stage service times and queue residence times without retaining
// unbounded raw samples in RAM.
class StageLatencyStats {
 public:
  static constexpr unsigned kMaxOctave = 55;
  static constexpr size_t kNumBuckets = 16 + (kMaxOctave - 4 + 1) * 8;

  void record_us(double us) {
    if (!std::isfinite(us) || us < 0.0) us = 0.0;
    if (count_ == 0) {
      min_us_ = us;
      max_us_ = us;
    } else {
      if (us < min_us_) min_us_ = us;
      if (us > max_us_) max_us_ = us;
    }
    ++count_;
    total_us_ += us;
    const U clamped =
        (us >= static_cast<double>(UINT64_MAX)) ? UINT64_MAX : static_cast<U>(us);
    ++buckets_[bucket_for_us(clamped)];
  }

  void record_ms(double ms) { record_us(ms * 1000.0); }

  void record_duration(std::chrono::steady_clock::duration d) {
    record_us(std::chrono::duration<double, std::micro>(d).count());
  }

  void merge(const StageLatencyStats& other) {
    if (other.count_ == 0) return;
    if (count_ == 0) {
      min_us_ = other.min_us_;
      max_us_ = other.max_us_;
    } else {
      min_us_ = std::min(min_us_, other.min_us_);
      max_us_ = std::max(max_us_, other.max_us_);
    }
    count_ += other.count_;
    total_us_ += other.total_us_;
    for (size_t i = 0; i < kNumBuckets; ++i) buckets_[i] += other.buckets_[i];
  }

  U count() const { return count_; }
  double total_ms() const { return total_us_ / 1000.0; }
  double min_ms() const { return count_ ? (min_us_ / 1000.0) : 0.0; }
  double max_ms() const { return count_ ? (max_us_ / 1000.0) : 0.0; }
  double mean_ms() const { return count_ ? (total_us_ / (1000.0 * static_cast<double>(count_))) : 0.0; }

  double quantile_ms(double q) const {
    if (count_ == 0) return 0.0;
    if (q <= 0.0) return min_ms();
    if (q >= 1.0) return max_ms();
    const U target =
        std::max<U>(1ULL, static_cast<U>(std::ceil(q * static_cast<double>(count_))));
    U cum = 0;
    for (size_t i = 0; i < kNumBuckets; ++i) {
      const U b = buckets_[i];
      if (!b) continue;
      if (cum + b >= target) {
        double est_us = 0.0;
        if (i < 16) {
          est_us = static_cast<double>(i);
        } else {
          const unsigned octave = static_cast<unsigned>((i - 16) / 8) + 4;
          const unsigned sub = static_cast<unsigned>((i - 16) % 8);
          const U lo = (U(8) + U(sub)) << (octave - 3);
          const U width = U(1) << (octave - 3);
          const double frac = static_cast<double>(target - cum) / static_cast<double>(b);
          est_us = static_cast<double>(lo) + frac * static_cast<double>(width);
        }
        est_us = std::clamp(est_us, min_us_, max_us_);
        return est_us / 1000.0;
      }
      cum += b;
    }
    return max_ms();
  }

  double p50_ms() const { return quantile_ms(0.50); }
  double p95_ms() const { return quantile_ms(0.95); }
  double p99_ms() const { return quantile_ms(0.99); }

  void reset() {
    count_ = 0;
    total_us_ = 0.0;
    min_us_ = 0.0;
    max_us_ = 0.0;
    buckets_.fill(0);
  }

 private:
  static size_t bucket_for_us(U us) {
    if (us < 16ULL) return static_cast<size_t>(us);
    unsigned msb = 4;
    U v = us >> 4;
    while (v > 1ULL) {
      v >>= 1;
      ++msb;
    }
    if (msb > kMaxOctave) return kNumBuckets - 1;
    const unsigned shift = msb - 3;
    const size_t sub = static_cast<size_t>((us >> shift) & 7ULL);
    return 16 + static_cast<size_t>(msb - 4) * 8 + sub;
  }

  U count_ = 0;
  double total_us_ = 0.0;
  double min_us_ = 0.0;
  double max_us_ = 0.0;
  std::array<U, kNumBuckets> buckets_{};
};

// Bounded thread-safe inter-stage queue with strict capacity cap, backpressure
// accounting, per-item queue residence latency histogram, and clean close()/abort()
// shutdown semantics to prevent deadlocks on normal completion or exceptions.
template <class T>
class BoundedStageQueue {
 public:
  explicit BoundedStageQueue(size_t capacity) : capacity_(std::max<size_t>(1, capacity)) {}

  BoundedStageQueue(const BoundedStageQueue&) = delete;
  BoundedStageQueue& operator=(const BoundedStageQueue&) = delete;

  // Blocks when size >= capacity_. Returns false if closed or aborted.
  bool push(T item) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (closed_ || aborted_) return false;
    if (queue_.size() >= capacity_) {
      ++blocked_pushes_;
      not_full_.wait(lock, [&] { return closed_ || aborted_ || queue_.size() < capacity_; });
      if (closed_ || aborted_) return false;
    }
    queue_.push_back(Envelope{std::move(item), std::chrono::steady_clock::now()});
    ++enqueued_;
    if (queue_.size() > peak_depth_) peak_depth_ = queue_.size();
    lock.unlock();
    not_empty_.notify_one();
    return true;
  }

  // Blocks until an item is available, or returns false when closed+empty or aborted.
  bool pop(T& out, double* out_residence_us = nullptr) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [&] { return aborted_ || !queue_.empty() || closed_; });
    if (aborted_ || queue_.empty()) return false;
    Envelope env = std::move(queue_.front());
    queue_.pop_front();
    const double res_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - env.enqueued_at)
            .count();
    residence_stats_.record_us(res_us);
    ++dequeued_;
    lock.unlock();
    not_full_.notify_one();
    if (out_residence_us) *out_residence_us = res_us;
    out = std::move(env.item);
    return true;
  }

  // Non-blocking pop for opportunistic multi-tile batching.
  bool try_pop(T& out, double* out_residence_us = nullptr) {
    std::unique_lock<std::mutex> lock(mutex_);
    if (aborted_ || queue_.empty()) return false;
    Envelope env = std::move(queue_.front());
    queue_.pop_front();
    const double res_us =
        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - env.enqueued_at)
            .count();
    residence_stats_.record_us(res_us);
    ++dequeued_;
    lock.unlock();
    not_full_.notify_one();
    if (out_residence_us) *out_residence_us = res_us;
    out = std::move(env.item);
    return true;
  }

  // Graceful shutdown: unblocks waiting producers (returning false) while letting
  // consumers drain all already-queued items before returning false.
  void close() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
  }

  // Immediate error/cancel shutdown: drops queued items and unblocks all waiters.
  void abort() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      aborted_ = true;
      closed_ = true;
      queue_.clear();
    }
    not_empty_.notify_all();
    not_full_.notify_all();
  }

  size_t capacity() const { return capacity_; }

  size_t size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
  }

  size_t peak_depth() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return peak_depth_;
  }

  U enqueued() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return enqueued_;
  }

  U dequeued() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return dequeued_;
  }

  U blocked_pushes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return blocked_pushes_;
  }

  bool is_closed() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return closed_;
  }

  bool is_aborted() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return aborted_;
  }

  StageLatencyStats residence_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return residence_stats_;
  }

 private:
  struct Envelope {
    T item;
    std::chrono::steady_clock::time_point enqueued_at;
  };

  const size_t capacity_;
  mutable std::mutex mutex_;
  std::condition_variable not_empty_;
  std::condition_variable not_full_;
  std::deque<Envelope> queue_;
  size_t peak_depth_ = 0;
  U enqueued_ = 0;
  U dequeued_ = 0;
  U blocked_pushes_ = 0;
  bool closed_ = false;
  bool aborted_ = false;
  StageLatencyStats residence_stats_;
};

// Thread-safe first-exception latch shared across decoupled pipeline stages.
class StageErrorSlot {
 public:
  void capture(std::exception_ptr err) {
    if (!err) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!err_) err_ = std::move(err);
  }

  bool has_error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return err_ != nullptr;
  }

  std::exception_ptr error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return err_;
  }

  void rethrow_if_set() const {
    std::exception_ptr e = error();
    if (e) std::rethrow_exception(e);
  }

 private:
  mutable std::mutex mutex_;
  std::exception_ptr err_;
};

// End-to-end telemetry across pipeline stages:
//   gpu_sieve_resieve_cof -> verify -> store
// Emits identical structured summary keys in both `tile` and `staged` modes so
// A/B comparisons parse the exact same fields.
class StageTelemetry {
 public:
  StageTelemetry(std::string mode = "tile", size_t queue_cap = 8, size_t verify_workers = 1)
      : mode_(std::move(mode)), queue_cap_(queue_cap), verify_workers_(verify_workers) {}

  void set_config(std::string mode, size_t queue_cap, size_t verify_workers) {
    std::lock_guard<std::mutex> lock(mutex_);
    mode_ = std::move(mode);
    queue_cap_ = queue_cap;
    verify_workers_ = verify_workers;
  }

  void add_logical_tile(U n = 1) {
    std::lock_guard<std::mutex> lock(mutex_);
    logical_tiles_ += n;
  }

  void add_physical_chunks(U n = 1) {
    std::lock_guard<std::mutex> lock(mutex_);
    physical_chunks_ += n;
  }

  void record_gpu_service_ms(double ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    gpu_service_.record_ms(ms);
  }

  void record_gpu_queue_ms(double ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    gpu_queue_.record_ms(ms);
  }

  void record_verify_service_ms(double ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    verify_service_.record_ms(ms);
  }

  void record_verify_queue_ms(double ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    verify_queue_.record_ms(ms);
  }

  void record_store_service_ms(double ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    store_service_.record_ms(ms);
  }

  void record_store_queue_ms(double ms) {
    std::lock_guard<std::mutex> lock(mutex_);
    store_queue_.record_ms(ms);
  }

  void set_queue_metrics(size_t verify_q_peak,
                         size_t store_q_peak,
                         U blocked_pushes,
                         const StageLatencyStats* verify_q_stats = nullptr,
                         const StageLatencyStats* store_q_stats = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    verify_q_peak_ = std::max(verify_q_peak_, verify_q_peak);
    store_q_peak_ = std::max(store_q_peak_, store_q_peak);
    blocked_pushes_ = blocked_pushes;
    if (verify_q_stats) verify_queue_ = *verify_q_stats;
    if (store_q_stats) store_queue_ = *store_q_stats;
  }

  struct Snapshot {
    std::string mode;
    U logical_tiles = 0;
    U physical_chunks = 0;
    size_t queue_cap = 0;
    size_t verify_workers = 1;
    StageLatencyStats gpu_service;
    StageLatencyStats gpu_queue;
    StageLatencyStats verify_service;
    StageLatencyStats verify_queue;
    StageLatencyStats store_service;
    StageLatencyStats store_queue;
    size_t verify_q_peak = 0;
    size_t store_q_peak = 0;
    U blocked_pushes = 0;
  };

  Snapshot snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return Snapshot{mode_,           logical_tiles_, physical_chunks_, queue_cap_,
                    verify_workers_, gpu_service_,   gpu_queue_,       verify_service_,
                    verify_queue_,   store_service_, store_queue_,     verify_q_peak_,
                    store_q_peak_,   blocked_pushes_};
  }

  std::string format_summary() const {
    const Snapshot s = snapshot();
    std::ostringstream out;
    out << std::fixed << std::setprecision(2)
        << "staged_dataflow mode=" << s.mode
        << " logical_tiles=" << s.logical_tiles
        << " physical_chunks=" << s.physical_chunks
        << " queue_cap=" << s.queue_cap
        << " gpu_svc_ms=" << s.gpu_service.total_ms()
        << " gpu_q_p95_ms=" << s.gpu_queue.p95_ms()
        << " verify_svc_ms=" << s.verify_service.total_ms()
        << " verify_q_p95_ms=" << s.verify_queue.p95_ms()
        << " verify_q_peak=" << s.verify_q_peak
        << " store_svc_ms=" << s.store_service.total_ms()
        << " store_q_p95_ms=" << s.store_queue.p95_ms()
        << " store_q_peak=" << s.store_q_peak
        << " blocked_pushes=" << s.blocked_pushes
        << " verify_workers=" << s.verify_workers;
    return out.str();
  }

 private:
  mutable std::mutex mutex_;
  std::string mode_ = "tile";
  U logical_tiles_ = 0;
  U physical_chunks_ = 0;
  size_t queue_cap_ = 8;
  size_t verify_workers_ = 1;
  StageLatencyStats gpu_service_;
  StageLatencyStats gpu_queue_;
  StageLatencyStats verify_service_;
  StageLatencyStats verify_queue_;
  StageLatencyStats store_service_;
  StageLatencyStats store_queue_;
  size_t verify_q_peak_ = 0;
  size_t store_q_peak_ = 0;
  U blocked_pushes_ = 0;
};

// CUDA Graph compatibility evaluation helper (Issue #24 / ARCH-01).
//
// In GNFS sieving, candidate counts (after bitmap/score filtering), CSR hit-list
// sizes (varying per prime density and special-q), and cofactor/ECM fallback
// distributions are strictly data-dependent and vary substantially across tiles.
// Capturing a single static CUDA Graph across heterogeneous tiles therefore incurs
// per-tile graph-update / re-instantiation overhead or requires device-side
// conditional nodes plus over-provisioned worst-case buffers (which conflicts with
// dynamic VRAM budgeting in #27 and WDDM bounded dispatch limits in #46).
// By contrast, the bounded staged dataflow pipeline preserves WDDM constraints (#46),
// dynamic BudgetScheduler striping (#27), and exact dedup (#41) while decoupling
// GPU execution, host Boost verification, and ordered shard persistence.
struct CudaGraphFeasibility {
  bool static_graph_recommended = false;
  bool requires_per_tile_update = false;
  std::string recommended_executor;
  std::string reason;
};

inline CudaGraphFeasibility evaluate_cuda_graph_feasibility(bool dynamic_candidate_counts,
                                                            bool dynamic_csr_sizes,
                                                            bool wddm_bounded_dispatch,
                                                            bool dynamic_budget_striping) {
  CudaGraphFeasibility res;
  if (dynamic_candidate_counts || dynamic_csr_sizes || dynamic_budget_striping) {
    res.static_graph_recommended = false;
    res.requires_per_tile_update = true;
    res.recommended_executor = "staged_bounded_streams";
    res.reason =
        "data-dependent candidate/CSR sizes and dynamic budget striping require per-tile "
        "launch geometry updates; bounded staged streams avoid graph update overhead while "
        "preserving WDDM (#46) and VRAM budget (#27) invariants";
    return res;
  }
  if (wddm_bounded_dispatch) {
    res.static_graph_recommended = false;
    res.requires_per_tile_update = false;
    res.recommended_executor = "staged_bounded_streams";
    res.reason =
        "WDDM bounded dispatch benefits from incremental stream submission rather than "
        "monolithic graph submission";
    return res;
  }
  res.static_graph_recommended = true;
  res.requires_per_tile_update = false;
  res.recommended_executor = "cuda_graph_static";
  res.reason = "fixed launch geometry and static buffer sizes permit zero-update CUDA Graph replay";
  return res;
}

}  // namespace gnfs
