#pragma once
#include "core.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace gnfs {

// Thread-safe FIFO queue delivering completed tile jobs in completion order
// rather than submission order (eliminates head-of-line blocking).
template <class T>
class CompletionQueue {
 public:
  void push(T item) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      queue_.push_back(std::move(item));
    }
    cv_.notify_one();
  }

  T pop() {
    std::unique_lock<std::mutex> lock(mutex_);
    cv_.wait(lock, [&] { return !queue_.empty(); });
    T item = std::move(queue_.front());
    queue_.pop_front();
    return item;
  }

  bool try_pop(T& out) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (queue_.empty()) return false;
    out = std::move(queue_.front());
    queue_.pop_front();
    return true;
  }

  size_t size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_.size();
  }

 private:
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<T> queue_;
};

// Reorders out-of-order completed tiles into strict monotonic sequence order
// (tile submission / tile-ID order) before shard/journal commits.
template <class T>
class TileReorderBuffer {
 public:
  explicit TileReorderBuffer(U start_seq = 0) : next_seq_(start_seq) {}

  void push(U seq, T item) {
    if (seq < next_seq_) {
      throw std::logic_error("tile reorder buffer received already-committed sequence id");
    }
    auto res = buffer_.emplace(seq, std::move(item));
    if (!res.second) {
      throw std::logic_error("tile reorder buffer received duplicate sequence id");
    }
    if (buffer_.size() > peak_pending_) peak_pending_ = buffer_.size();
    if (seq != next_seq_) ++out_of_order_;
  }

  bool ready() const {
    return buffer_.find(next_seq_) != buffer_.end();
  }

  std::optional<T> pop_ready() {
    auto it = buffer_.find(next_seq_);
    if (it == buffer_.end()) return std::nullopt;
    T item = std::move(it->second);
    buffer_.erase(it);
    ++next_seq_;
    return item;
  }

  template <class Fn>
  size_t drain_ready(Fn&& fn) {
    size_t drained = 0;
    for (;;) {
      auto it = buffer_.find(next_seq_);
      if (it == buffer_.end()) break;
      U seq = it->first;
      T item = std::move(it->second);
      buffer_.erase(it);
      ++next_seq_;
      fn(seq, std::move(item));
      ++drained;
    }
    return drained;
  }

  size_t pending() const { return buffer_.size(); }
  U next_seq() const { return next_seq_; }
  size_t peak_pending() const { return peak_pending_; }
  U out_of_order_count() const { return out_of_order_; }

  void reset(U start_seq = 0) {
    buffer_.clear();
    next_seq_ = start_seq;
    peak_pending_ = 0;
    out_of_order_ = 0;
  }

 private:
  U next_seq_ = 0;
  std::map<U, T> buffer_;
  size_t peak_pending_ = 0;
  U out_of_order_ = 0;
};

// Fixed worker pool for concurrent GPU tile execution. Avoids per-tile
// std::async thread creation overhead and enforces bounded concurrency.
class DispatchPool {
 public:
  explicit DispatchPool(size_t workers) {
    size_t n = std::max<size_t>(1, workers);
    threads_.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      threads_.emplace_back([this] { worker(); });
    }
  }

  DispatchPool(const DispatchPool&) = delete;
  DispatchPool& operator=(const DispatchPool&) = delete;

  ~DispatchPool() {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : threads_) {
      if (t.joinable()) t.join();
    }
  }

  size_t worker_count() const { return threads_.size(); }

  void submit(std::function<void()> fn) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (stop_) throw std::runtime_error("dispatch pool already stopped");
      tasks_.push_back(std::move(fn));
    }
    cv_.notify_one();
  }

 private:
  void worker() {
    for (;;) {
      std::function<void()> fn;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [&] { return stop_ || !tasks_.empty(); });
        if (stop_ && tasks_.empty()) return;
        fn = std::move(tasks_.front());
        tasks_.pop_front();
      }
      fn();
    }
  }

  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> tasks_;
  std::vector<std::thread> threads_;
  bool stop_ = false;
};

// Conservative host-side estimate of a tile's peak GPU working set (bytes).
// Calibrated to the RSA-129 observation (~0.4 GiB per 8192x4096 tile).
inline size_t estimate_tile_bytes(U points, size_t fb_entries, V limbs) {
  constexpr size_t bytes_per_point = 12;
  constexpr size_t bytes_per_entry = 16;
  constexpr size_t bytes_per_limb_scratch = 65536;
  auto sat_add = [](size_t a, size_t b) {
    return a > std::numeric_limits<size_t>::max() - b
               ? std::numeric_limits<size_t>::max()
               : a + b;
  };
  auto sat_mul = [](size_t a, size_t b) {
    return (b && a > std::numeric_limits<size_t>::max() / b)
               ? std::numeric_limits<size_t>::max()
               : a * b;
  };
  size_t total = sat_mul(static_cast<size_t>(points), bytes_per_point);
  total = sat_add(total, sat_mul(fb_entries, bytes_per_entry));
  total = sat_add(total, sat_mul(static_cast<size_t>(limbs), bytes_per_limb_scratch));
  return total;
}

// Compute a proactive horizontal stripe count when an explicit GPU memory
// budget is configured and a tile's estimated footprint exceeds its fair share.
// Returns 1 when budget_bytes == 0 (no explicit budget) or the tile fits.
// GPU OOM split-retry inside src/gpu.cpp remains the final fallback.
inline V recommended_stripe_count(Tile t,
                                  size_t fb_entries,
                                  V limbs,
                                  size_t budget_bytes,
                                  size_t inflight_depth) {
  if (!budget_bytes || t.h <= 1) return 1;
  size_t depth = std::max<size_t>(1, inflight_depth);
  size_t slot_budget = std::max<size_t>(1, budget_bytes / depth);
  // Reserve 25% headroom for shared tables, allocator rounding, and transient buffers.
  size_t usable_slot = slot_budget - slot_budget / 4;
  size_t fixed = estimate_tile_bytes(0, fb_entries, limbs);
  if (fixed >= usable_slot) return t.h;
  size_t per_tile_budget = usable_slot - fixed;
  size_t full_points_bytes = estimate_tile_bytes(U(t.w) * t.h, 0, 0);
  if (full_points_bytes <= per_tile_budget) return 1;
  size_t stripes = (full_points_bytes + per_tile_budget - 1) / per_tile_budget;
  if (stripes > t.h) stripes = t.h;
  return V(std::max<size_t>(1, stripes));
}

// Split a tile horizontally (along h) into `stripes` contiguous non-overlapping
// subtiles covering the exact same lattice points.
inline std::vector<Tile> split_tile_stripes(Tile t, V stripes) {
  if (stripes <= 1 || t.h <= 1) return {t};
  V n = std::min(stripes, t.h);
  std::vector<Tile> out;
  out.reserve(n);
  V base_h = t.h / n;
  V rem = t.h % n;
  I j = t.j0;
  for (V s = 0; s < n; ++s) {
    V sh = base_h + (s < rem ? 1 : 0);
    Tile part = t;
    part.j0 = j;
    part.h = sh;
    out.push_back(part);
    j += I(sh);
  }
  return out;
}

}  // namespace gnfs
