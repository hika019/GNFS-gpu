#pragma once
#include "core.hpp"
#include "log.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace gnfs {

struct ShardRelation {
  I a = 0, b = 0;
  std::array<std::vector<U>, 2> factors;
};

struct ShardRecord {
  U index = 0;
  U q = 0;
  U root = 0;
  Tile tile{};
  std::vector<ShardRelation> relations;
  double secs = 0.0;
};

// Format a single tile shard in the exact raw-v1/raw-v2 text layout read by
// tools/finish.py and tools/msieve.py.
inline std::string format_shard(const ShardRecord& rec) {
  std::ostringstream out;
  const Tile& t = rec.tile;
  out << "# GNFS-GPU tile " << rec.index << " q=" << rec.q << " root=" << rec.root
      << " a0=" << t.a0 << " b0=" << t.b0 << " a1=" << t.a1 << " b1=" << t.b1
      << " lo=" << t.lo << " j0=" << t.j0 << " w=" << t.w << " h=" << t.h << '\n';
  for (const auto& rel : rec.relations) {
    out << std::dec << rel.a << ',' << rel.b;
    for (const auto& fs : rel.factors) {
      out << ':';
      bool first = true;
      for (U p : fs) {
        if (!first) out << ',';
        out << std::hex << p;
        first = false;
      }
    }
    out << '\n';
  }
  out << std::dec << "# Total " << rec.relations.size() << " reports ["
      << (rec.relations.empty() ? 0.0 : rec.secs / double(rec.relations.size()))
      << "s/r, " << rec.relations.size() << "r/sq]\n";
  return out.str();
}

// Asynchronous, crash-safe relation shard writer.
//
// Manifest suffix:
//   raw-v2 = every verified relation is written (exact)
//   raw-v1 = the directory may hold shards from the lossy geometric heuristic
//            (GNFS_GEOMETRIC_DEDUP=1, and older directories).
// Exact shards may be added to a raw-v1 directory (it stays raw-v1); heuristic
// shards never enter raw-v2.
//
// Crash/resume safety:
//   Each shard is formatted on the background writer thread, written completely
//   to `tile-<index>.rels.tmp`, closed and error-checked, then atomically
//   renamed to `tile-<index>.rels`. Only the final renamed file is recognized
//   by `done(index)` and by `tools/finish.py`.
class AsyncShardWriter {
 public:
  using WriteHook = std::function<void(const std::filesystem::path&, const std::string&)>;

  explicit AsyncShardWriter(const std::string& name,
                            const std::string& fingerprint,
                            bool geometric,
                            bool async_mode = true,
                            size_t max_queue = 256,
                            WriteHook write_hook = nullptr)
      : dir_(name),
        async_(async_mode && !name.empty()),
        max_queue_(max_queue ? max_queue : 1),
        write_hook_(std::move(write_hook)) {
    if (name.empty()) return;
    std::filesystem::create_directories(dir_);
    auto manifest = dir_ / "manifest.txt";
    if (std::filesystem::exists(manifest)) {
      std::ifstream in(manifest, std::ios::binary);
      std::string line;
      std::getline(in, line);
      if (!in) throw std::runtime_error("relation directory settings mismatch");
      if (line == fingerprint + " raw-v2") {
        if (geometric) {
          throw std::runtime_error(
              "GNFS_GEOMETRIC_DEDUP=1 would mix heuristic shards into a raw-v2 (exact) relation directory");
        }
      } else if (line == fingerprint + " raw-v1") {
        if (!geometric) {
          std::cerr << log_stamp()
                    << "warning: raw-v1 relation directory; earlier shards may omit relations dropped by the geometric dedup heuristic\n";
        }
      } else {
        throw std::runtime_error("relation directory settings mismatch");
      }
    } else {
      std::ofstream out(manifest, std::ios::binary | std::ios::trunc);
      out << fingerprint << (geometric ? " raw-v1" : " raw-v2") << '\n';
      out.close();
      if (!out) throw std::runtime_error("relation manifest write failed");
    }
    if (async_) {
      worker_ = std::thread([this] { run(); });
    }
  }

  AsyncShardWriter(const AsyncShardWriter&) = delete;
  AsyncShardWriter& operator=(const AsyncShardWriter&) = delete;

  ~AsyncShardWriter() {
    if (worker_.joinable()) {
      {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
      }
      not_empty_.notify_all();
      not_full_.notify_all();
      worker_.join();
    }
  }

  std::filesystem::path path(U i) const {
    return dir_ / ("tile-" + std::to_string(i) + ".rels");
  }

  bool done(U i) const {
    return !dir_.empty() && std::filesystem::is_regular_file(path(i));
  }

  bool enabled() const { return !dir_.empty(); }

  void commit(U i, U q, U r, Tile t, std::vector<ShardRelation> rels, double secs) {
    ShardRecord rec;
    rec.index = i;
    rec.q = q;
    rec.root = r;
    rec.tile = t;
    rec.relations = std::move(rels);
    rec.secs = secs;
    commit(std::move(rec));
  }

  void commit(ShardRecord rec) {
    if (dir_.empty()) return;
    if (!async_) {
      write_one(rec);
      return;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    if (error_) std::rethrow_exception(error_);
    not_full_.wait(lock, [&] { return error_ || stop_ || queue_.size() < max_queue_; });
    if (error_) std::rethrow_exception(error_);
    if (stop_) throw std::runtime_error("relation shard writer already stopped");
    queue_.push_back(std::move(rec));
    if (queue_.size() > queue_peak_) queue_peak_ = queue_.size();
    not_empty_.notify_one();
  }

  // Wait until all queued shards have been atomically renamed to disk, and
  // rethrow any I/O failure encountered by the background writer thread.
  void flush() {
    if (!async_) {
      if (error_) std::rethrow_exception(error_);
      return;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    idle_.wait(lock, [&] { return error_ || (queue_.empty() && !writing_); });
    if (error_) std::rethrow_exception(error_);
  }

  void rethrow_if_error() const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error_) std::rethrow_exception(error_);
  }

  U written_shards() const { return written_shards_.load(std::memory_order_relaxed); }
  U written_relations() const { return written_relations_.load(std::memory_order_relaxed); }
  size_t queue_peak() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return queue_peak_;
  }
  double writer_seconds() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return writer_seconds_;
  }

 private:
  void write_one(const ShardRecord& rec) {
    auto t0 = std::chrono::steady_clock::now();
    std::filesystem::path final_path = path(rec.index);
    std::string payload = format_shard(rec);
    if (write_hook_) {
      write_hook_(final_path, payload);
    } else {
      std::filesystem::path tmp = final_path;
      tmp += ".tmp";
      std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
      if (!out) throw std::runtime_error("cannot create relation shard");
      out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
      out.close();
      if (!out) throw std::runtime_error("relation shard write failed");
      std::filesystem::rename(tmp, final_path);
    }
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    written_shards_.fetch_add(1, std::memory_order_relaxed);
    written_relations_.fetch_add(rec.relations.size(), std::memory_order_relaxed);
    {
      std::lock_guard<std::mutex> lock(mutex_);
      writer_seconds_ += elapsed;
    }
  }

  void run() {
    for (;;) {
      ShardRecord rec;
      {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] { return stop_ || !queue_.empty(); });
        if (queue_.empty()) {
          if (stop_) {
            idle_.notify_all();
            return;
          }
          continue;
        }
        rec = std::move(queue_.front());
        queue_.pop_front();
        writing_ = true;
        not_full_.notify_one();
      }
      std::exception_ptr err;
      try {
        write_one(rec);
      } catch (...) {
        err = std::current_exception();
      }
      {
        std::lock_guard<std::mutex> lock(mutex_);
        writing_ = false;
        if (err) {
          if (!error_) error_ = err;
          stop_ = true;
          not_full_.notify_all();
          idle_.notify_all();
          return;
        }
        if (queue_.empty()) {
          idle_.notify_all();
        }
      }
    }
  }

  std::filesystem::path dir_;
  bool async_ = true;
  size_t max_queue_ = 256;
  WriteHook write_hook_;
  mutable std::mutex mutex_;
  std::condition_variable not_empty_;
  std::condition_variable not_full_;
  std::condition_variable idle_;
  std::deque<ShardRecord> queue_;
  size_t queue_peak_ = 0;
  double writer_seconds_ = 0.0;
  bool writing_ = false;
  bool stop_ = false;
  std::exception_ptr error_;
  std::thread worker_;
  std::atomic<U> written_shards_{0};
  std::atomic<U> written_relations_{0};
};

}  // namespace gnfs
