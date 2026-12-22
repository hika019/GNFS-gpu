#include "src/tile_reorder.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

int main() {
  using namespace gnfs;

  // 1. TileReorderBuffer: out-of-order pushes drain in strict ascending seq order.
  {
    TileReorderBuffer<std::string> buf(0);
    assert(!buf.ready());
    assert(buf.pending() == 0);
    assert(buf.next_seq() == 0);

    buf.push(2, "t2");
    buf.push(4, "t4");
    buf.push(1, "t1");
    assert(!buf.ready());
    assert(buf.pending() == 3);
    assert(buf.out_of_order_count() == 3);

    std::vector<std::pair<U, std::string>> committed;
    assert(buf.drain_ready([&](U seq, std::string&& v) { committed.emplace_back(seq, std::move(v)); }) == 0);

    buf.push(0, "t0");
    assert(buf.ready());
    assert(buf.drain_ready([&](U seq, std::string&& v) { committed.emplace_back(seq, std::move(v)); }) == 3);
    assert(committed.size() == 3);
    assert(committed[0].first == 0 && committed[0].second == "t0");
    assert(committed[1].first == 1 && committed[1].second == "t1");
    assert(committed[2].first == 2 && committed[2].second == "t2");
    assert(buf.next_seq() == 3);
    assert(buf.pending() == 1);
    assert(buf.peak_pending() == 4);

    buf.push(3, "t3");
    assert(buf.drain_ready([&](U seq, std::string&& v) { committed.emplace_back(seq, std::move(v)); }) == 2);
    assert(committed.size() == 5);
    assert(committed[3].first == 3 && committed[3].second == "t3");
    assert(committed[4].first == 4 && committed[4].second == "t4");
    assert(buf.pending() == 0);

    // Duplicate and stale sequence ids must throw.
    bool stale = false;
    try {
      buf.push(2, "old");
    } catch (const std::logic_error&) {
      stale = true;
    }
    assert(stale);

    buf.push(6, "t6");
    bool dup = false;
    try {
      buf.push(6, "t6_dup");
    } catch (const std::logic_error&) {
      dup = true;
    }
    assert(dup);
  }

  // 2. CompletionQueue + DispatchPool: faster newer tile completes BEFORE slower older tile
  //    (no head-of-line blocking), while TileReorderBuffer commits strictly in order.
  {
    struct Job {
      U seq;
      int sleep_ms;
      std::exception_ptr err;
    };
    CompletionQueue<std::unique_ptr<Job>> completed;
    DispatchPool pool(4);
    assert(pool.worker_count() == 4);

    std::vector<int> delays = {120, 10, 5, 15, 0, 10};
    for (U i = 0; i < delays.size(); ++i) {
      auto j = std::make_unique<Job>(Job{i, delays[i], nullptr});
      Job* raw = j.release();
      pool.submit([raw, &completed] {
        std::unique_ptr<Job> owned(raw);
        if (owned->sleep_ms > 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(owned->sleep_ms));
        }
        completed.push(std::move(owned));
      });
    }

    std::vector<U> completion_order;
    std::vector<U> commit_order;
    TileReorderBuffer<U> reorder(0);
    for (size_t i = 0; i < delays.size(); ++i) {
      auto done = completed.pop();
      assert(!done->err);
      completion_order.push_back(done->seq);
      reorder.push(done->seq, done->seq);
      reorder.drain_ready([&](U seq, U&&) { commit_order.push_back(seq); });
    }
    // Tile 0 slept 120ms while others slept <= 15ms, so tile 0 must NOT be first to complete.
    assert(completion_order.front() != 0);
    assert(reorder.out_of_order_count() > 0);
    // Commit order must still be strictly 0..5.
    assert(commit_order == (std::vector<U>{0, 1, 2, 3, 4, 5}));
  }

  // 3. Pre-launch memory budget estimation and horizontal stripe splitting.
  {
    Tile t{1, 2, 0, 1, -4096, 1, 8192, 4096};
    // ~0.4 GiB class check for RSA-129-size tile.
    size_t est = estimate_tile_bytes(U(t.w) * t.h, 1000000, 8);
    assert(est > 300ULL * 1024 * 1024);
    assert(est < 1024ULL * 1024 * 1024);

    // No explicit budget -> never split proactively.
    assert(recommended_stripe_count(t, 1000000, 8, 0, 6) == 1);

    // Generous budget -> never split proactively.
    assert(recommended_stripe_count(t, 1000000, 8, 16ULL * 1024 * 1024 * 1024, 6) == 1);

    // Tight budget across 6 inflight slots -> proactive split > 1.
    V stripes = recommended_stripe_count(t, 1000000, 8, 1024ULL * 1024 * 1024, 6);
    assert(stripes > 1);
    assert(stripes <= t.h);

    auto parts = split_tile_stripes(t, stripes);
    assert(parts.size() == stripes);
    I expected_j = t.j0;
    U total_h = 0;
    for (const auto& p : parts) {
      assert(p.a0 == t.a0 && p.a1 == t.a1 && p.b0 == t.b0 && p.b1 == t.b1);
      assert(p.lo == t.lo && p.w == t.w);
      assert(p.j0 == expected_j);
      assert(p.h > 0);
      expected_j += I(p.h);
      total_h += p.h;
    }
    assert(total_h == t.h);

    // Edge case: splitting into more stripes than height clamps to h.
    Tile tiny{1, 0, 0, 1, -4, 5, 8, 3};
    auto tiny_parts = split_tile_stripes(tiny, 10);
    assert(tiny_parts.size() == 3);
    assert(tiny_parts[0].j0 == 5 && tiny_parts[0].h == 1);
    assert(tiny_parts[1].j0 == 6 && tiny_parts[1].h == 1);
    assert(tiny_parts[2].j0 == 7 && tiny_parts[2].h == 1);
  }

  // 4. Overflow saturation on estimate_tile_bytes.
  {
    size_t sat = estimate_tile_bytes(UINT64_MAX, 100, 10);
    assert(sat == std::numeric_limits<size_t>::max());
  }

  std::cout << "tile_reorder_unit OK\n";
  return 0;
}
