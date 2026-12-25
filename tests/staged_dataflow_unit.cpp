#include "src/planner.hpp"
#include "src/staged_dataflow.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace gnfs;

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
  if (_putenv_s(name, value ? value : "") != 0)
    throw std::runtime_error("failed to update environment variable");
#else
  if (value) {
    if (setenv(name, value, 1) != 0)
      throw std::runtime_error("failed to set environment variable");
  } else {
    if (unsetenv(name) != 0)
      throw std::runtime_error("failed to unset environment variable");
  }
#endif
}

struct EnvGuard {
  std::string name;
  std::optional<std::string> saved;
  explicit EnvGuard(const char* key) : name(key) {
    if (const char* v = std::getenv(key)) saved = std::string(v);
  }
  ~EnvGuard() { set_env_var(name.c_str(), saved ? saved->c_str() : nullptr); }
};

PlanConfig parse_vec(const std::vector<std::string>& args) {
  std::vector<const char*> ptrs;
  ptrs.reserve(args.size());
  for (const auto& s : args) ptrs.push_back(s.c_str());
  return parse_plan(static_cast<int>(ptrs.size()), ptrs.data());
}

WideBatch make_stripe_batch(Tile slice,
                            const std::vector<V>& local_positions,
                            bool use_32bit_factors,
                            V seed_tag) {
  WideBatch b;
  b.points = U(slice.w) * slice.h;
  b.res_limbs = {1, 2};
  b.rejected = 3;
  b.filtered_candidates = local_positions.size();
  b.gpu_cofactor_sides = local_positions.size() * 2;
  b.gpu_rejected_sides = 0;
  b.factor_stride = 2;
  b.factors_are_32 = use_32bit_factors;
  b.has_hits = true;
  b.hit_offsets[0] = {0};
  b.hit_offsets[1] = {0};

  for (size_t i = 0; i < local_positions.size(); ++i) {
    V pos = local_positions[i];
    Candidate c = point(slice, pos);
    b.candidates.push_back(c);
    b.residuals.push_back(100 + seed_tag + V(i));
    b.residuals.push_back(200 + seed_tag + V(i));
    b.residuals.push_back(300 + seed_tag + V(i));

    b.factor_status.push_back(1);
    b.factor_status.push_back(1);
    if (use_32bit_factors) {
      b.factors32.push_back(101 + seed_tag);
      b.factors32.push_back(0);
      b.factors32.push_back(211 + seed_tag);
      b.factors32.push_back(0);
    } else {
      b.factors.push_back(1000000000039ULL + seed_tag);
      b.factors.push_back(0);
      b.factors.push_back(1000000000061ULL + seed_tag);
      b.factors.push_back(0);
    }

    b.hit_primes[0].push_back(2);
    b.hit_primes[0].push_back(3 + seed_tag);
    b.hit_offsets[0].push_back(b.hit_primes[0].size());

    b.hit_primes[1].push_back(5 + seed_tag);
    b.hit_offsets[1].push_back(b.hit_primes[1].size());
  }
  return b;
}

// 1. BoundedStageQueue: strict capacity cap, blocking backpressure, close() drain, and abort().
void test_bounded_stage_queue() {
  constexpr size_t kCap = 3;
  constexpr int kTotal = 20;
  BoundedStageQueue<int> q(kCap);
  assert(q.capacity() == kCap);
  assert(q.size() == 0);

  std::atomic<int> pushed{0};
  std::thread producer([&]() {
    for (int i = 0; i < kTotal; ++i) {
      bool ok = q.push(i);
      assert(ok);
      pushed.fetch_add(1, std::memory_order_release);
    }
    q.close();
  });

  // Give producer time to fill queue and block at kCap.
  auto wait_start = std::chrono::steady_clock::now();
  while (q.blocked_pushes() == 0 &&
         std::chrono::steady_clock::now() - wait_start < std::chrono::seconds(2)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  assert(q.size() <= kCap);
  assert(q.peak_depth() <= kCap);
  assert(q.blocked_pushes() > 0);
  assert(pushed.load(std::memory_order_acquire) == int(kCap));

  std::vector<int> received;
  int val = -1;
  double res_us = -1.0;
  while (q.pop(val, &res_us)) {
    assert(res_us >= 0.0);
    received.push_back(val);
    if (received.size() < 5) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }
  producer.join();

  assert(received.size() == size_t(kTotal));
  for (size_t i = 0; i < size_t(kTotal); ++i) assert(received[i] == int(i));
  assert(q.peak_depth() == kCap);
  assert(q.enqueued() == U(kTotal));
  assert(q.dequeued() == U(kTotal));
  assert(q.blocked_pushes() > 0);
  assert(q.is_closed());
  assert(!q.is_aborted());
  assert(!q.push(999));

  const StageLatencyStats st = q.residence_stats();
  assert(st.count() == U(kTotal));
  assert(st.max_ms() >= st.min_ms());
  assert(st.p95_ms() >= st.p50_ms());

  // Graceful close() with remaining queued items: blocked producer returns false,
  // consumer still drains already-enqueued items cleanly.
  {
    BoundedStageQueue<int> cq(2);
    assert(cq.push(10));
    assert(cq.push(20));
    std::atomic<bool> third_ok{true};
    std::thread blocked_prod([&]() { third_ok.store(cq.push(30)); });
    auto t0 = std::chrono::steady_clock::now();
    while (cq.blocked_pushes() == 0 &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    cq.close();
    blocked_prod.join();
    assert(!third_ok.load());

    int x = 0;
    assert(cq.pop(x) && x == 10);
    assert(cq.pop(x) && x == 20);
    assert(!cq.pop(x));
  }

  // Immediate abort(): drops queued items and unblocks both producers and consumers.
  {
    BoundedStageQueue<int> aq(1);
    assert(aq.push(1));
    std::atomic<bool> prod_res{true};
    std::thread prod([&]() { prod_res.store(aq.push(2)); });
    auto t0 = std::chrono::steady_clock::now();
    while (aq.blocked_pushes() == 0 &&
           std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    aq.abort();
    prod.join();
    assert(!prod_res.load());
    assert(aq.is_aborted());
    assert(aq.size() == 0);
    int out = 0;
    assert(!aq.pop(out));
  }
}

// 2. StageLatencyStats compact log2 histogram accuracy.
void test_stage_latency_stats() {
  StageLatencyStats st;
  assert(st.count() == 0);
  assert(st.total_ms() == 0.0);
  assert(st.p50_ms() == 0.0 && st.p95_ms() == 0.0 && st.p99_ms() == 0.0);

  for (int i = 1; i <= 100; ++i) {
    st.record_ms(static_cast<double>(i));
  }
  assert(st.count() == 100);
  assert(std::abs(st.total_ms() - 5050.0) < 1e-6);
  assert(std::abs(st.min_ms() - 1.0) < 1e-6);
  assert(std::abs(st.max_ms() - 100.0) < 1e-6);
  assert(std::abs(st.mean_ms() - 50.5) < 1e-6);
  assert(std::abs(st.p50_ms() - 50.0) <= 3.0);
  assert(std::abs(st.p95_ms() - 95.0) <= 4.0);
  assert(std::abs(st.p99_ms() - 99.0) <= 2.0);
  assert(st.min_ms() <= st.p50_ms());
  assert(st.p50_ms() <= st.p95_ms());
  assert(st.p95_ms() <= st.p99_ms());
  assert(st.p99_ms() <= st.max_ms());

  // Constant distribution must report exact value across all quantiles.
  StageLatencyStats constant;
  for (int i = 0; i < 64; ++i) constant.record_ms(7.5);
  assert(std::abs(constant.min_ms() - 7.5) < 1e-6);
  assert(std::abs(constant.p50_ms() - 7.5) < 1e-6);
  assert(std::abs(constant.p95_ms() - 7.5) < 1e-6);
  assert(std::abs(constant.p99_ms() - 7.5) < 1e-6);
  assert(std::abs(constant.max_ms() - 7.5) < 1e-6);

  // Exact microsecond buckets 0..15 us and merge().
  StageLatencyStats a, b;
  for (int i = 0; i < 8; ++i) a.record_us(static_cast<double>(i));
  for (int i = 8; i < 16; ++i) b.record_us(static_cast<double>(i));
  a.merge(b);
  assert(a.count() == 16);
  assert(std::abs(a.min_ms() - 0.0) < 1e-9);
  assert(std::abs(a.max_ms() - 0.015) < 1e-9);
  assert(a.p50_ms() >= 0.006 && a.p50_ms() <= 0.009);
}

// 3. LogicalTileId vs PhysicalChunkId separation & out-of-order ChunkAggregator merging.
void test_logical_physical_chunk_aggregator() {
  const LogicalTileId logical_id = 42;
  const Tile logical_tile{1, 2, 0, 1, -8, 1, 16, 9};
  std::atomic<PhysicalChunkId> next_chunk{100};

  auto chunks = plan_physical_chunks(logical_id, logical_tile, 3, next_chunk);
  assert(chunks.size() == 3);
  assert(next_chunk.load() == 103);

  const U expected_seed = logical_tile_seed(logical_id);
  V expected_offset = 0;
  for (V s = 0; s < 3; ++s) {
    assert(chunks[s].logical_tile_id == logical_id);
    assert(chunks[s].physical_chunk_id == 100 + s);
    assert(chunks[s].stripe_index == s);
    assert(chunks[s].stripe_count == 3);
    assert(chunks[s].pos_offset == expected_offset);
    assert(chunks[s].logical_seed == expected_seed);
    expected_offset += V(U(chunks[s].tile_slice.w) * chunks[s].tile_slice.h);
  }
  assert(expected_offset == V(U(logical_tile.w) * logical_tile.h));

  // Re-planning on retry allocates new physical_chunk_ids while keeping logical_seed identical.
  auto retry_chunks = plan_physical_chunks(logical_id, logical_tile, 3, next_chunk);
  assert(retry_chunks[0].physical_chunk_id == 103);
  assert(retry_chunks[0].logical_seed == expected_seed);

  // Build stripe batches (mix 32-bit and 64-bit factors to also verify widening in merge).
  WideBatch b0 = make_stripe_batch(chunks[0].tile_slice, {1, 17}, true, 0);
  WideBatch b1 = make_stripe_batch(chunks[1].tile_slice, {3}, false, 10);
  WideBatch b2 = make_stripe_batch(chunks[2].tile_slice, {0, 15, 31}, true, 20);

  // Feed chunks strictly out-of-order: [2, 0, 1].
  ChunkAggregator agg;
  assert(!agg.add_chunk(CompletedPhysicalChunk{chunks[2], b2, 2.5}).has_value());
  assert(agg.pending_logical_tiles() == 1);
  assert(agg.pending_chunks() == 1);

  assert(!agg.add_chunk(CompletedPhysicalChunk{chunks[0], b0, 1.5}).has_value());
  assert(agg.pending_chunks() == 2);

  // Duplicate stripe must throw.
  bool dup_threw = false;
  try {
    (void)agg.add_chunk(CompletedPhysicalChunk{chunks[0], b0, 1.0});
  } catch (const std::logic_error&) {
    dup_threw = true;
  }
  assert(dup_threw);

  auto assembled = agg.add_chunk(CompletedPhysicalChunk{chunks[1], b1, 3.0});
  assert(assembled.has_value());
  assert(agg.pending_logical_tiles() == 0);
  assert(agg.pending_chunks() == 0);

  // Verify exact canonical order [0, 1, 2], pos_offsets, coordinates, seed, and metadata.
  assert(assembled->logical_tile_id == logical_id);
  assert(assembled->logical_seed == expected_seed);
  assert(assembled->stripe_count == 3);
  assert(assembled->physical_chunk_ids == (std::vector<PhysicalChunkId>{100, 101, 102}));
  assert(std::abs(assembled->total_gpu_service_ms - 7.0) < 1e-6);

  const WideBatch& merged = assembled->batch;
  assert(merged.points == U(logical_tile.w) * logical_tile.h);
  assert(merged.candidates.size() == 6);
  const std::vector<V> expected_pos = {
      1 + chunks[0].pos_offset,  17 + chunks[0].pos_offset, 3 + chunks[1].pos_offset,
      0 + chunks[2].pos_offset,  15 + chunks[2].pos_offset, 31 + chunks[2].pos_offset,
  };
  for (size_t i = 0; i < expected_pos.size(); ++i) {
    assert(merged.candidates[i].pos == expected_pos[i]);
    Candidate ref = point(logical_tile, expected_pos[i]);
    assert(merged.candidates[i].a == ref.a && merged.candidates[i].b == ref.b);
  }
  // Mixed 32/64-bit factors must have widened cleanly to 64-bit without loss.
  assert(!merged.factors_are_32);
  assert(merged.factor_count() == merged.candidates.size() * 2 * merged.factor_stride);
  assert(merged.factor_at(0) == 101);
  assert(merged.factor_at(4 * merged.factor_stride) == 1000000000049ULL);
  assert(merged.has_hits);
  assert(merged.hit_offsets[0].size() == merged.candidates.size() + 1);
  assert(merged.hit_offsets[0].back() == merged.hit_primes[0].size());
  assert(merged.hit_offsets[1].size() == merged.candidates.size() + 1);
  assert(merged.hit_offsets[1].back() == merged.hit_primes[1].size());

  // Discard partial tile cleanly (e.g. OOM retry).
  assert(!agg.add_chunk(CompletedPhysicalChunk{retry_chunks[0], b0, 1.0}).has_value());
  assert(agg.pending_logical_tiles() == 1);
  agg.discard(logical_id);
  assert(agg.pending_logical_tiles() == 0);
}

// 4. Multi-tile CandidateBatchWindow aggregation.
void test_candidate_batch_window() {
  CandidateBatchWindow<std::string> win(3, 100);
  assert(win.empty());
  assert(!win.push(10, 30, "tile10"));
  assert(win.tile_count() == 1 && win.candidate_count() == 30);
  assert(win.can_accept(40));
  assert(!win.push(11, 40, "tile11"));
  assert(!win.can_accept(50));
  assert(win.push(12, 30, "tile12"));  // hits both max_tiles=3 and max_candidates=100
  assert(win.ready_to_flush());

  auto batch = win.flush();
  assert(win.empty());
  assert(batch.size() == 3);
  auto flat = CandidateBatchWindow<std::string>::build_flat_index(batch);
  assert(flat.size() == 100);
  assert(flat[0].tile_idx == 0 && flat[0].cand_idx == 0);
  assert(flat[29].tile_idx == 0 && flat[29].cand_idx == 29);
  assert(flat[30].tile_idx == 1 && flat[30].cand_idx == 0);
  assert(flat[70].tile_idx == 2 && flat[70].cand_idx == 0);
  assert(flat[99].tile_idx == 2 && flat[99].cand_idx == 29);
}

// 5. Skewed-load simulation: 2 heavy tiles (~20x verify time) + 20 light tiles.
//    Verifies bounded queues (<= queue_cap), no head-of-line FIFO blocking of light
//    tiles' verification, and strict logical-ID commit ordering 0..21.
void test_skewed_load_staged_pipeline() {
  constexpr size_t kQueueCap = 4;
  constexpr size_t kVerifyWorkers = 4;
  constexpr U kNumTiles = 22;

  struct SimWork {
    LogicalTileId id = 0;
    U seed = 0;
    int verify_ms = 0;
  };
  struct SimVerified {
    LogicalTileId id = 0;
    U seed = 0;
    double verify_ms = 0.0;
  };

  BoundedStageQueue<SimWork> verify_q(kQueueCap);
  BoundedStageQueue<SimVerified> store_q(kQueueCap);
  StageTelemetry telemetry("staged", kQueueCap, kVerifyWorkers);
  TileReorderBuffer<SimVerified> reorder(0);

  std::mutex order_mu;
  std::vector<LogicalTileId> verify_done_order;
  std::vector<LogicalTileId> committed_order;
  std::vector<U> committed_seeds;

  // Store stage thread: reorders and commits strictly by logical tile ID.
  std::thread store_thread([&]() {
    SimVerified item;
    while (store_q.pop(item)) {
      reorder.push(item.id, std::move(item));
      reorder.drain_ready([&](U seq, SimVerified&& ready) {
        auto cs = std::chrono::steady_clock::now();
        assert(seq == ready.id);
        assert(ready.seed == logical_tile_seed(seq));
        committed_order.push_back(ready.id);
        committed_seeds.push_back(ready.seed);
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cs)
                .count();
        telemetry.record_store_service_ms(ms);
      });
    }
  });

  // Verification stage workers: decoupled so heavy tiles do NOT stall light tiles.
  std::vector<std::thread> verify_threads;
  verify_threads.reserve(kVerifyWorkers);
  for (size_t wi = 0; wi < kVerifyWorkers; ++wi) {
    verify_threads.emplace_back([&]() {
      SimWork wk;
      while (verify_q.pop(wk)) {
        auto vs = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(wk.verify_ms));
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - vs)
                .count();
        telemetry.record_verify_service_ms(ms);
        {
          std::lock_guard<std::mutex> lock(order_mu);
          verify_done_order.push_back(wk.id);
        }
        bool ok = store_q.push(SimVerified{wk.id, wk.seed, ms});
        assert(ok);
      }
    });
  }

  // Producer: 2 heavy tiles (ids 0 and 3, 80ms each) mixed with 20 light tiles (3ms each).
  for (U id = 0; id < kNumTiles; ++id) {
    const int delay = (id == 0 || id == 3) ? 80 : 3;
    telemetry.add_logical_tile(1);
    telemetry.add_physical_chunks(1);
    telemetry.record_gpu_service_ms(0.5);
    telemetry.record_gpu_queue_ms(0.1);
    bool ok = verify_q.push(SimWork{id, logical_tile_seed(id), delay});
    assert(ok);
  }
  verify_q.close();
  for (auto& th : verify_threads) th.join();
  store_q.close();
  store_thread.join();

  auto vq_stats = verify_q.residence_stats();
  auto sq_stats = store_q.residence_stats();
  telemetry.set_queue_metrics(verify_q.peak_depth(), store_q.peak_depth(),
                              verify_q.blocked_pushes() + store_q.blocked_pushes(), &vq_stats,
                              &sq_stats);

  // Strict queue capacity bounds.
  assert(verify_q.peak_depth() <= kQueueCap);
  assert(store_q.peak_depth() <= kQueueCap);
  assert(verify_q.enqueued() == kNumTiles && verify_q.dequeued() == kNumTiles);
  assert(store_q.enqueued() == kNumTiles && store_q.dequeued() == kNumTiles);

  // No head-of-line blocking: light tiles must finish verification BEFORE heavy tile 0.
  assert(verify_done_order.size() == kNumTiles);
  assert(verify_done_order.front() != 0);
  assert(reorder.out_of_order_count() > 0);

  // Strict logical-ID commit order 0..kNumTiles-1 with zero missing or duplicate tiles.
  assert(committed_order.size() == size_t(kNumTiles));
  for (U id = 0; id < kNumTiles; ++id) {
    const size_t idx = static_cast<size_t>(id);
    assert(committed_order[idx] == id);
    assert(committed_seeds[idx] == logical_tile_seed(id));
  }
  assert(reorder.pending() == 0);

  // Structured summary line check.
  const std::string summary = telemetry.format_summary();
  for (const char* key : {"staged_dataflow ", "mode=staged ", "logical_tiles=22 ",
                          "physical_chunks=22 ", "queue_cap=4 ", "gpu_svc_ms=",
                          "gpu_q_p95_ms=", "verify_svc_ms=", "verify_q_p95_ms=",
                          "verify_q_peak=", "store_svc_ms=", "store_q_p95_ms=",
                          "store_q_peak=", "blocked_pushes=", "verify_workers=4"}) {
    assert(summary.find(key) != std::string::npos);
  }
}

// 6. CUDA Graph compatibility evaluation helper.
void test_cuda_graph_feasibility() {
  auto dyn = evaluate_cuda_graph_feasibility(true, true, true, true);
  assert(!dyn.static_graph_recommended);
  assert(dyn.requires_per_tile_update);
  assert(dyn.recommended_executor == "staged_bounded_streams");

  auto fixed = evaluate_cuda_graph_feasibility(false, false, false, false);
  assert(fixed.static_graph_recommended);
  assert(!fixed.requires_per_tile_update);
  assert(fixed.recommended_executor == "cuda_graph_static");
}

// 7. Planner CLI & env parsing for --pipeline-mode and --stage-queue-cap.
void test_planner_pipeline_options() {
  EnvGuard guard_mode("GNFS_PIPELINE_MODE");
  EnvGuard guard_cap("GNFS_STAGE_QUEUE_CAP");
  set_env_var("GNFS_PIPELINE_MODE", nullptr);
  set_env_var("GNFS_STAGE_QUEUE_CAP", nullptr);

  // Defaults preserve exact legacy mode and fingerprint/settings_json compatibility.
  PlanConfig def = parse_vec({"gnfs", "10403"});
  assert(def.pipeline_mode == "tile");
  assert(def.stage_queue_cap == 8);

  // CLI flags.
  PlanConfig cli =
      parse_vec({"gnfs", "10403", "--pipeline-mode", "staged", "--stage-queue-cap", "16"});
  assert(cli.pipeline_mode == "staged");
  assert(cli.stage_queue_cap == 16);
  // settings_json() and fingerprint() MUST remain identical for resume/shard compatibility.
  assert(cli.settings_json() == def.settings_json());
  assert(cli.fingerprint("poly_test") == def.fingerprint("poly_test"));

  // Env vars when CLI flags are omitted.
  set_env_var("GNFS_PIPELINE_MODE", "staged");
  set_env_var("GNFS_STAGE_QUEUE_CAP", "12");
  PlanConfig from_env = parse_vec({"gnfs", "10403"});
  assert(from_env.pipeline_mode == "staged");
  assert(from_env.stage_queue_cap == 12);

  // CLI flags override env vars.
  PlanConfig override_cli =
      parse_vec({"gnfs", "10403", "--pipeline-mode", "tile", "--stage-queue-cap", "4"});
  assert(override_cli.pipeline_mode == "tile");
  assert(override_cli.stage_queue_cap == 4);

  // Invalid CLI values must be rejected.
  auto expect_throw = [](const std::vector<std::string>& args) {
    bool threw = false;
    try {
      (void)parse_vec(args);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  };
  set_env_var("GNFS_PIPELINE_MODE", nullptr);
  set_env_var("GNFS_STAGE_QUEUE_CAP", nullptr);
  expect_throw({"gnfs", "10403", "--pipeline-mode", "cuda_graph"});
  expect_throw({"gnfs", "10403", "--stage-queue-cap", "0"});
  expect_throw({"gnfs", "10403", "--stage-queue-cap", "99999"});

  // Invalid env values must be rejected.
  set_env_var("GNFS_PIPELINE_MODE", "invalid_mode");
  expect_throw({"gnfs", "10403"});
  set_env_var("GNFS_PIPELINE_MODE", "staged");
  set_env_var("GNFS_STAGE_QUEUE_CAP", "0");
  expect_throw({"gnfs", "10403"});
}

}  // namespace

int main() {
  test_bounded_stage_queue();
  test_stage_latency_stats();
  test_logical_physical_chunk_aggregator();
  test_candidate_batch_window();
  test_skewed_load_staged_pipeline();
  test_cuda_graph_feasibility();
  test_planner_pipeline_options();
  std::cout << "staged_dataflow_unit OK\n";
  return 0;
}
