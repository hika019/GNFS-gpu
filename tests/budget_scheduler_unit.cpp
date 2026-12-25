#include "src/budget_scheduler.hpp"
#include "src/planner.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace gnfs;

constexpr U KiB = 1024ULL;
constexpr U MiB = 1024ULL * KiB;
constexpr U GiB = 1024ULL * MiB;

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

// 1. Invariant `resident + active + queue + reserve <= budget` across 96 GiB .. 1 MiB.
void test_vram_invariant_across_budgets() {
  struct Scenario {
    const char* name;
    U vram_budget;
    U resident;
    U vram_queue;
    Tile tile;
    size_t fb_entries;
    V limbs;
    uint32_t max_inflight;
    bool all_cands;
  };

  const std::vector<Scenario> scenarios = {
      {"96GiB", 96 * GiB, 512 * MiB, 256 * MiB, {1, 0, 0, 1, -8192, 1, 16384, 8192}, 2000000, 8, 8, false},
      {"24GiB", 24 * GiB, 256 * MiB, 128 * MiB, {1, 0, 0, 1, -4096, 1, 8192, 4096}, 1000000, 8, 6, false},
      {"2GiB", 2 * GiB, 64 * MiB, 32 * MiB, {1, 0, 0, 1, -4096, 1, 8192, 4096}, 500000, 6, 6, false},
      {"256MiB", 256 * MiB, 16 * MiB, 8 * MiB, {1, 0, 0, 1, -2048, 1, 4096, 2048}, 100000, 4, 6, false},
      {"64MiB", 64 * MiB, 4 * MiB, 2 * MiB, {1, 0, 0, 1, -1024, 1, 2048, 1024}, 25000, 3, 6, false},
      {"1MiB", 1 * MiB, 4 * KiB, 0, {1, 0, 0, 1, -512, 1, 1024, 64}, 64, 2, 6, true},
  };

  for (const auto& sc : scenarios) {
    BudgetSchedulerConfig cfg;
    cfg.vram_budget_bytes = sc.vram_budget;
    cfg.resident_bytes = sc.resident;
    cfg.max_inflight = sc.max_inflight;
    BudgetScheduler sched(cfg);
    sched.set_vram_queue_bytes(sc.vram_queue);

    // Reserve must scale down cleanly and never exceed 25% of headroom.
    assert(sched.reserve_bytes() <= (sc.vram_budget - sc.resident) / 4);
    assert(sched.vram_invariant_holds());

    TileMemoryRequest req;
    req.tile = sc.tile;
    req.fb_entries = sc.fb_entries;
    req.limbs = sc.limbs;
    req.limbs0 = std::max<V>(1, sc.limbs / 2);
    req.limbs1 = sc.limbs;
    req.all_candidates = sc.all_cands;
    req.shared_entries = true;

    std::vector<std::pair<U, uint32_t>> active_ids;
    for (U tile_id = 0; tile_id < 12; ++tile_id) {
      AdmissionDecision dec;
      while (!sched.can_admit(req, &dec)) {
        sched.record_wait(dec);
        assert(!active_ids.empty());
        TileCompletion comp;
        comp.tile_id = active_ids.front().first;
        comp.points = U(req.tile.w) * req.tile.h;
        comp.filtered_candidates = std::max<U>(1, comp.points / 100);
        comp.kept_candidates = std::max<U>(1, comp.filtered_candidates / 4);
        comp.limbs0 = req.limbs0;
        comp.limbs1 = req.limbs1;
        comp.stripes_used = active_ids.front().second;
        sched.on_complete(comp);
        active_ids.erase(active_ids.begin());
      }
      assert(dec.admit_now);
      assert(dec.target_inflight >= 1 && dec.target_inflight <= sc.max_inflight);
      assert(dec.stripes >= 1 && dec.stripes <= sc.tile.h);
      sched.admit(tile_id, dec, req);
      active_ids.emplace_back(tile_id, dec.stripes);

      // Verify strict VRAM budget invariant after every admission.
      const U total = sched.resident_bytes() + sched.active_bytes() +
                      sched.vram_queue_bytes() + sched.reserve_bytes();
      assert(total <= sc.vram_budget);
      assert(sched.vram_invariant_holds());
      assert(sched.active_tiles() <= dec.target_inflight);
    }

    while (!active_ids.empty()) {
      TileCompletion comp;
      comp.tile_id = active_ids.front().first;
      comp.points = U(req.tile.w) * req.tile.h;
      comp.filtered_candidates = std::max<U>(1, comp.points / 100);
      comp.limbs0 = req.limbs0;
      comp.limbs1 = req.limbs1;
      comp.stripes_used = active_ids.front().second;
      sched.on_complete(comp);
      active_ids.erase(active_ids.begin());
    }
    assert(sched.active_tiles() == 0);
    assert(sched.active_bytes() == 0);
    const BudgetStats st = sched.stats();
    assert(st.tiles_admitted == 12 && st.tiles_completed == 12);
    assert(st.min_inflight_admitted >= 1 && st.min_inflight_admitted <= st.max_inflight_admitted);
    assert(st.max_inflight_admitted <= sc.max_inflight);
  }
}

// 2. Dynamic target_inflight scaling down under tight VRAM + backpressure wait at limit.
void test_dynamic_inflight_scaling_and_backpressure() {
  TileMemoryRequest req;
  req.tile = Tile{1, 0, 0, 1, -2048, 1, 4096, 1024};
  req.fb_entries = 100000;
  req.limbs = 4;
  req.limbs0 = 2;
  req.limbs1 = 4;
  req.shared_entries = true;

  BudgetScheduler probe;
  const U one_tile = probe.estimate_tile_vram(req, 1);
  assert(one_tile > 10 * MiB);

  // Pick a budget whose usable headroom (after 15%-25% reserve) fits exactly 2 full tiles (not 6).
  const U resident = 16 * MiB;
  const U budget = resident + one_tile * 3;
  BudgetSchedulerConfig cfg;
  cfg.vram_budget_bytes = budget;
  cfg.resident_bytes = resident;
  cfg.max_inflight = 6;
  BudgetScheduler sched(cfg);

  AdmissionDecision d0 = sched.evaluate(req);
  assert(d0.admit_now);
  assert(d0.stripes == 1);
  assert(d0.target_inflight == 2);
  sched.admit(0, d0, req);
  assert(sched.vram_invariant_holds());

  AdmissionDecision d1 = sched.evaluate(req);
  assert(d1.admit_now);
  assert(d1.target_inflight == 2);
  sched.admit(1, d1, req);
  assert(sched.vram_invariant_holds());

  // 3rd tile must hit VRAM backpressure until one of the 2 active tiles drains.
  AdmissionDecision d2 = sched.evaluate(req);
  assert(!d2.admit_now);
  assert(d2.vram_backpressure);
  assert(!d2.host_backpressure);
  sched.record_wait(d2);
  assert(sched.stats().dynamic_throttle_events == 1);

  TileCompletion c0;
  c0.tile_id = 0;
  c0.points = U(req.tile.w) * req.tile.h;
  c0.filtered_candidates = c0.points / 50;
  c0.observed_tile_bytes = one_tile;
  sched.on_complete(c0);

  AdmissionDecision d2_retry = sched.evaluate(req);
  assert(d2_retry.admit_now);
  sched.admit(2, d2_retry, req);
  assert(sched.vram_invariant_holds());
  assert(sched.stats().min_inflight_admitted == 2);
  assert(sched.stats().max_inflight_admitted == 2);
}

// 3. Proactive striping when a single tile exceeds budget (zero OOM needed).
void test_proactive_striping() {
  TileMemoryRequest req;
  req.tile = Tile{1, 0, 0, 1, -512, 1, 1024, 64};
  req.fb_entries = 64;
  req.limbs = 2;
  req.limbs0 = 2;
  req.limbs1 = 2;
  req.all_candidates = true;
  req.keep_rejected = true;
  req.shared_entries = false;

  BudgetSchedulerConfig cfg;
  cfg.vram_budget_bytes = 1 * MiB;
  cfg.resident_bytes = 2 * KiB;
  cfg.max_inflight = 6;
  BudgetScheduler sched(cfg);

  const U full_est = sched.estimate_tile_vram(req, 1);
  assert(full_est > cfg.vram_budget_bytes);

  AdmissionDecision dec = sched.evaluate(req);
  assert(dec.admit_now);
  assert(dec.target_inflight == 1);
  assert(dec.stripes > 1 && dec.stripes <= req.tile.h);
  assert(dec.estimated_tile_bytes <= cfg.vram_budget_bytes - cfg.resident_bytes - sched.reserve_bytes());

  sched.admit(0, dec, req);
  assert(sched.vram_invariant_holds());
  assert(sched.stats().proactive_splits == 1);
  assert(sched.stats().oom_fallbacks == 0);

  // Confirm horizontal stripes partition the exact tile without gaps or overlap.
  auto parts = split_tile_stripes(req.tile, dec.stripes);
  assert(parts.size() == dec.stripes);
  V sum_h = 0;
  for (const auto& p : parts) sum_h += p.h;
  assert(sum_h == req.tile.h);
}

// 4. High-water mark feedback calibration reduces prediction error on subsequent tiles.
void test_feedback_calibration() {
  TileMemoryRequest req;
  req.tile = Tile{1, 0, 0, 1, -2048, 1, 4096, 1024};
  req.fb_entries = 100000;
  req.limbs = 4;
  req.limbs0 = 2;
  req.limbs1 = 4;
  req.shared_entries = true;

  // Case A: initial under-prediction (observed = 2.2x initial prediction).
  {
    BudgetSchedulerConfig cfg;
    cfg.vram_budget_bytes = 16 * GiB;
    cfg.resident_bytes = 32 * MiB;
    cfg.max_inflight = 4;
    BudgetScheduler sched(cfg);

    const U init_est = sched.estimate_tile_vram(req, 1);
    const U true_tile_bytes = static_cast<U>(static_cast<double>(init_est) * 2.2);

    double first_abs_err = 0.0;
    double last_abs_err = 0.0;
    for (U id = 0; id < 6; ++id) {
      AdmissionDecision dec = sched.evaluate(req);
      assert(dec.admit_now);
      sched.admit(id, dec, req);

      TileCompletion comp;
      comp.tile_id = id;
      comp.points = U(req.tile.w) * req.tile.h;
      comp.filtered_candidates = comp.points / 50;
      comp.observed_tile_bytes = true_tile_bytes;
      sched.on_complete(comp);

      double err = std::abs(sched.stats().last_prediction_error_pct);
      if (id == 0) first_abs_err = err;
      last_abs_err = err;
    }
    assert(first_abs_err > 50.0);
    assert(last_abs_err < 5.0);
    assert(last_abs_err < first_abs_err / 10.0);
    assert(sched.stats().calibration_factor > 1.9);
  }

  // Case B: initial over-prediction (observed = 0.55x initial prediction).
  {
    BudgetSchedulerConfig cfg;
    cfg.vram_budget_bytes = 16 * GiB;
    cfg.resident_bytes = 32 * MiB;
    cfg.max_inflight = 4;
    BudgetScheduler sched(cfg);

    const U init_est = sched.estimate_tile_vram(req, 1);
    const U true_tile_bytes = static_cast<U>(static_cast<double>(init_est) * 0.55);

    double first_abs_err = 0.0;
    double last_abs_err = 0.0;
    for (U id = 0; id < 8; ++id) {
      AdmissionDecision dec = sched.evaluate(req);
      sched.admit(id, dec, req);

      TileCompletion comp;
      comp.tile_id = id;
      comp.points = U(req.tile.w) * req.tile.h;
      comp.filtered_candidates = comp.points / 50;
      comp.observed_tile_bytes = true_tile_bytes;
      sched.on_complete(comp);

      double err = std::abs(sched.stats().last_prediction_error_pct);
      if (id == 0) first_abs_err = err;
      last_abs_err = err;
    }
    assert(first_abs_err > 70.0);
    assert(last_abs_err < 10.0);
    assert(sched.stats().calibration_factor < 0.7);
  }

  // Case C: Pool-level high-water observation (`reserved_peak` / `bucket_peak`).
  {
    BudgetSchedulerConfig cfg;
    cfg.vram_budget_bytes = 8 * GiB;
    cfg.resident_bytes = 16 * MiB;
    cfg.max_inflight = 4;
    BudgetScheduler sched(cfg);

    AdmissionDecision dec = sched.evaluate(req);
    sched.admit(0, dec, req);
    TileCompletion comp;
    comp.tile_id = 0;
    comp.points = U(req.tile.w) * req.tile.h;
    comp.filtered_candidates = comp.points / 50;
    comp.observed_reserved_peak = cfg.resident_bytes + dec.estimated_tile_bytes;
    comp.observed_bucket_peak = cfg.resident_bytes + dec.estimated_tile_bytes;
    sched.on_complete(comp);

    const BudgetStats st = sched.stats();
    assert(st.observed_vram_peak == comp.observed_reserved_peak);
    assert(std::abs(st.prediction_error_pct) < 1.0);
  }
}

// 5. Host RAM backpressure blocks new admission until queued tiles drain.
void test_host_ram_backpressure() {
  TileMemoryRequest req;
  req.tile = Tile{1, 0, 0, 1, -512, 1, 1024, 64};
  req.fb_entries = 1000;
  req.limbs = 2;
  req.all_candidates = true;

  BudgetSchedulerConfig cfg;
  cfg.vram_budget_bytes = 8 * GiB;
  cfg.host_budget_bytes = 8 * MiB;
  cfg.resident_bytes = 1 * MiB;
  cfg.max_inflight = 6;
  BudgetScheduler sched(cfg);

  const U host_per_tile = sched.estimate_tile_host(req);
  assert(host_per_tile > 1 * MiB);

  // Tile 0 fits inside 8 MiB host budget (~5 MiB), but a 2nd concurrent tile would exceed 8 MiB.
  AdmissionDecision d0 = sched.evaluate(req);
  assert(d0.admit_now);
  assert(!d0.host_backpressure);
  sched.admit(0, d0, req);
  assert(sched.host_invariant_holds());

  AdmissionDecision d0_second = sched.evaluate(req);
  assert(!d0_second.admit_now);
  assert(d0_second.host_backpressure);
  sched.record_wait(d0_second);
  assert(sched.stats().host_backpressure_waits == 1);

  // Simulate reorder/writer queue filling host RAM to budget.
  sched.set_host_queue_bytes(8 * MiB);
  AdmissionDecision d1 = sched.evaluate(req);
  assert(!d1.admit_now);
  assert(d1.host_backpressure);
  sched.record_wait(d1);
  assert(sched.stats().host_backpressure_waits == 2);

  // Even after active tiles complete, host_queue >= host_budget still blocks admission.
  TileCompletion c0;
  c0.tile_id = 0;
  c0.points = U(req.tile.w) * req.tile.h;
  c0.filtered_candidates = c0.points / 2;
  sched.on_complete(c0);

  AdmissionDecision d1_still_blocked = sched.evaluate(req);
  assert(!d1_still_blocked.admit_now);
  assert(d1_still_blocked.host_backpressure);
  sched.record_wait(d1_still_blocked);
  assert(sched.stats().host_backpressure_waits == 3);

  // Draining host queue unblocks admission immediately.
  sched.set_host_queue_bytes(0);
  AdmissionDecision d1_ready = sched.evaluate(req);
  assert(d1_ready.admit_now);
  assert(!d1_ready.host_backpressure);
  sched.admit(1, d1_ready, req);
  assert(sched.host_invariant_holds());
}

// 6. OOM final fallback escalation: stripes doubled, inflight lowered, logical tile never skipped.
void test_oom_fallback_escalation() {
  TileMemoryRequest req;
  req.tile = Tile{1, 0, 0, 1, -512, 1, 1024, 16};
  req.fb_entries = 1000;
  req.limbs = 2;

  BudgetSchedulerConfig cfg;
  cfg.vram_budget_bytes = 4 * GiB;
  cfg.resident_bytes = 4 * MiB;
  cfg.max_inflight = 6;
  BudgetScheduler sched(cfg);

  assert(is_oom_error_message("GPU memory budget exhausted; reduce --gpu-inflight"));
  assert(is_oom_error_message("CUDA allocation exhausted"));
  assert(is_oom_error_message("ChunkSplit"));
  assert(!is_oom_error_message("polynomial root mismatch"));

  std::set<U> logical_tiles_committed;
  const U logical_tile_id = 42;

  // First attempt at stripes=1, target_inflight=6.
  AdmissionDecision d0 = sched.evaluate(req);
  assert(d0.admit_now && d0.stripes == 1 && d0.target_inflight == 6);
  sched.admit(logical_tile_id, d0, req);

  // Unexpected OOM #1 -> stripes escalates 1 -> 2, inflight drops 6 -> 3.
  OomFallbackDecision f1 = sched.on_oom_fallback(logical_tile_id, d0.stripes, req.tile.h);
  assert(f1.can_retry);
  assert(f1.next_stripes == 2);
  assert(f1.next_target_inflight == 3);
  assert(sched.active_tiles() == 0);
  assert(sched.active_bytes() == 0);

  // Retry #1 -> OOM #2 -> stripes 2 -> 4, inflight 3 -> 1.
  AdmissionDecision d1 = sched.evaluate(req, f1.next_stripes);
  assert(d1.admit_now && d1.stripes >= 2 && d1.target_inflight <= 3);
  sched.admit(logical_tile_id, d1, req);
  OomFallbackDecision f2 = sched.on_oom_fallback(logical_tile_id, d1.stripes, req.tile.h);
  assert(f2.can_retry);
  assert(f2.next_stripes == 4);
  assert(f2.next_target_inflight == 1);

  // Retry #2 succeeds -> logical tile 42 completes and is never skipped.
  AdmissionDecision d2 = sched.evaluate(req, f2.next_stripes);
  assert(d2.admit_now && d2.stripes >= 4 && d2.target_inflight == 1);
  sched.admit(logical_tile_id, d2, req);

  TileCompletion comp;
  comp.tile_id = logical_tile_id;
  comp.points = U(req.tile.w) * req.tile.h;
  comp.filtered_candidates = 128;
  comp.stripes_used = d2.stripes;
  sched.on_complete(comp);
  logical_tiles_committed.insert(logical_tile_id);

  assert(logical_tiles_committed.count(logical_tile_id) == 1);
  const BudgetStats st = sched.stats();
  assert(st.oom_fallbacks == 2);
  assert(st.reprocessed_tiles == 2);
  assert(st.min_inflight_admitted == 1);
  assert(st.max_inflight_admitted == 6);

  // Exhaustion guard: when already at stripes == tile.h and inflight == 1 with no peer tiles,
  // can_retry becomes false so truly impossible OOM rethrows instead of spinning forever.
  AdmissionDecision d_max = sched.evaluate(req, req.tile.h);
  assert(d_max.stripes == req.tile.h && d_max.target_inflight == 1);
  sched.admit(99, d_max, req);
  OomFallbackDecision f_end = sched.on_oom_fallback(99, req.tile.h, req.tile.h);
  assert(!f_end.can_retry);
  assert(sched.active_tiles() == 0);
}

// 7. WDDM dispatch point limit (#46) + structured summary log format + planner flag/env parsing.
void test_wddm_summary_and_planner() {
  // WDDM point limit forces stripes even under generous VRAM budget.
  {
    BudgetSchedulerConfig cfg;
    cfg.vram_budget_bytes = 24 * GiB;
    cfg.host_budget_bytes = 4 * GiB;
    cfg.resident_bytes = 8 * MiB;
    cfg.max_inflight = 4;
    BudgetScheduler sched(cfg);

    TileMemoryRequest req;
    req.tile = Tile{1, 0, 0, 1, -1024, 1, 2048, 1025};
    req.fb_entries = 1000;
    req.limbs = 2;
    req.dispatch_point_limit = 1048576;  // 1M points -> 2048*1025 = 2.099M requires >= 3 stripes.

    AdmissionDecision dec = sched.evaluate(req);
    assert(dec.admit_now);
    assert(dec.stripes == 3);
    sched.admit(0, dec, req);
    const std::string line = sched.format_summary();
    assert(line.rfind("budget_scheduler ", 0) == 0);
    assert(line.find("vram_budget=") != std::string::npos);
    assert(line.find("host_budget=") != std::string::npos);
    assert(line.find("resident=") != std::string::npos);
    assert(line.find("reserve=") != std::string::npos);
    assert(line.find("predicted_peak=") != std::string::npos);
    assert(line.find("observed_peak=") != std::string::npos);
    assert(line.find("pred_err_pct=") != std::string::npos);
    assert(line.find("inflight_min=") != std::string::npos);
    assert(line.find("inflight_max=") != std::string::npos);
    assert(line.find("throttle_waits=") != std::string::npos);
    assert(line.find("host_waits=") != std::string::npos);
    assert(line.find("proactive_splits=1") != std::string::npos);
    assert(line.find("oom_fallbacks=0") != std::string::npos);
    assert(line.find("reprocessed_tiles=0") != std::string::npos);
  }

  // Planner --host-memory-budget-mib and GNFS_HOST_MEMORY_BUDGET_MIB precedence & validation.
  {
    EnvGuard guard("GNFS_HOST_MEMORY_BUDGET_MIB");
    set_env_var("GNFS_HOST_MEMORY_BUDGET_MIB", nullptr);

    PlanConfig c_default = parse_vec({"gnfs", "1000036000099"});
    assert(c_default.host_memory_mib == 0);
    assert(c_default.host_memory_budget_bytes() == 0);

    set_env_var("GNFS_HOST_MEMORY_BUDGET_MIB", "512");
    PlanConfig c_env = parse_vec({"gnfs", "1000036000099"});
    assert(c_env.host_memory_mib == 512);
    assert(c_env.host_memory_budget_bytes() == 512 * MiB);

    PlanConfig c_cli = parse_vec({"gnfs", "1000036000099", "--host-memory-budget-mib", "64"});
    assert(c_cli.host_memory_mib == 64);
    assert(c_cli.host_memory_budget_bytes() == 64 * MiB);

    // Explicit CLI 0 overrides env back to unconstrained.
    PlanConfig c_cli_zero = parse_vec({"gnfs", "1000036000099", "--host-memory-budget-mib", "0"});
    assert(c_cli_zero.host_memory_mib == 0);
    assert(c_cli_zero.host_memory_budget_bytes() == 0);

    // Invalid env throws.
    set_env_var("GNFS_HOST_MEMORY_BUDGET_MIB", "notanumber");
    bool threw = false;
    try {
      (void)parse_vec({"gnfs", "1000036000099"});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    assert(threw);
  }
}

}  // namespace

int main() {
  test_vram_invariant_across_budgets();
  test_dynamic_inflight_scaling_and_backpressure();
  test_proactive_striping();
  test_feedback_calibration();
  test_host_ram_backpressure();
  test_oom_fallback_escalation();
  test_wddm_summary_and_planner();
  std::cout << "budget_scheduler_unit OK\n";
  return 0;
}
