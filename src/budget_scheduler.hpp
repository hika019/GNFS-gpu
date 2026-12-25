#pragma once
#include "core.hpp"
#include "tile_reorder.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <unordered_map>

namespace gnfs {

// Estimate device-resident memory (immutable FBRoot arrays + optional shared DeviceEntry/exception tables).
inline U estimate_resident_vram_bytes(size_t fb_entries, bool shared_entries) {
  auto sat_add = [](U a, U b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; };
  auto sat_mul = [](U a, U b) { return (b && a > UINT64_MAX / b) ? UINT64_MAX : a * b; };
  const U roots_bytes = sat_mul(U(fb_entries), U(sizeof(FBRoot)));
  if (!shared_entries) return roots_bytes;
  const U shared_entry_bytes = sat_mul(U(fb_entries), U(sizeof(DeviceEntry)));
  const U exc_cap = fb_entries ? std::min<U>(U(fb_entries), std::max<U>(U(fb_entries) / 8, 256ULL)) : 0ULL;
  const U exc_bytes = sat_mul(exc_cap, U(sizeof(ExceptionEntry)));
  return sat_add(roots_bytes, sat_add(shared_entry_bytes, exc_bytes));
}

// Identify GPU OOM / memory-budget exhaustion errors eligible for fallback striping retry.
inline bool is_oom_error_message(const std::string& msg) {
  std::string lo;
  lo.reserve(msg.size());
  for (unsigned char ch : msg) lo.push_back(static_cast<char>(std::tolower(ch)));
  return lo.find("memory budget") != std::string::npos ||
         lo.find("allocation exhausted") != std::string::npos ||
         lo.find("out of memory") != std::string::npos ||
         lo.find("cuda_error_out_of_memory") != std::string::npos ||
         lo.find("chunksplit") != std::string::npos ||
         lo.find("oom") != std::string::npos;
}

struct BudgetSchedulerConfig {
  U vram_budget_bytes = 0;                    // 0 = auto / unconstrained
  U host_budget_bytes = 0;                    // 0 = unconstrained
  U resident_bytes = 0;                       // Device-resident FB + shared tables
  uint32_t max_inflight = 1;                  // Upper bound on concurrent GPU tiles
  double reserve_fraction = 0.15;             // Safety margin fraction of VRAM budget
  U min_reserve_bytes = 64ULL * 1024 * 1024;  // Scaled down cleanly for small/test budgets
  double initial_candidate_density = 0.02;    // Initial sieve survivor rate estimate
  double initial_hits_per_candidate = 12.0;   // Initial CSR hits per candidate estimate
};

struct TileMemoryRequest {
  Tile tile{};
  size_t fb_entries = 0;
  V limbs = 1;
  V limbs0 = 0;
  V limbs1 = 0;
  bool all_candidates = false;
  bool keep_rejected = false;
  bool shared_entries = false;
  U dispatch_point_limit = UINT64_MAX;
};

struct AdmissionDecision {
  bool admit_now = false;
  uint32_t target_inflight = 1;
  uint32_t stripes = 1;
  uint64_t estimated_tile_bytes = 0;
  uint64_t estimated_host_bytes = 0;
  bool vram_backpressure = false;
  bool host_backpressure = false;
};

struct TileCompletion {
  U tile_id = 0;
  U points = 0;
  U filtered_candidates = 0;
  U kept_candidates = 0;
  U hit_primes_total = 0;
  V limbs0 = 1;
  V limbs1 = 1;
  V factor_stride = 2;
  bool factors_are_32 = false;
  V stripes_used = 1;
  // Observed GPU pool counters (0 when not queried mid-run; populated from gpu_memory_stats() when available).
  U observed_reserved_peak = 0;
  U observed_bucket_peak = 0;
  U observed_cached_free = 0;
  U observed_requested_peak = 0;
  // Optional direct per-tile observed VRAM working set (bytes).
  U observed_tile_bytes = 0;
};

struct OomFallbackDecision {
  bool can_retry = false;
  uint32_t next_stripes = 1;
  uint32_t next_target_inflight = 1;
};

struct BudgetStats {
  U vram_budget_bytes = 0;
  U host_budget_bytes = 0;
  U resident_bytes = 0;
  U reserve_bytes = 0;
  U active_bytes = 0;
  U vram_queue_bytes = 0;
  U host_active_bytes = 0;
  U host_queue_bytes = 0;
  U predicted_tile_peak = 0;
  U predicted_vram_peak = 0;
  U observed_tile_peak = 0;
  U observed_vram_peak = 0;
  U observed_bucket_peak = 0;
  double calibration_factor = 1.0;
  double candidate_density = 0.02;
  double prediction_error_pct = 0.0;
  double last_prediction_error_pct = 0.0;
  uint32_t max_inflight_admitted = 0;
  uint32_t min_inflight_admitted = 0;
  uint32_t peak_active_tiles = 0;
  U dynamic_throttle_events = 0;
  U vram_backpressure_waits = 0;
  U host_backpressure_waits = 0;
  U proactive_splits = 0;
  U oom_fallbacks = 0;
  U reprocessed_tiles = 0;
  U tiles_admitted = 0;
  U tiles_completed = 0;
};

// Memory-budget-driven execution scheduler (Issue #27 / ARCH-04).
//
// Enforces:
//   - GPU VRAM admission:  resident + active + vram_queue + reserve <= vram_budget
//   - Host RAM backpressure: host_active + host_queue <= host_budget
//   - WDDM dispatch constraints (#46): respects max_inflight and dispatch_point_limit
//   - Proactive horizontal striping when 1 full tile exceeds available VRAM
//   - High-water mark feedback calibration from completed tiles and pool stats
//   - OOM fallback escalation (stripes doubled up to tile.h, inflight throttled)
//     without ever skipping a logical tile.
class BudgetScheduler {
 public:
  explicit BudgetScheduler(BudgetSchedulerConfig cfg = {})
      : cfg_(cfg),
        vram_budget_bytes_(cfg.vram_budget_bytes),
        host_budget_bytes_(cfg.host_budget_bytes),
        resident_bytes_(cfg.resident_bytes),
        oom_inflight_cap_(std::max<uint32_t>(1u, cfg.max_inflight)),
        candidate_density_(std::clamp(cfg.initial_candidate_density, 1e-5, 1.0)),
        avg_hits_per_candidate_(std::clamp(cfg.initial_hits_per_candidate, 1.0, 256.0)) {
    cfg_.max_inflight = std::max<uint32_t>(1u, cfg_.max_inflight);
    cfg_.reserve_fraction = std::clamp(cfg_.reserve_fraction, 0.0, 0.5);
  }

  U vram_budget_bytes() const { return vram_budget_bytes_; }
  U host_budget_bytes() const { return host_budget_bytes_; }
  U resident_bytes() const { return resident_bytes_; }
  U active_bytes() const { return active_bytes_; }
  U vram_queue_bytes() const { return vram_queue_bytes_; }
  U host_active_bytes() const { return host_active_bytes_; }
  U host_queue_bytes() const { return host_queue_bytes_; }
  size_t active_tiles() const { return in_flight_.size(); }

  U reserve_bytes() const {
    if (vram_budget_bytes_ == 0) return 0;
    const U frac = static_cast<U>(static_cast<double>(vram_budget_bytes_) * cfg_.reserve_fraction);
    const U capped_min = std::min<U>(cfg_.min_reserve_bytes, vram_budget_bytes_ / 4);
    const U raw_reserve = std::max<U>(frac, capped_min);
    if (resident_bytes_ >= vram_budget_bytes_) return 0;
    const U headroom = vram_budget_bytes_ - resident_bytes_;
    return std::min<U>(raw_reserve, headroom / 4);
  }

  void set_resident_bytes(U bytes) { resident_bytes_ = bytes; }
  void set_vram_queue_bytes(U bytes) { vram_queue_bytes_ = bytes; }
  void set_host_queue_bytes(U bytes) { host_queue_bytes_ = bytes; }

  bool vram_invariant_holds() const {
    if (vram_budget_bytes_ == 0) return true;
    const U total = sat_add(sat_add(resident_bytes_, active_bytes_),
                            sat_add(vram_queue_bytes_, reserve_bytes()));
    return total <= vram_budget_bytes_;
  }

  bool host_invariant_holds() const {
    if (host_budget_bytes_ == 0) return true;
    return sat_add(host_active_bytes_, host_queue_bytes_) <= host_budget_bytes_;
  }

  // Per-stage tile VRAM working-set estimate (sieve/pullback vs resieve/cofactor/compaction),
  // scaled by the observed high-water calibration factor. Monotonically non-increasing in stripes.
  U estimate_tile_vram(const TileMemoryRequest& req, uint32_t stripes = 1) const {
    const uint32_t h = std::max<uint32_t>(1u, req.tile.h);
    const uint32_t s = std::clamp<uint32_t>(stripes, 1u, h);
    const U sub_h = (U(h) + U(s) - 1) / U(s);
    const U sub_pts = sat_mul(U(req.tile.w), sub_h);
    const V l0 = req.limbs0 ? req.limbs0 : std::max<V>(1u, req.limbs);
    const V l1 = req.limbs1 ? req.limbs1 : std::max<V>(1u, req.limbs);
    const V max_l = std::max<V>({std::max<V>(1u, req.limbs), l0, l1});

    // When shared_entries is enabled, immutable FB + shared DeviceEntry tables are counted in
    // resident_bytes_; each tile only needs transient exception/extra pullback scratch.
    const size_t per_tile_entries = req.shared_entries ? (req.fb_entries / 8) : req.fb_entries;
    const U entry_bytes = sat_mul(U(per_tile_entries), U(sizeof(DeviceEntry)));
    const U limb_scratch = sat_mul(U(max_l), 65536ULL);
    // Fused row-band scoring (w >= 4096, Issue #14) holds only a local row band of buckets/spill
    // plus full-tile bitmaps/rank (sub_pts / 4 bytes), rather than full-tile 32-bit score arrays.
    U sieve_stage = 0;
    if (req.tile.w >= 4096 && !req.all_candidates) {
      const U band_h = (sub_h >= 2048 && sub_pts >= (1ULL << 24)) ? 1024ULL : sub_h;
      const U band_pts = sat_mul(U(req.tile.w), band_h);
      const U bitmap_rank = sat_add((sub_pts + 3ULL) / 4ULL, 65536ULL);
      const U band_buckets = sat_mul(band_pts, 3ULL);
      sieve_stage = sat_add(sat_add(bitmap_rank, band_buckets), sat_add(entry_bytes, limb_scratch));
    } else {
      sieve_stage = static_cast<U>(estimate_tile_bytes(sub_pts, per_tile_entries, max_l));
    }

    const double eff_density = req.all_candidates ? std::max(candidate_density_, 0.55)
                                                  : candidate_density_;
    const U est_cands =
        std::max<U>(1ULL, static_cast<U>(std::ceil(static_cast<double>(sub_pts) * eff_density)));
    // Per-candidate device buffers: pos(4) + residuals((l0+l1)*4) + CSR offsets(16) +
    // hit primes(avg_hits*4) + statuses(8) + factors(2*2*8=32).
    const U hit_bytes = static_cast<U>(std::ceil(avg_hits_per_candidate_ * 4.0));
    const U per_cand_base = 4ULL + sat_mul(U(l0) + U(l1), 4ULL) + 16ULL + hit_bytes + 8ULL + 32ULL;
    const U raw_cand_bytes = sat_mul(est_cands, per_cand_base);
    // Compaction keeps pre+post buffers alive simultaneously; keep_rejected retains full buffers.
    const U cand_stage_payload =
        req.keep_rejected ? scale_bytes(raw_cand_bytes, 1.10) : scale_bytes(raw_cand_bytes, 1.25);
    const U resieve_cof_stage = sat_add(entry_bytes, sat_add(cand_stage_payload, limb_scratch));

    const U raw_peak = std::max<U>(sieve_stage, resieve_cof_stage);
    return scale_bytes(raw_peak, calibration_factor_);
  }

  // Conservative host RAM footprint for an in-flight tile's WideBatch + staging buffers.
  U estimate_tile_host(const TileMemoryRequest& req) const {
    const U pts = sat_mul(U(req.tile.w), U(std::max<V>(1u, req.tile.h)));
    const double eff_density = req.all_candidates ? std::max(candidate_density_, 0.55)
                                                  : candidate_density_;
    const U est_cands =
        std::max<U>(1ULL, static_cast<U>(std::ceil(static_cast<double>(pts) * eff_density)));
    const V l0 = req.limbs0 ? req.limbs0 : std::max<V>(1u, req.limbs);
    const V l1 = req.limbs1 ? req.limbs1 : std::max<V>(1u, req.limbs);
    const U hit_bytes = static_cast<U>(std::ceil(avg_hits_per_candidate_ * 4.0));
    // Candidate(24) + residuals((l0+l1)*4) + status(8) + factors(32) + CSR hits + Rel overhead(16)
    const U per_cand = 24ULL + sat_mul(U(l0) + U(l1), 4ULL) + 8ULL + 32ULL + hit_bytes + 16ULL;
    const U base_overhead = 65536ULL;
    return sat_add(base_overhead, sat_mul(est_cands, per_cand));
  }

  AdmissionDecision evaluate(const TileMemoryRequest& req, uint32_t min_stripes = 1) const {
    AdmissionDecision dec;
    const uint32_t tile_h = std::max<uint32_t>(1u, req.tile.h);
    const uint32_t eff_max_depth =
        std::clamp<uint32_t>(oom_inflight_cap_, 1u, cfg_.max_inflight);

    // Honor WDDM / bounded dispatch point cap (#46) in stripe lower bound.
    uint32_t dispatch_stripes = 1;
    if (req.dispatch_point_limit > 0 && req.dispatch_point_limit < UINT64_MAX && tile_h > 1) {
      const U max_rows = std::max<U>(1ULL, req.dispatch_point_limit / std::max<U>(1ULL, U(req.tile.w)));
      const U needed = (U(tile_h) + max_rows - 1) / max_rows;
      dispatch_stripes = static_cast<uint32_t>(std::min<U>(needed, U(tile_h)));
    }
    const uint32_t base_stripes = std::clamp<uint32_t>(
        std::max<uint32_t>({1u, min_stripes, oom_min_stripes_, dispatch_stripes}), 1u, tile_h);

    uint32_t chosen_stripes = base_stripes;
    uint32_t target_inflight = eff_max_depth;
    U est_tile = estimate_tile_vram(req, base_stripes);
    const U reserve = reserve_bytes();

    if (vram_budget_bytes_ > 0) {
      const U fixed = sat_add(sat_add(resident_bytes_, vram_queue_bytes_), reserve);
      const U avail = (vram_budget_bytes_ > fixed) ? (vram_budget_bytes_ - fixed) : 0ULL;

      if (est_tile <= avail) {
        const U fits = est_tile ? (avail / est_tile) : U(eff_max_depth);
        target_inflight = static_cast<uint32_t>(std::clamp<U>(fits, 1ULL, U(eff_max_depth)));
        chosen_stripes = base_stripes;
      } else {
        // Even 1 full tile exceeds available VRAM: scale concurrency to 1 and proactively stripe.
        target_inflight = 1;
        if (estimate_tile_vram(req, tile_h) > avail) {
          chosen_stripes = tile_h;
        } else {
          uint32_t lo = base_stripes;
          uint32_t hi = tile_h;
          while (lo + 1 < hi) {
            uint32_t mid = lo + (hi - lo) / 2;
            if (estimate_tile_vram(req, mid) <= avail) {
              hi = mid;
            } else {
              lo = mid;
            }
          }
          chosen_stripes = hi;
        }
        est_tile = estimate_tile_vram(req, chosen_stripes);
      }
    }

    const U est_host = estimate_tile_host(req);

    // VRAM admission check: enforce count <= target_inflight and resident + active + queue + reserve <= budget.
    bool vram_bp = (in_flight_.size() >= target_inflight);
    if (!vram_bp && vram_budget_bytes_ > 0 && !in_flight_.empty()) {
      const U projected = sat_add(sat_add(resident_bytes_, sat_add(active_bytes_, est_tile)),
                                  sat_add(vram_queue_bytes_, reserve));
      if (projected > vram_budget_bytes_) {
        vram_bp = true;
      }
    }

    // Host RAM backpressure check: enforce host_active + host_queue <= host_budget.
    // Always permit forward progress when no tiles are active and host queues are empty.
    bool host_bp = false;
    if (host_budget_bytes_ > 0) {
      if (host_queue_bytes_ >= host_budget_bytes_) {
        host_bp = true;
      } else if ((!in_flight_.empty() || host_queue_bytes_ > 0) &&
                 sat_add(sat_add(host_active_bytes_, est_host), host_queue_bytes_) >
                     host_budget_bytes_) {
        host_bp = true;
      }
    }

    dec.admit_now = (!vram_bp && !host_bp);
    dec.target_inflight = target_inflight;
    dec.stripes = chosen_stripes;
    dec.estimated_tile_bytes = est_tile;
    dec.estimated_host_bytes = est_host;
    dec.vram_backpressure = vram_bp;
    dec.host_backpressure = host_bp;
    return dec;
  }

  bool can_admit(const TileMemoryRequest& req,
                 AdmissionDecision* out_decision = nullptr,
                 uint32_t min_stripes = 1) const {
    AdmissionDecision dec = evaluate(req, min_stripes);
    if (out_decision) *out_decision = dec;
    return dec.admit_now;
  }

  void record_wait(const AdmissionDecision& dec) {
    if (dec.vram_backpressure) {
      ++vram_backpressure_waits_;
      if (dec.target_inflight < cfg_.max_inflight ||
          (vram_budget_bytes_ > 0 && !in_flight_.empty())) {
        ++dynamic_throttle_events_;
      }
    }
    if (dec.host_backpressure) {
      ++host_backpressure_waits_;
    }
  }

  void admit(U tile_id, const AdmissionDecision& dec, const TileMemoryRequest& req) {
    // If replacing an existing record for the same tile_id (should not happen after fallback/complete),
    // release old accounting cleanly first.
    auto prev = in_flight_.find(tile_id);
    if (prev != in_flight_.end()) {
      release_record(prev->second);
      in_flight_.erase(prev);
    }

    const uint32_t concurrent = static_cast<uint32_t>(in_flight_.size() + 1);
    InFlightRecord rec;
    rec.estimated_tile_bytes = dec.estimated_tile_bytes;
    rec.estimated_host_bytes = dec.estimated_host_bytes;
    rec.stripes = dec.stripes;
    rec.concurrent_at_admit = concurrent;
    rec.fb_entries = req.fb_entries;
    rec.shared_entries = req.shared_entries;
    in_flight_.emplace(tile_id, rec);

    active_bytes_ = sat_add(active_bytes_, dec.estimated_tile_bytes);
    host_active_bytes_ = sat_add(host_active_bytes_, dec.estimated_host_bytes);
    ++tiles_admitted_;
    if (dec.stripes > 1) ++proactive_splits_;

    if (dec.estimated_tile_bytes > predicted_tile_peak_) {
      predicted_tile_peak_ = dec.estimated_tile_bytes;
    }
    const U predicted_total = sat_add(sat_add(resident_bytes_, active_bytes_), vram_queue_bytes_);
    if (predicted_total > predicted_vram_peak_) {
      predicted_vram_peak_ = predicted_total;
    }

    if (peak_active_tiles_ < concurrent) peak_active_tiles_ = concurrent;
    if (max_inflight_admitted_ == 0 || dec.target_inflight > max_inflight_admitted_) {
      max_inflight_admitted_ = dec.target_inflight;
    }
    if (min_inflight_admitted_ == 0 || dec.target_inflight < min_inflight_admitted_) {
      min_inflight_admitted_ = dec.target_inflight;
    }
  }

  void on_complete(const TileCompletion& comp) {
    InFlightRecord rec{};
    bool found = false;
    auto it = in_flight_.find(comp.tile_id);
    if (it != in_flight_.end()) {
      rec = it->second;
      release_record(rec);
      in_flight_.erase(it);
      found = true;
    }
    ++tiles_completed_;

    // 1. Update candidate density & CSR hit density from actual tile telemetry.
    if (comp.points > 0) {
      const double obs_density =
          std::clamp(static_cast<double>(comp.filtered_candidates) / static_cast<double>(comp.points),
                     1e-5, 1.0);
      if (!has_density_sample_) {
        candidate_density_ = obs_density;
        has_density_sample_ = true;
      } else {
        const double alpha = (obs_density > candidate_density_) ? 0.45 : 0.25;
        candidate_density_ = (1.0 - alpha) * candidate_density_ + alpha * obs_density;
      }
    }
    if (comp.kept_candidates > 0 && comp.hit_primes_total > 0) {
      const double obs_hits =
          std::clamp(static_cast<double>(comp.hit_primes_total) /
                         static_cast<double>(comp.kept_candidates),
                     1.0, 256.0);
      avg_hits_per_candidate_ = 0.70 * avg_hits_per_candidate_ + 0.30 * obs_hits;
    }

    // 2. Update pool high-water marks if caller passed live pool stats.
    if (comp.observed_reserved_peak > 0 || comp.observed_bucket_peak > 0) {
      observe_pool_stats(comp.observed_reserved_peak, comp.observed_bucket_peak,
                         comp.observed_requested_peak, comp.observed_cached_free);
    }

    // 3. Determine per-tile observed VRAM sample for calibration feedback.
    U obs_tile = 0;
    if (comp.observed_tile_bytes > 0) {
      obs_tile = comp.observed_tile_bytes;
    } else if (comp.observed_reserved_peak > 0 || comp.observed_bucket_peak > 0) {
      const U total_obs = std::max<U>(comp.observed_reserved_peak, comp.observed_bucket_peak);
      const U active_obs = (total_obs > resident_bytes_) ? (total_obs - resident_bytes_) : 0ULL;
      const U divisor = std::max<U>(1ULL, U(peak_active_tiles_));
      obs_tile = active_obs / divisor;
    } else if (found && comp.points > 0) {
      // Post-hoc working-set reconstruction from actual candidate/hit counts (no stderr spam).
      const uint32_t s = std::max<uint32_t>(1u, comp.stripes_used);
      const U sub_pts = (comp.points + U(s) - 1) / U(s);
      const size_t per_tile_entries = rec.shared_entries ? (rec.fb_entries / 8) : rec.fb_entries;
      const V l0 = std::max<V>(1u, comp.limbs0);
      const V l1 = std::max<V>(1u, comp.limbs1);
      const V max_l = std::max<V>(l0, l1);
      const U sieve_obs = static_cast<U>(estimate_tile_bytes(sub_pts, per_tile_entries, max_l));
      const U sub_cands = (comp.filtered_candidates + U(s) - 1) / U(s);
      const U sub_hits = (comp.hit_primes_total + U(s) - 1) / U(s);
      const U fac_word = comp.factors_are_32 ? 4ULL : 8ULL;
      const U per_cand = 4ULL + sat_mul(U(l0) + U(l1), 4ULL) + 16ULL + 8ULL +
                         sat_mul(2ULL * U(comp.factor_stride), fac_word);
      const U cand_obs = sat_add(sat_mul(sub_cands, per_cand), sat_mul(sub_hits, 4ULL));
      const U entry_bytes = sat_mul(U(per_tile_entries), U(sizeof(DeviceEntry)));
      const U limb_scratch = sat_mul(U(max_l), 65536ULL);
      obs_tile = std::max<U>(sieve_obs, sat_add(entry_bytes, sat_add(cand_obs, limb_scratch)));
    }

    if (obs_tile > 0) {
      if (obs_tile > observed_tile_peak_) observed_tile_peak_ = obs_tile;
      if (!has_pool_vram_peak_) {
        const U approx_total =
            sat_add(resident_bytes_, sat_mul(obs_tile, std::max<U>(1ULL, U(rec.concurrent_at_admit))));
        if (approx_total > observed_vram_peak_) observed_vram_peak_ = approx_total;
      }
      if (found && rec.estimated_tile_bytes > 0) {
        const double pred = static_cast<double>(rec.estimated_tile_bytes);
        const double obs = static_cast<double>(obs_tile);
        const double err_pct = 100.0 * (pred - obs) / obs;
        if (std::isfinite(err_pct)) {
          last_prediction_error_pct_ = err_pct;
          has_last_error_ = true;
        }
        const double ratio = obs / pred;
        if (std::isfinite(ratio) && ratio > 0.0) {
          const double target_factor = std::clamp(calibration_factor_ * ratio, 0.15, 8.0);
          // Converge quickly upward to prevent OOM, smoothly downward to recover concurrency.
          const double alpha = (ratio > 1.0) ? 0.60 : 0.35;
          calibration_factor_ =
              std::clamp((1.0 - alpha) * calibration_factor_ + alpha * target_factor, 0.15, 8.0);
        }
      }
    }
  }

  // Final fallback on unexpected GPU OOM: never skip the logical tile.
  // Escalates horizontal stripes (doubling up to tile_height) and throttles target_inflight.
  OomFallbackDecision on_oom_fallback(U tile_id, uint32_t current_stripes, V tile_height) {
    auto it = in_flight_.find(tile_id);
    if (it != in_flight_.end()) {
      release_record(it->second);
      in_flight_.erase(it);
    }

    ++oom_fallbacks_;
    ++reprocessed_tiles_;

    const uint32_t max_h = std::max<uint32_t>(1u, tile_height);
    const uint32_t cur_s = std::clamp<uint32_t>(current_stripes, 1u, max_h);
    const uint32_t prev_cap = oom_inflight_cap_;
    const bool had_other_active = !in_flight_.empty();

    uint32_t next_s = cur_s;
    if (cur_s < max_h) {
      const U doubled = std::max<U>(2ULL, U(cur_s) * 2ULL);
      next_s = static_cast<uint32_t>(std::min<U>(U(max_h), doubled));
    }
    oom_min_stripes_ = std::max<uint32_t>(oom_min_stripes_, next_s);

    if (oom_inflight_cap_ > 1) {
      oom_inflight_cap_ = std::max<uint32_t>(1u, oom_inflight_cap_ / 2u);
      ++dynamic_throttle_events_;
    }

    calibration_factor_ = std::min(8.0, calibration_factor_ * 1.5);

    OomFallbackDecision out;
    out.next_stripes = next_s;
    out.next_target_inflight = oom_inflight_cap_;
    // Retry whenever we can increase striping, lower concurrency cap, or drain peer active tiles.
    out.can_retry = (next_s > cur_s) || (oom_inflight_cap_ < prev_cap) || had_other_active;
    return out;
  }

  // Release an in-flight slot on a non-OOM fatal error.
  void on_abort(U tile_id) {
    auto it = in_flight_.find(tile_id);
    if (it != in_flight_.end()) {
      release_record(it->second);
      in_flight_.erase(it);
    }
  }

  // Feed authoritative device pool counters (e.g. from gpu_memory_stats()).
  void observe_pool_stats(U reserved_peak,
                          U bucket_peak,
                          U /*requested_peak*/ = 0,
                          U cached_free = 0) {
    if (reserved_peak > 0 || bucket_peak > 0) {
      if (!has_pool_vram_peak_) {
        observed_vram_peak_ = std::max<U>(reserved_peak, bucket_peak);
        observed_bucket_peak_ = bucket_peak;
        has_pool_vram_peak_ = true;
      } else {
        observed_vram_peak_ = std::max<U>(observed_vram_peak_, std::max<U>(reserved_peak, bucket_peak));
        observed_bucket_peak_ = std::max<U>(observed_bucket_peak_, bucket_peak);
      }
    }
    if (cached_free > 0) {
      vram_queue_bytes_ = cached_free;
    }
  }

  BudgetStats stats() const {
    BudgetStats s;
    s.vram_budget_bytes = vram_budget_bytes_;
    s.host_budget_bytes = host_budget_bytes_;
    s.resident_bytes = resident_bytes_;
    s.reserve_bytes = reserve_bytes();
    s.active_bytes = active_bytes_;
    s.vram_queue_bytes = vram_queue_bytes_;
    s.host_active_bytes = host_active_bytes_;
    s.host_queue_bytes = host_queue_bytes_;
    s.predicted_tile_peak = predicted_tile_peak_;
    s.predicted_vram_peak = predicted_vram_peak_;
    s.observed_tile_peak = observed_tile_peak_;
    s.observed_vram_peak = observed_vram_peak_;
    s.observed_bucket_peak = observed_bucket_peak_;
    s.calibration_factor = calibration_factor_;
    s.candidate_density = candidate_density_;
    s.last_prediction_error_pct = last_prediction_error_pct_;
    if (has_pool_vram_peak_ && observed_vram_peak_ > 0 && tiles_admitted_ > 0) {
      const double err = 100.0 * (static_cast<double>(predicted_vram_peak_) -
                                  static_cast<double>(observed_vram_peak_)) /
                         static_cast<double>(observed_vram_peak_);
      s.prediction_error_pct = std::isfinite(err) ? err : 0.0;
    } else if (has_last_error_) {
      s.prediction_error_pct = last_prediction_error_pct_;
    } else {
      s.prediction_error_pct = 0.0;
    }
    s.max_inflight_admitted = max_inflight_admitted_;
    s.min_inflight_admitted = min_inflight_admitted_;
    s.peak_active_tiles = peak_active_tiles_;
    s.dynamic_throttle_events = dynamic_throttle_events_;
    s.vram_backpressure_waits = vram_backpressure_waits_;
    s.host_backpressure_waits = host_backpressure_waits_;
    s.proactive_splits = proactive_splits_;
    s.oom_fallbacks = oom_fallbacks_;
    s.reprocessed_tiles = reprocessed_tiles_;
    s.tiles_admitted = tiles_admitted_;
    s.tiles_completed = tiles_completed_;
    return s;
  }

  std::string format_summary() const {
    const BudgetStats s = stats();
    std::ostringstream out;
    out << "budget_scheduler vram_budget=" << s.vram_budget_bytes
        << " host_budget=" << s.host_budget_bytes
        << " resident=" << s.resident_bytes
        << " reserve=" << s.reserve_bytes
        << " predicted_peak=" << s.predicted_vram_peak
        << " observed_peak=" << s.observed_vram_peak
        << " pred_err_pct=" << std::fixed << std::setprecision(2) << s.prediction_error_pct
        << " inflight_min=" << s.min_inflight_admitted
        << " inflight_max=" << s.max_inflight_admitted
        << " throttle_waits=" << s.dynamic_throttle_events
        << " host_waits=" << s.host_backpressure_waits
        << " proactive_splits=" << s.proactive_splits
        << " oom_fallbacks=" << s.oom_fallbacks
        << " reprocessed_tiles=" << s.reprocessed_tiles;
    return out.str();
  }

 private:
  struct InFlightRecord {
    U estimated_tile_bytes = 0;
    U estimated_host_bytes = 0;
    uint32_t stripes = 1;
    uint32_t concurrent_at_admit = 1;
    size_t fb_entries = 0;
    bool shared_entries = false;
  };

  static U sat_add(U a, U b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
  static U sat_mul(U a, U b) { return (b && a > UINT64_MAX / b) ? UINT64_MAX : a * b; }
  static U scale_bytes(U bytes, double factor) {
    if (!bytes || factor <= 0.0 || !std::isfinite(factor)) return bytes;
    const double scaled = static_cast<double>(bytes) * factor;
    if (!std::isfinite(scaled) || scaled >= static_cast<double>(UINT64_MAX)) return UINT64_MAX;
    return std::max<U>(1ULL, static_cast<U>(std::ceil(scaled)));
  }

  void release_record(const InFlightRecord& rec) {
    active_bytes_ = (active_bytes_ > rec.estimated_tile_bytes)
                        ? (active_bytes_ - rec.estimated_tile_bytes)
                        : 0ULL;
    host_active_bytes_ = (host_active_bytes_ > rec.estimated_host_bytes)
                             ? (host_active_bytes_ - rec.estimated_host_bytes)
                             : 0ULL;
  }

  BudgetSchedulerConfig cfg_{};
  U vram_budget_bytes_ = 0;
  U host_budget_bytes_ = 0;
  U resident_bytes_ = 0;
  U active_bytes_ = 0;
  U vram_queue_bytes_ = 0;
  U host_active_bytes_ = 0;
  U host_queue_bytes_ = 0;

  uint32_t oom_inflight_cap_ = 1;
  uint32_t oom_min_stripes_ = 1;
  double calibration_factor_ = 1.0;
  double candidate_density_ = 0.02;
  double avg_hits_per_candidate_ = 12.0;
  bool has_density_sample_ = false;
  bool has_pool_vram_peak_ = false;
  bool has_last_error_ = false;

  U predicted_tile_peak_ = 0;
  U predicted_vram_peak_ = 0;
  U observed_tile_peak_ = 0;
  U observed_vram_peak_ = 0;
  U observed_bucket_peak_ = 0;
  double last_prediction_error_pct_ = 0.0;

  uint32_t max_inflight_admitted_ = 0;
  uint32_t min_inflight_admitted_ = 0;
  uint32_t peak_active_tiles_ = 0;
  U dynamic_throttle_events_ = 0;
  U vram_backpressure_waits_ = 0;
  U host_backpressure_waits_ = 0;
  U proactive_splits_ = 0;
  U oom_fallbacks_ = 0;
  U reprocessed_tiles_ = 0;
  U tiles_admitted_ = 0;
  U tiles_completed_ = 0;

  std::unordered_map<U, InFlightRecord> in_flight_;
};

}  // namespace gnfs
