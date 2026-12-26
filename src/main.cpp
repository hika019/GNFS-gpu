#include "budget_scheduler.hpp"
#include "fb_cache.hpp"
#include "journal.hpp"
#include "math_core.hpp"
#include "planner.hpp"
#include "staged_dataflow.hpp"
#include "tile_reorder.hpp"
#include "verification.hpp"
#include "verify_pool.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#endif

using namespace gnfs;

namespace {
struct ProcessRss {
  U current_rss = 0;
  U peak_rss = 0;
};

ProcessRss process_rss_bytes() {
  ProcessRss out;
#ifdef _WIN32
  using GetMemInfoFn = BOOL(WINAPI*)(HANDLE, PPROCESS_MEMORY_COUNTERS, DWORD);
  static const auto fn = []() -> GetMemInfoFn {
    HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
    return k32 ? reinterpret_cast<GetMemInfoFn>(
                     reinterpret_cast<void*>(GetProcAddress(k32, "K32GetProcessMemoryInfo")))
               : nullptr;
  }();
  if (fn) {
    PROCESS_MEMORY_COUNTERS pmc{};
    pmc.cb = sizeof(pmc);
    if (fn(GetCurrentProcess(), &pmc, pmc.cb)) {
      out.current_rss = static_cast<U>(pmc.WorkingSetSize);
      out.peak_rss = static_cast<U>(pmc.PeakWorkingSetSize);
    }
  }
#else
  std::ifstream st("/proc/self/status");
  std::string line;
  while (std::getline(st, line)) {
    auto parse_kib = [&](const char* prefix, U& dst) {
      const size_t n = std::char_traits<char>::length(prefix);
      if (line.compare(0, n, prefix) == 0) {
        std::istringstream iss(line.substr(n));
        U kib = 0;
        if (iss >> kib) dst = kib * 1024ULL;
      }
    };
    parse_kib("VmRSS:", out.current_rss);
    parse_kib("VmHWM:", out.peak_rss);
  }
#endif
  return out;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    auto setup_start = std::chrono::steady_clock::now();
    if (argc < 2 || std::string(argv[1]) == "--help") {
      help();
      return argc < 2 ? 2 : 0;
    }

    // 1. Planner: parse CLI flags, apply defaults table, and validate constraints.
    const PlanConfig cfg = parse_plan(argc, argv);
    if (cfg.settings) {
      std::cout << cfg.settings_json() << "\n";
      return 0;
    }
    const Big& N = cfg.N;
    const U nb = cfg.nb;
    const V B = cfg.B, w = cfg.w, h = cfg.h, powerlimit = cfg.powerlimit, qtiles = cfg.qtiles,
            nchars = cfg.nchars;
    const U q = cfg.q, qmin = cfg.qmin, qmax = cfg.qmax;
    const Options o = cfg.o;
    const U relation_limit = cfg.relation_limit, tiles = cfg.tiles, witness = cfg.witness,
            dependencies_limit = cfg.dependencies_limit, la_every = cfg.la_every,
            log_every = cfg.log_every, gpu_inflight = cfg.gpu_inflight,
            gpu_memory_mib = cfg.gpu_memory_mib;
    const bool exact_audit = cfg.exact_audit, cpu = cfg.cpu, sieve_only = cfg.sieve_only;
    const bool staged_mode = (cfg.pipeline_mode == "staged");
    const size_t stage_queue_cap = static_cast<size_t>(cfg.stage_queue_cap);

    if (N % 2 == 0) {
      std::cout << "factor 2 " << N / 2 << "\n";
      return 0;
    }
    Big sq = iroot(N, 2);
    if (sq * sq == N) {
      std::cout << "factor " << sq << ' ' << sq << '\n';
      return 0;
    }

    // 2. Mathematical Core: polynomial selection / import and factor base setup.
    Polynomial f;
    if (!cfg.polyfile.empty())
      f = read_polyfile(cfg.polyfile, N, witness, sieve_only);
    else if (cfg.poly.empty())
      f = choose(N, cfg.degree, cfg.attempts, witness, cfg.poly_keep);
    else
      f = parse_poly_spec(cfg.poly, N, witness);
    if (cfg.polyfile.empty() && cfg.poly.empty() && nb > 300)
      std::cerr << log_stamp()
                << "warning: the internal base-m polynomial is far from CADO-NFS polyselect quality (RSA-129: ~170x fewer relations per special-q); use --poly-file\n";
    const std::string desc = poly_description(f);
    std::cerr << log_stamp() << "N_bits=" << nb << " " << desc
              << " backend=" << (cpu ? "CPU" : "CUDA") << "\n";
    std::cerr << log_stamp() << "B=" << B << " lp=" << o.lp << " k=" << o.k << " width=" << w
              << " height=" << h << " tiles=" << tiles << " q=" << q << " q-range=" << qmin << ":"
              << qmax << " lpb=" << o.lpb0 << ":" << o.lpb1 << " mfb=" << o.mfb0 << ":" << o.mfb1
              << "\n";
    write_polyfile(cfg.writepoly, f, N);
    if (cfg.plan) {
      auto l = layout(f, lattice(0, 0, w, h, 1), o);
      std::cout << "plan N_bits=" << nb << " degree=" << f.degree() << " limbs=" << l.spec.limbs
                << " norm_capacity_bits=" << U(l.spec.limbs) * 32 << "\n";
      return 0;
    }
#ifdef CPU_ONLY
    if (!cpu) throw std::runtime_error("CPU-only binary: explicitly use --cpu");
#endif

    const std::filesystem::path fb_cache_dir = cfg.resolve_fb_cache_dir();
    std::array<std::vector<Root>, 2> fb;
    FbCacheStatus fb_status = FbCacheStatus::Disabled;
    auto fb_start = std::chrono::steady_clock::now();
    if (!fb_cache_dir.empty()) {
      std::vector<std::string> coeff_strs;
      coeff_strs.reserve(f.c.size());
      for (const auto& x : f.c) coeff_strs.push_back(x.str());
      auto fb_key = fb_cache_key(f.degree(), f.g0.str(), f.g1.str(), coeff_strs, B, powerlimit);
      fb_status = load_fb_cache(fb_cache_dir, fb_key, B, powerlimit, fb);
      if (fb_status != FbCacheStatus::Hit) {
        fb = factorbase(f, B, powerlimit);
        save_fb_cache(fb_cache_dir, fb_key, B, powerlimit, fb);
      }
    } else {
      fb = factorbase(f, B, powerlimit);
    }
    double fb_setup_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - fb_start).count();
    auto chars = sieve_only ? std::vector<std::pair<V, V>>{} : characters(f, o.lp, nchars);
    Big bound = cofactor_bound(o);
    std::cerr << log_stamp() << "factor base: rational=" << fb[0].size()
              << " algebraic=" << fb[1].size() << " fb_cache=" << fb_cache_status_name(fb_status)
              << " fb_setup_seconds=" << fb_setup_seconds
              << " seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - setup_start)
                     .count()
              << " fb_hash0=" << std::hex << fb_hash(fb[0]) << " fb_hash1=" << fb_hash(fb[1])
              << std::dec << " cofactor rho_budget=" << o.rho << " ecm_curves=" << o.curves
              << " B1=" << o.ecm_b1 << "\n";
    {
      const auto rss = process_rss_bytes();
      std::cerr << log_stamp() << "stage_rss stage=fb current_rss_bytes=" << rss.current_rss
                << " peak_rss_bytes=" << rss.peak_rss << "\n";
    }

    // 3. Relation Store: open shard writer and/or local checkpoint journal.
    const std::string fp = cfg.fingerprint(desc);
    // Exact by default: every verified relation is written; downstream filters dedup by (a,b).
    const char* geo = std::getenv("GNFS_GEOMETRIC_DEDUP");
    const bool dedup = sieve_only && qmin && geo && std::string(geo) == "1";
    ShardWriter shards(cfg.relationdir, fp, dedup);
    Journal j(cfg.checkpoint, fp, f);
    auto& rs = j.rs;
    std::set<std::pair<I, I>> seen;
    for (auto& r : rs) seen.emplace(r.c.a, r.c.b);
    if (j.next)
      std::cerr << log_stamp() << "resume next tile=" << j.next << " relations=" << rs.size()
                << "\n";

    auto start = std::chrono::steady_clock::now();
    std::mt19937_64 rng(17);
    size_t last_la = 0, la_next = 30;
    auto solve = [&]() {
      if (rs.empty() || rs.size() == last_la) return false;
      last_la = rs.size();
      auto deps = dependencies(rs, dependencies_limit);
      for (auto& d : deps) {
        Big g = try_dep(rs, d, f, N, witness);
        if (g > 1 && g < N && N % g == 0) {
          std::cout << "factor " << g << ' ' << N / g << '\n';
          return true;
        }
      }
      for (int i = 0; i < 16 && !deps.empty(); i++) {
        Ids d = deps.front();
        for (size_t k = 1; k < deps.size(); k++)
          if (rng() & 1) d = sx(d, deps[k]);
        Big g = try_dep(rs, d, f, N, witness);
        if (g > 1 && g < N && N % g == 0) {
          std::cout << "factor " << g << ' ' << N / g << '\n';
          return true;
        }
      }
      return false;
    };

    std::vector<V> trial_primes;
    if (exact_audit)
      for (V p = 2; p <= B; p++)
        if (prime(p)) trial_primes.push_back(p);
    U audit_exact = 0, audit_gpu = 0, audit_both = 0, audit_sieve_miss = 0,
      audit_cofactor_miss = 0;
    const bool host_entries = cpu || o.audit;
    using EntrySet = std::array<std::vector<Entry>, 2>;

    // 4. Execution Runtime: up to `depth` tiles in flight on the GPU, each on its own
    // CUDA stream. Completed GPU tiles enter CPU verification in completion order (no
    // head-of-line blocking), while shard/journal commits are strictly drained in
    // submission/tile-ID order via TileReorderBuffer.
    struct Work {
      U k = 0, seq = 0, q = 0, root = 0;
      LogicalTileId logical_tile_id = 0;
      U logical_seed = 0;
      Tile t{};
      Layout l;
      std::shared_ptr<const EntrySet> es;
      std::array<std::vector<Root>, 2> extra;
      double backend = 0;
      double gpu_queue_ms = 0;
      std::chrono::steady_clock::time_point submitted_at{};
      WideBatch b;
      V stripes = 1;
      U retry_count = 0;
      U host_bytes = 0;
      bool oom_error = false;
      TileMemoryRequest mem_req{};
      std::exception_ptr error;
    };
    struct VerifiedTile {
      U k = 0, q = 0, root = 0;
      Tile t{};
      Layout l;
      WideBatch b;
      double backend = 0, host = 0, verify_sec = 0;
      std::vector<Rel> accepted;
      U filtered = 0, gpu_sides = 0, gpu_rejects = 0, verified_count = 0;
      U host_bytes = 0;
      HitLists audit_hits;
    };
    struct StagedVerified {
      U seq = 0;
      VerifiedTile vt;
    };

#ifndef CPU_ONLY
    if (!cpu) {
      configure_gpu_memory(gpu_memory_mib * 1024 * 1024);
      configure_gpu_dispatch(cfg.gpu_dispatch_profile);
    }
#endif
    [[maybe_unused]] const size_t depth = std::getenv("GNFS_PROFILE") ? 1 : size_t(gpu_inflight);
    [[maybe_unused]] const size_t gpu_budget_bytes = gpu_memory_mib * 1024 * 1024;
    const unsigned hw_threads = std::max(1u, std::thread::hardware_concurrency());
    const size_t staged_verify_workers =
        staged_mode ? ((hw_threads >= 4) ? std::min<size_t>(4, hw_threads / 2)
                                         : (hw_threads >= 2 ? 2 : 1))
                    : 1;
    const size_t verify_inner_budget =
        staged_mode ? std::max<size_t>(1, size_t(hw_threads) / staged_verify_workers)
                    : size_t(hw_threads);
    StageTelemetry stage_telemetry(cfg.pipeline_mode, stage_queue_cap, staged_verify_workers);
    std::atomic<PhysicalChunkId> next_physical_chunk_id{0};
    // Cache holds only the current q's roots; after clear, only live Work objects retain
    // old-q entries (bounded by depth plus the finishing Work).
    U index = 0, commit_seq = 0, exported = 0, proactive_splits = 0;
    std::atomic<U> host_stage_queue_bytes{0};
    auto add_host_bytes = [&](U bytes) {
      host_stage_queue_bytes.fetch_add(bytes, std::memory_order_relaxed);
    };
    auto sub_host_bytes = [&](U bytes) {
      U cur = host_stage_queue_bytes.load(std::memory_order_relaxed);
      while (!host_stage_queue_bytes.compare_exchange_weak(
          cur, (cur > bytes) ? (cur - bytes) : 0ULL, std::memory_order_relaxed)) {
      }
    };
    size_t active_gpu = 0;
    std::atomic<bool> solved{false}, stop{false};
    U cached_q = 0;
    std::map<U, std::shared_ptr<const EntrySet>> cached_entries;
    VerifyPool verification;
    CompletionQueue<std::unique_ptr<Work>> completed;
    TileReorderBuffer<VerifiedTile> reorder(0);
    std::unique_ptr<DispatchPool> dispatch_pool;
    [[maybe_unused]] auto entry_identity = std::make_shared<const FactorBaseIdentity>();
    [[maybe_unused]] const bool reuse_entries = depth > 1 && (!qmin || qtiles > 1);
#ifndef CPU_ONLY
    std::mutex shard_acct_mu;
    U committed_shards = 0, writer_queue_bytes = 0;
    std::deque<U> pending_shard_bytes;
    std::deque<std::unique_ptr<Work>> retry_queue;
    U dispatch_point_limit = UINT64_MAX;
    if (!cpu) {
      dispatch_pool = std::make_unique<DispatchPool>(depth);
      if (cfg.gpu_dispatch_profile == "bounded") {
        dispatch_point_limit = U(1) << 25;
        if (const char* v = std::getenv("GNFS_DISPATCH_MAX_POINTS")) {
          std::string s(v);
          if (!s.empty() && s.find_first_not_of("0123456789") == std::string::npos) {
            try {
              U lim = std::stoull(s);
              if (lim >= 1 && lim <= (U(1) << 25)) dispatch_point_limit = lim;
            } catch (...) {
            }
          }
        }
      }
    }
    BudgetSchedulerConfig sched_cfg;
    sched_cfg.vram_budget_bytes = gpu_budget_bytes;
    sched_cfg.host_budget_bytes = cfg.host_memory_budget_bytes();
    sched_cfg.resident_bytes =
        estimate_resident_vram_bytes(fb[0].size() + fb[1].size(), reuse_entries);
    sched_cfg.max_inflight = static_cast<uint32_t>(std::min<size_t>(depth, UINT32_MAX));
    BudgetScheduler scheduler(sched_cfg);
#endif
    double gpu_seconds = 0, host_seconds = 0, progress_seconds = 0, verify_seconds = 0,
           commit_seconds = 0, queue_wait_seconds = 0;
    U progress_lines = 0;
    struct Progress {
      U count = 0, first = 0, last = 0, points = 0, candidates = 0, rejected = 0, gpu_sides = 0,
        gpu_rejects = 0, cpu_sides = 0, verified = 0, q = 0, root = 0;
      V limbs = 0;
      double backend = 0, host = 0;
    } progress;

    auto emit_progress = [&]() {
      if (!progress.count) return;
      auto began = std::chrono::steady_clock::now();
      std::ostringstream line;
      line << log_stamp() << "tile=" << progress.last << " first_tile=" << progress.first
           << " batch_tiles=" << progress.count << " q=" << progress.q << ":" << progress.root
           << " limbs=" << progress.limbs << " points=" << progress.points
           << " residual_candidates=" << progress.candidates << " rejected=" << progress.rejected
           << " gpu_cofactor_sides=" << progress.gpu_sides
           << " gpu_rejected_sides=" << progress.gpu_rejects
           << " cpu_cofactor_sides=" << progress.cpu_sides << " verified=" << progress.verified
           << " total=" << (sieve_only ? exported : rs.size())
           << " backend_seconds=" << progress.backend << " audit_verify_seconds=" << progress.host
           << " rels_per_sec="
           << double(sieve_only ? exported : rs.size()) /
                  std::max(1e-9,
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                               .count())
           << "\n";
      std::cerr << line.str();
      progress_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
      ++progress_lines;
      progress = Progress{};
    };

    // Diagnostic only (GNFS_GEOMETRIC_DEDUP=1), lossy: drop a relation found at q when a
    // smaller special-q p in [qmin,q) geometrically covers it.
    std::atomic<U> duplicates{0};
    auto duplicate = [&](const Rel& r, U qq) {
      if (!dedup) return false;
      const auto& fa = r.factors[1];
      const U lp1 = side_options(o, 1).lp;
      V total_large = 0, over_lp1 = 0;
      for (U z : fa)
        if (z > B) {
          ++total_large;
          if (z > lp1) ++over_lp1;
        }
      for (size_t x = 0; x < fa.size(); x++) {
        U p = fa[x];
        if ((x && fa[x - 1] == p) || p == qq || p < qmin || p >= qq) continue;
        V rem_large = total_large;
        V rem_over = over_lp1;
        if (p > B) {
          for (size_t k = x; k < fa.size() && fa[k] == p; ++k) {
            --rem_large;
            if (p > lp1) --rem_over;
          }
        }
        if (rem_over > 0 || rem_large > o.k) continue;
        U g = 0, bi = inv(mod(r.c.b, p), p, g);
        if (g != 1) continue;
        U rt = mul(mod(r.c.a, p), bi, p);
        if (!deriv(f, rt, p)) continue;
        Tile u = cached_lattice(p, rt, w, h, f.skew_exp, lattice);
        if (lattice_contains_point(u, r.c.a, r.c.b, w, h, qtiles)) return true;
      }
      return false;
    };

    auto verify_work = [&](Work& wk, VerifyPool& pool, size_t inner_cap) -> VerifiedTile {
      auto host_start = std::chrono::steady_clock::now();
      auto& b = wk.b;
      const Tile& t = wk.t;
      const Layout& l = wk.l;
      U qq = wk.q;
      if (b.res_limbs[0] < 1 || b.res_limbs[1] < 1 || b.res_limbs[0] > spec_limbs(l.spec, 0) ||
          b.res_limbs[1] > spec_limbs(l.spec, 1))
        throw std::logic_error("GPU/CPU residual width mismatch");
      const size_t res_stride = size_t(b.res_limbs[0]) + b.res_limbs[1];
      if (b.residuals.size() != b.candidates.size() * res_stride ||
          (!b.factor_status.empty() &&
           (b.factor_status.size() != b.candidates.size() * 2 ||
            b.factor_count() != b.factor_status.size() * b.factor_stride)))
        throw std::logic_error("GPU/CPU result layout mismatch");
      if (b.has_hits) check_hit_layout(b);
      for (V status : b.factor_status) {
        if (status == COF_STATUS_ARITH_ERROR)
          throw std::logic_error("GPU cofactor arithmetic error");
        if (status == COF_STATUS_PENDING || status == COF_STATUS_WIDE_PENDING)
          throw std::logic_error("unresolved GPU cofactor status");
      }
      if (o.audit && !cpu) audit_wide(t, *wk.es, o, l, b);
      auto hits = b.has_hits ? HitLists{} : collect_hits(t, *wk.es, b.candidates);
      // A GPU definitive cofactor reject needs no host work (audit mode re-checks it inside verify).
      std::vector<size_t> todo;
      todo.reserve(b.candidates.size());
      for (size_t i = 0; i < b.candidates.size(); i++) {
        bool rejected = !b.factor_status.empty() &&
                        (b.factor_status[2 * i] == COF_STATUS_REJECT ||
                         b.factor_status[2 * i + 1] == COF_STATUS_REJECT);
        if (!rejected || o.audit) todo.push_back(i);
      }
      // Exact Boost verification of the survivors, split across host threads; results are merged in candidate order.
      std::vector<Rel> found(todo.size());
      std::vector<char> ok(todo.size());
      auto verify_start = std::chrono::steady_clock::now();
      const size_t base_per_worker = bound > UINT64_MAX ? 1 : 64;
      size_t eff_per_worker = base_per_worker;
      if (staged_mode && !todo.empty()) {
        const size_t cap = std::max<size_t>(1, inner_cap);
        eff_per_worker = std::max<size_t>(base_per_worker, (todo.size() + cap - 1) / cap);
      }
      pool.run(
          todo.size(),
          [&](size_t x) {
            size_t i = todo[x];
            ok[x] = verify(f, t, hits, i, chars, o, b.candidates[i],
                           b.residuals.data() + i * res_stride, found[x], b, sieve_only);
            if (ok[x] && sieve_only && duplicate(found[x], qq)) {
              ok[x] = 0;
              duplicates++;
            }
          },
          eff_per_worker);
      const double vsec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - verify_start).count();
      VerifiedTile vt;
      vt.k = wk.k;
      vt.q = wk.q;
      vt.root = wk.root;
      vt.t = t;
      vt.l = l;
      vt.backend = wk.backend;
      vt.verify_sec = vsec;
      vt.filtered = cpu ? U(b.candidates.size()) : b.filtered_candidates;
      vt.gpu_sides = cpu ? U(0) : b.gpu_cofactor_sides;
      vt.gpu_rejects = cpu ? U(0) : b.gpu_rejected_sides;
      vt.accepted.reserve(todo.size());
      for (size_t x = 0; x < todo.size(); x++)
        if (ok[x]) vt.accepted.push_back(std::move(found[x]));
      vt.verified_count = U(vt.accepted.size());
      if (exact_audit) {
        vt.audit_hits = std::move(hits);
        vt.b = std::move(b);
      } else {
        vt.b.points = b.points;
        vt.b.rejected = b.rejected;
      }
      vt.host = std::chrono::duration<double>(std::chrono::steady_clock::now() - host_start).count();
      return vt;
    };

    // Multi-tile candidate batch verification: flattens survivors across a small-tile
    // CandidateBatchWindow into a single VerifyPool dispatch while preserving exact
    // per-tile ownership and canonical candidate order.
    auto verify_work_batch =
        [&](std::vector<CandidateBatchWindow<std::unique_ptr<Work>>::Entry>& batch,
            VerifyPool& pool, size_t inner_cap) -> std::vector<StagedVerified> {
      if (batch.size() == 1) {
        auto& wk = *batch[0].item;
        std::vector<StagedVerified> single;
        single.reserve(1);
        single.push_back(StagedVerified{wk.seq, verify_work(wk, pool, inner_cap)});
        return single;
      }
      auto batch_start = std::chrono::steady_clock::now();
      const size_t n = batch.size();
      struct Prep {
        size_t res_stride = 0;
        HitLists hits;
        std::vector<size_t> todo;
        std::vector<Rel> found;
        std::vector<char> ok;
      };
      std::vector<Prep> preps(n);
      size_t total_todo = 0;
      for (size_t ti = 0; ti < n; ++ti) {
        auto& wk = *batch[ti].item;
        auto& b = wk.b;
        const Tile& t = wk.t;
        const Layout& l = wk.l;
        if (b.res_limbs[0] < 1 || b.res_limbs[1] < 1 || b.res_limbs[0] > spec_limbs(l.spec, 0) ||
            b.res_limbs[1] > spec_limbs(l.spec, 1))
          throw std::logic_error("GPU/CPU residual width mismatch");
        const size_t res_stride = size_t(b.res_limbs[0]) + b.res_limbs[1];
        if (b.residuals.size() != b.candidates.size() * res_stride ||
            (!b.factor_status.empty() &&
             (b.factor_status.size() != b.candidates.size() * 2 ||
              b.factor_count() != b.factor_status.size() * b.factor_stride)))
          throw std::logic_error("GPU/CPU result layout mismatch");
        if (b.has_hits) check_hit_layout(b);
        for (V status : b.factor_status) {
          if (status == COF_STATUS_ARITH_ERROR)
            throw std::logic_error("GPU cofactor arithmetic error");
          if (status == COF_STATUS_PENDING || status == COF_STATUS_WIDE_PENDING)
            throw std::logic_error("unresolved GPU cofactor status");
        }
        if (o.audit && !cpu) audit_wide(t, *wk.es, o, l, b);
        preps[ti].res_stride = res_stride;
        preps[ti].hits = b.has_hits ? HitLists{} : collect_hits(t, *wk.es, b.candidates);
        preps[ti].todo.reserve(b.candidates.size());
        for (size_t i = 0; i < b.candidates.size(); i++) {
          bool rejected = !b.factor_status.empty() &&
                          (b.factor_status[2 * i] == COF_STATUS_REJECT ||
                           b.factor_status[2 * i + 1] == COF_STATUS_REJECT);
          if (!rejected || o.audit) preps[ti].todo.push_back(i);
        }
        preps[ti].found.resize(preps[ti].todo.size());
        preps[ti].ok.resize(preps[ti].todo.size());
        total_todo += preps[ti].todo.size();
      }
      std::vector<CandidateIndexRef> flat;
      flat.reserve(total_todo);
      for (size_t ti = 0; ti < n; ++ti) {
        for (size_t ci = 0; ci < preps[ti].todo.size(); ++ci) {
          flat.push_back(CandidateIndexRef{ti, ci});
        }
      }
      auto verify_start = std::chrono::steady_clock::now();
      const size_t base_per_worker = bound > UINT64_MAX ? 1 : 64;
      size_t eff_per_worker = base_per_worker;
      if (!flat.empty()) {
        const size_t cap = std::max<size_t>(1, inner_cap);
        eff_per_worker = std::max<size_t>(base_per_worker, (flat.size() + cap - 1) / cap);
      }
      pool.run(
          flat.size(),
          [&](size_t x) {
            const auto ref = flat[x];
            auto& wk = *batch[ref.tile_idx].item;
            auto& pr = preps[ref.tile_idx];
            const size_t i = pr.todo[ref.cand_idx];
            pr.ok[ref.cand_idx] =
                verify(f, wk.t, pr.hits, i, chars, o, wk.b.candidates[i],
                       wk.b.residuals.data() + i * pr.res_stride, pr.found[ref.cand_idx], wk.b,
                       sieve_only);
            if (pr.ok[ref.cand_idx] && sieve_only && duplicate(pr.found[ref.cand_idx], wk.q)) {
              pr.ok[ref.cand_idx] = 0;
              duplicates++;
            }
          },
          eff_per_worker);
      const double total_vsec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - verify_start).count();
      const double total_hsec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - batch_start).count();
      std::vector<StagedVerified> out;
      out.reserve(n);
      for (size_t ti = 0; ti < n; ++ti) {
        auto& wk = *batch[ti].item;
        auto& pr = preps[ti];
        const double share = total_todo ? (double(pr.todo.size()) / double(total_todo))
                                        : (1.0 / double(n));
        VerifiedTile vt;
        vt.k = wk.k;
        vt.q = wk.q;
        vt.root = wk.root;
        vt.t = wk.t;
        vt.l = wk.l;
        vt.backend = wk.backend;
        vt.verify_sec = total_vsec * share;
        vt.filtered = cpu ? U(wk.b.candidates.size()) : wk.b.filtered_candidates;
        vt.gpu_sides = cpu ? U(0) : wk.b.gpu_cofactor_sides;
        vt.gpu_rejects = cpu ? U(0) : wk.b.gpu_rejected_sides;
        vt.accepted.reserve(pr.todo.size());
        for (size_t x = 0; x < pr.todo.size(); x++)
          if (pr.ok[x]) vt.accepted.push_back(std::move(pr.found[x]));
        vt.verified_count = U(vt.accepted.size());
        if (exact_audit) {
          vt.audit_hits = std::move(pr.hits);
          vt.b = std::move(wk.b);
        } else {
          vt.b.points = wk.b.points;
          vt.b.rejected = wk.b.rejected;
        }
        vt.host = total_hsec * share;
        out.push_back(StagedVerified{wk.seq, std::move(vt)});
      }
      return out;
    };

    auto commit_tile = [&](VerifiedTile&& vt) {
      auto commit_start = std::chrono::steady_clock::now();
      U k = vt.k, qq = vt.q, root = vt.root;
      size_t first = rs.size();
      U added = 0;
      if (sieve_only) {
        const U shard_bytes = 4096ULL + vt.accepted.size() * 192ULL;
        shards.commit(k, qq, root, vt.t, vt.accepted, vt.backend);
#ifndef CPU_ONLY
        if (!cpu) {
          std::lock_guard<std::mutex> lock(shard_acct_mu);
          ++committed_shards;
          pending_shard_bytes.push_back(shard_bytes);
          writer_queue_bytes += shard_bytes;
        }
#else
        (void)shard_bytes;
#endif
        added = vt.accepted.size();
        exported += added;
        if (relation_limit && exported >= relation_limit) stop = true;
      } else {
        for (auto& r : vt.accepted)
          if (seen.emplace(r.c.a, r.c.b).second) rs.push_back(std::move(r));
        added = rs.size() - first;
      }
      if (exact_audit) {
        auto& b = vt.b;
        const size_t res_stride = size_t(b.res_limbs[0]) + b.res_limbs[1];
        std::set<V> found, sieved;
        for (size_t i = 0; i < b.candidates.size(); i++) {
          sieved.insert(b.candidates[i].pos);
          Rel r;
          if (verify(f, vt.t, vt.audit_hits, i, chars, o, b.candidates[i],
                     b.residuals.data() + i * res_stride, r, b, true))
            found.insert(b.candidates[i].pos);
        }
        auto ex = exact_relations(f, vt.t, qq, trial_primes, o);
        U both = 0, sieve_miss = 0, cof_miss = 0;
        for (V pos : ex) {
          if (found.count(pos))
            both++;
          else if (sieved.count(pos))
            cof_miss++;
          else
            sieve_miss++;
        }
        audit_exact += ex.size();
        audit_gpu += found.size();
        audit_both += both;
        audit_sieve_miss += sieve_miss;
        audit_cofactor_miss += cof_miss;
        std::cerr << log_stamp() << "exact_audit tile=" << k << " exact=" << ex.size()
                  << " backend=" << found.size() << " both=" << both
                  << " missed_by_sieve=" << sieve_miss << " missed_by_cofactor=" << cof_miss
                  << " backend_only=" << found.size() - both << "\n";
        if (found.size() != both)
          throw std::logic_error("backend reported a relation outside the exact reference set");
      }
      j.commit(k, first);
      double csec =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - commit_start).count();
      commit_seconds += csec;
      host_seconds += vt.host + csec;
      stage_telemetry.record_store_service_ms(csec * 1000.0);
      if (log_every) {
        if (!progress.count) progress.first = k;
        ++progress.count;
        progress.last = k;
        progress.q = qq;
        progress.root = root;
        progress.limbs = vt.l.spec.limbs;
        progress.points += vt.b.points;
        progress.candidates += vt.filtered;
        progress.rejected += vt.b.rejected;
        progress.gpu_sides += vt.gpu_sides;
        progress.gpu_rejects += vt.gpu_rejects;
        progress.cpu_sides += vt.filtered * 2 - vt.gpu_sides;
        progress.verified += added;
        progress.backend += vt.backend;
        progress.host += vt.host + csec;
        if (progress.count >= log_every) emit_progress();
      }
      if (!sieve_only && la_every && (k + 1) % la_every == 0 &&
          rs.size() >= std::max<size_t>(30, la_next)) {
        la_next = nb > 120 ? rs.size() + rs.size() / 10 : 0;
        if (solve()) {
          solved = true;
          stop = true;
        }
      }
    };

    auto estimate_work_host_bytes = [](const Work& wk) -> U {
      U bytes = sizeof(Work);
      bytes += wk.b.candidates.size() * sizeof(Candidate);
      bytes += wk.b.residuals.size() * sizeof(V);
      bytes += wk.b.factor_status.size() * sizeof(V);
      bytes += wk.b.factors.size() * sizeof(U) + wk.b.factors32.size() * sizeof(V);
      bytes += (wk.b.hit_offsets[0].size() + wk.b.hit_offsets[1].size()) * sizeof(U);
      bytes += (wk.b.hit_primes[0].size() + wk.b.hit_primes[1].size()) * sizeof(V);
      return bytes;
    };

    auto estimate_verified_tile_bytes = [](const VerifiedTile& vt) -> U {
      U bytes = sizeof(VerifiedTile) + vt.accepted.size() * (sizeof(Rel) + 128ULL);
      bytes += vt.b.candidates.size() * sizeof(Candidate);
      bytes += vt.b.residuals.size() * sizeof(V);
      bytes += vt.b.factor_status.size() * sizeof(V);
      bytes += vt.b.factors.size() * sizeof(U) + vt.b.factors32.size() * sizeof(V);
      bytes += (vt.b.hit_offsets[0].size() + vt.b.hit_offsets[1].size()) * sizeof(U);
      bytes += (vt.b.hit_primes[0].size() + vt.b.hit_primes[1].size()) * sizeof(V);
      return bytes;
    };

    BoundedStageQueue<std::unique_ptr<Work>> verify_queue(stage_queue_cap);
    BoundedStageQueue<StagedVerified> store_queue(stage_queue_cap);
    StageErrorSlot stage_error;
    std::vector<std::thread> verify_threads;
    std::thread store_thread;
    bool staged_shutdown_done = false;

    auto abort_staged_pipeline = [&]() {
      if (!staged_mode || staged_shutdown_done) return;
      staged_shutdown_done = true;
      verify_queue.abort();
      store_queue.abort();
      for (auto& th : verify_threads) {
        if (th.joinable()) th.join();
      }
      if (store_thread.joinable()) store_thread.join();
      host_stage_queue_bytes.store(0, std::memory_order_relaxed);
    };

    struct StagedShutdownGuard {
      std::function<void()> on_exit;
      ~StagedShutdownGuard() {
        if (on_exit) on_exit();
      }
    } staged_guard{abort_staged_pipeline};

    if (staged_mode) {
      store_thread = std::thread([&]() {
        try {
          StagedVerified item;
          while (store_queue.pop(item)) {
            if (solved.load(std::memory_order_relaxed)) {
              sub_host_bytes(item.vt.host_bytes);
              continue;
            }
            gpu_seconds += item.vt.backend;
            verify_seconds += item.vt.verify_sec;
            reorder.push(item.seq, std::move(item.vt));
            reorder.drain_ready([&](U, VerifiedTile&& ready) {
              sub_host_bytes(ready.host_bytes);
              if (!solved.load(std::memory_order_relaxed)) commit_tile(std::move(ready));
            });
          }
        } catch (...) {
          stage_error.capture(std::current_exception());
          stop = true;
          verify_queue.abort();
          store_queue.abort();
        }
      });

      verify_threads.reserve(staged_verify_workers);
      for (size_t wi = 0; wi < staged_verify_workers; ++wi) {
        verify_threads.emplace_back([&]() {
          VerifyPool local_pool;
          try {
            for (;;) {
              std::unique_ptr<Work> first_wk;
              if (!verify_queue.pop(first_wk)) break;
              if (solved.load(std::memory_order_relaxed) || stage_error.has_error()) {
                sub_host_bytes(first_wk->host_bytes);
                continue;
              }
              CandidateBatchWindow<std::unique_ptr<Work>> window(4, 512);
              const size_t first_cands = first_wk->b.candidates.size();
              window.push(first_wk->logical_tile_id, first_cands, std::move(first_wk));
              if (first_cands < 256) {
                while (!window.ready_to_flush() && !solved.load(std::memory_order_relaxed) &&
                       !stage_error.has_error()) {
                  std::unique_ptr<Work> extra_wk;
                  if (!verify_queue.try_pop(extra_wk)) break;
                  if (solved.load(std::memory_order_relaxed) || stage_error.has_error()) {
                    sub_host_bytes(extra_wk->host_bytes);
                    break;
                  }
                  const size_t extra_cands = extra_wk->b.candidates.size();
                  window.push(extra_wk->logical_tile_id, extra_cands, std::move(extra_wk));
                }
              }
              auto batch = window.flush();
              auto verified_batch = verify_work_batch(batch, local_pool, verify_inner_budget);
              for (size_t i = 0; i < batch.size(); ++i) {
                const U old_bytes = batch[i].item->host_bytes;
                auto& sv = verified_batch[i];
                sv.vt.host_bytes = estimate_verified_tile_bytes(sv.vt);
                const U new_bytes = sv.vt.host_bytes;
                stage_telemetry.record_verify_service_ms(sv.vt.host * 1000.0);
                add_host_bytes(new_bytes);
                sub_host_bytes(old_bytes);
                if (solved.load(std::memory_order_relaxed) || stage_error.has_error()) {
                  sub_host_bytes(new_bytes);
                  continue;
                }
                if (!store_queue.push(std::move(sv))) {
                  sub_host_bytes(new_bytes);
                  return;
                }
              }
            }
          } catch (...) {
            stage_error.capture(std::current_exception());
            stop = true;
            verify_queue.abort();
            store_queue.abort();
          }
        });
      }
    }

    auto enqueue_staged_work = [&](std::unique_ptr<Work> wk) {
      if (solved.load(std::memory_order_relaxed) || stage_error.has_error()) return;
      wk->host_bytes = estimate_work_host_bytes(*wk);
      const U bytes = wk->host_bytes;
      add_host_bytes(bytes);
      if (!verify_queue.push(std::move(wk))) {
        sub_host_bytes(bytes);
      }
    };

    auto drain_completed = [&](Work& wk) {
      if (wk.error) std::rethrow_exception(wk.error);
      auto vt = verify_work(wk, verification, verify_inner_budget);
      gpu_seconds += vt.backend;
      verify_seconds += vt.verify_sec;
      stage_telemetry.record_verify_service_ms(vt.host * 1000.0);
      vt.host_bytes = estimate_verified_tile_bytes(vt);
      const U vt_bytes = vt.host_bytes;
      reorder.push(wk.seq, std::move(vt));
      add_host_bytes(vt_bytes);
      reorder.drain_ready([&](U, VerifiedTile&& ready) {
        sub_host_bytes(ready.host_bytes);
        if (!solved.load(std::memory_order_relaxed)) commit_tile(std::move(ready));
      });
    };

    auto wait_one = [&]() -> std::unique_ptr<Work> {
      auto wait = std::chrono::steady_clock::now();
      auto done = completed.pop();
      queue_wait_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - wait).count();
      --active_gpu;
      return done;
    };

#ifndef CPU_ONLY
    auto sync_host_queues = [&]() {
      U wqb = 0;
      {
        std::lock_guard<std::mutex> lock(shard_acct_mu);
        const U written = shards.written_shards();
        const U still_pending = (committed_shards > written) ? (committed_shards - written) : 0ULL;
        while (pending_shard_bytes.size() > still_pending) {
          writer_queue_bytes = (writer_queue_bytes > pending_shard_bytes.front())
                                   ? (writer_queue_bytes - pending_shard_bytes.front())
                                   : 0ULL;
          pending_shard_bytes.pop_front();
        }
        wqb = writer_queue_bytes;
      }
      scheduler.set_host_queue_bytes(host_stage_queue_bytes.load(std::memory_order_relaxed) + wqb);
    };

    auto process_gpu_done = [&](std::unique_ptr<Work> done) {
      if (done->error) {
        if (done->oom_error) {
          auto fb_dec = scheduler.on_oom_fallback(done->k, done->stripes, done->t.h);
          if (fb_dec.can_retry) {
            done->error = nullptr;
            done->oom_error = false;
            done->b = WideBatch{};
            done->stripes = fb_dec.next_stripes;
            ++done->retry_count;
            retry_queue.push_back(std::move(done));
            sync_host_queues();
            return;
          }
        } else {
          scheduler.on_abort(done->k);
        }
        std::rethrow_exception(done->error);
      }
      TileCompletion comp;
      comp.tile_id = done->k;
      comp.points = done->b.points ? done->b.points : U(done->t.w) * U(done->t.h);
      comp.filtered_candidates = done->b.filtered_candidates;
      comp.kept_candidates = done->b.candidates.size();
      comp.hit_primes_total = done->b.hit_primes[0].size() + done->b.hit_primes[1].size();
      comp.limbs0 = done->b.res_limbs[0];
      comp.limbs1 = done->b.res_limbs[1];
      comp.factor_stride = done->b.factor_stride;
      comp.factors_are_32 = done->b.factors_are_32;
      comp.stripes_used = done->stripes;
      {
        auto snap = gpu_memory_snapshot();
        comp.observed_reserved_peak = snap.reserved_peak;
        comp.observed_bucket_peak = snap.bucket_peak;
        comp.observed_requested_peak = snap.requested_peak;
        comp.observed_cached_free = snap.cached_free;
      }
      scheduler.on_complete(comp);
      stage_telemetry.add_logical_tile(1);
      stage_telemetry.add_physical_chunks(done->stripes);
      stage_telemetry.record_gpu_service_ms(done->backend * 1000.0);
      stage_telemetry.record_gpu_queue_ms(done->gpu_queue_ms);
      if (staged_mode) {
        enqueue_staged_work(std::move(done));
      } else {
        drain_completed(*done);
      }
      sync_host_queues();
    };

    auto submit_gpu_work = [&](std::unique_ptr<Work> wk, V min_stripes) {
      AdmissionDecision dec;
      for (;;) {
        if (stage_error.has_error() || solved.load(std::memory_order_relaxed)) return;
        sync_host_queues();
        if (scheduler.can_admit(wk->mem_req, &dec, min_stripes)) break;
        scheduler.record_wait(dec);
        if (active_gpu > 0) {
          auto done = wait_one();
          process_gpu_done(std::move(done));
          if (solved.load(std::memory_order_relaxed) || stage_error.has_error()) return;
        } else if (dec.host_backpressure && staged_mode &&
                   host_stage_queue_bytes.load(std::memory_order_relaxed) > 0) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        } else if (dec.host_backpressure) {
          U wqb = 0;
          {
            std::lock_guard<std::mutex> lock(shard_acct_mu);
            wqb = writer_queue_bytes;
          }
          if (wqb > 0) {
            shards.flush();
            sync_host_queues();
          } else {
            break;
          }
        } else {
          break;
        }
      }
      wk->stripes = dec.stripes;
      wk->submitted_at = std::chrono::steady_clock::now();
      scheduler.admit(wk->k, dec, wk->mem_req);
      if (dec.stripes > 1) ++proactive_splits;
      Work* p = wk.get();
      wk.release();
      const V stripes = p->stripes;
      const bool keep_rejected = o.audit || exact_audit;
      ++active_gpu;
      dispatch_pool->submit(
          [p, stripes, staged_mode, &fb, o, entry_identity, reuse_entries, keep_rejected,
           &completed, &next_physical_chunk_id] {
            std::unique_ptr<Work> owned(p);
            try {
              auto s = std::chrono::steady_clock::now();
              owned->gpu_queue_ms =
                  std::chrono::duration<double, std::milli>(s - owned->submitted_at).count();
              if (staged_mode) {
                auto chunks = plan_physical_chunks(owned->logical_tile_id, owned->t, stripes,
                                                   next_physical_chunk_id);
                if (chunks.size() == 1) {
                  owned->b = gpu_wide_batch(chunks[0].tile_slice, {&fb[0], &fb[1]}, owned->extra, o,
                                            owned->l.spec, owned->l.co, owned->l.sg, owned->l.bound,
                                            entry_identity, reuse_entries, keep_rejected);
                } else {
                  ChunkAggregator agg;
                  std::optional<AssembledLogicalTile> assembled;
                  for (const auto& chunk : chunks) {
                    auto cs = std::chrono::steady_clock::now();
                    auto sub = gpu_wide_batch(chunk.tile_slice, {&fb[0], &fb[1]}, owned->extra, o,
                                              owned->l.spec, owned->l.co, owned->l.sg,
                                              owned->l.bound, entry_identity, reuse_entries,
                                              keep_rejected);
                    const double chunk_ms = std::chrono::duration<double, std::milli>(
                                                std::chrono::steady_clock::now() - cs)
                                                .count();
                    assembled =
                        agg.add_chunk(CompletedPhysicalChunk{chunk, std::move(sub), chunk_ms});
                  }
                  if (!assembled) throw std::logic_error("incomplete physical chunk assembly");
                  owned->b = std::move(assembled->batch);
                }
              } else if (stripes <= 1) {
                owned->b = gpu_wide_batch(owned->t, {&fb[0], &fb[1]}, owned->extra, o,
                                          owned->l.spec, owned->l.co, owned->l.sg, owned->l.bound,
                                          entry_identity, reuse_entries, keep_rejected);
              } else {
                auto parts = split_tile_stripes(owned->t, stripes);
                V pos_offset = 0;
                WideBatch merged;
                for (const auto& part : parts) {
                  auto sub = gpu_wide_batch(part, {&fb[0], &fb[1]}, owned->extra, o, owned->l.spec,
                                            owned->l.co, owned->l.sg, owned->l.bound,
                                            entry_identity, reuse_entries, keep_rejected);
                  merge_wide_batch(merged, sub, pos_offset);
                  pos_offset += V(U(part.w) * part.h);
                }
                owned->b = std::move(merged);
              }
              owned->backend =
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
            } catch (const std::exception& ex) {
              owned->oom_error = is_oom_error_message(ex.what());
              owned->error = std::current_exception();
            } catch (...) {
              owned->error = std::current_exception();
            }
            completed.push(std::move(owned));
          });
    };
#endif

    auto job = [&](U qq, U root, U rowidx, const std::vector<Root>& extra) {
      if (stage_error.has_error()) {
        stop = true;
        return;
      }
#ifndef CPU_ONLY
      if (!cpu) {
        while (!retry_queue.empty() && !solved.load(std::memory_order_relaxed) &&
               !stage_error.has_error()) {
          auto retry_wk = std::move(retry_queue.front());
          retry_queue.pop_front();
          const V min_s = retry_wk->stripes;
          submit_gpu_work(std::move(retry_wk), min_s);
        }
        if (stop.load(std::memory_order_relaxed)) return;
      }
#endif
      if (tiles && index >= tiles) {
        stop = true;
        return;
      }
      U k = index++;
      if (k < j.next || shards.done(k)) return;
      if (rowidx > U(INT64_MAX - 1 - h) / h)
        throw std::runtime_error("lattice row index exceeds int64");
      auto wk = std::make_unique<Work>();
      wk->k = k;
      wk->seq = commit_seq++;
      wk->logical_tile_id = k;
      wk->logical_seed = logical_tile_seed(k);
      wk->q = qq;
      wk->root = root;
      wk->t = lattice(qq, root, w, h, I(rowidx * h + 1), f.skew_exp);
      wk->l = layout(f, wk->t, o);
      wk->extra[1] = extra;
      if (host_entries) {
        if (cached_q != qq) {
          cached_entries.clear();
          cached_q = qq;
        }
        auto it = cached_entries.find(root);
        if (it == cached_entries.end())
          it = cached_entries
                   .emplace(root, std::make_shared<const EntrySet>(EntrySet{
                                      entries(fb[0], wk->t), entries(fb[1], wk->t, extra)}))
                   .first;
        wk->es = it->second;
      }
      if (cpu) {
        auto s = std::chrono::steady_clock::now();
        wk->b = cpu_wide(wk->t, *wk->es, o, wk->l);
        wk->backend = std::chrono::duration<double>(std::chrono::steady_clock::now() - s).count();
        stage_telemetry.add_logical_tile(1);
        stage_telemetry.add_physical_chunks(1);
        stage_telemetry.record_gpu_service_ms(wk->backend * 1000.0);
        stage_telemetry.record_gpu_queue_ms(0.0);
        if (staged_mode) {
          (void)plan_physical_chunks(wk->logical_tile_id, wk->t, 1, next_physical_chunk_id);
          enqueue_staged_work(std::move(wk));
        } else {
          drain_completed(*wk);
        }
        return;
      }
#ifndef CPU_ONLY
      wk->mem_req.tile = wk->t;
      wk->mem_req.fb_entries = fb[0].size() + fb[1].size() + wk->extra[1].size();
      wk->mem_req.limbs0 = spec_limbs(wk->l.spec, 0);
      wk->mem_req.limbs1 = spec_limbs(wk->l.spec, 1);
      wk->mem_req.limbs = std::max(wk->mem_req.limbs0, wk->mem_req.limbs1);
      wk->mem_req.all_candidates = o.all;
      wk->mem_req.keep_rejected = o.audit || exact_audit;
      wk->mem_req.shared_entries = reuse_entries;
      wk->mem_req.dispatch_point_limit = dispatch_point_limit;
      submit_gpu_work(std::move(wk), 1);
#endif
    };

    const std::vector<Root> none;
    if (qmin) {
      for (U p = qmin; p <= qmax && !stop; p++)
        if (prime(p)) {
          auto r = roots(f, p);
          std::vector<Root> extra;
          if (p > B && p <= UINT32_MAX) {
            lifts(extra, f, 1, V(p), powerlimit);
            by_modulus(extra);
          }
          for (U rowidx = 0; rowidx < qtiles && !stop; rowidx++)
            for (U root : r) {
              if (stop) break;
              if (deriv(f, root, p)) job(p, root, rowidx, p > B ? extra : none);
            }
        }
    } else {
      if (q && !prime(q)) throw std::runtime_error("q must be prime");
      auto r = q ? roots(f, q) : F{0};
      if (q)
        r.erase(std::remove_if(r.begin(), r.end(), [&](U x) { return !deriv(f, x, q); }),
                r.end());
      if (r.empty()) throw std::runtime_error("q has no unramified root");
      std::vector<Root> extra;
      if (q > B && q <= UINT32_MAX) {
        lifts(extra, f, 1, V(q), powerlimit);
        by_modulus(extra);
      }
      for (U rowidx = 0; !stop; rowidx++) {
        for (U root : r) {
          if (stop) break;
          job(q, root, rowidx, q > B ? extra : none);
        }
        if (rowidx == UINT64_MAX) throw std::runtime_error("row index exhausted");
      }
    }

    std::exception_ptr pending_error;
    while (active_gpu > 0
#ifndef CPU_ONLY
           || (!cpu && !retry_queue.empty() && !solved.load(std::memory_order_relaxed) &&
               !pending_error && !stage_error.has_error())
#endif
    ) {
#ifndef CPU_ONLY
      if (!cpu && !retry_queue.empty() && !solved.load(std::memory_order_relaxed) &&
          !pending_error && !stage_error.has_error()) {
        auto retry_wk = std::move(retry_queue.front());
        retry_queue.pop_front();
        const V min_s = retry_wk->stripes;
        try {
          submit_gpu_work(std::move(retry_wk), min_s);
        } catch (...) {
          pending_error = std::current_exception();
        }
        continue;
      }
#endif
      auto wk = wait_one();
      if (!solved.load(std::memory_order_relaxed) && !pending_error && !stage_error.has_error()) {
        try {
#ifndef CPU_ONLY
          if (!cpu) {
            process_gpu_done(std::move(wk));
          } else {
            drain_completed(*wk);
          }
#else
          drain_completed(*wk);
#endif
        } catch (...) {
          pending_error = std::current_exception();
        }
      }
    }
    if (staged_mode && !staged_shutdown_done) {
      if (pending_error || stage_error.has_error()) {
        abort_staged_pipeline();
      } else {
        staged_shutdown_done = true;
        verify_queue.close();
        for (auto& th : verify_threads) {
          if (th.joinable()) th.join();
        }
        store_queue.close();
        if (store_thread.joinable()) store_thread.join();
        auto vq_stats = verify_queue.residence_stats();
        auto sq_stats = store_queue.residence_stats();
        stage_telemetry.set_queue_metrics(
            verify_queue.peak_depth(), store_queue.peak_depth(),
            verify_queue.blocked_pushes() + store_queue.blocked_pushes(), &vq_stats, &sq_stats);
      }
    }
    if (pending_error) std::rethrow_exception(pending_error);
    stage_error.rethrow_if_set();
    // Drain all async shard writes and propagate any background I/O errors before reporting completion.
    {
      auto flush_start = std::chrono::steady_clock::now();
      shards.flush();
      commit_seconds +=
          std::chrono::duration<double>(std::chrono::steady_clock::now() - flush_start).count();
    }
    if (exact_audit)
      std::cerr << log_stamp() << "exact_audit total exact=" << audit_exact
                << " backend=" << audit_gpu << " both=" << audit_both
                << " missed_by_sieve=" << audit_sieve_miss
                << " missed_by_cofactor=" << audit_cofactor_miss
                << " recall=" << (audit_exact ? double(audit_both) / double(audit_exact) : 1.0)
                << "\n";
    emit_progress();
    std::cerr << log_stamp() << "time backend_seconds=" << gpu_seconds
              << " host_seconds=" << host_seconds
              << " wall_seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << " progress_log_seconds=" << progress_seconds
              << " progress_lines=" << progress_lines << " verify_seconds=" << verify_seconds
              << " commit_seconds=" << commit_seconds
              << " queue_wait_seconds=" << queue_wait_seconds
              << " host_other_seconds="
              << std::max(0.0, host_seconds - verify_seconds - commit_seconds)
              << " async_writer_seconds=" << shards.writer_seconds()
              << " async_writer_queue_peak=" << shards.queue_peak()
              << " out_of_order_completions=" << reorder.out_of_order_count()
              << " reorder_queue_peak=" << reorder.peak_pending()
              << " proactive_splits=" << proactive_splits << "\n";
    {
      auto& pcs = prime_cache_stats();
      auto& dcs = dedup_cache_stats();
      U ph = pcs.hits.load(), pm = pcs.misses.load(), dh = dcs.hits.load(), dm = dcs.misses.load();
      std::cerr << log_stamp() << "verify_cache prime_hits=" << ph << " prime_misses=" << pm
                << " prime_hit_rate=" << (ph + pm ? double(ph) / double(ph + pm) : 0.0)
                << " dedup_hits=" << dh << " dedup_misses=" << dm
                << " dedup_hit_rate=" << (dh + dm ? double(dh) / double(dh + dm) : 0.0) << "\n";
    }
#ifndef CPU_ONLY
    if (!cpu) {
      auto m = gpu_memory_stats();
      std::cerr << log_stamp() << "gpu_memory requested_peak=" << m.requested_peak
                << " reserved_peak=" << m.reserved_peak << " live_bucket_peak=" << m.bucket_peak
                << " allocs=" << m.allocs << " cache_hits=" << m.cache_hits
                << " trims=" << m.trims << " h2d_bytes=" << m.h2d_bytes
                << " d2h_bytes=" << m.d2h_bytes << "\n";
      scheduler.observe_pool_stats(m.reserved_peak, m.bucket_peak, m.requested_peak, m.cached_free);
      std::cerr << log_stamp() << scheduler.format_summary() << "\n";
    }
#endif
    std::cerr << log_stamp() << stage_telemetry.format_summary() << "\n";
    {
      const auto rss = process_rss_bytes();
      std::cerr << log_stamp() << "stage_rss stage=collection current_rss_bytes=" << rss.current_rss
                << " peak_rss_bytes=" << rss.peak_rss << "\n";
    }
    if (sieve_only) {
      std::cerr << log_stamp() << "sieve-only: new relations=" << exported
                << " duplicates_skipped=" << duplicates.load()
                << " dedup=" << (dedup ? "geometric" : "exact")
                << " factorization=not_attempted\n";
      return 0;
    }
    if (!solved) solved = solve();
    std::cerr << log_stamp() << "seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
              << "\n";
    if (solved) return 0;
    std::cerr << log_stamp() << "no nontrivial factor within search budget\n";
    return 1;
  } catch (const std::exception& e) {
    std::cerr << log_stamp() << "error: " << e.what() << '\n';
    return 2;
  }
}
