#pragma once
#include "log.hpp"
#include "math_core.hpp"
#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace gnfs {

inline const char* help_text() {
  return "usage: gnfs N [--cpu] [--plan] [--degree d] [--B n] [--lp n] [--k n] [--width n] [--height n] [--tiles n (0=unlimited)] [--relations-target n (new raw reports, 0=unlimited)] [--log-every n (default=10, 0=no progress)] [--gpu-dispatch-profile auto|bounded|throughput] [--pipeline-mode tile|staged] [--stage-queue-cap n (default=8)] [--gpu-memory-budget-mib n] [--host-memory-budget-mib n] [--gpu-inflight n (tiles in flight on the GPU, default=6)] [--q n | --q-min n --q-max n] [--q-tiles n] [--checkpoint file] [--fb-cache dir|off] [--la-every n] [--dependencies n (0=all)] [--poly c0,c1,...,c(d-1),m | --poly-file cado.poly] [--poly-keep n] [--audit] [--all] [--auto-q] [--relation-dir directory (implies --sieve-only)] [--exact-audit] [--write-poly file]\n";
}

inline void help() { std::cerr << log_stamp() << help_text(); }

inline U argnum(const std::string& s) {
  size_t at = 0;
  if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error("expected unsigned integer: " + s);
  U x = std::stoull(s, &at);
  if (at != s.size()) throw std::runtime_error("invalid integer");
  return x;
}

inline V vnum(U x) {
  if (x > UINT32_MAX) throw std::runtime_error("option exceeds 32-bit index/prime representation");
  return V(x);
}

inline std::string poly_description(const Polynomial& f) {
  std::ostringstream desc;
  desc << "degree=" << f.degree() << " m=" << f.m << " Y0=" << f.g0 << " Y1=" << f.g1
       << " skew_log2=" << f.skew_exp << " coefficients=";
  for (const auto& x : f.c) desc << x << ',';
  return desc.str();
}

struct PlanConfig {
  std::string decimal;
  Big N = 0;
  U nb = 0;
  V degree = 3;
  V B = 100;
  V w = 256;
  V h = 32;
  V powerlimit = 4096;
  V qtiles = 1;
  V nchars = 16;
  U q = 0, qmin = 0, qmax = 0;
  Options o;
  U relation_limit = 0;
  U tiles = 12;
  U attempts = 2000;
  U witness = 64;
  U poly_keep = 16;
  U dependencies_limit = 64;
  U la_every = 1;
  U log_every = 10;
  U gpu_inflight = 6;
  U gpu_memory_mib = 0;
  U host_memory_mib = 0;
  bool host_memory_set = false;
  bool settings = false;
  bool exact_audit = false;
  bool cpu = false;
  bool plan = false;
  bool sieve_only = false;
  bool auto_q = false;
  std::string poly;
  std::string polyfile;
  std::string checkpoint;
  std::string relationdir;
  std::string writepoly;
  std::string fb_cache_opt;
  bool fb_cache_set = false;
  std::string gpu_dispatch_profile = "auto";
  std::string pipeline_mode = "tile";
  bool pipeline_mode_set = false;
  U stage_queue_cap = 8;
  bool stage_queue_cap_set = false;

  std::string settings_json() const {
    std::ostringstream out;
    out << "{\"degree\":" << degree << ",\"B\":" << B << ",\"lp\":" << o.lp << ",\"k\":" << o.k
        << ",\"width\":" << w << ",\"height\":" << h << ",\"q\":" << q << ",\"q_min\":" << qmin
        << ",\"q_max\":" << qmax << ",\"lpb0\":" << o.lpb0 << ",\"lpb1\":" << o.lpb1
        << ",\"mfb0\":" << o.mfb0 << ",\"mfb1\":" << o.mfb1 << "}";
    return out.str();
  }

  std::string fingerprint(const std::string& poly_desc) const {
    std::ostringstream fp;
    const bool extended = (o.lpb0 || o.lpb1 || o.mfb0 || o.mfb1);
    fp << (extended ? "GNFS031 " : "GNFS029 ") << N << ' ' << poly_desc << ' ' << B << ' ' << o.lp
       << ' ' << o.k << ' ' << w << ' ' << h << ' ' << powerlimit << ' ' << q << ' ' << qmin << ' '
       << qmax << ' ' << qtiles << ' ' << nchars << ' ' << o.slack << ' ' << o.all << ' ' << o.rho
       << ' ' << o.curves << ' ' << o.ecm_b1 << ' ' << o.ecm_b2;
    if (extended) {
      fp << ' ' << o.lpb0 << ' ' << o.lpb1 << ' ' << o.mfb0 << ' ' << o.mfb1;
    }
    return fp.str();
  }

  U host_memory_budget_bytes() const { return host_memory_mib * (1024ULL * 1024ULL); }

  std::filesystem::path resolve_fb_cache_dir() const {
    auto is_cache_off = [](const std::string& v) {
      std::string lo;
      lo.reserve(v.size());
      for (unsigned char ch : v) lo.push_back(char(std::tolower(ch)));
      return lo.empty() || lo == "0" || lo == "off" || lo == "none";
    };
    if (fb_cache_set) {
      return is_cache_off(fb_cache_opt) ? std::filesystem::path{}
                                        : std::filesystem::path(fb_cache_opt);
    }
    if (const char* env_fb = std::getenv("GNFS_FB_CACHE")) {
      std::string ev(env_fb);
      return is_cache_off(ev) ? std::filesystem::path{} : std::filesystem::path(ev);
    }
    if (!relationdir.empty()) {
      return std::filesystem::path(relationdir) / ".fb-cache";
    }
    return {};
  }
};

inline PlanConfig parse_plan(int argc, const char* const* argv) {
  if (argc < 2) throw std::runtime_error("N must be a positive decimal integer");
  PlanConfig cfg;
  cfg.decimal = argv[1];
  if (cfg.decimal.empty() || cfg.decimal.find_first_not_of("0123456789") != std::string::npos)
    throw std::runtime_error("N must be a positive decimal integer");
  cfg.N = 0;
  for (char c : cfg.decimal) cfg.N = cfg.N * 10 + (c - '0');
  if (cfg.N < 4) throw std::runtime_error("N must be >=4");

  cfg.nb = bits(cfg.N);
  cfg.degree = cfg.nb <= 120    ? 3
               : cfg.nb <= 200  ? 5
               : cfg.nb <= 500  ? 5
               : cfg.nb <= 1000 ? 6
                                : 8;
  // Heuristic starting values, not an NFS parameter optimization or a completion estimate.
  cfg.B = cfg.nb <= 120 ? 100 : cfg.nb <= 200 ? 2000 : cfg.nb <= 500 ? 50000 : 200000;
  cfg.w = cfg.nb <= 120 ? 256 : 1024;
  cfg.h = cfg.nb <= 120 ? 32 : 128;
  cfg.powerlimit = 4096;
  cfg.qtiles = 1;
  cfg.nchars = 16;
  cfg.q = 0;
  cfg.qmin = 0;
  cfg.qmax = 0;
  cfg.o.batch = 4096;
  cfg.o.lp = cfg.nb <= 120 ? 1000 : V(U(cfg.B) * 20);

  // Above 200 bits: lim/lpb/I/qmin follow the CADO-NFS parameter files by decimal size
  // (lim0, lpb0, I = log2 sieve width, qmin), except the measured c130 q start.
  // These need a good polynomial (--poly-file).
  V table_qmin = 0;
  if (cfg.nb > 200) {
    struct Row {
      size_t digits;
      V lim, lpb, I, qmin;
    };
    static const Row rows[] = {
        {70, 300000, 20, 11, 30000},       {80, 300000, 21, 11, 70000},
        {90, 400000, 23, 11, 200000},      {100, 650000, 25, 11, 180000},
        {110, 1300000, 26, 12, 240000},    {120, 2500000, 27, 12, 600000},
        {130, 6000000, 28, 13, 1000000},     {140, 11000000, 30, 13, 2400000},
        {150, 28000000, 31, 14, 3000000},  {SIZE_MAX, 38000000, 31, 14, 10000000}};
    size_t digits = cfg.decimal.size();
    for (const auto& r : rows) {
      if (digits <= r.digits) {
        cfg.B = r.lim;
        cfg.o.lp = r.lpb >= 32 ? UINT32_MAX : V(1u << r.lpb);
        cfg.w = V(1) << r.I;
        cfg.h = V(1) << (r.I - 1);
        table_qmin = r.qmin;
        break;
      }
    }
  }
  if (cfg.decimal.size() > 150) {
    cfg.o.lp = U(1) << 39;
    cfg.o.k = 4;
    cfg.o.lpb0 = 38;
    cfg.o.lpb1 = 39;
    cfg.o.curves = 8;
    cfg.o.ecm_b1 = 2000;
  }
  cfg.tiles = cfg.nb <= 120 ? 12 : 100;

  bool rho_set = false, lp_set = false, lpb0_set = false, lpb1_set = false, power_set = false,
       la_set = false, B_set = false, q_set = false;

  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--cpu")
      cfg.cpu = true;
    else if (a == "--all")
      cfg.o.all = true;
    else if (a == "--audit")
      cfg.o.audit = true;
    else if (a == "--exact-audit")
      cfg.exact_audit = true;
    else if (a == "--plan")
      cfg.plan = true;
    else if (a == "--settings")
      cfg.settings = true;
    else if (a == "--sieve-only")
      cfg.sieve_only = true;
    else if (a == "--auto-q")
      cfg.auto_q = true;
    else {
      if (++i == argc) throw std::runtime_error("missing option value: " + a);
      std::string value = argv[i];
      if (a == "--gpu-dispatch-profile") {
        if (value != "auto" && value != "bounded" && value != "throughput")
          throw std::runtime_error("--gpu-dispatch-profile must be auto, bounded or throughput");
        cfg.gpu_dispatch_profile = value;
        continue;
      }
      if (a == "--pipeline-mode") {
        if (value != "tile" && value != "staged")
          throw std::runtime_error("--pipeline-mode must be tile or staged");
        cfg.pipeline_mode = value;
        cfg.pipeline_mode_set = true;
        continue;
      }
      if (a == "--poly") {
        cfg.poly = value;
        continue;
      }
      if (a == "--poly-file") {
        cfg.polyfile = value;
        continue;
      }
      if (a == "--relation-dir") {
        cfg.relationdir = value;
        continue;
      }
      if (a == "--write-poly") {
        cfg.writepoly = value;
        continue;
      }
      if (a == "--checkpoint") {
        cfg.checkpoint = value;
        continue;
      }
      if (a == "--fb-cache") {
        cfg.fb_cache_opt = value;
        cfg.fb_cache_set = true;
        continue;
      }
      U x = argnum(value);
      if (a == "--tiles")
        cfg.tiles = x;
      else if (a == "--relations-target")
        cfg.relation_limit = x;
      else if (a == "--log-every")
        cfg.log_every = x;
      else if (a == "--lp") {
        cfg.o.lp = x;
        lp_set = true;
      } else if (a == "--q") {
        cfg.q = x;
        q_set = true;
      } else if (a == "--q-min") {
        cfg.qmin = x;
        q_set = true;
      } else if (a == "--q-max") {
        cfg.qmax = x;
        q_set = true;
      } else if (a == "--gpu-memory-budget-mib") {
        if (!x || x > UINT64_MAX / (1024 * 1024))
          throw std::runtime_error("--gpu-memory-budget-mib is out of range");
        cfg.gpu_memory_mib = x;
      } else if (a == "--host-memory-budget-mib") {
        if (x > UINT64_MAX / (1024ULL * 1024ULL))
          throw std::runtime_error("--host-memory-budget-mib is out of range");
        cfg.host_memory_mib = x;
        cfg.host_memory_set = true;
      } else if (a == "--gpu-inflight") {
        if (!x) throw std::runtime_error("--gpu-inflight must be positive");
        cfg.gpu_inflight = x;
      } else if (a == "--stage-queue-cap") {
        if (!x || x > 65536)
          throw std::runtime_error("--stage-queue-cap must be in 1..65536");
        cfg.stage_queue_cap = x;
        cfg.stage_queue_cap_set = true;
      } else if (a == "--poly-attempts")
        cfg.attempts = x;
      else if (a == "--poly-primes")
        cfg.witness = x;
      else if (a == "--poly-keep")
        cfg.poly_keep = x;
      else if (a == "--dependencies")
        cfg.dependencies_limit = x;
      else if (a == "--la-every") {
        cfg.la_every = x;
        la_set = true;
      } else {
        V v = vnum(x);
        if (a == "--degree")
          cfg.degree = v;
        else if (a == "--B") {
          cfg.B = v;
          B_set = true;
        } else if (a == "--power") {
          cfg.powerlimit = v;
          power_set = true;
        } else if (a == "--k")
          cfg.o.k = v;
        else if (a == "--lpb0") {
          cfg.o.lpb0 = v;
          lpb0_set = true;
        } else if (a == "--lpb1") {
          cfg.o.lpb1 = v;
          lpb1_set = true;
        } else if (a == "--mfb0")
          cfg.o.mfb0 = v;
        else if (a == "--mfb1")
          cfg.o.mfb1 = v;
        else if (a == "--width")
          cfg.w = v;
        else if (a == "--height")
          cfg.h = v;
        else if (a == "--q-tiles")
          cfg.qtiles = v;
        else if (a == "--chars")
          cfg.nchars = v;
        else if (a == "--small")
          cfg.o.small = v;
        else if (a == "--batch")
          cfg.o.batch = v;
        else if (a == "--slack")
          cfg.o.slack = v;
        else if (a == "--rho") {
          cfg.o.rho = v;
          rho_set = true;
        } else if (a == "--curves")
          cfg.o.curves = v;
        else if (a == "--ecm-b1")
          cfg.o.ecm_b1 = v;
        else if (a == "--ecm-b2")
          cfg.o.ecm_b2 = v;
        else
          throw std::runtime_error("unknown option: " + a);
      }
    }
  }

  if (!cfg.host_memory_set) {
    if (const char* env_host = std::getenv("GNFS_HOST_MEMORY_BUDGET_MIB")) {
      std::string ev(env_host);
      if (!ev.empty()) {
        U x = argnum(ev);
        if (x > UINT64_MAX / (1024ULL * 1024ULL))
          throw std::runtime_error("GNFS_HOST_MEMORY_BUDGET_MIB is out of range");
        cfg.host_memory_mib = x;
        cfg.host_memory_set = true;
      }
    }
  }
  if (!cfg.pipeline_mode_set) {
    if (const char* env_mode = std::getenv("GNFS_PIPELINE_MODE")) {
      std::string ev(env_mode);
      if (!ev.empty()) {
        if (ev != "tile" && ev != "staged")
          throw std::runtime_error("GNFS_PIPELINE_MODE must be tile or staged");
        cfg.pipeline_mode = ev;
        cfg.pipeline_mode_set = true;
      }
    }
  }
  if (!cfg.stage_queue_cap_set) {
    if (const char* env_cap = std::getenv("GNFS_STAGE_QUEUE_CAP")) {
      std::string ev(env_cap);
      if (!ev.empty()) {
        U x = argnum(ev);
        if (!x || x > 65536)
          throw std::runtime_error("GNFS_STAGE_QUEUE_CAP must be in 1..65536");
        cfg.stage_queue_cap = x;
        cfg.stage_queue_cap_set = true;
      }
    }
  }

  if (cfg.q > INT64_MAX || cfg.qmin > INT64_MAX || cfg.qmax > INT64_MAX)
    throw std::runtime_error("special-q must be <= INT64_MAX (64-bit lattice coordinates)");
  if (cfg.o.lpb0 > 63 || cfg.o.lpb1 > 63 || cfg.o.mfb0 > 128 || cfg.o.mfb1 > 128)
    throw std::runtime_error("lpb must be <=63 and mfb <=128");
  if (lp_set) {
    if (!lpb0_set) cfg.o.lpb0 = 0;
    if (!lpb1_set) cfg.o.lpb1 = 0;
  }
  if (cfg.o.lpb0 && cfg.o.lpb1) {
    cfg.o.lp = U(1) << std::max(cfg.o.lpb0, cfg.o.lpb1);
  } else {
    if (cfg.o.lpb0) cfg.o.lp = std::max(cfg.o.lp, U(1) << cfg.o.lpb0);
    if (cfg.o.lpb1) cfg.o.lp = std::max(cfg.o.lp, U(1) << cfg.o.lpb1);
  }
  if (!lp_set) cfg.o.lp = std::max<U>(cfg.o.lp, cfg.B);
  if (!rho_set)
    cfg.o.rho = V(std::min(double(1 << 24), std::max(1000.0, 8 * std::sqrt(double(cfg.o.lp)))));
  if (cfg.auto_q || (!q_set && !B_set && cfg.nb > 120)) {
    if (q_set) throw std::runtime_error("--auto-q conflicts with explicit q settings");
    cfg.qmin = table_qmin && !B_set ? table_qmin : std::max<V>(2, cfg.B / 2);
    cfg.qmax = std::min<U>(cfg.o.lp, INT64_MAX);
  }
  if (!cfg.relationdir.empty()) cfg.sieve_only = true;
  if (cfg.sieve_only && cfg.relationdir.empty())
    throw std::runtime_error(
        "--sieve-only needs --relation-dir <directory> (where relation files are written)");
  if (cfg.relation_limit && !cfg.sieve_only)
    throw std::runtime_error("--relations-target requires --sieve-only or --relation-dir");
  if (cfg.sieve_only && !cfg.checkpoint.empty())
    throw std::runtime_error("--sieve-only uses --relation-dir for resume; remove --checkpoint");
  if (!power_set) cfg.powerlimit = std::max(cfg.powerlimit, cfg.B);
  if (!la_set && cfg.nb > 120) cfg.la_every = 16;

  if (cfg.B < 2 || cfg.o.k > MAXF || side_options(cfg.o, 0).lp < cfg.B ||
      side_options(cfg.o, 1).lp < cfg.B || cfg.o.lp < cfg.B || !cfg.w || !cfg.h ||
      U(cfg.w) * cfg.h >= U(INT_MAX) / 2 || !cfg.o.batch || !cfg.qtiles || !cfg.attempts ||
      !cfg.witness || (cfg.q && (cfg.qmin || cfg.qmax)) ||
      ((cfg.qmin || cfg.qmax) && (!cfg.qmin || cfg.qmin > cfg.qmax)) || cfg.degree < 3 ||
      !cfg.poly_keep || (!cfg.poly.empty() && !cfg.polyfile.empty()))
    throw std::runtime_error(
        "invalid settings; degree >=3, tile points < INT_MAX/2 (scan representation), lp>=B, valid q range required");
  if (cofactor_bound(cfg.o) > ((Big(1) << 128) - 1))
    throw std::runtime_error("cofactor capacity is 128 bits; set --mfb0/--mfb1 <=128");
  return cfg;
}

}  // namespace gnfs
