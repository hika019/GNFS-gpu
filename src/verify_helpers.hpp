#pragma once
#include "core.hpp"
#include <atomic>
#include <boost/multiprecision/cpp_int.hpp>
#include <cstdint>
#include <unordered_map>

namespace gnfs {

// Bounded thread-local cache for geometric dedup lattice bases (Issue #9 / PERF-09)
// plus safe __int128 fixed-width inverse coordinate mapping with Big fallback.
struct LatticeKey {
  U p;
  U rt;
  int skew_exp;
  V w;
  V h;
  bool operator==(const LatticeKey& o) const {
    return p == o.p && rt == o.rt && skew_exp == o.skew_exp && w == o.w && h == o.h;
  }
};

struct LatticeKeyHash {
  size_t operator()(const LatticeKey& k) const {
    auto mix = [](U x) {
      x += 0x9e3779b97f4a7c15ULL;
      x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
      x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
      return x ^ (x >> 31);
    };
    U h1 = mix(k.p ^ mix(k.rt));
    U h2 = mix((U(V(k.skew_exp)) << 32) ^ (U(k.w) << 16) ^ U(k.h));
    return static_cast<size_t>(h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2)));
  }
};

struct DedupCacheStats {
  std::atomic<U> hits{0};
  std::atomic<U> misses{0};
};

inline DedupCacheStats& dedup_cache_stats() {
  static DedupCacheStats s;
  return s;
}

inline DedupCacheStats& prime_cache_stats() {
  static DedupCacheStats s;
  return s;
}

template <class LatticeFn>
inline Tile cached_lattice(U p, U rt, V w, V h, int skew_exp, LatticeFn&& build_lattice,
                           size_t max_entries = 65536) {
  thread_local std::unordered_map<LatticeKey, Tile, LatticeKeyHash> cache;
  LatticeKey key{p, rt, skew_exp, w, h};
  auto it = cache.find(key);
  if (it != cache.end()) {
    dedup_cache_stats().hits.fetch_add(1, std::memory_order_relaxed);
    return it->second;
  }
  dedup_cache_stats().misses.fetch_add(1, std::memory_order_relaxed);
  Tile u = build_lattice(p, rt, w, h, 1, skew_exp);
  if (cache.size() < max_entries) {
    cache.emplace(key, u);
  }
  return u;
}

// Fast exact inverse lattice membership check:
// When all operands satisfy |v| < 2^62, every 2x2 determinant |x*y - z*w| < 2^125 < 2^127,
// so signed __int128 cannot overflow. Extreme coordinates fall back to cpp_int.
inline bool lattice_contains_point(const Tile& u, I a, I b, V w, V h, V qtiles) {
#ifdef __SIZEOF_INT128__
  auto fits62 = [](I x) { return x > -(I(1) << 62) && x < (I(1) << 62); };
  if (fits62(u.a0) && fits62(u.b1) && fits62(u.a1) && fits62(u.b0) &&
      fits62(a) && fits62(b)) {
    using S128 = __int128;
    S128 det = S128(u.a0) * u.b1 - S128(u.a1) * u.b0;
    if (det == 0) return false;
    S128 ni = S128(a) * u.b1 - S128(u.a1) * b;
    S128 nj = S128(u.a0) * b - S128(u.b0) * a;
    if (ni % det != 0 || nj % det != 0) return false;
    S128 i = ni / det, j = nj / det;
    if (j < 0) { i = -i; j = -j; }
    S128 j_hi = S128(qtiles) * h;
    S128 i_lo = -S128(w / 2);
    S128 i_hi = S128(w) - S128(w / 2);
    return j >= 1 && j <= j_hi && i >= i_lo && i < i_hi;
  }
#endif
  using Big = boost::multiprecision::cpp_int;
  Big det = Big(u.a0) * u.b1 - Big(u.a1) * u.b0;
  if (det == 0) return false;
  Big ni = Big(a) * u.b1 - Big(u.a1) * b;
  Big nj = Big(u.a0) * b - Big(u.b0) * a;
  if (ni % det != 0 || nj % det != 0) return false;
  Big i = ni / det, j = nj / det;
  if (j < 0) { i = -i; j = -j; }
  return j >= 1 && j <= Big(qtiles) * h && i >= -I(w / 2) && i < I(w) - I(w / 2);
}

}  // namespace gnfs
