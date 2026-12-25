#pragma once
#include "math_core.hpp"
#include "limbs.hpp"
#include "filter.hpp"
#include "log.hpp"
#include "verify_helpers.hpp"
#include "verify_pool.hpp"
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace gnfs {

// Independently enumerate the congruence rows; selected candidates are in pos order.
using HitLists = std::array<std::vector<std::vector<V>>, 2>;
inline constexpr V cpu_reference_points = 1u << 18;

inline HitLists collect_hits(Tile t, const std::array<std::vector<Entry>, 2>& es,
                             const std::vector<Candidate>& cs) {
  HitLists hits;
  if (cs.empty()) return hits;
  U points = U(t.w) * t.h;
  for (size_t i = 0; i < cs.size(); i++)
    if (cs[i].pos >= points || (i && cs[i - 1].pos >= cs[i].pos))
      throw std::logic_error("invalid candidate rank");
  for (auto& side : hits) side.resize(cs.size());
  std::vector<V> rank(size_t(std::min<U>(points, cpu_reference_points)), UINT32_MAX);
  size_t next = 0;
  for (U begin = 0; begin < points; begin += rank.size()) {
    U end = std::min<U>(points, begin + rank.size());
    std::fill(rank.begin(), rank.end(), UINT32_MAX);
    size_t first = next;
    while (next < cs.size() && cs[next].pos < end) {
      rank[cs[next].pos - begin] = V(next);
      ++next;
    }
    if (first == next) continue;
    for (int side = 0; side < 2; side++)
      for (auto e : es[side])
        for (U y = begin / t.w; y <= (end - 1) / t.w; y++) {
          auto r = row(e, t, V(y));
          U base = y * t.w + r.first;
          if (!r.count) continue;
          U k = base < begin ? (begin - base + r.step - 1) / r.step : 0;
          for (; k < r.count && base + k * r.step < end; k++) {
            V j = rank[size_t(base + k * r.step - begin)];
            if (j != UINT32_MAX) hits[side][j].push_back(e.p);
          }
        }
  }
  return hits;
}

inline WideBatch cpu_wide_chunk(Tile t, const std::array<std::vector<Entry>, 2>& es, Options o,
                                const Layout& l) {
  WideBatch out;
  out.points = U(t.w) * t.h;
  V L0 = spec_limbs(l.spec, 0), L1 = spec_limbs(l.spec, 1), R = L0 + L1, Lm = std::max(L0, L1);
  std::array<std::vector<U>, 2> score{std::vector<U>(out.points), std::vector<U>(out.points)};
  for (int s = 0; s < 2; s++)
    for (auto e : es[s])
      for (V y = 0; y < t.h; y++) {
        auto r = row(e, t, y);
        for (V k = 0; k < r.count; k++) score[s][y * t.w + r.first + k * r.step] += e.weight;
      }
  std::vector<Candidate> cs;
  std::vector<V> norms, n(R), neg(Lm), tmp(Lm);
  U margin0 = side_cofactor_margin(o, 0), margin1 = side_cofactor_margin(o, 1);
  for (V i = 0; i < out.points; i++) {
    auto c = point(t, i);
    if (c.b == 0 || gcd(mag(c.a), mag(c.b)) != 1) continue;
    if (!wnorm(n.data(), neg.data(), tmp.data(), l.co.data(), l.sg.data(), 1, L0, c.a, c.b))
      throw std::logic_error("CPU limb overflow");
    if (wzero(n.data(), L0) || (!o.all && score[0][i] + margin0 < 44 * wfloorbits(n.data(), L0)))
      continue;
    if (!wnorm(n.data() + L0, neg.data(), tmp.data(), l.co.data() + U(2) * L0, l.sg.data() + 2,
               l.spec.degree, L1, c.a, c.b))
      throw std::logic_error("CPU limb overflow");
    if (wzero(n.data() + L0, L1) ||
        (!o.all && U(score[1][i]) + margin1 + (tile_q(t) > UINT32_MAX ? weight(tile_q(t)) : 0) <
                       44 * wfloorbits(n.data() + L0, L1)))
      continue;
    cs.push_back(c);
    norms.insert(norms.end(), n.begin(), n.end());
  }
  auto hits = collect_hits(t, es, cs);
  for (size_t i = 0; i < cs.size(); i++) {
    V* r = norms.data() + i * size_t(R);
    for (V p : hits[0][i])
      while (!wrem(r, p, L0)) wdiv(r, p, L0);
    for (V p : hits[1][i])
      while (!wrem(r + L0, p, L1)) wdiv(r + L0, p, L1);
    if (tile_q(t) > UINT32_MAX)
      while (!wrem64(r + L0, tile_q(t), L1)) wdiv64(r + L0, tile_q(t), L1);
    if (wcmp(r, l.bound.data(), L0) > 0 || wcmp(r + L0, l.bound.data() + L0, L1) > 0) {
      out.rejected++;
      continue;
    }
    out.candidates.push_back(cs[i]);
    out.residuals.insert(out.residuals.end(), r, r + R);
  }
  out.res_limbs = {L0, L1};
  out.filtered_candidates = out.candidates.size();
  return out;
}

// Bound temporary scores, norms and hit lists independently of logical tile size.
// Only the returned candidates/residuals grow with the selected output. Preserve
// original positions, so downstream finite-budget seeds and shard order are unchanged.
inline WideBatch cpu_wide(Tile t, const std::array<std::vector<Entry>, 2>& es, Options o,
                          const Layout& l) {
  WideBatch out;
  out.points = U(t.w) * t.h;
  out.res_limbs = {spec_limbs(l.spec, 0), spec_limbs(l.spec, 1)};
  if (out.points <= cpu_reference_points) return cpu_wide_chunk(t, es, o, l);
  auto visit = [&](auto&& self, Tile part, V offset) -> void {
    if (U(part.w) * part.h > cpu_reference_points) {
      Tile left = part, right = part;
      V delta;
      if (part.h > 1) {
        left.h = part.h / 2;
        right.h -= left.h;
        right.j0 += left.h;
        delta = left.h * part.w;
      } else {
        left.w = part.w / 2;
        right.w -= left.w;
        right.lo += left.w;
        delta = left.w;
      }
      self(self, left, offset);
      self(self, right, offset + delta);
      return;
    }
    auto chunk = cpu_wide_chunk(part, es, o, l);
    out.rejected += chunk.rejected;
    for (auto c : chunk.candidates) {
      c.pos += offset;
      out.candidates.push_back(c);
    }
    out.residuals.insert(out.residuals.end(), chunk.residuals.begin(), chunk.residuals.end());
  };
  visit(visit, t, 0);
  out.filtered_candidates = out.candidates.size();
  return out;
}

// Audit scratch is bounded by points, including CPU scores, norms, hit lists and
// ranks. Compare each reference chunk directly with the GPU CSR; do not expand
// both sides' certificates into tile-sized nested vectors. Entries depend only
// on the lattice basis, so row() also works on translated subtiles.
inline void audit_wide(Tile t, const std::array<std::vector<Entry>, 2>& es, Options o,
                       const Layout& l, const WideBatch& b) {
  V limit = 1u << 18;
  if (auto raw = std::getenv("GNFS_CANDIDATE_CHUNK")) {
    std::string s(raw);
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
      throw std::runtime_error("GNFS_CANDIDATE_CHUNK must be a positive 32-bit integer");
    U n = std::stoull(s);
    if (!n || n > UINT32_MAX)
      throw std::runtime_error("GNFS_CANDIDATE_CHUNK must be a positive 32-bit integer");
    limit = V(std::min<U>(limit, n));
  }
  size_t next = 0;
  U rejected = 0, chunks = 0, peak = 0;
  auto visit = [&](auto&& self, Tile part, V offset) -> void {
    U points = U(part.w) * part.h;
    if (points > limit) {
      Tile left = part, right = part;
      V delta;
      if (part.h > 1) {
        left.h = part.h / 2;
        right.h -= left.h;
        right.j0 += left.h;
        delta = left.h * part.w;
      } else {
        left.w = part.w / 2;
        right.w -= left.w;
        right.lo += left.w;
        delta = left.w;
      }
      self(self, left, offset);
      self(self, right, offset + delta);
      return;
    }
    auto ref = cpu_wide(part, es, o, l);
    rejected += ref.rejected;
    ++chunks;
    peak = std::max(peak, points);
    auto hits = b.has_hits ? collect_hits(part, es, ref.candidates) : HitLists{};
    for (size_t i = 0; i < ref.candidates.size(); i++, next++) {
      if (next >= b.candidates.size())
        throw std::logic_error("wide GPU audit candidate mismatch");
      const auto& a = ref.candidates[i];
      const auto& c = b.candidates[next];
      if (c.pos != a.pos + offset || c.a != a.a || c.b != a.b)
        throw std::logic_error("wide GPU audit position mismatch");
      const V R0 = spec_limbs(l.spec, 0), R1 = spec_limbs(l.spec, 1), L0 = b.res_limbs[0],
              L1 = b.res_limbs[1], R = L0 + L1;
      const V* ref_r = ref.residuals.data() + i * size_t(R0 + R1);
      const V* gpu_r = b.residuals.data() + next * size_t(R);
      auto side_match = [&](const V* rref, V Rs, const V* rgpu, V Ls) {
        if (Ls > Rs || !std::equal(rref, rref + Ls, rgpu)) return false;
        for (V j = Ls; j < Rs; j++)
          if (rref[j]) return false;
        return true;
      };
      if (!side_match(ref_r, R0, gpu_r, L0) || !side_match(ref_r + R0, R1, gpu_r + L0, L1))
        throw std::logic_error("wide GPU audit residual mismatch");
      if (b.has_hits)
        for (int side = 0; side < 2; side++) {
          auto& off = b.hit_offsets[side];
          auto& ps = b.hit_primes[side];
          std::vector<V> actual(ps.begin() + size_t(off[next]),
                                ps.begin() + size_t(off[next + 1]));
          auto& expected = hits[side][i];
          auto distinct = [](std::vector<V>& v) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
          };
          distinct(actual);
          distinct(expected);
          if (actual != expected) throw std::logic_error("GPU/CPU hit certificate mismatch");
        }
    }
  };
  visit(visit, t, 0);
  if (next != b.candidates.size() || rejected != b.rejected)
    throw std::logic_error("wide GPU audit residual mismatch");
  std::cerr << log_stamp() << "audit_reference chunks=" << chunks << " points_peak=" << peak
            << " point_limit=" << limit << "\n";
}

// Verified relation emitted by Verification and consumed by Relation Store / LA.
struct Rel {
  Candidate c;
  std::vector<FactorKey> odd;
  Big rat;
  std::array<std::vector<U>, 2> factors;
};

inline FactorKey key(int side, U p, U r = 0) {
  return FactorKey{p, r, static_cast<uint8_t>(side)};
}

// Cache only successful, exact primality checks. Bound memory per persistent worker.
inline bool certificate_prime(U p) {
  thread_local std::unordered_set<U> primes;
  if (primes.count(p)) {
    prime_cache_stats().hits.fetch_add(1, std::memory_order_relaxed);
    return true;
  }
  prime_cache_stats().misses.fetch_add(1, std::memory_order_relaxed);
  if (!prime(p)) return false;
  if (primes.size() < 65536) primes.insert(p);
  return true;
}

inline void check_hit_layout(const WideBatch& b) {
  for (int side = 0; side < 2; side++) {
    const auto& off = b.hit_offsets[side];
    const auto& ps = b.hit_primes[side];
    if (off.size() != b.candidates.size() + 1 || off.front() != 0 || off.back() != ps.size() ||
        !std::is_sorted(off.begin(), off.end()))
      throw std::logic_error("GPU hit CSR layout mismatch");
  }
}

inline void merge_wide_batch(WideBatch& dst, const WideBatch& src, V pos_offset) {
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

inline bool verify(const Polynomial& f, Tile t, const HitLists& hits, size_t ci,
                   const std::vector<std::pair<V, V>>& chars, Options o, Candidate c,
                   const V* res, Rel& rel, const WideBatch& batch, bool raw = false) {
  if (!batch.factor_status.empty() &&
      (batch.factor_status[2 * ci] == COF_STATUS_ARITH_ERROR ||
       batch.factor_status[2 * ci + 1] == COF_STATUS_ARITH_ERROR))
    throw std::logic_error("GPU cofactor arithmetic error");
  if (!o.audit && !batch.factor_status.empty() &&
      (batch.factor_status[2 * ci] == COF_STATUS_REJECT ||
       batch.factor_status[2 * ci + 1] == COF_STATUS_REJECT))
    return false;
  if (c.b == 0 || gcd(mag(c.a), mag(c.b)) != 1 || c.pos >= U(t.w) * t.h) return false;
  auto expected = point(t, c.pos);
  if (expected.a != c.a || expected.b != c.b)
    throw std::logic_error("candidate coordinate mismatch");
  // (a,b) and (-a,-b) are one relation: normalize to b>0 instead of discarding half the lattice
  if (c.b < 0) {
    if (c.a == INT64_MIN) return false;
    c.a = -c.a;
    c.b = -c.b;
  }
  if (!raw && f.c.back() != 1 &&
      (bgcd(Big(c.b), f.c.back()) != 1 || bgcd(norm(f, c, 1), f.c.back()) != 1))
    return false;
  rel.c = c;
  std::vector<FactorKey> odd;
  odd.reserve(32);
  auto toggle = [&](FactorKey k) { odd.push_back(k); };
  if (!raw && (f.c.back() != 1 || f.g1 != 1)) toggle(key(4, 0));
  for (int s = 0; s < 2; s++) {
    Options so = side_options(o, s);
    Big n = norm(f, c, s);
    if (!s && !raw) rel.rat = n;
    if (!raw && n < 0) toggle(key(2, s));
    n = ab(n);
    if (n == 0) return false;
    std::vector<U> factors;
    auto strip = [&](U p) {
      if (p < 2) throw std::logic_error("invalid hit prime");
      while (n % p == 0) {
        factors.push_back(p);
        n /= p;
      }
    };
    if (batch.has_hits) {
      const auto& off = batch.hit_offsets[s];
      const auto& ps = batch.hit_primes[s];
      for (U j = off[ci]; j < off[ci + 1]; j++) strip(ps[j]);
    } else {
      for (V p : hits[s][ci]) strip(p);
    }
    if (s == 1 && tile_q(t) > UINT32_MAX) strip(tile_q(t));
    V Ls = batch.res_limbs[s];
    const V* rptr = res + (s ? batch.res_limbs[0] : 0);
    if (n != fromlimbs(rptr, Ls)) throw std::logic_error("GPU/CPU residual certificate mismatch");
    if (n > side_bound(o, s)) return false;
    std::vector<U> extra;
    size_t side = ci * 2 + s;
    if (!batch.factor_status.empty() && batch.factor_status[side] == COF_STATUS_REJECT) {
      if (o.audit && split(n, so, U(c.pos) + 31 * s + 1, extra))
        throw std::logic_error("GPU rejected a CPU-splittable cofactor");
      return false;
    }
    if (!batch.factor_status.empty() && batch.factor_status[side] != COF_STATUS_FALLBACK) {
      V count = batch.factor_status[side];
      if (count > batch.factor_stride || count > so.k)
        throw std::logic_error("GPU cofactor count mismatch");
      Big product = 1;
      for (V j = 0; j < count; j++) {
        U p = batch.factor_at(side * batch.factor_stride + j);
        if (p > so.lp || p < 2) throw std::logic_error("invalid GPU cofactor certificate");
        product *= p;
        extra.push_back(p);
      }
      if (product != n) throw std::logic_error("GPU cofactor product mismatch");
    } else {
      if (!split(n, so, U(c.pos) + 31 * s + 1, extra)) return false;
      Big product = 1;
      for (U p : extra) {
        if (p > so.lp || p < 2) return false;
        product *= p;
      }
      if (product != n) return false;
    }
    factors.insert(factors.end(), extra.begin(), extra.end());
    std::sort(factors.begin(), factors.end());
    for (size_t fi = 0; fi < factors.size();) {
      U p = factors[fi];
      size_t fj = fi + 1;
      while (fj < factors.size() && factors[fj] == p) ++fj;
      size_t exp = fj - fi;
      if (!certificate_prime(p)) return false;
      if (!raw) {
        U root = 0;
        if (s) {
          U g = 0, iv = inv(mod(c.b, p), p, g);
          if (g != 1) return false;
          root = mul(mod(c.a, p), iv, p);
          if (eval(f, root, p) || !deriv(f, root, p)) return false;
        }
        if (exp & 1) toggle(key(s, p, root));
      }
      fi = fj;
    }
    if (raw) {
      rel.factors[s] = std::move(factors);
    }
  }
  if (raw) return true;
  for (size_t i = 0; i < chars.size(); i++) {
    auto [p, r] = chars[i];
    U a = sub(mod(c.a, p), mul(r, mod(c.b, p), p), p);
    if (!a) return false;
    if (powmod(a, (p - 1) / 2, p) == p - 1) toggle(key(3, i));
  }
  std::sort(odd.begin(), odd.end());
  {
    size_t out = 0;
    for (size_t i = 0; i < odd.size();) {
      size_t j = i + 1;
      while (j < odd.size() && odd[j] == odd[i]) ++j;
      if ((j - i) & 1) odd[out++] = odd[i];
      i = j;
    }
    odd.resize(out);
  }
  rel.odd = std::move(odd);
  return true;
}

inline Big try_dep(const std::vector<Rel>& rs, const Ids& ids, const Polynomial& f, const Big& N,
                   U budget) {
  {
    std::unordered_set<FactorKey, FactorKeyHash> parity;
    for (size_t i : ids)
      for (const auto& k : rs[i].odd) {
        auto [it, inserted] = parity.insert(k);
        if (!inserted) parity.erase(it);
      }
    if (!parity.empty()) return 0;
  }
  auto h = integral_model(f);
  V d = h.degree();
  P der(d);
  Big y;
  {
    auto rat_mul = [](const Big& a, const Big& b) -> Big { return a * b; };
    CarryProduct<Big, decltype(rat_mul)> rat_prod(rat_mul);
    for (size_t i : ids) rat_prod.push(rs[i].rat);
    Big rat = rat_prod.finish_or([]() { return Big(1); });
    if (rat <= 0) return 0;
    y = iroot(rat, 2);
    if (y * y != rat) return 0;
  }
  P A;
  {
    auto alg_mul = [&](const P& a, const P& b) { return pmul(a, b, h); };
    CarryProduct<P, decltype(alg_mul)> alg_prod(alg_mul);
    for (size_t i : ids) {
      const auto& r = rs[i];
      P p(d);
      p[0] = f.c.back() * r.c.a;
      p[1] = -Big(r.c.b);
      alg_prod.push(std::move(p));
    }
    A = alg_prod.finish_or([d]() { return one(d); });
  }
  for (V i = 1; i <= d; i++) der[i - 1] = Big(i) * h.c[i];
  A = pmul(A, pmul(der, der, h), h);
  P z;
  if (!square_root(A, h, budget, z)) return 0;
  Big X = peval(z, h.m, N), Y = bm(y * peval(der, h.m, N), N);
  if (f.c.back() != 1 || f.g1 != 1) {
    if (ids.size() % 2) return 0;
    Big scale = bm(f.c.back() * binv(f.g1, N), N), r = 1;
    U k = ids.size() / 2;
    while (k) {
      if (k & 1) r = bm(r * scale, N);
      k >>= 1;
      if (k) scale = bm(scale * scale, N);
    }
    Y = bm(Y * r, N);
  }
  if (bm(X * X - Y * Y, N) != 0) throw std::logic_error("square root mismatch");
  Big g = bgcd(X - Y, N);
  if (g > 1 && g < N) return g;
  g = bgcd(X + Y, N);
  return g > 1 && g < N ? g : Big(0);
}

// Independent exact reference for auditing the sieve (--exact-audit). Every tile
// point is classified from its Boost norm by trial division with *all* primes
// <= B (not the factor-base roots or prime-power lifts), the special-q, and a
// cofactor split with an unbounded budget, so a miss here is a true sieve loss.
inline std::vector<V> exact_relations(const Polynomial& f, Tile t, U q,
                                      const std::vector<V>& primes, const Options& o) {
  V n = t.w * t.h;
  size_t words = (size_t(n) + 63) / 64;
  std::vector<U> good(words);
  unsigned T = unsigned(std::min<size_t>(words, std::max(1u, std::thread::hardware_concurrency())));
  // A word belongs to one worker, so independent point decisions need no atomics.
  auto work = [&](unsigned id) {
    for (size_t word = id; word < words; word += T)
      for (U bit = 0; bit < 64 && U(word) * 64 + bit < n; bit++) {
        V i = V(U(word) * 64 + bit);
        auto c = point(t, i);
        if (c.b == 0 || gcd(mag(c.a), mag(c.b)) != 1) continue;
        bool ok = true;
        for (int s = 0; s < 2 && ok; s++) {
          Big x = ab(norm(f, c, s));
          if (x == 0) {
            ok = false;
            break;
          }
          V L = std::max<V>(1, V((bits(x) + 31) / 32));
          auto a = limbs(x, L);
          auto strip = [&](V p) {
            while (wrem(a.data(), p, L) == 0) wdiv(a.data(), p, L);
          };
          for (V p : primes) strip(p);
          if (s == 1 && q > 1) {
            while (!wrem64(a.data(), q, L)) wdiv64(a.data(), q, L);
          }
          Big r = fromlimbs(a.data(), L);
          V count = 0;
          if (r > side_bound(o, s) || !exact_cofactor(r, side_options(o, s), U(i) * 2 + s + 1, count))
            ok = false;
        }
        if (ok) good[word] |= U(1) << bit;
      }
  };
  std::vector<std::thread> pool;
  for (unsigned id = 0; id < T; id++) pool.emplace_back(work, id);
  for (auto& th : pool) th.join();
  std::vector<V> out;
  for (V i = 0; i < n; i++)
    if ((good[i / 64] >> (i % 64)) & 1) out.push_back(i);
  return out;
}

}  // namespace gnfs
