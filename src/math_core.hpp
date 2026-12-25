#pragma once
#include "cofactor128.hpp"
#include "core.hpp"
#include "fb_cache.hpp"
#include "log.hpp"
#include "wide.hpp"
#include <algorithm>
#include <array>
#include <boost/multiprecision/cpp_int.hpp>
#include <boost/multiprecision/miller_rabin.hpp>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gnfs {

using Big = boost::multiprecision::cpp_int;
using P = std::vector<Big>;
using F = std::vector<U>;
using Root = FBRoot;  // {p, prime-power modulus, root, projective}

inline Big ab(Big x) { return x < 0 ? -x : x; }
inline Big bm(Big x, const Big& n) {
  x %= n;
  if (x < 0) x += n;
  return x;
}
inline Big bgcd(Big a, Big b) {
  a = ab(a);
  b = ab(b);
  while (b != 0) {
    Big t = a % b;
    a = b;
    b = t;
  }
  return a;
}
inline U bits(const Big& x) {
  return x == 0 ? 0 : U(boost::multiprecision::msb(ab(x))) + 1;
}
inline Big power(Big a, U e) {
  Big r = 1;
  while (e) {
    if (e & 1) r *= a;
    e >>= 1;
    if (e) a *= a;
  }
  return r;
}
inline Big iroot(const Big& n, V d) {
  if (n <= 1) return n;
  if (d == 2) return boost::multiprecision::sqrt(n);
  Big x = Big(1) << ((bits(n) + d - 1) / d);
  for (;;) {
    Big y = ((d - 1) * x + n / power(x, d - 1)) / d;
    if (y >= x) return x;
    x = std::move(y);
  }
}

struct Polynomial {
  P c;
  Big m, g0 = 0, g1 = 1;
  int skew_exp = 0;
  V degree() const { return V(c.size() - 1); }
};

inline Big binv(Big a, const Big& n) {
  a = bm(a, n);
  Big r = n, t = a, x = 0, y = 1;
  while (t != 0) {
    Big q = r / t, z = r % t;
    r = t;
    t = z;
    z = x - q * y;
    x = y;
    y = z;
  }
  if (r != 1) throw std::runtime_error("noninvertible polynomial coefficient modulo N");
  return bm(x, n);
}

// beta = c_d * alpha. H(beta)=c_d^(d-1) f(beta/c_d) is monic integral.
inline Polynomial integral_model(const Polynomial& f) {
  Polynomial h = f;
  Big c = f.c.back();
  h.m = f.m * c;
  h.c.back() = 1;
  Big scale = 1;
  for (size_t i = f.degree(); i--;) {
    h.c[i] *= scale;
    scale *= c;
  }
  return h;
}

inline U modb(const Big& a, U p) { return bm(a, Big(p)).convert_to<U>(); }
inline U eval(const Polynomial& f, U r, U p) {
  U x = 0;
  for (size_t i = f.c.size(); i--;) x = add(mul(x, r, p), modb(f.c[i], p), p);
  return x;
}
inline U deriv(const Polynomial& f, U r, U p) {
  U x = 0;
  for (size_t i = f.c.size(); i-- > 1;)
    x = add(mul(x, r, p), mul(i % p, modb(f.c[i], p), p), p);
  return x;
}

inline void trim(F& a) {
  while (!a.empty() && !a.back()) a.pop_back();
}
inline F fsub(F a, const F& b, U p) {
  a.resize(std::max(a.size(), b.size()));
  for (size_t i = 0; i < b.size(); i++) a[i] = sub(a[i], b[i], p);
  trim(a);
  return a;
}
inline F frem(F a, const F& b, U p) {
  if (b.empty()) throw std::logic_error("zero polynomial divisor");
  U g = 0, iv = inv(b.back(), p, g);
  if (g != 1) throw std::logic_error("nonfield modulus");
  trim(a);
  while (a.size() >= b.size()) {
    size_t k = a.size() - b.size();
    U x = mul(a.back(), iv, p);
    for (size_t j = 0; j < b.size(); j++) a[k + j] = sub(a[k + j], mul(x, b[j], p), p);
    trim(a);
  }
  return a;
}
inline F fquot(F a, const F& b, U p) {
  F q(a.size() - b.size() + 1);
  U g = 0, iv = inv(b.back(), p, g);
  while (a.size() >= b.size()) {
    size_t k = a.size() - b.size();
    U x = mul(a.back(), iv, p);
    q[k] = x;
    for (size_t j = 0; j < b.size(); j++) a[k + j] = sub(a[k + j], mul(x, b[j], p), p);
    trim(a);
  }
  if (!a.empty()) throw std::logic_error("nonexact polynomial quotient");
  trim(q);
  return q;
}
inline F fgcd(F a, F b, U p) {
  while (!b.empty()) {
    F c = frem(a, b, p);
    a = std::move(b);
    b = std::move(c);
  }
  if (!a.empty()) {
    U g = 0, iv = inv(a.back(), p, g);
    for (auto& x : a) x = mul(x, iv, p);
  }
  return a;
}
inline F fmul(const F& a, const F& b, const F& f, U p) {
  if (a.empty() || b.empty()) return {};
  F c(a.size() + b.size() - 1);
  for (size_t i = 0; i < a.size(); i++)
    for (size_t j = 0; j < b.size(); j++) c[i + j] = add(c[i + j], mul(a[i], b[j], p), p);
  return frem(c, f, p);
}
inline F fpow(F a, U e, const F& f, U p) {
  F r{1};
  a = frem(a, f, p);
  while (e) {
    if (e & 1) r = fmul(r, a, f, p);
    e >>= 1;
    if (e) a = fmul(a, a, f, p);
  }
  return r;
}
inline F reduced(const Polynomial& f, U p) {
  F a;
  for (auto& x : f.c) a.push_back(modb(x, p));
  return a;
}
inline bool inert(const Polynomial& f, V p) {
  if (modb(f.c.back(), p) == 0) return false;
  F a = reduced(f, p), x{0, 1}, h = x;
  V d = f.degree();
  for (V i = 1; i <= d; i++) {
    h = fpow(h, p, a, p);
    if (i <= d / 2 && fgcd(a, fsub(h, x, p), p).size() > 1) return false;
  }
  return h == x;
}
inline void split_roots(F a, U p, F& out, std::mt19937_64& rng) {
  if (a.size() < 2) return;
  if (a.size() == 2) {
    U g = 0, iv = inv(a[1], p, g);
    out.push_back(mul(sub(0, a[0], p), iv, p));
    return;
  }
  for (;;) {
    F z(a.size() - 1);
    for (auto& v : z) v = rng() % p;
    F h = fgcd(a, fsub(fpow(z, (p - 1) / 2, a, p), F{1}, p), p);
    if (h.size() > 1 && h.size() < a.size()) {
      split_roots(h, p, out, rng);
      split_roots(fquot(a, h, p), p, out, rng);
      return;
    }
  }
}
inline F roots(const Polynomial& f, U p) {
  F out;
  if (p < 64) {
    for (U r = 0; r < p; r++)
      if (!eval(f, r, p)) out.push_back(r);
  } else {
    F a = reduced(f, p), x{0, 1};
    trim(a);
    if (a.size() < 2) return out;
    F h = fgcd(a, fsub(fpow(x, p, a, p), x, p), p);
    std::mt19937_64 rng(p);
    split_roots(h, p, out, rng);
  }
  std::sort(out.begin(), out.end());
  return out;
}
inline bool witness_ok(const Polynomial& f, U budget) {
  auto h = integral_model(f);
  U tried = 0;
  for (U p = 3; p <= UINT32_MAX && tried < budget; p += 2)
    if (prime(p)) {
      ++tried;
      if (inert(h, V(p))) return true;
    }
  return false;
}
inline double log2abs(const Big& x) {
  if (x == 0) return -1e100;
  Big a = ab(x);
  U b = bits(a);
  U shift = b > 53 ? b - 53 : 0;
  return std::log2((a >> shift).convert_to<double>()) + double(shift);
}

// Size + truncated affine root-property estimate. This is not Murphy E.
inline double poly_quality(Polynomial& f) {
  double best = 1e100;
  int best_exp = 0;
  const double d = f.degree();
  // Convex piecewise linear size estimate over fixed-area skewed rectangles.
  std::vector<double> coeff;
  for (auto& x : f.c) coeff.push_back(log2abs(x));
  double l0 = log2abs(f.g0), l1 = log2abs(f.g1);
  auto score = [&](int e) {
    double a = -1e100;
    for (size_t i = 0; i < coeff.size(); i++) a = std::max(a, coeff[i] + (double(i) - d / 2) * e);
    return a + std::max(l0 - e / 2.0, l1 + e / 2.0);
  };
  int lo = -int(std::min<U>(bits(ab(f.g0)) + bits(ab(f.g1)) + bits(ab(f.c.back())) + 64, 1000000));
  int hi = -lo;
  for (auto& x : f.c) {
    int t = int(std::min<U>(bits(x) + 64, 1000000));
    lo = std::min(lo, -t);
    hi = std::max(hi, t);
  }
  while (lo < hi) {
    int m = lo + (hi - lo) / 2;
    if (score(m) <= score(m + 1))
      hi = m;
    else
      lo = m + 1;
  }
  best_exp = lo;
  best = score(lo);
  f.skew_exp = best_exp;
  for (V p = 2; p <= 97; p++)
    if (prime(p) && modb(f.c.back(), p)) {
      double r = double(roots(f, p).size());
      best += (1.0 / (p - 1) - r * p / (double(p) * p - 1)) * std::log2(double(p));
    }
  return best;
}

inline Polynomial choose(const Big& N, V d, U attempts, U witness_budget, U keep) {
  Big m = iroot(N, d);
  Polynomial best;
  double score = 1e100;
  U accepted = 0;
  bool large = bits(N) > 120;
  for (U i = 0; i < attempts && m >= 2; i++, --m) {
    Big x = N;
    Polynomial f;
    f.m = m;
    f.g0 = -m;
    for (V j = 0; j < d; j++) {
      Big c = x % m;
      x /= m;
      if (large && c > m / 2) {
        c -= m;
        ++x;
      }
      f.c.push_back(c);
    }
    if (x <= 0 || (!large && x != 1) || f.c[0] == 0) continue;
    f.c.push_back(x);
    if (!witness_ok(f, witness_budget)) continue;
    if (!large) return f;
    double q = poly_quality(f);
    if (q < score) {
      score = q;
      best = f;
    }
    if (++accepted >= keep) break;
  }
  if (accepted) {
    std::cerr << log_stamp() << "polyselect candidates=" << accepted
              << " size_alpha_score=" << score << " skew_log2=" << best.skew_exp << "\n";
    return best;
  }
  throw std::runtime_error(
      "polynomial selection budget exhausted; change --degree/--poly-attempts/--poly-primes or import a polynomial");
}

// Read the classic CADO polynomial interchange format, with arbitrary precision coefficients.
inline Polynomial read_polyfile(const std::string& path, const Big& N, U witness, bool raw) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open polynomial file");
  std::map<size_t, Big> c;
  Polynomial f;
  bool y0 = false, y1 = false, skew = false;
  std::string line;
  while (std::getline(in, line)) {
    auto comment = line.find('#');
    if (comment != std::string::npos) line.resize(comment);
    auto at = line.find(':');
    if (at == std::string::npos) continue;
    auto key = line.substr(0, at);
    key.erase(std::remove_if(key.begin(), key.end(),
                             [](unsigned char x) { return std::isspace(x); }),
              key.end());
    std::istringstream val(line.substr(at + 1));
    if (key == "skew") {
      double x;
      if (!(val >> x) || !std::isfinite(x) || x <= 0)
        throw std::runtime_error("invalid polynomial skew");
      f.skew_exp = int(std::round(std::log2(x)));
      skew = true;
      continue;
    }
    bool coef = key.size() > 1 && key[0] == 'c' &&
                key.find_first_not_of("0123456789", 1) == std::string::npos;
    if (!coef && key != "n" && key != "Y0" && key != "Y1" && key != "m") continue;
    Big x;
    if (!(val >> x)) throw std::runtime_error("invalid polynomial value: " + key);
    std::string extra;
    if (val >> extra) throw std::runtime_error("trailing polynomial value: " + key);
    if (key == "n" && x != N) throw std::runtime_error("polynomial N mismatch");
    if (key == "Y0") {
      f.g0 = x;
      y0 = true;
    } else if (key == "Y1") {
      f.g1 = x;
      y1 = true;
    } else if (coef) {
      c.emplace(std::stoull(key.substr(1)), x);
    }
  }
  if (!y0 || !y1 || f.g1 == 0 || bgcd(f.g0, f.g1) != 1 || c.empty() || c.rbegin()->first < 3)
    throw std::runtime_error("expected primitive Y0/Y1 and degree >=3 c0...cd");
  if (f.g1 < 0) {
    f.g1 = -f.g1;
    f.g0 = -f.g0;
  }
  f.c.resize(c.rbegin()->first + 1);
  for (auto& kv : c) f.c[kv.first] = kv.second;
  if (f.c.back() == 0) throw std::runtime_error("zero leading coefficient");
  if (f.c.back() < 0)
    for (auto& x : f.c) x = -x;
  Big content = 0;
  for (auto& x : f.c) content = bgcd(content, x);
  if (content != 1) throw std::runtime_error("nonprimitive algebraic polynomial");
  f.m = bm(-f.g0 * binv(f.g1, N), N);
  Big v = 0;
  for (size_t i = f.c.size(); i--;) v = bm(v * f.m + f.c[i], N);
  if (v != 0) throw std::runtime_error("polynomial pair has no specified common root modulo N");
  if (bgcd(f.c.back(), N) != 1)
    throw std::runtime_error("leading coefficient is not coprime to N");
  if (!raw && !witness_ok(f, witness))
    throw std::runtime_error("no inert prime witness for integral model within budget");
  if (!skew) poly_quality(f);
  return f;
}

inline void write_polyfile(const std::string& path, const Polynomial& f, const Big& N) {
  if (path.empty()) return;
  std::ofstream out(path);
  out << "n: " << N << "\nY0: " << f.g0 << "\nY1: " << f.g1
      << "\nskew: " << std::ldexp(1.0, f.skew_exp) << '\n';
  for (size_t i = 0; i < f.c.size(); i++) out << 'c' << i << ": " << f.c[i] << '\n';
  out.close();
  if (!out) throw std::runtime_error("cannot export polynomial");
}

inline Big homogeneous(const P& c, I a, I b) {
  Big v = c.back(), bp = 1;
  for (size_t i = c.size() - 1; i--;) {
    bp *= b;
    v = v * a + c[i] * bp;
  }
  return v;
}

inline Polynomial parse_poly_spec(std::string poly, const Big& N, U witness) {
  std::replace(poly.begin(), poly.end(), ',', ' ');
  std::istringstream in(poly);
  P a;
  Big x;
  while (in >> x) a.push_back(x);
  if (!in.eof() || a.size() < 4) throw std::runtime_error("invalid --poly");
  Polynomial f;
  f.m = a.back();
  f.g0 = -f.m;
  a.back() = 1;
  f.c = std::move(a);
  if (f.m < 2 || f.degree() < 3 || homogeneous(f.c, 1, 1) == 0)
    throw std::runtime_error("invalid polynomial");
  Big v = 0;
  for (size_t i = f.c.size(); i--;) v = v * f.m + f.c[i];
  if (v != N) throw std::runtime_error("f(m)!=N");
  if (!witness_ok(f, witness))
    throw std::runtime_error("no inert prime witness within --poly-primes");
  return f;
}

inline Big norm(const Polynomial& f, Candidate c, int side) {
  return side ? homogeneous(f.c, c.a, c.b) : f.g1 * c.a + f.g0 * c.b;
}

inline P pmul(const P& a, const P& b, const Polynomial& f, const Big& n = 0) {
  size_t d = f.degree();
  P t(2 * d - 1);
  for (size_t i = 0; i < d; i++)
    for (size_t j = 0; j < d; j++) t[i + j] += a[i] * b[j];
  for (size_t k = t.size(); k-- > d;)
    for (size_t j = 0; j < d; j++) t[k - d + j] -= t[k] * f.c[j];
  t.resize(d);
  if (n != 0)
    for (auto& x : t) x = bm(x, n);
  return t;
}

inline P one(V d) {
  P r(d);
  r[0] = 1;
  return r;
}

inline P ppow(P a, Big e, const Polynomial& f, const Big& n) {
  P r = one(f.degree());
  while (e > 0) {
    if ((e & 1) != 0) r = pmul(r, a, f, n);
    e >>= 1;
    if (e != 0) a = pmul(a, a, f, n);
  }
  return r;
}

inline Big peval(const P& a, const Big& m, const Big& n) {
  Big x = 0;
  for (size_t i = a.size(); i--;) x = bm(x * m + a[i], n);
  return x;
}

inline bool field_sqrt(const P& a, const Polynomial& f, V p, const Big& Q, P& root) {
  V d = f.degree();
  P unit = one(d);
  Big q = Q - 1;
  if (ppow(a, q / 2, f, p) != unit) return false;
  U s = 0;
  while ((q & 1) == 0) {
    q >>= 1;
    ++s;
  }
  if (s == 1) {
    root = ppow(a, (Q + 1) / 4, f, p);
    return true;
  }
  std::mt19937_64 rng(U(p) * d + 17);
  P z(d);
  for (;;) {
    for (auto& x : z) x = rng() % p;
    if (z != P(d) && ppow(z, (Q - 1) / 2, f, p) != unit) break;
  }
  P c = ppow(z, q, f, p), t = ppow(a, q, f, p);
  root = ppow(a, (q + 1) / 2, f, p);
  while (t != unit) {
    U i = 0;
    P v = t;
    for (; i < s && v != unit; ++i) v = pmul(v, v, f, p);
    if (i >= s || i == 0) return false;
    P b = c;
    for (U k = 0; k < s - i - 1; k++) b = pmul(b, b, f, p);
    root = pmul(root, b, f, p);
    c = pmul(b, b, f, p);
    t = pmul(t, c, f, p);
    s = i;
  }
  return true;
}

inline bool square_root(const P& A, const Polynomial& f, U budget, P& out) {
  V d = f.degree();
  Big R = 1;
  for (auto& x : f.c) R = std::max(R, Big(1 + ab(x)));
  Big M = Big(d) * d * R * power(R, d - 1);
  Big amax = 0;
  for (auto& x : A) amax = std::max(amax, ab(x));
  if (amax == 0) {
    out = A;
    return true;
  }
  // Root bound + Lagrange interpolation. |1/f'(alpha)| <= M^(d-1) by nonzero integral discriminant.
  Big bound = Big(d) * iroot(Big(d) * amax * power(R, d - 1), 2) + d;
  bound *= power(1 + R, d - 1) * power(M, d - 1);
  U tried = 0;
  for (U p = 3; p <= UINT32_MAX && tried < budget; p += 2)
    if (prime(p)) {
      ++tried;
      if (!inert(f, V(p))) continue;
      Big Q = power(Big(p), d);
      P a = A;
      for (auto& x : a) x = bm(x, p);
      if (a == P(d)) continue;
      P root;
      if (!field_sqrt(a, f, V(p), Q, root) || pmul(root, root, f, p) != a) return false;
      P y = ppow(root, Q - 2, f, p);
      Big modulus = p;
      for (;;) {
        P z = pmul(A, y, f, modulus);
        for (auto& x : z)
          if (x > modulus / 2) x -= modulus;
        if (pmul(z, z, f) == A) {
          out = std::move(z);
          return true;
        }
        if (modulus > 2 * bound) return false;
        Big next = modulus * modulus;
        P v = pmul(A, pmul(y, y, f, next), f, next);
        for (auto& x : v) x = -x;
        v[0] += 3;
        y = pmul(y, v, f, next);
        for (auto& x : y) x = bm(x * ((next + 1) / 2), next);
        modulus = std::move(next);
      }
    }
  return false;
}

// FNV-1a of p,mod,r,projective as four little-endian uint32 fields, in root order.
inline U fb_hash(const std::vector<Root>& rs) { return fb_roots_hash(rs); }

inline void by_modulus(std::vector<Root>& v) {
  std::stable_sort(v.begin(), v.end(),
                   [](const Root& a, const Root& b) { return a.mod < b.mod; });
}

inline void algebraic_lifts(std::vector<Root>& out, const Polynomial& f, V p, V maxpower,
                            bool proj) {
  Polynomial f2 = f;
  if (proj) std::reverse(f2.c.begin(), f2.c.end());
  F rr = proj ? F{0} : roots(f2, p);
  U m = p;
  while (!rr.empty()) {
    for (V r : rr) out.push_back({p, V(m), V(r), proj});
    if (m > maxpower / p) break;
    U next = m * p;
    F newr;
    for (U r : rr) {
      U g = 0, d = deriv(f2, r, p), v = eval(f2, r, next) / m;
      if (d) {
        U iv = inv(d, p, g);
        newr.push_back(V(r + m * mul(sub(0, v, p), iv, p)));
      } else if (!v) {
        for (U k = 0; k < p; k++) newr.push_back(V(r + m * k));
      }
    }
    rr = std::move(newr);
    m = next;
  }
}

inline void lifts(std::vector<Root>& out, const Polynomial& f, int side, V p, V maxpower) {
  if (side) {
    algebraic_lifts(out, f, p, maxpower, false);
    if (modb(f.c.back(), p) == 0) algebraic_lifts(out, f, p, maxpower, true);
    return;
  }
  bool proj = modb(f.g1, p) == 0;
  U m = p;
  for (;;) {
    U g = 0, iv = inv(modb(proj ? f.g0 : f.g1, m), m, g);
    if (g != 1) throw std::logic_error("rational root inverse");
    out.push_back({p, V(m), V(mul(sub(0, modb(proj ? f.g1 : f.g0, m), m), iv, m)), proj});
    if (m > maxpower / p) break;
    m *= p;
  }
}

inline std::array<std::vector<Root>, 2> factorbase(const Polynomial& f, V B, V maxpower) {
  std::array<std::vector<Root>, 2> r;
  V root = V(std::sqrt(double(B)));
  while (U(root + 1) * (root + 1) <= B) root++;
  while (U(root) * root > B) root--;
  std::vector<V> small;
  std::vector<bool> composite(size_t(root) + 1);
  for (V p = 2; p <= root; p++)
    if (!composite[p]) {
      small.push_back(p);
      for (U m = U(p) * p; m <= root; m += p) composite[size_t(m)] = true;
    }
  // Independent segments retain prime order when joined. Root finding dominates
  // setup for large B; keep small inputs on the calling thread.
  constexpr U segment = 1 << 18;
  size_t ns = size_t((U(B) - 2) / segment + 1);
  std::vector<std::array<std::vector<Root>, 2>> parts(ns);
  unsigned nt =
      unsigned(std::min<size_t>(std::max(1u, std::thread::hardware_concurrency()), ns));
  std::vector<std::exception_ptr> errors(nt);
  auto work = [&](unsigned id) {
    try {
      for (size_t k = id; k < ns; k += nt) {
        U lo = 2 + U(k) * segment, hi = std::min<U>(U(B) + 1, lo + segment);
        auto& part = parts[k];
        std::vector<bool> marked(size_t(hi - lo));
        for (V p : small) {
          if (U(p) * p >= hi) break;
          U begin = std::max<U>(U(p) * p, ((lo + p - 1) / p) * p);
          for (U m = begin; m < hi; m += p) marked[size_t(m - lo)] = true;
        }
        for (U p = lo; p < hi; p++)
          if (!marked[size_t(p - lo)]) {
            lifts(part[0], f, 0, V(p), maxpower);
            lifts(part[1], f, 1, V(p), maxpower);
          }
      }
    } catch (...) {
      errors[id] = std::current_exception();
    }
  };
  if (nt == 1)
    work(0);
  else {
    std::vector<std::thread> threads;
    for (unsigned id = 0; id < nt; id++) threads.emplace_back(work, id);
    for (auto& thread : threads) thread.join();
  }
  for (auto& error : errors)
    if (error) std::rethrow_exception(error);
  // Preserve the concatenation exactly; release every segment capacity before either stable_sort.
  for (int side = 0; side < 2; side++) {
    size_t count = 0;
    for (auto& part : parts) count += part[side].size();
    r[side].reserve(count);
    for (auto& part : parts) {
      r[side].insert(r[side].end(), part[side].begin(), part[side].end());
      std::vector<Root>().swap(part[side]);
    }
  }
  by_modulus(r[0]);
  by_modulus(r[1]);
  return r;
}

inline std::vector<Entry> entries(const std::vector<Root>& rs, Tile t,
                                  const std::vector<Root>& extra = {}) {
  std::vector<Entry> es;
  es.reserve(rs.size() + extra.size());
  for (auto range : {&rs, &extra})
    for (auto z : *range) {
      bool ok = true;
      es.push_back(make_entry(z, t, ok));
      if (!ok) throw std::logic_error("inverse");
    }
  return es;
}

inline Tile lattice(U q, U r, V w, V h, I j0, int skew = 0) {
  Tile t{1, 0, 0, 1, -I(w / 2), j0, w, h};
  if (q) {
    I a = q, b = 0, c = r, d = 1;
    Big wa = 1, wb = 1;
    if (skew >= 0)
      wb <<= 2 * skew;
    else
      wa <<= -2 * skew;
    for (;;) {
      Big x = wa * a * a + wb * b * b, y = wa * c * c + wb * d * d;
      if (x > y) {
        std::swap(a, c);
        std::swap(b, d);
        std::swap(x, y);
      }
      Big z = wa * a * c + wb * b * d;
      if (2 * ab(z) <= x) break;
      Big rounded = z;
      if (z >= 0)
        rounded += x / 2;
      else
        rounded -= x / 2;
      I mu = (rounded / x).convert_to<I>();
      if (!mu) break;
      Big cc = Big(c) - Big(mu) * a, dd = Big(d) - Big(mu) * b;
      if (cc < INT64_MIN || cc > INT64_MAX || dd < INT64_MIN || dd > INT64_MAX)
        throw std::runtime_error("skew lattice basis coordinate overflow");
      c = cc.convert_to<I>();
      d = dd.convert_to<I>();
    }
    t.a0 = a;
    t.b0 = b;
    t.a1 = c;
    t.b1 = d;
  }
  // Check all corner coordinates and intermediate products.
  for (I i : {t.lo, t.lo + I(w) - 1})
    for (I j : {j0, j0 + I(h) - 1})
      for (auto uv : {std::pair<I, I>{t.a0, t.a1}, {t.b0, t.b1}}) {
        Big x = Big(uv.first) * i, y = Big(uv.second) * j, z = x + y;
        if (x < INT64_MIN || x > INT64_MAX || y < INT64_MIN || y > INT64_MAX || z < INT64_MIN ||
            z > INT64_MAX)
          throw std::runtime_error("tile coordinate exceeds signed 64-bit representation");
      }
  return t;
}

inline std::vector<V> limbs(Big x, V L) {
  x = ab(x);
  std::vector<V> a(L);
  for (auto& v : a) {
    v = (x & UINT32_MAX).convert_to<V>();
    x >>= 32;
  }
  if (x != 0) throw std::logic_error("limb conversion overflow");
  return a;
}

inline Big fromlimbs(const V* a, V L) {
  Big x = 0;
  for (V i = L; i--;) {
    x <<= 32;
    x += a[i];
  }
  return x;
}

inline Big side_bound(Options o, int side) {
  V b = side ? o.mfb1 : o.mfb0;
  Big bound = power(Big(side_options(o, side).lp), o.k);
  if (b) bound = std::min(bound, Big((Big(1) << b) - 1));
  return bound;
}

inline Big cofactor_bound(Options o) { return std::max(side_bound(o, 0), side_bound(o, 1)); }

struct Layout {
  WideSpec spec;
  std::vector<V> co, sg, bound;
};

inline Layout layout(const Polynomial& f, Tile t, Options o) {
  Big b0 = side_bound(o, 0), b1 = side_bound(o, 1);
  Big M = 1;
  for (V pos : {V(0), t.w - 1, (t.h - 1) * t.w, t.w * t.h - 1}) {
    auto c = point(t, pos);
    M = std::max(M, Big(mag(c.a)));
    M = std::max(M, Big(mag(c.b)));
  }
  Big sum = 0;
  for (auto& x : f.c) sum += ab(x);
  Big normbound0 = (ab(f.g1) + ab(f.g0)) * M;
  Big normbound1 = sum * power(M, f.degree());
  U L0 = std::max<U>(1, (std::max(bits(normbound0), bits(b0)) + 31) / 32);
  U L1 = std::max<U>(1, (std::max(bits(normbound1), bits(b1)) + 31) / 32);
  if (L0 > UINT32_MAX / 2 || L1 > UINT32_MAX / 2)
    throw std::runtime_error("limb index representation exhausted");
  Layout l{{V(L1), f.degree(), V(L0)}, {}, {}, {}};
  for (const Big* x : {&f.g0, &f.g1}) {
    auto a = limbs(*x, V(L0));
    l.co.insert(l.co.end(), a.begin(), a.end());
    l.sg.push_back(*x < 0);
  }
  for (const auto& x : f.c) {
    auto a = limbs(x, V(L1));
    l.co.insert(l.co.end(), a.begin(), a.end());
    l.sg.push_back(x < 0);
  }
  l.bound = limbs(b0, V(L0));
  auto b = limbs(b1, V(L1));
  l.bound.insert(l.bound.end(), b.begin(), b.end());
  return l;
}

inline std::vector<std::pair<V, V>> characters(const Polynomial& f, U lp, V count) {
  std::vector<std::pair<V, V>> v;
  for (U p = (lp > UINT32_MAX ? (U(1) << 30) : lp) + 1; p <= UINT32_MAX && v.size() < count; p++)
    if (prime(p) && modb(f.c.back(), p))
      for (V r : roots(f, p))
        if (deriv(f, r, p) && v.size() < count) v.emplace_back(V(p), r);
  if (v.size() != count) throw std::runtime_error("character prime representation exhausted");
  return v;
}

inline bool split(Big n, Options o, U seed, std::vector<U>& out) {
  std::vector<Big> todo{n};
  while (!todo.empty()) {
    Big x = todo.back();
    todo.pop_back();
    if (x == 1) continue;
    if (x <= UINT64_MAX && prime(x.convert_to<U>())) {
      if (x > o.lp || out.size() >= o.k) return false;
      out.push_back(x.convert_to<U>());
      continue;
    }
    if (out.size() + todo.size() + 2 > o.k) return false;
    Big d = 0;
    if (x <= UINT64_MAX) {
      U u = x.convert_to<U>();
      for (V i = 0; i < 4 && !d; i++) d = brent(u, seed + 2 * i, o.rho);
      for (V i = 0; i < o.curves && !d; i++)
        d = ecm(u, 6 + seed % 100000 + 17 * U(i), o.ecm_b1, o.ecm_b2);
    } else if (bits(x) <= 128) {
      d = factor128(x.convert_to<C128>(), seed, o);
    } else {
      throw std::runtime_error(
          "residual exceeds native 128-bit cofactor capacity; set --mfb0/--mfb1 <=128");
    }
    if (d <= 1 || d >= x || x % d != 0) return false;
    todo.push_back(d);
    todo.push_back(x / d);
  }
  return true;
}

// Unbounded cofactor splitter for independent exact reference auditing (--exact-audit).
inline bool exact_cofactor(Big r, const Options& o, U seed, V& count) {
  std::mt19937 gen{unsigned(seed)};
  std::vector<Big> todo{r};
  while (!todo.empty()) {
    Big x = todo.back();
    todo.pop_back();
    if (x == 1) continue;
    bool isprime = x <= UINT64_MAX
                       ? prime(x.convert_to<U>())
                       : boost::multiprecision::miller_rabin_test(x, 32, gen);
    if (isprime) {
      if (x > o.lp || ++count > o.k) return false;
      continue;
    }
    if (count + todo.size() + 2 > o.k) return false;
    Big d = 0;
    if (x <= UINT64_MAX) {
      U u = x.convert_to<U>();
      for (U s = seed | 1; !d; s += 2) d = brent(u, s, U(1) << 40);
    } else {
      for (U c = seed | 1; !d; c++) {
        Big a = 2, b = 2;
        for (;;) {
          a = bm(a * a + c, x);
          b = bm(b * b + c, x);
          b = bm(b * b + c, x);
          Big g = bgcd(a - b, x);
          if (g > 1) {
            if (g < x) d = g;
            break;
          }
        }
      }
    }
    todo.push_back(d);
    todo.push_back(x / d);
  }
  return true;
}

}  // namespace gnfs
