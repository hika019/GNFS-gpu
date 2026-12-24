#pragma once
#include "core.hpp"
#include <algorithm>
#include <cstdint>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
namespace gnfs {
using Ids = std::vector<size_t>;
using ColId = uint32_t;

// Compact typed factor key replacing heap-allocated "kind:p:root" strings.
// kind: 0=rational prime, 1=algebraic (p,root), 2=sign side, 3=quad char index, 4=nonmonic parity.
struct FactorKey {
 U p = 0;
 U root = 0;
 uint8_t kind = 0;
 bool operator==(const FactorKey& o) const noexcept {
  return kind == o.kind && p == o.p && root == o.root;
 }
 bool operator!=(const FactorKey& o) const noexcept { return !(*this == o); }
 bool operator<(const FactorKey& o) const noexcept {
  if (kind != o.kind) return kind < o.kind;
  if (p != o.p) return p < o.p;
  return root < o.root;
 }
};

struct FactorKeyHash {
 size_t operator()(const FactorKey& k) const noexcept {
  auto mix = [](U x) noexcept -> U {
   x += 0x9e3779b97f4a7c15ULL;
   x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
   x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
   return x ^ (x >> 31);
  };
  U h = mix(k.p);
  h ^= mix(k.root + 0x517cc1b727220a95ULL);
  h = mix(h ^ U(k.kind));
  return static_cast<size_t>(h);
 }
};

inline std::ostream& operator<<(std::ostream& os, const FactorKey& k) {
 return os << unsigned(k.kind) << ':' << k.p << ':' << k.root;
}

inline bool parse_factor_key(const std::string& s, FactorKey& out) {
 auto c1 = s.find(':');
 if (c1 == std::string::npos) return false;
 auto c2 = s.find(':', c1 + 1);
 if (c2 == std::string::npos || s.find(':', c2 + 1) != std::string::npos) return false;
 auto parse_u = [](const std::string& str, size_t pos, size_t len, U& v) -> bool {
  if (len == 0) return false;
  U x = 0;
  for (size_t i = 0; i < len; ++i) {
   char ch = str[pos + i];
   if (ch < '0' || ch > '9') return false;
   U d = U(ch - '0');
   if (x > (UINT64_MAX - d) / 10) return false;
   x = x * 10 + d;
  }
  v = x;
  return true;
 };
 U kind = 0, p = 0, root = 0;
 if (!parse_u(s, 0, c1, kind) || kind > 255) return false;
 if (!parse_u(s, c1 + 1, c2 - (c1 + 1), p)) return false;
 if (!parse_u(s, c2 + 1, s.size() - (c2 + 1), root)) return false;
 out = FactorKey{p, root, static_cast<uint8_t>(kind)};
 return true;
}

template<class K> struct KeyHash : std::hash<K> {};
template<> struct KeyHash<FactorKey> : FactorKeyHash {};

// Streaming binary-carry balanced product keeping O(log r) live elements in memory.
// Preserves left-to-right operand order (safe for non-commutative Mul).
template<class T, class Mul>
class CarryProduct {
 std::vector<std::optional<T>> slots_;
 Mul mul_;
 size_t count_ = 0;
public:
 explicit CarryProduct(Mul mul) : mul_(std::move(mul)) {}
 void push(T x) {
  ++count_;
  for (size_t k = 0; ; ++k) {
   if (k == slots_.size()) {
    slots_.emplace_back(std::move(x));
    return;
   }
   if (!slots_[k].has_value()) {
    slots_[k].emplace(std::move(x));
    return;
   }
   T merged = mul_(*slots_[k], x);
   slots_[k].reset();
   x = std::move(merged);
  }
 }
 bool empty() const noexcept { return count_ == 0; }
 size_t count() const noexcept { return count_; }
 size_t live_slots() const noexcept {
  size_t n = 0;
  for (const auto& s : slots_) if (s.has_value()) ++n;
  return n;
 }
 template<class IdentityFn>
 T finish_or(IdentityFn&& make_identity) {
  std::optional<T> acc;
  for (size_t k = 0; k < slots_.size(); ++k) {
   if (!slots_[k].has_value()) continue;
   if (!acc.has_value()) {
    acc.emplace(std::move(*slots_[k]));
    slots_[k].reset();
   } else {
    T merged = mul_(*slots_[k], *acc);
    slots_[k].reset();
    *acc = std::move(merged);
   }
  }
  slots_.clear();
  count_ = 0;
  if (!acc.has_value()) return make_identity();
  return std::move(*acc);
 }
 T finish(const T& identity) {
  return finish_or([&]() -> T { return identity; });
 }
};

template<class T>
static std::vector<T> sx(const std::vector<T>& a, const std::vector<T>& b) {
 std::vector<T> c;
 c.reserve(std::max(a.size(), b.size()));
 std::set_symmetric_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(c));
 return c;
}

// Each history node is an XOR of two earlier nodes. Expanding in reverse
// topological order via a flat max-heap cancels duplicate subexpressions
// before visiting leaves, with zero per-node tree allocations.
struct History {
 uint32_t leaves;
 std::vector<std::pair<uint32_t, uint32_t>> nodes;
 explicit History(size_t n) {
  if (n > UINT32_MAX) throw std::overflow_error("history leaf count exceeds 32-bit index");
  leaves = static_cast<uint32_t>(n);
 }
 uint32_t merge(uint32_t a, uint32_t b) {
  if (nodes.size() >= size_t(UINT32_MAX) - leaves)
   throw std::overflow_error("history node count exceeds 32-bit index");
  nodes.emplace_back(a, b);
  return static_cast<uint32_t>(leaves + nodes.size() - 1);
 }
 Ids expand(uint32_t h) const {
  std::vector<uint32_t> pending;
  pending.push_back(h);
  Ids result;
  while (!pending.empty()) {
   std::pop_heap(pending.begin(), pending.end());
   uint32_t k = pending.back();
   pending.pop_back();
   bool odd = true;
   while (!pending.empty() && pending.front() == k) {
    std::pop_heap(pending.begin(), pending.end());
    pending.pop_back();
    odd = !odd;
   }
   if (!odd) continue;
   if (k < leaves) {
    result.push_back(size_t(k));
   } else {
    auto x = nodes.at(size_t(k) - leaves);
    if (x.first != x.second) {
     pending.push_back(x.first);
     std::push_heap(pending.begin(), pending.end());
     pending.push_back(x.second);
     std::push_heap(pending.begin(), pending.end());
    }
   }
  }
  std::reverse(result.begin(), result.end());
  return result;
 }
};

template<class Relation>
static std::vector<Ids> dependencies(const std::vector<Relation>& rs, U limit, bool verbose = true) {
 using Key = typename std::decay_t<decltype(std::declval<const Relation&>().odd)>::value_type;
 if (rs.size() > UINT32_MAX) throw std::overflow_error("relation count exceeds 32-bit row index");
 const uint32_t nrows = static_cast<uint32_t>(rs.size());
 std::vector<std::vector<ColId>> rows(nrows);
 std::vector<std::vector<uint32_t>> incident;
 std::vector<uint32_t> col_deg;
 size_t initial_nnz = 0;
 {
  std::unordered_map<Key, ColId, KeyHash<Key>> col;
  for (uint32_t i = 0; i < nrows; ++i) {
   auto& row = rows[i];
   row.reserve(rs[i].odd.size());
   for (const auto& k : rs[i].odd) {
    auto it = col.find(k);
    ColId c;
    if (it == col.end()) {
     if (incident.size() >= UINT32_MAX)
      throw std::overflow_error("column count exceeds 32-bit column index");
     c = static_cast<ColId>(incident.size());
     col.emplace(k, c);
     incident.emplace_back();
     col_deg.push_back(0);
    } else {
     c = it->second;
    }
    row.push_back(c);
   }
   std::sort(row.begin(), row.end());
   size_t out = 0;
   for (size_t a = 0; a < row.size(); ) {
    size_t b = a + 1;
    while (b < row.size() && row[b] == row[a]) ++b;
    if ((b - a) & 1) row[out++] = row[a];
    a = b;
   }
   row.resize(out);
   initial_nnz += out;
   for (ColId c : row) {
    incident[c].push_back(i);
    ++col_deg[c];
   }
  }
 }
 const size_t ncols = incident.size();
 std::vector<ColId> queue;
 for (size_t c = 0; c < ncols; ++c) {
  if (col_deg[c] == 1 || col_deg[c] == 2) queue.push_back(static_cast<ColId>(c));
 }
 std::vector<bool> live(nrows, true);
 std::vector<uint32_t> hist(nrows);
 std::iota(hist.begin(), hist.end(), uint32_t(0));
 History history(nrows);
 size_t singles = 0, merges = 0;
 constexpr size_t kSmallDeg = 64;
 auto compact = [&](ColId k) {
  auto& v = incident[k];
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  size_t out = 0;
  for (uint32_t r : v) {
   if (live[r] && std::binary_search(rows[r].begin(), rows[r].end(), k)) v[out++] = r;
  }
  v.resize(out);
 };
 auto remove = [&](uint32_t i) {
  live[i] = false;
  for (ColId k : rows[i]) {
   auto& v = incident[k];
   --col_deg[k];
   if (v.size() <= kSmallDeg) {
    for (size_t pos = 0; pos < v.size(); ++pos) {
     if (v[pos] == i) {
      v[pos] = v.back();
      v.pop_back();
      break;
     }
    }
   } else if (v.size() > 2 * size_t(col_deg[k])) {
    compact(k);
   }
   if (col_deg[k] == 1 || col_deg[k] == 2) queue.push_back(k);
  }
 };
 auto insert = [&](uint32_t i) {
  live[i] = true;
  for (ColId k : rows[i]) {
   auto& v = incident[k];
   ++col_deg[k];
   v.push_back(i);
   if (v.size() > kSmallDeg && v.size() > 2 * size_t(col_deg[k])) compact(k);
   if (col_deg[k] == 1 || col_deg[k] == 2) queue.push_back(k);
  }
 };
 for (size_t at = 0; at < queue.size(); ++at) {
  ColId col_id = queue[at];
  uint32_t deg = col_deg[col_id];
  if (deg != 1 && deg != 2) continue;
  auto& v = incident[col_id];
  if (v.size() != deg) compact(col_id);
  if (v.size() == 1) {
   uint32_t i = v[0];
   remove(i);
   std::vector<ColId>().swap(rows[i]);
   ++singles;
  } else if (v.size() == 2) {
   uint32_t i = v[0], j = v[1];
   if (i > j) std::swap(i, j);
   auto r = sx(rows[i], rows[j]);
   uint32_t h = history.merge(hist[i], hist[j]);
   remove(i);
   remove(j);
   rows[i] = std::move(r);
   std::vector<ColId>().swap(rows[j]);
   hist[i] = h;
   insert(i);
   ++merges;
  }
 }
 // Release filtering adjacency structures before allocating pivot storage.
 std::vector<std::vector<uint32_t>>().swap(incident);
 std::vector<uint32_t>().swap(col_deg);
 std::vector<ColId>().swap(queue);

 // The structured elimination has preserved the kernel. Solve the reduced
 // matrix by sparse Gaussian elimination, storing histories as a DAG.
 size_t reduced_rows = 0, reduced_nnz = 0;
 for (uint32_t i = 0; i < nrows; ++i) {
  if (live[i]) {
   ++reduced_rows;
   reduced_nnz += rows[i].size();
  }
 }
 std::vector<std::pair<std::vector<ColId>, uint32_t>> piv(ncols);
 std::vector<Ids> deps;
 size_t rank = 0, pivot_nnz = 0;
 for (uint32_t i = 0; i < nrows; ++i) {
  if (!live[i]) continue;
  auto row = std::move(rows[i]);
  uint32_t comb = hist[i];
  bool inserted = false;
  while (!row.empty()) {
   auto& p = piv[row.front()];
   if (p.first.empty()) {
    pivot_nnz += row.size();
    p = {std::move(row), comb};
    inserted = true;
    ++rank;
    break;
   }
   row = sx(row, p.first);
   comb = history.merge(comb, p.second);
  }
  if (!inserted) {
   auto d = history.expand(comb);
   if (!d.empty()) deps.push_back(std::move(d));
   if (limit && deps.size() >= limit) break;
  }
 }
 if (verbose) {
  const size_t history_bytes = history.nodes.size() * sizeof(history.nodes[0]);
  std::cerr << "filter: " << reduced_rows
            << " rows, singleton_removed=" << singles
            << " degree2_merged=" << merges
            << " reduced_rank=" << rank
            << " dependencies=" << deps.size()
            << " initial_nnz=" << initial_nnz
            << " reduced_nnz=" << reduced_nnz
            << " pivot_nnz=" << pivot_nnz
            << " history_nodes=" << history.nodes.size()
            << " history_bytes=" << history_bytes << "\n";
 }
 return deps;
}
}
