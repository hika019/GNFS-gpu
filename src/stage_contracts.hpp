#pragma once

#include "core.hpp"
#include "filter.hpp"
#include "limbs.hpp"
#include "wide.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <istream>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace gnfs {

// ============================================================================
// Stage Data Contracts (Issue #26 / ARCH-03, ADR-0003)
//
// Pipeline stages covered:
//   Stage 1: SieveCandidate
//   Stage 2: ExactNormBatch<L0, L1>
//   Stage 3: StrippedResidual (AoS / SoA, 64-bit CSR hits, explicit release)
//   Stage 4: CofactorBatch64 / CofactorBatch128 + CofactorStatus state machine
//   Stage 5: VerifiedRelation (immutable, CPU verifier hook, canonical_union)
//   Stage 6: BitPackedVector, GF2SparseMatrix, DependencyHistory (64-bit IDs,
//            external-memory versioned binary serialization + FNV-1a integrity)
// ============================================================================

namespace detail {

inline constexpr uint64_t kFnv1aOffsetBasis = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1aPrime = 1099511628211ULL;

inline uint64_t fnv1a_update(uint64_t hash, const uint8_t* data, size_t len) noexcept {
  for (size_t i = 0; i < len; ++i) {
    hash ^= static_cast<uint64_t>(data[i]);
    hash *= kFnv1aPrime;
  }
  return hash;
}

inline void append_le32(std::vector<uint8_t>& out, uint32_t v) {
  for (unsigned i = 0; i < 4; ++i) {
    out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  }
}

inline void append_le64(std::vector<uint8_t>& out, uint64_t v) {
  for (unsigned i = 0; i < 8; ++i) {
    out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFULL));
  }
}

inline uint32_t read_le32(const uint8_t* p) noexcept {
  uint32_t v = 0;
  for (unsigned i = 0; i < 4; ++i) {
    v |= static_cast<uint32_t>(p[i]) << (i * 8);
  }
  return v;
}

inline uint64_t read_le64(const uint8_t* p) noexcept {
  uint64_t v = 0;
  for (unsigned i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(p[i]) << (i * 8);
  }
  return v;
}

inline void write_bytes_hashed(std::ostream& os, const uint8_t* data, size_t len, uint64_t& hash) {
  hash = fnv1a_update(hash, data, len);
  constexpr size_t kChunk = 1u << 20;
  size_t offset = 0;
  while (offset < len) {
    const size_t n = std::min(kChunk, len - offset);
    os.write(reinterpret_cast<const char*>(data + offset), static_cast<std::streamsize>(n));
    if (!os) {
      throw std::runtime_error("binary serialization write failed");
    }
    offset += n;
  }
}

inline void write_le32_hashed(std::ostream& os, uint32_t v, uint64_t& hash) {
  uint8_t buf[4];
  for (unsigned i = 0; i < 4; ++i) {
    buf[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFu);
  }
  write_bytes_hashed(os, buf, sizeof(buf), hash);
}

inline void write_le64_hashed(std::ostream& os, uint64_t v, uint64_t& hash) {
  uint8_t buf[8];
  for (unsigned i = 0; i < 8; ++i) {
    buf[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFULL);
  }
  write_bytes_hashed(os, buf, sizeof(buf), hash);
}

inline void write_le64_raw(std::ostream& os, uint64_t v) {
  uint8_t buf[8];
  for (unsigned i = 0; i < 8; ++i) {
    buf[i] = static_cast<uint8_t>((v >> (i * 8)) & 0xFFULL);
  }
  os.write(reinterpret_cast<const char*>(buf), static_cast<std::streamsize>(sizeof(buf)));
  if (!os) {
    throw std::runtime_error("binary serialization trailer write failed");
  }
}

inline void read_bytes_exact(std::istream& is, uint8_t* data, size_t len) {
  constexpr size_t kChunk = 1u << 20;
  size_t offset = 0;
  while (offset < len) {
    const size_t n = std::min(kChunk, len - offset);
    is.read(reinterpret_cast<char*>(data + offset), static_cast<std::streamsize>(n));
    if (!is || static_cast<size_t>(is.gcount()) != n) {
      throw std::runtime_error("binary deserialization truncated input");
    }
    offset += n;
  }
}

inline void read_bytes_hashed(std::istream& is, uint8_t* data, size_t len, uint64_t& hash) {
  read_bytes_exact(is, data, len);
  hash = fnv1a_update(hash, data, len);
}

inline uint32_t read_le32_hashed(std::istream& is, uint64_t& hash) {
  uint8_t buf[4];
  read_bytes_hashed(is, buf, sizeof(buf), hash);
  return read_le32(buf);
}

inline uint64_t read_le64_hashed(std::istream& is, uint64_t& hash) {
  uint8_t buf[8];
  read_bytes_hashed(is, buf, sizeof(buf), hash);
  return read_le64(buf);
}

inline uint64_t read_le64_raw(std::istream& is) {
  uint8_t buf[8];
  read_bytes_exact(is, buf, sizeof(buf));
  return read_le64(buf);
}

inline uint64_t popcount64(uint64_t x) noexcept {
  x = x - ((x >> 1) & 0x5555555555555555ULL);
  x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
  return (((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56;
}

inline bool parity64(uint64_t x) noexcept {
  x ^= x >> 32;
  x ^= x >> 16;
  x ^= x >> 8;
  x ^= x >> 4;
  x ^= x >> 2;
  x ^= x >> 1;
  return (x & 1ULL) != 0;
}

inline size_t checked_mul_size(size_t a, size_t b, const char* msg) {
  if (b != 0 && a > std::numeric_limits<size_t>::max() / b) {
    throw std::overflow_error(msg);
  }
  return a * b;
}

inline size_t checked_u64_to_size(uint64_t v, const char* msg) {
  if (v > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
    throw std::overflow_error(msg);
  }
  return static_cast<size_t>(v);
}

inline uint64_t splitmix64(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Multiply an arbitrary-precision little-endian base-2^32 integer by a 64-bit integer.
inline void big_limbs_mul_u64(std::vector<uint32_t>& limbs, uint64_t factor) {
  if (factor == 0) {
    limbs.clear();
    return;
  }
  if (factor == 1 || limbs.empty()) {
    return;
  }
  const uint64_t p_lo = static_cast<uint32_t>(factor);
  const uint64_t p_hi = factor >> 32;
  if (p_hi == 0) {
    uint64_t carry = 0;
    for (uint32_t& w : limbs) {
      const uint64_t prod = static_cast<uint64_t>(w) * p_lo + carry;
      w = static_cast<uint32_t>(prod);
      carry = prod >> 32;
    }
    if (carry != 0) {
      limbs.push_back(static_cast<uint32_t>(carry));
    }
    return;
  }
  std::vector<uint32_t> next(limbs.size() + 2, 0u);
  for (size_t i = 0; i < limbs.size(); ++i) {
    const uint64_t a = limbs[i];
    const uint64_t lo_p = a * p_lo;
    const uint64_t hi_p = a * p_hi;
    const uint64_t s0 = static_cast<uint64_t>(next[i]) + static_cast<uint32_t>(lo_p);
    next[i] = static_cast<uint32_t>(s0);
    const uint64_t s1 =
        static_cast<uint64_t>(next[i + 1]) + (s0 >> 32) + (lo_p >> 32) + static_cast<uint32_t>(hi_p);
    next[i + 1] = static_cast<uint32_t>(s1);
    const uint64_t s2 = static_cast<uint64_t>(next[i + 2]) + (s1 >> 32) + (hi_p >> 32);
    next[i + 2] = static_cast<uint32_t>(s2);
  }
  while (!next.empty() && next.back() == 0u) {
    next.pop_back();
  }
  limbs = std::move(next);
}

}  // namespace detail

// ============================================================================
// Common Logical IDs & Canonical Coordinate Key
// ============================================================================

struct WorkUnitId {
  uint64_t tile_id = 0;
  uint64_t special_q = 0;
  uint64_t root = 0;
  uint64_t row_index = 0;

  [[nodiscard]] bool operator==(const WorkUnitId& o) const noexcept {
    return tile_id == o.tile_id && special_q == o.special_q && root == o.root &&
           row_index == o.row_index;
  }
  [[nodiscard]] bool operator!=(const WorkUnitId& o) const noexcept { return !(*this == o); }
  [[nodiscard]] bool operator<(const WorkUnitId& o) const noexcept {
    if (tile_id != o.tile_id) return tile_id < o.tile_id;
    if (special_q != o.special_q) return special_q < o.special_q;
    if (root != o.root) return root < o.root;
    return row_index < o.row_index;
  }
};

struct CanonicalRelationKey {
  int64_t a = 0;
  uint64_t b = 0;

  [[nodiscard]] bool is_valid() const noexcept { return b > 0 && gcd(mag(a), b) == 1; }

  void validate() const {
    if (b == 0) {
      throw std::invalid_argument("canonical relation key requires b > 0");
    }
    if (gcd(mag(a), b) != 1) {
      throw std::invalid_argument("canonical relation key requires gcd(|a|, b) == 1");
    }
  }

  [[nodiscard]] bool operator==(const CanonicalRelationKey& o) const noexcept {
    return a == o.a && b == o.b;
  }
  [[nodiscard]] bool operator!=(const CanonicalRelationKey& o) const noexcept {
    return !(*this == o);
  }
  [[nodiscard]] bool operator<(const CanonicalRelationKey& o) const noexcept {
    if (a != o.a) return a < o.a;
    return b < o.b;
  }
};

struct CanonicalRelationKeyHash {
  [[nodiscard]] size_t operator()(const CanonicalRelationKey& k) const noexcept {
    const uint64_t ha = detail::splitmix64(static_cast<uint64_t>(k.a));
    const uint64_t hb = detail::splitmix64(k.b + 0x517cc1b727220a95ULL);
    return static_cast<size_t>(detail::splitmix64(ha ^ (hb + 0x9e3779b97f4a7c15ULL)));
  }
};

[[nodiscard]] inline std::optional<CanonicalRelationKey> try_make_canonical_key(int64_t a,
                                                                                uint64_t b) noexcept {
  if (b == 0 || gcd(mag(a), b) != 1) {
    return std::nullopt;
  }
  return CanonicalRelationKey{a, b};
}

[[nodiscard]] inline std::optional<CanonicalRelationKey> try_canonicalize_signed_coords(
    int64_t a, int64_t b) noexcept {
  if (b == 0) {
    return std::nullopt;
  }
  int64_t ca = a;
  uint64_t cb = 0;
  if (b < 0) {
    if (a == std::numeric_limits<int64_t>::min()) {
      return std::nullopt;
    }
    ca = -a;
    cb = mag(b);
  } else {
    cb = static_cast<uint64_t>(b);
  }
  return try_make_canonical_key(ca, cb);
}

[[nodiscard]] inline CanonicalRelationKey canonicalize_signed_coords(int64_t a, int64_t b) {
  auto key = try_canonicalize_signed_coords(a, b);
  if (!key.has_value()) {
    throw std::invalid_argument(
        "coordinates cannot be canonicalized (b == 0, (-INT64_MIN) overflow, or gcd(|a|, b) != 1)");
  }
  return *key;
}

// ============================================================================
// Stage 1: SieveCandidate
// ============================================================================

struct SieveCandidate {
  uint64_t tile_id = 0;
  uint32_t pos = 0;
  int64_t a = 0;
  uint64_t b = 0;

  [[nodiscard]] bool is_coprime() const noexcept { return b > 0 && gcd(mag(a), b) == 1; }
  [[nodiscard]] bool is_valid() const noexcept { return is_coprime(); }

  void validate() const {
    if (b == 0) {
      throw std::invalid_argument("SieveCandidate invariant violated: b == 0");
    }
    if (gcd(mag(a), b) != 1) {
      throw std::invalid_argument("SieveCandidate invariant violated: gcd(|a|, b) != 1");
    }
  }

  void validate_in_tile(Tile t) const {
    validate();
    const uint64_t tile_points = static_cast<uint64_t>(t.w) * static_cast<uint64_t>(t.h);
    if (static_cast<uint64_t>(pos) >= tile_points) {
      throw std::out_of_range("SieveCandidate pos exceeds tile point count");
    }
    const Candidate expected = point(t, pos);
    const auto norm_key = try_canonicalize_signed_coords(expected.a, expected.b);
    if (!norm_key.has_value() || norm_key->a != a || norm_key->b != b) {
      throw std::logic_error("SieveCandidate coordinates do not match tile lattice point");
    }
  }

  [[nodiscard]] CanonicalRelationKey canonical_key() const {
    validate();
    return CanonicalRelationKey{a, b};
  }

  [[nodiscard]] Candidate to_candidate() const {
    validate();
    if (b > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      throw std::overflow_error("SieveCandidate b exceeds signed int64_t Candidate representation");
    }
    return Candidate{pos, a, static_cast<int64_t>(b)};
  }

  [[nodiscard]] static SieveCandidate make(uint64_t tile_id_in, uint32_t pos_in, int64_t a_in,
                                           uint64_t b_in) {
    SieveCandidate c{tile_id_in, pos_in, a_in, b_in};
    c.validate();
    return c;
  }

  [[nodiscard]] static SieveCandidate from_candidate(uint64_t tile_id_in, Candidate c) {
    const CanonicalRelationKey key = canonicalize_signed_coords(c.a, c.b);
    return SieveCandidate{tile_id_in, c.pos, key.a, key.b};
  }

  [[nodiscard]] static SieveCandidate from_tile_pos(uint64_t tile_id_in, Tile t, uint32_t pos_in) {
    const uint64_t tile_points = static_cast<uint64_t>(t.w) * static_cast<uint64_t>(t.h);
    if (static_cast<uint64_t>(pos_in) >= tile_points) {
      throw std::out_of_range("tile position out of range");
    }
    return from_candidate(tile_id_in, point(t, pos_in));
  }

  [[nodiscard]] bool operator==(const SieveCandidate& o) const noexcept {
    return tile_id == o.tile_id && pos == o.pos && a == o.a && b == o.b;
  }
  [[nodiscard]] bool operator!=(const SieveCandidate& o) const noexcept { return !(*this == o); }
  [[nodiscard]] bool operator<(const SieveCandidate& o) const noexcept {
    if (tile_id != o.tile_id) return tile_id < o.tile_id;
    if (pos != o.pos) return pos < o.pos;
    if (a != o.a) return a < o.a;
    return b < o.b;
  }
};

// ============================================================================
// Stage 2: ExactNormBatch<L0, L1>
// ============================================================================

template <uint32_t L0, uint32_t L1>
class ExactNormBatch {
  static_assert(L0 >= 1 && L1 >= 1, "ExactNormBatch requires positive per-side limb widths");
  static_assert(L0 <= UINT32_MAX / 2 && L1 <= UINT32_MAX / 2,
                "ExactNormBatch per-side limb widths exceed safe combined stride");

 public:
  static constexpr uint32_t kLimbs0 = L0;
  static constexpr uint32_t kLimbs1 = L1;
  static constexpr uint32_t kTotalLimbs = L0 + L1;
  static constexpr uint32_t kSymmetricLimbs = (L0 > L1) ? L0 : L1;

  explicit ExactNormBatch(uint64_t tile_id = 0, uint64_t points = 0) noexcept
      : tile_id_(tile_id), points_(points), released_(false) {}

  ExactNormBatch(const ExactNormBatch&) = delete;
  ExactNormBatch& operator=(const ExactNormBatch&) = delete;

  ExactNormBatch(ExactNormBatch&& other) noexcept
      : tile_id_(other.tile_id_),
        points_(other.points_),
        candidates_(std::move(other.candidates_)),
        packed_norms_(std::move(other.packed_norms_)),
        released_(other.released_) {
    other.reset_moved_from();
  }

  ExactNormBatch& operator=(ExactNormBatch&& other) noexcept {
    if (this != &other) {
      tile_id_ = other.tile_id_;
      points_ = other.points_;
      candidates_ = std::move(other.candidates_);
      packed_norms_ = std::move(other.packed_norms_);
      released_ = other.released_;
      other.reset_moved_from();
    }
    return *this;
  }

  void reserve(size_t count) {
    ensure_not_released();
    candidates_.reserve(count);
    packed_norms_.reserve(detail::checked_mul_size(count, kTotalLimbs, "ExactNormBatch overflow"));
  }

  void push_back(const SieveCandidate& cand, const uint32_t* norm0, uint32_t len0,
                 const uint32_t* norm1, uint32_t len1) {
    ensure_not_released();
    cand.validate();
    if (cand.tile_id != tile_id_) {
      throw std::invalid_argument("ExactNormBatch candidate tile_id mismatch");
    }
    if ((len0 > 0 && norm0 == nullptr) || (len1 > 0 && norm1 == nullptr)) {
      throw std::invalid_argument("ExactNormBatch received null limb pointer with non-zero length");
    }
    for (uint32_t i = L0; i < len0; ++i) {
      if (norm0[i] != 0u) {
        throw std::overflow_error("side 0 norm exceeds ExactNormBatch L0 limb width");
      }
    }
    for (uint32_t i = L1; i < len1; ++i) {
      if (norm1[i] != 0u) {
        throw std::overflow_error("side 1 norm exceeds ExactNormBatch L1 limb width");
      }
    }
    const size_t old_size = packed_norms_.size();
    packed_norms_.resize(old_size + kTotalLimbs, 0u);
    const uint32_t copy0 = std::min(len0, L0);
    const uint32_t copy1 = std::min(len1, L1);
    for (uint32_t i = 0; i < copy0; ++i) {
      packed_norms_[old_size + i] = norm0[i];
    }
    for (uint32_t i = 0; i < copy1; ++i) {
      packed_norms_[old_size + L0 + i] = norm1[i];
    }
    candidates_.push_back(cand);
  }

  void push_back(const SieveCandidate& cand, const std::array<uint32_t, L0>& norm0,
                 const std::array<uint32_t, L1>& norm1) {
    push_back(cand, norm0.data(), L0, norm1.data(), L1);
  }

  [[nodiscard]] uint64_t tile_id() const noexcept { return tile_id_; }
  [[nodiscard]] uint64_t points() const noexcept { return points_; }
  [[nodiscard]] size_t size() const noexcept { return candidates_.size(); }
  [[nodiscard]] bool empty() const noexcept { return candidates_.empty(); }
  [[nodiscard]] bool is_released() const noexcept { return released_; }

  [[nodiscard]] const SieveCandidate& candidate(size_t idx) const {
    ensure_not_released();
    if (idx >= candidates_.size()) {
      throw std::out_of_range("ExactNormBatch candidate index out of range");
    }
    return candidates_[idx];
  }

  [[nodiscard]] const uint32_t* side0_limbs(size_t idx) const {
    ensure_not_released();
    if (idx >= candidates_.size()) {
      throw std::out_of_range("ExactNormBatch side0 index out of range");
    }
    return packed_norms_.data() + idx * static_cast<size_t>(kTotalLimbs);
  }

  [[nodiscard]] const uint32_t* side1_limbs(size_t idx) const {
    return side0_limbs(idx) + L0;
  }

  [[nodiscard]] const std::vector<SieveCandidate>& candidates() const noexcept {
    return candidates_;
  }
  [[nodiscard]] const std::vector<uint32_t>& packed_norms() const noexcept { return packed_norms_; }

  [[nodiscard]] static constexpr uint64_t compact_bytes_for(uint64_t count) noexcept {
    return count * static_cast<uint64_t>(kTotalLimbs) * sizeof(uint32_t);
  }

  [[nodiscard]] static constexpr uint64_t uncompressed_bytes_for(uint64_t count) noexcept {
    return count * 2ULL * static_cast<uint64_t>(kSymmetricLimbs) * sizeof(uint32_t);
  }

  [[nodiscard]] static constexpr uint64_t saved_bytes_for(uint64_t count) noexcept {
    return uncompressed_bytes_for(count) - compact_bytes_for(count);
  }

  [[nodiscard]] uint64_t compact_bytes() const noexcept {
    return compact_bytes_for(static_cast<uint64_t>(candidates_.size()));
  }

  [[nodiscard]] uint64_t uncompressed_bytes() const noexcept {
    return uncompressed_bytes_for(static_cast<uint64_t>(candidates_.size()));
  }

  [[nodiscard]] uint64_t saved_bytes() const noexcept {
    return saved_bytes_for(static_cast<uint64_t>(candidates_.size()));
  }

  void validate() const {
    ensure_not_released();
    const size_t expected =
        detail::checked_mul_size(candidates_.size(), kTotalLimbs, "ExactNormBatch size overflow");
    if (packed_norms_.size() != expected) {
      throw std::logic_error("ExactNormBatch packed norm buffer size mismatch");
    }
    for (const auto& c : candidates_) {
      c.validate();
      if (c.tile_id != tile_id_) {
        throw std::logic_error("ExactNormBatch candidate tile_id mismatch");
      }
    }
  }

  void release() noexcept {
    std::vector<SieveCandidate>().swap(candidates_);
    std::vector<uint32_t>().swap(packed_norms_);
    released_ = true;
  }

  void assert_released() const {
    if (!released_ || !candidates_.empty() || candidates_.capacity() != 0 ||
        !packed_norms_.empty() || packed_norms_.capacity() != 0) {
      throw std::logic_error("ExactNormBatch buffers were not released");
    }
  }

  [[nodiscard]] std::shared_ptr<const ExactNormBatch> freeze_snapshot() && {
    validate();
    return std::make_shared<const ExactNormBatch>(std::move(*this));
  }

  [[nodiscard]] static ExactNormBatch from_wide_batch(uint64_t tile_id, const WideBatch& wb) {
    const uint32_t wb_l0 = wb.res_limbs[0];
    const uint32_t wb_l1 = wb.res_limbs[1];
    if (wb_l0 == 0 || wb_l1 == 0) {
      throw std::invalid_argument("WideBatch has zero residual limb width");
    }
    const size_t wb_stride = static_cast<size_t>(wb_l0) + static_cast<size_t>(wb_l1);
    if (wb.residuals.size() !=
        detail::checked_mul_size(wb.candidates.size(), wb_stride, "WideBatch residual overflow")) {
      throw std::invalid_argument("WideBatch residual buffer length does not match candidates");
    }
    ExactNormBatch batch(tile_id, wb.points);
    batch.reserve(wb.candidates.size());
    for (size_t i = 0; i < wb.candidates.size(); ++i) {
      const SieveCandidate cand = SieveCandidate::from_candidate(tile_id, wb.candidates[i]);
      const uint32_t* row = wb.residuals.data() + i * wb_stride;
      batch.push_back(cand, row, wb_l0, row + wb_l0, wb_l1);
    }
    return batch;
  }

  [[nodiscard]] WideBatch to_wide_batch() const {
    validate();
    WideBatch wb;
    wb.points = points_;
    wb.res_limbs = {L0, L1};
    wb.candidates.reserve(candidates_.size());
    for (const auto& c : candidates_) {
      wb.candidates.push_back(c.to_candidate());
    }
    wb.residuals = packed_norms_;
    wb.filtered_candidates = static_cast<uint64_t>(candidates_.size());
    return wb;
  }

  [[nodiscard]] bool matches_wide_batch(const WideBatch& wb) const {
    validate();
    if (wb.candidates.size() != candidates_.size()) return false;
    const uint32_t wb_l0 = wb.res_limbs[0];
    const uint32_t wb_l1 = wb.res_limbs[1];
    if (wb_l0 == 0 || wb_l1 == 0) return false;
    const size_t wb_stride = static_cast<size_t>(wb_l0) + static_cast<size_t>(wb_l1);
    if (wb.residuals.size() != wb.candidates.size() * wb_stride) return false;
    auto limbs_eq = [](const uint32_t* a, uint32_t la, const uint32_t* b, uint32_t lb) {
      const uint32_t common = std::min(la, lb);
      for (uint32_t i = 0; i < common; ++i) {
        if (a[i] != b[i]) return false;
      }
      for (uint32_t i = common; i < la; ++i) {
        if (a[i] != 0u) return false;
      }
      for (uint32_t i = common; i < lb; ++i) {
        if (b[i] != 0u) return false;
      }
      return true;
    };
    for (size_t i = 0; i < candidates_.size(); ++i) {
      const auto wb_key = try_canonicalize_signed_coords(wb.candidates[i].a, wb.candidates[i].b);
      if (!wb_key.has_value()) return false;
      if (wb.candidates[i].pos != candidates_[i].pos || wb_key->a != candidates_[i].a ||
          wb_key->b != candidates_[i].b) {
        return false;
      }
      const uint32_t* row = wb.residuals.data() + i * wb_stride;
      if (!limbs_eq(side0_limbs(i), L0, row, wb_l0) ||
          !limbs_eq(side1_limbs(i), L1, row + wb_l0, wb_l1)) {
        return false;
      }
    }
    return true;
  }

 private:
  void ensure_not_released() const {
    if (released_) {
      throw std::logic_error("ExactNormBatch accessed after release or move");
    }
  }

  void reset_moved_from() noexcept {
    tile_id_ = 0;
    points_ = 0;
    std::vector<SieveCandidate>().swap(candidates_);
    std::vector<uint32_t>().swap(packed_norms_);
    released_ = true;
  }

  uint64_t tile_id_ = 0;
  uint64_t points_ = 0;
  std::vector<SieveCandidate> candidates_;
  std::vector<uint32_t> packed_norms_;
  bool released_ = false;
};

template <uint32_t L0, uint32_t L1>
inline void validate_wide_spec_for_batch(WideSpec sp) {
  const uint32_t s0 = spec_limbs(sp, 0);
  const uint32_t s1 = spec_limbs(sp, 1);
  if (s0 == 0 || s1 == 0) {
    throw std::invalid_argument("WideSpec has zero limb width");
  }
  if (s0 > L0 || s1 > L1) {
    throw std::overflow_error("WideSpec limb widths exceed ExactNormBatch<L0, L1> capacity");
  }
}

// ============================================================================
// Stage 3: StrippedResidual
// ============================================================================

enum class StorageLayout : uint8_t {
  AoS = 0,
  SoA = 1,
};

enum class ResidualCandidateStatus : uint8_t {
  Active = 0,
  RejectedByBound = 1,
  ZeroNorm = 2,
  LimbOverflow = 3,
};

class StrippedResidual {
 public:
  StrippedResidual(uint64_t tile_id, uint32_t limbs0, uint32_t limbs1,
                   StorageLayout layout = StorageLayout::AoS)
      : tile_id_(tile_id), limbs0_(limbs0), limbs1_(limbs1), layout_(layout) {
    if (limbs0_ == 0 || limbs1_ == 0 || limbs0_ > UINT32_MAX / 2 || limbs1_ > UINT32_MAX / 2) {
      throw std::invalid_argument("StrippedResidual requires valid positive side limb widths");
    }
    hit_offsets_[0].push_back(0ULL);
    hit_offsets_[1].push_back(0ULL);
  }

  StrippedResidual(const StrippedResidual&) = delete;
  StrippedResidual& operator=(const StrippedResidual&) = delete;

  StrippedResidual(StrippedResidual&& other) noexcept
      : tile_id_(other.tile_id_),
        limbs0_(other.limbs0_),
        limbs1_(other.limbs1_),
        layout_(other.layout_),
        candidates_(std::move(other.candidates_)),
        status_(std::move(other.status_)),
        aos_residuals_(std::move(other.aos_residuals_)),
        soa_side0_(std::move(other.soa_side0_)),
        soa_side1_(std::move(other.soa_side1_)),
        has_hits_(other.has_hits_),
        hit_offsets_(std::move(other.hit_offsets_)),
        hit_primes_(std::move(other.hit_primes_)),
        sieve_score_buffer_(std::move(other.sieve_score_buffer_)),
        raw_norm_buffer_(std::move(other.raw_norm_buffer_)),
        sieve_buffers_released_(other.sieve_buffers_released_),
        norms_released_(other.norms_released_),
        released_(other.released_) {
    other.reset_moved_from();
  }

  StrippedResidual& operator=(StrippedResidual&& other) noexcept {
    if (this != &other) {
      tile_id_ = other.tile_id_;
      limbs0_ = other.limbs0_;
      limbs1_ = other.limbs1_;
      layout_ = other.layout_;
      candidates_ = std::move(other.candidates_);
      status_ = std::move(other.status_);
      aos_residuals_ = std::move(other.aos_residuals_);
      soa_side0_ = std::move(other.soa_side0_);
      soa_side1_ = std::move(other.soa_side1_);
      has_hits_ = other.has_hits_;
      hit_offsets_ = std::move(other.hit_offsets_);
      hit_primes_ = std::move(other.hit_primes_);
      sieve_score_buffer_ = std::move(other.sieve_score_buffer_);
      raw_norm_buffer_ = std::move(other.raw_norm_buffer_);
      sieve_buffers_released_ = other.sieve_buffers_released_;
      norms_released_ = other.norms_released_;
      released_ = other.released_;
      other.reset_moved_from();
    }
    return *this;
  }

  void attach_sieve_buffer(std::vector<uint16_t> score_buf) {
    ensure_not_released();
    sieve_score_buffer_ = std::move(score_buf);
    sieve_buffers_released_ = false;
  }

  void attach_raw_norms(std::vector<uint32_t> norm_buf) {
    ensure_not_released();
    raw_norm_buffer_ = std::move(norm_buf);
    norms_released_ = false;
  }

  void release_sieve_buffers() noexcept {
    std::vector<uint16_t>().swap(sieve_score_buffer_);
    sieve_buffers_released_ = true;
  }

  void release_norms() noexcept {
    std::vector<uint32_t>().swap(raw_norm_buffer_);
    norms_released_ = true;
  }

  void assert_released() const {
    if (!sieve_buffers_released_ || !norms_released_ || !sieve_score_buffer_.empty() ||
        sieve_score_buffer_.capacity() != 0 || !raw_norm_buffer_.empty() ||
        raw_norm_buffer_.capacity() != 0) {
      throw std::logic_error(
          "StrippedResidual upstream dead buffers (sieve/norms) must be released before next stage");
    }
  }

  void release() noexcept {
    release_sieve_buffers();
    release_norms();
    std::vector<SieveCandidate>().swap(candidates_);
    std::vector<ResidualCandidateStatus>().swap(status_);
    std::vector<uint32_t>().swap(aos_residuals_);
    std::vector<uint32_t>().swap(soa_side0_);
    std::vector<uint32_t>().swap(soa_side1_);
    for (int s = 0; s < 2; ++s) {
      std::vector<uint64_t>().swap(hit_offsets_[s]);
      std::vector<uint32_t>().swap(hit_primes_[s]);
    }
    has_hits_ = false;
    released_ = true;
  }

  void push_candidate(const SieveCandidate& cand, const uint32_t* res0, uint32_t len0,
                      const uint32_t* res1, uint32_t len1,
                      ResidualCandidateStatus st = ResidualCandidateStatus::Active,
                      const std::vector<uint32_t>* hits0 = nullptr,
                      const std::vector<uint32_t>* hits1 = nullptr) {
    ensure_not_released();
    cand.validate();
    if (cand.tile_id != tile_id_) {
      throw std::invalid_argument("StrippedResidual candidate tile_id mismatch");
    }
    if ((len0 > 0 && res0 == nullptr) || (len1 > 0 && res1 == nullptr)) {
      throw std::invalid_argument("StrippedResidual received null residual pointer");
    }
    for (uint32_t i = limbs0_; i < len0; ++i) {
      if (res0[i] != 0u) {
        throw std::overflow_error("StrippedResidual side 0 exceeds limbs0");
      }
    }
    for (uint32_t i = limbs1_; i < len1; ++i) {
      if (res1[i] != 0u) {
        throw std::overflow_error("StrippedResidual side 1 exceeds limbs1");
      }
    }
    const bool providing_hits = (hits0 != nullptr || hits1 != nullptr);
    if (candidates_.empty()) {
      has_hits_ = providing_hits;
    } else if (providing_hits != has_hits_) {
      throw std::logic_error("StrippedResidual mixed hit-certificate presence within batch");
    }
    if (has_hits_) {
      const std::array<const std::vector<uint32_t>*, 2> hs{hits0, hits1};
      for (int s = 0; s < 2; ++s) {
        if (hs[s] != nullptr) {
          for (uint32_t p : *hs[s]) {
            if (p < 2u) {
              throw std::invalid_argument("StrippedResidual hit prime must be >= 2");
            }
          }
          hit_primes_[s].insert(hit_primes_[s].end(), hs[s]->begin(), hs[s]->end());
        }
        hit_offsets_[s].push_back(static_cast<uint64_t>(hit_primes_[s].size()));
      }
    }

    const size_t idx = candidates_.size();
    candidates_.push_back(cand);
    status_.push_back(st);

    const uint32_t copy0 = std::min(len0, limbs0_);
    const uint32_t copy1 = std::min(len1, limbs1_);
    if (layout_ == StorageLayout::AoS) {
      const size_t stride = static_cast<size_t>(limbs0_) + static_cast<size_t>(limbs1_);
      const size_t base = aos_residuals_.size();
      aos_residuals_.resize(base + stride, 0u);
      for (uint32_t i = 0; i < copy0; ++i) aos_residuals_[base + i] = res0[i];
      for (uint32_t i = 0; i < copy1; ++i) aos_residuals_[base + limbs0_ + i] = res1[i];
    } else {
      const size_t new_count = idx + 1;
      std::vector<uint32_t> next0(
          detail::checked_mul_size(new_count, limbs0_, "StrippedResidual SoA side0 overflow"), 0u);
      std::vector<uint32_t> next1(
          detail::checked_mul_size(new_count, limbs1_, "StrippedResidual SoA side1 overflow"), 0u);
      for (uint32_t k = 0; k < limbs0_; ++k) {
        for (size_t j = 0; j < idx; ++j) {
          next0[static_cast<size_t>(k) * new_count + j] = soa_side0_[static_cast<size_t>(k) * idx + j];
        }
        next0[static_cast<size_t>(k) * new_count + idx] = (k < copy0) ? res0[k] : 0u;
      }
      for (uint32_t k = 0; k < limbs1_; ++k) {
        for (size_t j = 0; j < idx; ++j) {
          next1[static_cast<size_t>(k) * new_count + j] = soa_side1_[static_cast<size_t>(k) * idx + j];
        }
        next1[static_cast<size_t>(k) * new_count + idx] = (k < copy1) ? res1[k] : 0u;
      }
      soa_side0_ = std::move(next0);
      soa_side1_ = std::move(next1);
    }
  }

  void convert_layout(StorageLayout target) {
    ensure_not_released();
    if (target == layout_) return;
    const size_t n = candidates_.size();
    const size_t stride = static_cast<size_t>(limbs0_) + static_cast<size_t>(limbs1_);
    if (target == StorageLayout::SoA) {
      std::vector<uint32_t> s0(detail::checked_mul_size(n, limbs0_, "SoA side0 overflow"), 0u);
      std::vector<uint32_t> s1(detail::checked_mul_size(n, limbs1_, "SoA side1 overflow"), 0u);
      for (size_t i = 0; i < n; ++i) {
        const uint32_t* row = aos_residuals_.data() + i * stride;
        for (uint32_t k = 0; k < limbs0_; ++k) s0[static_cast<size_t>(k) * n + i] = row[k];
        for (uint32_t k = 0; k < limbs1_; ++k) s1[static_cast<size_t>(k) * n + i] = row[limbs0_ + k];
      }
      soa_side0_ = std::move(s0);
      soa_side1_ = std::move(s1);
      std::vector<uint32_t>().swap(aos_residuals_);
    } else {
      std::vector<uint32_t> aos(detail::checked_mul_size(n, stride, "AoS overflow"), 0u);
      for (size_t i = 0; i < n; ++i) {
        uint32_t* row = aos.data() + i * stride;
        for (uint32_t k = 0; k < limbs0_; ++k) row[k] = soa_side0_[static_cast<size_t>(k) * n + i];
        for (uint32_t k = 0; k < limbs1_; ++k)
          row[limbs0_ + k] = soa_side1_[static_cast<size_t>(k) * n + i];
      }
      aos_residuals_ = std::move(aos);
      std::vector<uint32_t>().swap(soa_side0_);
      std::vector<uint32_t>().swap(soa_side1_);
    }
    layout_ = target;
  }

  [[nodiscard]] std::vector<uint32_t> read_side_limbs(size_t idx, int side) const {
    ensure_not_released();
    if (idx >= candidates_.size()) {
      throw std::out_of_range("StrippedResidual candidate index out of range");
    }
    if (side != 0 && side != 1) {
      throw std::invalid_argument("StrippedResidual side must be 0 or 1");
    }
    const uint32_t L = (side == 0) ? limbs0_ : limbs1_;
    std::vector<uint32_t> out(L, 0u);
    if (layout_ == StorageLayout::AoS) {
      const size_t stride = static_cast<size_t>(limbs0_) + static_cast<size_t>(limbs1_);
      const uint32_t* base = aos_residuals_.data() + idx * stride + (side == 0 ? 0u : limbs0_);
      for (uint32_t k = 0; k < L; ++k) out[k] = base[k];
    } else {
      const size_t n = candidates_.size();
      const auto& buf = (side == 0) ? soa_side0_ : soa_side1_;
      for (uint32_t k = 0; k < L; ++k) out[k] = buf[static_cast<size_t>(k) * n + idx];
    }
    return out;
  }

  void validate() const {
    ensure_not_released();
    if (limbs0_ == 0 || limbs1_ == 0) {
      throw std::logic_error("StrippedResidual invalid limb widths");
    }
    const size_t n = candidates_.size();
    if (status_.size() != n) {
      throw std::logic_error("StrippedResidual status count mismatch");
    }
    if (layout_ == StorageLayout::AoS) {
      const size_t stride = static_cast<size_t>(limbs0_) + static_cast<size_t>(limbs1_);
      if (aos_residuals_.size() != n * stride || !soa_side0_.empty() || !soa_side1_.empty()) {
        throw std::logic_error("StrippedResidual AoS storage invariant violated");
      }
    } else {
      if (soa_side0_.size() != n * limbs0_ || soa_side1_.size() != n * limbs1_ ||
          !aos_residuals_.empty()) {
        throw std::logic_error("StrippedResidual SoA storage invariant violated");
      }
    }
    for (const auto& c : candidates_) {
      c.validate();
      if (c.tile_id != tile_id_) {
        throw std::logic_error("StrippedResidual candidate tile_id mismatch");
      }
    }
    if (has_hits_) {
      for (int s = 0; s < 2; ++s) {
        const auto& off = hit_offsets_[s];
        const auto& ps = hit_primes_[s];
        if (off.size() != n + 1 || off.front() != 0ULL ||
            off.back() != static_cast<uint64_t>(ps.size()) ||
            !std::is_sorted(off.begin(), off.end())) {
          throw std::logic_error("StrippedResidual 64-bit CSR hit layout invariant violated");
        }
        for (uint32_t p : ps) {
          if (p < 2u) {
            throw std::logic_error("StrippedResidual invalid hit prime < 2");
          }
        }
      }
    }
  }

  void assert_ready_for_cofactoring() const {
    assert_released();
    validate();
  }

  [[nodiscard]] std::shared_ptr<const StrippedResidual> freeze_snapshot() && {
    assert_ready_for_cofactoring();
    return std::make_shared<const StrippedResidual>(std::move(*this));
  }

  [[nodiscard]] static StrippedResidual from_wide_batch(uint64_t tile_id, const WideBatch& wb,
                                                        StorageLayout target = StorageLayout::AoS) {
    const uint32_t l0 = wb.res_limbs[0];
    const uint32_t l1 = wb.res_limbs[1];
    if (l0 == 0 || l1 == 0) {
      throw std::invalid_argument("WideBatch has zero residual limb width");
    }
    const size_t stride = static_cast<size_t>(l0) + static_cast<size_t>(l1);
    if (wb.residuals.size() !=
        detail::checked_mul_size(wb.candidates.size(), stride, "WideBatch residual overflow")) {
      throw std::invalid_argument("WideBatch residual buffer length mismatch");
    }
    if (wb.has_hits) {
      for (int s = 0; s < 2; ++s) {
        const auto& off = wb.hit_offsets[s];
        const auto& ps = wb.hit_primes[s];
        if (off.size() != wb.candidates.size() + 1 || off.front() != 0ULL ||
            off.back() != static_cast<uint64_t>(ps.size()) ||
            !std::is_sorted(off.begin(), off.end())) {
          throw std::invalid_argument("WideBatch CSR hit layout invalid");
        }
      }
    }
    StrippedResidual sr(tile_id, l0, l1, StorageLayout::AoS);
    sr.has_hits_ = wb.has_hits;
    for (size_t i = 0; i < wb.candidates.size(); ++i) {
      const SieveCandidate cand = SieveCandidate::from_candidate(tile_id, wb.candidates[i]);
      const uint32_t* row = wb.residuals.data() + i * stride;
      if (wb.has_hits) {
        std::vector<uint32_t> h0(
            wb.hit_primes[0].begin() + static_cast<std::ptrdiff_t>(wb.hit_offsets[0][i]),
            wb.hit_primes[0].begin() + static_cast<std::ptrdiff_t>(wb.hit_offsets[0][i + 1]));
        std::vector<uint32_t> h1(
            wb.hit_primes[1].begin() + static_cast<std::ptrdiff_t>(wb.hit_offsets[1][i]),
            wb.hit_primes[1].begin() + static_cast<std::ptrdiff_t>(wb.hit_offsets[1][i + 1]));
        sr.push_candidate(cand, row, l0, row + l0, l1, ResidualCandidateStatus::Active, &h0, &h1);
      } else {
        sr.push_candidate(cand, row, l0, row + l0, l1, ResidualCandidateStatus::Active);
      }
    }
    if (target != StorageLayout::AoS) {
      sr.convert_layout(target);
    }
    return sr;
  }

  [[nodiscard]] uint64_t tile_id() const noexcept { return tile_id_; }
  [[nodiscard]] uint32_t limbs0() const noexcept { return limbs0_; }
  [[nodiscard]] uint32_t limbs1() const noexcept { return limbs1_; }
  [[nodiscard]] StorageLayout layout() const noexcept { return layout_; }
  [[nodiscard]] size_t size() const noexcept { return candidates_.size(); }
  [[nodiscard]] bool empty() const noexcept { return candidates_.empty(); }
  [[nodiscard]] bool has_hits() const noexcept { return has_hits_; }
  [[nodiscard]] bool is_released() const noexcept { return released_; }
  [[nodiscard]] bool sieve_buffers_released() const noexcept { return sieve_buffers_released_; }
  [[nodiscard]] bool norms_released() const noexcept { return norms_released_; }
  [[nodiscard]] size_t sieve_buffer_capacity() const noexcept {
    return sieve_score_buffer_.capacity();
  }
  [[nodiscard]] size_t raw_norm_buffer_capacity() const noexcept {
    return raw_norm_buffer_.capacity();
  }
  [[nodiscard]] const std::vector<SieveCandidate>& candidates() const noexcept {
    return candidates_;
  }
  [[nodiscard]] const std::vector<ResidualCandidateStatus>& statuses() const noexcept {
    return status_;
  }
  [[nodiscard]] const std::array<std::vector<uint64_t>, 2>& hit_offsets() const noexcept {
    return hit_offsets_;
  }
  [[nodiscard]] const std::array<std::vector<uint32_t>, 2>& hit_primes() const noexcept {
    return hit_primes_;
  }
  [[nodiscard]] const std::vector<uint32_t>& aos_residuals() const noexcept {
    return aos_residuals_;
  }
  [[nodiscard]] const std::vector<uint32_t>& soa_side0() const noexcept { return soa_side0_; }
  [[nodiscard]] const std::vector<uint32_t>& soa_side1() const noexcept { return soa_side1_; }

 private:
  void ensure_not_released() const {
    if (released_) {
      throw std::logic_error("StrippedResidual accessed after release or move");
    }
  }

  void reset_moved_from() noexcept {
    tile_id_ = 0;
    limbs0_ = 0;
    limbs1_ = 0;
    layout_ = StorageLayout::AoS;
    std::vector<SieveCandidate>().swap(candidates_);
    std::vector<ResidualCandidateStatus>().swap(status_);
    std::vector<uint32_t>().swap(aos_residuals_);
    std::vector<uint32_t>().swap(soa_side0_);
    std::vector<uint32_t>().swap(soa_side1_);
    for (int s = 0; s < 2; ++s) {
      std::vector<uint64_t>().swap(hit_offsets_[s]);
      std::vector<uint32_t>().swap(hit_primes_[s]);
    }
    std::vector<uint16_t>().swap(sieve_score_buffer_);
    std::vector<uint32_t>().swap(raw_norm_buffer_);
    has_hits_ = false;
    sieve_buffers_released_ = true;
    norms_released_ = true;
    released_ = true;
  }

  uint64_t tile_id_ = 0;
  uint32_t limbs0_ = 0;
  uint32_t limbs1_ = 0;
  StorageLayout layout_ = StorageLayout::AoS;
  std::vector<SieveCandidate> candidates_;
  std::vector<ResidualCandidateStatus> status_;
  std::vector<uint32_t> aos_residuals_;
  std::vector<uint32_t> soa_side0_;
  std::vector<uint32_t> soa_side1_;
  bool has_hits_ = false;
  std::array<std::vector<uint64_t>, 2> hit_offsets_;
  std::array<std::vector<uint32_t>, 2> hit_primes_;
  std::vector<uint16_t> sieve_score_buffer_;
  std::vector<uint32_t> raw_norm_buffer_;
  bool sieve_buffers_released_ = false;
  bool norms_released_ = false;
  bool released_ = false;
};

// ============================================================================
// Stage 4: CofactorStatus, CofactorCertificate, CofactorBatch64, CofactorBatch128
// ============================================================================

enum class CofactorStatus : uint8_t {
  PENDING = 0,
  WIDE_PENDING = 1,
  ACCEPTED = 2,
  REJECT = 3,
  CPU_FALLBACK = 4,
  ARITH_ERROR = 5,
};

[[nodiscard]] constexpr bool is_terminal_cofactor_status(CofactorStatus s) noexcept {
  return s == CofactorStatus::ACCEPTED || s == CofactorStatus::REJECT ||
         s == CofactorStatus::ARITH_ERROR;
}

// Strict acyclic cofactor state machine:
//   PENDING      -> WIDE_PENDING | CPU_FALLBACK | ACCEPTED | REJECT | ARITH_ERROR
//   WIDE_PENDING -> CPU_FALLBACK | ACCEPTED | REJECT | ARITH_ERROR
//   CPU_FALLBACK -> ACCEPTED | REJECT | ARITH_ERROR
//   ACCEPTED / REJECT / ARITH_ERROR -> (terminal; no outgoing transitions)
[[nodiscard]] constexpr bool valid_cofactor_transition(CofactorStatus from,
                                                       CofactorStatus to) noexcept {
  switch (from) {
    case CofactorStatus::PENDING:
      return to == CofactorStatus::WIDE_PENDING || to == CofactorStatus::CPU_FALLBACK ||
             to == CofactorStatus::ACCEPTED || to == CofactorStatus::REJECT ||
             to == CofactorStatus::ARITH_ERROR;
    case CofactorStatus::WIDE_PENDING:
      return to == CofactorStatus::CPU_FALLBACK || to == CofactorStatus::ACCEPTED ||
             to == CofactorStatus::REJECT || to == CofactorStatus::ARITH_ERROR;
    case CofactorStatus::CPU_FALLBACK:
      return to == CofactorStatus::ACCEPTED || to == CofactorStatus::REJECT ||
             to == CofactorStatus::ARITH_ERROR;
    case CofactorStatus::ACCEPTED:
    case CofactorStatus::REJECT:
    case CofactorStatus::ARITH_ERROR:
      return false;
  }
  return false;
}

[[nodiscard]] inline CofactorStatus cofactor_status_from_raw(uint32_t raw_status,
                                                             uint32_t max_factors) {
  if (raw_status == COF_STATUS_PENDING) return CofactorStatus::PENDING;
  if (raw_status == COF_STATUS_WIDE_PENDING) return CofactorStatus::WIDE_PENDING;
  if (raw_status == COF_STATUS_REJECT) return CofactorStatus::REJECT;
  if (raw_status == COF_STATUS_FALLBACK) return CofactorStatus::CPU_FALLBACK;
  if (raw_status == COF_STATUS_ARITH_ERROR) return CofactorStatus::ARITH_ERROR;
  if (raw_status <= max_factors) return CofactorStatus::ACCEPTED;
  throw std::invalid_argument("unknown or out-of-range raw GPU cofactor status");
}

struct CofactorCertificate {
  std::vector<uint64_t> factors;
  uint32_t max_factors = 0;         // 0 = unconstrained
  uint64_t large_prime_bound = 0;   // 0 = unconstrained

  [[nodiscard]] bool verify_product_u64(uint64_t residual) const noexcept {
    if (residual == 0) return false;
    if (max_factors != 0 && factors.size() > max_factors) return false;
    uint64_t prod = 1;
    for (uint64_t p : factors) {
      if (p < 2 || !prime(p)) return false;
      if (large_prime_bound != 0 && p > large_prime_bound) return false;
      if (prod > std::numeric_limits<uint64_t>::max() / p) return false;
      prod *= p;
    }
    return prod == residual;
  }

  [[nodiscard]] bool verify_product_u128(uint64_t lo, uint64_t hi) const noexcept {
    if (lo == 0 && hi == 0) return false;
    if (max_factors != 0 && factors.size() > max_factors) return false;
    uint64_t p_lo = 1;
    uint64_t p_hi = 0;
    for (uint64_t f : factors) {
      if (f < 2 || !prime(f)) return false;
      if (large_prime_bound != 0 && f > large_prime_bound) return false;
      const uint64_t lo_lo = p_lo * f;
      const uint64_t lo_hi = high_mul(p_lo, f);
      const uint64_t hi_lo = p_hi * f;
      const uint64_t hi_hi = high_mul(p_hi, f);
      if (hi_hi != 0) return false;
      const uint64_t next_hi = hi_lo + lo_hi;
      if (next_hi < hi_lo) return false;
      p_lo = lo_lo;
      p_hi = next_hi;
    }
    return p_lo == lo && p_hi == hi;
  }
};

struct CofactorEntry64 {
  SieveCandidate candidate;
  uint8_t side = 0;
  uint64_t residual = 0;
  CofactorStatus status = CofactorStatus::PENDING;
  CofactorCertificate cert;
};

class CofactorBatch64 {
 public:
  static constexpr uint32_t kMinLimbs = 1;
  static constexpr uint32_t kMaxLimbs = 2;
  static constexpr uint32_t kMaxBits = 64;

  explicit CofactorBatch64(uint64_t tile_id = 0) noexcept : tile_id_(tile_id), released_(false) {}

  CofactorBatch64(const CofactorBatch64&) = delete;
  CofactorBatch64& operator=(const CofactorBatch64&) = delete;

  CofactorBatch64(CofactorBatch64&& other) noexcept
      : tile_id_(other.tile_id_), entries_(std::move(other.entries_)), released_(other.released_) {
    other.reset_moved_from();
  }

  CofactorBatch64& operator=(CofactorBatch64&& other) noexcept {
    if (this != &other) {
      tile_id_ = other.tile_id_;
      entries_ = std::move(other.entries_);
      released_ = other.released_;
      other.reset_moved_from();
    }
    return *this;
  }

  size_t add_from_limbs(const SieveCandidate& cand, uint8_t side, const uint32_t* limbs,
                        uint32_t num_limbs) {
    ensure_not_released();
    cand.validate();
    if (cand.tile_id != tile_id_) {
      throw std::invalid_argument("CofactorBatch64 candidate tile_id mismatch");
    }
    if (side > 1u) {
      throw std::invalid_argument("CofactorBatch64 side must be 0 or 1");
    }
    if (num_limbs == 0 || limbs == nullptr) {
      throw std::invalid_argument("CofactorBatch64 requires non-empty limb input");
    }
    for (uint32_t i = kMaxLimbs; i < num_limbs; ++i) {
      if (limbs[i] != 0u) {
        throw std::overflow_error("residual exceeds CofactorBatch64 capacity (> 2 limbs / 64 bits)");
      }
    }
    const uint64_t lo = limbs[0];
    const uint64_t hi = (num_limbs > 1) ? static_cast<uint64_t>(limbs[1]) : 0ULL;
    const uint64_t residual = (hi << 32) | lo;
    if (residual == 0) {
      throw std::invalid_argument("CofactorBatch64 requires non-zero residual");
    }
    entries_.push_back(CofactorEntry64{cand, side, residual, CofactorStatus::PENDING, {}});
    return entries_.size() - 1;
  }

  void transition(size_t idx, CofactorStatus next_status, CofactorCertificate cert = {}) {
    ensure_not_released();
    if (idx >= entries_.size()) {
      throw std::out_of_range("CofactorBatch64 entry index out of range");
    }
    CofactorEntry64& e = entries_[idx];
    if (!valid_cofactor_transition(e.status, next_status)) {
      throw std::logic_error("illegal CofactorStatus transition in CofactorBatch64");
    }
    if (next_status == CofactorStatus::ACCEPTED) {
      if (!cert.verify_product_u64(e.residual)) {
        throw std::invalid_argument("CofactorBatch64 ACCEPTED certificate failed exact 64-bit check");
      }
      std::sort(cert.factors.begin(), cert.factors.end());
      e.cert = std::move(cert);
    } else if (next_status == CofactorStatus::REJECT ||
               next_status == CofactorStatus::ARITH_ERROR) {
      e.cert = CofactorCertificate{};
    }
    e.status = next_status;
  }

  void assert_no_arith_errors() const {
    ensure_not_released();
    for (const auto& e : entries_) {
      if (e.status == CofactorStatus::ARITH_ERROR) {
        throw std::logic_error("CofactorBatch64 contains ARITH_ERROR (must not be swallowed)");
      }
    }
  }

  void assert_all_resolved() const {
    assert_no_arith_errors();
    for (const auto& e : entries_) {
      if (e.status == CofactorStatus::PENDING || e.status == CofactorStatus::WIDE_PENDING) {
        throw std::logic_error("CofactorBatch64 still has PENDING/WIDE_PENDING entries");
      }
    }
  }

  [[nodiscard]] size_t count_status(CofactorStatus s) const noexcept {
    size_t n = 0;
    for (const auto& e : entries_) {
      if (e.status == s) ++n;
    }
    return n;
  }

  void release() noexcept {
    std::vector<CofactorEntry64>().swap(entries_);
    released_ = true;
  }

  void assert_released() const {
    if (!released_ || !entries_.empty() || entries_.capacity() != 0) {
      throw std::logic_error("CofactorBatch64 buffers were not released");
    }
  }

  [[nodiscard]] std::shared_ptr<const CofactorBatch64> freeze_snapshot() && {
    ensure_not_released();
    return std::make_shared<const CofactorBatch64>(std::move(*this));
  }

  [[nodiscard]] uint64_t tile_id() const noexcept { return tile_id_; }
  [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
  [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
  [[nodiscard]] bool is_released() const noexcept { return released_; }
  [[nodiscard]] const CofactorEntry64& entry(size_t idx) const {
    ensure_not_released();
    if (idx >= entries_.size()) {
      throw std::out_of_range("CofactorBatch64 entry index out of range");
    }
    return entries_[idx];
  }
  [[nodiscard]] const std::vector<CofactorEntry64>& entries() const noexcept { return entries_; }

 private:
  void ensure_not_released() const {
    if (released_) {
      throw std::logic_error("CofactorBatch64 accessed after release or move");
    }
  }

  void reset_moved_from() noexcept {
    tile_id_ = 0;
    std::vector<CofactorEntry64>().swap(entries_);
    released_ = true;
  }

  uint64_t tile_id_ = 0;
  std::vector<CofactorEntry64> entries_;
  bool released_ = false;
};

struct CofactorEntry128 {
  SieveCandidate candidate;
  uint8_t side = 0;
  uint64_t residual_lo = 0;
  uint64_t residual_hi = 0;
  CofactorStatus status = CofactorStatus::WIDE_PENDING;
  CofactorCertificate cert;
};

class CofactorBatch128 {
 public:
  static constexpr uint32_t kMinLimbs = 3;
  static constexpr uint32_t kMaxLimbs = 4;
  static constexpr uint32_t kMaxBits = 128;

  explicit CofactorBatch128(uint64_t tile_id = 0) noexcept : tile_id_(tile_id), released_(false) {}

  CofactorBatch128(const CofactorBatch128&) = delete;
  CofactorBatch128& operator=(const CofactorBatch128&) = delete;

  CofactorBatch128(CofactorBatch128&& other) noexcept
      : tile_id_(other.tile_id_), entries_(std::move(other.entries_)), released_(other.released_) {
    other.reset_moved_from();
  }

  CofactorBatch128& operator=(CofactorBatch128&& other) noexcept {
    if (this != &other) {
      tile_id_ = other.tile_id_;
      entries_ = std::move(other.entries_);
      released_ = other.released_;
      other.reset_moved_from();
    }
    return *this;
  }

  size_t add_from_limbs(const SieveCandidate& cand, uint8_t side, const uint32_t* limbs,
                        uint32_t num_limbs) {
    ensure_not_released();
    cand.validate();
    if (cand.tile_id != tile_id_) {
      throw std::invalid_argument("CofactorBatch128 candidate tile_id mismatch");
    }
    if (side > 1u) {
      throw std::invalid_argument("CofactorBatch128 side must be 0 or 1");
    }
    if (num_limbs < kMinLimbs || limbs == nullptr) {
      throw std::invalid_argument("CofactorBatch128 requires 3..4 limb residual input");
    }
    for (uint32_t i = kMaxLimbs; i < num_limbs; ++i) {
      if (limbs[i] != 0u) {
        throw std::overflow_error(
            "residual exceeds CofactorBatch128 capacity (> 4 limbs / 128 bits)");
      }
    }
    const uint64_t lo = (static_cast<uint64_t>(limbs[1]) << 32) | static_cast<uint64_t>(limbs[0]);
    const uint64_t hi_lo = static_cast<uint64_t>(limbs[2]);
    const uint64_t hi_hi = (num_limbs > 3) ? static_cast<uint64_t>(limbs[3]) : 0ULL;
    const uint64_t hi = (hi_hi << 32) | hi_lo;
    if (hi == 0) {
      throw std::invalid_argument(
          "CofactorBatch128 requires 3..4 limbs (65..128-bit residual); route <=64-bit to CofactorBatch64");
    }
    entries_.push_back(CofactorEntry128{cand, side, lo, hi, CofactorStatus::WIDE_PENDING, {}});
    return entries_.size() - 1;
  }

  void transition(size_t idx, CofactorStatus next_status, CofactorCertificate cert = {}) {
    ensure_not_released();
    if (idx >= entries_.size()) {
      throw std::out_of_range("CofactorBatch128 entry index out of range");
    }
    CofactorEntry128& e = entries_[idx];
    if (!valid_cofactor_transition(e.status, next_status)) {
      throw std::logic_error("illegal CofactorStatus transition in CofactorBatch128");
    }
    if (next_status == CofactorStatus::ACCEPTED) {
      if (!cert.verify_product_u128(e.residual_lo, e.residual_hi)) {
        throw std::invalid_argument(
            "CofactorBatch128 ACCEPTED certificate failed exact 128-bit check");
      }
      std::sort(cert.factors.begin(), cert.factors.end());
      e.cert = std::move(cert);
    } else if (next_status == CofactorStatus::REJECT ||
               next_status == CofactorStatus::ARITH_ERROR) {
      e.cert = CofactorCertificate{};
    }
    e.status = next_status;
  }

  void assert_no_arith_errors() const {
    ensure_not_released();
    for (const auto& e : entries_) {
      if (e.status == CofactorStatus::ARITH_ERROR) {
        throw std::logic_error("CofactorBatch128 contains ARITH_ERROR (must not be swallowed)");
      }
    }
  }

  void assert_all_resolved() const {
    assert_no_arith_errors();
    for (const auto& e : entries_) {
      if (e.status == CofactorStatus::PENDING || e.status == CofactorStatus::WIDE_PENDING) {
        throw std::logic_error("CofactorBatch128 still has PENDING/WIDE_PENDING entries");
      }
    }
  }

  [[nodiscard]] size_t count_status(CofactorStatus s) const noexcept {
    size_t n = 0;
    for (const auto& e : entries_) {
      if (e.status == s) ++n;
    }
    return n;
  }

  void release() noexcept {
    std::vector<CofactorEntry128>().swap(entries_);
    released_ = true;
  }

  void assert_released() const {
    if (!released_ || !entries_.empty() || entries_.capacity() != 0) {
      throw std::logic_error("CofactorBatch128 buffers were not released");
    }
  }

  [[nodiscard]] std::shared_ptr<const CofactorBatch128> freeze_snapshot() && {
    ensure_not_released();
    return std::make_shared<const CofactorBatch128>(std::move(*this));
  }

  [[nodiscard]] uint64_t tile_id() const noexcept { return tile_id_; }
  [[nodiscard]] size_t size() const noexcept { return entries_.size(); }
  [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
  [[nodiscard]] bool is_released() const noexcept { return released_; }
  [[nodiscard]] const CofactorEntry128& entry(size_t idx) const {
    ensure_not_released();
    if (idx >= entries_.size()) {
      throw std::out_of_range("CofactorBatch128 entry index out of range");
    }
    return entries_[idx];
  }
  [[nodiscard]] const std::vector<CofactorEntry128>& entries() const noexcept { return entries_; }

 private:
  void ensure_not_released() const {
    if (released_) {
      throw std::logic_error("CofactorBatch128 accessed after release or move");
    }
  }

  void reset_moved_from() noexcept {
    tile_id_ = 0;
    std::vector<CofactorEntry128>().swap(entries_);
    released_ = true;
  }

  uint64_t tile_id_ = 0;
  std::vector<CofactorEntry128> entries_;
  bool released_ = false;
};

// ============================================================================
// Stage 5: VerifiedRelation & Canonical Exact-Dedup Union (#41)
// ============================================================================

class VerifiedRelation {
 public:
  using CpuVerifierHook =
      std::function<bool(const CanonicalRelationKey&, const std::array<std::vector<uint64_t>, 2>&)>;

  [[nodiscard]] static bool verify_factors_match_norm_limbs(const std::vector<uint64_t>& factors,
                                                            const uint32_t* norm_limbs,
                                                            uint32_t num_limbs) {
    if (norm_limbs == nullptr && num_limbs > 0) return false;
    uint32_t eff = num_limbs;
    while (eff > 0 && norm_limbs[eff - 1] == 0u) --eff;
    if (eff == 0) return false;
    std::vector<uint32_t> prod{1u};
    for (uint64_t p : factors) {
      if (p < 2 || !prime(p)) return false;
      detail::big_limbs_mul_u64(prod, p);
      if (prod.size() > eff) return false;
    }
    if (prod.size() != eff) return false;
    for (uint32_t i = 0; i < eff; ++i) {
      if (prod[i] != norm_limbs[i]) return false;
    }
    return true;
  }

  [[nodiscard]] static VerifiedRelation create(int64_t a, uint64_t b,
                                               std::array<std::vector<uint64_t>, 2> factors,
                                               const CpuVerifierHook& cpu_verifier,
                                               uint64_t origin_tile_id = 0) {
    CanonicalRelationKey key{a, b};
    key.validate();
    if (!cpu_verifier) {
      throw std::invalid_argument(
          "VerifiedRelation requires a non-null independent CPU verification hook");
    }
    for (int s = 0; s < 2; ++s) {
      for (uint64_t p : factors[s]) {
        if (p < 2 || !prime(p)) {
          throw std::invalid_argument("VerifiedRelation received non-prime factor");
        }
      }
      std::sort(factors[s].begin(), factors[s].end());
    }
    if (!cpu_verifier(key, factors)) {
      throw std::logic_error("VerifiedRelation failed independent CPU verification");
    }
    return VerifiedRelation(key, std::move(factors), origin_tile_id);
  }

  [[nodiscard]] static VerifiedRelation from_cofactor_outcome(
      const SieveCandidate& cand, std::array<CofactorStatus, 2> side_statuses,
      std::array<std::vector<uint64_t>, 2> factors, const CpuVerifierHook& cpu_verifier) {
    cand.validate();
    for (int s = 0; s < 2; ++s) {
      switch (side_statuses[s]) {
        case CofactorStatus::ARITH_ERROR:
          throw std::logic_error(
              "CofactorStatus::ARITH_ERROR cannot cross into VerifiedRelation (never swallowed)");
        case CofactorStatus::PENDING:
        case CofactorStatus::WIDE_PENDING:
          throw std::logic_error(
              "CofactorStatus::PENDING/WIDE_PENDING cannot cross into VerifiedRelation");
        case CofactorStatus::CPU_FALLBACK:
          throw std::logic_error(
              "unresolved CofactorStatus::CPU_FALLBACK must finish as ACCEPTED before VerifiedRelation");
        case CofactorStatus::REJECT:
          throw std::invalid_argument("CofactorStatus::REJECT cannot cross into VerifiedRelation");
        case CofactorStatus::ACCEPTED:
          break;
      }
    }
    return create(cand.a, cand.b, std::move(factors), cpu_verifier, cand.tile_id);
  }

  [[nodiscard]] CanonicalRelationKey key() const noexcept { return key_; }
  [[nodiscard]] int64_t a() const noexcept { return key_.a; }
  [[nodiscard]] uint64_t b() const noexcept { return key_.b; }
  [[nodiscard]] uint64_t origin_tile_id() const noexcept { return origin_tile_id_; }
  [[nodiscard]] const std::array<std::vector<uint64_t>, 2>& factors() const noexcept {
    return factors_;
  }
  [[nodiscard]] const std::vector<uint64_t>& side_factors(int side) const {
    if (side != 0 && side != 1) {
      throw std::invalid_argument("VerifiedRelation side must be 0 or 1");
    }
    return factors_[side];
  }

  [[nodiscard]] bool canonical_equal(const VerifiedRelation& o) const noexcept {
    return key_ == o.key_ && factors_ == o.factors_;
  }

  [[nodiscard]] bool operator==(const VerifiedRelation& o) const noexcept {
    return canonical_equal(o);
  }
  [[nodiscard]] bool operator!=(const VerifiedRelation& o) const noexcept { return !(*this == o); }
  [[nodiscard]] bool operator<(const VerifiedRelation& o) const noexcept {
    if (key_ != o.key_) return key_ < o.key_;
    return factors_ < o.factors_;
  }

 private:
  VerifiedRelation(CanonicalRelationKey key, std::array<std::vector<uint64_t>, 2> factors,
                   uint64_t origin_tile_id) noexcept
      : key_(key), origin_tile_id_(origin_tile_id), factors_(std::move(factors)) {}

  CanonicalRelationKey key_;
  uint64_t origin_tile_id_ = 0;
  std::array<std::vector<uint64_t>, 2> factors_;
};

// Exact-dedup canonical union (#41): invariant under tile/chunk/worker reordering,
// chunk splitting, failure retries, and resume. Conflicting prime factorizations
// for the same canonical (a, b) key are rejected loudly.
[[nodiscard]] inline std::vector<VerifiedRelation> canonical_union(
    const std::vector<std::vector<VerifiedRelation>>& shards) {
  std::vector<VerifiedRelation> flat;
  size_t total = 0;
  for (const auto& shard : shards) {
    total += shard.size();
  }
  flat.reserve(total);
  for (const auto& shard : shards) {
    for (const auto& rel : shard) {
      flat.push_back(rel);
    }
  }
  std::sort(flat.begin(), flat.end(), [](const VerifiedRelation& lhs, const VerifiedRelation& rhs) {
    if (lhs.key() != rhs.key()) return lhs.key() < rhs.key();
    return lhs.origin_tile_id() < rhs.origin_tile_id();
  });
  std::vector<VerifiedRelation> out;
  out.reserve(flat.size());
  for (auto& rel : flat) {
    if (out.empty() || out.back().key() != rel.key()) {
      out.push_back(std::move(rel));
    } else if (out.back().factors() != rel.factors()) {
      throw std::logic_error(
          "canonical_union detected conflicting prime factorizations for identical (a, b) key");
    }
  }
  return out;
}

[[nodiscard]] inline std::vector<VerifiedRelation> canonical_union(
    const std::vector<VerifiedRelation>& relations) {
  return canonical_union(std::vector<std::vector<VerifiedRelation>>{relations});
}

// ============================================================================
// Stage 6a: BitPackedVector
// ============================================================================

class BitPackedVector {
 public:
  explicit BitPackedVector(uint64_t bit_length = 0)
      : bit_length_(bit_length),
        words_(detail::checked_u64_to_size(expected_word_count(bit_length),
                                           "BitPackedVector word count overflow"),
               0ULL) {}

  [[nodiscard]] static constexpr uint64_t expected_word_count(uint64_t bit_length) noexcept {
    return bit_length == 0 ? 0ULL : ((bit_length - 1ULL) / 64ULL) + 1ULL;
  }

  [[nodiscard]] static constexpr uint64_t tail_mask_for(uint64_t bit_length) noexcept {
    const uint64_t rem = bit_length & 63ULL;
    return rem == 0 ? ~uint64_t(0) : ((uint64_t(1) << rem) - 1ULL);
  }

  [[nodiscard]] static BitPackedVector from_words(uint64_t bit_length, std::vector<uint64_t> words) {
    BitPackedVector v;
    v.bit_length_ = bit_length;
    v.words_ = std::move(words);
    v.validate();
    return v;
  }

  void validate() const {
    if (released_) {
      throw std::logic_error("BitPackedVector accessed after release");
    }
    const uint64_t expected = expected_word_count(bit_length_);
    if (static_cast<uint64_t>(words_.size()) != expected) {
      throw std::logic_error("BitPackedVector word count does not match bit_length");
    }
    if (!words_.empty()) {
      const uint64_t mask = tail_mask_for(bit_length_);
      if ((words_.back() & ~mask) != 0ULL) {
        throw std::logic_error("BitPackedVector tail-bit zeroing invariant violated");
      }
    }
  }

  [[nodiscard]] uint64_t bit_length() const noexcept { return bit_length_; }
  [[nodiscard]] size_t word_count() const noexcept { return words_.size(); }
  [[nodiscard]] const std::vector<uint64_t>& words() const noexcept { return words_; }
  [[nodiscard]] bool is_released() const noexcept { return released_; }

  [[nodiscard]] bool get(uint64_t idx) const {
    if (released_) {
      throw std::logic_error("BitPackedVector accessed after release");
    }
    if (idx >= bit_length_) {
      throw std::out_of_range("BitPackedVector bit index out of range");
    }
    return ((words_[static_cast<size_t>(idx >> 6)] >> (idx & 63ULL)) & 1ULL) != 0ULL;
  }

  void set(uint64_t idx, bool value = true) {
    if (released_) {
      throw std::logic_error("BitPackedVector accessed after release");
    }
    if (idx >= bit_length_) {
      throw std::out_of_range("BitPackedVector bit index out of range");
    }
    const size_t w = static_cast<size_t>(idx >> 6);
    const uint64_t mask = uint64_t(1) << (idx & 63ULL);
    if (value) {
      words_[w] |= mask;
    } else {
      words_[w] &= ~mask;
    }
  }

  void flip(uint64_t idx) {
    if (released_) {
      throw std::logic_error("BitPackedVector accessed after release");
    }
    if (idx >= bit_length_) {
      throw std::out_of_range("BitPackedVector bit index out of range");
    }
    words_[static_cast<size_t>(idx >> 6)] ^= (uint64_t(1) << (idx & 63ULL));
  }

  [[nodiscard]] bool is_zero() const noexcept {
    for (uint64_t w : words_) {
      if (w != 0ULL) return false;
    }
    return true;
  }

  [[nodiscard]] uint64_t popcount() const noexcept {
    uint64_t total = 0;
    for (uint64_t w : words_) {
      total += detail::popcount64(w);
    }
    return total;
  }

  void xor_inplace(const BitPackedVector& rhs) {
    validate();
    rhs.validate();
    if (bit_length_ != rhs.bit_length_) {
      throw std::invalid_argument("BitPackedVector::xor_inplace bit_length mismatch");
    }
    for (size_t i = 0; i < words_.size(); ++i) {
      words_[i] ^= rhs.words_[i];
    }
  }

  [[nodiscard]] bool dot_gf2(const BitPackedVector& rhs) const {
    validate();
    rhs.validate();
    if (bit_length_ != rhs.bit_length_) {
      throw std::invalid_argument("BitPackedVector::dot_gf2 bit_length mismatch");
    }
    uint64_t acc = 0;
    for (size_t i = 0; i < words_.size(); ++i) {
      acc ^= (words_[i] & rhs.words_[i]);
    }
    return detail::parity64(acc);
  }

  void release() noexcept {
    std::vector<uint64_t>().swap(words_);
    bit_length_ = 0;
    released_ = true;
  }

  void assert_released() const {
    if (!released_ || !words_.empty() || words_.capacity() != 0 || bit_length_ != 0) {
      throw std::logic_error("BitPackedVector buffers were not released");
    }
  }

  [[nodiscard]] bool operator==(const BitPackedVector& o) const noexcept {
    return released_ == o.released_ && bit_length_ == o.bit_length_ && words_ == o.words_;
  }
  [[nodiscard]] bool operator!=(const BitPackedVector& o) const noexcept { return !(*this == o); }

 private:
  uint64_t bit_length_ = 0;
  std::vector<uint64_t> words_;
  bool released_ = false;
};

// ============================================================================
// Stage 6b: GF2SparseMatrix (64-bit CSR + External-Memory Binary Serialization)
// ============================================================================

class GF2SparseMatrix {
 public:
  static constexpr std::array<uint8_t, 8> kMagic = {'G', 'N', 'F', 'S', 'G', 'F', '2', 'M'};
  static constexpr uint32_t kFormatVersion = 1u;
  static constexpr size_t kHeaderBytes = 8 + 4 + 4 + 8 + 8 + 8;  // 40 bytes
  static constexpr size_t kTrailerBytes = 8;                     // FNV-1a 64-bit tag

  GF2SparseMatrix() : num_rows_(0), num_cols_(0), row_offsets_{0ULL}, released_(false) {}

  GF2SparseMatrix(uint64_t num_rows, uint64_t num_cols, std::vector<uint64_t> row_offsets,
                  std::vector<uint64_t> col_indices)
      : num_rows_(num_rows),
        num_cols_(num_cols),
        row_offsets_(std::move(row_offsets)),
        col_indices_(std::move(col_indices)),
        released_(false) {
    validate();
  }

  GF2SparseMatrix(const GF2SparseMatrix&) = delete;
  GF2SparseMatrix& operator=(const GF2SparseMatrix&) = delete;

  GF2SparseMatrix(GF2SparseMatrix&& other) noexcept
      : num_rows_(other.num_rows_),
        num_cols_(other.num_cols_),
        row_offsets_(std::move(other.row_offsets_)),
        col_indices_(std::move(other.col_indices_)),
        released_(other.released_) {
    other.reset_moved_from();
  }

  GF2SparseMatrix& operator=(GF2SparseMatrix&& other) noexcept {
    if (this != &other) {
      num_rows_ = other.num_rows_;
      num_cols_ = other.num_cols_;
      row_offsets_ = std::move(other.row_offsets_);
      col_indices_ = std::move(other.col_indices_);
      released_ = other.released_;
      other.reset_moved_from();
    }
    return *this;
  }

  [[nodiscard]] static GF2SparseMatrix from_rows(uint64_t num_cols,
                                                 const std::vector<std::vector<uint64_t>>& rows,
                                                 bool reduce_mod2 = false) {
    std::vector<uint64_t> offsets;
    offsets.reserve(rows.size() + 1);
    offsets.push_back(0ULL);
    std::vector<uint64_t> cols;
    for (const auto& row : rows) {
      if (reduce_mod2) {
        std::vector<uint64_t> tmp = row;
        for (uint64_t c : tmp) {
          if (c >= num_cols) {
            throw std::out_of_range("GF2SparseMatrix column index >= num_cols");
          }
        }
        std::sort(tmp.begin(), tmp.end());
        for (size_t i = 0; i < tmp.size();) {
          size_t j = i + 1;
          while (j < tmp.size() && tmp[j] == tmp[i]) ++j;
          if (((j - i) & 1u) != 0u) {
            cols.push_back(tmp[i]);
          }
          i = j;
        }
      } else {
        for (size_t i = 0; i < row.size(); ++i) {
          if (row[i] >= num_cols) {
            throw std::out_of_range("GF2SparseMatrix column index >= num_cols");
          }
          if (i > 0 && row[i - 1] >= row[i]) {
            throw std::invalid_argument(
                "GF2SparseMatrix row column indices must be strictly sorted and unique");
          }
          cols.push_back(row[i]);
        }
      }
      offsets.push_back(static_cast<uint64_t>(cols.size()));
    }
    return GF2SparseMatrix(static_cast<uint64_t>(rows.size()), num_cols, std::move(offsets),
                           std::move(cols));
  }

  [[nodiscard]] GF2SparseMatrix clone() const {
    validate();
    return GF2SparseMatrix(num_rows_, num_cols_, row_offsets_, col_indices_);
  }

  void validate() const {
    ensure_not_released();
    if (num_rows_ == std::numeric_limits<uint64_t>::max()) {
      throw std::overflow_error("GF2SparseMatrix num_rows overflows row_offsets length");
    }
    if (static_cast<uint64_t>(row_offsets_.size()) != num_rows_ + 1ULL) {
      throw std::logic_error("GF2SparseMatrix row_offsets size != num_rows + 1");
    }
    if (row_offsets_.front() != 0ULL ||
        row_offsets_.back() != static_cast<uint64_t>(col_indices_.size())) {
      throw std::logic_error("GF2SparseMatrix row_offsets boundary mismatch");
    }
    for (uint64_t r = 0; r < num_rows_; ++r) {
      const uint64_t start = row_offsets_[static_cast<size_t>(r)];
      const uint64_t end = row_offsets_[static_cast<size_t>(r + 1ULL)];
      if (start > end || end > static_cast<uint64_t>(col_indices_.size())) {
        throw std::logic_error("GF2SparseMatrix row_offsets not monotonic or out of bounds");
      }
      for (uint64_t k = start; k < end; ++k) {
        const uint64_t c = col_indices_[static_cast<size_t>(k)];
        if (c >= num_cols_) {
          throw std::out_of_range("GF2SparseMatrix column index out of bounds");
        }
        if (k > start && col_indices_[static_cast<size_t>(k - 1ULL)] >= c) {
          throw std::logic_error("GF2SparseMatrix row columns must be strictly sorted and unique");
        }
      }
    }
  }

  [[nodiscard]] BitPackedVector matvec_gf2(const BitPackedVector& x) const {
    validate();
    x.validate();
    if (x.bit_length() != num_cols_) {
      throw std::invalid_argument("GF2SparseMatrix::matvec_gf2 input vector length != num_cols");
    }
    BitPackedVector y(num_rows_);
    for (uint64_t r = 0; r < num_rows_; ++r) {
      const uint64_t start = row_offsets_[static_cast<size_t>(r)];
      const uint64_t end = row_offsets_[static_cast<size_t>(r + 1ULL)];
      bool parity = false;
      for (uint64_t k = start; k < end; ++k) {
        if (x.get(col_indices_[static_cast<size_t>(k)])) {
          parity = !parity;
        }
      }
      if (parity) {
        y.set(r, true);
      }
    }
    return y;
  }

  [[nodiscard]] bool is_kernel_vector(const BitPackedVector& x,
                                      bool require_nonzero = true) const {
    validate();
    x.validate();
    if (x.bit_length() != num_cols_) {
      throw std::invalid_argument(
          "GF2SparseMatrix::is_kernel_vector input vector length != num_cols");
    }
    if (require_nonzero && x.is_zero()) {
      return false;
    }
    return matvec_gf2(x).is_zero();
  }

  // Sparse-support kernel check for arbitrarily large 64-bit column spaces (> 2^32)
  // without materializing a dense BitPackedVector of length num_cols.
  [[nodiscard]] bool is_kernel_support(const std::vector<uint64_t>& sorted_unique_cols,
                                       bool require_nonzero = true) const {
    validate();
    for (size_t i = 0; i < sorted_unique_cols.size(); ++i) {
      if (sorted_unique_cols[i] >= num_cols_) {
        throw std::out_of_range("GF2SparseMatrix::is_kernel_support column index >= num_cols");
      }
      if (i > 0 && sorted_unique_cols[i - 1] >= sorted_unique_cols[i]) {
        throw std::invalid_argument(
            "GF2SparseMatrix::is_kernel_support requires strictly sorted unique column indices");
      }
    }
    if (require_nonzero && sorted_unique_cols.empty()) {
      return false;
    }
    for (uint64_t r = 0; r < num_rows_; ++r) {
      const uint64_t start = row_offsets_[static_cast<size_t>(r)];
      const uint64_t end = row_offsets_[static_cast<size_t>(r + 1ULL)];
      bool parity = false;
      for (uint64_t k = start; k < end; ++k) {
        if (std::binary_search(sorted_unique_cols.begin(), sorted_unique_cols.end(),
                               col_indices_[static_cast<size_t>(k)])) {
          parity = !parity;
        }
      }
      if (parity) return false;
    }
    return true;
  }

  void serialize(std::ostream& os) const {
    validate();
    uint64_t hash = detail::kFnv1aOffsetBasis;
    detail::write_bytes_hashed(os, kMagic.data(), kMagic.size(), hash);
    detail::write_le32_hashed(os, kFormatVersion, hash);
    detail::write_le32_hashed(os, 0u, hash);  // reserved flags
    detail::write_le64_hashed(os, num_rows_, hash);
    detail::write_le64_hashed(os, num_cols_, hash);
    detail::write_le64_hashed(os, static_cast<uint64_t>(col_indices_.size()), hash);
    for (uint64_t off : row_offsets_) {
      detail::write_le64_hashed(os, off, hash);
    }
    for (uint64_t col : col_indices_) {
      detail::write_le64_hashed(os, col, hash);
    }
    detail::write_le64_raw(os, hash);
  }

  [[nodiscard]] std::vector<uint8_t> serialize_to_bytes() const {
    validate();
    const uint64_t count_words = (num_rows_ + 1ULL) + static_cast<uint64_t>(col_indices_.size());
    const size_t payload_bytes = detail::checked_mul_size(
        detail::checked_u64_to_size(count_words, "GF2SparseMatrix serialization overflow"), 8u,
        "GF2SparseMatrix serialization byte overflow");
    std::vector<uint8_t> out;
    out.reserve(kHeaderBytes + payload_bytes + kTrailerBytes);
    out.insert(out.end(), kMagic.begin(), kMagic.end());
    detail::append_le32(out, kFormatVersion);
    detail::append_le32(out, 0u);
    detail::append_le64(out, num_rows_);
    detail::append_le64(out, num_cols_);
    detail::append_le64(out, static_cast<uint64_t>(col_indices_.size()));
    for (uint64_t off : row_offsets_) {
      detail::append_le64(out, off);
    }
    for (uint64_t col : col_indices_) {
      detail::append_le64(out, col);
    }
    const uint64_t tag = detail::fnv1a_update(detail::kFnv1aOffsetBasis, out.data(), out.size());
    detail::append_le64(out, tag);
    return out;
  }

  [[nodiscard]] static GF2SparseMatrix deserialize(
      std::istream& is,
      uint64_t max_rows = std::numeric_limits<uint64_t>::max() - 1ULL,
      uint64_t max_nnz = std::numeric_limits<uint64_t>::max()) {
    uint64_t hash = detail::kFnv1aOffsetBasis;
    std::array<uint8_t, 8> magic{};
    detail::read_bytes_hashed(is, magic.data(), magic.size(), hash);
    if (magic != kMagic) {
      throw std::runtime_error("GF2SparseMatrix invalid magic bytes");
    }
    const uint32_t version = detail::read_le32_hashed(is, hash);
    if (version != kFormatVersion) {
      throw std::runtime_error("GF2SparseMatrix unsupported format version");
    }
    const uint32_t flags = detail::read_le32_hashed(is, hash);
    if (flags != 0u) {
      throw std::runtime_error("GF2SparseMatrix unsupported non-zero flags");
    }
    const uint64_t num_rows = detail::read_le64_hashed(is, hash);
    const uint64_t num_cols = detail::read_le64_hashed(is, hash);
    const uint64_t nnz = detail::read_le64_hashed(is, hash);
    if (num_rows == std::numeric_limits<uint64_t>::max() || num_rows > max_rows) {
      throw std::runtime_error("GF2SparseMatrix num_rows exceeds bounds");
    }
    if (nnz > max_nnz) {
      throw std::runtime_error("GF2SparseMatrix nnz exceeds bounds");
    }
    const size_t off_count =
        detail::checked_u64_to_size(num_rows + 1ULL, "GF2SparseMatrix row_offsets count overflow");
    const size_t nnz_count =
        detail::checked_u64_to_size(nnz, "GF2SparseMatrix col_indices count overflow");
    std::vector<uint64_t> row_offsets;
    row_offsets.reserve(std::min<size_t>(off_count, 4096u));
    for (size_t i = 0; i < off_count; ++i) {
      row_offsets.push_back(detail::read_le64_hashed(is, hash));
    }
    std::vector<uint64_t> col_indices;
    col_indices.reserve(std::min<size_t>(nnz_count, 4096u));
    for (size_t i = 0; i < nnz_count; ++i) {
      col_indices.push_back(detail::read_le64_hashed(is, hash));
    }
    const uint64_t stored_tag = detail::read_le64_raw(is);
    if (stored_tag != hash) {
      throw std::runtime_error("GF2SparseMatrix integrity checksum mismatch");
    }
    return GF2SparseMatrix(num_rows, num_cols, std::move(row_offsets), std::move(col_indices));
  }

  [[nodiscard]] static GF2SparseMatrix deserialize_from_bytes(
      const std::vector<uint8_t>& bytes,
      uint64_t max_rows = std::numeric_limits<uint64_t>::max() - 1ULL,
      uint64_t max_nnz = std::numeric_limits<uint64_t>::max()) {
    if (bytes.size() < kHeaderBytes + kTrailerBytes) {
      throw std::runtime_error("GF2SparseMatrix buffer shorter than header+trailer");
    }
    if (!std::equal(kMagic.begin(), kMagic.end(), bytes.begin())) {
      throw std::runtime_error("GF2SparseMatrix invalid magic bytes");
    }
    const uint32_t version = detail::read_le32(bytes.data() + 8);
    if (version != kFormatVersion) {
      throw std::runtime_error("GF2SparseMatrix unsupported format version");
    }
    const uint32_t flags = detail::read_le32(bytes.data() + 12);
    if (flags != 0u) {
      throw std::runtime_error("GF2SparseMatrix unsupported non-zero flags");
    }
    const uint64_t num_rows = detail::read_le64(bytes.data() + 16);
    const uint64_t num_cols = detail::read_le64(bytes.data() + 24);
    const uint64_t nnz = detail::read_le64(bytes.data() + 32);
    if (num_rows == std::numeric_limits<uint64_t>::max() || num_rows > max_rows) {
      throw std::runtime_error("GF2SparseMatrix num_rows exceeds bounds");
    }
    if (nnz > max_nnz) {
      throw std::runtime_error("GF2SparseMatrix nnz exceeds bounds");
    }
    const uint64_t remaining_bytes = static_cast<uint64_t>(bytes.size() - kHeaderBytes - kTrailerBytes);
    if ((remaining_bytes & 7ULL) != 0ULL) {
      throw std::runtime_error("GF2SparseMatrix payload byte length is not 8-byte aligned");
    }
    const uint64_t remaining_words = remaining_bytes >> 3;
    if (num_rows + 1ULL > remaining_words || (remaining_words - (num_rows + 1ULL)) != nnz) {
      throw std::runtime_error("GF2SparseMatrix payload size does not match header dimensions");
    }
    const uint64_t computed_tag =
        detail::fnv1a_update(detail::kFnv1aOffsetBasis, bytes.data(), bytes.size() - kTrailerBytes);
    const uint64_t stored_tag = detail::read_le64(bytes.data() + bytes.size() - kTrailerBytes);
    if (computed_tag != stored_tag) {
      throw std::runtime_error("GF2SparseMatrix integrity checksum mismatch");
    }
    const size_t off_count = static_cast<size_t>(num_rows + 1ULL);
    const size_t nnz_count = static_cast<size_t>(nnz);
    std::vector<uint64_t> row_offsets(off_count);
    std::vector<uint64_t> col_indices(nnz_count);
    size_t pos = kHeaderBytes;
    for (size_t i = 0; i < off_count; ++i, pos += 8) {
      row_offsets[i] = detail::read_le64(bytes.data() + pos);
    }
    for (size_t i = 0; i < nnz_count; ++i, pos += 8) {
      col_indices[i] = detail::read_le64(bytes.data() + pos);
    }
    return GF2SparseMatrix(num_rows, num_cols, std::move(row_offsets), std::move(col_indices));
  }

  void release() noexcept {
    std::vector<uint64_t>().swap(row_offsets_);
    std::vector<uint64_t>().swap(col_indices_);
    num_rows_ = 0;
    num_cols_ = 0;
    released_ = true;
  }

  void assert_released() const {
    if (!released_ || !row_offsets_.empty() || row_offsets_.capacity() != 0 ||
        !col_indices_.empty() || col_indices_.capacity() != 0 || num_rows_ != 0 ||
        num_cols_ != 0) {
      throw std::logic_error("GF2SparseMatrix buffers were not released");
    }
  }

  [[nodiscard]] std::shared_ptr<const GF2SparseMatrix> freeze_snapshot() && {
    validate();
    return std::make_shared<const GF2SparseMatrix>(std::move(*this));
  }

  [[nodiscard]] uint64_t num_rows() const noexcept { return num_rows_; }
  [[nodiscard]] uint64_t num_cols() const noexcept { return num_cols_; }
  [[nodiscard]] uint64_t nnz() const noexcept {
    return static_cast<uint64_t>(col_indices_.size());
  }
  [[nodiscard]] bool is_released() const noexcept { return released_; }
  [[nodiscard]] const std::vector<uint64_t>& row_offsets() const noexcept { return row_offsets_; }
  [[nodiscard]] const std::vector<uint64_t>& col_indices() const noexcept { return col_indices_; }

  [[nodiscard]] bool operator==(const GF2SparseMatrix& o) const noexcept {
    return released_ == o.released_ && num_rows_ == o.num_rows_ && num_cols_ == o.num_cols_ &&
           row_offsets_ == o.row_offsets_ && col_indices_ == o.col_indices_;
  }
  [[nodiscard]] bool operator!=(const GF2SparseMatrix& o) const noexcept { return !(*this == o); }

 private:
  void ensure_not_released() const {
    if (released_) {
      throw std::logic_error("GF2SparseMatrix accessed after release or move");
    }
  }

  void reset_moved_from() noexcept {
    num_rows_ = 0;
    num_cols_ = 0;
    std::vector<uint64_t>().swap(row_offsets_);
    std::vector<uint64_t>().swap(col_indices_);
    released_ = true;
  }

  uint64_t num_rows_ = 0;
  uint64_t num_cols_ = 0;
  std::vector<uint64_t> row_offsets_;
  std::vector<uint64_t> col_indices_;
  bool released_ = false;
};

// ============================================================================
// Stage 6c: DependencyHistory (64-bit DAG & Column -> Logical Relation ID Map)
// ============================================================================

class DependencyHistory {
 public:
  static constexpr std::array<uint8_t, 8> kMagic = {'G', 'N', 'F', 'S', 'D', 'E', 'P', 'H'};
  static constexpr uint32_t kFormatVersion = 1u;
  static constexpr size_t kHeaderBytes = 8 + 4 + 4 + 8 + 8 + 8;  // 40 bytes
  static constexpr size_t kTrailerBytes = 8;                     // FNV-1a 64-bit tag

  DependencyHistory() = default;

  DependencyHistory(std::vector<uint64_t> leaf_relation_ids,
                    std::vector<std::pair<uint64_t, uint64_t>> merge_nodes,
                    std::vector<uint64_t> column_nodes)
      : leaf_relation_ids_(std::move(leaf_relation_ids)),
        merge_nodes_(std::move(merge_nodes)),
        column_nodes_(std::move(column_nodes)),
        released_(false) {
    validate();
  }

  DependencyHistory(const DependencyHistory&) = delete;
  DependencyHistory& operator=(const DependencyHistory&) = delete;

  DependencyHistory(DependencyHistory&& other) noexcept
      : leaf_relation_ids_(std::move(other.leaf_relation_ids_)),
        merge_nodes_(std::move(other.merge_nodes_)),
        column_nodes_(std::move(other.column_nodes_)),
        released_(other.released_) {
    other.reset_moved_from();
  }

  DependencyHistory& operator=(DependencyHistory&& other) noexcept {
    if (this != &other) {
      leaf_relation_ids_ = std::move(other.leaf_relation_ids_);
      merge_nodes_ = std::move(other.merge_nodes_);
      column_nodes_ = std::move(other.column_nodes_);
      released_ = other.released_;
      other.reset_moved_from();
    }
    return *this;
  }

  [[nodiscard]] uint64_t add_leaf(uint64_t logical_relation_id) {
    ensure_not_released();
    if (!merge_nodes_.empty()) {
      throw std::logic_error("DependencyHistory cannot add leaves after merge nodes exist");
    }
    const uint64_t id = static_cast<uint64_t>(leaf_relation_ids_.size());
    leaf_relation_ids_.push_back(logical_relation_id);
    return id;
  }

  [[nodiscard]] uint64_t merge_nodes(uint64_t left, uint64_t right) {
    ensure_not_released();
    const uint64_t cur_total = total_nodes();
    if (left >= cur_total || right >= cur_total) {
      throw std::out_of_range("DependencyHistory merge operand out of range");
    }
    merge_nodes_.emplace_back(left, right);
    return cur_total;
  }

  [[nodiscard]] uint64_t add_column(uint64_t node_id) {
    ensure_not_released();
    if (node_id >= total_nodes()) {
      throw std::out_of_range("DependencyHistory column node_id out of range");
    }
    const uint64_t col_idx = static_cast<uint64_t>(column_nodes_.size());
    column_nodes_.push_back(node_id);
    return col_idx;
  }

  void bind_column(uint64_t col_idx, uint64_t node_id) {
    ensure_not_released();
    if (node_id >= total_nodes()) {
      throw std::out_of_range("DependencyHistory column node_id out of range");
    }
    if (col_idx >= static_cast<uint64_t>(column_nodes_.size())) {
      throw std::out_of_range("DependencyHistory column index out of range");
    }
    column_nodes_[static_cast<size_t>(col_idx)] = node_id;
  }

  void validate() const {
    ensure_not_released();
    const uint64_t n_leaves = static_cast<uint64_t>(leaf_relation_ids_.size());
    const uint64_t n_merges = static_cast<uint64_t>(merge_nodes_.size());
    if (n_leaves > std::numeric_limits<uint64_t>::max() - n_merges) {
      throw std::overflow_error("DependencyHistory total node count overflow");
    }
    for (uint64_t k = 0; k < n_merges; ++k) {
      const uint64_t node_id = n_leaves + k;
      const auto [lhs, rhs] = merge_nodes_[static_cast<size_t>(k)];
      if (lhs >= node_id || rhs >= node_id) {
        throw std::logic_error("DependencyHistory merge DAG violates acyclicity");
      }
    }
    const uint64_t total = n_leaves + n_merges;
    for (uint64_t node_id : column_nodes_) {
      if (node_id >= total) {
        throw std::out_of_range("DependencyHistory column binding points past total_nodes");
      }
    }
  }

  [[nodiscard]] std::vector<uint64_t> expand_node(uint64_t node_id) const {
    validate();
    if (node_id >= total_nodes()) {
      throw std::out_of_range("DependencyHistory expand_node index out of range");
    }
    return expand_heap(std::vector<uint64_t>{node_id});
  }

  [[nodiscard]] std::vector<uint64_t> expand_column(uint64_t col_idx) const {
    validate();
    if (col_idx >= static_cast<uint64_t>(column_nodes_.size())) {
      throw std::out_of_range("DependencyHistory expand_column index out of range");
    }
    return expand_heap(std::vector<uint64_t>{column_nodes_[static_cast<size_t>(col_idx)]});
  }

  [[nodiscard]] std::vector<uint64_t> expand_kernel_vector(const BitPackedVector& kernel) const {
    validate();
    kernel.validate();
    if (kernel.bit_length() != static_cast<uint64_t>(column_nodes_.size())) {
      throw std::invalid_argument(
          "DependencyHistory::expand_kernel_vector bit_length != num_columns");
    }
    std::vector<uint64_t> pending;
    for (uint64_t c = 0; c < static_cast<uint64_t>(column_nodes_.size()); ++c) {
      if (kernel.get(c)) {
        pending.push_back(column_nodes_[static_cast<size_t>(c)]);
      }
    }
    return expand_heap(std::move(pending));
  }

  void serialize(std::ostream& os) const {
    validate();
    uint64_t hash = detail::kFnv1aOffsetBasis;
    detail::write_bytes_hashed(os, kMagic.data(), kMagic.size(), hash);
    detail::write_le32_hashed(os, kFormatVersion, hash);
    detail::write_le32_hashed(os, 0u, hash);
    detail::write_le64_hashed(os, static_cast<uint64_t>(leaf_relation_ids_.size()), hash);
    detail::write_le64_hashed(os, static_cast<uint64_t>(merge_nodes_.size()), hash);
    detail::write_le64_hashed(os, static_cast<uint64_t>(column_nodes_.size()), hash);
    for (uint64_t rel_id : leaf_relation_ids_) {
      detail::write_le64_hashed(os, rel_id, hash);
    }
    for (const auto& [lhs, rhs] : merge_nodes_) {
      detail::write_le64_hashed(os, lhs, hash);
      detail::write_le64_hashed(os, rhs, hash);
    }
    for (uint64_t col_node : column_nodes_) {
      detail::write_le64_hashed(os, col_node, hash);
    }
    detail::write_le64_raw(os, hash);
  }

  [[nodiscard]] std::vector<uint8_t> serialize_to_bytes() const {
    validate();
    std::vector<uint8_t> out;
    const size_t words =
        leaf_relation_ids_.size() + merge_nodes_.size() * 2 + column_nodes_.size();
    out.reserve(kHeaderBytes +
                detail::checked_mul_size(words, 8u, "DependencyHistory serialization overflow") +
                kTrailerBytes);
    out.insert(out.end(), kMagic.begin(), kMagic.end());
    detail::append_le32(out, kFormatVersion);
    detail::append_le32(out, 0u);
    detail::append_le64(out, static_cast<uint64_t>(leaf_relation_ids_.size()));
    detail::append_le64(out, static_cast<uint64_t>(merge_nodes_.size()));
    detail::append_le64(out, static_cast<uint64_t>(column_nodes_.size()));
    for (uint64_t rel_id : leaf_relation_ids_) {
      detail::append_le64(out, rel_id);
    }
    for (const auto& [lhs, rhs] : merge_nodes_) {
      detail::append_le64(out, lhs);
      detail::append_le64(out, rhs);
    }
    for (uint64_t col_node : column_nodes_) {
      detail::append_le64(out, col_node);
    }
    const uint64_t tag = detail::fnv1a_update(detail::kFnv1aOffsetBasis, out.data(), out.size());
    detail::append_le64(out, tag);
    return out;
  }

  [[nodiscard]] static DependencyHistory deserialize(
      std::istream& is,
      uint64_t max_leaves = std::numeric_limits<uint64_t>::max(),
      uint64_t max_merges = std::numeric_limits<uint64_t>::max(),
      uint64_t max_cols = std::numeric_limits<uint64_t>::max()) {
    uint64_t hash = detail::kFnv1aOffsetBasis;
    std::array<uint8_t, 8> magic{};
    detail::read_bytes_hashed(is, magic.data(), magic.size(), hash);
    if (magic != kMagic) {
      throw std::runtime_error("DependencyHistory invalid magic bytes");
    }
    const uint32_t version = detail::read_le32_hashed(is, hash);
    if (version != kFormatVersion) {
      throw std::runtime_error("DependencyHistory unsupported format version");
    }
    const uint32_t flags = detail::read_le32_hashed(is, hash);
    if (flags != 0u) {
      throw std::runtime_error("DependencyHistory unsupported non-zero flags");
    }
    const uint64_t n_leaves = detail::read_le64_hashed(is, hash);
    const uint64_t n_merges = detail::read_le64_hashed(is, hash);
    const uint64_t n_cols = detail::read_le64_hashed(is, hash);
    if (n_leaves > max_leaves || n_merges > max_merges || n_cols > max_cols) {
      throw std::runtime_error("DependencyHistory header counts exceed bounds");
    }
    const size_t leaves_sz =
        detail::checked_u64_to_size(n_leaves, "DependencyHistory leaf count overflow");
    const size_t merges_sz =
        detail::checked_u64_to_size(n_merges, "DependencyHistory merge count overflow");
    const size_t cols_sz =
        detail::checked_u64_to_size(n_cols, "DependencyHistory column count overflow");
    std::vector<uint64_t> leaves;
    leaves.reserve(std::min<size_t>(leaves_sz, 4096u));
    for (size_t i = 0; i < leaves_sz; ++i) {
      leaves.push_back(detail::read_le64_hashed(is, hash));
    }
    std::vector<std::pair<uint64_t, uint64_t>> merges;
    merges.reserve(std::min<size_t>(merges_sz, 4096u));
    for (size_t i = 0; i < merges_sz; ++i) {
      const uint64_t lhs = detail::read_le64_hashed(is, hash);
      const uint64_t rhs = detail::read_le64_hashed(is, hash);
      merges.emplace_back(lhs, rhs);
    }
    std::vector<uint64_t> cols;
    cols.reserve(std::min<size_t>(cols_sz, 4096u));
    for (size_t i = 0; i < cols_sz; ++i) {
      cols.push_back(detail::read_le64_hashed(is, hash));
    }
    const uint64_t stored_tag = detail::read_le64_raw(is);
    if (stored_tag != hash) {
      throw std::runtime_error("DependencyHistory integrity checksum mismatch");
    }
    return DependencyHistory(std::move(leaves), std::move(merges), std::move(cols));
  }

  [[nodiscard]] static DependencyHistory deserialize_from_bytes(
      const std::vector<uint8_t>& bytes,
      uint64_t max_leaves = std::numeric_limits<uint64_t>::max(),
      uint64_t max_merges = std::numeric_limits<uint64_t>::max(),
      uint64_t max_cols = std::numeric_limits<uint64_t>::max()) {
    if (bytes.size() < kHeaderBytes + kTrailerBytes) {
      throw std::runtime_error("DependencyHistory buffer shorter than header+trailer");
    }
    if (!std::equal(kMagic.begin(), kMagic.end(), bytes.begin())) {
      throw std::runtime_error("DependencyHistory invalid magic bytes");
    }
    const uint32_t version = detail::read_le32(bytes.data() + 8);
    if (version != kFormatVersion) {
      throw std::runtime_error("DependencyHistory unsupported format version");
    }
    const uint32_t flags = detail::read_le32(bytes.data() + 12);
    if (flags != 0u) {
      throw std::runtime_error("DependencyHistory unsupported non-zero flags");
    }
    const uint64_t n_leaves = detail::read_le64(bytes.data() + 16);
    const uint64_t n_merges = detail::read_le64(bytes.data() + 24);
    const uint64_t n_cols = detail::read_le64(bytes.data() + 32);
    if (n_leaves > max_leaves || n_merges > max_merges || n_cols > max_cols) {
      throw std::runtime_error("DependencyHistory header counts exceed bounds");
    }
    const uint64_t remaining_bytes =
        static_cast<uint64_t>(bytes.size() - kHeaderBytes - kTrailerBytes);
    if ((remaining_bytes & 7ULL) != 0ULL) {
      throw std::runtime_error("DependencyHistory payload byte length is not 8-byte aligned");
    }
    const uint64_t remaining_words = remaining_bytes >> 3;
    if (n_leaves > remaining_words) {
      throw std::runtime_error("DependencyHistory payload truncated");
    }
    uint64_t rem = remaining_words - n_leaves;
    if (n_merges > rem / 2ULL) {
      throw std::runtime_error("DependencyHistory payload truncated");
    }
    rem -= n_merges * 2ULL;
    if (rem != n_cols) {
      throw std::runtime_error("DependencyHistory payload size does not match header counts");
    }
    const uint64_t computed_tag =
        detail::fnv1a_update(detail::kFnv1aOffsetBasis, bytes.data(), bytes.size() - kTrailerBytes);
    const uint64_t stored_tag = detail::read_le64(bytes.data() + bytes.size() - kTrailerBytes);
    if (computed_tag != stored_tag) {
      throw std::runtime_error("DependencyHistory integrity checksum mismatch");
    }
    const size_t leaves_sz = static_cast<size_t>(n_leaves);
    const size_t merges_sz = static_cast<size_t>(n_merges);
    const size_t cols_sz = static_cast<size_t>(n_cols);
    std::vector<uint64_t> leaves(leaves_sz);
    std::vector<std::pair<uint64_t, uint64_t>> merges(merges_sz);
    std::vector<uint64_t> cols(cols_sz);
    size_t pos = kHeaderBytes;
    for (size_t i = 0; i < leaves_sz; ++i, pos += 8) {
      leaves[i] = detail::read_le64(bytes.data() + pos);
    }
    for (size_t i = 0; i < merges_sz; ++i, pos += 16) {
      merges[i] = {detail::read_le64(bytes.data() + pos),
                   detail::read_le64(bytes.data() + pos + 8)};
    }
    for (size_t i = 0; i < cols_sz; ++i, pos += 8) {
      cols[i] = detail::read_le64(bytes.data() + pos);
    }
    return DependencyHistory(std::move(leaves), std::move(merges), std::move(cols));
  }

  void release() noexcept {
    std::vector<uint64_t>().swap(leaf_relation_ids_);
    std::vector<std::pair<uint64_t, uint64_t>>().swap(merge_nodes_);
    std::vector<uint64_t>().swap(column_nodes_);
    released_ = true;
  }

  void assert_released() const {
    if (!released_ || !leaf_relation_ids_.empty() || leaf_relation_ids_.capacity() != 0 ||
        !merge_nodes_.empty() || merge_nodes_.capacity() != 0 || !column_nodes_.empty() ||
        column_nodes_.capacity() != 0) {
      throw std::logic_error("DependencyHistory buffers were not released");
    }
  }

  [[nodiscard]] std::shared_ptr<const DependencyHistory> freeze_snapshot() && {
    validate();
    return std::make_shared<const DependencyHistory>(std::move(*this));
  }

  [[nodiscard]] uint64_t num_leaves() const noexcept {
    return static_cast<uint64_t>(leaf_relation_ids_.size());
  }
  [[nodiscard]] uint64_t num_merges() const noexcept {
    return static_cast<uint64_t>(merge_nodes_.size());
  }
  [[nodiscard]] uint64_t total_nodes() const noexcept {
    return static_cast<uint64_t>(leaf_relation_ids_.size()) +
           static_cast<uint64_t>(merge_nodes_.size());
  }
  [[nodiscard]] uint64_t num_columns() const noexcept {
    return static_cast<uint64_t>(column_nodes_.size());
  }
  [[nodiscard]] bool is_released() const noexcept { return released_; }
  [[nodiscard]] const std::vector<uint64_t>& leaf_relation_ids() const noexcept {
    return leaf_relation_ids_;
  }
  [[nodiscard]] const std::vector<std::pair<uint64_t, uint64_t>>& merge_dag() const noexcept {
    return merge_nodes_;
  }
  [[nodiscard]] const std::vector<uint64_t>& column_nodes() const noexcept { return column_nodes_; }

  [[nodiscard]] bool operator==(const DependencyHistory& o) const noexcept {
    return released_ == o.released_ && leaf_relation_ids_ == o.leaf_relation_ids_ &&
           merge_nodes_ == o.merge_nodes_ && column_nodes_ == o.column_nodes_;
  }
  [[nodiscard]] bool operator!=(const DependencyHistory& o) const noexcept { return !(*this == o); }

 private:
  void ensure_not_released() const {
    if (released_) {
      throw std::logic_error("DependencyHistory accessed after release or move");
    }
  }

  void reset_moved_from() noexcept {
    std::vector<uint64_t>().swap(leaf_relation_ids_);
    std::vector<std::pair<uint64_t, uint64_t>>().swap(merge_nodes_);
    std::vector<uint64_t>().swap(column_nodes_);
    released_ = true;
  }

  [[nodiscard]] std::vector<uint64_t> expand_heap(std::vector<uint64_t> pending) const {
    std::make_heap(pending.begin(), pending.end());
    const uint64_t n_leaves = static_cast<uint64_t>(leaf_relation_ids_.size());
    std::vector<uint64_t> raw_ids;
    while (!pending.empty()) {
      std::pop_heap(pending.begin(), pending.end());
      const uint64_t k = pending.back();
      pending.pop_back();
      bool odd = true;
      while (!pending.empty() && pending.front() == k) {
        std::pop_heap(pending.begin(), pending.end());
        pending.pop_back();
        odd = !odd;
      }
      if (!odd) continue;
      if (k < n_leaves) {
        raw_ids.push_back(leaf_relation_ids_[static_cast<size_t>(k)]);
      } else {
        const auto [lhs, rhs] = merge_nodes_[static_cast<size_t>(k - n_leaves)];
        if (lhs != rhs) {
          pending.push_back(lhs);
          std::push_heap(pending.begin(), pending.end());
          pending.push_back(rhs);
          std::push_heap(pending.begin(), pending.end());
        }
      }
    }
    std::sort(raw_ids.begin(), raw_ids.end());
    std::vector<uint64_t> out;
    out.reserve(raw_ids.size());
    for (size_t i = 0; i < raw_ids.size();) {
      size_t j = i + 1;
      while (j < raw_ids.size() && raw_ids[j] == raw_ids[i]) ++j;
      if (((j - i) & 1u) != 0u) {
        out.push_back(raw_ids[i]);
      }
      i = j;
    }
    return out;
  }

  std::vector<uint64_t> leaf_relation_ids_;
  std::vector<std::pair<uint64_t, uint64_t>> merge_nodes_;
  std::vector<uint64_t> column_nodes_;
  bool released_ = false;
};

}  // namespace gnfs
