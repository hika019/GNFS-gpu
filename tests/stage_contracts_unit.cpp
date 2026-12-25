#include "src/stage_contracts.hpp"
#include "src/math_core.hpp"
#include "src/tile_reorder.hpp"
#include "src/verification.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

using namespace gnfs;

namespace {

#define REQUIRE(cond)                                                                         \
  do {                                                                                        \
    if (!(cond)) {                                                                            \
      std::cerr << "stage_contracts_unit FAILED at " << __FILE__ << ":" << __LINE__ << ": "   \
                << #cond << "\n";                                                             \
      std::abort();                                                                           \
    }                                                                                         \
  } while (false)

template <class Ex, class Fn>
void expect_throw(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Ex&) {
    threw = true;
  }
  REQUIRE(threw);
}

uint64_t find_prime_below(uint64_t start) {
  uint64_t x = (start & 1ULL) ? start : (start - 1ULL);
  while (x >= 3ULL) {
    if (prime(x)) return x;
    x -= 2ULL;
  }
  return 2ULL;
}

void test_sieve_candidate_and_boundaries() {
  // Valid canonical candidate.
  const SieveCandidate c1 = SieveCandidate::make(42ULL, 7u, -15, 4ULL);
  REQUIRE(c1.tile_id == 42ULL);
  REQUIRE(c1.pos == 7u);
  REQUIRE(c1.a == -15);
  REQUIRE(c1.b == 4ULL);
  REQUIRE(c1.is_coprime());
  REQUIRE(c1.is_valid());
  REQUIRE(c1.canonical_key() == (CanonicalRelationKey{-15, 4ULL}));

  // Boundary: a == INT64_MIN with odd b (b == 1 and b == UINT64_MAX).
  const int64_t kMinI64 = std::numeric_limits<int64_t>::min();
  const int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
  const uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();

  const SieveCandidate c_min_1 = SieveCandidate::make(1ULL, 0u, kMinI64, 1ULL);
  REQUIRE(c_min_1.is_coprime());
  REQUIRE(c_min_1.to_candidate().a == kMinI64);
  REQUIRE(c_min_1.to_candidate().b == 1);

  const SieveCandidate c_min_u64 = SieveCandidate::make(1ULL, 1u, kMinI64, kMaxU64);
  REQUIRE(c_min_u64.is_coprime());
  // b == UINT64_MAX exceeds signed int64_t Candidate.b: must throw overflow, never silently truncate.
  expect_throw<std::overflow_error>([&] { (void)c_min_u64.to_candidate(); });

  // Boundary: a == INT64_MIN with even b -> gcd(2^63, 2) == 2 != 1 -> rejected.
  expect_throw<std::invalid_argument>([&] { (void)SieveCandidate::make(1ULL, 2u, kMinI64, 2ULL); });

  // Boundary: a == INT64_MAX with b == 1 and b == UINT64_MAX (gcd(2^63-1, 2^64-1) == 1).
  const SieveCandidate c_max_1 = SieveCandidate::make(2ULL, 0u, kMaxI64, 1ULL);
  REQUIRE(c_max_1.is_coprime());
  const SieveCandidate c_max_u64 = SieveCandidate::make(2ULL, 1u, kMaxI64, kMaxU64);
  REQUIRE(c_max_u64.is_coprime());

  // Boundary: b == 0 always rejected.
  expect_throw<std::invalid_argument>([&] { (void)SieveCandidate::make(3ULL, 0u, 1, 0ULL); });
  expect_throw<std::invalid_argument>(
      [&] { (void)SieveCandidate::from_candidate(3ULL, Candidate{0u, 1, 0}); });
  REQUIRE(!try_make_canonical_key(1, 0ULL).has_value());
  REQUIRE(!try_canonicalize_signed_coords(1, 0).has_value());

  // Negative b canonicalization: (-a, -b) normalizes to b > 0, including b == INT64_MIN.
  const SieveCandidate c_neg = SieveCandidate::from_candidate(5ULL, Candidate{9u, 7, -3});
  REQUIRE(c_neg.a == -7 && c_neg.b == 3ULL && c_neg.pos == 9u);

  const SieveCandidate c_neg_bmin =
      SieveCandidate::from_candidate(5ULL, Candidate{10u, 3, kMinI64});
  REQUIRE(c_neg_bmin.a == -3 && c_neg_bmin.b == (1ULL << 63));
  REQUIRE(c_neg_bmin.is_coprime());

  // Negative b with a == INT64_MIN cannot negate a into int64_t -> must reject cleanly (no UB).
  REQUIRE(!try_canonicalize_signed_coords(kMinI64, -1).has_value());
  expect_throw<std::invalid_argument>(
      [&] { (void)SieveCandidate::from_candidate(5ULL, Candidate{11u, kMinI64, -1}); });

  // Non-coprime rejected.
  expect_throw<std::invalid_argument>([&] { (void)SieveCandidate::make(6ULL, 0u, 14, 21ULL); });

  // Tile membership validation (including negative b normalized to b > 0).
  Tile t{1, 0, 0, -1, -4, 1, 8, 4};
  const SieveCandidate ct = SieveCandidate::from_tile_pos(77ULL, t, 3u);
  ct.validate_in_tile(t);
  expect_throw<std::out_of_range>([&] { (void)SieveCandidate::from_tile_pos(77ULL, t, 32u); });
  SieveCandidate bad_coord = ct;
  bad_coord.a += 1;
  bad_coord.b = 1ULL;
  expect_throw<std::logic_error>([&] { bad_coord.validate_in_tile(t); });

  // Hash consistency for CanonicalRelationKey.
  CanonicalRelationKeyHash hasher;
  REQUIRE(hasher(c1.canonical_key()) == hasher(CanonicalRelationKey{-15, 4ULL}));
}

void test_exact_norm_batch_capacity_and_overflow() {
  // Compile-time exact byte savings vs symmetric 2 * max(L0, L1).
  static_assert(ExactNormBatch<2, 4>::compact_bytes_for(1000) == 24000ULL);
  static_assert(ExactNormBatch<2, 4>::uncompressed_bytes_for(1000) == 32000ULL);
  static_assert(ExactNormBatch<2, 4>::saved_bytes_for(1000) == 8000ULL);

  static_assert(ExactNormBatch<4, 8>::compact_bytes_for(1000) == 48000ULL);
  static_assert(ExactNormBatch<4, 8>::uncompressed_bytes_for(1000) == 64000ULL);
  static_assert(ExactNormBatch<4, 8>::saved_bytes_for(1000) == 16000ULL);

  static_assert(ExactNormBatch<4, 16>::compact_bytes_for(1000) == 80000ULL);
  static_assert(ExactNormBatch<4, 16>::uncompressed_bytes_for(1000) == 128000ULL);
  static_assert(ExactNormBatch<4, 16>::saved_bytes_for(1000) == 48000ULL);

  static_assert(ExactNormBatch<4, 4>::saved_bytes_for(1000) == 0ULL);

  // Runtime check on ExactNormBatch<2, 4>, <4, 8>, <4, 16>.
  {
    ExactNormBatch<2, 4> b24(10ULL, 1024ULL);
    for (uint32_t i = 0; i < 16u; ++i) {
      const SieveCandidate c = SieveCandidate::make(10ULL, i, static_cast<int64_t>(2 * i + 1), 2ULL);
      std::array<uint32_t, 2> n0{i + 1u, 0x1234u};
      std::array<uint32_t, 4> n1{i + 10u, 20u, 30u, 40u};
      b24.push_back(c, n0, n1);
    }
    b24.validate();
    REQUIRE(b24.size() == 16u);
    REQUIRE(b24.compact_bytes() == 16ULL * 6ULL * 4ULL);
    REQUIRE(b24.uncompressed_bytes() == 16ULL * 8ULL * 4ULL);
    REQUIRE(b24.saved_bytes() == 16ULL * 2ULL * 4ULL);

    // WideBatch round-trip parity.
    WideBatch wb = b24.to_wide_batch();
    REQUIRE(b24.matches_wide_batch(wb));
    auto b24_rt = ExactNormBatch<2, 4>::from_wide_batch(10ULL, wb);
    REQUIRE(b24_rt.size() == b24.size());
    REQUIRE(b24_rt.packed_norms() == b24.packed_norms());
  }

  {
    ExactNormBatch<4, 8> b48(11ULL, 2048ULL);
    const SieveCandidate c = SieveCandidate::make(11ULL, 0u, 5, 3ULL);
    std::array<uint32_t, 4> n0{1u, 2u, 3u, 4u};
    std::array<uint32_t, 8> n1{1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
    b48.push_back(c, n0, n1);
    REQUIRE(b48.compact_bytes() == 48ULL);
    REQUIRE(b48.uncompressed_bytes() == 64ULL);
    REQUIRE(b48.saved_bytes() == 16ULL);
  }

  {
    ExactNormBatch<4, 16> b416(12ULL, 4096ULL);
    const SieveCandidate c = SieveCandidate::make(12ULL, 0u, 7, 5ULL);
    std::array<uint32_t, 4> n0{1u, 0u, 0u, 9u};
    std::array<uint32_t, 16> n1{};
    n1[0] = 3u;
    n1[15] = 0xCAFEBABEu;
    b416.push_back(c, n0, n1);
    REQUIRE(b416.compact_bytes() == 80ULL);
    REQUIRE(b416.uncompressed_bytes() == 128ULL);
    REQUIRE(b416.saved_bytes() == 48ULL);
  }

  // Out-of-range limb overflow rejection (no silent truncation).
  {
    ExactNormBatch<2, 4> b(20ULL, 64ULL);
    const SieveCandidate c = SieveCandidate::make(20ULL, 0u, 3, 2ULL);
    const uint32_t wide_zero_hi0[3] = {11u, 22u, 0u};
    const uint32_t wide_nonzero_hi0[3] = {11u, 22u, 1u};
    const uint32_t wide_nonzero_hi1[5] = {1u, 2u, 3u, 4u, 1u};
    const uint32_t ok1[4] = {1u, 2u, 3u, 4u};

    // Zero upper limb is lossless -> allowed.
    b.push_back(c, wide_zero_hi0, 3u, ok1, 4u);
    REQUIRE(b.size() == 1u);

    // Non-zero upper limb on side 0 or side 1 -> must throw overflow_error.
    expect_throw<std::overflow_error>([&] { b.push_back(c, wide_nonzero_hi0, 3u, ok1, 4u); });
    expect_throw<std::overflow_error>([&] { b.push_back(c, wide_zero_hi0, 3u, wide_nonzero_hi1, 5u); });

    // WideBatch with non-zero upper limb -> from_wide_batch must throw overflow_error.
    WideBatch wb;
    wb.points = 64ULL;
    wb.res_limbs = {3u, 4u};
    wb.candidates.push_back(Candidate{0u, 3, 2});
    wb.residuals = {11u, 22u, 1u, 1u, 2u, 3u, 4u};
    expect_throw<std::overflow_error>([&] { (void)ExactNormBatch<2, 4>::from_wide_batch(20ULL, wb); });

    // WideSpec capacity validator.
    validate_wide_spec_for_batch<2, 4>(WideSpec{4u, 5u, 2u});
    expect_throw<std::overflow_error>(
        [] { validate_wide_spec_for_batch<2, 4>(WideSpec{5u, 5u, 2u}); });
    expect_throw<std::overflow_error>(
        [] { validate_wide_spec_for_batch<2, 4>(WideSpec{4u, 5u, 3u}); });
  }
}

void test_stripped_residual_layouts_and_early_release() {
  StrippedResidual sr(99ULL, 2u, 4u, StorageLayout::AoS);
  sr.attach_sieve_buffer(std::vector<uint16_t>(4096u, 7u));
  sr.attach_raw_norms(std::vector<uint32_t>(2048u, 9u));

  const SieveCandidate c0 = SieveCandidate::make(99ULL, 1u, 5, 2ULL);
  const SieveCandidate c1 = SieveCandidate::make(99ULL, 4u, -11, 3ULL);
  const uint32_t r0_s0[2] = {101u, 202u};
  const uint32_t r0_s1[4] = {1u, 2u, 3u, 4u};
  const uint32_t r1_s0[2] = {303u, 404u};
  const uint32_t r1_s1[4] = {5u, 6u, 7u, 8u};
  const std::vector<uint32_t> h0_0{2u, 5u};
  const std::vector<uint32_t> h0_1{7u, 11u, 13u};
  const std::vector<uint32_t> h1_0{3u};
  const std::vector<uint32_t> h1_1{17u, 19u};

  sr.push_candidate(c0, r0_s0, 2u, r0_s1, 4u, ResidualCandidateStatus::Active, &h0_0, &h0_1);
  sr.push_candidate(c1, r1_s0, 2u, r1_s1, 4u, ResidualCandidateStatus::RejectedByBound, &h1_0, &h1_1);
  sr.validate();

  // Invalid hit prime < 2 rejected.
  const std::vector<uint32_t> bad_hits{1u};
  expect_throw<std::invalid_argument>([&] {
    sr.push_candidate(c0, r0_s0, 2u, r0_s1, 4u, ResidualCandidateStatus::Active, &bad_hits, &h0_1);
  });

  // Upstream dead buffers MUST be released before next stage.
  REQUIRE(sr.sieve_buffer_capacity() > 0);
  REQUIRE(sr.raw_norm_buffer_capacity() > 0);
  expect_throw<std::logic_error>([&] { sr.assert_released(); });
  expect_throw<std::logic_error>([&] { sr.assert_ready_for_cofactoring(); });

  sr.release_sieve_buffers();
  REQUIRE(sr.sieve_buffers_released());
  REQUIRE(sr.sieve_buffer_capacity() == 0);
  // Norms still live -> assert_released must still fail!
  expect_throw<std::logic_error>([&] { sr.assert_released(); });

  sr.release_norms();
  REQUIRE(sr.norms_released());
  REQUIRE(sr.raw_norm_buffer_capacity() == 0);
  sr.assert_released();
  sr.assert_ready_for_cofactoring();

  // AoS -> SoA -> AoS conversion preserves every limb bit-for-bit.
  const auto aos_before = sr.aos_residuals();
  sr.convert_layout(StorageLayout::SoA);
  sr.validate();
  REQUIRE(sr.layout() == StorageLayout::SoA);
  REQUIRE(sr.aos_residuals().empty());
  REQUIRE(sr.read_side_limbs(0u, 0) == (std::vector<uint32_t>{101u, 202u}));
  REQUIRE(sr.read_side_limbs(0u, 1) == (std::vector<uint32_t>{1u, 2u, 3u, 4u}));
  REQUIRE(sr.read_side_limbs(1u, 0) == (std::vector<uint32_t>{303u, 404u}));
  REQUIRE(sr.read_side_limbs(1u, 1) == (std::vector<uint32_t>{5u, 6u, 7u, 8u}));
  // Check 64-bit CSR hit offsets.
  REQUIRE(sr.hit_offsets()[0] == (std::vector<uint64_t>{0ULL, 2ULL, 3ULL}));
  REQUIRE(sr.hit_offsets()[1] == (std::vector<uint64_t>{0ULL, 3ULL, 5ULL}));

  sr.convert_layout(StorageLayout::AoS);
  sr.validate();
  REQUIRE(sr.aos_residuals() == aos_before);
}

void test_ownership_move_and_async_snapshot_safety() {
  // Compile-time move-only ownership checks.
  static_assert(!std::is_copy_constructible_v<ExactNormBatch<2, 4>>);
  static_assert(!std::is_copy_assignable_v<ExactNormBatch<2, 4>>);
  static_assert(std::is_move_constructible_v<ExactNormBatch<2, 4>>);
  static_assert(std::is_move_assignable_v<ExactNormBatch<2, 4>>);

  static_assert(!std::is_copy_constructible_v<StrippedResidual>);
  static_assert(!std::is_copy_assignable_v<StrippedResidual>);
  static_assert(!std::is_copy_constructible_v<CofactorBatch64>);
  static_assert(!std::is_copy_constructible_v<CofactorBatch128>);
  static_assert(!std::is_copy_constructible_v<GF2SparseMatrix>);
  static_assert(!std::is_copy_constructible_v<DependencyHistory>);

  // Post-move emptiness & explicit release.
  ExactNormBatch<2, 4> b1(55ULL, 128ULL);
  const SieveCandidate c = SieveCandidate::make(55ULL, 2u, 13, 5ULL);
  b1.push_back(c, std::array<uint32_t, 2>{7u, 0u}, std::array<uint32_t, 4>{9u, 0u, 0u, 0u});

  ExactNormBatch<2, 4> b2 = std::move(b1);
  REQUIRE(b1.empty());
  REQUIRE(b1.is_released());
  b1.assert_released();
  expect_throw<std::logic_error>([&] { b1.validate(); });

  REQUIRE(b2.size() == 1u);
  REQUIRE(b2.candidate(0u) == c);

  // Freeze into immutable shared_ptr<const ...> snapshot for concurrent async readers.
  std::shared_ptr<const ExactNormBatch<2, 4>> snap = std::move(b2).freeze_snapshot();
  REQUIRE(b2.is_released());
  b2.assert_released();

  std::vector<std::thread> readers;
  readers.reserve(4u);
  for (int t = 0; t < 4; ++t) {
    readers.emplace_back([snap, c] {
      for (int iter = 0; iter < 100; ++iter) {
        snap->validate();
        REQUIRE(snap->size() == 1u);
        REQUIRE(snap->candidate(0u) == c);
        REQUIRE(snap->side0_limbs(0u)[0] == 7u);
        REQUIRE(snap->side1_limbs(0u)[0] == 9u);
      }
    });
  }
  for (auto& th : readers) th.join();

  // Explicit release() frees capacity on BitPackedVector, GF2SparseMatrix, DependencyHistory.
  BitPackedVector bv(130ULL);
  bv.set(129ULL, true);
  bv.release();
  bv.assert_released();

  GF2SparseMatrix mat = GF2SparseMatrix::from_rows(4ULL, {{0ULL, 2ULL}, {1ULL, 3ULL}});
  mat.release();
  mat.assert_released();
  expect_throw<std::logic_error>([&] { mat.validate(); });

  DependencyHistory hist;
  const uint64_t l0 = hist.add_leaf(100ULL);
  (void)hist.add_column(l0);
  hist.release();
  hist.assert_released();
  expect_throw<std::logic_error>([&] { hist.validate(); });
}

void test_cofactor_state_machine_and_batches() {
  // Exhaustive 6x6 legal transition verification.
  static_assert(!valid_cofactor_transition(CofactorStatus::PENDING, CofactorStatus::PENDING));
  static_assert(valid_cofactor_transition(CofactorStatus::PENDING, CofactorStatus::WIDE_PENDING));
  static_assert(valid_cofactor_transition(CofactorStatus::PENDING, CofactorStatus::CPU_FALLBACK));
  static_assert(valid_cofactor_transition(CofactorStatus::PENDING, CofactorStatus::ACCEPTED));
  static_assert(valid_cofactor_transition(CofactorStatus::PENDING, CofactorStatus::REJECT));
  static_assert(valid_cofactor_transition(CofactorStatus::PENDING, CofactorStatus::ARITH_ERROR));

  static_assert(!valid_cofactor_transition(CofactorStatus::WIDE_PENDING, CofactorStatus::PENDING));
  static_assert(
      !valid_cofactor_transition(CofactorStatus::WIDE_PENDING, CofactorStatus::WIDE_PENDING));
  static_assert(
      valid_cofactor_transition(CofactorStatus::WIDE_PENDING, CofactorStatus::CPU_FALLBACK));
  static_assert(valid_cofactor_transition(CofactorStatus::WIDE_PENDING, CofactorStatus::ACCEPTED));
  static_assert(valid_cofactor_transition(CofactorStatus::WIDE_PENDING, CofactorStatus::REJECT));
  static_assert(
      valid_cofactor_transition(CofactorStatus::WIDE_PENDING, CofactorStatus::ARITH_ERROR));

  static_assert(!valid_cofactor_transition(CofactorStatus::CPU_FALLBACK, CofactorStatus::PENDING));
  static_assert(
      !valid_cofactor_transition(CofactorStatus::CPU_FALLBACK, CofactorStatus::WIDE_PENDING));
  static_assert(
      !valid_cofactor_transition(CofactorStatus::CPU_FALLBACK, CofactorStatus::CPU_FALLBACK));
  static_assert(valid_cofactor_transition(CofactorStatus::CPU_FALLBACK, CofactorStatus::ACCEPTED));
  static_assert(valid_cofactor_transition(CofactorStatus::CPU_FALLBACK, CofactorStatus::REJECT));
  static_assert(
      valid_cofactor_transition(CofactorStatus::CPU_FALLBACK, CofactorStatus::ARITH_ERROR));

  // Terminal states have zero outgoing transitions (ARITH_ERROR can NEVER be downgraded/swallowed).
  const std::array<CofactorStatus, 6> all_states{
      CofactorStatus::PENDING,      CofactorStatus::WIDE_PENDING, CofactorStatus::ACCEPTED,
      CofactorStatus::REJECT,       CofactorStatus::CPU_FALLBACK, CofactorStatus::ARITH_ERROR,
  };
  for (CofactorStatus from : {CofactorStatus::ACCEPTED, CofactorStatus::REJECT,
                              CofactorStatus::ARITH_ERROR}) {
    REQUIRE(is_terminal_cofactor_status(from));
    for (CofactorStatus to : all_states) {
      REQUIRE(!valid_cofactor_transition(from, to));
    }
  }

  // Mapping from wide.hpp raw status codes.
  REQUIRE(cofactor_status_from_raw(COF_STATUS_PENDING, 2u) == CofactorStatus::PENDING);
  REQUIRE(cofactor_status_from_raw(COF_STATUS_WIDE_PENDING, 2u) == CofactorStatus::WIDE_PENDING);
  REQUIRE(cofactor_status_from_raw(COF_STATUS_REJECT, 2u) == CofactorStatus::REJECT);
  REQUIRE(cofactor_status_from_raw(COF_STATUS_FALLBACK, 2u) == CofactorStatus::CPU_FALLBACK);
  REQUIRE(cofactor_status_from_raw(COF_STATUS_ARITH_ERROR, 2u) == CofactorStatus::ARITH_ERROR);
  REQUIRE(cofactor_status_from_raw(0u, 2u) == CofactorStatus::ACCEPTED);
  REQUIRE(cofactor_status_from_raw(2u, 2u) == CofactorStatus::ACCEPTED);
  expect_throw<std::invalid_argument>([&] { (void)cofactor_status_from_raw(3u, 2u); });

  // CofactorBatch64 tests.
  const SieveCandidate cand = SieveCandidate::make(100ULL, 5u, 17, 6ULL);
  CofactorBatch64 b64(100ULL);
  const uint32_t limbs_15[2] = {15u, 0u};
  const uint32_t limbs_too_wide[3] = {1u, 0u, 1u};
  const size_t i0 = b64.add_from_limbs(cand, 0u, limbs_15, 2u);
  expect_throw<std::overflow_error>([&] { (void)b64.add_from_limbs(cand, 0u, limbs_too_wide, 3u); });

  // Still PENDING -> assert_all_resolved throws.
  expect_throw<std::logic_error>([&] { b64.assert_all_resolved(); });

  // Forged composite certificate rejected.
  expect_throw<std::invalid_argument>([&] {
    b64.transition(i0, CofactorStatus::ACCEPTED, CofactorCertificate{{15ULL}, 2u, 100ULL});
  });
  // Wrong product rejected.
  expect_throw<std::invalid_argument>([&] {
    b64.transition(i0, CofactorStatus::ACCEPTED, CofactorCertificate{{3ULL, 7ULL}, 2u, 100ULL});
  });
  // Exceeds large_prime_bound rejected.
  expect_throw<std::invalid_argument>([&] {
    b64.transition(i0, CofactorStatus::ACCEPTED, CofactorCertificate{{3ULL, 5ULL}, 2u, 4ULL});
  });
  // Valid transition PENDING -> CPU_FALLBACK -> ACCEPTED.
  b64.transition(i0, CofactorStatus::CPU_FALLBACK);
  b64.transition(i0, CofactorStatus::ACCEPTED, CofactorCertificate{{5ULL, 3ULL}, 2u, 100ULL});
  REQUIRE(b64.entry(i0).status == CofactorStatus::ACCEPTED);
  REQUIRE(b64.entry(i0).cert.factors == (std::vector<uint64_t>{3ULL, 5ULL}));
  // Terminal ACCEPTED cannot transition again.
  expect_throw<std::logic_error>([&] { b64.transition(i0, CofactorStatus::REJECT); });

  // ARITH_ERROR is never swallowed.
  const size_t i1 = b64.add_from_limbs(cand, 1u, limbs_15, 2u);
  b64.transition(i1, CofactorStatus::ARITH_ERROR);
  expect_throw<std::logic_error>([&] { b64.assert_no_arith_errors(); });
  expect_throw<std::logic_error>([&] { b64.transition(i1, CofactorStatus::REJECT); });
  expect_throw<std::logic_error>([&] { b64.transition(i1, CofactorStatus::CPU_FALLBACK); });

  // CofactorBatch128 tests (3..4 limbs).
  CofactorBatch128 b128(100ULL);
  // 2-limb residual must route to CofactorBatch64, rejected here.
  const uint32_t limbs_small[3] = {15u, 0u, 0u};
  expect_throw<std::invalid_argument>([&] { (void)b128.add_from_limbs(cand, 1u, limbs_small, 3u); });
  // 5-limb residual (>128 bits) rejected with overflow_error.
  const uint32_t limbs_160[5] = {1u, 0u, 0u, 0u, 1u};
  expect_throw<std::overflow_error>([&] { (void)b128.add_from_limbs(cand, 1u, limbs_160, 5u); });

  // Construct an exact 4-limb (~123-bit) product of two 62-bit primes.
  const uint64_t p1 = find_prime_below((1ULL << 62) - 1ULL);
  const uint64_t p2 = find_prime_below(p1 - 2ULL);
  REQUIRE(prime(p1) && prime(p2) && p1 != p2);
  const uint64_t prod_lo = p1 * p2;
  const uint64_t prod_hi = high_mul(p1, p2);
  REQUIRE(prod_hi > UINT32_MAX);  // guarantees all 4 limbs are used
  const uint32_t limbs_128[4] = {
      static_cast<uint32_t>(prod_lo),
      static_cast<uint32_t>(prod_lo >> 32),
      static_cast<uint32_t>(prod_hi),
      static_cast<uint32_t>(prod_hi >> 32),
  };
  const size_t w0 = b128.add_from_limbs(cand, 1u, limbs_128, 4u);
  REQUIRE(b128.entry(w0).status == CofactorStatus::WIDE_PENDING);
  // Cannot downgrade WIDE_PENDING -> PENDING.
  expect_throw<std::logic_error>([&] { b128.transition(w0, CofactorStatus::PENDING); });
  // Wrong 128-bit certificate rejected.
  expect_throw<std::invalid_argument>([&] {
    b128.transition(w0, CofactorStatus::ACCEPTED, CofactorCertificate{{p1, p1}, 2u, 0ULL});
  });
  // Exact 128-bit certificate accepted (unsorted input {p1, p2} is sorted to {p2, p1}).
  b128.transition(w0, CofactorStatus::ACCEPTED, CofactorCertificate{{p1, p2}, 2u, 0ULL});
  REQUIRE(b128.entry(w0).status == CofactorStatus::ACCEPTED);
  REQUIRE(b128.entry(w0).cert.factors == (std::vector<uint64_t>{p2, p1}));
  b128.assert_all_resolved();
}

void test_verified_relation_boundaries_and_canonical_union() {
  const SieveCandidate cand = SieveCandidate::make(7ULL, 1u, 11, 4ULL);
  auto always_ok = [](const CanonicalRelationKey&, const std::array<std::vector<uint64_t>, 2>&) {
    return true;
  };
  auto always_fail = [](const CanonicalRelationKey&, const std::array<std::vector<uint64_t>, 2>&) {
    return false;
  };
  const std::array<std::vector<uint64_t>, 2> good_factors{{{2ULL, 5ULL}, {3ULL, 7ULL}}};

  // No PENDING, WIDE_PENDING, ARITH_ERROR, CPU_FALLBACK, or REJECT may cross into VerifiedRelation.
  expect_throw<std::logic_error>([&] {
    (void)VerifiedRelation::from_cofactor_outcome(
        cand, {CofactorStatus::PENDING, CofactorStatus::ACCEPTED}, good_factors, always_ok);
  });
  expect_throw<std::logic_error>([&] {
    (void)VerifiedRelation::from_cofactor_outcome(
        cand, {CofactorStatus::ACCEPTED, CofactorStatus::WIDE_PENDING}, good_factors, always_ok);
  });
  expect_throw<std::logic_error>([&] {
    (void)VerifiedRelation::from_cofactor_outcome(
        cand, {CofactorStatus::ARITH_ERROR, CofactorStatus::ACCEPTED}, good_factors, always_ok);
  });
  expect_throw<std::logic_error>([&] {
    (void)VerifiedRelation::from_cofactor_outcome(
        cand, {CofactorStatus::ACCEPTED, CofactorStatus::ARITH_ERROR}, good_factors, always_ok);
  });
  expect_throw<std::logic_error>([&] {
    (void)VerifiedRelation::from_cofactor_outcome(
        cand, {CofactorStatus::CPU_FALLBACK, CofactorStatus::ACCEPTED}, good_factors, always_ok);
  });
  expect_throw<std::invalid_argument>([&] {
    (void)VerifiedRelation::from_cofactor_outcome(
        cand, {CofactorStatus::REJECT, CofactorStatus::ACCEPTED}, good_factors, always_ok);
  });

  // Null verifier hook or failing verifier hook rejected.
  expect_throw<std::invalid_argument>([&] {
    (void)VerifiedRelation::create(11, 4ULL, good_factors, VerifiedRelation::CpuVerifierHook{});
  });
  expect_throw<std::logic_error>(
      [&] { (void)VerifiedRelation::create(11, 4ULL, good_factors, always_fail); });

  // Non-prime factor rejected.
  expect_throw<std::invalid_argument>([&] {
    (void)VerifiedRelation::create(11, 4ULL, {{{4ULL}, {3ULL}}}, always_ok);
  });

  // Pure-core multi-limb product verification (> 128 bits, using >32-bit primes).
  {
    const uint64_t q1 = find_prime_below((1ULL << 40) - 1ULL);
    const uint64_t q2 = find_prime_below(q1 - 2ULL);
    const uint64_t q3 = find_prime_below(q2 - 2ULL);
    const uint64_t q4 = find_prime_below(q3 - 2ULL);
    const Big exact_prod = Big(q1) * Big(q2) * Big(q3) * Big(q4);
    const std::vector<uint32_t> prod_limbs = limbs(exact_prod, 6u);
    REQUIRE(VerifiedRelation::verify_factors_match_norm_limbs({q1, q2, q3, q4}, prod_limbs.data(),
                                                              6u));
    std::vector<uint32_t> bad_limbs = prod_limbs;
    bad_limbs[0] ^= 1u;
    REQUIRE(!VerifiedRelation::verify_factors_match_norm_limbs({q1, q2, q3, q4}, bad_limbs.data(),
                                                               6u));
  }

  // canonical_union invariance under permutations, chunk splits, retries, and resume.
  std::vector<VerifiedRelation> base_rels;
  for (int i = 0; i < 12; ++i) {
    const int64_t a = (i % 2 == 0) ? (2 * i + 1) : -(2 * i + 1);
    const uint64_t b = 2ULL;
    base_rels.push_back(VerifiedRelation::create(
        a, b, {{{2ULL, 5ULL}, {3ULL, find_prime_below(100ULL + 10ULL * static_cast<uint64_t>(i))}}},
        always_ok, static_cast<uint64_t>(i)));
  }
  const std::vector<VerifiedRelation> expected = canonical_union(base_rels);
  REQUIRE(expected.size() == 12u);
  for (size_t i = 1; i < expected.size(); ++i) {
    REQUIRE(expected[i - 1].key() < expected[i].key());
  }

  // 1) Reversed shards + chunk splits + empty shard + duplicate retries with different tile IDs &
  //    permuted prime order.
  std::vector<std::vector<VerifiedRelation>> shards;
  shards.push_back({});  // empty shard
  shards.push_back({base_rels[11], base_rels[3], base_rels[7]});
  shards.push_back({base_rels[0], base_rels[1], base_rels[2], base_rels[3]});  // retry dup of #3
  shards.push_back({base_rels[4], base_rels[5], base_rels[6]});
  shards.push_back({base_rels[8], base_rels[9], base_rels[10]});
  // Add duplicate of base_rels[0] emitted by a different tile_id (999) with reversed factor order.
  shards.push_back({VerifiedRelation::create(
      base_rels[0].a(), base_rels[0].b(),
      {{{5ULL, 2ULL}, {base_rels[0].side_factors(1)[1], base_rels[0].side_factors(1)[0]}}},
      always_ok, 999ULL)});

  const std::vector<VerifiedRelation> merged1 = canonical_union(shards);
  REQUIRE(merged1 == expected);
  for (size_t i = 0; i < expected.size(); ++i) {
    REQUIRE(merged1[i].origin_tile_id() == expected[i].origin_tile_id());
  }

  // 2) 20 random worker/tile permutations and arbitrary splits all yield identical canonical_union.
  std::mt19937_64 rng(20261225ULL);
  for (int trial = 0; trial < 20; ++trial) {
    std::vector<VerifiedRelation> perm = base_rels;
    // Inject random retry duplicates.
    perm.push_back(base_rels[static_cast<size_t>(trial) % base_rels.size()]);
    perm.push_back(base_rels[static_cast<size_t>(trial + 5) % base_rels.size()]);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<std::vector<VerifiedRelation>> split_shards;
    size_t pos = 0;
    while (pos < perm.size()) {
      const size_t chunk = 1u + static_cast<size_t>(rng() % 4u);
      const size_t end = std::min(perm.size(), pos + chunk);
      split_shards.emplace_back(perm.begin() + static_cast<std::ptrdiff_t>(pos),
                                perm.begin() + static_cast<std::ptrdiff_t>(end));
      pos = end;
    }
    REQUIRE(canonical_union(split_shards) == expected);
  }

  // 3) Conflicting prime factorizations for identical canonical (a, b) key must throw.
  const VerifiedRelation conflict = VerifiedRelation::create(
      base_rels[0].a(), base_rels[0].b(), {{{2ULL, 7ULL}, {3ULL, 11ULL}}}, always_ok, 888ULL);
  expect_throw<std::logic_error>([&] {
    (void)canonical_union(std::vector<VerifiedRelation>{base_rels[0], conflict});
  });
}

void test_cpu_reference_zero_diff_roundtrip() {
  const Big N("1000036000099");  // 1000003 * 1000033
  Polynomial f = choose(N, 3, 2000, 64, 16);
  const V B = 100;
  auto fb = factorbase(f, B, 4096);
  Tile t = lattice(0, 0, 64, 16, 1, 0);
  std::array<std::vector<Entry>, 2> es{entries(fb[0], t), entries(fb[1], t)};
  Options o;
  o.lp = 1000;
  o.k = 2;
  o.all = true;
  o.rho = 10000;
  Layout l = layout(f, t, o);
  const uint32_t L0 = spec_limbs(l.spec, 0);
  const uint32_t L1 = spec_limbs(l.spec, 1);
  REQUIRE(L0 <= 2u && L1 <= 4u);

  // Build CPU reference WideBatch + CSR hits.
  WideBatch wb = cpu_wide(t, es, o, l);
  HitLists hits = collect_hits(t, es, wb.candidates);
  wb.has_hits = true;
  for (int s = 0; s < 2; ++s) {
    wb.hit_offsets[s].push_back(0ULL);
    for (const auto& hv : hits[s]) {
      wb.hit_primes[s].insert(wb.hit_primes[s].end(), hv.begin(), hv.end());
      wb.hit_offsets[s].push_back(static_cast<uint64_t>(wb.hit_primes[s].size()));
    }
  }
  REQUIRE(!wb.candidates.empty());

  // Stage 2: ExactNormBatch<2, 4> round-trip vs WideBatch (zero diff).
  ExactNormBatch<2, 4> norm_batch = ExactNormBatch<2, 4>::from_wide_batch(1ULL, wb);
  REQUIRE(norm_batch.matches_wide_batch(wb));
  WideBatch wb_rt = norm_batch.to_wide_batch();
  REQUIRE(wb_rt.candidates.size() == wb.candidates.size());
  REQUIRE(norm_batch.matches_wide_batch(wb_rt));

  // Stage 3: StrippedResidual (AoS and SoA) vs WideBatch (zero diff).
  StrippedResidual sr_aos = StrippedResidual::from_wide_batch(1ULL, wb, StorageLayout::AoS);
  StrippedResidual sr_soa = StrippedResidual::from_wide_batch(1ULL, wb, StorageLayout::SoA);
  sr_aos.release_sieve_buffers();
  sr_aos.release_norms();
  sr_aos.assert_ready_for_cofactoring();
  sr_soa.release_sieve_buffers();
  sr_soa.release_norms();
  sr_soa.assert_ready_for_cofactoring();

  for (size_t i = 0; i < wb.candidates.size(); ++i) {
    REQUIRE(sr_aos.read_side_limbs(i, 0) == sr_soa.read_side_limbs(i, 0));
    REQUIRE(sr_aos.read_side_limbs(i, 1) == sr_soa.read_side_limbs(i, 1));
  }

  // Stage 4 -> Stage 5: CofactorBatch64 -> VerifiedRelation with independent math_core verifier.
  auto math_core_verifier = [&f](const CanonicalRelationKey& key,
                                 const std::array<std::vector<uint64_t>, 2>& factors) -> bool {
    if (key.b > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
    const Candidate c{0u, key.a, static_cast<int64_t>(key.b)};
    for (int s = 0; s < 2; ++s) {
      const Big expected = ab(norm(f, c, s));
      if (expected == 0) return false;
      Big prod = 1;
      for (uint64_t p : factors[s]) {
        if (!prime(p)) return false;
        prod *= p;
      }
      if (prod != expected) return false;
    }
    return true;
  };

  std::vector<VerifiedRelation> contract_rels;
  for (size_t i = 0; i < sr_aos.size(); ++i) {
    const SieveCandidate& sc = sr_aos.candidates()[i];
    CofactorBatch64 cbatch(1ULL);
    std::array<CofactorStatus, 2> statuses{};
    std::array<std::vector<uint64_t>, 2> full_factors{};
    bool sides_fit_u64 = true;
    for (int s = 0; s < 2; ++s) {
      const auto rlimbs = sr_aos.read_side_limbs(i, s);
      const Big rval = fromlimbs(rlimbs.data(), static_cast<V>(rlimbs.size()));
      if (rval == 0 || rval > UINT64_MAX) {
        sides_fit_u64 = false;
        break;
      }
      const size_t eidx =
          cbatch.add_from_limbs(sc, static_cast<uint8_t>(s), rlimbs.data(),
                                static_cast<uint32_t>(rlimbs.size()));
      std::vector<U> extra;
      const Options so = side_options(o, s);
      if (rval <= side_bound(o, s) &&
          split(rval, so, U(sc.pos) + 31ULL * static_cast<uint64_t>(s) + 1ULL, extra)) {
        cbatch.transition(eidx, CofactorStatus::ACCEPTED,
                          CofactorCertificate{extra, so.k, so.lp});
        // Collect small stripped prime factors from CSR hits + cofactor primes.
        Big n_exact = ab(norm(f, sc.to_candidate(), s));
        const uint64_t h_lo = sr_aos.hit_offsets()[s][i];
        const uint64_t h_hi = sr_aos.hit_offsets()[s][i + 1];
        for (uint64_t j = h_lo; j < h_hi; ++j) {
          const uint32_t p = sr_aos.hit_primes()[s][static_cast<size_t>(j)];
          while (n_exact % p == 0) {
            full_factors[s].push_back(p);
            n_exact /= p;
          }
        }
        REQUIRE(n_exact == rval);
        full_factors[s].insert(full_factors[s].end(), extra.begin(), extra.end());
      } else {
        cbatch.transition(eidx, CofactorStatus::REJECT);
      }
      statuses[s] = cbatch.entry(eidx).status;
    }
    if (!sides_fit_u64) continue;
    cbatch.assert_all_resolved();
    if (statuses[0] == CofactorStatus::ACCEPTED && statuses[1] == CofactorStatus::ACCEPTED) {
      contract_rels.push_back(VerifiedRelation::from_cofactor_outcome(
          sc, statuses, std::move(full_factors), math_core_verifier));
    }
  }

  // Compare against gnfs::verify(..., raw=true) CPU reference: must be ZERO DIFF!
  auto chars = characters(f, o.lp, 8);
  const size_t res_stride = static_cast<size_t>(wb.res_limbs[0]) + wb.res_limbs[1];
  std::vector<VerifiedRelation> ref_rels;
  for (size_t i = 0; i < wb.candidates.size(); ++i) {
    Rel rel;
    if (verify(f, t, hits, i, chars, o, wb.candidates[i], wb.residuals.data() + i * res_stride, rel,
               wb, /*raw=*/true)) {
      const CanonicalRelationKey ck = canonicalize_signed_coords(rel.c.a, rel.c.b);
      ref_rels.push_back(VerifiedRelation::create(ck.a, ck.b, rel.factors, math_core_verifier, 1ULL));
    }
  }

  const auto canon_contract = canonical_union(contract_rels);
  const auto canon_ref = canonical_union(ref_rels);
  REQUIRE(!canon_ref.empty());
  REQUIRE(canon_contract == canon_ref);

  // Stripe-splitting the tile into 3 stripes and taking canonical_union must match unsplit tile!
  const auto stripes = split_tile_stripes(t, 3u);
  std::vector<std::vector<VerifiedRelation>> stripe_shards;
  for (size_t si = 0; si < stripes.size(); ++si) {
    WideBatch sub = cpu_wide(stripes[si], es, o, l);
    HitLists sh = collect_hits(stripes[si], es, sub.candidates);
    const size_t sstride = static_cast<size_t>(sub.res_limbs[0]) + sub.res_limbs[1];
    std::vector<VerifiedRelation> srels;
    for (size_t i = 0; i < sub.candidates.size(); ++i) {
      Rel rel;
      if (verify(f, stripes[si], sh, i, chars, o, sub.candidates[i],
                 sub.residuals.data() + i * sstride, rel, sub, /*raw=*/true)) {
        const CanonicalRelationKey ck = canonicalize_signed_coords(rel.c.a, rel.c.b);
        srels.push_back(VerifiedRelation::create(ck.a, ck.b, rel.factors, math_core_verifier,
                                                 static_cast<uint64_t>(si + 10u)));
      }
    }
    stripe_shards.push_back(std::move(srels));
  }
  REQUIRE(canonical_union(stripe_shards) == canon_ref);
}

void test_gf2_sparse_matrix_bitpacked_and_dependency_history() {
  // 1) BitPackedVector boundary bit lengths & tail-bit zeroing invariant.
  for (uint64_t len : {0ULL, 1ULL, 63ULL, 64ULL, 65ULL, 127ULL, 128ULL, 129ULL, 257ULL}) {
    BitPackedVector v(len);
    v.validate();
    REQUIRE(v.is_zero());
    REQUIRE(v.popcount() == 0ULL);
    if (len > 0) {
      v.set(0ULL, true);
      v.set(len - 1ULL, true);
      v.validate();
      REQUIRE(v.get(0ULL));
      REQUIRE(v.get(len - 1ULL));
      REQUIRE(v.popcount() == (len == 1ULL ? 1ULL : 2ULL));
      expect_throw<std::out_of_range>([&] { (void)v.get(len); });
      expect_throw<std::out_of_range>([&] { v.set(len, true); });
    }
  }

  // Non-zero tail bits rejected by from_words / validate.
  expect_throw<std::logic_error>(
      [] { (void)BitPackedVector::from_words(65ULL, std::vector<uint64_t>{0ULL, 2ULL}); });
  BitPackedVector valid_tail =
      BitPackedVector::from_words(65ULL, std::vector<uint64_t>{0xFFFFFFFFFFFFFFFFULL, 1ULL});
  REQUIRE(valid_tail.popcount() == 65ULL);

  // xor_inplace & dot_gf2.
  BitPackedVector a(70ULL), b(70ULL);
  a.set(0ULL);
  a.set(63ULL);
  a.set(69ULL);
  b.set(63ULL);
  b.set(64ULL);
  b.set(69ULL);
  REQUIRE(!a.dot_gf2(b));  // shared bits: {63, 69} -> parity 2 % 2 == 0
  b.flip(0ULL);
  REQUIRE(a.dot_gf2(b));   // shared bits: {0, 63, 69} -> parity 3 % 2 == 1
  a.xor_inplace(b);        // symmetric diff: {64}
  REQUIRE(a.popcount() == 1ULL && a.get(64ULL));
  expect_throw<std::invalid_argument>([&] { a.xor_inplace(BitPackedVector(69ULL)); });
  expect_throw<std::invalid_argument>([&] { (void)a.dot_gf2(BitPackedVector(69ULL)); });

  // 2) GF2SparseMatrix kernel checks & invariant validation.
  // Matrix M (3 x 4):
  //   row 0: cols {0, 1, 2}
  //   row 1: cols {1, 2, 3}
  //   row 2: cols {0, 3}
  // Kernel vector x = [1, 1, 0, 1]^T:
  //   row 0: 1 ^ 1 ^ 0 = 0
  //   row 1: 1 ^ 0 ^ 1 = 0
  //   row 2: 1 ^ 1 = 0
  GF2SparseMatrix m = GF2SparseMatrix::from_rows(4ULL, {{0ULL, 1ULL, 2ULL}, {1ULL, 2ULL, 3ULL}, {0ULL, 3ULL}});
  m.validate();
  REQUIRE(m.num_rows() == 3ULL && m.num_cols() == 4ULL && m.nnz() == 8ULL);

  BitPackedVector x_ker(4ULL);
  x_ker.set(0ULL);
  x_ker.set(1ULL);
  x_ker.set(3ULL);
  REQUIRE(m.matvec_gf2(x_ker).is_zero());
  REQUIRE(m.is_kernel_vector(x_ker, /*require_nonzero=*/true));

  BitPackedVector x_nonker(4ULL);
  x_nonker.set(0ULL);
  x_nonker.set(1ULL);
  const BitPackedVector syn = m.matvec_gf2(x_nonker);
  REQUIRE(!syn.is_zero() && !syn.get(0ULL) && syn.get(1ULL) && syn.get(2ULL));
  REQUIRE(!m.is_kernel_vector(x_nonker, /*require_nonzero=*/true));

  BitPackedVector x_zero(4ULL);
  REQUIRE(!m.is_kernel_vector(x_zero, /*require_nonzero=*/true));
  REQUIRE(m.is_kernel_vector(x_zero, /*require_nonzero=*/false));

  // Unsorted / duplicate / out-of-bounds rejected.
  expect_throw<std::invalid_argument>([&] { (void)GF2SparseMatrix::from_rows(4ULL, {{2ULL, 1ULL}}); });
  expect_throw<std::invalid_argument>([&] { (void)GF2SparseMatrix::from_rows(4ULL, {{1ULL, 1ULL}}); });
  expect_throw<std::out_of_range>([&] { (void)GF2SparseMatrix::from_rows(4ULL, {{0ULL, 4ULL}}); });
  // reduce_mod2 cancels duplicates cleanly.
  GF2SparseMatrix m_red = GF2SparseMatrix::from_rows(4ULL, {{2ULL, 0ULL, 2ULL, 1ULL}}, true);
  REQUIRE(m_red.col_indices() == (std::vector<uint64_t>{0ULL, 1ULL}));

  // 3) 64-bit matrix column indices (> UINT32_MAX): zero 32-bit cap!
  const uint64_t big_cols = (1ULL << 40);
  const uint64_t cA = (1ULL << 35) + 3ULL;
  const uint64_t cB = (1ULL << 38) + 9ULL;
  const uint64_t cC = (1ULL << 39) + 17ULL;
  GF2SparseMatrix m64 = GF2SparseMatrix::from_rows(big_cols, {{cA, cB}, {cB, cC}, {cA, cC}});
  m64.validate();
  REQUIRE(m64.is_kernel_support({cA, cB, cC}));
  REQUIRE(!m64.is_kernel_support({cA, cB}));

  // 4) GF2SparseMatrix external-memory binary serialization & corruption rejection.
  {
    std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
    m64.serialize(ss);
    ss.seekg(0);
    GF2SparseMatrix m64_stream = GF2SparseMatrix::deserialize(ss);
    REQUIRE(m64_stream == m64);

    const std::vector<uint8_t> bytes = m64.serialize_to_bytes();
    GF2SparseMatrix m64_bytes = GF2SparseMatrix::deserialize_from_bytes(bytes);
    REQUIRE(m64_bytes == m64);

    // Truncated at every prefix length -> rejected.
    for (size_t cut : {size_t(0), size_t(4), size_t(39), bytes.size() - 9, bytes.size() - 1}) {
      std::vector<uint8_t> trunc(bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(cut));
      expect_throw<std::runtime_error>([&] { (void)GF2SparseMatrix::deserialize_from_bytes(trunc); });
      std::string sstr(reinterpret_cast<const char*>(trunc.data()), trunc.size());
      std::istringstream iss(sstr, std::ios::binary);
      expect_throw<std::runtime_error>([&] { (void)GF2SparseMatrix::deserialize(iss); });
    }

    // Bad magic.
    auto bad_magic = bytes;
    bad_magic[0] = 'X';
    expect_throw<std::runtime_error>([&] { (void)GF2SparseMatrix::deserialize_from_bytes(bad_magic); });

    // Unsupported version.
    auto bad_ver = bytes;
    bad_ver[8] = 2u;
    expect_throw<std::runtime_error>([&] { (void)GF2SparseMatrix::deserialize_from_bytes(bad_ver); });

    // Non-zero flags.
    auto bad_flags = bytes;
    bad_flags[12] = 1u;
    expect_throw<std::runtime_error>([&] { (void)GF2SparseMatrix::deserialize_from_bytes(bad_flags); });

    // Single-bit flip in payload -> checksum mismatch.
    auto bad_payload = bytes;
    bad_payload[GF2SparseMatrix::kHeaderBytes + 1] ^= 0x01u;
    expect_throw<std::runtime_error>(
        [&] { (void)GF2SparseMatrix::deserialize_from_bytes(bad_payload); });

    // Single-bit flip in checksum trailer -> checksum mismatch.
    auto bad_tag = bytes;
    bad_tag.back() ^= 0x80u;
    expect_throw<std::runtime_error>([&] { (void)GF2SparseMatrix::deserialize_from_bytes(bad_tag); });

    // Trailing garbage -> rejected.
    auto trailing = bytes;
    trailing.push_back(0u);
    expect_throw<std::runtime_error>([&] { (void)GF2SparseMatrix::deserialize_from_bytes(trailing); });

    // Corrupt unsorted column index WITH recomputed valid checksum -> validate() still rejects!
    auto forged = m.serialize_to_bytes();
    // Row 0 has cols {0, 1, 2} starting at header + (3+1)*8 = 40 + 32 = 72; overwrite col[0]=0 -> 2.
    forged[72] = 2u;
    const uint64_t new_tag = detail::fnv1a_update(detail::kFnv1aOffsetBasis, forged.data(),
                                                  forged.size() - GF2SparseMatrix::kTrailerBytes);
    for (unsigned i = 0; i < 8; ++i) {
      forged[forged.size() - 8 + i] = static_cast<uint8_t>((new_tag >> (i * 8)) & 0xFFULL);
    }
    expect_throw<std::logic_error>([&] { (void)GF2SparseMatrix::deserialize_from_bytes(forged); });

    // OOM-bomb stream header (claims 10^12 rows in 48 bytes) -> fails cleanly without huge alloc.
    std::vector<uint8_t> bomb;
    bomb.insert(bomb.end(), GF2SparseMatrix::kMagic.begin(), GF2SparseMatrix::kMagic.end());
    detail::append_le32(bomb, GF2SparseMatrix::kFormatVersion);
    detail::append_le32(bomb, 0u);
    detail::append_le64(bomb, 1000000000000ULL);
    detail::append_le64(bomb, 10ULL);
    detail::append_le64(bomb, 0ULL);
    detail::append_le64(bomb, 0ULL);
    std::string bstr(reinterpret_cast<const char*>(bomb.data()), bomb.size());
    std::istringstream bss(bstr, std::ios::binary);
    expect_throw<std::runtime_error>([&] { (void)GF2SparseMatrix::deserialize(bss); });
  }

  // 5) DependencyHistory: 64-bit relation IDs, diamond DAG XOR cancellation, kernel expansion,
  //    and serialization + integrity validation.
  {
    const uint64_t rel0 = (1ULL << 40) + 101ULL;
    const uint64_t rel1 = (1ULL << 41) + 202ULL;
    const uint64_t rel2 = (1ULL << 42) + 303ULL;
    const uint64_t rel3 = std::numeric_limits<uint64_t>::max() - 7ULL;

    DependencyHistory h;
    const uint64_t n0 = h.add_leaf(rel0);
    const uint64_t n1 = h.add_leaf(rel1);
    const uint64_t n2 = h.add_leaf(rel2);
    const uint64_t n3 = h.add_leaf(rel3);

    // Diamond merge: n4 = n0 ^ n1, n5 = n1 ^ n2, n6 = n4 ^ n5 = n0 ^ n2 (n1 cancels!).
    const uint64_t n4 = h.merge_nodes(n0, n1);
    const uint64_t n5 = h.merge_nodes(n1, n2);
    const uint64_t n6 = h.merge_nodes(n4, n5);
    const uint64_t n_self = h.merge_nodes(n4, n4);

    // Cannot add leaf after merge nodes exist.
    expect_throw<std::logic_error>([&] { (void)h.add_leaf(999ULL); });

    REQUIRE(h.expand_node(n6) == (std::vector<uint64_t>{rel0, rel2}));
    REQUIRE(h.expand_node(n_self).empty());

    // Bind 4 matrix columns corresponding to m (3 x 4) above:
    //   col 0 -> n4 = {rel0, rel1}
    //   col 1 -> n5 = {rel1, rel2}
    //   col 2 -> n2 = {rel2}
    //   col 3 -> n3 = {rel3}
    REQUIRE(h.add_column(n4) == 0ULL);
    REQUIRE(h.add_column(n5) == 1ULL);
    REQUIRE(h.add_column(n2) == 2ULL);
    REQUIRE(h.add_column(n3) == 3ULL);
    h.validate();

    // Kernel vector x_ker = [1, 1, 0, 1]^T -> col0 ^ col1 ^ col3 = {rel0, rel2, rel3} (rel1 cancels!).
    const std::vector<uint64_t> dep_ids = h.expand_kernel_vector(x_ker);
    REQUIRE(dep_ids == (std::vector<uint64_t>{rel0, rel2, rel3}));

    // Stream + byte-buffer serialization round-trip.
    std::stringstream hss(std::ios::in | std::ios::out | std::ios::binary);
    h.serialize(hss);
    hss.seekg(0);
    DependencyHistory h_stream = DependencyHistory::deserialize(hss);
    REQUIRE(h_stream == h);
    REQUIRE(h_stream.expand_kernel_vector(x_ker) == dep_ids);

    const std::vector<uint8_t> hbytes = h.serialize_to_bytes();
    DependencyHistory h_rt = DependencyHistory::deserialize_from_bytes(hbytes);
    REQUIRE(h_rt == h);

    // Corrupt checksum rejected.
    auto bad_h = hbytes;
    bad_h[DependencyHistory::kHeaderBytes + 2] ^= 0x10u;
    expect_throw<std::runtime_error>([&] { (void)DependencyHistory::deserialize_from_bytes(bad_h); });

    // Truncated rejected.
    std::vector<uint8_t> htrunc(hbytes.begin(), hbytes.end() - 4);
    expect_throw<std::runtime_error>([&] { (void)DependencyHistory::deserialize_from_bytes(htrunc); });

    // Cyclic DAG rejected directly in constructor.
    expect_throw<std::logic_error>([&] {
      (void)DependencyHistory({rel0, rel1}, {{0ULL, 2ULL}}, {2ULL});  // node 2 references itself!
    });

    // Out-of-range column binding rejected.
    expect_throw<std::out_of_range>(
        [&] { (void)DependencyHistory({rel0}, {}, {1ULL}); });
  }
}

}  // namespace

int main() {
  test_sieve_candidate_and_boundaries();
  test_exact_norm_batch_capacity_and_overflow();
  test_stripped_residual_layouts_and_early_release();
  test_ownership_move_and_async_snapshot_safety();
  test_cofactor_state_machine_and_batches();
  test_verified_relation_boundaries_and_canonical_union();
  test_cpu_reference_zero_diff_roundtrip();
  test_gf2_sparse_matrix_bitpacked_and_dependency_history();
  std::cout << "stage_contracts_unit ok\n";
  return 0;
}
