#include "src/device_boundary.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

using namespace gnfs;

template <class Ex, class Fn>
void expect_throw(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Ex&) {
    threw = true;
  }
  assert(threw);
}

// Compile-time single-GPU zero-overhead and constexpr checks.
constexpr WorkUnitKey kConstexprKey{42ULL, 100003ULL, 54321ULL, 7ULL};
constexpr uint64_t kConstexprSeedA = derive_work_seed(0x123456789abcdef0ULL, kConstexprKey);
constexpr uint64_t kConstexprSeedB = derive_work_seed(0x123456789abcdef0ULL, kConstexprKey);
static_assert(kConstexprSeedA == kConstexprSeedB, "derive_work_seed must be constexpr deterministic");
static_assert(SingleGpuTag::kDefaultDeviceOrdinal == 0, "default single GPU ordinal must be 0");
static_assert(SingleGpuTag::device().is_default(), "SingleGpuTag device must be default");
static_assert(DeviceContextOwnership::single_gpu().is_affinity_valid(),
              "single_gpu ownership descriptor must be affinity-valid at compile time");

void test_seed_invariance_and_distinctness() {
  const uint64_t job_seed = 0xfeedfacecafebeefULL;
  const WorkUnitKey key{17ULL, 250007ULL, 19412ULL, 3ULL};
  const uint64_t baseline = derive_work_seed(job_seed, key);

  // Invariance across simulated physical assignments (device ordinal, stream slot, worker count).
  for (uint32_t dev_ord : {0u, 1u, 2u, 3u, 7u}) {
    const DeviceId dev{dev_ord};
    for (uint32_t stream_slot : {0u, 1u, 2u, 5u}) {
      for (uint32_t worker_count : {1u, 2u, 4u, 8u}) {
        (void)dev;
        (void)stream_slot;
        (void)worker_count;
        assert(derive_work_seed(job_seed, key) == baseline);
      }
    }
  }

  // Distinctness across varying logical_work_id, special_q, root, row_index, and job_seed.
  std::set<uint64_t> seen;
  for (uint64_t id = 0; id < 16; ++id) {
    for (uint64_t row = 0; row < 4; ++row) {
      WorkUnitKey k{id, 100003ULL + id * 2ULL, 11ULL + id * 3ULL, row};
      const uint64_t s = derive_work_seed(job_seed, k);
      assert(seen.insert(s).second);
    }
  }
  assert(derive_work_seed(job_seed + 1ULL, key) != baseline);

  // Field-swap asymmetry: permuting field values must produce distinct seeds.
  const WorkUnitKey p0{1ULL, 2ULL, 3ULL, 4ULL};
  const WorkUnitKey p1{2ULL, 1ULL, 3ULL, 4ULL};
  const WorkUnitKey p2{1ULL, 3ULL, 2ULL, 4ULL};
  const WorkUnitKey p3{1ULL, 2ULL, 4ULL, 3ULL};
  std::set<uint64_t> swapped{derive_work_seed(job_seed, p0), derive_work_seed(job_seed, p1),
                             derive_work_seed(job_seed, p2), derive_work_seed(job_seed, p3)};
  assert(swapped.size() == 4);

  // Candidate seeds are deterministic and distinct per candidate position.
  assert(derive_candidate_seed(baseline, 100ULL) == derive_candidate_seed(baseline, 100ULL));
  assert(derive_candidate_seed(baseline, 100ULL) != derive_candidate_seed(baseline, 101ULL));
}

void test_single_gpu_identity_and_zero_copy() {
  std::vector<WorkUnitKey> work;
  for (uint64_t i = 0; i < 16; ++i) {
    work.push_back(WorkUnitKey{i, 50021ULL + i * 2ULL, 100ULL + i, i % 3ULL});
  }

  // SingleGpuTag pass-through view adds zero copies.
  const auto& view = single_gpu_work_view(SingleGpuTag{}, work);
  assert(&view == &work);
  assert(view.data() == work.data());

  // Move overload with worker_count == 1 moves the buffer with zero element copies or reordering.
  std::vector<WorkUnitKey> movable = work;
  const WorkUnitKey* original_ptr = movable.data();
  SpecialQPartition moved_part = partition_special_q(std::move(movable), 1u);
  assert(moved_part.worker_count == 1u);
  assert(moved_part.workers.size() == 1u);
  assert(moved_part.workers[0].data() == original_ptr);
  assert(moved_part.workers[0] == work);
  verify_partition_invariants(work, moved_part);

  // Const-ref overload with worker_count == 1 preserves exact order and identity.
  SpecialQPartition ref_part = partition_special_q(work, 1u);
  assert(ref_part.worker_count == 1u);
  assert(ref_part.workers[0] == work);
  verify_partition_invariants(work, ref_part);
}

void test_special_q_partition_invariants() {
  // Invalid worker_count == 0 must throw.
  const std::vector<WorkUnitKey> empty;
  expect_throw<std::invalid_argument>([&] { (void)partition_special_q(empty, 0u); });
  expect_throw<std::invalid_argument>([] {
    std::vector<WorkUnitKey> tmp;
    (void)partition_special_q(std::move(tmp), 0u);
  });

  // Empty input for K = 1, 2, 4, 8.
  for (uint32_t k : {1u, 2u, 4u, 8u}) {
    SpecialQPartition p = partition_special_q(empty, k);
    assert(p.worker_count == k);
    assert(p.workers.size() == k);
    assert(p.total_work_units() == 0u);
    verify_partition_invariants(empty, p);
  }

  // K > N case (N = 3, K = 8).
  const std::vector<WorkUnitKey> small{
      WorkUnitKey{10ULL, 10007ULL, 123ULL, 0ULL},
      WorkUnitKey{11ULL, 10009ULL, 456ULL, 0ULL},
      WorkUnitKey{12ULL, 10037ULL, 789ULL, 1ULL},
  };
  {
    SpecialQPartition p = partition_special_q(small, 8u);
    assert(p.worker_count == 8u);
    assert(p.total_work_units() == 3u);
    size_t non_empty = 0;
    for (const auto& bucket : p.workers) {
      if (!bucket.empty()) ++non_empty;
      assert(bucket.size() <= 1u);
    }
    assert(non_empty == 3u);
    verify_partition_invariants(small, p);
  }

  // General N = 37 across K = 1, 2, 4, 8: coverage, disjointness, balance, determinism.
  std::vector<WorkUnitKey> work;
  work.reserve(37);
  for (uint64_t i = 0; i < 37; ++i) {
    work.push_back(WorkUnitKey{1000ULL + i, 200003ULL + i * 2ULL, 77ULL + i * 5ULL, i % 4ULL});
  }
  for (uint32_t k : {1u, 2u, 4u, 8u}) {
    SpecialQPartition p1 = partition_special_q(work, k);
    SpecialQPartition p2 = partition_special_q(work, k);
    assert(p1.workers == p2.workers);
    verify_partition_invariants(work, p1);

    size_t min_sz = work.size();
    size_t max_sz = 0;
    for (const auto& bucket : p1.workers) {
      min_sz = std::min(min_sz, bucket.size());
      max_sz = std::max(max_sz, bucket.size());
    }
    assert(max_sz - min_sz <= 1u);
  }

  // Negative checks on verify_partition_invariants: overlap, missing work, reordered K=1.
  {
    SpecialQPartition overlapping = partition_special_q(small, 2u);
    overlapping.workers[1].push_back(overlapping.workers[0].front());
    expect_throw<std::logic_error>([&] { verify_partition_invariants(small, overlapping); });
  }
  {
    SpecialQPartition incomplete = partition_special_q(small, 2u);
    incomplete.workers[0].pop_back();
    expect_throw<std::logic_error>([&] { verify_partition_invariants(small, incomplete); });
  }
  {
    SpecialQPartition reordered = partition_special_q(small, 1u);
    std::reverse(reordered.workers[0].begin(), reordered.workers[0].end());
    expect_throw<std::logic_error>([&] { verify_partition_invariants(small, reordered); });
  }
}

// Deterministic synthetic relation generator where adjacent special-q work units
// intentionally discover overlapping (a, b) relations (simulating multi-q smooth hits).
std::vector<CanonicalRelation> simulate_work_unit_relations(uint64_t job_seed,
                                                            const WorkUnitKey& key,
                                                            bool reverse_emission_order) {
  const uint64_t seed = derive_work_seed(job_seed, key);
  const int64_t base_id = static_cast<int64_t>(key.logical_work_id);

  // Build 4 relations per work unit:
  //   - 2 unique to this work unit
  //   - 1 shared with logical_work_id % 6 (cross-worker duplicate)
  //   - 1 globally shared relation (discovered by multiple special-q lattices)
  auto make_coprime_rel = [](int64_t a, int64_t b) -> CanonicalRelation {
    while (gcd_u64(abs_u64(a), static_cast<uint64_t>(b)) != 1ULL) ++a;
    // Certificate hash depends solely on canonical (a, b) (independent of which q found it).
    const uint64_t cert = splitmix64_mix(static_cast<uint64_t>(a) ^
                                         splitmix64_mix(static_cast<uint64_t>(b)));
    return CanonicalRelation{a, b, cert};
  };

  std::vector<CanonicalRelation> rels;
  rels.push_back(make_coprime_rel(base_id * 101 - 500, 1 + (base_id % 7) * 2));
  rels.push_back(make_coprime_rel(static_cast<int64_t>(seed & 0x3fffULL) + base_id * 17 + 1,
                                  3 + (base_id % 5) * 4));
  // Overlapping relation across work units sharing logical_work_id % 6.
  const int64_t group = base_id % 6;
  rels.push_back(make_coprime_rel(-1000 - group * 31, 13 + group * 2));
  // Overlapping relation discovered by every work unit.
  rels.push_back(make_coprime_rel(7919, 104729));

  if (reverse_emission_order) {
    std::reverse(rels.begin(), rels.end());
  }
  return rels;
}

void test_issue41_exact_dedup_canonical_union() {
  const uint64_t job_seed = 0xabcdef0123456789ULL;
  std::vector<WorkUnitKey> work;
  work.reserve(24);
  for (uint64_t i = 0; i < 24; ++i) {
    work.push_back(WorkUnitKey{i, 300007ULL + i * 2ULL, 1009ULL + i * 13ULL, i % 2ULL});
  }

  // 1-GPU sequential execution (K = 1).
  const SpecialQPartition p1 = partition_special_q(work, 1u);
  std::vector<DurableCommitEnvelope> seq_envelopes;
  for (const auto& k : p1.workers[0]) {
    seq_envelopes.push_back(
        make_commit_envelope(job_seed, k, simulate_work_unit_relations(job_seed, k, false)));
  }
  const std::vector<CanonicalRelation> canonical_1gpu =
      merge_canonical_relations(seq_envelopes, job_seed);
  // Expect fewer canonical relations than raw emitted (24 * 4 = 96) due to exact dedup.
  assert(canonical_1gpu.size() < 24u * 4u);
  assert(canonical_1gpu.size() > 24u);

  // 4-worker out-of-order execution (reversed worker order, reversed per-worker completion,
  // and reversed intra-tile relation emission order).
  const SpecialQPartition p4 = partition_special_q(work, 4u);
  verify_partition_invariants(work, p4);
  std::vector<DurableCommitEnvelope> par4_envelopes;
  const std::array<uint32_t, 4> worker_order{2u, 0u, 3u, 1u};
  for (uint32_t w : worker_order) {
    const auto& bucket = p4.workers[w];
    for (size_t idx = bucket.size(); idx-- > 0;) {
      const auto& k = bucket[idx];
      par4_envelopes.push_back(
          make_commit_envelope(job_seed, k, simulate_work_unit_relations(job_seed, k, (w % 2u) == 1u)));
    }
  }
  const std::vector<CanonicalRelation> canonical_4gpu =
      merge_canonical_relations(par4_envelopes, job_seed);
  assert(canonical_4gpu == canonical_1gpu);

  // 8-worker interleaved completion order.
  const SpecialQPartition p8 = partition_special_q(work, 8u);
  verify_partition_invariants(work, p8);
  std::vector<DurableCommitEnvelope> par8_envelopes;
  size_t max_len = 0;
  for (const auto& b : p8.workers) max_len = std::max(max_len, b.size());
  for (size_t step = 0; step < max_len; ++step) {
    for (uint32_t w = 8u; w-- > 0;) {
      if (step < p8.workers[w].size()) {
        const auto& k = p8.workers[w][step];
        par8_envelopes.push_back(
            make_commit_envelope(job_seed, k, simulate_work_unit_relations(job_seed, k, true)));
      }
    }
  }
  const std::vector<CanonicalRelation> canonical_8gpu =
      merge_canonical_relations(par8_envelopes, job_seed);
  assert(canonical_8gpu == canonical_1gpu);

  // Verify strict sortedness and uniqueness of (a, b) in canonical output.
  for (size_t i = 0; i < canonical_1gpu.size(); ++i) {
    assert(canonical_1gpu[i].is_valid());
    if (i > 0) {
      assert(!canonical_1gpu[i - 1].same_ab(canonical_1gpu[i]));
      assert(canonical_1gpu[i - 1] < canonical_1gpu[i]);
    }
  }

  // Negative checks enforcing the #41 durable commit contract:
  // 1) exact_dedup_required == false must be rejected.
  {
    auto bad = seq_envelopes;
    bad[0].exact_dedup_required = false;
    expect_throw<std::logic_error>([&] { (void)merge_canonical_relations(bad, job_seed); });
  }
  // 2) Tampered deterministic_seed must be rejected.
  {
    auto bad = seq_envelopes;
    bad[1].deterministic_seed ^= 1ULL;
    expect_throw<std::logic_error>([&] { (void)merge_canonical_relations(bad, job_seed); });
  }
  // 3) Non-canonical relation (b <= 0 or gcd(|a|, b) > 1) must be rejected.
  {
    auto bad_b = seq_envelopes;
    bad_b[0].relations.push_back(CanonicalRelation{3, 0, 1ULL});
    expect_throw<std::logic_error>([&] { (void)merge_canonical_relations(bad_b, job_seed); });

    auto bad_gcd = seq_envelopes;
    bad_gcd[0].relations.push_back(CanonicalRelation{6, 4, 1ULL});
    expect_throw<std::logic_error>([&] { (void)merge_canonical_relations(bad_gcd, job_seed); });
  }
  // 4) Duplicate logical_work_id commit must be rejected.
  {
    auto dup_id = seq_envelopes;
    dup_id.push_back(seq_envelopes[0]);
    expect_throw<std::logic_error>([&] { (void)merge_canonical_relations(dup_id, job_seed); });
  }
  // 5) Conflicting factor certificate for identical (a, b) must be rejected.
  {
    auto conflict = seq_envelopes;
    conflict[1].relations.push_back(CanonicalRelation{7919, 104729, 0xdeadbeefULL});
    expect_throw<std::logic_error>([&] { (void)merge_canonical_relations(conflict, job_seed); });
  }
}

void test_device_context_ownership_affinity() {
  DeviceContextOwnership dev0 = DeviceContextOwnership::single_gpu();
  assert(dev0.device_ordinal == 0u);
  assert(dev0.device().is_default());
  assert(dev0.is_affinity_valid());
  dev0.validate_affinity();
  dev0.require_pool_affinity(DeviceId{0u});
  dev0.require_stream_affinity(DeviceId{0u});

  DeviceContextOwnership dev1 = DeviceContextOwnership::for_device(DeviceId{1u});
  assert(dev1.device_ordinal == 1u);
  assert(!dev1.device().is_default());
  assert(dev1.is_affinity_valid());
  dev1.validate_affinity();
  dev1.require_pool_affinity(DeviceId{1u});
  dev1.require_stream_affinity(DeviceId{1u});

  // Cross-device pool and stream sharing must be strictly rejected.
  assert(!dev0.can_share_pool_with(dev1));
  assert(!dev0.can_share_stream_with(dev1));
  assert(!dev1.can_share_pool_with(dev0));
  assert(!dev1.can_share_stream_with(dev0));
  assert(!dev0.owns_pool(DeviceId{1u}));
  assert(!dev0.owns_stream(DeviceId{1u}));
  expect_throw<std::logic_error>([&] { dev0.require_pool_affinity(DeviceId{1u}); });
  expect_throw<std::logic_error>([&] { dev0.require_stream_affinity(DeviceId{1u}); });
  expect_throw<std::logic_error>([&] { dev1.require_pool_affinity(DeviceId{0u}); });
  expect_throw<std::logic_error>([&] { dev1.require_stream_affinity(DeviceId{0u}); });

  // Same-device descriptors are compatible.
  DeviceContextOwnership dev0_peer = DeviceContextOwnership::for_device(DeviceId{0u});
  assert(dev0.can_share_pool_with(dev0_peer));
  assert(dev0.can_share_stream_with(dev0_peer));

  // Any single mismatched resource owner must fail affinity validation.
  auto check_mismatch = [](auto mutator) {
    DeviceContextOwnership bad = DeviceContextOwnership::for_device(DeviceId{0u});
    mutator(bad);
    assert(!bad.is_affinity_valid());
    expect_throw<std::logic_error>([&] { bad.validate_affinity(); });
  };
  check_mismatch([](DeviceContextOwnership& o) { o.cuda_context_owner = DeviceId{1u}; });
  check_mismatch([](DeviceContextOwnership& o) { o.memory_pool_owner = DeviceId{1u}; });
  check_mismatch([](DeviceContextOwnership& o) { o.stream_pool_owner = DeviceId{1u}; });
  check_mismatch([](DeviceContextOwnership& o) { o.resident_fb_owner = DeviceId{1u}; });
  check_mismatch([](DeviceContextOwnership& o) { o.entry_sharing_owner = DeviceId{1u}; });
  check_mismatch([](DeviceContextOwnership& o) { o.nvrtc_module_owner = DeviceId{1u}; });
  check_mismatch([](DeviceContextOwnership& o) { o.ecm_schedule_owner = DeviceId{1u}; });

  // Move semantics preserve ownership cleanly.
  DeviceContextOwnership moved = std::move(dev1);
  assert(moved.device_ordinal == 1u);
  assert(moved.is_affinity_valid());
  moved.validate_affinity();
}

}  // namespace

int main() {
  test_seed_invariance_and_distinctness();
  test_single_gpu_identity_and_zero_copy();
  test_special_q_partition_invariants();
  test_issue41_exact_dedup_canonical_union();
  test_device_context_ownership_affinity();
  std::cout << "device_boundary_unit ok\n";
  return 0;
}
