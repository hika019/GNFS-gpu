#pragma once
// Issue #37 (ARCH-14): Zero-overhead multi-GPU extension boundary contract.
//
// Design constraints (see docs/adr/0004-multi-gpu-boundary.md):
//   - No virtual dispatch, mutexes, atomics, IPC, CUDA, MPI, or NCCL dependencies.
//   - Single-GPU hot path keeps direct, zero-indirection, zero-copy semantics.
//   - Deterministic seeds and durable commit keys depend strictly on logical work IDs,
//     never on physical device ordinal, worker count, or CUDA stream slot.
//   - Enforces the Issue #41 exact deduplication and durable commit contract.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace gnfs {

inline constexpr uint32_t kDefaultDeviceOrdinal = 0;

// Strong value type identifying a physical GPU ordinal.
struct DeviceId {
  uint32_t ordinal = kDefaultDeviceOrdinal;

  constexpr bool is_default() const noexcept { return ordinal == kDefaultDeviceOrdinal; }

  constexpr bool operator==(const DeviceId& rhs) const noexcept { return ordinal == rhs.ordinal; }
  constexpr bool operator!=(const DeviceId& rhs) const noexcept { return ordinal != rhs.ordinal; }
  constexpr bool operator<(const DeviceId& rhs) const noexcept { return ordinal < rhs.ordinal; }
};

// Zero-size compile-time tag selecting the direct single-GPU execution path.
struct SingleGpuTag {
  static constexpr uint32_t kDefaultDeviceOrdinal = gnfs::kDefaultDeviceOrdinal;
  static constexpr DeviceId device() noexcept { return DeviceId{kDefaultDeviceOrdinal}; }
};

// Physical-topology-independent identity of one logical sieving work unit.
// Completely independent of physical device ordinal, worker count, or stream slot.
struct WorkUnitKey {
  uint64_t logical_work_id = 0;
  uint64_t special_q = 0;
  uint64_t root = 0;
  uint64_t row_index = 0;

  constexpr bool operator==(const WorkUnitKey& rhs) const noexcept {
    return logical_work_id == rhs.logical_work_id && special_q == rhs.special_q &&
           root == rhs.root && row_index == rhs.row_index;
  }
  constexpr bool operator!=(const WorkUnitKey& rhs) const noexcept { return !(*this == rhs); }
  constexpr bool operator<(const WorkUnitKey& rhs) const noexcept {
    if (logical_work_id != rhs.logical_work_id) return logical_work_id < rhs.logical_work_id;
    if (special_q != rhs.special_q) return special_q < rhs.special_q;
    if (root != rhs.root) return root < rhs.root;
    return row_index < rhs.row_index;
  }
};

// SplitMix64 bijective finalizer for deterministic, platform-independent seeding.
constexpr uint64_t splitmix64_mix(uint64_t x) noexcept {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

// Derive a deterministic 64-bit work seed from (job_seed, WorkUnitKey).
// Provably invariant under physical device ordinal, worker count, and stream slot.
constexpr uint64_t derive_work_seed(uint64_t job_seed, const WorkUnitKey& key) noexcept {
  uint64_t h = splitmix64_mix(job_seed ^ 0x243f6a8885a308d3ULL);
  h = splitmix64_mix(h ^ splitmix64_mix(key.logical_work_id ^ 0x13198a2e03707344ULL));
  h = splitmix64_mix(h ^ splitmix64_mix(key.special_q ^ 0xa4093822299f31d0ULL));
  h = splitmix64_mix(h ^ splitmix64_mix(key.root ^ 0x082efa98ec4e6c89ULL));
  h = splitmix64_mix(h ^ splitmix64_mix(key.row_index ^ 0x452821e638d01377ULL));
  return h;
}

// Derive a per-candidate seed within a logical work unit without depending on
// internal tile chunking or physical execution slot.
constexpr uint64_t derive_candidate_seed(uint64_t work_seed, uint64_t candidate_pos) noexcept {
  return splitmix64_mix(work_seed ^ splitmix64_mix(candidate_pos ^ 0xbe5466cf34e90c6cULL));
}

// Non-copyable ownership descriptor documenting all per-device GPU resources.
// Maps directly to the 7 process-global singletons audited in ADR-0004:
//   - driver() primary CUDA context & NVRTC module (cuda_context_owner, nvrtc_module_owner)
//   - pool() / BoundedPool / AsyncDriverPool (memory_pool_owner)
//   - StreamLease::idle() non-blocking stream pool (stream_pool_owner)
//   - resident() factor base tables (resident_fb_owner)
//   - entry_sharing() weak-ref lattice entry cache (entry_sharing_owner)
//   - ecm_schedule() GPU-resident ECM (B1, B2) cache (ecm_schedule_owner)
struct DeviceContextOwnership {
  uint32_t device_ordinal = kDefaultDeviceOrdinal;
  DeviceId cuda_context_owner{kDefaultDeviceOrdinal};
  DeviceId memory_pool_owner{kDefaultDeviceOrdinal};
  DeviceId stream_pool_owner{kDefaultDeviceOrdinal};
  DeviceId resident_fb_owner{kDefaultDeviceOrdinal};
  DeviceId entry_sharing_owner{kDefaultDeviceOrdinal};
  DeviceId nvrtc_module_owner{kDefaultDeviceOrdinal};
  DeviceId ecm_schedule_owner{kDefaultDeviceOrdinal};

  constexpr DeviceContextOwnership() noexcept = default;
  constexpr explicit DeviceContextOwnership(DeviceId dev) noexcept
      : device_ordinal(dev.ordinal),
        cuda_context_owner(dev),
        memory_pool_owner(dev),
        stream_pool_owner(dev),
        resident_fb_owner(dev),
        entry_sharing_owner(dev),
        nvrtc_module_owner(dev),
        ecm_schedule_owner(dev) {}

  static constexpr DeviceContextOwnership for_device(DeviceId dev) noexcept {
    return DeviceContextOwnership(dev);
  }
  static constexpr DeviceContextOwnership single_gpu(SingleGpuTag = SingleGpuTag{}) noexcept {
    return DeviceContextOwnership(SingleGpuTag::device());
  }

  DeviceContextOwnership(const DeviceContextOwnership&) = delete;
  DeviceContextOwnership& operator=(const DeviceContextOwnership&) = delete;
  DeviceContextOwnership(DeviceContextOwnership&&) noexcept = default;
  DeviceContextOwnership& operator=(DeviceContextOwnership&&) noexcept = default;

  constexpr DeviceId device() const noexcept { return DeviceId{device_ordinal}; }

  constexpr bool is_affinity_valid() const noexcept {
    const DeviceId dev{device_ordinal};
    return cuda_context_owner == dev && memory_pool_owner == dev && stream_pool_owner == dev &&
           resident_fb_owner == dev && entry_sharing_owner == dev && nvrtc_module_owner == dev &&
           ecm_schedule_owner == dev;
  }

  void validate_affinity() const {
    const DeviceId dev{device_ordinal};
    if (cuda_context_owner != dev)
      throw std::logic_error("cross-device ownership mismatch: cuda_context_owner");
    if (memory_pool_owner != dev)
      throw std::logic_error("cross-device ownership mismatch: memory_pool_owner");
    if (stream_pool_owner != dev)
      throw std::logic_error("cross-device ownership mismatch: stream_pool_owner");
    if (resident_fb_owner != dev)
      throw std::logic_error("cross-device ownership mismatch: resident_fb_owner");
    if (entry_sharing_owner != dev)
      throw std::logic_error("cross-device ownership mismatch: entry_sharing_owner");
    if (nvrtc_module_owner != dev)
      throw std::logic_error("cross-device ownership mismatch: nvrtc_module_owner");
    if (ecm_schedule_owner != dev)
      throw std::logic_error("cross-device ownership mismatch: ecm_schedule_owner");
  }

  constexpr bool owns_pool(DeviceId pool_device) const noexcept {
    return pool_device.ordinal == device_ordinal && memory_pool_owner == pool_device;
  }

  constexpr bool owns_stream(DeviceId stream_device) const noexcept {
    return stream_device.ordinal == device_ordinal && stream_pool_owner == stream_device;
  }

  // Memory pools and non-blocking streams are strictly per-device; cross-device
  // sharing is forbidden under this boundary contract.
  constexpr bool can_share_pool_with(const DeviceContextOwnership& other) const noexcept {
    return device_ordinal == other.device_ordinal &&
           memory_pool_owner.ordinal == device_ordinal &&
           other.memory_pool_owner.ordinal == other.device_ordinal;
  }

  constexpr bool can_share_stream_with(const DeviceContextOwnership& other) const noexcept {
    return device_ordinal == other.device_ordinal &&
           stream_pool_owner.ordinal == device_ordinal &&
           other.stream_pool_owner.ordinal == other.device_ordinal;
  }

  void require_pool_affinity(DeviceId pool_device) const {
    if (!owns_pool(pool_device)) {
      throw std::logic_error("cannot bind memory pool from device " +
                             std::to_string(pool_device.ordinal) + " to device " +
                             std::to_string(device_ordinal));
    }
  }

  void require_stream_affinity(DeviceId stream_device) const {
    if (!owns_stream(stream_device)) {
      throw std::logic_error("cannot bind stream from device " +
                             std::to_string(stream_device.ordinal) + " to device " +
                             std::to_string(device_ordinal));
    }
  }
};

// Deterministic special-q work partition across K independent workers.
struct SpecialQPartition {
  uint32_t worker_count = 1;
  std::vector<std::vector<WorkUnitKey>> workers;

  size_t total_work_units() const noexcept {
    size_t n = 0;
    for (const auto& bucket : workers) n += bucket.size();
    return n;
  }
};

// Zero-copy pass-through for the single-GPU hot path.
inline const std::vector<WorkUnitKey>& single_gpu_work_view(
    SingleGpuTag, const std::vector<WorkUnitKey>& work_items) noexcept {
  return work_items;
}

// Deterministic round-robin special-q partitioning (move overload).
// For worker_count == 1, moves the vector in O(1) with zero element copies or reordering.
inline SpecialQPartition partition_special_q(std::vector<WorkUnitKey>&& work_items,
                                             uint32_t worker_count) {
  if (worker_count == 0) {
    throw std::invalid_argument("worker_count must be positive");
  }
  SpecialQPartition part;
  part.worker_count = worker_count;
  part.workers.resize(worker_count);
  if (worker_count == 1) {
    part.workers[0] = std::move(work_items);
    return part;
  }
  const size_t n = work_items.size();
  const size_t reserve_per_worker = n / worker_count + 1;
  for (auto& bucket : part.workers) bucket.reserve(reserve_per_worker);
  for (size_t i = 0; i < n; ++i) {
    part.workers[i % worker_count].push_back(work_items[i]);
  }
  return part;
}

// Deterministic round-robin special-q partitioning (const-ref overload).
inline SpecialQPartition partition_special_q(const std::vector<WorkUnitKey>& work_items,
                                             uint32_t worker_count) {
  if (worker_count == 0) {
    throw std::invalid_argument("worker_count must be positive");
  }
  SpecialQPartition part;
  part.worker_count = worker_count;
  part.workers.resize(worker_count);
  if (worker_count == 1) {
    part.workers[0] = work_items;
    return part;
  }
  const size_t n = work_items.size();
  const size_t reserve_per_worker = n / worker_count + 1;
  for (auto& bucket : part.workers) bucket.reserve(reserve_per_worker);
  for (size_t i = 0; i < n; ++i) {
    part.workers[i % worker_count].push_back(work_items[i]);
  }
  return part;
}

// Verify complete coverage, pairwise disjointness on logical_work_id, and
// exact identity preservation for worker_count == 1.
inline void verify_partition_invariants(const std::vector<WorkUnitKey>& original,
                                        const SpecialQPartition& part) {
  if (part.worker_count == 0 || part.workers.size() != part.worker_count) {
    throw std::logic_error("invalid partition worker_count");
  }
  if (part.worker_count == 1 && part.workers[0] != original) {
    throw std::logic_error("single-worker partition must preserve exact identity");
  }
  std::set<uint64_t> seen_ids;
  std::vector<WorkUnitKey> flattened;
  flattened.reserve(part.total_work_units());
  for (const auto& bucket : part.workers) {
    for (const auto& item : bucket) {
      if (!seen_ids.insert(item.logical_work_id).second) {
        throw std::logic_error("partition violates pairwise disjointness on logical_work_id");
      }
      flattened.push_back(item);
    }
  }
  std::vector<WorkUnitKey> expected = original;
  std::sort(expected.begin(), expected.end());
  std::sort(flattened.begin(), flattened.end());
  if (flattened != expected) {
    throw std::logic_error("partition violates complete coverage of logical work set");
  }
}

constexpr uint64_t abs_u64(int64_t v) noexcept {
  return v < 0 ? (static_cast<uint64_t>(-(v + 1)) + 1ULL) : static_cast<uint64_t>(v);
}

constexpr uint64_t gcd_u64(uint64_t a, uint64_t b) noexcept {
  while (b != 0) {
    uint64_t t = a % b;
    a = b;
    b = t;
  }
  return a;
}

// ADR-0001 VerifiedRelation coordinate invariant: b > 0 and gcd(|a|, b) == 1.
constexpr bool is_canonical_ab(int64_t a, int64_t b) noexcept {
  return b > 0 && gcd_u64(abs_u64(a), static_cast<uint64_t>(b)) == 1ULL;
}

// Canonical relation key (a, b) plus optional verified factor certificate digest.
struct CanonicalRelation {
  int64_t a = 0;
  int64_t b = 0;
  uint64_t certificate_hash = 0;

  constexpr bool is_valid() const noexcept { return is_canonical_ab(a, b); }

  constexpr bool same_ab(const CanonicalRelation& rhs) const noexcept {
    return a == rhs.a && b == rhs.b;
  }
  constexpr bool operator==(const CanonicalRelation& rhs) const noexcept {
    return a == rhs.a && b == rhs.b && certificate_hash == rhs.certificate_hash;
  }
  constexpr bool operator!=(const CanonicalRelation& rhs) const noexcept { return !(*this == rhs); }
  constexpr bool operator<(const CanonicalRelation& rhs) const noexcept {
    if (a != rhs.a) return a < rhs.a;
    if (b != rhs.b) return b < rhs.b;
    return certificate_hash < rhs.certificate_hash;
  }
};

// Durable per-work-unit commit payload enforcing the Issue #41 exact-dedup contract.
// Independent of which physical GPU or stream executed the logical work unit.
struct DurableCommitEnvelope {
  uint64_t logical_work_id = 0;
  uint64_t special_q = 0;
  uint64_t root = 0;
  uint64_t row_index = 0;
  uint64_t deterministic_seed = 0;
  bool exact_dedup_required = true;
  std::vector<CanonicalRelation> relations;

  constexpr WorkUnitKey work_key() const noexcept {
    return WorkUnitKey{logical_work_id, special_q, root, row_index};
  }
};

inline DurableCommitEnvelope make_commit_envelope(uint64_t job_seed,
                                                  const WorkUnitKey& key,
                                                  std::vector<CanonicalRelation> relations) {
  DurableCommitEnvelope env;
  env.logical_work_id = key.logical_work_id;
  env.special_q = key.special_q;
  env.root = key.root;
  env.row_index = key.row_index;
  env.deterministic_seed = derive_work_seed(job_seed, key);
  env.exact_dedup_required = true;
  env.relations = std::move(relations);
  return env;
}

inline void validate_commit_envelope(uint64_t job_seed, const DurableCommitEnvelope& env) {
  if (!env.exact_dedup_required) {
    throw std::logic_error(
        "Issue #41 violation: durable commit requires exact_dedup_required=true");
  }
  const uint64_t expected_seed = derive_work_seed(job_seed, env.work_key());
  if (env.deterministic_seed != expected_seed) {
    throw std::logic_error("deterministic_seed mismatch for logical_work_id " +
                           std::to_string(env.logical_work_id));
  }
  for (const auto& rel : env.relations) {
    if (!rel.is_valid()) {
      throw std::logic_error("non-canonical (a, b) relation in durable commit envelope");
    }
  }
}

// Merge worker durable commit envelopes into the unique sorted canonical (a, b) set.
// Produces the identical output regardless of worker count, special-q partitioning,
// completion order, or intra-tile relation emission order (#41 contract).
inline std::vector<CanonicalRelation> merge_canonical_relations(
    const std::vector<DurableCommitEnvelope>& envelopes, uint64_t job_seed) {
  std::set<uint64_t> committed_work_ids;
  size_t total = 0;
  for (const auto& env : envelopes) total += env.relations.size();

  std::vector<CanonicalRelation> all;
  all.reserve(total);
  for (const auto& env : envelopes) {
    validate_commit_envelope(job_seed, env);
    if (!committed_work_ids.insert(env.logical_work_id).second) {
      throw std::logic_error("duplicate durable commit for logical_work_id " +
                             std::to_string(env.logical_work_id));
    }
    all.insert(all.end(), env.relations.begin(), env.relations.end());
  }

  std::sort(all.begin(), all.end());

  std::vector<CanonicalRelation> canonical;
  canonical.reserve(all.size());
  for (const auto& rel : all) {
    if (!canonical.empty() && canonical.back().same_ab(rel)) {
      if (canonical.back().certificate_hash != rel.certificate_hash) {
        throw std::logic_error("conflicting factor certificate for identical (a, b) relation");
      }
      continue;
    }
    canonical.push_back(rel);
  }
  return canonical;
}

// Compile-time guarantees: zero vtable/polymorphic overhead and compact value layouts.
static_assert(!std::is_polymorphic_v<DeviceId>, "DeviceId must have zero vtable overhead");
static_assert(!std::is_polymorphic_v<SingleGpuTag>, "SingleGpuTag must have zero vtable overhead");
static_assert(!std::is_polymorphic_v<WorkUnitKey>, "WorkUnitKey must have zero vtable overhead");
static_assert(!std::is_polymorphic_v<DeviceContextOwnership>,
              "DeviceContextOwnership must have zero vtable overhead");
static_assert(!std::is_polymorphic_v<SpecialQPartition>,
              "SpecialQPartition must have zero vtable overhead");
static_assert(!std::is_polymorphic_v<CanonicalRelation>,
              "CanonicalRelation must have zero vtable overhead");
static_assert(!std::is_polymorphic_v<DurableCommitEnvelope>,
              "DurableCommitEnvelope must have zero vtable overhead");

static_assert(std::is_trivially_copyable_v<DeviceId> && sizeof(DeviceId) == 4,
              "DeviceId must be a compact 4-byte value type");
static_assert(std::is_empty_v<SingleGpuTag> && std::is_trivially_copyable_v<SingleGpuTag>,
              "SingleGpuTag must be an empty zero-overhead tag");
static_assert(std::is_trivially_copyable_v<WorkUnitKey> &&
                  std::is_standard_layout_v<WorkUnitKey> && sizeof(WorkUnitKey) == 32,
              "WorkUnitKey must have trivial 32-byte standard layout");
static_assert(std::is_standard_layout_v<DeviceContextOwnership> &&
                  sizeof(DeviceContextOwnership) == 32,
              "DeviceContextOwnership must have compact 32-byte standard layout");
static_assert(!std::is_copy_constructible_v<DeviceContextOwnership> &&
                  !std::is_copy_assignable_v<DeviceContextOwnership>,
              "DeviceContextOwnership must be non-copyable to enforce unique device ownership");
static_assert(std::is_move_constructible_v<DeviceContextOwnership> &&
                  std::is_move_assignable_v<DeviceContextOwnership>,
              "DeviceContextOwnership must be movable");
static_assert(std::is_trivially_copyable_v<CanonicalRelation> &&
                  std::is_standard_layout_v<CanonicalRelation> && sizeof(CanonicalRelation) == 24,
              "CanonicalRelation must have trivial 24-byte standard layout");

}  // namespace gnfs
