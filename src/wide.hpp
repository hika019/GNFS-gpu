#pragma once
#include "core.hpp"
#include <memory>
namespace gnfs {
// Fixed width per tile, selected by the host from a proven norm bound.
// coefficients in little-endian base 2^32, sign stored separately.
struct WideSpec { V limbs, degree; };
// A fresh identity is required whenever the polynomial or immutable FB changes.
// Shared records retain this owner, so recycled host addresses cannot alias a key.
struct FactorBaseIdentity {};
struct WideBatch { std::vector<Candidate> candidates; std::vector<V> residuals; U points=0, rejected=0; V factor_stride=0; std::vector<V> factor_status; std::vector<U> factors; bool has_hits=false; std::array<std::vector<U>,2> hit_offsets; std::array<std::vector<V>,2> hit_primes; };
#ifndef CPU_ONLY
WideBatch gpu_wide_batch(Tile t,const std::array<const std::vector<FBRoot>*,2>& base,const std::array<std::vector<FBRoot>,2>& extra,Options o,WideSpec spec,const std::vector<V>& coeff,const std::vector<V>& signs,const std::vector<V>& bound,const std::shared_ptr<const FactorBaseIdentity>& identity,bool reuse_entries);
// Device-pool ledger in bytes/counts since process start (relaxed counters, no device sync).
struct GpuMemoryStats { U requested_live, requested_peak, bucket_live, bucket_peak, cached_free, reserved, reserved_peak, allocs, cache_hits, trims, h2d_bytes, d2h_bytes; };
GpuMemoryStats gpu_memory_stats();
#endif
}
