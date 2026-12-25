#pragma once
#include "core.hpp"
#include <memory>
namespace gnfs {
// Fixed width per tile, selected by the host from a proven norm bound.
// coefficients in little-endian base 2^32, sign stored separately.
struct WideSpec { V limbs, degree, limbs0 = 0; };
static_assert(sizeof(WideSpec)==12,"WideSpec ABI");
HD inline V spec_limbs(WideSpec sp,int side){return side?sp.limbs:(sp.limbs0?sp.limbs0:sp.limbs);}
// A fresh identity is required whenever the polynomial or immutable FB changes.
// Shared records retain this owner, so recycled host addresses cannot alias a key.
struct FactorBaseIdentity {};
static constexpr V COF_STATUS_FALLBACK=UINT32_MAX;
static constexpr V COF_STATUS_REJECT=UINT32_MAX-1;
static constexpr V COF_STATUS_PENDING=UINT32_MAX-2;
static constexpr V COF_STATUS_WIDE_PENDING=UINT32_MAX-3;
static constexpr V COF_STATUS_ARITH_ERROR=UINT32_MAX-5;
struct WideBatch {
 std::vector<Candidate> candidates;
 std::vector<V> residuals;
 std::array<V,2> res_limbs{0,0};
 U points=0, rejected=0, filtered_candidates=0, gpu_cofactor_sides=0, gpu_rejected_sides=0;
 V factor_stride=0;
 bool factors_are_32=false;
 std::vector<V> factor_status;
 std::vector<U> factors;
 std::vector<V> factors32;
 bool has_hits=false;
 std::array<std::vector<U>,2> hit_offsets;
 std::array<std::vector<V>,2> hit_primes;
 size_t factor_count()const{return factors_are_32?factors32.size():factors.size();}
 U factor_at(size_t i)const{return factors_are_32?U(factors32[i]):factors[i];}
};
#ifndef CPU_ONLY
WideBatch gpu_wide_batch(Tile t,const std::array<const std::vector<FBRoot>*,2>& base,const std::array<std::vector<FBRoot>,2>& extra,Options o,WideSpec spec,const std::vector<V>& coeff,const std::vector<V>& signs,const std::vector<V>& bound,const std::shared_ptr<const FactorBaseIdentity>& identity,bool reuse_entries,bool keep_rejected=false);
// Device-pool ledger in bytes/counts since process start (relaxed counters, no device sync).
struct GpuMemoryStats { U requested_live, requested_peak, bucket_live, bucket_peak, cached_free, reserved, reserved_peak, allocs, cache_hits, trims, h2d_bytes, d2h_bytes; };
GpuMemoryStats gpu_memory_snapshot();
GpuMemoryStats gpu_memory_stats();
void configure_gpu_memory(U bytes);
void configure_gpu_dispatch(const std::string& profile);
#endif
}
