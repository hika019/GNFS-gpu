#pragma once
#include "core.hpp"
namespace gnfs {
// Fixed width per tile, selected by the host from a proven norm bound.
// coefficients in little-endian base 2^32, sign stored separately.
struct WideSpec { V limbs, degree; };
struct WideBatch { std::vector<Candidate> candidates; std::vector<V> residuals; U points=0, rejected=0; V factor_stride=0; std::vector<V> factor_status; std::vector<U> factors; bool has_hits=false; std::array<std::vector<U>,2> hit_offsets; std::array<std::vector<V>,2> hit_primes; };
#ifndef CPU_ONLY
WideBatch gpu_wide_batch(Tile t,const std::array<const std::vector<FBRoot>*,2>& base,const std::array<std::vector<FBRoot>,2>& extra,Options o,WideSpec spec,const std::vector<V>& coeff,const std::vector<V>& signs,const std::vector<V>& bound);
#endif
}
