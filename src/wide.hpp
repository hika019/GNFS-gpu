#pragma once
#include "core.hpp"
namespace gnfs {
// Fixed width per tile, selected by the host from a proven norm bound.
// coefficients in little-endian base 2^32, sign stored separately.
struct WideSpec { V limbs, degree; };
struct WideBatch { std::vector<Candidate> candidates; std::vector<V> residuals; U points=0, rejected=0; V factor_stride=0; std::vector<V> factor_status, factors; };
#ifndef CPU_ONLY
WideBatch gpu_wide_batch(Tile t,const std::array<std::vector<Entry>,2>& es,Options o,WideSpec spec,const std::vector<V>& coeff,const std::vector<V>& signs,const std::vector<V>& bound);
#endif
}
