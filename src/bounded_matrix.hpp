#pragma once

#include "core.hpp"
#include "stage_contracts.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <istream>
#include <limits>
#include <optional>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gnfs {

// ============================================================================
// Bounded-Memory GF(2) Matrix & Factor-Base Engine (Issue #36 / ARCH-13)
//
// Design priorities (ADR-0006):
//   1. Single-GPU first (multi_gpu_allowed = false; see ADR-0004 / #37).
//   2. Matrix compression + in-core GPU execution prioritized first.
//   3. Host RAM + double-buffered pinned staging out-of-core SpMV compared
//      against CPU RAM-resident SpMV via bandwidth lower bounds.
//   4. External storage streaming fallback using versioned GF2SparseMatrix
//      binary chunks with FNV-1a checksums and bounded host RAM.
//   5. Explicit early diagnostics for budget overflow, working-vector
//      overflow, corrupted streams, and #42 Msieve limits (NO silent truncation).
//   6. Factor-base prime/modulus band partitioning with reuse accounting and
//      exact completeness/disjointness verification.
// ============================================================================

namespace bounded_detail {

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a > std::numeric_limits<uint64_t>::max() - b) {
    return false;
  }
  out = a + b;
  return true;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (b != 0ULL && a > std::numeric_limits<uint64_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

inline uint64_t checked_add_u64_or_throw(uint64_t a, uint64_t b, const char* msg) {
  uint64_t out = 0;
  if (!checked_add_u64(a, b, out)) {
    throw std::overflow_error(msg);
  }
  return out;
}

inline uint64_t checked_mul_u64_or_throw(uint64_t a, uint64_t b, const char* msg) {
  uint64_t out = 0;
  if (!checked_mul_u64(a, b, out)) {
    throw std::overflow_error(msg);
  }
  return out;
}

// Unsigned LEB128 varint encoding (lossless over full uint64_t range, 1..10 bytes).
inline void encode_uvarint(std::vector<uint8_t>& out, uint64_t v) {
  while (v >= 0x80ULL) {
    out.push_back(static_cast<uint8_t>((v & 0x7FULL) | 0x80ULL));
    v >>= 7;
  }
  out.push_back(static_cast<uint8_t>(v));
}

inline size_t uvarint_encoded_size(uint64_t v) noexcept {
  size_t n = 1;
  while (v >= 0x80ULL) {
    v >>= 7;
    ++n;
  }
  return n;
}

inline uint64_t decode_uvarint(const uint8_t* data, size_t size, size_t& pos) {
  uint64_t result = 0;
  unsigned shift = 0;
  for (unsigned i = 0; i < 10; ++i) {
    if (pos >= size) {
      throw std::runtime_error("VarintGF2RowBlock truncated varint stream");
    }
    const uint8_t byte = data[pos++];
    if (i == 9 && (byte & 0xFEu) != 0u) {
      throw std::overflow_error("VarintGF2RowBlock varint exceeds uint64_t range");
    }
    result |= static_cast<uint64_t>(byte & 0x7Fu) << shift;
    if ((byte & 0x80u) == 0u) {
      return result;
    }
    shift += 7u;
  }
  throw std::overflow_error("VarintGF2RowBlock varint exceeds 10-byte uint64_t encoding");
}

inline void skip_uvarint(const uint8_t* data, size_t size, size_t& pos) {
  (void)decode_uvarint(data, size, pos);
}

inline uint64_t max_value_for_bits(uint32_t bits) {
  if (bits == 0u || bits > 64u) {
    throw std::invalid_argument("index bit width must be in [1, 64]");
  }
  if (bits == 64u) {
    return std::numeric_limits<uint64_t>::max();
  }
  return (uint64_t(1) << bits) - 1ULL;
}

inline std::filesystem::path make_unique_temp_path(const char* prefix) {
  static std::atomic<uint64_t> counter{0};
  const uint64_t seq = counter.fetch_add(1ULL, std::memory_order_relaxed);
  const uint64_t ts = static_cast<uint64_t>(
      std::chrono::steady_clock::now().time_since_epoch().count());
  std::ostringstream oss;
  oss << prefix << "_" << ts << "_" << seq << ".gnfsxmat";
  return std::filesystem::temp_directory_path() / oss.str();
}

struct ScopedTempFile {
  std::filesystem::path path;
  bool remove_on_destroy = true;

  ~ScopedTempFile() {
    if (remove_on_destroy && !path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
};

}  // namespace bounded_detail

// ============================================================================
// #42 Msieve Limit Constants & Compatibility Diagnostics
// ============================================================================

struct MsieveLimitConstants {
  // ADR-0002 / #42: uint32 relation IDs (with headroom for free relations).
  static constexpr uint64_t kMaxRelationId = 0xFFFFFFFEULL;
  static constexpr uint64_t kMaxMatrixDimUint32 = 0xFFFFFFFFULL;
  // ADR-0002 / #42: max line length in Msieve text relation input.
  static constexpr uint64_t kMaxLineBytes = 8191ULL;
  // ADR-0002 / #42: Msieve filter 37/27-bit coordinate key false-dedup boundary.
  static constexpr uint32_t kMaxCoordABits = 37u;
  static constexpr uint32_t kMaxCoordBBits = 27u;
  // ADR-0002 / #42: Msieve prime factor < 2^48 limit.
  static constexpr uint32_t kMaxPrimeFactorBits = 48u;
};

struct MsieveCompatDiagnostics {
  bool exceeds_msieve_uint32_id = false;
  bool exceeds_msieve_line_limit = false;
  bool exceeds_msieve_coord_hash_bits = false;
  bool exceeds_msieve_prime_limit = false;
  bool msieve_compatible = true;
  std::string summary;
};

// ============================================================================
// BlockVector64: 64 Parallel GF(2) Vectors (Block Lanczos / Block Wiedemann)
// ============================================================================

class BlockVector64 {
 public:
  explicit BlockVector64(uint64_t length = 0, uint64_t fill_word = 0ULL)
      : lanes_(detail::checked_u64_to_size(length, "BlockVector64 length overflow"), fill_word) {}

  [[nodiscard]] uint64_t length() const noexcept { return static_cast<uint64_t>(lanes_.size()); }
  [[nodiscard]] size_t size() const noexcept { return lanes_.size(); }
  [[nodiscard]] bool empty() const noexcept { return lanes_.empty(); }
  [[nodiscard]] uint64_t byte_size() const noexcept {
    return static_cast<uint64_t>(lanes_.size()) * sizeof(uint64_t);
  }

  [[nodiscard]] uint64_t* data() noexcept { return lanes_.data(); }
  [[nodiscard]] const uint64_t* data() const noexcept { return lanes_.data(); }
  [[nodiscard]] std::vector<uint64_t>& lanes() noexcept { return lanes_; }
  [[nodiscard]] const std::vector<uint64_t>& lanes() const noexcept { return lanes_; }

  [[nodiscard]] uint64_t& operator[](size_t idx) {
    if (idx >= lanes_.size()) {
      throw std::out_of_range("BlockVector64 index out of range");
    }
    return lanes_[idx];
  }
  [[nodiscard]] uint64_t operator[](size_t idx) const {
    if (idx >= lanes_.size()) {
      throw std::out_of_range("BlockVector64 index out of range");
    }
    return lanes_[idx];
  }

  void set_lane(unsigned lane, const BitPackedVector& vec) {
    if (lane >= 64u) {
      throw std::out_of_range("BlockVector64 lane index must be in [0, 63]");
    }
    vec.validate();
    if (vec.bit_length() != length()) {
      throw std::invalid_argument("BlockVector64::set_lane bit_length mismatch");
    }
    const uint64_t mask = uint64_t(1) << lane;
    for (size_t i = 0; i < lanes_.size(); ++i) {
      if (vec.get(static_cast<uint64_t>(i))) {
        lanes_[i] |= mask;
      } else {
        lanes_[i] &= ~mask;
      }
    }
  }

  [[nodiscard]] BitPackedVector extract_lane(unsigned lane) const {
    if (lane >= 64u) {
      throw std::out_of_range("BlockVector64 lane index must be in [0, 63]");
    }
    BitPackedVector out(length());
    const uint64_t mask = uint64_t(1) << lane;
    for (size_t i = 0; i < lanes_.size(); ++i) {
      if ((lanes_[i] & mask) != 0ULL) {
        out.set(static_cast<uint64_t>(i), true);
      }
    }
    return out;
  }

  [[nodiscard]] bool is_zero() const noexcept {
    for (uint64_t w : lanes_) {
      if (w != 0ULL) return false;
    }
    return true;
  }

  [[nodiscard]] bool lane_is_zero(unsigned lane) const {
    if (lane >= 64u) {
      throw std::out_of_range("BlockVector64 lane index must be in [0, 63]");
    }
    const uint64_t mask = uint64_t(1) << lane;
    for (uint64_t w : lanes_) {
      if ((w & mask) != 0ULL) return false;
    }
    return true;
  }

  [[nodiscard]] bool operator==(const BlockVector64& o) const noexcept {
    return lanes_ == o.lanes_;
  }
  [[nodiscard]] bool operator!=(const BlockVector64& o) const noexcept { return !(*this == o); }

 private:
  std::vector<uint64_t> lanes_;
};

// ============================================================================
// WorkingVectorFootprint: Explicit Block Lanczos / Block Wiedemann Memory Model
// ============================================================================

struct WorkingVectorFootprint {
  uint32_t block_width = 64u;
  uint32_t num_vectors = 4u;
  uint64_t bytes_per_slot = 8ULL;
  uint64_t input_vector_bytes = 0ULL;
  uint64_t output_vector_bytes = 0ULL;
  uint64_t scratch_vectors_bytes = 0ULL;
  uint64_t total_bytes = 0ULL;
  bool overflow = false;
};

[[nodiscard]] inline WorkingVectorFootprint compute_working_vector_footprint(
    uint64_t nrows, uint64_t ncols, uint32_t block_width, uint32_t num_work_vectors) noexcept {
  WorkingVectorFootprint fp;
  fp.block_width = block_width;
  fp.num_vectors = num_work_vectors;
  if (block_width == 0u || num_work_vectors < 2u || nrows == 0ULL || ncols == 0ULL) {
    fp.overflow = false;
    return fp;
  }
  // Word-aligned 64-bit lanes per row/col slot (W=64 -> 8 bytes/slot).
  const uint64_t words_per_slot = (static_cast<uint64_t>(block_width) + 63ULL) / 64ULL;
  if (!bounded_detail::checked_mul_u64(words_per_slot, 8ULL, fp.bytes_per_slot)) {
    fp.overflow = true;
    return fp;
  }
  if (!bounded_detail::checked_mul_u64(ncols, fp.bytes_per_slot, fp.input_vector_bytes) ||
      !bounded_detail::checked_mul_u64(nrows, fp.bytes_per_slot, fp.output_vector_bytes)) {
    fp.overflow = true;
    return fp;
  }
  const uint64_t max_dim = (nrows > ncols) ? nrows : ncols;
  const uint64_t scratch_count = static_cast<uint64_t>(num_work_vectors - 2u);
  uint64_t one_scratch = 0ULL;
  if (!bounded_detail::checked_mul_u64(max_dim, fp.bytes_per_slot, one_scratch) ||
      !bounded_detail::checked_mul_u64(scratch_count, one_scratch, fp.scratch_vectors_bytes)) {
    fp.overflow = true;
    return fp;
  }
  uint64_t xy = 0ULL;
  if (!bounded_detail::checked_add_u64(fp.input_vector_bytes, fp.output_vector_bytes, xy) ||
      !bounded_detail::checked_add_u64(xy, fp.scratch_vectors_bytes, fp.total_bytes)) {
    fp.overflow = true;
    return fp;
  }
  return fp;
}

// ============================================================================
// MatrixGeometry, MemoryBudgets, RoutePlan & Route Selection
// ============================================================================

enum class RouteKind : uint8_t {
  InCoreCompressed = 0,
  OutOfCoreDoubleBuffered = 1,
  CpuRamResident = 2,
  ExternalStorageFallback = 3,
  Unsupported = 4,
};

[[nodiscard]] inline const char* route_kind_name(RouteKind r) noexcept {
  switch (r) {
    case RouteKind::InCoreCompressed:
      return "InCoreCompressed";
    case RouteKind::OutOfCoreDoubleBuffered:
      return "OutOfCoreDoubleBuffered";
    case RouteKind::CpuRamResident:
      return "CpuRamResident";
    case RouteKind::ExternalStorageFallback:
      return "ExternalStorageFallback";
    case RouteKind::Unsupported:
      return "Unsupported";
  }
  return "Unknown";
}

enum class RouteDiagnosticCode : uint8_t {
  Ok = 0,
  InvalidGeometry = 1,
  ArithmeticOverflow = 2,
  InvalidBandwidth = 3,
  WorkVectorsExceedVram = 4,
  WorkVectorsExceedHostRam = 5,
  StagingChunkTooSmall = 6,
  HostBudgetInsufficient = 7,
  DiskBudgetInsufficient = 8,
  ForcedRouteInfeasible = 9,
};

struct MatrixGeometry {
  uint64_t nrows = 0ULL;
  uint64_t ncols = 0ULL;
  uint64_t nnz = 0ULL;
  uint64_t compressed_bytes = 0ULL;
  uint32_t block_width = 64u;
  uint32_t num_work_vectors = 4u;
  // Optional exact row bound (0 = unknown; used to reject single-row staging overflow early).
  uint64_t max_row_compressed_bytes = 0ULL;
  uint64_t max_row_nnz = 0ULL;
  // Optional #42 Msieve limit metadata (0 = within limit / not supplied).
  uint64_t max_relation_id = 0ULL;
  uint64_t max_relation_line_bytes = 0ULL;
  uint32_t max_coord_a_bits = 0u;
  uint32_t max_coord_b_bits = 0u;
  uint32_t max_prime_factor_bits = 0u;
};

struct MemoryBudgets {
  uint64_t vram_budget_bytes = 24ULL * 1024ULL * 1024ULL * 1024ULL;
  uint64_t host_ram_budget_bytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;
  uint64_t disk_budget_bytes = 512ULL * 1024ULL * 1024ULL * 1024ULL;
  double pcie_bandwidth_gbps = 24.0;   // Effective PCIe H2D/D2H bandwidth (GB/s = 1e9 B/s)
  double cpu_bandwidth_gbps = 60.0;    // Effective host DRAM bandwidth (GB/s = 1e9 B/s)
  double gpu_bandwidth_gbps = 800.0;   // Effective GPU HBM/GDDR bandwidth (GB/s = 1e9 B/s)
  double disk_bandwidth_gbps = 3.0;    // Effective sequential disk read bandwidth (GB/s = 1e9 B/s)
  // Explicit reserves (when 0, reserve_fraction * budget is applied).
  uint64_t vram_reserve_bytes = 0ULL;
  uint64_t host_reserve_bytes = 0ULL;
  double vram_reserve_fraction = 0.05;
  double host_reserve_fraction = 0.05;
  // Optional explicit cap on external streaming chunk RAM (0 = auto from host budget).
  uint64_t external_chunk_limit_bytes = 0ULL;
  // Optional explicit cap on OOC staging slot bytes (0 = auto from VRAM budget).
  uint64_t staging_slot_limit_bytes = 0ULL;
  // Optional CPU thread count for CpuRamResident (1 = deterministic single-thread).
  uint32_t cpu_threads = 1u;
  // Optional route override for benchmarking multiple routes on the same matrix.
  std::optional<RouteKind> force_route = std::nullopt;

  [[nodiscard]] uint64_t effective_vram_reserve() const noexcept {
    if (vram_reserve_bytes > 0ULL) {
      return std::min(vram_reserve_bytes, vram_budget_bytes);
    }
    if (vram_reserve_fraction <= 0.0) return 0ULL;
    const double clamped = std::min(vram_reserve_fraction, 0.99);
    return static_cast<uint64_t>(static_cast<double>(vram_budget_bytes) * clamped);
  }

  [[nodiscard]] uint64_t effective_host_reserve() const noexcept {
    if (host_reserve_bytes > 0ULL) {
      return std::min(host_reserve_bytes, host_ram_budget_bytes);
    }
    if (host_reserve_fraction <= 0.0) return 0ULL;
    const double clamped = std::min(host_reserve_fraction, 0.99);
    return static_cast<uint64_t>(static_cast<double>(host_ram_budget_bytes) * clamped);
  }

  [[nodiscard]] uint64_t usable_vram_bytes() const noexcept {
    const uint64_t res = effective_vram_reserve();
    return (vram_budget_bytes > res) ? (vram_budget_bytes - res) : 0ULL;
  }

  [[nodiscard]] uint64_t usable_host_bytes() const noexcept {
    const uint64_t res = effective_host_reserve();
    return (host_ram_budget_bytes > res) ? (host_ram_budget_bytes - res) : 0ULL;
  }
};

struct SpMVRoutePlan {
  RouteKind route = RouteKind::Unsupported;
  RouteDiagnosticCode diagnostic_code = RouteDiagnosticCode::Ok;
  std::string diagnostic;

  WorkingVectorFootprint work_vectors{};
  MsieveCompatDiagnostics msieve_diag{};

  // Explicit single-GPU policy (#36 / #37): planner never auto-migrates to multi-GPU.
  bool multi_gpu_allowed = false;
  bool was_forced = false;

  // Working-vector overflow flags.
  bool work_vectors_exceed_vram = false;
  bool work_vectors_exceed_host_ram = false;

  // Per-route feasibility summary.
  bool incore_feasible = false;
  bool ooc_feasible = false;
  bool cpu_feasible = false;
  bool external_feasible = false;

  // Estimated footprints and staging geometry.
  uint64_t csr64_bytes = 0ULL;
  uint64_t usable_vram_bytes = 0ULL;
  uint64_t usable_host_bytes = 0ULL;
  uint64_t staging_chunk_bytes = 0ULL;
  uint64_t estimated_ooc_chunks = 0ULL;
  uint64_t estimated_transfer_bytes_per_iter = 0ULL;
  uint64_t estimated_external_disk_bytes = 0ULL;
  uint64_t estimated_external_chunk_bytes = 0ULL;

  // Bandwidth lower bounds (ms per SpMV iteration).
  double gpu_incore_lower_bound_ms = 0.0;
  double pcie_lower_bound_ms = 0.0;
  double ooc_iter_lower_bound_ms = 0.0;
  double cpu_lower_bound_ms = 0.0;
  double disk_lower_bound_ms = 0.0;
};

[[nodiscard]] inline MsieveCompatDiagnostics evaluate_msieve_compat(const MatrixGeometry& g) {
  MsieveCompatDiagnostics d;
  d.exceeds_msieve_uint32_id = (g.nrows > MsieveLimitConstants::kMaxMatrixDimUint32) ||
                               (g.ncols > MsieveLimitConstants::kMaxMatrixDimUint32) ||
                               (g.max_relation_id > MsieveLimitConstants::kMaxRelationId);
  d.exceeds_msieve_line_limit = (g.max_relation_line_bytes > MsieveLimitConstants::kMaxLineBytes);
  d.exceeds_msieve_coord_hash_bits =
      (g.max_coord_a_bits > MsieveLimitConstants::kMaxCoordABits) ||
      (g.max_coord_b_bits > MsieveLimitConstants::kMaxCoordBBits);
  d.exceeds_msieve_prime_limit =
      (g.max_prime_factor_bits >= MsieveLimitConstants::kMaxPrimeFactorBits);
  d.msieve_compatible = !(d.exceeds_msieve_uint32_id || d.exceeds_msieve_line_limit ||
                          d.exceeds_msieve_coord_hash_bits || d.exceeds_msieve_prime_limit);
  if (!d.msieve_compatible) {
    std::ostringstream oss;
    oss << "Msieve #42 limit(s) exceeded:";
    if (d.exceeds_msieve_uint32_id) oss << " uint32_id/dim";
    if (d.exceeds_msieve_line_limit) oss << " line>8191B";
    if (d.exceeds_msieve_coord_hash_bits) oss << " coord_hash_bits(37/27)";
    if (d.exceeds_msieve_prime_limit) oss << " prime>=2^48";
    d.summary = oss.str();
  }
  return d;
}

[[nodiscard]] inline SpMVRoutePlan select_spmv_route(const MatrixGeometry& g,
                                                     const MemoryBudgets& b) {
  SpMVRoutePlan plan;
  plan.multi_gpu_allowed = false;
  plan.msieve_diag = evaluate_msieve_compat(g);
  plan.usable_vram_bytes = b.usable_vram_bytes();
  plan.usable_host_bytes = b.usable_host_bytes();

  // Early geometry validation.
  if (g.nrows == 0ULL || g.ncols == 0ULL || g.block_width == 0u || g.num_work_vectors < 2u) {
    plan.route = RouteKind::Unsupported;
    plan.diagnostic_code = RouteDiagnosticCode::InvalidGeometry;
    plan.diagnostic =
        "Invalid matrix geometry: nrows, ncols, block_width must be > 0 and num_work_vectors >= 2";
    return plan;
  }
  if (g.nnz > 0ULL && g.compressed_bytes == 0ULL) {
    plan.route = RouteKind::Unsupported;
    plan.diagnostic_code = RouteDiagnosticCode::InvalidGeometry;
    plan.diagnostic = "Invalid matrix geometry: compressed_bytes must be > 0 when nnz > 0";
    return plan;
  }
  if (!std::isfinite(b.pcie_bandwidth_gbps) || b.pcie_bandwidth_gbps <= 0.0 ||
      !std::isfinite(b.cpu_bandwidth_gbps) || b.cpu_bandwidth_gbps <= 0.0 ||
      !std::isfinite(b.gpu_bandwidth_gbps) || b.gpu_bandwidth_gbps <= 0.0 ||
      !std::isfinite(b.disk_bandwidth_gbps) || b.disk_bandwidth_gbps <= 0.0) {
    plan.route = RouteKind::Unsupported;
    plan.diagnostic_code = RouteDiagnosticCode::InvalidBandwidth;
    plan.diagnostic = "Invalid bandwidth parameter: PCIe, CPU, GPU, and disk GB/s must be finite > 0";
    return plan;
  }

  // Overflow-checked CSR64 size & working vector footprint.
  uint64_t row_off_words = 0ULL;
  uint64_t total_csr_words = 0ULL;
  if (!bounded_detail::checked_add_u64(g.nrows, 1ULL, row_off_words) ||
      !bounded_detail::checked_add_u64(row_off_words, g.nnz, total_csr_words) ||
      !bounded_detail::checked_mul_u64(total_csr_words, 8ULL, plan.csr64_bytes)) {
    plan.route = RouteKind::Unsupported;
    plan.diagnostic_code = RouteDiagnosticCode::ArithmeticOverflow;
    plan.diagnostic = "CSR64 byte size overflows uint64_t";
    return plan;
  }

  plan.work_vectors =
      compute_working_vector_footprint(g.nrows, g.ncols, g.block_width, g.num_work_vectors);
  if (plan.work_vectors.overflow) {
    plan.route = RouteKind::Unsupported;
    plan.diagnostic_code = RouteDiagnosticCode::ArithmeticOverflow;
    plan.diagnostic = "Working vector footprint overflows uint64_t";
    return plan;
  }

  plan.work_vectors_exceed_vram = (plan.work_vectors.total_bytes > plan.usable_vram_bytes);
  plan.work_vectors_exceed_host_ram = (plan.work_vectors.total_bytes > plan.usable_host_bytes);

  // Explicit early rejection if working vectors do not even fit in host RAM.
  if (plan.work_vectors_exceed_host_ram) {
    plan.route = RouteKind::Unsupported;
    plan.diagnostic_code = RouteDiagnosticCode::WorkVectorsExceedHostRam;
    std::ostringstream oss;
    oss << "Working vectors alone (" << plan.work_vectors.total_bytes
        << " B) exceed usable host RAM (" << plan.usable_host_bytes
        << " B); vector-tiled external LA is required (no silent truncation, no auto multi-GPU)";
    plan.diagnostic = oss.str();
    return plan;
  }

  // Bandwidth lower bounds.
  const uint64_t io_vec_bytes =
      plan.work_vectors.input_vector_bytes + plan.work_vectors.output_vector_bytes;
  plan.gpu_incore_lower_bound_ms =
      static_cast<double>(g.compressed_bytes + io_vec_bytes) / (b.gpu_bandwidth_gbps * 1e6);
  plan.cpu_lower_bound_ms =
      static_cast<double>(g.compressed_bytes) / (b.cpu_bandwidth_gbps * 1e6);

  // 1) In-core compressed GPU feasibility.
  uint64_t incore_vram_req = 0ULL;
  if (!plan.work_vectors_exceed_vram &&
      bounded_detail::checked_add_u64(g.compressed_bytes, plan.work_vectors.total_bytes,
                                      incore_vram_req) &&
      incore_vram_req <= plan.usable_vram_bytes) {
    plan.incore_feasible = true;
  }

  // 2) CPU RAM-resident feasibility.
  uint64_t cpu_host_req = 0ULL;
  if (bounded_detail::checked_add_u64(g.compressed_bytes, plan.work_vectors.total_bytes,
                                      cpu_host_req) &&
      cpu_host_req <= plan.usable_host_bytes) {
    plan.cpu_feasible = true;
  }

  // 3) Out-of-core double-buffered GPU SpMV feasibility.
  //    Requires working vectors in VRAM + 2 staging buffers in VRAM, and compressed matrix
  //    + staging mirrors + I/O vectors in host RAM.
  const uint64_t min_staging_slot = std::max<uint64_t>(
      256ULL, g.max_row_compressed_bytes > 0ULL ? (g.max_row_compressed_bytes + 16ULL) : 256ULL);
  if (!plan.work_vectors_exceed_vram) {
    const uint64_t vram_rem = plan.usable_vram_bytes - plan.work_vectors.total_bytes;
    uint64_t host_base = 0ULL;
    if (bounded_detail::checked_add_u64(g.compressed_bytes, io_vec_bytes, host_base) &&
        host_base < plan.usable_host_bytes) {
      const uint64_t host_rem = plan.usable_host_bytes - host_base;
      uint64_t slot = std::min(vram_rem / 2ULL, host_rem / 2ULL);
      if (b.staging_slot_limit_bytes > 0ULL) {
        slot = std::min(slot, b.staging_slot_limit_bytes);
      }
      if (g.compressed_bytes > 0ULL) {
        slot = std::min(slot, std::max<uint64_t>(g.compressed_bytes, min_staging_slot));
      }
      if (slot >= min_staging_slot) {
        plan.ooc_feasible = true;
        plan.staging_chunk_bytes = slot;
        plan.estimated_ooc_chunks =
            (g.compressed_bytes == 0ULL) ? 1ULL : ((g.compressed_bytes + slot - 1ULL) / slot);
        const uint64_t chunk_out_bytes =
            (plan.work_vectors.output_vector_bytes + plan.estimated_ooc_chunks - 1ULL) /
            plan.estimated_ooc_chunks;
        uint64_t two_chunk_out = 0ULL;
        uint64_t total_xfer = 0ULL;
        if (bounded_detail::checked_mul_u64(2ULL, chunk_out_bytes, two_chunk_out) &&
            bounded_detail::checked_add_u64(g.compressed_bytes, two_chunk_out, total_xfer)) {
          plan.estimated_transfer_bytes_per_iter = total_xfer;
        } else {
          plan.ooc_feasible = false;
        }
        if (plan.ooc_feasible) {
          plan.pcie_lower_bound_ms =
              static_cast<double>(plan.estimated_transfer_bytes_per_iter) /
              (b.pcie_bandwidth_gbps * 1e6);
          plan.ooc_iter_lower_bound_ms =
              std::max(plan.pcie_lower_bound_ms, plan.gpu_incore_lower_bound_ms);
        }
      }
    }
  }

  // 4) External storage streaming fallback feasibility (chunked GF2SparseMatrix binary stream).
  {
    const uint64_t host_headroom = plan.usable_host_bytes - plan.work_vectors.total_bytes;
    uint64_t ext_chunk_cap = host_headroom;
    if (b.external_chunk_limit_bytes > 0ULL) {
      ext_chunk_cap = std::min(ext_chunk_cap, b.external_chunk_limit_bytes);
    }
    const uint64_t min_row_csr_bytes =
        (g.max_row_nnz > 0ULL) ? ((2ULL + g.max_row_nnz) * 8ULL + 96ULL) : 256ULL;
    if (ext_chunk_cap >= min_row_csr_bytes) {
      const uint64_t est_chunks =
          (plan.csr64_bytes == 0ULL)
              ? 1ULL
              : ((plan.csr64_bytes + ext_chunk_cap - 1ULL) / ext_chunk_cap);
      // Container header (56 B) + per-chunk framing (32 B) + GF2SparseMatrix header+trailer (48 B).
      uint64_t chunk_overhead = 0ULL;
      uint64_t total_disk = 0ULL;
      if (bounded_detail::checked_mul_u64(est_chunks, 80ULL, chunk_overhead) &&
          bounded_detail::checked_add_u64(plan.csr64_bytes, chunk_overhead, total_disk) &&
          bounded_detail::checked_add_u64(total_disk, 56ULL, total_disk)) {
        plan.estimated_external_disk_bytes = total_disk;
        plan.estimated_external_chunk_bytes = ext_chunk_cap;
        plan.disk_lower_bound_ms =
            static_cast<double>(total_disk) / (b.disk_bandwidth_gbps * 1e6);
        if (total_disk <= b.disk_budget_bytes) {
          plan.external_feasible = true;
        }
      }
    }
  }

  // Explicit route override for benchmarking both routes on the exact same matrix.
  if (b.force_route.has_value()) {
    const RouteKind forced = *b.force_route;
    bool ok = false;
    switch (forced) {
      case RouteKind::InCoreCompressed:
        ok = plan.incore_feasible;
        break;
      case RouteKind::OutOfCoreDoubleBuffered:
        ok = plan.ooc_feasible;
        break;
      case RouteKind::CpuRamResident:
        ok = plan.cpu_feasible;
        break;
      case RouteKind::ExternalStorageFallback:
        ok = plan.external_feasible;
        break;
      case RouteKind::Unsupported:
        ok = false;
        break;
    }
    if (!ok) {
      plan.route = RouteKind::Unsupported;
      plan.diagnostic_code = RouteDiagnosticCode::ForcedRouteInfeasible;
      std::ostringstream oss;
      oss << "Forced route " << route_kind_name(forced)
          << " is infeasible under configured budgets (vram_usable=" << plan.usable_vram_bytes
          << " B, host_usable=" << plan.usable_host_bytes
          << " B, disk_budget=" << b.disk_budget_bytes << " B, work_vectors="
          << plan.work_vectors.total_bytes << " B, compressed=" << g.compressed_bytes << " B)";
      plan.diagnostic = oss.str();
      return plan;
    }
    plan.route = forced;
    plan.was_forced = true;
    plan.diagnostic_code = RouteDiagnosticCode::Ok;
    if (plan.work_vectors_exceed_vram) {
      plan.diagnostic = "Working vectors exceed VRAM; executing forced host-memory route";
    }
    return plan;
  }

  // Automatic tier selection (ADR-0006):
  //   Tier 1: InCoreCompressed
  //   Tier 2: Faster of OutOfCoreDoubleBuffered vs CpuRamResident by bandwidth lower bound
  //   Tier 3: ExternalStorageFallback
  //   Tier 4: Unsupported (with explicit diagnostic)
  if (plan.incore_feasible) {
    plan.route = RouteKind::InCoreCompressed;
    plan.diagnostic_code = RouteDiagnosticCode::Ok;
    plan.diagnostic = "Selected in-core compressed GPU route (fits within VRAM budget)";
    return plan;
  }

  if (plan.ooc_feasible && plan.cpu_feasible) {
    if (plan.ooc_iter_lower_bound_ms < plan.cpu_lower_bound_ms) {
      plan.route = RouteKind::OutOfCoreDoubleBuffered;
      plan.diagnostic_code = RouteDiagnosticCode::Ok;
      plan.diagnostic =
          "Selected out-of-core double-buffered GPU route (faster PCIe lower bound than CPU RAM)";
    } else {
      plan.route = RouteKind::CpuRamResident;
      plan.diagnostic_code = RouteDiagnosticCode::Ok;
      plan.diagnostic =
          "Selected CPU RAM-resident route (faster host memory lower bound than PCIe out-of-core)";
    }
    return plan;
  }

  if (plan.cpu_feasible) {
    plan.route = RouteKind::CpuRamResident;
    plan.diagnostic_code = RouteDiagnosticCode::Ok;
    if (plan.work_vectors_exceed_vram) {
      plan.diagnostic =
          "Working vectors exceed VRAM; fell back to CPU RAM-resident route";
    } else {
      plan.diagnostic =
          "Selected CPU RAM-resident route (VRAM staging insufficient for out-of-core)";
    }
    return plan;
  }

  if (plan.ooc_feasible) {
    plan.route = RouteKind::OutOfCoreDoubleBuffered;
    plan.diagnostic_code = RouteDiagnosticCode::Ok;
    plan.diagnostic = "Selected out-of-core double-buffered GPU route";
    return plan;
  }

  if (plan.external_feasible) {
    plan.route = RouteKind::ExternalStorageFallback;
    plan.diagnostic_code = RouteDiagnosticCode::Ok;
    if (plan.work_vectors_exceed_vram) {
      plan.diagnostic =
          "Working vectors exceed VRAM and matrix exceeds host RAM; selected external storage "
          "streaming fallback";
    } else {
      plan.diagnostic =
          "Matrix exceeds host RAM budget; selected external storage streaming fallback";
    }
    return plan;
  }

  plan.route = RouteKind::Unsupported;
  if (plan.estimated_external_disk_bytes > b.disk_budget_bytes &&
      plan.estimated_external_disk_bytes > 0ULL) {
    plan.diagnostic_code = RouteDiagnosticCode::DiskBudgetInsufficient;
    plan.diagnostic =
        "Matrix exceeds VRAM, host RAM, and external disk budgets (no silent truncation)";
  } else {
    plan.diagnostic_code = RouteDiagnosticCode::HostBudgetInsufficient;
    plan.diagnostic =
        "Insufficient host RAM headroom even for single-chunk external streaming";
  }
  return plan;
}

// ============================================================================
// VarintGF2RowBlock & CompactGF2Matrix (Lossless Delta-Varint Compression)
// ============================================================================

class VarintGF2RowBlock {
 public:
  static constexpr uint64_t kCheckpointStride = 64ULL;

  VarintGF2RowBlock() : block_byte_offsets_{0ULL} {}

  VarintGF2RowBlock(uint64_t row_begin, uint64_t num_rows, uint64_t num_cols, uint64_t nnz,
                    uint64_t max_row_encoded_bytes, uint64_t max_row_nnz, uint32_t index_bits,
                    std::vector<uint64_t> block_byte_offsets, std::vector<uint8_t> encoded_data)
      : row_begin_(row_begin),
        num_rows_(num_rows),
        num_cols_(num_cols),
        nnz_(nnz),
        max_row_encoded_bytes_(max_row_encoded_bytes),
        max_row_nnz_(max_row_nnz),
        index_bits_(index_bits),
        block_byte_offsets_(std::move(block_byte_offsets)),
        encoded_data_(std::move(encoded_data)) {
    validate();
  }

  [[nodiscard]] static VarintGF2RowBlock encode_from_csr(uint64_t row_begin, uint64_t num_rows,
                                                         uint64_t num_cols,
                                                         const uint64_t* row_offsets,
                                                         const uint64_t* col_indices,
                                                         uint64_t total_col_len,
                                                         uint32_t max_index_bits = 64u) {
    if (row_offsets == nullptr) {
      throw std::invalid_argument("VarintGF2RowBlock::encode_from_csr null row_offsets");
    }
    if (total_col_len > 0ULL && col_indices == nullptr) {
      throw std::invalid_argument("VarintGF2RowBlock::encode_from_csr null col_indices");
    }
    const uint64_t max_allowed_idx = bounded_detail::max_value_for_bits(max_index_bits);
    if (max_index_bits < 64u && num_cols > (max_allowed_idx + 1ULL)) {
      throw std::overflow_error(
          "CompactGF2Matrix num_cols exceeds configured index bit width (no silent truncation)");
    }
    if (num_rows == std::numeric_limits<uint64_t>::max()) {
      throw std::overflow_error("VarintGF2RowBlock num_rows overflow");
    }

    std::vector<uint64_t> checkpoints;
    const uint64_t num_chk =
        (num_rows == 0ULL) ? 0ULL : ((num_rows + kCheckpointStride - 1ULL) / kCheckpointStride);
    checkpoints.reserve(
        detail::checked_u64_to_size(num_chk + 1ULL, "VarintGF2RowBlock checkpoint overflow"));
    checkpoints.push_back(0ULL);

    std::vector<uint8_t> encoded;
    uint64_t total_nnz = 0ULL;
    uint64_t max_row_bytes = 0ULL;
    uint64_t max_deg = 0ULL;

    for (uint64_t r = 0ULL; r < num_rows; ++r) {
      const uint64_t start = row_offsets[r];
      const uint64_t end = row_offsets[r + 1ULL];
      if (start > end || end > total_col_len) {
        throw std::logic_error("CSR row_offsets not monotonic or exceed col_indices size");
      }
      const uint64_t deg = end - start;
      const size_t row_byte_start = encoded.size();
      bounded_detail::encode_uvarint(encoded, deg);
      uint64_t prev = 0ULL;
      for (uint64_t k = start; k < end; ++k) {
        const uint64_t col = col_indices[k];
        if (col >= num_cols) {
          throw std::out_of_range("GF2 matrix column index >= num_cols");
        }
        if (col > max_allowed_idx) {
          throw std::overflow_error(
              "GF2 matrix column index exceeds configured index bit width (no silent truncation)");
        }
        if (k == start) {
          bounded_detail::encode_uvarint(encoded, col);
        } else {
          if (col <= prev) {
            throw std::invalid_argument(
                "GF2 matrix row column indices must be strictly sorted and unique");
          }
          bounded_detail::encode_uvarint(encoded, col - prev - 1ULL);
        }
        prev = col;
      }
      const uint64_t rbytes = static_cast<uint64_t>(encoded.size() - row_byte_start);
      if (rbytes > max_row_bytes) max_row_bytes = rbytes;
      if (deg > max_deg) max_deg = deg;
      total_nnz = bounded_detail::checked_add_u64_or_throw(total_nnz, deg, "nnz overflow");

      if (((r + 1ULL) % kCheckpointStride) == 0ULL || (r + 1ULL) == num_rows) {
        checkpoints.push_back(static_cast<uint64_t>(encoded.size()));
      }
    }

    return VarintGF2RowBlock(row_begin, num_rows, num_cols, total_nnz, max_row_bytes, max_deg,
                             max_index_bits, std::move(checkpoints), std::move(encoded));
  }

  void validate() const {
    const uint64_t max_allowed_idx = bounded_detail::max_value_for_bits(index_bits_);
    if (index_bits_ < 64u && num_cols_ > (max_allowed_idx + 1ULL)) {
      throw std::overflow_error("VarintGF2RowBlock num_cols exceeds index_bits");
    }
    const uint64_t expected_chk =
        (num_rows_ == 0ULL) ? 1ULL : (((num_rows_ + kCheckpointStride - 1ULL) / kCheckpointStride) + 1ULL);
    if (static_cast<uint64_t>(block_byte_offsets_.size()) != expected_chk) {
      throw std::logic_error("VarintGF2RowBlock checkpoint array length mismatch");
    }
    if (block_byte_offsets_.front() != 0ULL ||
        block_byte_offsets_.back() != static_cast<uint64_t>(encoded_data_.size())) {
      throw std::logic_error("VarintGF2RowBlock checkpoint boundary mismatch");
    }
    for (size_t i = 1; i < block_byte_offsets_.size(); ++i) {
      if (block_byte_offsets_[i - 1] > block_byte_offsets_[i]) {
        throw std::logic_error("VarintGF2RowBlock checkpoints not monotonic");
      }
    }

    size_t pos = 0;
    uint64_t counted_nnz = 0ULL;
    const uint8_t* ptr = encoded_data_.data();
    const size_t sz = encoded_data_.size();
    for (uint64_t r = 0ULL; r < num_rows_; ++r) {
      if ((r % kCheckpointStride) == 0ULL) {
        const size_t blk = static_cast<size_t>(r / kCheckpointStride);
        if (block_byte_offsets_[blk] != static_cast<uint64_t>(pos)) {
          throw std::logic_error("VarintGF2RowBlock checkpoint offset mismatch");
        }
      }
      const uint64_t deg = bounded_detail::decode_uvarint(ptr, sz, pos);
      uint64_t prev = 0ULL;
      for (uint64_t k = 0ULL; k < deg; ++k) {
        const uint64_t delta = bounded_detail::decode_uvarint(ptr, sz, pos);
        uint64_t col = 0ULL;
        if (k == 0ULL) {
          col = delta;
        } else {
          if (prev == std::numeric_limits<uint64_t>::max() ||
              delta > std::numeric_limits<uint64_t>::max() - prev - 1ULL) {
            throw std::overflow_error("VarintGF2RowBlock decoded column index overflow");
          }
          col = prev + 1ULL + delta;
        }
        if (col >= num_cols_ || col > max_allowed_idx) {
          throw std::out_of_range("VarintGF2RowBlock decoded column index out of bounds");
        }
        prev = col;
      }
      counted_nnz += deg;
    }
    if (pos != sz) {
      throw std::logic_error("VarintGF2RowBlock trailing unconsumed bytes");
    }
    if (counted_nnz != nnz_) {
      throw std::logic_error("VarintGF2RowBlock nnz count mismatch");
    }
  }

  void decode_row(uint64_t local_row, std::vector<uint64_t>& out) const {
    if (local_row >= num_rows_) {
      throw std::out_of_range("VarintGF2RowBlock::decode_row index out of range");
    }
    const uint64_t blk = local_row / kCheckpointStride;
    size_t pos = static_cast<size_t>(block_byte_offsets_[static_cast<size_t>(blk)]);
    const uint8_t* ptr = encoded_data_.data();
    const size_t sz = encoded_data_.size();
    const uint64_t start_r = blk * kCheckpointStride;
    for (uint64_t r = start_r; r < local_row; ++r) {
      const uint64_t deg = bounded_detail::decode_uvarint(ptr, sz, pos);
      for (uint64_t k = 0ULL; k < deg; ++k) {
        bounded_detail::skip_uvarint(ptr, sz, pos);
      }
    }
    const uint64_t deg = bounded_detail::decode_uvarint(ptr, sz, pos);
    out.clear();
    out.reserve(detail::checked_u64_to_size(deg, "decode_row degree overflow"));
    uint64_t prev = 0ULL;
    for (uint64_t k = 0ULL; k < deg; ++k) {
      const uint64_t delta = bounded_detail::decode_uvarint(ptr, sz, pos);
      const uint64_t col = (k == 0ULL) ? delta : (prev + 1ULL + delta);
      if (col >= num_cols_) {
        throw std::out_of_range("VarintGF2RowBlock::decode_row column out of bounds");
      }
      out.push_back(col);
      prev = col;
    }
  }

  // Execute block-64 SpMV directly over the encoded byte buffer (can be a staged buffer).
  static void spmv_encoded_buffer(const uint8_t* data, size_t size, uint64_t row_begin,
                                  uint64_t num_rows, uint64_t num_cols, const uint64_t* x,
                                  uint64_t* y) {
    size_t pos = 0;
    for (uint64_t r = 0ULL; r < num_rows; ++r) {
      const uint64_t deg = bounded_detail::decode_uvarint(data, size, pos);
      uint64_t acc = 0ULL;
      uint64_t prev = 0ULL;
      for (uint64_t k = 0ULL; k < deg; ++k) {
        const uint64_t delta = bounded_detail::decode_uvarint(data, size, pos);
        uint64_t col = 0ULL;
        if (k == 0ULL) {
          col = delta;
        } else {
          if (prev == std::numeric_limits<uint64_t>::max() ||
              delta > std::numeric_limits<uint64_t>::max() - prev - 1ULL) {
            throw std::overflow_error("spmv_encoded_buffer column index overflow");
          }
          col = prev + 1ULL + delta;
        }
        if (col >= num_cols) {
          throw std::out_of_range("spmv_encoded_buffer column index out of bounds");
        }
        acc ^= x[static_cast<size_t>(col)];
        prev = col;
      }
      y[static_cast<size_t>(row_begin + r)] = acc;
    }
    if (pos != size) {
      throw std::logic_error("spmv_encoded_buffer did not consume exact encoded block");
    }
  }

  // Execute block-64 SpMV for a checkpoint-aligned subrange [blk_begin, blk_end).
  void spmv_checkpoint_range(size_t blk_begin, size_t blk_end, const uint64_t* x,
                             uint64_t* y) const {
    if (blk_begin >= blk_end) return;
    const uint64_t r_start = static_cast<uint64_t>(blk_begin) * kCheckpointStride;
    const uint64_t r_end = std::min(num_rows_, static_cast<uint64_t>(blk_end) * kCheckpointStride);
    const size_t byte_begin = static_cast<size_t>(block_byte_offsets_[blk_begin]);
    const size_t byte_end = static_cast<size_t>(block_byte_offsets_[blk_end]);
    spmv_encoded_buffer(encoded_data_.data() + byte_begin, byte_end - byte_begin,
                        row_begin_ + r_start, r_end - r_start, num_cols_, x, y);
  }

  [[nodiscard]] GF2SparseMatrix to_sparse() const {
    std::vector<uint64_t> offsets;
    offsets.reserve(detail::checked_u64_to_size(num_rows_ + 1ULL, "to_sparse row_offsets overflow"));
    offsets.push_back(0ULL);
    std::vector<uint64_t> cols;
    cols.reserve(detail::checked_u64_to_size(nnz_, "to_sparse col_indices overflow"));

    size_t pos = 0;
    const uint8_t* ptr = encoded_data_.data();
    const size_t sz = encoded_data_.size();
    for (uint64_t r = 0ULL; r < num_rows_; ++r) {
      const uint64_t deg = bounded_detail::decode_uvarint(ptr, sz, pos);
      uint64_t prev = 0ULL;
      for (uint64_t k = 0ULL; k < deg; ++k) {
        const uint64_t delta = bounded_detail::decode_uvarint(ptr, sz, pos);
        const uint64_t col = (k == 0ULL) ? delta : (prev + 1ULL + delta);
        if (col >= num_cols_) {
          throw std::out_of_range("VarintGF2RowBlock::to_sparse column out of bounds");
        }
        cols.push_back(col);
        prev = col;
      }
      offsets.push_back(static_cast<uint64_t>(cols.size()));
    }
    return GF2SparseMatrix(num_rows_, num_cols_, std::move(offsets), std::move(cols));
  }

  // Partition this block into contiguous row chunks each having compressed_bytes() <= max_chunk_bytes.
  [[nodiscard]] std::vector<VarintGF2RowBlock> split_to_budget(uint64_t max_chunk_bytes) const {
    if (num_rows_ == 0ULL) {
      return {};
    }
    std::vector<VarintGF2RowBlock> chunks;
    const uint8_t* ptr = encoded_data_.data();
    const size_t sz = encoded_data_.size();

    size_t pos = 0;
    uint64_t r = 0ULL;
    while (r < num_rows_) {
      const uint64_t chunk_row_start = r;
      const size_t chunk_byte_start = pos;
      std::vector<uint64_t> chunk_chk;
      chunk_chk.push_back(0ULL);
      uint64_t chunk_rows = 0ULL;
      uint64_t chunk_nnz = 0ULL;
      uint64_t chunk_max_row_bytes = 0ULL;
      uint64_t chunk_max_deg = 0ULL;

      while (r < num_rows_) {
        const size_t row_start = pos;
        const uint64_t deg = bounded_detail::decode_uvarint(ptr, sz, pos);
        for (uint64_t k = 0ULL; k < deg; ++k) {
          bounded_detail::skip_uvarint(ptr, sz, pos);
        }
        const size_t row_end = pos;
        const uint64_t row_bytes = static_cast<uint64_t>(row_end - row_start);
        const uint64_t cand_rows = chunk_rows + 1ULL;
        const uint64_t cand_encoded = static_cast<uint64_t>(row_end - chunk_byte_start);
        const uint64_t cand_chk_count =
            ((cand_rows + kCheckpointStride - 1ULL) / kCheckpointStride) + 1ULL;
        const uint64_t cand_total_bytes = cand_encoded + cand_chk_count * sizeof(uint64_t);

        if (cand_total_bytes > max_chunk_bytes) {
          if (chunk_rows == 0ULL) {
            std::ostringstream oss;
            oss << "Single compressed row (" << cand_total_bytes
                << " B) exceeds VRAM staging chunk budget (" << max_chunk_bytes
                << " B); refusing silent truncation";
            throw std::runtime_error(oss.str());
          }
          // Roll back this row and finalize the current chunk.
          pos = row_start;
          break;
        }
        chunk_rows = cand_rows;
        chunk_nnz += deg;
        if (row_bytes > chunk_max_row_bytes) chunk_max_row_bytes = row_bytes;
        if (deg > chunk_max_deg) chunk_max_deg = deg;
        ++r;
        if ((chunk_rows % kCheckpointStride) == 0ULL) {
          chunk_chk.push_back(static_cast<uint64_t>(pos - chunk_byte_start));
        }
      }

      if ((chunk_rows % kCheckpointStride) != 0ULL) {
        chunk_chk.push_back(static_cast<uint64_t>(pos - chunk_byte_start));
      }
      std::vector<uint8_t> chunk_bytes(encoded_data_.begin() + static_cast<std::ptrdiff_t>(chunk_byte_start),
                                       encoded_data_.begin() + static_cast<std::ptrdiff_t>(pos));
      chunks.emplace_back(row_begin_ + chunk_row_start, chunk_rows, num_cols_, chunk_nnz,
                          chunk_max_row_bytes, chunk_max_deg, index_bits_, std::move(chunk_chk),
                          std::move(chunk_bytes));
    }
    return chunks;
  }

  [[nodiscard]] uint64_t row_begin() const noexcept { return row_begin_; }
  [[nodiscard]] uint64_t num_rows() const noexcept { return num_rows_; }
  [[nodiscard]] uint64_t num_cols() const noexcept { return num_cols_; }
  [[nodiscard]] uint64_t nnz() const noexcept { return nnz_; }
  [[nodiscard]] uint64_t max_row_encoded_bytes() const noexcept { return max_row_encoded_bytes_; }
  [[nodiscard]] uint64_t max_row_nnz() const noexcept { return max_row_nnz_; }
  [[nodiscard]] uint32_t index_bits() const noexcept { return index_bits_; }
  [[nodiscard]] const std::vector<uint64_t>& block_byte_offsets() const noexcept {
    return block_byte_offsets_;
  }
  [[nodiscard]] const std::vector<uint8_t>& encoded_data() const noexcept { return encoded_data_; }

  [[nodiscard]] uint64_t compressed_bytes() const noexcept {
    return static_cast<uint64_t>(encoded_data_.size()) +
           static_cast<uint64_t>(block_byte_offsets_.size()) * sizeof(uint64_t);
  }

  [[nodiscard]] uint64_t csr64_bytes() const {
    const uint64_t off_words =
        bounded_detail::checked_add_u64_or_throw(num_rows_, 1ULL, "csr64_bytes row overflow");
    const uint64_t total_words =
        bounded_detail::checked_add_u64_or_throw(off_words, nnz_, "csr64_bytes total overflow");
    return bounded_detail::checked_mul_u64_or_throw(total_words, 8ULL, "csr64_bytes byte overflow");
  }

 private:
  uint64_t row_begin_ = 0ULL;
  uint64_t num_rows_ = 0ULL;
  uint64_t num_cols_ = 0ULL;
  uint64_t nnz_ = 0ULL;
  uint64_t max_row_encoded_bytes_ = 0ULL;
  uint64_t max_row_nnz_ = 0ULL;
  uint32_t index_bits_ = 64u;
  std::vector<uint64_t> block_byte_offsets_;
  std::vector<uint8_t> encoded_data_;
};

class CompactGF2Matrix {
 public:
  CompactGF2Matrix() = default;

  explicit CompactGF2Matrix(VarintGF2RowBlock block) : block_(std::move(block)) {
    block_.validate();
  }

  [[nodiscard]] static CompactGF2Matrix from_sparse(const GF2SparseMatrix& mat,
                                                    uint32_t max_index_bits = 64u) {
    mat.validate();
    auto blk = VarintGF2RowBlock::encode_from_csr(
        0ULL, mat.num_rows(), mat.num_cols(), mat.row_offsets().data(), mat.col_indices().data(),
        static_cast<uint64_t>(mat.col_indices().size()), max_index_bits);
    return CompactGF2Matrix(std::move(blk));
  }

  [[nodiscard]] static CompactGF2Matrix from_rows(uint64_t num_cols,
                                                  const std::vector<std::vector<uint64_t>>& rows,
                                                  uint32_t max_index_bits = 64u,
                                                  bool reduce_mod2 = false) {
    GF2SparseMatrix sparse = GF2SparseMatrix::from_rows(num_cols, rows, reduce_mod2);
    return from_sparse(sparse, max_index_bits);
  }

  void validate() const { block_.validate(); }

  [[nodiscard]] uint64_t num_rows() const noexcept { return block_.num_rows(); }
  [[nodiscard]] uint64_t num_cols() const noexcept { return block_.num_cols(); }
  [[nodiscard]] uint64_t nnz() const noexcept { return block_.nnz(); }
  [[nodiscard]] uint32_t index_bits() const noexcept { return block_.index_bits(); }
  [[nodiscard]] uint64_t max_row_compressed_bytes() const noexcept {
    return block_.max_row_encoded_bytes();
  }
  [[nodiscard]] uint64_t max_row_nnz() const noexcept { return block_.max_row_nnz(); }
  [[nodiscard]] uint64_t compressed_bytes() const noexcept { return block_.compressed_bytes(); }
  [[nodiscard]] uint64_t csr64_bytes() const { return block_.csr64_bytes(); }

  [[nodiscard]] double compression_ratio() const {
    const uint64_t cb = compressed_bytes();
    const uint64_t raw = csr64_bytes();
    return (cb > 0ULL) ? (static_cast<double>(raw) / static_cast<double>(cb)) : 1.0;
  }

  [[nodiscard]] double space_savings_pct() const {
    const uint64_t raw = csr64_bytes();
    const uint64_t cb = compressed_bytes();
    if (raw == 0ULL || cb >= raw) return 0.0;
    return (1.0 - static_cast<double>(cb) / static_cast<double>(raw)) * 100.0;
  }

  [[nodiscard]] MatrixGeometry geometry(uint32_t block_width = 64u,
                                        uint32_t num_work_vectors = 4u) const noexcept {
    MatrixGeometry g;
    g.nrows = num_rows();
    g.ncols = num_cols();
    g.nnz = nnz();
    g.compressed_bytes = compressed_bytes();
    g.block_width = block_width;
    g.num_work_vectors = num_work_vectors;
    g.max_row_compressed_bytes = max_row_compressed_bytes();
    g.max_row_nnz = max_row_nnz();
    return g;
  }

  void decode_row(uint64_t r, std::vector<uint64_t>& out) const { block_.decode_row(r, out); }
  [[nodiscard]] GF2SparseMatrix to_sparse() const { return block_.to_sparse(); }
  [[nodiscard]] const VarintGF2RowBlock& block() const noexcept { return block_; }

 private:
  VarintGF2RowBlock block_;
};

// ============================================================================
// External Storage Chunked Stream Format (Versioned GF2SparseMatrix Chunks)
//
// Container layout (Little-Endian):
//   Header (56 B):
//     magic[8] = "GNFSXMAT"
//     version(u32 = 1) | flags(u32 = 0)
//     num_rows(u64) | num_cols(u64) | nnz(u64) | num_chunks(u64)
//     header_fnv1a(u64)
//   Chunk i (0 .. num_chunks - 1):
//     chunk_row_begin(u64) | chunk_rows(u64) | chunk_nnz(u64) | chunk_hdr_fnv1a(u64)
//     GF2SparseMatrix versioned binary record ("GNFSGF2M" v1 + FNV-1a trailer)
// ============================================================================

struct ExternalStreamHeader {
  static constexpr std::array<uint8_t, 8> kMagic = {'G', 'N', 'F', 'S', 'X', 'M', 'A', 'T'};
  static constexpr uint32_t kVersion = 1u;
  static constexpr uint64_t kHeaderBytes = 56ULL;
  static constexpr uint64_t kChunkPrefixBytes = 32ULL;

  uint64_t num_rows = 0ULL;
  uint64_t num_cols = 0ULL;
  uint64_t nnz = 0ULL;
  uint64_t num_chunks = 0ULL;
};

struct ExternalWriteStats {
  uint64_t chunks_written = 0ULL;
  uint64_t total_bytes_written = 0ULL;
  uint64_t max_chunk_ram_bytes = 0ULL;
};

[[nodiscard]] inline ExternalWriteStats write_external_matrix_chunks(
    const CompactGF2Matrix& mat, std::ostream& os, uint64_t max_chunk_ram_bytes) {
  mat.validate();
  const uint64_t nrows = mat.num_rows();
  const uint64_t ncols = mat.num_cols();
  const uint64_t total_nnz = mat.nnz();

  // Pass 1: plan exact row ranges so every deserialized GF2SparseMatrix chunk obeys max_chunk_ram_bytes.
  struct ChunkRange {
    uint64_t row_begin = 0ULL;
    uint64_t row_count = 0ULL;
    uint64_t chunk_nnz = 0ULL;
    uint64_t ram_bytes = 0ULL;
  };
  std::vector<ChunkRange> ranges;
  {
    const auto& encoded = mat.block().encoded_data();
    const uint8_t* ptr = encoded.data();
    const size_t sz = encoded.size();
    size_t pos = 0;
    uint64_t r = 0ULL;
    while (r < nrows) {
      ChunkRange cur;
      cur.row_begin = r;
      while (r < nrows) {
        const size_t row_start = pos;
        const uint64_t deg = bounded_detail::decode_uvarint(ptr, sz, pos);
        for (uint64_t k = 0ULL; k < deg; ++k) {
          bounded_detail::skip_uvarint(ptr, sz, pos);
        }
        const uint64_t cand_rows = cur.row_count + 1ULL;
        const uint64_t cand_nnz = cur.chunk_nnz + deg;
        const uint64_t cand_ram = (cand_rows + 1ULL + cand_nnz) * 8ULL +
                                  GF2SparseMatrix::kHeaderBytes + GF2SparseMatrix::kTrailerBytes;
        if (cand_ram > max_chunk_ram_bytes) {
          if (cur.row_count == 0ULL) {
            std::ostringstream oss;
            oss << "Single matrix row CSR footprint (" << cand_ram
                << " B) exceeds external streaming host RAM chunk limit (" << max_chunk_ram_bytes
                << " B); refusing silent truncation";
            throw std::runtime_error(oss.str());
          }
          pos = row_start;
          break;
        }
        cur.row_count = cand_rows;
        cur.chunk_nnz = cand_nnz;
        cur.ram_bytes = cand_ram;
        ++r;
      }
      ranges.push_back(cur);
    }
  }

  // Write container header with FNV-1a checksum.
  uint64_t hdr_hash = detail::kFnv1aOffsetBasis;
  detail::write_bytes_hashed(os, ExternalStreamHeader::kMagic.data(),
                             ExternalStreamHeader::kMagic.size(), hdr_hash);
  detail::write_le32_hashed(os, ExternalStreamHeader::kVersion, hdr_hash);
  detail::write_le32_hashed(os, 0u, hdr_hash);
  detail::write_le64_hashed(os, nrows, hdr_hash);
  detail::write_le64_hashed(os, ncols, hdr_hash);
  detail::write_le64_hashed(os, total_nnz, hdr_hash);
  detail::write_le64_hashed(os, static_cast<uint64_t>(ranges.size()), hdr_hash);
  detail::write_le64_raw(os, hdr_hash);

  ExternalWriteStats stats;
  stats.chunks_written = static_cast<uint64_t>(ranges.size());
  stats.total_bytes_written = ExternalStreamHeader::kHeaderBytes;

  // Pass 2: materialize one bounded GF2SparseMatrix chunk at a time and serialize it.
  const auto& encoded = mat.block().encoded_data();
  const uint8_t* ptr = encoded.data();
  const size_t sz = encoded.size();
  size_t pos = 0;

  for (const auto& cr : ranges) {
    std::vector<uint64_t> offsets;
    offsets.reserve(static_cast<size_t>(cr.row_count + 1ULL));
    offsets.push_back(0ULL);
    std::vector<uint64_t> cols;
    cols.reserve(static_cast<size_t>(cr.chunk_nnz));

    for (uint64_t lr = 0ULL; lr < cr.row_count; ++lr) {
      const uint64_t deg = bounded_detail::decode_uvarint(ptr, sz, pos);
      uint64_t prev = 0ULL;
      for (uint64_t k = 0ULL; k < deg; ++k) {
        const uint64_t delta = bounded_detail::decode_uvarint(ptr, sz, pos);
        const uint64_t col = (k == 0ULL) ? delta : (prev + 1ULL + delta);
        cols.push_back(col);
        prev = col;
      }
      offsets.push_back(static_cast<uint64_t>(cols.size()));
    }

    GF2SparseMatrix chunk_mat(cr.row_count, ncols, std::move(offsets), std::move(cols));

    uint64_t ch_hash = detail::kFnv1aOffsetBasis;
    detail::write_le64_hashed(os, cr.row_begin, ch_hash);
    detail::write_le64_hashed(os, cr.row_count, ch_hash);
    detail::write_le64_hashed(os, cr.chunk_nnz, ch_hash);
    detail::write_le64_raw(os, ch_hash);

    chunk_mat.serialize(os);
    chunk_mat.release();

    const uint64_t chunk_disk_bytes =
        ExternalStreamHeader::kChunkPrefixBytes + GF2SparseMatrix::kHeaderBytes +
        (cr.row_count + 1ULL + cr.chunk_nnz) * 8ULL + GF2SparseMatrix::kTrailerBytes;
    stats.total_bytes_written += chunk_disk_bytes;
    if (cr.ram_bytes > stats.max_chunk_ram_bytes) {
      stats.max_chunk_ram_bytes = cr.ram_bytes;
    }
  }
  os.flush();
  if (!os) {
    throw std::runtime_error("External matrix chunk stream flush failed");
  }
  return stats;
}

// ============================================================================
// 4 Bit-Identical Executable GF(2) SpMV Backends + Execution Telemetry
// ============================================================================

struct SpmvExecutionReport {
  RouteKind route = RouteKind::Unsupported;
  uint64_t peak_vram_bytes = 0ULL;
  uint64_t peak_host_bytes = 0ULL;
  uint64_t transfer_bytes_per_iter = 0ULL;
  uint64_t disk_bytes_read = 0ULL;
  uint64_t chunks_processed = 0ULL;
  double wall_ms = 0.0;
  double pcie_lower_bound_ms = 0.0;
  double cpu_lower_bound_ms = 0.0;
  bool verified_within_budget = false;
  MsieveCompatDiagnostics msieve_diag{};
};

// Route 1: In-Core Compressed GF(2) SpMV
[[nodiscard]] inline SpmvExecutionReport spmv_incore_compressed(
    const CompactGF2Matrix& mat, const BlockVector64& x, const MemoryBudgets& budgets,
    BlockVector64& y_out, uint32_t num_work_vectors = 4u) {
  mat.validate();
  if (x.length() != mat.num_cols()) {
    throw std::invalid_argument("spmv_incore_compressed: x.length() != num_cols");
  }
  const auto work_vec =
      compute_working_vector_footprint(mat.num_rows(), mat.num_cols(), 64u, num_work_vectors);
  if (work_vec.overflow) {
    throw std::overflow_error("spmv_incore_compressed: working vector footprint overflow");
  }
  const uint64_t usable_vram = budgets.usable_vram_bytes();
  const uint64_t peak_vram = bounded_detail::checked_add_u64_or_throw(
      mat.compressed_bytes(), work_vec.total_bytes, "spmv_incore_compressed VRAM overflow");
  if (peak_vram > usable_vram) {
    std::ostringstream oss;
    oss << "spmv_incore_compressed exceeds usable VRAM budget (" << peak_vram << " B > "
        << usable_vram << " B)";
    throw std::runtime_error(oss.str());
  }

  y_out = BlockVector64(mat.num_rows(), 0ULL);
  const auto t0 = std::chrono::steady_clock::now();
  VarintGF2RowBlock::spmv_encoded_buffer(
      mat.block().encoded_data().data(), mat.block().encoded_data().size(), 0ULL, mat.num_rows(),
      mat.num_cols(), x.data(), y_out.data());
  const auto t1 = std::chrono::steady_clock::now();

  SpmvExecutionReport rep;
  rep.route = RouteKind::InCoreCompressed;
  rep.peak_vram_bytes = peak_vram;
  rep.peak_host_bytes = x.byte_size() + y_out.byte_size();
  rep.transfer_bytes_per_iter = 0ULL;  // Zero per-iteration PCIe transfer after initial load.
  rep.disk_bytes_read = 0ULL;
  rep.chunks_processed = 1ULL;
  rep.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  rep.pcie_lower_bound_ms = 0.0;
  rep.cpu_lower_bound_ms =
      static_cast<double>(mat.compressed_bytes()) / (budgets.cpu_bandwidth_gbps * 1e6);
  rep.verified_within_budget = (rep.peak_vram_bytes <= budgets.vram_budget_bytes);
  rep.msieve_diag = evaluate_msieve_compat(mat.geometry(64u, num_work_vectors));
  return rep;
}

// Route 2: Out-of-Core Double-Buffered Pinned Staging GF(2) SpMV
[[nodiscard]] inline SpmvExecutionReport spmv_out_of_core_double_buffered(
    const CompactGF2Matrix& mat, const BlockVector64& x, const MemoryBudgets& budgets,
    BlockVector64& y_out, uint32_t num_work_vectors = 4u) {
  mat.validate();
  if (x.length() != mat.num_cols()) {
    throw std::invalid_argument("spmv_out_of_core_double_buffered: x.length() != num_cols");
  }
  const auto work_vec =
      compute_working_vector_footprint(mat.num_rows(), mat.num_cols(), 64u, num_work_vectors);
  if (work_vec.overflow) {
    throw std::overflow_error("spmv_out_of_core_double_buffered: working vector overflow");
  }
  const uint64_t usable_vram = budgets.usable_vram_bytes();
  const uint64_t usable_host = budgets.usable_host_bytes();
  if (work_vec.total_bytes >= usable_vram) {
    std::ostringstream oss;
    oss << "spmv_out_of_core_double_buffered: working vectors (" << work_vec.total_bytes
        << " B) exceed usable VRAM (" << usable_vram << " B); use CPU RAM-resident route";
    throw std::runtime_error(oss.str());
  }

  const uint64_t io_vec_bytes = x.byte_size() + mat.num_rows() * sizeof(uint64_t);
  const uint64_t host_base = bounded_detail::checked_add_u64_or_throw(
      mat.compressed_bytes(), io_vec_bytes, "spmv_out_of_core host base overflow");
  if (host_base >= usable_host) {
    std::ostringstream oss;
    oss << "spmv_out_of_core_double_buffered: host matrix+vectors (" << host_base
        << " B) exceed usable host RAM (" << usable_host << " B)";
    throw std::runtime_error(oss.str());
  }

  uint64_t max_slot_bytes =
      std::min((usable_vram - work_vec.total_bytes) / 2ULL, (usable_host - host_base) / 2ULL);
  if (budgets.staging_slot_limit_bytes > 0ULL) {
    max_slot_bytes = std::min(max_slot_bytes, budgets.staging_slot_limit_bytes);
  }
  if (max_slot_bytes == 0ULL) {
    throw std::runtime_error("spmv_out_of_core_double_buffered: zero VRAM staging budget");
  }

  // Partition matrix into VRAM-bounded double-buffered chunks (throws if any row exceeds slot).
  const std::vector<VarintGF2RowBlock> chunks = mat.block().split_to_budget(max_slot_bytes);
  y_out = BlockVector64(mat.num_rows(), 0ULL);

  // Explicit alternating double-buffer staging slots buf[0], buf[1].
  std::array<std::vector<uint8_t>, 2> staging_bufs;
  std::array<uint64_t, 2> peak_slot_bytes = {0ULL, 0ULL};
  uint64_t total_h2d_bytes = 0ULL;
  uint64_t max_chunk_output_bytes = 0ULL;

  const auto t0 = std::chrono::steady_clock::now();
  for (size_t ci = 0; ci < chunks.size(); ++ci) {
    const auto& ch = chunks[ci];
    const size_t slot = ci & 1u;
    const auto& src = ch.encoded_data();
    // Stage compressed chunk payload into pinned/device buffer slot[ci & 1].
    staging_bufs[slot].assign(src.begin(), src.end());
    const uint64_t staged_bytes = ch.compressed_bytes();
    if (staged_bytes > peak_slot_bytes[slot]) {
      peak_slot_bytes[slot] = staged_bytes;
    }
    total_h2d_bytes += staged_bytes;
    const uint64_t chunk_out_bytes = ch.num_rows() * sizeof(uint64_t);
    if (chunk_out_bytes > max_chunk_output_bytes) {
      max_chunk_output_bytes = chunk_out_bytes;
    }

    // Execute GF(2) SpMV directly from the staged device buffer slot[ci & 1].
    VarintGF2RowBlock::spmv_encoded_buffer(staging_bufs[slot].data(), staging_bufs[slot].size(),
                                           ch.row_begin(), ch.num_rows(), ch.num_cols(), x.data(),
                                           y_out.data());
  }
  const auto t1 = std::chrono::steady_clock::now();

  const uint64_t peak_vram = work_vec.total_bytes + peak_slot_bytes[0] + peak_slot_bytes[1];
  const uint64_t peak_host =
      mat.compressed_bytes() + peak_slot_bytes[0] + peak_slot_bytes[1] + io_vec_bytes;
  if (peak_vram > budgets.vram_budget_bytes || peak_host > budgets.host_ram_budget_bytes) {
    throw std::logic_error("spmv_out_of_core_double_buffered violated memory budget invariant");
  }

  SpmvExecutionReport rep;
  rep.route = RouteKind::OutOfCoreDoubleBuffered;
  rep.peak_vram_bytes = peak_vram;
  rep.peak_host_bytes = peak_host;
  rep.transfer_bytes_per_iter = total_h2d_bytes + 2ULL * max_chunk_output_bytes;
  rep.disk_bytes_read = 0ULL;
  rep.chunks_processed = static_cast<uint64_t>(chunks.size());
  rep.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  rep.pcie_lower_bound_ms =
      static_cast<double>(rep.transfer_bytes_per_iter) / (budgets.pcie_bandwidth_gbps * 1e6);
  rep.cpu_lower_bound_ms =
      static_cast<double>(mat.compressed_bytes()) / (budgets.cpu_bandwidth_gbps * 1e6);
  rep.verified_within_budget =
      (rep.peak_vram_bytes <= budgets.vram_budget_bytes &&
       rep.peak_host_bytes <= budgets.host_ram_budget_bytes);
  rep.msieve_diag = evaluate_msieve_compat(mat.geometry(64u, num_work_vectors));
  return rep;
}

// Route 3: CPU RAM-Resident Compressed GF(2) SpMV
[[nodiscard]] inline SpmvExecutionReport spmv_cpu_ram_resident(
    const CompactGF2Matrix& mat, const BlockVector64& x, const MemoryBudgets& budgets,
    BlockVector64& y_out, uint32_t num_work_vectors = 4u) {
  mat.validate();
  if (x.length() != mat.num_cols()) {
    throw std::invalid_argument("spmv_cpu_ram_resident: x.length() != num_cols");
  }
  const auto work_vec =
      compute_working_vector_footprint(mat.num_rows(), mat.num_cols(), 64u, num_work_vectors);
  if (work_vec.overflow) {
    throw std::overflow_error("spmv_cpu_ram_resident: working vector overflow");
  }
  const uint64_t usable_host = budgets.usable_host_bytes();
  const uint64_t peak_host = bounded_detail::checked_add_u64_or_throw(
      mat.compressed_bytes(), work_vec.total_bytes, "spmv_cpu_ram_resident host overflow");
  if (peak_host > usable_host) {
    std::ostringstream oss;
    oss << "spmv_cpu_ram_resident exceeds usable host RAM budget (" << peak_host << " B > "
        << usable_host << " B)";
    throw std::runtime_error(oss.str());
  }

  y_out = BlockVector64(mat.num_rows(), 0ULL);
  const auto t0 = std::chrono::steady_clock::now();
  const size_t num_chk_blocks =
      (mat.block().block_byte_offsets().size() > 1) ? (mat.block().block_byte_offsets().size() - 1) : 0;
  const uint32_t nthreads = std::max<uint32_t>(1u, budgets.cpu_threads);

  if (nthreads == 1u || num_chk_blocks < 4u) {
    VarintGF2RowBlock::spmv_encoded_buffer(
        mat.block().encoded_data().data(), mat.block().encoded_data().size(), 0ULL, mat.num_rows(),
        mat.num_cols(), x.data(), y_out.data());
  } else {
    const size_t workers = std::min<size_t>(nthreads, num_chk_blocks);
    std::vector<std::thread> pool;
    pool.reserve(workers);
    std::exception_ptr first_ex;
    std::atomic<bool> failed{false};
    for (size_t tid = 0; tid < workers; ++tid) {
      const size_t b0 = (num_chk_blocks * tid) / workers;
      const size_t b1 = (num_chk_blocks * (tid + 1)) / workers;
      pool.emplace_back([&, b0, b1]() {
        try {
          mat.block().spmv_checkpoint_range(b0, b1, x.data(), y_out.data());
        } catch (...) {
          if (!failed.exchange(true)) {
            first_ex = std::current_exception();
          }
        }
      });
    }
    for (auto& th : pool) th.join();
    if (first_ex) std::rethrow_exception(first_ex);
  }
  const auto t1 = std::chrono::steady_clock::now();

  SpmvExecutionReport rep;
  rep.route = RouteKind::CpuRamResident;
  rep.peak_vram_bytes = 0ULL;
  rep.peak_host_bytes = peak_host;
  rep.transfer_bytes_per_iter = 0ULL;
  rep.disk_bytes_read = 0ULL;
  rep.chunks_processed = 1ULL;
  rep.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  rep.pcie_lower_bound_ms = 0.0;
  rep.cpu_lower_bound_ms =
      static_cast<double>(mat.compressed_bytes()) / (budgets.cpu_bandwidth_gbps * 1e6);
  rep.verified_within_budget = (rep.peak_host_bytes <= budgets.host_ram_budget_bytes);
  rep.msieve_diag = evaluate_msieve_compat(mat.geometry(64u, num_work_vectors));
  return rep;
}

// Route 4a: External Storage Streaming SpMV from an existing validated binary stream
[[nodiscard]] inline SpmvExecutionReport spmv_external_storage_streaming_from_stream(
    std::istream& is, const BlockVector64& x, const MemoryBudgets& budgets, BlockVector64& y_out,
    uint32_t num_work_vectors = 4u) {
  const auto t0 = std::chrono::steady_clock::now();

  // Read & validate container header (magic + version + flags + FNV-1a checksum).
  uint64_t hdr_hash = detail::kFnv1aOffsetBasis;
  std::array<uint8_t, 8> magic{};
  detail::read_bytes_hashed(is, magic.data(), magic.size(), hdr_hash);
  if (magic != ExternalStreamHeader::kMagic) {
    throw std::runtime_error("ExternalStorageFallback: invalid container magic bytes");
  }
  const uint32_t version = detail::read_le32_hashed(is, hdr_hash);
  if (version != ExternalStreamHeader::kVersion) {
    throw std::runtime_error("ExternalStorageFallback: unsupported container format version");
  }
  const uint32_t flags = detail::read_le32_hashed(is, hdr_hash);
  if (flags != 0u) {
    throw std::runtime_error("ExternalStorageFallback: unsupported non-zero flags");
  }
  const uint64_t nrows = detail::read_le64_hashed(is, hdr_hash);
  const uint64_t ncols = detail::read_le64_hashed(is, hdr_hash);
  const uint64_t expected_nnz = detail::read_le64_hashed(is, hdr_hash);
  const uint64_t num_chunks = detail::read_le64_hashed(is, hdr_hash);
  const uint64_t stored_hdr_hash = detail::read_le64_raw(is);
  if (stored_hdr_hash != hdr_hash) {
    throw std::runtime_error("ExternalStorageFallback: container header checksum mismatch");
  }

  if (x.length() != ncols) {
    throw std::invalid_argument("ExternalStorageFallback: x.length() != stream num_cols");
  }
  const auto work_vec = compute_working_vector_footprint(nrows, ncols, 64u, num_work_vectors);
  if (work_vec.overflow) {
    throw std::overflow_error("ExternalStorageFallback: working vector overflow");
  }
  const uint64_t usable_host = budgets.usable_host_bytes();
  if (work_vec.total_bytes >= usable_host) {
    throw std::runtime_error(
        "ExternalStorageFallback: working vectors alone exceed usable host RAM budget");
  }
  uint64_t max_chunk_ram = usable_host - work_vec.total_bytes;
  if (budgets.external_chunk_limit_bytes > 0ULL) {
    max_chunk_ram = std::min(max_chunk_ram, budgets.external_chunk_limit_bytes);
  }

  y_out = BlockVector64(nrows, 0ULL);

  uint64_t disk_read = ExternalStreamHeader::kHeaderBytes;
  uint64_t peak_chunk_ram = 0ULL;
  uint64_t expected_row_begin = 0ULL;
  uint64_t observed_nnz = 0ULL;
  uint64_t max_row_nnz = 0ULL;

  for (uint64_t ci = 0ULL; ci < num_chunks; ++ci) {
    uint64_t ch_hash = detail::kFnv1aOffsetBasis;
    const uint64_t row_begin = detail::read_le64_hashed(is, ch_hash);
    const uint64_t chunk_rows = detail::read_le64_hashed(is, ch_hash);
    const uint64_t chunk_nnz = detail::read_le64_hashed(is, ch_hash);
    const uint64_t stored_ch_hash = detail::read_le64_raw(is);
    if (stored_ch_hash != ch_hash) {
      throw std::runtime_error("ExternalStorageFallback: chunk prefix checksum mismatch");
    }
    if (chunk_rows == 0ULL) {
      throw std::runtime_error("ExternalStorageFallback: zero-row chunk is invalid");
    }
    if (row_begin != expected_row_begin || chunk_rows > nrows - row_begin) {
      throw std::runtime_error("ExternalStorageFallback: non-contiguous or out-of-range chunk rows");
    }

    const uint64_t chunk_off_words = bounded_detail::checked_add_u64_or_throw(
        chunk_rows, 1ULL, "ExternalStorageFallback: chunk row_offsets overflow");
    const uint64_t chunk_total_words = bounded_detail::checked_add_u64_or_throw(
        chunk_off_words, chunk_nnz, "ExternalStorageFallback: chunk word count overflow");
    const uint64_t chunk_payload_bytes = bounded_detail::checked_mul_u64_or_throw(
        chunk_total_words, 8ULL, "ExternalStorageFallback: chunk byte size overflow");
    const uint64_t chunk_ram = bounded_detail::checked_add_u64_or_throw(
        chunk_payload_bytes,
        static_cast<uint64_t>(GF2SparseMatrix::kHeaderBytes + GF2SparseMatrix::kTrailerBytes),
        "ExternalStorageFallback: chunk RAM size overflow");
    if (chunk_ram > max_chunk_ram) {
      std::ostringstream oss;
      oss << "ExternalStorageFallback: chunk " << ci << " RAM footprint (" << chunk_ram
          << " B) exceeds bounded host chunk budget (" << max_chunk_ram << " B)";
      throw std::runtime_error(oss.str());
    }

    // Deserialize versioned GF2SparseMatrix record (verifies magic, version, FNV-1a, validate()).
    GF2SparseMatrix chunk = GF2SparseMatrix::deserialize(is, chunk_rows, chunk_nnz);
    if (chunk.num_rows() != chunk_rows || chunk.num_cols() != ncols || chunk.nnz() != chunk_nnz) {
      throw std::runtime_error(
          "ExternalStorageFallback: GF2SparseMatrix chunk dimensions mismatch prefix metadata");
    }

    const auto& offs = chunk.row_offsets();
    const auto& cols = chunk.col_indices();
    const uint64_t* x_ptr = x.data();
    uint64_t* y_ptr = y_out.data();
    for (uint64_t lr = 0ULL; lr < chunk_rows; ++lr) {
      const uint64_t s = offs[static_cast<size_t>(lr)];
      const uint64_t e = offs[static_cast<size_t>(lr + 1ULL)];
      if (e - s > max_row_nnz) max_row_nnz = e - s;
      uint64_t acc = 0ULL;
      for (uint64_t k = s; k < e; ++k) {
        acc ^= x_ptr[static_cast<size_t>(cols[static_cast<size_t>(k)])];
      }
      y_ptr[static_cast<size_t>(row_begin + lr)] = acc;
    }

    // Immediately release chunk buffer before reading next chunk.
    chunk.release();
    chunk.assert_released();

    if (chunk_ram > peak_chunk_ram) peak_chunk_ram = chunk_ram;
    const uint64_t chunk_disk_bytes = bounded_detail::checked_add_u64_or_throw(
        ExternalStreamHeader::kChunkPrefixBytes, chunk_ram,
        "ExternalStorageFallback: chunk disk byte overflow");
    disk_read = bounded_detail::checked_add_u64_or_throw(
        disk_read, chunk_disk_bytes, "ExternalStorageFallback: total disk_read overflow");
    expected_row_begin += chunk_rows;
    observed_nnz += chunk_nnz;
  }

  if (expected_row_begin != nrows || observed_nnz != expected_nnz) {
    throw std::runtime_error(
        "ExternalStorageFallback: streamed chunks do not match header row/nnz totals");
  }

  const auto t1 = std::chrono::steady_clock::now();
  const uint64_t peak_host = work_vec.total_bytes + peak_chunk_ram;

  SpmvExecutionReport rep;
  rep.route = RouteKind::ExternalStorageFallback;
  rep.peak_vram_bytes = 0ULL;
  rep.peak_host_bytes = peak_host;
  rep.transfer_bytes_per_iter = 0ULL;
  rep.disk_bytes_read = disk_read;
  rep.chunks_processed = num_chunks;
  rep.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  rep.pcie_lower_bound_ms = 0.0;
  rep.cpu_lower_bound_ms =
      static_cast<double>(disk_read) / (budgets.disk_bandwidth_gbps * 1e6);
  rep.verified_within_budget = (rep.peak_host_bytes <= budgets.host_ram_budget_bytes &&
                                rep.disk_bytes_read <= budgets.disk_budget_bytes);
  MatrixGeometry g;
  g.nrows = nrows;
  g.ncols = ncols;
  g.nnz = expected_nnz;
  g.max_row_nnz = max_row_nnz;
  rep.msieve_diag = evaluate_msieve_compat(g);
  return rep;
}

// Route 4b: External Storage Streaming SpMV writing & reading a bounded chunked file on disk
[[nodiscard]] inline SpmvExecutionReport spmv_external_storage_streaming(
    const CompactGF2Matrix& mat, const BlockVector64& x, const MemoryBudgets& budgets,
    BlockVector64& y_out, const std::string& file_path = "", uint32_t num_work_vectors = 4u) {
  mat.validate();
  const auto work_vec =
      compute_working_vector_footprint(mat.num_rows(), mat.num_cols(), 64u, num_work_vectors);
  if (work_vec.overflow) {
    throw std::overflow_error("spmv_external_storage_streaming: working vector overflow");
  }
  const uint64_t usable_host = budgets.usable_host_bytes();
  if (work_vec.total_bytes >= usable_host) {
    throw std::runtime_error(
        "spmv_external_storage_streaming: working vectors exceed usable host RAM budget");
  }
  uint64_t max_chunk_ram = usable_host - work_vec.total_bytes;
  if (budgets.external_chunk_limit_bytes > 0ULL) {
    max_chunk_ram = std::min(max_chunk_ram, budgets.external_chunk_limit_bytes);
  }

  bounded_detail::ScopedTempFile temp;
  std::filesystem::path target_path;
  if (!file_path.empty()) {
    target_path = std::filesystem::path(file_path);
    temp.remove_on_destroy = false;
  } else {
    target_path = bounded_detail::make_unique_temp_path("gnfs_ext_spmv");
    temp.path = target_path;
    temp.remove_on_destroy = true;
  }

  {
    std::ofstream ofs(target_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      throw std::runtime_error("spmv_external_storage_streaming: failed to open output file");
    }
    const ExternalWriteStats ws = write_external_matrix_chunks(mat, ofs, max_chunk_ram);
    if (ws.total_bytes_written > budgets.disk_budget_bytes) {
      std::ostringstream oss;
      oss << "spmv_external_storage_streaming: serialized stream (" << ws.total_bytes_written
          << " B) exceeds disk budget (" << budgets.disk_budget_bytes << " B)";
      throw std::runtime_error(oss.str());
    }
  }

  std::ifstream ifs(target_path, std::ios::binary);
  if (!ifs) {
    throw std::runtime_error("spmv_external_storage_streaming: failed to reopen chunked file");
  }
  return spmv_external_storage_streaming_from_stream(ifs, x, budgets, y_out, num_work_vectors);
}

// Unified Planner + Executor for BlockVector64
[[nodiscard]] inline SpmvExecutionReport execute_spmv(
    const CompactGF2Matrix& mat, const BlockVector64& x, const MemoryBudgets& budgets,
    BlockVector64& y_out, const std::string& external_file_path = "",
    uint32_t num_work_vectors = 4u) {
  const MatrixGeometry geom = mat.geometry(64u, num_work_vectors);
  const SpMVRoutePlan plan = select_spmv_route(geom, budgets);
  if (plan.route == RouteKind::Unsupported) {
    throw std::runtime_error("execute_spmv rejected by planner: " + plan.diagnostic);
  }
  switch (plan.route) {
    case RouteKind::InCoreCompressed:
      return spmv_incore_compressed(mat, x, budgets, y_out, num_work_vectors);
    case RouteKind::OutOfCoreDoubleBuffered:
      return spmv_out_of_core_double_buffered(mat, x, budgets, y_out, num_work_vectors);
    case RouteKind::CpuRamResident:
      return spmv_cpu_ram_resident(mat, x, budgets, y_out, num_work_vectors);
    case RouteKind::ExternalStorageFallback:
      return spmv_external_storage_streaming(mat, x, budgets, y_out, external_file_path,
                                             num_work_vectors);
    case RouteKind::Unsupported:
      break;
  }
  throw std::logic_error("execute_spmv reached unreachable route");
}

// BitPackedVector convenience adapter (bit-identical with GF2SparseMatrix::matvec_gf2)
[[nodiscard]] inline SpmvExecutionReport execute_spmv(
    const CompactGF2Matrix& mat, const BitPackedVector& x, const MemoryBudgets& budgets,
    BitPackedVector& y_out, const std::string& external_file_path = "",
    uint32_t num_work_vectors = 4u) {
  x.validate();
  BlockVector64 bx(x.bit_length(), 0ULL);
  bx.set_lane(0u, x);
  BlockVector64 by;
  SpmvExecutionReport rep =
      execute_spmv(mat, bx, budgets, by, external_file_path, num_work_vectors);
  y_out = by.extract_lane(0u);
  return rep;
}

// ============================================================================
// WDDM-Aware Bounded SpMV / Krylov Dispatch Chunking (Issue #46 / ARCH-22)
// ============================================================================

using BoundedGF2Matrix = CompactGF2Matrix;

struct SpMvDispatchBudget {
  bool bounded = false;
  uint64_t max_nnz_per_dispatch = uint64_t(16) * uint64_t(1024) * uint64_t(1024);
  double target_slice_ms = 250.0;
  double observed_limit_ms = 1000.0;
  uint64_t max_rows_per_dispatch = 262144;

  void validate() const {
    if (!bounded) return;
    if (max_nnz_per_dispatch == uint64_t(0)) {
      throw std::invalid_argument(
          "SpMvDispatchBudget::max_nnz_per_dispatch must be >= 1 when bounded");
    }
    if (max_rows_per_dispatch == uint64_t(0)) {
      throw std::invalid_argument(
          "SpMvDispatchBudget::max_rows_per_dispatch must be >= 1 when bounded");
    }
    if (!std::isfinite(target_slice_ms) || target_slice_ms <= 0.0) {
      throw std::invalid_argument("SpMvDispatchBudget::target_slice_ms must be finite > 0");
    }
    if (!std::isfinite(observed_limit_ms) || observed_limit_ms < target_slice_ms) {
      throw std::invalid_argument(
          "SpMvDispatchBudget::observed_limit_ms must be finite >= target_slice_ms");
    }
  }
};

struct SpMvDispatchChunk {
  uint64_t row_begin = 0;
  uint64_t row_end = 0;
  uint64_t nnz = 0;
  uint64_t chunk_index = 0;
  uint64_t encoded_byte_begin = 0;
  uint64_t encoded_byte_end = 0;

  [[nodiscard]] uint64_t num_rows() const noexcept {
    return (row_end >= row_begin) ? (row_end - row_begin) : uint64_t(0);
  }
};

struct SpMvChunkTelemetry {
  uint64_t chunk_index = 0;
  uint64_t row_begin = 0;
  uint64_t row_end = 0;
  uint64_t nnz = 0;
  double elapsed_ms = 0.0;
};

struct SpMvChunkedCheckpoint {
  uint64_t next_chunk_index = 0;
  uint64_t total_chunks = 0;
  uint64_t rows_completed = 0;
  uint64_t nnz_completed = 0;
  double cumulative_ms = 0.0;
  bool completed = false;
  BlockVector64 partial_y;
  SpMvChunkedCheckpoint() = default;
};

struct SpMvChunkedReport {
  RouteKind route = RouteKind::Unsupported;
  uint64_t chunks_planned = 0;
  uint64_t chunks_executed = 0;
  uint64_t rows_completed = 0;
  uint64_t nnz_completed = 0;
  double total_ms = 0.0;
  double max_chunk_ms = 0.0;
  bool completed = false;
  bool stopped_early = false;
  bool observed_limit_exceeded = false;
  std::vector<SpMvChunkTelemetry> chunk_telemetry;
};

struct KrylovCheckpoint {
  uint64_t step_index = 0;
  uint64_t total_steps = 0;
  bool completed = false;
  BlockVector64 current_v;
  SpMvChunkedCheckpoint spmv_ckpt;
};

struct AlwaysContinueSpMvChunk {
  bool operator()(const SpMvChunkTelemetry&, const SpMvChunkedCheckpoint&) const noexcept {
    return true;
  }
};

// Partition matrix rows into WDDM-bounded SpMV dispatch slices obeying both
// max_nnz_per_dispatch and max_rows_per_dispatch. A single mega-row whose degree
// exceeds max_nnz_per_dispatch forms a singleton chunk so forward progress is
// guaranteed without silent truncation.
[[nodiscard]] inline std::vector<SpMvDispatchChunk> plan_spmv_dispatch_chunks(
    const BoundedGF2Matrix& mat, const SpMvDispatchBudget& budget) {
  mat.validate();
  budget.validate();
  const uint64_t nrows = mat.num_rows();
  if (nrows == uint64_t(0)) {
    return {};
  }
  const auto& encoded = mat.block().encoded_data();
  if (!budget.bounded) {
    SpMvDispatchChunk ch;
    ch.row_begin = 0;
    ch.row_end = nrows;
    ch.nnz = mat.nnz();
    ch.chunk_index = 0;
    ch.encoded_byte_begin = 0;
    ch.encoded_byte_end = static_cast<uint64_t>(encoded.size());
    return {ch};
  }

  std::vector<SpMvDispatchChunk> chunks;
  const uint8_t* ptr = encoded.data();
  const size_t sz = encoded.size();
  size_t pos = 0;

  uint64_t chunk_row_begin = 0;
  uint64_t chunk_rows = 0;
  uint64_t chunk_nnz = 0;
  uint64_t chunk_byte_begin = 0;
  uint64_t chunk_idx = 0;

  for (uint64_t r = 0; r < nrows; ++r) {
    const size_t row_byte_start = pos;
    const uint64_t deg = bounded_detail::decode_uvarint(ptr, sz, pos);
    for (uint64_t k = 0; k < deg; ++k) {
      bounded_detail::skip_uvarint(ptr, sz, pos);
    }

    const bool nnz_overflow =
        (deg > budget.max_nnz_per_dispatch) ||
        (chunk_nnz > budget.max_nnz_per_dispatch - deg);
    const bool row_overflow = (chunk_rows >= budget.max_rows_per_dispatch);
    if (chunk_rows > uint64_t(0) && (nnz_overflow || row_overflow)) {
      SpMvDispatchChunk ch;
      ch.row_begin = chunk_row_begin;
      ch.row_end = r;
      ch.nnz = chunk_nnz;
      ch.chunk_index = chunk_idx++;
      ch.encoded_byte_begin = chunk_byte_begin;
      ch.encoded_byte_end = static_cast<uint64_t>(row_byte_start);
      chunks.push_back(ch);

      chunk_row_begin = r;
      chunk_rows = 0;
      chunk_nnz = 0;
      chunk_byte_begin = static_cast<uint64_t>(row_byte_start);
    }

    chunk_rows += uint64_t(1);
    chunk_nnz = bounded_detail::checked_add_u64_or_throw(
        chunk_nnz, deg, "plan_spmv_dispatch_chunks nnz overflow");
  }

  if (chunk_rows > uint64_t(0)) {
    SpMvDispatchChunk ch;
    ch.row_begin = chunk_row_begin;
    ch.row_end = nrows;
    ch.nnz = chunk_nnz;
    ch.chunk_index = chunk_idx++;
    ch.encoded_byte_begin = chunk_byte_begin;
    ch.encoded_byte_end = static_cast<uint64_t>(pos);
    chunks.push_back(ch);
  }
  return chunks;
}

[[nodiscard]] inline std::vector<SpMvDispatchChunk> plan_spmv_dispatch_chunks(
    const GF2SparseMatrix& mat, const SpMvDispatchBudget& budget) {
  mat.validate();
  budget.validate();
  const uint64_t nrows = mat.num_rows();
  if (nrows == uint64_t(0)) {
    return {};
  }
  if (!budget.bounded) {
    SpMvDispatchChunk ch;
    ch.row_begin = 0;
    ch.row_end = nrows;
    ch.nnz = mat.nnz();
    ch.chunk_index = 0;
    return {ch};
  }

  std::vector<SpMvDispatchChunk> chunks;
  const auto& offs = mat.row_offsets();
  uint64_t chunk_row_begin = 0;
  uint64_t chunk_rows = 0;
  uint64_t chunk_nnz = 0;
  uint64_t chunk_idx = 0;

  for (uint64_t r = 0; r < nrows; ++r) {
    const uint64_t deg = offs[static_cast<size_t>(r + uint64_t(1))] - offs[static_cast<size_t>(r)];
    const bool nnz_overflow =
        (deg > budget.max_nnz_per_dispatch) ||
        (chunk_nnz > budget.max_nnz_per_dispatch - deg);
    const bool row_overflow = (chunk_rows >= budget.max_rows_per_dispatch);
    if (chunk_rows > uint64_t(0) && (nnz_overflow || row_overflow)) {
      SpMvDispatchChunk ch;
      ch.row_begin = chunk_row_begin;
      ch.row_end = r;
      ch.nnz = chunk_nnz;
      ch.chunk_index = chunk_idx++;
      chunks.push_back(ch);

      chunk_row_begin = r;
      chunk_rows = 0;
      chunk_nnz = 0;
    }

    chunk_rows += uint64_t(1);
    chunk_nnz = bounded_detail::checked_add_u64_or_throw(
        chunk_nnz, deg, "plan_spmv_dispatch_chunks nnz overflow");
  }

  if (chunk_rows > uint64_t(0)) {
    SpMvDispatchChunk ch;
    ch.row_begin = chunk_row_begin;
    ch.row_end = nrows;
    ch.nnz = chunk_nnz;
    ch.chunk_index = chunk_idx++;
    chunks.push_back(ch);
  }
  return chunks;
}

namespace bounded_detail {

// Execute a single SpMvDispatchChunk under the selected route while preserving
// exact GF(2) semantics and memory-budget staging constraints.
inline void execute_single_dispatch_chunk(const BoundedGF2Matrix& mat, const SpMvDispatchChunk& ch,
                                          RouteKind route, const MemoryBudgets* mem_budgets,
                                          uint32_t num_work_vectors, const BlockVector64& x,
                                          BlockVector64& y_buf) {
  const auto& enc = mat.block().encoded_data();
  const uint8_t* chunk_ptr = enc.data() + static_cast<size_t>(ch.encoded_byte_begin);
  const size_t chunk_bytes = static_cast<size_t>(ch.encoded_byte_end - ch.encoded_byte_begin);
  const uint64_t chunk_rows = ch.num_rows();
  if (chunk_rows == uint64_t(0)) return;

  if (route == RouteKind::InCoreCompressed || route == RouteKind::CpuRamResident ||
      mem_budgets == nullptr) {
    VarintGF2RowBlock::spmv_encoded_buffer(chunk_ptr, chunk_bytes, ch.row_begin, chunk_rows,
                                           mat.num_cols(), x.data(), y_buf.data());
    return;
  }

  const auto work_vec =
      compute_working_vector_footprint(mat.num_rows(), mat.num_cols(), 64u, num_work_vectors);
  if (work_vec.overflow) {
    throw std::overflow_error("execute_single_dispatch_chunk: working vector footprint overflow");
  }

  if (route == RouteKind::OutOfCoreDoubleBuffered) {
    const uint64_t usable_vram = mem_budgets->usable_vram_bytes();
    const uint64_t usable_host = mem_budgets->usable_host_bytes();
    const uint64_t io_vec_bytes = x.byte_size() + mat.num_rows() * sizeof(uint64_t);
    const uint64_t host_base = bounded_detail::checked_add_u64_or_throw(
        mat.compressed_bytes(), io_vec_bytes, "spmv_chunked OOC host base overflow");
    if (work_vec.total_bytes >= usable_vram || host_base >= usable_host) {
      throw std::runtime_error("spmv_chunked OOC: insufficient VRAM/host staging headroom");
    }
    uint64_t max_slot_bytes = std::min<uint64_t>((usable_vram - work_vec.total_bytes) / uint64_t(2),
                                                 (usable_host - host_base) / uint64_t(2));
    if (mem_budgets->staging_slot_limit_bytes > uint64_t(0)) {
      max_slot_bytes = std::min<uint64_t>(max_slot_bytes, mem_budgets->staging_slot_limit_bytes);
    }
    std::array<std::vector<uint8_t>, 2> staging_bufs;
    size_t pos = 0;
    uint64_t r = 0;
    size_t sub_idx = 0;
    while (r < chunk_rows) {
      const uint64_t sub_row_start = r;
      const size_t sub_byte_start = pos;
      uint64_t sub_rows = 0;
      while (r < chunk_rows) {
        const size_t row_start = pos;
        const uint64_t deg = decode_uvarint(chunk_ptr, chunk_bytes, pos);
        for (uint64_t k = 0; k < deg; ++k) {
          skip_uvarint(chunk_ptr, chunk_bytes, pos);
        }
        const uint64_t cand_rows = sub_rows + uint64_t(1);
        const uint64_t cand_encoded = static_cast<uint64_t>(pos - sub_byte_start);
        const uint64_t cand_chk =
            ((cand_rows + VarintGF2RowBlock::kCheckpointStride - uint64_t(1)) /
             VarintGF2RowBlock::kCheckpointStride) +
            uint64_t(1);
        const uint64_t cand_total = cand_encoded + cand_chk * sizeof(uint64_t);
        if (cand_total > max_slot_bytes) {
          if (sub_rows == uint64_t(0)) {
            throw std::runtime_error(
                "spmv_chunked OOC: single row exceeds VRAM staging slot budget");
          }
          pos = row_start;
          break;
        }
        sub_rows = cand_rows;
        ++r;
      }
      const size_t slot = sub_idx & size_t(1);
      staging_bufs[slot].assign(chunk_ptr + sub_byte_start, chunk_ptr + pos);
      VarintGF2RowBlock::spmv_encoded_buffer(staging_bufs[slot].data(), staging_bufs[slot].size(),
                                             ch.row_begin + sub_row_start, sub_rows, mat.num_cols(),
                                             x.data(), y_buf.data());
      ++sub_idx;
    }
    return;
  }

  if (route == RouteKind::ExternalStorageFallback) {
    const uint64_t usable_host = mem_budgets->usable_host_bytes();
    if (work_vec.total_bytes >= usable_host) {
      throw std::runtime_error("spmv_chunked External: working vectors exceed usable host RAM");
    }
    uint64_t max_chunk_ram = usable_host - work_vec.total_bytes;
    if (mem_budgets->external_chunk_limit_bytes > uint64_t(0)) {
      max_chunk_ram = std::min<uint64_t>(max_chunk_ram, mem_budgets->external_chunk_limit_bytes);
    }
    size_t pos = 0;
    uint64_t r = 0;
    while (r < chunk_rows) {
      const uint64_t sub_row_start = r;
      const size_t sub_byte_start = pos;
      uint64_t sub_rows = 0;
      uint64_t sub_nnz = 0;
      while (r < chunk_rows) {
        const size_t row_start = pos;
        const uint64_t deg = decode_uvarint(chunk_ptr, chunk_bytes, pos);
        for (uint64_t k = 0; k < deg; ++k) {
          skip_uvarint(chunk_ptr, chunk_bytes, pos);
        }
        const uint64_t cand_rows = sub_rows + uint64_t(1);
        const uint64_t cand_nnz = sub_nnz + deg;
        const uint64_t cand_ram = (cand_rows + uint64_t(1) + cand_nnz) * uint64_t(8) +
                                  GF2SparseMatrix::kHeaderBytes + GF2SparseMatrix::kTrailerBytes;
        if (cand_ram > max_chunk_ram) {
          if (sub_rows == uint64_t(0)) {
            throw std::runtime_error(
                "spmv_chunked External: single row CSR footprint exceeds host chunk limit");
          }
          pos = row_start;
          break;
        }
        sub_rows = cand_rows;
        sub_nnz = cand_nnz;
        ++r;
      }

      // Materialize, serialize + deserialize (verifying FNV-1a checksum), execute SpMV, and release.
      std::vector<uint64_t> offsets;
      offsets.reserve(static_cast<size_t>(sub_rows + uint64_t(1)));
      offsets.push_back(uint64_t(0));
      std::vector<uint64_t> cols;
      cols.reserve(static_cast<size_t>(sub_nnz));
      size_t dec_pos = sub_byte_start;
      for (uint64_t lr = 0; lr < sub_rows; ++lr) {
        const uint64_t deg = decode_uvarint(chunk_ptr, chunk_bytes, dec_pos);
        uint64_t prev = 0;
        for (uint64_t k = 0; k < deg; ++k) {
          const uint64_t delta = decode_uvarint(chunk_ptr, chunk_bytes, dec_pos);
          const uint64_t col = (k == uint64_t(0)) ? delta : (prev + uint64_t(1) + delta);
          cols.push_back(col);
          prev = col;
        }
        offsets.push_back(static_cast<uint64_t>(cols.size()));
      }
      GF2SparseMatrix sub_mat(sub_rows, mat.num_cols(), std::move(offsets), std::move(cols));
      std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
      sub_mat.serialize(ss);
      sub_mat.release();
      GF2SparseMatrix streamed = GF2SparseMatrix::deserialize(ss, sub_rows, sub_nnz);
      const auto& soffs = streamed.row_offsets();
      const auto& scols = streamed.col_indices();
      const uint64_t* x_ptr = x.data();
      uint64_t* y_ptr = y_buf.data();
      for (uint64_t lr = 0; lr < sub_rows; ++lr) {
        const uint64_t s = soffs[static_cast<size_t>(lr)];
        const uint64_t e = soffs[static_cast<size_t>(lr + uint64_t(1))];
        uint64_t acc = 0;
        for (uint64_t k = s; k < e; ++k) {
          acc ^= x_ptr[static_cast<size_t>(scols[static_cast<size_t>(k)])];
        }
        y_ptr[static_cast<size_t>(ch.row_begin + sub_row_start + lr)] = acc;
      }
      streamed.release();
      streamed.assert_released();
    }
    return;
  }

  throw std::logic_error("execute_single_dispatch_chunk reached unsupported route");
}

template <class OnChunk>
[[nodiscard]] inline SpMvChunkedReport spmv_chunked_impl(
    const BoundedGF2Matrix& mat, const BlockVector64& x, RouteKind route,
    const MemoryBudgets* mem_budgets, const SpMvDispatchBudget& dispatch_budget,
    BlockVector64& y_out, SpMvChunkedCheckpoint* checkpoint, uint32_t num_work_vectors,
    OnChunk&& on_chunk) {
  mat.validate();
  dispatch_budget.validate();
  if (x.length() != mat.num_cols()) {
    throw std::invalid_argument("spmv_chunked: x.length() != num_cols");
  }

  const std::vector<SpMvDispatchChunk> chunks = plan_spmv_dispatch_chunks(mat, dispatch_budget);
  const uint64_t total_chunks = static_cast<uint64_t>(chunks.size());

  SpMvChunkedCheckpoint local_ckpt;
  SpMvChunkedCheckpoint& ckpt = (checkpoint != nullptr) ? *checkpoint : local_ckpt;

  if (ckpt.next_chunk_index == uint64_t(0) && !ckpt.completed) {
    ckpt.total_chunks = total_chunks;
    ckpt.rows_completed = 0;
    ckpt.nnz_completed = 0;
    ckpt.cumulative_ms = 0.0;
    ckpt.partial_y = BlockVector64(mat.num_rows(), uint64_t(0));
  } else {
    if (ckpt.total_chunks != total_chunks) {
      throw std::invalid_argument("spmv_chunked: checkpoint total_chunks mismatch");
    }
    if (ckpt.next_chunk_index > total_chunks) {
      throw std::invalid_argument("spmv_chunked: checkpoint next_chunk_index out of range");
    }
    if (ckpt.partial_y.length() != mat.num_rows()) {
      throw std::invalid_argument("spmv_chunked: checkpoint partial_y length mismatch");
    }
  }

  SpMvChunkedReport rep;
  rep.route = route;
  rep.chunks_planned = total_chunks;

  if (total_chunks == uint64_t(0) || ckpt.next_chunk_index == total_chunks) {
    ckpt.completed = true;
    rep.rows_completed = ckpt.rows_completed;
    rep.nnz_completed = ckpt.nnz_completed;
    rep.total_ms = ckpt.cumulative_ms;
    rep.completed = true;
    y_out = ckpt.partial_y;
    return rep;
  }

  for (uint64_t ci = ckpt.next_chunk_index; ci < total_chunks; ++ci) {
    const auto& ch = chunks[static_cast<size_t>(ci)];
    const auto t0 = std::chrono::steady_clock::now();
    execute_single_dispatch_chunk(mat, ch, route, mem_budgets, num_work_vectors, x, ckpt.partial_y);
    const auto t1 = std::chrono::steady_clock::now();
    const double chunk_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (dispatch_budget.bounded && chunk_ms > dispatch_budget.observed_limit_ms) {
      rep.observed_limit_exceeded = true;
    }

    ckpt.next_chunk_index = ci + uint64_t(1);
    ckpt.rows_completed += ch.num_rows();
    ckpt.nnz_completed += ch.nnz;
    ckpt.cumulative_ms += chunk_ms;
    ckpt.completed = (ckpt.next_chunk_index == total_chunks);

    SpMvChunkTelemetry telem;
    telem.chunk_index = ch.chunk_index;
    telem.row_begin = ch.row_begin;
    telem.row_end = ch.row_end;
    telem.nnz = ch.nnz;
    telem.elapsed_ms = chunk_ms;
    rep.chunk_telemetry.push_back(telem);
    rep.chunks_executed += uint64_t(1);
    rep.total_ms += chunk_ms;
    if (chunk_ms > rep.max_chunk_ms) {
      rep.max_chunk_ms = chunk_ms;
    }

    const bool keep_going = on_chunk(telem, ckpt);
    if (!keep_going && !ckpt.completed) {
      rep.stopped_early = true;
      break;
    }
  }

  rep.rows_completed = ckpt.rows_completed;
  rep.nnz_completed = ckpt.nnz_completed;
  rep.completed = ckpt.completed;
  if (ckpt.completed) {
    y_out = ckpt.partial_y;
  }
  return rep;
}

}  // namespace bounded_detail

// Checkpointable WDDM-bounded SpMV over any of the 4 memory routes.
template <class OnChunk = AlwaysContinueSpMvChunk>
[[nodiscard]] inline SpMvChunkedReport spmv_chunked(
    const BoundedGF2Matrix& mat, const BlockVector64& x, const MemoryBudgets& mem_budgets,
    const SpMvDispatchBudget& dispatch_budget, BlockVector64& y_out,
    SpMvChunkedCheckpoint* checkpoint = nullptr, OnChunk on_chunk = AlwaysContinueSpMvChunk{},
    uint32_t num_work_vectors = 4u) {
  const MatrixGeometry geom = mat.geometry(64u, num_work_vectors);
  const SpMVRoutePlan plan = select_spmv_route(geom, mem_budgets);
  if (plan.route == RouteKind::Unsupported) {
    throw std::runtime_error("spmv_chunked rejected by planner: " + plan.diagnostic);
  }
  return bounded_detail::spmv_chunked_impl(mat, x, plan.route, &mem_budgets, dispatch_budget, y_out,
                                           checkpoint, num_work_vectors,
                                           std::forward<OnChunk>(on_chunk));
}

// Direct in-memory checkpointable WDDM-bounded SpMV convenience overload.
template <class OnChunk = AlwaysContinueSpMvChunk>
[[nodiscard]] inline SpMvChunkedReport spmv_chunked(
    const BoundedGF2Matrix& mat, const BlockVector64& x, const SpMvDispatchBudget& dispatch_budget,
    BlockVector64& y_out, SpMvChunkedCheckpoint* checkpoint = nullptr,
    OnChunk on_chunk = AlwaysContinueSpMvChunk{}) {
  return bounded_detail::spmv_chunked_impl(mat, x, RouteKind::CpuRamResident, nullptr,
                                           dispatch_budget, y_out, checkpoint, 4u,
                                           std::forward<OnChunk>(on_chunk));
}

// Single bounded Krylov / Mksol step: v_out = A * v_in over GF(2), chunked and checkpointable.
template <class OnChunk = AlwaysContinueSpMvChunk>
[[nodiscard]] inline SpMvChunkedReport krylov_step_bounded(
    const BoundedGF2Matrix& mat, const BlockVector64& v_in, const MemoryBudgets& mem_budgets,
    const SpMvDispatchBudget& dispatch_budget, BlockVector64& v_out,
    SpMvChunkedCheckpoint* checkpoint = nullptr, OnChunk on_chunk = AlwaysContinueSpMvChunk{},
    uint32_t num_work_vectors = 4u) {
  return spmv_chunked(mat, v_in, mem_budgets, dispatch_budget, v_out, checkpoint,
                      std::forward<OnChunk>(on_chunk), num_work_vectors);
}

template <class OnChunk = AlwaysContinueSpMvChunk>
[[nodiscard]] inline SpMvChunkedReport krylov_step_bounded(
    const BoundedGF2Matrix& mat, const BlockVector64& v_in,
    const SpMvDispatchBudget& dispatch_budget, BlockVector64& v_out,
    SpMvChunkedCheckpoint* checkpoint = nullptr, OnChunk on_chunk = AlwaysContinueSpMvChunk{}) {
  return spmv_chunked(mat, v_in, dispatch_budget, v_out, checkpoint,
                      std::forward<OnChunk>(on_chunk));
}

// Multi-step checkpointable Krylov sequence progression: computes v_out = A^num_steps * v_init
// over GF(2) with clean pause/resume at any SpMV chunk boundary within any Krylov step.
template <class OnChunk = AlwaysContinueSpMvChunk>
[[nodiscard]] inline SpMvChunkedReport krylov_advance_bounded(
    const BoundedGF2Matrix& mat, const BlockVector64& v_init, uint64_t num_steps,
    const MemoryBudgets& mem_budgets, const SpMvDispatchBudget& dispatch_budget,
    BlockVector64& v_out, KrylovCheckpoint* checkpoint = nullptr,
    OnChunk on_chunk = AlwaysContinueSpMvChunk{}, uint32_t num_work_vectors = 4u) {
  mat.validate();
  dispatch_budget.validate();
  if (mat.num_rows() != mat.num_cols()) {
    throw std::invalid_argument("krylov_advance_bounded requires a square matrix (nrows == ncols)");
  }
  if (v_init.length() != mat.num_cols()) {
    throw std::invalid_argument("krylov_advance_bounded: v_init.length() != num_cols");
  }

  KrylovCheckpoint local_ckpt;
  KrylovCheckpoint& ckpt = (checkpoint != nullptr) ? *checkpoint : local_ckpt;

  const bool fresh = (ckpt.step_index == uint64_t(0) && ckpt.spmv_ckpt.next_chunk_index == uint64_t(0) &&
                      !ckpt.completed && ckpt.current_v.empty());
  if (fresh) {
    ckpt.step_index = 0;
    ckpt.total_steps = num_steps;
    ckpt.completed = (num_steps == uint64_t(0));
    ckpt.current_v = v_init;
    ckpt.spmv_ckpt = SpMvChunkedCheckpoint{};
  } else {
    if (ckpt.total_steps != num_steps) {
      throw std::invalid_argument("krylov_advance_bounded: checkpoint total_steps mismatch");
    }
    if (ckpt.step_index > num_steps) {
      throw std::invalid_argument("krylov_advance_bounded: checkpoint step_index out of range");
    }
    if (ckpt.current_v.length() != mat.num_cols()) {
      throw std::invalid_argument("krylov_advance_bounded: checkpoint current_v length mismatch");
    }
  }

  SpMvChunkedReport aggregate;
  if (ckpt.completed || ckpt.step_index == num_steps) {
    ckpt.completed = true;
    aggregate.completed = true;
    v_out = ckpt.current_v;
    return aggregate;
  }

  while (ckpt.step_index < num_steps) {
    BlockVector64 step_y;
    bool pause_requested = false;
    auto wrapped_on_chunk = [&](const SpMvChunkTelemetry& telem,
                                const SpMvChunkedCheckpoint& sckpt) {
      const bool cont = on_chunk(telem, sckpt);
      if (!cont) pause_requested = true;
      return cont;
    };
    const SpMvChunkedReport step_rep = krylov_step_bounded(
        mat, ckpt.current_v, mem_budgets, dispatch_budget, step_y, &ckpt.spmv_ckpt,
        wrapped_on_chunk, num_work_vectors);
    aggregate.route = step_rep.route;
    aggregate.chunks_planned = step_rep.chunks_planned;
    aggregate.chunks_executed += step_rep.chunks_executed;
    for (const auto& t : step_rep.chunk_telemetry) {
      aggregate.rows_completed += (t.row_end - t.row_begin);
      aggregate.nnz_completed += t.nnz;
    }
    aggregate.total_ms += step_rep.total_ms;
    if (step_rep.max_chunk_ms > aggregate.max_chunk_ms) {
      aggregate.max_chunk_ms = step_rep.max_chunk_ms;
    }
    aggregate.observed_limit_exceeded =
        aggregate.observed_limit_exceeded || step_rep.observed_limit_exceeded;
    aggregate.chunk_telemetry.insert(aggregate.chunk_telemetry.end(),
                                     step_rep.chunk_telemetry.begin(),
                                     step_rep.chunk_telemetry.end());

    if (!step_rep.completed) {
      aggregate.stopped_early = true;
      aggregate.completed = false;
      return aggregate;
    }

    ckpt.current_v = std::move(step_y);
    ckpt.spmv_ckpt = SpMvChunkedCheckpoint{};
    ckpt.step_index += uint64_t(1);
    if (pause_requested && ckpt.step_index < num_steps) {
      aggregate.stopped_early = true;
      aggregate.completed = false;
      return aggregate;
    }
  }

  ckpt.completed = true;
  aggregate.completed = true;
  v_out = ckpt.current_v;
  return aggregate;
}

// ============================================================================
// Bounded-Memory Factor-Base Partitioner (Prime/Modulus Band Slicing)
// ============================================================================

struct FactorBasePartition {
  uint32_t partition_id = 0u;
  size_t begin_index = 0;
  size_t end_index = 0;
  V min_prime = 0u;
  V max_prime = 0u;
  V min_mod = 0u;
  V max_mod = 0u;
  uint64_t byte_size = 0ULL;
  std::vector<FBRoot> roots;
};

struct FactorBasePlan {
  bool in_core_resident = true;
  uint64_t vram_fb_budget_bytes = 0ULL;
  uint64_t bytes_per_entry = sizeof(FBRoot);
  uint64_t total_entries = 0ULL;
  uint64_t total_bytes = 0ULL;
  uint64_t peak_vram_bytes = 0ULL;
  uint64_t reuse_count = 1ULL;
  uint64_t initial_upload_bytes = 0ULL;
  uint64_t transfer_bytes_per_pass = 0ULL;
  uint64_t transfer_bytes_per_tile = 0ULL;
  std::vector<FactorBasePartition> partitions;
};

class FactorBasePartitioner {
 public:
  // Partition a prime/modulus-sorted FBRoot table into disjoint contiguous VRAM-bounded bands.
  // Rejects budgets smaller than one entry (no silent truncation).
  [[nodiscard]] static FactorBasePlan partition(const std::vector<FBRoot>& sorted_fb,
                                                uint64_t vram_fb_budget_bytes,
                                                uint64_t tile_reuse_batch = 1ULL,
                                                uint64_t bytes_per_entry = sizeof(FBRoot)) {
    if (bytes_per_entry < sizeof(FBRoot)) {
      throw std::invalid_argument("FactorBasePartitioner bytes_per_entry < sizeof(FBRoot)");
    }
    if (vram_fb_budget_bytes < bytes_per_entry) {
      std::ostringstream oss;
      oss << "FactorBasePartitioner VRAM budget (" << vram_fb_budget_bytes
          << " B) is smaller than a single FBRoot entry (" << bytes_per_entry
          << " B); refusing silent truncation";
      throw std::invalid_argument(oss.str());
    }
    if (tile_reuse_batch == 0ULL) {
      throw std::invalid_argument("FactorBasePartitioner tile_reuse_batch must be >= 1");
    }

    // Verify input is sorted by (p, mod) so prime/modulus bands are contiguous.
    for (size_t i = 1; i < sorted_fb.size(); ++i) {
      const FBRoot& a = sorted_fb[i - 1];
      const FBRoot& b = sorted_fb[i];
      if (a.p > b.p || (a.p == b.p && a.mod > b.mod)) {
        throw std::invalid_argument(
            "FactorBasePartitioner requires input FBRoot array sorted by (p, mod)");
      }
    }

    FactorBasePlan plan;
    plan.vram_fb_budget_bytes = vram_fb_budget_bytes;
    plan.bytes_per_entry = bytes_per_entry;
    plan.total_entries = static_cast<uint64_t>(sorted_fb.size());
    plan.total_bytes = bounded_detail::checked_mul_u64_or_throw(
        plan.total_entries, bytes_per_entry, "FactorBasePartitioner total_bytes overflow");

    if (sorted_fb.empty()) {
      plan.in_core_resident = true;
      plan.peak_vram_bytes = 0ULL;
      plan.reuse_count = tile_reuse_batch;
      plan.initial_upload_bytes = 0ULL;
      plan.transfer_bytes_per_pass = 0ULL;
      plan.transfer_bytes_per_tile = 0ULL;
      return plan;
    }

    const uint64_t max_entries_u64 = vram_fb_budget_bytes / bytes_per_entry;
    const size_t max_entries = static_cast<size_t>(
        std::min<uint64_t>(max_entries_u64, static_cast<uint64_t>(sorted_fb.size())));

    // Case 1: Entire factor base fits in VRAM -> 1 resident partition, zero per-tile re-upload.
    if (sorted_fb.size() <= max_entries) {
      FactorBasePartition part;
      part.partition_id = 0u;
      part.begin_index = 0;
      part.end_index = sorted_fb.size();
      part.min_prime = sorted_fb.front().p;
      part.max_prime = sorted_fb.back().p;
      part.min_mod = sorted_fb.front().mod;
      part.max_mod = sorted_fb.back().mod;
      part.byte_size = plan.total_bytes;
      part.roots = sorted_fb;

      plan.in_core_resident = true;
      plan.peak_vram_bytes = part.byte_size;
      plan.reuse_count = tile_reuse_batch;
      plan.initial_upload_bytes = plan.total_bytes;
      plan.transfer_bytes_per_pass = plan.total_bytes;
      plan.transfer_bytes_per_tile = 0ULL;  // Resident in VRAM: zero re-upload across tiles.
      plan.partitions.push_back(std::move(part));
      return plan;
    }

    // Case 2: Exceeds VRAM budget -> partition into disjoint contiguous prime/modulus bands.
    plan.in_core_resident = false;
    size_t pos = 0;
    uint32_t pid = 0u;
    while (pos < sorted_fb.size()) {
      size_t end = std::min(sorted_fb.size(), pos + max_entries);
      // Prefer keeping identical primes together in the same band when possible without making
      // an empty partition.
      if (end < sorted_fb.size() && sorted_fb[end - 1].p == sorted_fb[end].p) {
        size_t backed = end;
        const V split_p = sorted_fb[end].p;
        while (backed > pos && sorted_fb[backed - 1].p == split_p) {
          --backed;
        }
        if (backed > pos) {
          end = backed;
        }
      }

      FactorBasePartition part;
      part.partition_id = pid++;
      part.begin_index = pos;
      part.end_index = end;
      part.min_prime = sorted_fb[pos].p;
      part.max_prime = sorted_fb[end - 1].p;
      part.min_mod = sorted_fb[pos].mod;
      part.max_mod = sorted_fb[end - 1].mod;
      part.byte_size = static_cast<uint64_t>(end - pos) * bytes_per_entry;
      part.roots.assign(sorted_fb.begin() + static_cast<std::ptrdiff_t>(pos),
                        sorted_fb.begin() + static_cast<std::ptrdiff_t>(end));

      if (part.byte_size > plan.peak_vram_bytes) {
        plan.peak_vram_bytes = part.byte_size;
      }
      plan.partitions.push_back(std::move(part));
      pos = end;
    }

    plan.reuse_count = tile_reuse_batch;
    plan.initial_upload_bytes = plan.partitions.front().byte_size;
    plan.transfer_bytes_per_pass = plan.total_bytes;
    // Each uploaded partition is reused across `tile_reuse_batch` tiles before eviction.
    plan.transfer_bytes_per_tile =
        (plan.total_bytes + tile_reuse_batch - 1ULL) / tile_reuse_batch;
    return plan;
  }

  // Verify exact completeness (0 missing) and disjointness (0 duplicated) of partitioned FBRoots,
  // plus strict per-partition VRAM budget adherence.
  [[nodiscard]] static bool verify_fb_partition_complete(
      const std::vector<FBRoot>& orig, const std::vector<FactorBasePartition>& partitions,
      uint64_t vram_fb_budget_bytes = std::numeric_limits<uint64_t>::max()) noexcept {
    if (orig.empty()) {
      return partitions.empty();
    }
    if (partitions.empty()) {
      return false;
    }
    size_t cursor = 0;
    for (size_t pi = 0; pi < partitions.size(); ++pi) {
      const auto& part = partitions[pi];
      if (part.roots.empty()) return false;
      if (part.begin_index != cursor) return false;
      if (part.end_index != part.begin_index + part.roots.size()) return false;
      if (part.end_index > orig.size()) return false;
      if (part.byte_size < static_cast<uint64_t>(part.roots.size()) * sizeof(FBRoot)) return false;
      if (part.byte_size > vram_fb_budget_bytes) return false;
      for (size_t i = 0; i < part.roots.size(); ++i) {
        const FBRoot& a = orig[cursor + i];
        const FBRoot& b = part.roots[i];
        if (a.p != b.p || a.mod != b.mod || a.r != b.r || a.projective != b.projective) {
          return false;
        }
      }
      cursor = part.end_index;
    }
    return cursor == orig.size();
  }
};

// Free-function alias for direct call ergonomics.
[[nodiscard]] inline bool verify_fb_partition_complete(
    const std::vector<FBRoot>& orig, const std::vector<FactorBasePartition>& partitions,
    uint64_t vram_fb_budget_bytes = std::numeric_limits<uint64_t>::max()) noexcept {
  return FactorBasePartitioner::verify_fb_partition_complete(orig, partitions,
                                                             vram_fb_budget_bytes);
}

}  // namespace gnfs
