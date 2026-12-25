#include "src/bounded_matrix.hpp"

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gnfs;

namespace {

#define REQUIRE(cond)                                                                             \
  do {                                                                                            \
    if (!(cond)) {                                                                                \
      std::cerr << "bounded_matrix_unit FAILED at " << __FILE__ << ":" << __LINE__ << ": "        \
                << #cond << "\n";                                                                 \
      std::abort();                                                                               \
    }                                                                                             \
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

constexpr uint64_t kKiB = 1024ULL;
constexpr uint64_t kMiB = 1024ULL * 1024ULL;
constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
constexpr uint64_t kTiB = 1024ULL * kGiB;

// Deterministic PRNG helper reusing SplitMix64 from stage_contracts.hpp.
struct DeterministicRng {
  uint64_t state;
  explicit DeterministicRng(uint64_t seed) : state(seed) {}
  uint64_t next() noexcept {
    state += 0x9e3779b97f4a7c15ULL;
    return detail::splitmix64(state);
  }
};

// Build a nontrivial sparse + dense GF(2) matrix with an embedded nonzero kernel vector `kernel_v`
// satisfying A * kernel_v == 0 over GF(2).
GF2SparseMatrix build_gnfs_like_matrix(uint64_t nrows, uint64_t ncols, uint64_t dense_rows,
                                       uint64_t dense_cols, uint64_t sparse_deg, uint64_t seed,
                                       BitPackedVector& kernel_v) {
  DeterministicRng rng(seed);
  kernel_v = BitPackedVector(ncols);
  uint64_t anchor_col = ncols - 1ULL;
  for (uint64_t c = 0ULL; c < ncols; ++c) {
    if ((rng.next() & 1ULL) != 0ULL) {
      kernel_v.set(c, true);
    }
  }
  // Guarantee anchor_col is in kernel_v's support so toggling anchor_col flips row parity cleanly.
  kernel_v.set(anchor_col, true);
  REQUIRE(!kernel_v.is_zero());

  std::vector<uint64_t> row_offsets;
  row_offsets.reserve(static_cast<size_t>(nrows + 1ULL));
  row_offsets.push_back(0ULL);
  std::vector<uint64_t> col_indices;
  col_indices.reserve(static_cast<size_t>(nrows * (sparse_deg + 2ULL)));

  std::vector<uint64_t> row_buf;
  row_buf.reserve(static_cast<size_t>(std::max(dense_cols, sparse_deg) + 8ULL));

  for (uint64_t r = 0ULL; r < nrows; ++r) {
    row_buf.clear();
    if (r < dense_rows) {
      // Structured dense-block row (mimicking GNFS small-prime / character dense rows).
      const uint64_t limit = std::min<uint64_t>(dense_cols, ncols - 1);
      for (uint64_t c = 0ULL; c < limit; ++c) {
        if ((rng.next() & 1ULL) != 0ULL) {
          row_buf.push_back(c);
        }
      }
      // Also sprinkle a few sparse entries across the rest of the row.
      for (uint64_t k = 0ULL; k < 8ULL; ++k) {
        const uint64_t c = rng.next() % (ncols - 1ULL);
        row_buf.push_back(c);
      }
    } else if (r == nrows - 1ULL) {
      // Keep one intentionally empty row to exercise 0-degree edge case.
    } else {
      // Sparse row with power-law-ish bias toward lower columns (realistic GNFS distribution).
      const uint64_t deg = (sparse_deg > 2ULL) ? (sparse_deg / 2ULL + (rng.next() % sparse_deg)) : sparse_deg;
      for (uint64_t k = 0ULL; k < deg; ++k) {
        uint64_t c = 0ULL;
        if ((k & 3u) == 0u && dense_cols > 0ULL) {
          c = rng.next() % std::min<uint64_t>(dense_cols, ncols - 1);
        } else {
          c = rng.next() % (ncols - 1ULL);
        }
        row_buf.push_back(c);
      }
    }

    // Deduplicate mod 2 (sort + unique).
    std::sort(row_buf.begin(), row_buf.end());
    row_buf.erase(std::unique(row_buf.begin(), row_buf.end()), row_buf.end());

    // Compute parity with kernel_v; if odd, insert anchor_col (which is strictly > all other cols).
    bool parity = false;
    for (uint64_t c : row_buf) {
      if (kernel_v.get(c)) parity = !parity;
    }
    if (parity) {
      row_buf.push_back(anchor_col);
    }

    col_indices.insert(col_indices.end(), row_buf.begin(), row_buf.end());
    row_offsets.push_back(static_cast<uint64_t>(col_indices.size()));
  }

  return GF2SparseMatrix(nrows, ncols, std::move(row_offsets), std::move(col_indices));
}

void test_compression_and_64bit_lossless_roundtrip() {
  std::cout << "[test] compression and 64-bit lossless roundtrip...\n";
  BitPackedVector kv;
  GF2SparseMatrix sparse = build_gnfs_like_matrix(512ULL, 512ULL, 16ULL, 128ULL, 20ULL, 12345ULL, kv);
  REQUIRE(sparse.is_kernel_vector(kv));

  CompactGF2Matrix compact = CompactGF2Matrix::from_sparse(sparse, 64u);
  REQUIRE(compact.num_rows() == sparse.num_rows());
  REQUIRE(compact.num_cols() == sparse.num_cols());
  REQUIRE(compact.nnz() == sparse.nnz());
  REQUIRE(compact.csr64_bytes() == (sparse.num_rows() + 1ULL + sparse.nnz()) * 8ULL);
  REQUIRE(compact.compressed_bytes() < compact.csr64_bytes());
  REQUIRE(compact.compression_ratio() > 2.5);
  REQUIRE(compact.space_savings_pct() > 60.0);

  // Full lossless roundtrip.
  GF2SparseMatrix decoded = compact.to_sparse();
  REQUIRE(decoded == sparse);

  // Random-access decode across checkpoint boundaries (stride = 64).
  std::vector<uint64_t> row_cols;
  for (uint64_t r : {0ULL, 1ULL, 63ULL, 64ULL, 65ULL, 127ULL, 128ULL, 510ULL, 511ULL}) {
    compact.decode_row(r, row_cols);
    const uint64_t s = sparse.row_offsets()[static_cast<size_t>(r)];
    const uint64_t e = sparse.row_offsets()[static_cast<size_t>(r + 1ULL)];
    REQUIRE(row_cols.size() == static_cast<size_t>(e - s));
    for (size_t i = 0; i < row_cols.size(); ++i) {
      REQUIRE(row_cols[i] == sparse.col_indices()[static_cast<size_t>(s + i)]);
    }
  }

  // 64-bit column indices strictly > 2^32: lossless encode/decode, and 32-bit mode rejects overflow.
  const uint64_t big_cols = (1ULL << 42) + 9999ULL;
  const std::vector<std::vector<uint64_t>> big_rows = {
      {0ULL, 1ULL, 0xFFFFFFFFULL, 0x100000000ULL, (1ULL << 32) + 7ULL, (1ULL << 40) + 12345ULL,
       big_cols - 1ULL},
      {},
      {42ULL, (1ULL << 35) + 3ULL, (1ULL << 42) + 9998ULL},
  };
  GF2SparseMatrix big_sparse = GF2SparseMatrix::from_rows(big_cols, big_rows);
  CompactGF2Matrix big_compact = CompactGF2Matrix::from_sparse(big_sparse, 64u);
  REQUIRE(big_compact.to_sparse() == big_sparse);
  big_compact.decode_row(0ULL, row_cols);
  REQUIRE(row_cols == big_rows[0]);
  big_compact.decode_row(2ULL, row_cols);
  REQUIRE(row_cols == big_rows[2]);

  // Refusing silent truncation when index width is 32 bits.
  expect_throw<std::overflow_error>([&] { (void)CompactGF2Matrix::from_sparse(big_sparse, 32u); });
  expect_throw<std::invalid_argument>([&] { (void)CompactGF2Matrix::from_sparse(sparse, 0u); });
  expect_throw<std::invalid_argument>([&] { (void)CompactGF2Matrix::from_sparse(sparse, 65u); });

  // Out-of-range column index rejected immediately.
  expect_throw<std::out_of_range>(
      [&] { (void)CompactGF2Matrix::from_rows(100ULL, {{0ULL, 100ULL}}, 64u); });
  // Unsorted / duplicate row rejected immediately when reduce_mod2 == false.
  expect_throw<std::invalid_argument>(
      [&] { (void)CompactGF2Matrix::from_rows(100ULL, {{10ULL, 10ULL}}, 64u, false); });
}

void test_four_route_bit_identical_spmv_and_kernel() {
  std::cout << "[test] 4-route bit-identical GF(2) SpMV parity + kernel check...\n";
  constexpr uint64_t kDim = 4096ULL;
  BitPackedVector kernel_v;
  GF2SparseMatrix sparse =
      build_gnfs_like_matrix(kDim, kDim, 32ULL, 512ULL, 24ULL, 0xCAFEBABEULL, kernel_v);
  REQUIRE(sparse.nnz() > 80000ULL);
  REQUIRE(sparse.is_kernel_vector(kernel_v));

  CompactGF2Matrix compact = CompactGF2Matrix::from_sparse(sparse, 64u);
  REQUIRE(compact.compressed_bytes() < compact.csr64_bytes());

  // Build BlockVector64 with known kernel vector in lane 0 and lane 63, pseudo-random in lanes 1..62.
  DeterministicRng rng(0xDEADBEEFULL);
  BlockVector64 x(kDim, 0ULL);
  for (size_t i = 0; i < x.size(); ++i) {
    x[i] = rng.next();
  }
  x.set_lane(0u, kernel_v);
  x.set_lane(63u, kernel_v);

  // Compute exact GF2SparseMatrix::matvec_gf2 references for multiple lanes.
  const std::array<unsigned, 5> check_lanes = {0u, 1u, 17u, 42u, 63u};
  std::array<BitPackedVector, 5> lane_refs;
  for (size_t i = 0; i < check_lanes.size(); ++i) {
    lane_refs[i] = sparse.matvec_gf2(x.extract_lane(check_lanes[i]));
  }
  REQUIRE(lane_refs[0].is_zero());
  REQUIRE(lane_refs[4].is_zero());
  REQUIRE(!lane_refs[1].is_zero());

  // Route 1: InCoreCompressed
  MemoryBudgets b_incore;
  b_incore.vram_budget_bytes = 16ULL * kMiB;
  b_incore.host_ram_budget_bytes = 64ULL * kMiB;
  b_incore.disk_budget_bytes = 64ULL * kMiB;
  BlockVector64 y_incore;
  const SpmvExecutionReport r_incore = execute_spmv(compact, x, b_incore, y_incore);
  REQUIRE(r_incore.route == RouteKind::InCoreCompressed);
  REQUIRE(r_incore.verified_within_budget);
  REQUIRE(r_incore.transfer_bytes_per_iter == 0ULL);
  REQUIRE(r_incore.chunks_processed == 1ULL);

  // Route 2: OutOfCoreDoubleBuffered (tight VRAM forcing multiple chunks, PCIe faster than CPU)
  MemoryBudgets b_ooc;
  b_ooc.vram_budget_bytes = 256ULL * kKiB;  // work_vec = 4 * 4096 * 8 = 128 KiB; ~115 KiB for 2 slots
  b_ooc.host_ram_budget_bytes = 64ULL * kMiB;
  b_ooc.disk_budget_bytes = 64ULL * kMiB;
  b_ooc.pcie_bandwidth_gbps = 50.0;
  b_ooc.cpu_bandwidth_gbps = 20.0;
  BlockVector64 y_ooc;
  const SpmvExecutionReport r_ooc = execute_spmv(compact, x, b_ooc, y_ooc);
  REQUIRE(r_ooc.route == RouteKind::OutOfCoreDoubleBuffered);
  REQUIRE(r_ooc.verified_within_budget);
  REQUIRE(r_ooc.peak_vram_bytes <= b_ooc.vram_budget_bytes);
  REQUIRE(r_ooc.chunks_processed >= 3ULL);
  REQUIRE(r_ooc.transfer_bytes_per_iter > compact.compressed_bytes());

  // Route 3a: CpuRamResident (single-thread)
  MemoryBudgets b_cpu1 = b_ooc;
  b_cpu1.pcie_bandwidth_gbps = 20.0;
  b_cpu1.cpu_bandwidth_gbps = 80.0;
  b_cpu1.cpu_threads = 1u;
  BlockVector64 y_cpu1;
  const SpmvExecutionReport r_cpu1 = execute_spmv(compact, x, b_cpu1, y_cpu1);
  REQUIRE(r_cpu1.route == RouteKind::CpuRamResident);
  REQUIRE(r_cpu1.verified_within_budget);
  REQUIRE(r_cpu1.peak_vram_bytes == 0ULL);
  REQUIRE(r_cpu1.transfer_bytes_per_iter == 0ULL);

  // Route 3b: CpuRamResident (4-thread deterministic)
  MemoryBudgets b_cpu4 = b_cpu1;
  b_cpu4.cpu_threads = 4u;
  BlockVector64 y_cpu4;
  const SpmvExecutionReport r_cpu4 = execute_spmv(compact, x, b_cpu4, y_cpu4);
  REQUIRE(r_cpu4.route == RouteKind::CpuRamResident);
  REQUIRE(r_cpu4.verified_within_budget);

  // Route 4: ExternalStorageFallback (host RAM < compressed_bytes + work_vec, forces chunked disk)
  MemoryBudgets b_ext;
  b_ext.vram_budget_bytes = 192ULL * kKiB;
  b_ext.host_ram_budget_bytes = 192ULL * kKiB;  // work_vec = 128 KiB -> ~54 KiB chunk RAM < compressed_bytes
  b_ext.disk_budget_bytes = 64ULL * kMiB;
  BlockVector64 y_ext;
  const SpmvExecutionReport r_ext = execute_spmv(compact, x, b_ext, y_ext);
  REQUIRE(r_ext.route == RouteKind::ExternalStorageFallback);
  REQUIRE(r_ext.verified_within_budget);
  REQUIRE(r_ext.peak_vram_bytes == 0ULL);
  REQUIRE(r_ext.peak_host_bytes <= b_ext.host_ram_budget_bytes);
  REQUIRE(r_ext.chunks_processed >= 4ULL);
  REQUIRE(r_ext.disk_bytes_read > sparse.nnz() * 8ULL);

  // Bit-identical parity across ALL 4 routes (5 executions)!
  REQUIRE(y_incore == y_ooc);
  REQUIRE(y_incore == y_cpu1);
  REQUIRE(y_incore == y_cpu4);
  REQUIRE(y_incore == y_ext);

  // Verify kernel lanes == 0 and exact parity against GF2SparseMatrix::matvec_gf2 on all checked lanes.
  REQUIRE(y_incore.lane_is_zero(0u));
  REQUIRE(y_incore.lane_is_zero(63u));
  for (size_t i = 0; i < check_lanes.size(); ++i) {
    REQUIRE(y_incore.extract_lane(check_lanes[i]) == lane_refs[i]);
  }

  // Verify BitPackedVector convenience overload matches GF2SparseMatrix::matvec_gf2.
  BitPackedVector y_bp;
  const SpmvExecutionReport r_bp = execute_spmv(compact, x.extract_lane(17u), b_incore, y_bp);
  REQUIRE(r_bp.route == RouteKind::InCoreCompressed);
  REQUIRE(y_bp == lane_refs[2]);
}

void test_24gib_and_96gib_capacity_planning() {
  std::cout << "[test] 24 GiB and 96 GiB capacity planning + #42 diagnostics...\n";

  // 1) Medium M2 geometry: 5M x 5M, nnz = 500M, compressed ~2.5 GiB -> fits InCoreCompressed on 24 & 96 GiB.
  MatrixGeometry g_med;
  g_med.nrows = 5000000ULL;
  g_med.ncols = 5000000ULL;
  g_med.nnz = 500000000ULL;
  g_med.compressed_bytes = 2560ULL * kMiB;  // 2.5 GiB
  g_med.block_width = 64u;
  g_med.num_work_vectors = 6u;

  MemoryBudgets b24;
  b24.vram_budget_bytes = 24ULL * kGiB;
  b24.host_ram_budget_bytes = 64ULL * kGiB;
  b24.disk_budget_bytes = 1ULL * kTiB;
  b24.pcie_bandwidth_gbps = 24.0;
  b24.cpu_bandwidth_gbps = 80.0;
  b24.gpu_bandwidth_gbps = 900.0;

  MemoryBudgets b96 = b24;
  b96.vram_budget_bytes = 96ULL * kGiB;

  const SpMVRoutePlan p_med_24 = select_spmv_route(g_med, b24);
  const SpMVRoutePlan p_med_96 = select_spmv_route(g_med, b96);
  REQUIRE(p_med_24.route == RouteKind::InCoreCompressed);
  REQUIRE(p_med_96.route == RouteKind::InCoreCompressed);
  REQUIRE(!p_med_24.multi_gpu_allowed);
  REQUIRE(!p_med_96.multi_gpu_allowed);
  REQUIRE(!p_med_24.work_vectors_exceed_vram);
  REQUIRE(p_med_24.msieve_diag.msieve_compatible);

  // 2) Large M2+ geometry: 30M x 30M, nnz = 4.5B, compressed = 22 GiB, 8 work vectors (~1.79 GiB).
  //    Exceeds 24 GiB usable VRAM (22.8 GiB), fits in 96 GiB VRAM!
  MatrixGeometry g_large;
  g_large.nrows = 30000000ULL;
  g_large.ncols = 30000000ULL;
  g_large.nnz = 4500000000ULL;
  g_large.compressed_bytes = 22ULL * kGiB;
  g_large.block_width = 64u;
  g_large.num_work_vectors = 8u;

  // 2a) PCIe 24 GB/s < CPU 80 GB/s -> CpuRamResident on 24 GiB.
  const SpMVRoutePlan p_large_24_cpu = select_spmv_route(g_large, b24);
  REQUIRE(p_large_24_cpu.route == RouteKind::CpuRamResident);
  REQUIRE(!p_large_24_cpu.incore_feasible);
  REQUIRE(p_large_24_cpu.ooc_feasible);
  REQUIRE(p_large_24_cpu.cpu_feasible);
  REQUIRE(p_large_24_cpu.cpu_lower_bound_ms < p_large_24_cpu.pcie_lower_bound_ms);
  REQUIRE(!p_large_24_cpu.multi_gpu_allowed);

  // 2b) PCIe 56 GB/s > CPU 32 GB/s -> OutOfCoreDoubleBuffered on 24 GiB.
  MemoryBudgets b24_fast_pcie = b24;
  b24_fast_pcie.pcie_bandwidth_gbps = 56.0;
  b24_fast_pcie.cpu_bandwidth_gbps = 32.0;
  const SpMVRoutePlan p_large_24_ooc = select_spmv_route(g_large, b24_fast_pcie);
  REQUIRE(p_large_24_ooc.route == RouteKind::OutOfCoreDoubleBuffered);
  REQUIRE(p_large_24_ooc.pcie_lower_bound_ms < p_large_24_ooc.cpu_lower_bound_ms);
  REQUIRE(p_large_24_ooc.estimated_ooc_chunks >= 2ULL);

  // 2c) Explicit benchmark override: force OutOfCoreDoubleBuffered even when CPU is faster.
  MemoryBudgets b24_forced = b24;
  b24_forced.force_route = RouteKind::OutOfCoreDoubleBuffered;
  const SpMVRoutePlan p_large_forced = select_spmv_route(g_large, b24_forced);
  REQUIRE(p_large_forced.route == RouteKind::OutOfCoreDoubleBuffered);
  REQUIRE(p_large_forced.was_forced);

  // 2d) On 96 GiB VRAM, exact same 30M x 30M matrix fits InCoreCompressed!
  const SpMVRoutePlan p_large_96 = select_spmv_route(g_large, b96);
  REQUIRE(p_large_96.route == RouteKind::InCoreCompressed);
  REQUIRE(p_large_96.incore_feasible);

  // 3) Matrix exceeding Host RAM (90 GiB compressed on 64 GiB host) -> ExternalStorageFallback.
  MatrixGeometry g_huge;
  g_huge.nrows = 100000000ULL;
  g_huge.ncols = 100000000ULL;
  g_huge.nnz = 25000000000ULL;
  g_huge.compressed_bytes = 90ULL * kGiB;
  g_huge.block_width = 64u;
  g_huge.num_work_vectors = 4u;  // 3.2 GB work vectors -> fits in 64 GiB host RAM.

  const SpMVRoutePlan p_huge_ext = select_spmv_route(g_huge, b24);
  REQUIRE(p_huge_ext.route == RouteKind::ExternalStorageFallback);
  REQUIRE(!p_huge_ext.incore_feasible);
  REQUIRE(!p_huge_ext.ooc_feasible);
  REQUIRE(!p_huge_ext.cpu_feasible);
  REQUIRE(p_huge_ext.external_feasible);
  REQUIRE(!p_huge_ext.multi_gpu_allowed);

  // Insufficient disk budget -> early Unsupported diagnostic.
  MemoryBudgets b24_small_disk = b24;
  b24_small_disk.disk_budget_bytes = 50ULL * kGiB;
  const SpMVRoutePlan p_huge_nodisk = select_spmv_route(g_huge, b24_small_disk);
  REQUIRE(p_huge_nodisk.route == RouteKind::Unsupported);
  REQUIRE(p_huge_nodisk.diagnostic_code == RouteDiagnosticCode::DiskBudgetInsufficient);

  // 4) Working vectors alone exceed 24 GiB VRAM (400M x 400M, W=64, 8 vectors = 25.6 GB > 22.8 GiB).
  MatrixGeometry g_vec_vram;
  g_vec_vram.nrows = 400000000ULL;
  g_vec_vram.ncols = 400000000ULL;
  g_vec_vram.nnz = 40000000000ULL;
  g_vec_vram.compressed_bytes = 120ULL * kGiB;
  g_vec_vram.block_width = 64u;
  g_vec_vram.num_work_vectors = 8u;

  MemoryBudgets b24_big_host = b24;
  b24_big_host.host_ram_budget_bytes = 256ULL * kGiB;
  const SpMVRoutePlan p_vec_vram = select_spmv_route(g_vec_vram, b24_big_host);
  REQUIRE(p_vec_vram.work_vectors_exceed_vram);
  REQUIRE(!p_vec_vram.work_vectors_exceed_host_ram);
  REQUIRE(!p_vec_vram.incore_feasible);
  REQUIRE(!p_vec_vram.ooc_feasible);
  REQUIRE(p_vec_vram.route == RouteKind::CpuRamResident);
  REQUIRE(!p_vec_vram.multi_gpu_allowed);

  // Forcing GPU out-of-core when working vectors exceed VRAM must fail loudly.
  MemoryBudgets b24_bad_force = b24_big_host;
  b24_bad_force.force_route = RouteKind::OutOfCoreDoubleBuffered;
  const SpMVRoutePlan p_bad_force = select_spmv_route(g_vec_vram, b24_bad_force);
  REQUIRE(p_bad_force.route == RouteKind::Unsupported);
  REQUIRE(p_bad_force.diagnostic_code == RouteDiagnosticCode::ForcedRouteInfeasible);

  // 5) Working vectors alone exceed Host RAM (2B x 2B, W=64, 8 vectors = 128 GB > 96 GiB Host).
  MatrixGeometry g_vec_host;
  g_vec_host.nrows = 2000000000ULL;
  g_vec_host.ncols = 2000000000ULL;
  g_vec_host.nnz = 100000000000ULL;
  g_vec_host.compressed_bytes = 300ULL * kGiB;
  g_vec_host.block_width = 64u;
  g_vec_host.num_work_vectors = 8u;

  MemoryBudgets b96_host = b96;
  b96_host.host_ram_budget_bytes = 96ULL * kGiB;
  const SpMVRoutePlan p_vec_host = select_spmv_route(g_vec_host, b96_host);
  REQUIRE(p_vec_host.work_vectors_exceed_vram);
  REQUIRE(p_vec_host.work_vectors_exceed_host_ram);
  REQUIRE(p_vec_host.route == RouteKind::Unsupported);
  REQUIRE(p_vec_host.diagnostic_code == RouteDiagnosticCode::WorkVectorsExceedHostRam);
  REQUIRE(!p_vec_host.diagnostic.empty());
  REQUIRE(!p_vec_host.multi_gpu_allowed);

  // 6) #42 Msieve limit diagnostics (no silent truncation).
  MatrixGeometry g_msieve = g_med;
  g_msieve.nrows = (1ULL << 32) + 10ULL;
  g_msieve.max_relation_line_bytes = 9000ULL;
  g_msieve.max_coord_a_bits = 40u;
  g_msieve.max_prime_factor_bits = 48u;
  const MsieveCompatDiagnostics md = evaluate_msieve_compat(g_msieve);
  REQUIRE(!md.msieve_compatible);
  REQUIRE(md.exceeds_msieve_uint32_id);
  REQUIRE(md.exceeds_msieve_line_limit);
  REQUIRE(md.exceeds_msieve_coord_hash_bits);
  REQUIRE(md.exceeds_msieve_prime_limit);
  REQUIRE(!md.summary.empty());
}

void test_scaled_budget_benchmark_comparison() {
  std::cout << "[test] scaled-down real memory budget benchmark (~2 MB compressed GF(2) matrix)...\n";
  // 16,384 x 16,384 with ~1.3M nnz -> ~10.6 MB CSR64, ~2.0 MB compressed delta-varint.
  // Working vectors (4 x 16,384 x 8 B) = 512 KiB.
  constexpr uint64_t kDim = 16384ULL;
  BitPackedVector kv;
  GF2SparseMatrix sparse =
      build_gnfs_like_matrix(kDim, kDim, 32ULL, 1024ULL, 80ULL, 0x13579BDFULL, kv);
  CompactGF2Matrix compact = CompactGF2Matrix::from_sparse(sparse, 64u);
  REQUIRE(compact.compressed_bytes() >= 1500ULL * kKiB);
  REQUIRE(compact.compressed_bytes() < compact.csr64_bytes());

  DeterministicRng rng(0x2468ACE0ULL);
  BlockVector64 x(kDim, 0ULL);
  for (size_t i = 0; i < x.size(); ++i) x[i] = rng.next();
  x.set_lane(0u, kv);

  struct BenchCase {
    const char* label;
    MemoryBudgets budgets;
    RouteKind expected_route;
  };

  std::vector<BenchCase> cases;

  // Case A: 16 MiB VRAM -> InCoreCompressed
  {
    MemoryBudgets b;
    b.vram_budget_bytes = 16ULL * kMiB;
    b.host_ram_budget_bytes = 64ULL * kMiB;
    b.disk_budget_bytes = 64ULL * kMiB;
    cases.push_back({"16MiB-VRAM (InCore)", b, RouteKind::InCoreCompressed});
  }
  // Case B: 1.5 MiB VRAM -> OutOfCoreDoubleBuffered
  {
    MemoryBudgets b;
    b.vram_budget_bytes = 1536ULL * kKiB;
    b.host_ram_budget_bytes = 64ULL * kMiB;
    b.disk_budget_bytes = 64ULL * kMiB;
    b.pcie_bandwidth_gbps = 50.0;
    b.cpu_bandwidth_gbps = 20.0;
    cases.push_back({"1.5MiB-VRAM (OOC-DB)", b, RouteKind::OutOfCoreDoubleBuffered});
  }
  // Case C: 768 KiB VRAM -> OutOfCoreDoubleBuffered with finer chunking
  {
    MemoryBudgets b;
    b.vram_budget_bytes = 768ULL * kKiB;
    b.host_ram_budget_bytes = 64ULL * kMiB;
    b.disk_budget_bytes = 64ULL * kMiB;
    b.pcie_bandwidth_gbps = 50.0;
    b.cpu_bandwidth_gbps = 20.0;
    cases.push_back({"768KiB-VRAM (OOC-DB)", b, RouteKind::OutOfCoreDoubleBuffered});
  }
  // Case D: 512 KiB VRAM (work_vec = 512 KiB > usable 486 KiB!) -> CpuRamResident
  {
    MemoryBudgets b;
    b.vram_budget_bytes = 512ULL * kKiB;
    b.host_ram_budget_bytes = 64ULL * kMiB;
    b.disk_budget_bytes = 64ULL * kMiB;
    cases.push_back({"512KiB-VRAM (Vec>VRAM->CPU)", b, RouteKind::CpuRamResident});
  }
  // Case E: 1 MiB Host RAM (< compressed ~2 MB, while 512 KiB work_vec fits) -> ExternalStorageFallback
  {
    MemoryBudgets b;
    b.vram_budget_bytes = 512ULL * kKiB;
    b.host_ram_budget_bytes = 1ULL * kMiB;
    b.disk_budget_bytes = 64ULL * kMiB;
    cases.push_back({"1MiB-RAM (External-Disk)", b, RouteKind::ExternalStorageFallback});
  }

  std::cout << "\n  Matrix: " << compact.num_rows() << "x" << compact.num_cols()
            << " nnz=" << compact.nnz() << " csr64=" << compact.csr64_bytes()
            << " B compressed=" << compact.compressed_bytes() << " B (" << std::fixed
            << std::setprecision(2) << compact.compression_ratio() << "x)\n";
  std::cout << "  " << std::left << std::setw(28) << "Case" << std::setw(25) << "Route"
            << std::right << std::setw(12) << "PeakVRAM" << std::setw(12) << "PeakHost"
            << std::setw(12) << "TransferB" << std::setw(8) << "Chunks" << std::setw(12)
            << "PCIeLB(ms)" << std::setw(10) << "Wall(ms)" << "\n";

  BlockVector64 ref_y;
  uint64_t chunks_1_5mib = 0ULL;
  uint64_t chunks_768kib = 0ULL;

  for (size_t i = 0; i < cases.size(); ++i) {
    BlockVector64 y;
    const SpmvExecutionReport rep = execute_spmv(compact, x, cases[i].budgets, y);
    REQUIRE(rep.route == cases[i].expected_route);
    REQUIRE(rep.verified_within_budget);
    REQUIRE(rep.peak_vram_bytes <= cases[i].budgets.vram_budget_bytes);
    REQUIRE(rep.peak_host_bytes <= cases[i].budgets.host_ram_budget_bytes);
    REQUIRE(y.lane_is_zero(0u));
    if (i == 0) {
      ref_y = y;
    } else {
      REQUIRE(y == ref_y);
    }
    if (i == 1) chunks_1_5mib = rep.chunks_processed;
    if (i == 2) chunks_768kib = rep.chunks_processed;

    std::cout << "  " << std::left << std::setw(28) << cases[i].label << std::setw(25)
              << route_kind_name(rep.route) << std::right << std::setw(12) << rep.peak_vram_bytes
              << std::setw(12) << rep.peak_host_bytes << std::setw(12)
              << rep.transfer_bytes_per_iter << std::setw(8) << rep.chunks_processed << std::setw(12)
              << std::fixed << std::setprecision(4) << rep.pcie_lower_bound_ms << std::setw(10)
              << std::fixed << std::setprecision(3) << rep.wall_ms << "\n";
  }
  std::cout << "\n";
  REQUIRE(chunks_768kib > chunks_1_5mib);
}

void test_factor_base_partitioner() {
  std::cout << "[test] bounded-memory Factor-Base partitioner...\n";
  // Build a sorted FBRoot table with multiple roots per prime + prime powers + projective roots.
  std::vector<FBRoot> fb;
  fb.reserve(4096);
  V p = 2u;
  while (fb.size() < 4096) {
    if (prime(p)) {
      const uint32_t root_cnt = (p == 2u) ? 2u : ((p % 3u == 1u) ? 3u : 1u);
      for (uint32_t ri = 0u; ri < root_cnt && fb.size() < 4096; ++ri) {
        fb.push_back(FBRoot{p, p, (ri * 7u) % p, (ri == 2u) ? 1u : 0u});
      }
      if (p < 100u && fb.size() < 4096) {
        fb.push_back(FBRoot{p, p * p, 1u, 0u});
      }
    }
    ++p;
  }

  // 1) Full fit -> 1 resident partition, zero per-tile transfer.
  const FactorBasePlan fit_plan = FactorBasePartitioner::partition(fb, 1ULL * kMiB, 32ULL);
  REQUIRE(fit_plan.in_core_resident);
  REQUIRE(fit_plan.partitions.size() == 1);
  REQUIRE(fit_plan.transfer_bytes_per_tile == 0ULL);
  REQUIRE(fit_plan.reuse_count == 32ULL);
  REQUIRE(fit_plan.peak_vram_bytes == fb.size() * sizeof(FBRoot));
  REQUIRE(verify_fb_partition_complete(fb, fit_plan.partitions, 1ULL * kMiB));

  // 2) Tight budget (8 KiB = 512 FBRoots) -> multiple contiguous prime/modulus bands.
  const uint64_t tight_budget = 8ULL * kKiB;
  const FactorBasePlan split_plan = FactorBasePartitioner::partition(fb, tight_budget, 16ULL);
  REQUIRE(!split_plan.in_core_resident);
  REQUIRE(split_plan.partitions.size() >= 8);
  REQUIRE(split_plan.peak_vram_bytes <= tight_budget);
  REQUIRE(split_plan.reuse_count == 16ULL);
  REQUIRE(split_plan.transfer_bytes_per_tile ==
          (split_plan.total_bytes + 15ULL) / 16ULL);
  for (size_t i = 0; i < split_plan.partitions.size(); ++i) {
    const auto& part = split_plan.partitions[i];
    REQUIRE(part.byte_size <= tight_budget);
    REQUIRE(part.min_prime <= part.max_prime);
    if (i > 0) {
      REQUIRE(split_plan.partitions[i - 1].max_prime <= part.min_prime);
    }
  }
  REQUIRE(verify_fb_partition_complete(fb, split_plan.partitions, tight_budget));

  // 3) Single prime with more roots than max_entries splits cleanly without infinite loop or drop.
  std::vector<FBRoot> same_prime(10, FBRoot{1009u, 1009u, 0u, 0u});
  for (V i = 0; i < 10; ++i) same_prime[i].r = i;
  const FactorBasePlan same_plan =
      FactorBasePartitioner::partition(same_prime, 3ULL * sizeof(FBRoot), 1ULL);
  REQUIRE(same_plan.partitions.size() == 4);
  REQUIRE(verify_fb_partition_complete(same_prime, same_plan.partitions, 3ULL * sizeof(FBRoot)));

  // 4) Tamper detection: dropped root, duplicated root, modified root, budget violation.
  auto tampered = split_plan.partitions;
  tampered.back().roots.pop_back();
  REQUIRE(!verify_fb_partition_complete(fb, tampered, tight_budget));

  tampered = split_plan.partitions;
  tampered.front().roots.push_back(fb.front());
  REQUIRE(!verify_fb_partition_complete(fb, tampered, tight_budget));

  tampered = split_plan.partitions;
  tampered[0].roots[0].r ^= 1u;
  REQUIRE(!verify_fb_partition_complete(fb, tampered, tight_budget));

  REQUIRE(!verify_fb_partition_complete(fb, split_plan.partitions, tight_budget - 1ULL));

  // 5) Early diagnostics: budget < sizeof(FBRoot) and unsorted input rejected loudly.
  expect_throw<std::invalid_argument>(
      [&] { (void)FactorBasePartitioner::partition(fb, 0ULL); });
  expect_throw<std::invalid_argument>(
      [&] { (void)FactorBasePartitioner::partition(fb, sizeof(FBRoot) - 1ULL); });

  std::vector<FBRoot> unsorted = {FBRoot{7u, 7u, 1u, 0u}, FBRoot{5u, 5u, 1u, 0u}};
  expect_throw<std::invalid_argument>(
      [&] { (void)FactorBasePartitioner::partition(unsorted, 1024ULL); });
}

void test_early_diagnostics_and_corruption_rejection() {
  std::cout << "[test] early diagnostics and external stream corruption rejection...\n";
  BitPackedVector kv;
  GF2SparseMatrix sparse = build_gnfs_like_matrix(256ULL, 256ULL, 8ULL, 64ULL, 16ULL, 999ULL, kv);
  CompactGF2Matrix compact = CompactGF2Matrix::from_sparse(sparse, 64u);
  BlockVector64 x(256ULL, 0xA5A5A5A5A5A5A5A5ULL);
  x.set_lane(0u, kv);

  // Write valid chunked external stream into an in-memory stringstream.
  std::stringstream ss(std::ios::in | std::ios::out | std::ios::binary);
  const ExternalWriteStats ws = write_external_matrix_chunks(compact, ss, 8ULL * kKiB);
  REQUIRE(ws.chunks_written >= 4ULL);
  const std::string valid_bytes = ss.str();
  REQUIRE(valid_bytes.size() == static_cast<size_t>(ws.total_bytes_written));

  MemoryBudgets b_ext;
  b_ext.host_ram_budget_bytes = 64ULL * kKiB;
  b_ext.disk_budget_bytes = 1ULL * kMiB;
  b_ext.external_chunk_limit_bytes = 8ULL * kKiB;

  // Baseline valid stream succeeds.
  {
    std::istringstream is(valid_bytes, std::ios::binary);
    BlockVector64 y;
    const SpmvExecutionReport rep = spmv_external_storage_streaming_from_stream(is, x, b_ext, y);
    REQUIRE(rep.route == RouteKind::ExternalStorageFallback);
    REQUIRE(rep.chunks_processed == ws.chunks_written);
    REQUIRE(y.lane_is_zero(0u));
  }

  // 1) Corrupt container magic byte.
  {
    std::string bad = valid_bytes;
    bad[0] ^= 0xFF;
    std::istringstream is(bad, std::ios::binary);
    BlockVector64 y;
    expect_throw<std::runtime_error>(
        [&] { (void)spmv_external_storage_streaming_from_stream(is, x, b_ext, y); });
  }
  // 2) Corrupt container header checksum.
  {
    std::string bad = valid_bytes;
    bad[ExternalStreamHeader::kHeaderBytes - 1] ^= 0x01;
    std::istringstream is(bad, std::ios::binary);
    BlockVector64 y;
    expect_throw<std::runtime_error>(
        [&] { (void)spmv_external_storage_streaming_from_stream(is, x, b_ext, y); });
  }
  // 3) Corrupt chunk prefix metadata.
  {
    std::string bad = valid_bytes;
    bad[ExternalStreamHeader::kHeaderBytes + 4] ^= 0x04;
    std::istringstream is(bad, std::ios::binary);
    BlockVector64 y;
    expect_throw<std::runtime_error>(
        [&] { (void)spmv_external_storage_streaming_from_stream(is, x, b_ext, y); });
  }
  // 4) Corrupt payload byte inside a GF2SparseMatrix chunk (caught by FNV-1a checksum).
  {
    std::string bad = valid_bytes;
    bad[bad.size() / 2] ^= 0x10;
    std::istringstream is(bad, std::ios::binary);
    BlockVector64 y;
    expect_throw<std::runtime_error>(
        [&] { (void)spmv_external_storage_streaming_from_stream(is, x, b_ext, y); });
  }
  // 5) Truncated stream mid-chunk.
  {
    std::string bad = valid_bytes.substr(0, valid_bytes.size() - 17);
    std::istringstream is(bad, std::ios::binary);
    BlockVector64 y;
    expect_throw<std::runtime_error>(
        [&] { (void)spmv_external_storage_streaming_from_stream(is, x, b_ext, y); });
  }

  // 6) Invalid geometries & bandwidths rejected early by planner.
  {
    MemoryBudgets b;
    MatrixGeometry g;
    g.nrows = 0ULL;
    g.ncols = 100ULL;
    g.compressed_bytes = 100ULL;
    REQUIRE(select_spmv_route(g, b).diagnostic_code == RouteDiagnosticCode::InvalidGeometry);

    g.nrows = 100ULL;
    g.block_width = 0u;
    REQUIRE(select_spmv_route(g, b).diagnostic_code == RouteDiagnosticCode::InvalidGeometry);

    g.block_width = 64u;
    g.num_work_vectors = 1u;
    REQUIRE(select_spmv_route(g, b).diagnostic_code == RouteDiagnosticCode::InvalidGeometry);

    g.num_work_vectors = 4u;
    g.nnz = 10ULL;
    g.compressed_bytes = 0ULL;
    REQUIRE(select_spmv_route(g, b).diagnostic_code == RouteDiagnosticCode::InvalidGeometry);

    g.compressed_bytes = 64ULL;
    MemoryBudgets bad_bw = b;
    bad_bw.pcie_bandwidth_gbps = -1.0;
    REQUIRE(select_spmv_route(g, bad_bw).diagnostic_code == RouteDiagnosticCode::InvalidBandwidth);
  }

  // 7) Single row larger than staging slot or external host chunk rejected loudly (no truncation).
  expect_throw<std::runtime_error>([&] { (void)compact.block().split_to_budget(16ULL); });
  expect_throw<std::runtime_error>([&] {
    std::ostringstream oss(std::ios::binary);
    (void)write_external_matrix_chunks(compact, oss, 64ULL);
  });

  // 8) Direct invocation with insufficient budget rejects loudly.
  {
    MemoryBudgets tiny;
    tiny.vram_budget_bytes = 1024ULL;
    tiny.host_ram_budget_bytes = 1024ULL;
    tiny.disk_budget_bytes = 1024ULL;
    BlockVector64 y;
    expect_throw<std::runtime_error>([&] { (void)spmv_incore_compressed(compact, x, tiny, y); });
    expect_throw<std::runtime_error>(
        [&] { (void)spmv_out_of_core_double_buffered(compact, x, tiny, y); });
    expect_throw<std::runtime_error>([&] { (void)spmv_cpu_ram_resident(compact, x, tiny, y); });
    expect_throw<std::runtime_error>([&] { (void)execute_spmv(compact, x, tiny, y); });
  }
}

void test_wddm_bounded_spmv_and_krylov_chunking() {
  std::cout << "[test] WDDM bounded SpMV/Krylov dispatch chunking and mid-step checkpointing...\n";

  // 1) Invalid SpMvDispatchBudget parameter rejection.
  {
    SpMvDispatchBudget bad;
    bad.bounded = true;
    bad.max_nnz_per_dispatch = 0;
    expect_throw<std::invalid_argument>([&] { bad.validate(); });

    bad = SpMvDispatchBudget{};
    bad.bounded = true;
    bad.max_rows_per_dispatch = 0;
    expect_throw<std::invalid_argument>([&] { bad.validate(); });

    bad = SpMvDispatchBudget{};
    bad.bounded = true;
    bad.target_slice_ms = 0.0;
    expect_throw<std::invalid_argument>([&] { bad.validate(); });

    bad = SpMvDispatchBudget{};
    bad.bounded = true;
    bad.target_slice_ms = 300.0;
    bad.observed_limit_ms = 250.0;
    expect_throw<std::invalid_argument>([&] { bad.validate(); });
  }

  // 2) Chunk planning invariants: unbounded, row-capped, nnz-capped, and ultra-dense mega-row.
  {
    constexpr uint64_t kRows = 256;
    constexpr uint64_t kCols = 2048;
    std::vector<std::vector<uint64_t>> rows(static_cast<size_t>(kRows));
    for (uint64_t r = 0; r < kRows; ++r) {
      if (r == 5) {
        // Ultra-dense mega-row: 1500 nonzeros (far exceeds max_nnz_per_dispatch = 200).
        rows[static_cast<size_t>(r)].reserve(1500);
        for (uint64_t c = 0; c < 1500; ++c) {
          rows[static_cast<size_t>(r)].push_back(c);
        }
      } else if (r == 6) {
        // Empty row right after mega-row to verify mega-row stays a strict singleton chunk.
      } else {
        for (uint64_t k = 0; k < 12; ++k) {
          rows[static_cast<size_t>(r)].push_back((r * 7 + k * 53) % kCols);
        }
        std::sort(rows[static_cast<size_t>(r)].begin(), rows[static_cast<size_t>(r)].end());
        rows[static_cast<size_t>(r)].erase(
            std::unique(rows[static_cast<size_t>(r)].begin(), rows[static_cast<size_t>(r)].end()),
            rows[static_cast<size_t>(r)].end());
      }
    }
    BoundedGF2Matrix mega_mat = BoundedGF2Matrix::from_rows(kCols, rows, 64u);

    // 2a) Unbounded: single chunk covering the entire matrix.
    SpMvDispatchBudget unb;
    unb.bounded = false;
    const auto unb_chunks = plan_spmv_dispatch_chunks(mega_mat, unb);
    REQUIRE(unb_chunks.size() == 1);
    REQUIRE(unb_chunks[0].row_begin == 0);
    REQUIRE(unb_chunks[0].row_end == kRows);
    REQUIRE(unb_chunks[0].nnz == mega_mat.nnz());
    REQUIRE(unb_chunks[0].chunk_index == 0);

    // 2b) Row-capped + nnz-capped with mega-row singleton progress guarantee.
    SpMvDispatchBudget b;
    b.bounded = true;
    b.max_nnz_per_dispatch = 200;
    b.max_rows_per_dispatch = 20;
    const auto chunks = plan_spmv_dispatch_chunks(mega_mat, b);
    REQUIRE(chunks.size() >= 15);
    uint64_t cursor_row = 0;
    uint64_t cursor_byte = 0;
    uint64_t sum_nnz = 0;
    bool found_mega_singleton = false;
    for (size_t i = 0; i < chunks.size(); ++i) {
      const auto& ch = chunks[i];
      REQUIRE(ch.chunk_index == static_cast<uint64_t>(i));
      REQUIRE(ch.row_begin == cursor_row);
      REQUIRE(ch.row_end > ch.row_begin);
      REQUIRE(ch.num_rows() <= b.max_rows_per_dispatch);
      REQUIRE(ch.encoded_byte_begin == cursor_byte);
      REQUIRE(ch.encoded_byte_end >= ch.encoded_byte_begin);
      if (ch.row_begin == 5) {
        REQUIRE(ch.row_end == 6);
        REQUIRE(ch.nnz == 1500);
        found_mega_singleton = true;
      } else {
        REQUIRE(ch.nnz <= b.max_nnz_per_dispatch);
      }
      cursor_row = ch.row_end;
      cursor_byte = ch.encoded_byte_end;
      sum_nnz += ch.nnz;
    }
    REQUIRE(found_mega_singleton);
    REQUIRE(cursor_row == kRows);
    REQUIRE(cursor_byte == static_cast<uint64_t>(mega_mat.block().encoded_data().size()));
    REQUIRE(sum_nnz == mega_mat.nnz());

    // Sparse overload matches BoundedGF2Matrix chunk boundaries identically.
    const auto sparse_chunks = plan_spmv_dispatch_chunks(mega_mat.to_sparse(), b);
    REQUIRE(sparse_chunks.size() == chunks.size());
    for (size_t i = 0; i < chunks.size(); ++i) {
      REQUIRE(sparse_chunks[i].row_begin == chunks[i].row_begin);
      REQUIRE(sparse_chunks[i].row_end == chunks[i].row_end);
      REQUIRE(sparse_chunks[i].nnz == chunks[i].nnz);
      REQUIRE(sparse_chunks[i].chunk_index == chunks[i].chunk_index);
    }

    // Chunked SpMV on mega-row matrix is bit-identical to unchunked SpMV.
    DeterministicRng rng(0x55AA1234ULL);
    BlockVector64 x(kCols, 0);
    for (size_t i = 0; i < x.size(); ++i) x[i] = rng.next();
    MemoryBudgets mb;
    mb.vram_budget_bytes = 16ULL * kMiB;
    mb.host_ram_budget_bytes = 64ULL * kMiB;
    BlockVector64 y_ref, y_chunked;
    (void)execute_spmv(mega_mat, x, mb, y_ref);
    const SpMvChunkedReport rep = spmv_chunked(mega_mat, x, b, y_chunked);
    REQUIRE(rep.completed && !rep.stopped_early);
    REQUIRE(rep.chunks_executed == chunks.size());
    REQUIRE(y_chunked == y_ref);
  }

  // 3) Bit-identical spmv_chunked across ALL 4 memory routes + mid-step checkpoint/resume.
  {
    constexpr uint64_t kDim = 2048;
    BitPackedVector kv;
    GF2SparseMatrix sparse =
        build_gnfs_like_matrix(kDim, kDim, 16, 256, 20, 0x46A22ULL, kv);
    BoundedGF2Matrix mat = BoundedGF2Matrix::from_sparse(sparse, 64u);

    DeterministicRng rng(0x11223344ULL);
    BlockVector64 x(kDim, 0);
    for (size_t i = 0; i < x.size(); ++i) x[i] = rng.next();
    x.set_lane(0u, kv);
    x.set_lane(63u, kv);

    const uint64_t work_bytes = uint64_t(4) * kDim * sizeof(uint64_t);
    const uint64_t comp_bytes = mat.compressed_bytes();
    REQUIRE(comp_bytes > uint64_t(8) * kKiB);

    MemoryBudgets b_incore;
    b_incore.vram_budget_bytes = 16ULL * kMiB;
    b_incore.host_ram_budget_bytes = 64ULL * kMiB;
    b_incore.disk_budget_bytes = 64ULL * kMiB;

    MemoryBudgets b_ooc;
    b_ooc.vram_reserve_fraction = 0.0;
    b_ooc.vram_budget_bytes = work_bytes + comp_bytes / uint64_t(2);
    b_ooc.host_ram_budget_bytes = 64ULL * kMiB;
    b_ooc.disk_budget_bytes = 64ULL * kMiB;
    b_ooc.pcie_bandwidth_gbps = 50.0;
    b_ooc.cpu_bandwidth_gbps = 20.0;

    MemoryBudgets b_cpu = b_ooc;
    b_cpu.pcie_bandwidth_gbps = 20.0;
    b_cpu.cpu_bandwidth_gbps = 80.0;

    MemoryBudgets b_ext;
    b_ext.vram_reserve_fraction = 0.0;
    b_ext.host_reserve_fraction = 0.0;
    b_ext.vram_budget_bytes = work_bytes / uint64_t(2);
    b_ext.host_ram_budget_bytes = work_bytes + comp_bytes / uint64_t(2);
    b_ext.disk_budget_bytes = 64ULL * kMiB;

    BlockVector64 y_ref;
    (void)execute_spmv(mat, x, b_incore, y_ref);
    REQUIRE(y_ref.lane_is_zero(0u));
    REQUIRE(y_ref.lane_is_zero(63u));

    SpMvDispatchBudget db;
    db.bounded = true;
    db.max_nnz_per_dispatch = 6000;
    db.max_rows_per_dispatch = 256;
    db.target_slice_ms = 250.0;
    db.observed_limit_ms = 1000.0;

    struct RouteCase {
      MemoryBudgets mb;
      RouteKind expected;
    };
    const std::vector<RouteCase> routes = {
        {b_incore, RouteKind::InCoreCompressed},
        {b_ooc, RouteKind::OutOfCoreDoubleBuffered},
        {b_cpu, RouteKind::CpuRamResident},
        {b_ext, RouteKind::ExternalStorageFallback},
    };
    for (const auto& rc : routes) {
      BlockVector64 y_route;
      const SpMvChunkedReport rep = spmv_chunked(mat, x, rc.mb, db, y_route);
      REQUIRE(rep.route == rc.expected);
      REQUIRE(rep.chunks_planned >= 8);
      REQUIRE(rep.chunks_executed == rep.chunks_planned);
      REQUIRE(rep.completed && !rep.stopped_early);
      REQUIRE(y_route == y_ref);
    }

    // Mid-step checkpoint and resume on a single Krylov step.
    SpMvChunkedCheckpoint step_ckpt;
    BlockVector64 y_step_resumed;
    uint64_t total_executed = 0;
    uint64_t pauses = 0;
    while (!step_ckpt.completed) {
      uint64_t batch_count = 0;
      const SpMvChunkedReport seg = krylov_step_bounded(
          mat, x, b_incore, db, y_step_resumed, &step_ckpt,
          [&](const SpMvChunkTelemetry&, const SpMvChunkedCheckpoint&) {
            ++batch_count;
            return batch_count < 3;  // pause every 3 chunks
          });
      total_executed += seg.chunks_executed;
      if (!seg.completed) {
        REQUIRE(seg.stopped_early);
        REQUIRE(step_ckpt.rows_completed > 0 && step_ckpt.rows_completed < kDim);
        ++pauses;
      }
    }
    REQUIRE(pauses >= 2);
    REQUIRE(total_executed == step_ckpt.total_chunks);
    REQUIRE(step_ckpt.rows_completed == kDim);
    REQUIRE(step_ckpt.nnz_completed == mat.nnz());
    REQUIRE(y_step_resumed == y_ref);

    // Multi-step Krylov progression (v_5 = A^5 * x) with mid-step checkpointing every 2 chunks!
    constexpr uint64_t kKrylovSteps = 5;
    BlockVector64 v_ref = x;
    for (uint64_t s = 0; s < kKrylovSteps; ++s) {
      BlockVector64 nxt;
      (void)execute_spmv(mat, v_ref, b_incore, nxt);
      v_ref = std::move(nxt);
    }
    REQUIRE(v_ref.lane_is_zero(0u));
    REQUIRE(v_ref.lane_is_zero(63u));

    KrylovCheckpoint kckpt;
    BlockVector64 v_resumed;
    uint64_t resume_calls = 0;
    uint64_t krylov_chunks_total = 0;
    while (!kckpt.completed) {
      ++resume_calls;
      uint64_t chunks_this_call = 0;
      const SpMvChunkedReport krep = krylov_advance_bounded(
          mat, x, kKrylovSteps, b_ooc, db, v_resumed, &kckpt,
          [&](const SpMvChunkTelemetry&, const SpMvChunkedCheckpoint&) {
            ++chunks_this_call;
            return chunks_this_call < 2;  // pause every 2 chunks across step boundaries
          });
      krylov_chunks_total += krep.chunks_executed;
      if (!kckpt.completed) {
        REQUIRE(krep.stopped_early);
      }
    }
    REQUIRE(resume_calls >= kKrylovSteps * 2);
    REQUIRE(kckpt.step_index == kKrylovSteps);
    REQUIRE(krylov_chunks_total == kKrylovSteps * step_ckpt.total_chunks);
    REQUIRE(v_resumed == v_ref);
    REQUIRE(v_resumed.lane_is_zero(0u));
    REQUIRE(v_resumed.lane_is_zero(63u));
  }
}

}  // namespace

int main() {
  test_compression_and_64bit_lossless_roundtrip();
  test_four_route_bit_identical_spmv_and_kernel();
  test_24gib_and_96gib_capacity_planning();
  test_scaled_budget_benchmark_comparison();
  test_factor_base_partitioner();
  test_early_diagnostics_and_corruption_rejection();
  test_wddm_bounded_spmv_and_krylov_chunking();
  std::cout << "bounded_matrix_unit: ALL TESTS PASSED\n";
  return 0;
}
