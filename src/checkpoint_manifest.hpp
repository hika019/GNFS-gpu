#pragma once
// Issue #38 (ARCH-15): Long-running execution, versioned job manifest,
// per-stage checkpoint contracts, durable commit vs. work completion (#41),
// Krylov/Mksol/Msieve LA resume contract, and time/I/O-budget interval policy.
//
// Header-only C++17 contract matching tools/checkpoint.py (schema_version = 1).
// Zero external dependencies (standard library only).

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace gnfs {

inline constexpr uint32_t kCheckpointSchemaVersion = 1;
inline constexpr const char* kDefaultDedupMode = "exact";
inline constexpr const char* kDurableFsyncModeFile = "file_fsync_and_atomic_replace";
inline constexpr const char* kDurableFsyncModeFileAndDir = "file_and_dir_fsync_and_atomic_replace";
inline constexpr double kDefaultTargetCheckpointOverheadRatio = 0.02;

// ---------------------------------------------------------------------------
// Checksum primitives: FNV-1a 64-bit and self-contained FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

inline constexpr uint64_t kFnv1aOffsetBasis64 = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1aPrime64 = 1099511628211ULL;

inline uint64_t fnv1a_64(const void* data, size_t len,
                         uint64_t seed = kFnv1aOffsetBasis64) noexcept {
  const auto* bytes = static_cast<const uint8_t*>(data);
  uint64_t h = seed;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(bytes[i]);
    h *= kFnv1aPrime64;
  }
  return h;
}

inline uint64_t fnv1a_64(const std::string& text,
                         uint64_t seed = kFnv1aOffsetBasis64) noexcept {
  return fnv1a_64(text.data(), text.size(), seed);
}

class Sha256 {
 public:
  Sha256() noexcept { reset(); }

  void reset() noexcept {
    state_ = {0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
              0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    bit_len_ = 0;
    buf_len_ = 0;
  }

  void update(const void* data, size_t len) noexcept {
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < len; ++i) {
      buf_[buf_len_++] = bytes[i];
      if (buf_len_ == 64) {
        transform(buf_.data());
        bit_len_ += 512;
        buf_len_ = 0;
      }
    }
  }

  void update(const std::string& text) noexcept { update(text.data(), text.size()); }

  std::array<uint8_t, 32> finalize() noexcept {
    uint64_t total_bits = bit_len_ + static_cast<uint64_t>(buf_len_) * 8ULL;
    buf_[buf_len_++] = 0x80;
    if (buf_len_ > 56) {
      while (buf_len_ < 64) buf_[buf_len_++] = 0x00;
      transform(buf_.data());
      buf_len_ = 0;
    }
    while (buf_len_ < 56) buf_[buf_len_++] = 0x00;
    for (int i = 7; i >= 0; --i) {
      buf_[buf_len_++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xffU);
    }
    transform(buf_.data());

    std::array<uint8_t, 32> digest{};
    for (size_t i = 0; i < 8; ++i) {
      digest[i * 4 + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xffU);
      digest[i * 4 + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xffU);
      digest[i * 4 + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xffU);
      digest[i * 4 + 3] = static_cast<uint8_t>(state_[i] & 0xffU);
    }
    reset();
    return digest;
  }

  std::string finalize_hex() {
    auto d = finalize();
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : d) {
      out.push_back(kHex[b >> 4]);
      out.push_back(kHex[b & 0x0f]);
    }
    return out;
  }

 private:
  static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
    return (x >> n) | (x << (32U - n));
  }

  void transform(const uint8_t block[64]) noexcept {
    static constexpr uint32_t kRound[64] = {
        0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
        0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
        0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
        0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
        0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
        0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
        0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
        0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
        0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
        0xc67178f2U};

    uint32_t w[64];
    for (size_t i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
             (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
             static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (size_t i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (size_t i = 0; i < 64; ++i) {
      uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + s1 + ch + kRound[i] + w[i];
      uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = s0 + maj;

      h = g;
      g = f;
      f = e;
      e = d + temp1;
      d = c;
      c = b;
      b = a;
      a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
  }

  std::array<uint32_t, 8> state_{};
  uint64_t bit_len_ = 0;
  std::array<uint8_t, 64> buf_{};
  size_t buf_len_ = 0;
};

inline std::string sha256_hex(const void* data, size_t len) {
  Sha256 h;
  h.update(data, len);
  return h.finalize_hex();
}

inline std::string sha256_hex(const std::string& text) {
  return sha256_hex(text.data(), text.size());
}

inline bool is_valid_sha256_hex(const std::string& s) noexcept {
  if (s.size() != 64) return false;
  for (unsigned char ch : s) {
    if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) return false;
  }
  return true;
}

inline std::string json_escape_string(const std::string& s) {
  std::ostringstream out;
  out << '"';
  for (unsigned char ch : s) {
    switch (ch) {
      case '"':
        out << "\\\"";
        break;
      case '\\':
        out << "\\\\";
        break;
      case '\b':
        out << "\\b";
        break;
      case '\f':
        out << "\\f";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '\t':
        out << "\\t";
        break;
      default:
        if (ch < 0x20) {
          out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(ch)
              << std::dec;
        } else {
          out << static_cast<char>(ch);
        }
    }
  }
  out << '"';
  return out.str();
}

// ---------------------------------------------------------------------------
// 1. Versioned Job Manifest (matches tools/checkpoint.py schema_version = 1)
// ---------------------------------------------------------------------------

struct JobManifest {
  uint32_t schema_version = kCheckpointSchemaVersion;
  std::string job_id;
  std::string n_decimal;
  std::string poly_sha256;
  std::string settings_fingerprint;
  uint64_t deterministic_seed = 0;
  std::string dedup_mode = kDefaultDedupMode;
  uint64_t vram_budget_bytes = 0;
  uint64_t host_ram_budget_bytes = 0;
  uint64_t disk_budget_bytes = 0;
  double checkpoint_interval_seconds = 60.0;
  uint64_t checkpoint_io_budget_bytes_per_min = 0;
  std::string durable_fsync_mode = kDurableFsyncModeFile;

  void validate() const {
    if (schema_version != kCheckpointSchemaVersion) {
      throw std::invalid_argument("unsupported job manifest schema_version");
    }
    if (job_id.empty()) {
      throw std::invalid_argument("job_id must not be empty");
    }
    if (n_decimal.empty() ||
        std::any_of(n_decimal.begin(), n_decimal.end(),
                    [](unsigned char c) { return !std::isdigit(c); })) {
      throw std::invalid_argument("n_decimal must be a non-empty decimal integer");
    }
    if (!is_valid_sha256_hex(poly_sha256)) {
      throw std::invalid_argument("poly_sha256 must be a 64-char lowercase hex SHA-256");
    }
    if (settings_fingerprint.empty()) {
      throw std::invalid_argument("settings_fingerprint must not be empty");
    }
    if (dedup_mode != kDefaultDedupMode) {
      throw std::invalid_argument("dedup_mode must be 'exact' per Issue #41 contract");
    }
    if (!std::isfinite(checkpoint_interval_seconds) || checkpoint_interval_seconds <= 0.0) {
      throw std::invalid_argument("checkpoint_interval_seconds must be positive and finite");
    }
    if (durable_fsync_mode != kDurableFsyncModeFile &&
        durable_fsync_mode != kDurableFsyncModeFileAndDir) {
      throw std::invalid_argument("unsupported durable_fsync_mode: " + durable_fsync_mode);
    }
  }

  // Resume compatibility allows changing runtime resource/I/O budgets while
  // requiring exact identity match on the mathematical job definition & seed.
  bool compatible_for_resume(const JobManifest& other) const {
    return schema_version == other.schema_version && job_id == other.job_id &&
           n_decimal == other.n_decimal && poly_sha256 == other.poly_sha256 &&
           settings_fingerprint == other.settings_fingerprint &&
           deterministic_seed == other.deterministic_seed && dedup_mode == other.dedup_mode;
  }

  std::string canonical_json() const {
    validate();
    std::ostringstream out;
    out << std::setprecision(15);
    out << "{\"checkpoint_interval_seconds\":" << checkpoint_interval_seconds
        << ",\"checkpoint_io_budget_bytes_per_min\":" << checkpoint_io_budget_bytes_per_min
        << ",\"dedup_mode\":" << json_escape_string(dedup_mode)
        << ",\"deterministic_seed\":" << deterministic_seed
        << ",\"disk_budget_bytes\":" << disk_budget_bytes
        << ",\"durable_fsync_mode\":" << json_escape_string(durable_fsync_mode)
        << ",\"host_ram_budget_bytes\":" << host_ram_budget_bytes
        << ",\"job_id\":" << json_escape_string(job_id)
        << ",\"n_decimal\":" << json_escape_string(n_decimal)
        << ",\"poly_sha256\":" << json_escape_string(poly_sha256)
        << ",\"schema_version\":" << schema_version
        << ",\"settings_fingerprint\":" << json_escape_string(settings_fingerprint)
        << ",\"vram_budget_bytes\":" << vram_budget_bytes << "}";
    return out.str();
  }

  std::string manifest_sha256() const { return sha256_hex(canonical_json()); }
  uint64_t manifest_fnv1a64() const { return fnv1a_64(canonical_json()); }
};

// ---------------------------------------------------------------------------
// 2. Durable Verified-Relation Commit vs. Logical Work Completion (#41)
// ---------------------------------------------------------------------------

enum class WorkStatus : uint8_t {
  PENDING = 0,
  COMMITTED_PARTIAL = 1,
  COMPLETED = 2,
  FAILED_RETRYABLE = 3,
};

inline const char* work_status_name(WorkStatus status) noexcept {
  switch (status) {
    case WorkStatus::PENDING:
      return "PENDING";
    case WorkStatus::COMMITTED_PARTIAL:
      return "COMMITTED_PARTIAL";
    case WorkStatus::COMPLETED:
      return "COMPLETED";
    case WorkStatus::FAILED_RETRYABLE:
      return "FAILED_RETRYABLE";
  }
  return "UNKNOWN";
}

inline WorkStatus parse_work_status(const std::string& name) {
  if (name == "PENDING") return WorkStatus::PENDING;
  if (name == "COMMITTED_PARTIAL") return WorkStatus::COMMITTED_PARTIAL;
  if (name == "COMPLETED") return WorkStatus::COMPLETED;
  if (name == "FAILED_RETRYABLE") return WorkStatus::FAILED_RETRYABLE;
  throw std::invalid_argument("unknown WorkStatus: " + name);
}

// Explicitly separates durable commit of verified relations from logical work
// completion (Issue #41). A work unit with unprocessed subregions or a failed
// attempt MUST remain retryable and MUST NEVER be silently marked COMPLETED.
struct WorkCompletionRecord {
  uint64_t logical_work_id = 0;
  WorkStatus status = WorkStatus::PENDING;
  uint64_t relations_committed = 0;
  std::string relations_sha256;
  uint64_t processed_subregions = 0;
  uint64_t total_subregions = 1;
  uint32_t attempt_count = 0;
  std::string last_error;

  bool has_unprocessed_region() const noexcept {
    return processed_subregions < total_subregions;
  }

  bool is_retryable() const noexcept { return status != WorkStatus::COMPLETED; }

  bool is_complete() const noexcept {
    return status == WorkStatus::COMPLETED && !has_unprocessed_region();
  }

  void validate() const {
    if (total_subregions == 0) {
      throw std::invalid_argument("total_subregions must be >= 1");
    }
    if (processed_subregions > total_subregions) {
      throw std::invalid_argument("processed_subregions exceeds total_subregions");
    }
    if (relations_committed > 0 && !is_valid_sha256_hex(relations_sha256)) {
      throw std::invalid_argument("committed relations require valid 64-hex relations_sha256");
    }
    if (!relations_sha256.empty() && !is_valid_sha256_hex(relations_sha256)) {
      throw std::invalid_argument("invalid relations_sha256 format");
    }
    if (status == WorkStatus::COMPLETED) {
      if (has_unprocessed_region()) {
        throw std::logic_error("cannot mark work COMPLETED while unprocessed subregions remain");
      }
      if (!is_valid_sha256_hex(relations_sha256)) {
        throw std::logic_error("COMPLETED work requires durable commit relations_sha256");
      }
    }
  }

  // Record durable relation commit to disk WITHOUT marking logical work complete.
  void record_durable_commit(uint64_t committed_relations, std::string payload_sha256,
                             uint64_t completed_subregions) {
    if (!is_valid_sha256_hex(payload_sha256)) {
      throw std::invalid_argument("durable commit requires valid 64-hex relations_sha256");
    }
    if (completed_subregions > total_subregions) {
      throw std::invalid_argument("completed_subregions exceeds total_subregions");
    }
    relations_committed = committed_relations;
    relations_sha256 = std::move(payload_sha256);
    processed_subregions = completed_subregions;
    if (status != WorkStatus::COMPLETED) {
      status = WorkStatus::COMMITTED_PARTIAL;
    }
    validate();
  }

  // Explicitly advance logical work to COMPLETED only after all subregions
  // have been processed and durably committed.
  void mark_completed() {
    if (has_unprocessed_region()) {
      throw std::logic_error("refusing to mark work COMPLETED with unprocessed subregions");
    }
    if (!is_valid_sha256_hex(relations_sha256)) {
      throw std::logic_error("refusing to mark work COMPLETED without durable commit checksum");
    }
    status = WorkStatus::COMPLETED;
    last_error.clear();
    validate();
  }

  // Mark work failed/interrupted while preserving already-committed relations
  // so unprocessed regions are safely retried and downstream dedup (#41) merges exact (a,b).
  void mark_failed_retryable(std::string reason) {
    status = WorkStatus::FAILED_RETRYABLE;
    ++attempt_count;
    last_error = std::move(reason);
    validate();
  }

  std::string canonical_json() const {
    validate();
    std::ostringstream out;
    out << "{\"attempt_count\":" << attempt_count
        << ",\"last_error\":" << json_escape_string(last_error)
        << ",\"logical_work_id\":" << logical_work_id
        << ",\"processed_subregions\":" << processed_subregions
        << ",\"relations_committed\":" << relations_committed
        << ",\"relations_sha256\":" << json_escape_string(relations_sha256)
        << ",\"status\":" << json_escape_string(work_status_name(status))
        << ",\"total_subregions\":" << total_subregions << "}";
    return out.str();
  }
};

// ---------------------------------------------------------------------------
// 3. Krylov / Lingen / Mksol / Msieve Lanczos Resume Contract
// ---------------------------------------------------------------------------

inline bool is_valid_la_stage(const std::string& stage) noexcept {
  return stage == "krylov" || stage == "lingen" || stage == "mksol" || stage == "msieve_lanczos";
}

struct KrylovMksolCheckpointContract {
  uint32_t schema_version = kCheckpointSchemaVersion;
  std::string stage;  // "krylov" | "lingen" | "mksol" | "msieve_lanczos"
  std::string matrix_sha256;
  uint64_t iteration = 0;
  uint64_t total_iterations = 0;
  uint32_t block_width = 64;
  uint64_t random_seed = 0;
  std::map<std::string, std::string> vector_files_sha256;
  uint64_t max_lost_iterations = 1;

  void validate() const {
    if (schema_version != kCheckpointSchemaVersion) {
      throw std::invalid_argument("unsupported LA checkpoint schema_version");
    }
    if (!is_valid_la_stage(stage)) {
      throw std::invalid_argument("invalid LA checkpoint stage: " + stage);
    }
    if (!is_valid_sha256_hex(matrix_sha256)) {
      throw std::invalid_argument("LA checkpoint matrix_sha256 must be 64-hex lowercase");
    }
    if (block_width == 0 || (block_width % 64U) != 0U) {
      throw std::invalid_argument("LA checkpoint block_width must be a positive multiple of 64");
    }
    if (total_iterations > 0 && iteration > total_iterations) {
      throw std::invalid_argument("LA checkpoint iteration exceeds total_iterations");
    }
    if (max_lost_iterations == 0) {
      throw std::invalid_argument("LA checkpoint max_lost_iterations must be >= 1");
    }
    if (vector_files_sha256.empty()) {
      throw std::invalid_argument("LA checkpoint must list at least one vector/checkpoint file");
    }
    for (const auto& kv : vector_files_sha256) {
      if (kv.first.empty() || !is_valid_sha256_hex(kv.second)) {
        throw std::invalid_argument("invalid vector_files_sha256 entry for: " + kv.first);
      }
    }
  }

  bool can_resume_from(const KrylovMksolCheckpointContract& previous) const {
    validate();
    previous.validate();
    return schema_version == previous.schema_version && stage == previous.stage &&
           matrix_sha256 == previous.matrix_sha256 && block_width == previous.block_width &&
           random_seed == previous.random_seed && iteration >= previous.iteration;
  }

  std::string canonical_json() const {
    validate();
    std::ostringstream out;
    out << "{\"block_width\":" << block_width << ",\"iteration\":" << iteration
        << ",\"matrix_sha256\":" << json_escape_string(matrix_sha256)
        << ",\"max_lost_iterations\":" << max_lost_iterations
        << ",\"random_seed\":" << random_seed << ",\"schema_version\":" << schema_version
        << ",\"stage\":" << json_escape_string(stage)
        << ",\"total_iterations\":" << total_iterations << ",\"vector_files_sha256\":{";
    bool first = true;
    for (const auto& kv : vector_files_sha256) {
      if (!first) out << ',';
      out << json_escape_string(kv.first) << ':' << json_escape_string(kv.second);
      first = false;
    }
    out << "}}";
    return out.str();
  }

  std::string contract_sha256() const { return sha256_hex(canonical_json()); }
  uint64_t contract_fnv1a64() const { return fnv1a_64(canonical_json()); }
};

// ---------------------------------------------------------------------------
// 4. Time & I/O-Budget Checkpoint Interval Policy
// ---------------------------------------------------------------------------

struct CheckpointPlan {
  double interval_seconds = 0.0;
  double io_bound_seconds = 0.0;
  double overhead_bound_seconds = 0.0;
  double time_budget_seconds = 0.0;
  double estimated_write_seconds = 0.0;
  double expected_overhead_ratio = 0.0;
  double max_lost_work_seconds = 0.0;
  bool constrained_by_io_or_overhead = false;
};

struct CheckpointPolicy {
  // Compute minimum checkpoint interval (seconds) guaranteeing checkpoint
  // overhead <= target_overhead_ratio (default 2%) under an I/O budget
  // (bytes/sec) and checkpoint payload size (bytes).
  //
  // Proof of bounds:
  //   write_time = checkpoint_size_bytes / io_budget_bytes_per_sec
  //   interval   = max(1.0, write_time / target_overhead_ratio)
  //   => overhead = write_time / interval <= target_overhead_ratio
  //   => average I/O rate = checkpoint_size_bytes / interval
  //                       <= io_budget_bytes_per_sec * target_overhead_ratio
  //                       <  io_budget_bytes_per_sec
  //   => lost work on abrupt crash <= interval seconds.
  static double compute_interval_seconds(
      uint64_t io_budget_bytes_per_sec, uint64_t checkpoint_size_bytes,
      double target_overhead_ratio = kDefaultTargetCheckpointOverheadRatio) {
    if (io_budget_bytes_per_sec == 0) {
      throw std::invalid_argument("io_budget_bytes_per_sec must be > 0");
    }
    if (!std::isfinite(target_overhead_ratio) || target_overhead_ratio <= 0.0 ||
        target_overhead_ratio >= 1.0) {
      throw std::invalid_argument("target_overhead_ratio must be in (0, 1)");
    }
    if (checkpoint_size_bytes == 0) return 1.0;
    const double write_seconds =
        static_cast<double>(checkpoint_size_bytes) / static_cast<double>(io_budget_bytes_per_sec);
    return (std::max)(1.0, write_seconds / target_overhead_ratio);
  }

  // Combine wall-time lost-work ceiling (max_lost_work_seconds) with I/O rate
  // budget and checkpoint overhead cap. When the I/O or overhead floor exceeds
  // max_lost_work_seconds, the planner clamps to the safe floor and sets
  // constrained_by_io_or_overhead = true so lost work is reported honestly.
  static CheckpointPlan plan(
      double max_lost_work_seconds, uint64_t io_budget_bytes_per_sec,
      uint64_t checkpoint_size_bytes,
      double target_overhead_ratio = kDefaultTargetCheckpointOverheadRatio,
      uint64_t disk_write_bytes_per_sec = 0) {
    if (!std::isfinite(max_lost_work_seconds) || max_lost_work_seconds <= 0.0) {
      throw std::invalid_argument("max_lost_work_seconds must be positive and finite");
    }
    if (io_budget_bytes_per_sec == 0) {
      throw std::invalid_argument("io_budget_bytes_per_sec must be > 0");
    }
    if (!std::isfinite(target_overhead_ratio) || target_overhead_ratio <= 0.0 ||
        target_overhead_ratio >= 1.0) {
      throw std::invalid_argument("target_overhead_ratio must be in (0, 1)");
    }
    const double effective_write_bps = static_cast<double>(
        disk_write_bytes_per_sec > 0 ? disk_write_bytes_per_sec : io_budget_bytes_per_sec);
    const double io_bound =
        static_cast<double>(checkpoint_size_bytes) / static_cast<double>(io_budget_bytes_per_sec);
    const double est_write = static_cast<double>(checkpoint_size_bytes) / effective_write_bps;
    const double overhead_bound = est_write / target_overhead_ratio;
    const double floor_seconds = (std::max)(io_bound, overhead_bound);

    CheckpointPlan p;
    p.io_bound_seconds = io_bound;
    p.overhead_bound_seconds = overhead_bound;
    p.time_budget_seconds = max_lost_work_seconds;
    p.estimated_write_seconds = est_write;
    if (max_lost_work_seconds >= floor_seconds) {
      p.interval_seconds = max_lost_work_seconds;
      p.constrained_by_io_or_overhead = false;
    } else {
      p.interval_seconds = floor_seconds;
      p.constrained_by_io_or_overhead = true;
    }
    p.max_lost_work_seconds = p.interval_seconds;
    p.expected_overhead_ratio =
        p.interval_seconds > 0.0 ? (est_write / p.interval_seconds) : 0.0;
    return p;
  }
};

}  // namespace gnfs
