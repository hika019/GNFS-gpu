#pragma once
#include "core.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace gnfs {

// FNV-1a of p,mod,r,projective as four little-endian uint32 fields, in root order.
inline U fb_roots_hash(const std::vector<FBRoot>& rs) {
  U h = 14695981039346656037ull;
  for (const auto& z : rs) {
    for (V v : {z.p, z.mod, z.r, z.projective}) {
      for (unsigned b = 0; b < 32; b += 8) {
        h ^= (v >> b) & 255u;
        h *= 1099511628211ull;
      }
    }
  }
  return h;
}

// Self-contained RFC 6234 SHA-256 implementation.
class Sha256 {
 public:
  Sha256() { reset(); }

  void reset() {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    buf_len_ = 0;
    total_bytes_ = 0;
  }

  void update(const void* data, size_t len) {
    if (!data || len == 0) return;
    const auto* bytes = static_cast<const uint8_t*>(data);
    total_bytes_ += len;
    if (buf_len_ > 0) {
      size_t need = 64 - buf_len_;
      if (len < need) {
        std::memcpy(buf_ + buf_len_, bytes, len);
        buf_len_ += len;
        return;
      }
      std::memcpy(buf_ + buf_len_, bytes, need);
      compress(buf_);
      bytes += need;
      len -= need;
      buf_len_ = 0;
    }
    while (len >= 64) {
      compress(bytes);
      bytes += 64;
      len -= 64;
    }
    if (len > 0) {
      std::memcpy(buf_, bytes, len);
      buf_len_ = len;
    }
  }

  std::array<uint8_t, 32> finish() {
    uint64_t total_bits = total_bytes_ * 8u;
    buf_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
      std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
      compress(buf_);
      buf_len_ = 0;
    }
    std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
    for (int i = 0; i < 8; ++i) {
      buf_[56 + i] = static_cast<uint8_t>((total_bits >> (56 - 8 * i)) & 0xffu);
    }
    compress(buf_);
    std::array<uint8_t, 32> digest{};
    for (int i = 0; i < 8; ++i) {
      digest[4 * i + 0] = static_cast<uint8_t>((state_[i] >> 24) & 0xffu);
      digest[4 * i + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xffu);
      digest[4 * i + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xffu);
      digest[4 * i + 3] = static_cast<uint8_t>(state_[i] & 0xffu);
    }
    return digest;
  }

 private:
  static inline uint32_t rotr(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32u - n));
  }

  void compress(const uint8_t block[64]) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (uint32_t(block[4 * i + 0]) << 24) |
             (uint32_t(block[4 * i + 1]) << 16) |
             (uint32_t(block[4 * i + 2]) << 8) |
             uint32_t(block[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ ((~e) & g);
      uint32_t temp1 = h + S1 + ch + K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t temp2 = S0 + maj;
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
  uint8_t buf_[64]{};
  size_t buf_len_ = 0;
  uint64_t total_bytes_ = 0;
};

inline std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) {
  Sha256 h;
  h.update(data, len);
  return h.finish();
}

inline std::string hex_digest(const std::array<uint8_t, 32>& digest) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(64);
  for (uint8_t b : digest) {
    out.push_back(kHex[(b >> 4) & 0xfu]);
    out.push_back(kHex[b & 0xfu]);
  }
  return out;
}

namespace fb_cache_detail {

inline void put_le32(uint8_t* dst, uint32_t v) {
  dst[0] = static_cast<uint8_t>(v & 0xffu);
  dst[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
  dst[2] = static_cast<uint8_t>((v >> 16) & 0xffu);
  dst[3] = static_cast<uint8_t>((v >> 24) & 0xffu);
}

inline void put_le64(uint8_t* dst, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    dst[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
  }
}

inline uint32_t get_le32(const uint8_t* src) {
  return uint32_t(src[0]) | (uint32_t(src[1]) << 8) |
         (uint32_t(src[2]) << 16) | (uint32_t(src[3]) << 24);
}

inline uint64_t get_le64(const uint8_t* src) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= uint64_t(src[i]) << (8 * i);
  }
  return v;
}

inline void feed_u32(Sha256& h, uint32_t v) {
  uint8_t b[4];
  put_le32(b, v);
  h.update(b, sizeof(b));
}

inline void feed_u64(Sha256& h, uint64_t v) {
  uint8_t b[8];
  put_le64(b, v);
  h.update(b, sizeof(b));
}

inline void feed_str(Sha256& h, const std::string& s) {
  feed_u64(h, static_cast<uint64_t>(s.size()));
  h.update(s.data(), s.size());
}

inline constexpr char kMagic[8] = {'G', 'N', 'F', 'S', 'F', 'B', 'C', '1'};
inline constexpr uint32_t kFormatVersion = 1u;
inline constexpr uint32_t kHeaderBytes = 120u;
inline constexpr size_t kRootBytes = 16u;
inline constexpr size_t kChunkRoots = 4096u;

}  // namespace fb_cache_detail

enum class FbCacheStatus { Disabled, Hit, Miss, Corrupt };

inline const char* fb_cache_status_name(FbCacheStatus status) {
  switch (status) {
    case FbCacheStatus::Disabled: return "disabled";
    case FbCacheStatus::Hit: return "hit";
    case FbCacheStatus::Miss: return "miss";
    case FbCacheStatus::Corrupt: return "corrupt";
  }
  return "disabled";
}

inline std::array<uint8_t, 32> fb_cache_key(
    V degree,
    const std::string& g0_str,
    const std::string& g1_str,
    const std::vector<std::string>& coeff_strs,
    V B,
    V powerlimit) {
  Sha256 h;
  fb_cache_detail::feed_str(h, "GNFS_FB_CACHE_V1");
  fb_cache_detail::feed_u32(h, static_cast<uint32_t>(sizeof(FBRoot)));
  fb_cache_detail::feed_u32(h, 1u);  // little-endian serialized layout
  fb_cache_detail::feed_u32(h, B);
  fb_cache_detail::feed_u32(h, powerlimit);
  fb_cache_detail::feed_u32(h, degree);
  fb_cache_detail::feed_str(h, g0_str);
  fb_cache_detail::feed_str(h, g1_str);
  fb_cache_detail::feed_u64(h, static_cast<uint64_t>(coeff_strs.size()));
  for (const auto& c : coeff_strs) {
    fb_cache_detail::feed_str(h, c);
  }
  return h.finish();
}

inline std::filesystem::path fb_cache_path(
    const std::filesystem::path& dir,
    const std::array<uint8_t, 32>& key) {
  return dir / ("fb-" + hex_digest(key).substr(0, 32) + ".bin");
}

inline FbCacheStatus load_fb_cache(
    const std::filesystem::path& dir,
    const std::array<uint8_t, 32>& key,
    V B,
    V powerlimit,
    std::array<std::vector<FBRoot>, 2>& out) {
  out[0].clear();
  out[1].clear();
  auto fail = [&]() {
    out[0].clear();
    out[1].clear();
    return FbCacheStatus::Corrupt;
  };
  try {
    const auto path = fb_cache_path(dir, key);
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
      return FbCacheStatus::Miss;
    }
    if (!std::filesystem::is_regular_file(path, ec) || ec) {
      return fail();
    }
    const uintmax_t file_size = std::filesystem::file_size(path, ec);
    if (ec || file_size < fb_cache_detail::kHeaderBytes) {
      return fail();
    }
    std::ifstream in(path, std::ios::binary);
    if (!in) return fail();

    uint8_t hdr[fb_cache_detail::kHeaderBytes];
    in.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
    if (!in || in.gcount() != static_cast<std::streamsize>(sizeof(hdr))) {
      return fail();
    }
    if (std::memcmp(hdr, fb_cache_detail::kMagic, 8) != 0) return fail();
    const uint32_t version = fb_cache_detail::get_le32(hdr + 8);
    const uint32_t header_bytes = fb_cache_detail::get_le32(hdr + 12);
    if (version != fb_cache_detail::kFormatVersion ||
        header_bytes != fb_cache_detail::kHeaderBytes) {
      return fail();
    }
    if (std::memcmp(hdr + 16, key.data(), 32) != 0) return fail();
    const uint32_t file_B = fb_cache_detail::get_le32(hdr + 48);
    const uint32_t file_powerlimit = fb_cache_detail::get_le32(hdr + 52);
    if (file_B != B || file_powerlimit != powerlimit) return fail();

    const uint64_t count0 = fb_cache_detail::get_le64(hdr + 56);
    const uint64_t count1 = fb_cache_detail::get_le64(hdr + 64);
    const uint64_t fb_hash0 = fb_cache_detail::get_le64(hdr + 72);
    const uint64_t fb_hash1 = fb_cache_detail::get_le64(hdr + 80);
    std::array<uint8_t, 32> expected_payload_sha{};
    std::memcpy(expected_payload_sha.data(), hdr + 88, 32);

    const uint64_t max_roots =
        (std::numeric_limits<uint64_t>::max() - fb_cache_detail::kHeaderBytes) /
        fb_cache_detail::kRootBytes;
    if (count0 > max_roots || count1 > max_roots - count0) return fail();
    const uint64_t expected_size =
        fb_cache_detail::kHeaderBytes + (count0 + count1) * fb_cache_detail::kRootBytes;
    if (static_cast<uint64_t>(file_size) != expected_size) return fail();
    if (count0 > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) ||
        count1 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      return fail();
    }

    out[0].reserve(static_cast<size_t>(count0));
    out[1].reserve(static_cast<size_t>(count1));
    Sha256 payload_hasher;
    std::vector<uint8_t> buf(fb_cache_detail::kChunkRoots * fb_cache_detail::kRootBytes);
    auto read_side = [&](std::vector<FBRoot>& dst, uint64_t count) -> bool {
      uint64_t remaining = count;
      while (remaining > 0) {
        const size_t batch = static_cast<size_t>(
            std::min<uint64_t>(remaining, fb_cache_detail::kChunkRoots));
        const size_t nbytes = batch * fb_cache_detail::kRootBytes;
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(nbytes));
        if (!in || in.gcount() != static_cast<std::streamsize>(nbytes)) {
          return false;
        }
        payload_hasher.update(buf.data(), nbytes);
        for (size_t i = 0; i < batch; ++i) {
          const uint8_t* p = buf.data() + i * fb_cache_detail::kRootBytes;
          dst.push_back(FBRoot{
              fb_cache_detail::get_le32(p + 0),
              fb_cache_detail::get_le32(p + 4),
              fb_cache_detail::get_le32(p + 8),
              fb_cache_detail::get_le32(p + 12)});
        }
        remaining -= batch;
      }
      return true;
    };
    if (!read_side(out[0], count0) || !read_side(out[1], count1)) {
      return fail();
    }
    if (in.peek() != std::char_traits<char>::eof()) {
      return fail();
    }
    if (payload_hasher.finish() != expected_payload_sha) {
      return fail();
    }
    if (fb_roots_hash(out[0]) != fb_hash0 || fb_roots_hash(out[1]) != fb_hash1) {
      return fail();
    }
    return FbCacheStatus::Hit;
  } catch (...) {
    return fail();
  }
}

inline bool save_fb_cache(
    const std::filesystem::path& dir,
    const std::array<uint8_t, 32>& key,
    V B,
    V powerlimit,
    const std::array<std::vector<FBRoot>, 2>& fb) {
  std::filesystem::path tmp;
  auto cleanup_tmp = [&]() {
    if (!tmp.empty()) {
      std::error_code ec;
      std::filesystem::remove(tmp, ec);
    }
  };
  try {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) return false;

    const auto target = fb_cache_path(dir, key);
    const uint64_t count0 = static_cast<uint64_t>(fb[0].size());
    const uint64_t count1 = static_cast<uint64_t>(fb[1].size());
    const uint64_t hash0 = fb_roots_hash(fb[0]);
    const uint64_t hash1 = fb_roots_hash(fb[1]);

    // First pass over memory to compute exact payload SHA-256.
    Sha256 payload_hasher;
    std::vector<uint8_t> buf(fb_cache_detail::kChunkRoots * fb_cache_detail::kRootBytes);
    auto serialize_chunk = [&](const std::vector<FBRoot>& src, size_t offset, size_t batch) {
      for (size_t i = 0; i < batch; ++i) {
        const auto& z = src[offset + i];
        uint8_t* p = buf.data() + i * fb_cache_detail::kRootBytes;
        fb_cache_detail::put_le32(p + 0, z.p);
        fb_cache_detail::put_le32(p + 4, z.mod);
        fb_cache_detail::put_le32(p + 8, z.r);
        fb_cache_detail::put_le32(p + 12, z.projective);
      }
      return batch * fb_cache_detail::kRootBytes;
    };
    for (int side = 0; side < 2; ++side) {
      const auto& vec = fb[side];
      for (size_t off = 0; off < vec.size(); off += fb_cache_detail::kChunkRoots) {
        const size_t batch = std::min(fb_cache_detail::kChunkRoots, vec.size() - off);
        const size_t nbytes = serialize_chunk(vec, off, batch);
        payload_hasher.update(buf.data(), nbytes);
      }
    }
    const auto payload_sha = payload_hasher.finish();

    uint8_t hdr[fb_cache_detail::kHeaderBytes];
    std::memcpy(hdr + 0, fb_cache_detail::kMagic, 8);
    fb_cache_detail::put_le32(hdr + 8, fb_cache_detail::kFormatVersion);
    fb_cache_detail::put_le32(hdr + 12, fb_cache_detail::kHeaderBytes);
    std::memcpy(hdr + 16, key.data(), 32);
    fb_cache_detail::put_le32(hdr + 48, B);
    fb_cache_detail::put_le32(hdr + 52, powerlimit);
    fb_cache_detail::put_le64(hdr + 56, count0);
    fb_cache_detail::put_le64(hdr + 64, count1);
    fb_cache_detail::put_le64(hdr + 72, hash0);
    fb_cache_detail::put_le64(hdr + 80, hash1);
    std::memcpy(hdr + 88, payload_sha.data(), 32);

    static std::atomic<uint64_t> seq{0};
    const auto ns = static_cast<uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    std::mt19937_64 rng(ns ^ (seq.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull) ^
                        reinterpret_cast<std::uintptr_t>(&buf));
    tmp = target;
    tmp += "." + std::to_string(ns) + "." + std::to_string(rng()) + ".tmp";

    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) {
      cleanup_tmp();
      return false;
    }
    out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
    for (int side = 0; side < 2 && out; ++side) {
      const auto& vec = fb[side];
      for (size_t off = 0; off < vec.size() && out; off += fb_cache_detail::kChunkRoots) {
        const size_t batch = std::min(fb_cache_detail::kChunkRoots, vec.size() - off);
        const size_t nbytes = serialize_chunk(vec, off, batch);
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(nbytes));
      }
    }
    out.flush();
    out.close();
    if (!out) {
      cleanup_tmp();
      return false;
    }

    std::filesystem::rename(tmp, target, ec);
    if (ec) {
      std::error_code rm_ec;
      std::filesystem::remove(target, rm_ec);
      ec.clear();
      std::filesystem::rename(tmp, target, ec);
      if (ec) {
        cleanup_tmp();
        return false;
      }
    }
    return true;
  } catch (...) {
    cleanup_tmp();
    return false;
  }
}

}  // namespace gnfs
