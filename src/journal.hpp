#pragma once
#include "filter.hpp"
#include "math_core.hpp"
#include "shard_writer.hpp"
#include "verification.hpp"
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gnfs {

// Append-only local journal. One complete newline-terminated record per tile;
// an interrupted final record is discarded on resume. No claim of fsync/power-loss durability.
struct Journal {
  std::filesystem::path path;
  std::string header;
  U next = 0;
  std::vector<Rel> rs;
  std::ofstream out;

  Journal(std::string name, std::string fingerprint, const Polynomial& f)
      : path(name), header(std::move(fingerprint)) {
    if (name.empty()) return;
    if (std::filesystem::exists(path) && std::filesystem::file_size(path) > 0) {
      std::ifstream in(path, std::ios::binary);
      std::string line;
      if (!std::getline(in, line) || line != header || in.eof())
        throw std::runtime_error("checkpoint settings mismatch or incomplete header");
      auto good = in.tellg();
      while (std::getline(in, line)) {
        if (in.eof()) break;
        std::istringstream rec(line);
        U index, count;
        if (!(rec >> index >> count) || index != next)
          throw std::runtime_error("checkpoint record index mismatch");
        for (U i = 0; i < count; i++) {
          Rel r;
          size_t n;
          if (!(rec >> r.c.a >> r.c.b >> n))
            throw std::runtime_error("bad checkpoint relation");
          r.c.pos = 0;
          r.rat = norm(f, r.c, 0);
          for (size_t j = 0; j < n; j++) {
            std::string tok;
            FactorKey k;
            if (!(rec >> tok) || !parse_factor_key(tok, k))
              throw std::runtime_error("bad checkpoint parity");
            r.odd.push_back(k);
          }
          if (!std::is_sorted(r.odd.begin(), r.odd.end()) ||
              std::adjacent_find(r.odd.begin(), r.odd.end()) != r.odd.end())
            throw std::runtime_error("bad checkpoint parity ordering");
          rs.push_back(std::move(r));
        }
        std::string extra;
        if (rec >> extra) throw std::runtime_error("bad checkpoint record trailing content");
        next++;
        good = in.tellg();
      }
      in.close();
      std::filesystem::resize_file(path, static_cast<uintmax_t>(good));
    } else {
      std::ofstream init(path, std::ios::binary | std::ios::trunc);
      init << header << '\n';
      if (!init) throw std::runtime_error("checkpoint header write failed");
    }
    out.open(path, std::ios::binary | std::ios::app);
    if (!out) throw std::runtime_error("checkpoint open failed");
  }

  void commit(U i, size_t first) {
    if (path.empty()) return;
    if (i != next) throw std::logic_error("checkpoint order");
    out << i << ' ' << rs.size() - first;
    for (size_t j = first; j < rs.size(); j++) {
      auto& r = rs[j];
      out << ' ' << r.c.a << ' ' << r.c.b << ' ' << r.odd.size();
      for (auto& k : r.odd) out << ' ' << k;
    }
    out << '\n';
    out.flush();
    if (!out) throw std::runtime_error("checkpoint write failed");
    next++;
  }
};

// Thin adapter bridging verified Rel vectors to AsyncShardWriter's ShardRelation records.
struct ShardWriter {
  AsyncShardWriter writer;

  explicit ShardWriter(const std::string& name, const std::string& fingerprint, bool geometric,
                       bool async_mode = true)
      : writer(name, fingerprint, geometric, async_mode) {}

  std::filesystem::path path(U i) const { return writer.path(i); }
  bool done(U i) const { return writer.done(i); }

  void commit(U i, U q, U r, Tile t, const std::vector<Rel>& rels, double secs) {
    if (!writer.enabled()) return;
    std::vector<ShardRelation> out;
    out.reserve(rels.size());
    for (const auto& rel : rels) {
      out.push_back(ShardRelation{rel.c.a, rel.c.b, rel.factors});
    }
    writer.commit(i, q, r, t, std::move(out), secs);
  }

  void flush() { writer.flush(); }
  U written_shards() const { return writer.written_shards(); }
  U written_relations() const { return writer.written_relations(); }
  size_t queue_peak() const { return writer.queue_peak(); }
  double writer_seconds() const { return writer.writer_seconds(); }
};

}  // namespace gnfs
