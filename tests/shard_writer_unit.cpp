#include "src/shard_writer.hpp"
#include <atomic>
#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

static std::string read_file(const fs::path& p) {
  std::ifstream in(p, std::ios::binary);
  assert(in.is_open());
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

int main() {
  using namespace gnfs;
  auto base = fs::temp_directory_path() /
              ("gnfs_shard_writer_test_" +
               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::remove_all(base);

  // 1. Exact raw-v2 manifest & byte-for-byte shard format compatibility.
  {
    auto dir = base / "raw_v2";
    const std::string fp = "GNFS031 12345 settings";
    AsyncShardWriter writer(dir.string(), fp, /*geometric=*/false, /*async_mode=*/true, /*max_queue=*/8);
    assert(writer.enabled());
    assert(!writer.done(0));
    Tile t{1, 2, 0, 1, -16, 1, 32, 8};
    ShardRelation r0{10, 3, {{{2, 5, 11}, {3, 0x1a}}}};
    ShardRelation r1{-7, 1, {{{}, {0x101}}}};
    writer.commit(0, 101, 7, t, {r0, r1}, 0.5);
    writer.commit(1, 101, 7, t, {}, 0.0);
    writer.flush();

    assert(writer.done(0));
    assert(writer.done(1));
    assert(!writer.done(2));
    assert(writer.written_shards() == 2);
    assert(writer.written_relations() == 2);
    assert(read_file(dir / "manifest.txt") == fp + " raw-v2\n");

    std::string expected0 =
        "# GNFS-GPU tile 0 q=101 root=7 a0=1 b0=0 a1=2 b1=1 lo=-16 j0=1 w=32 h=8\n"
        "10,3:2,5,b:3,1a\n"
        "-7,1::101\n"
        "# Total 2 reports [0.25s/r, 2r/sq]\n";
    assert(read_file(dir / "tile-0.rels") == expected0);

    std::string expected1 =
        "# GNFS-GPU tile 1 q=101 root=7 a0=1 b0=0 a1=2 b1=1 lo=-16 j0=1 w=32 h=8\n"
        "# Total 0 reports [0s/r, 0r/sq]\n";
    assert(read_file(dir / "tile-1.rels") == expected1);

    // No leftover .tmp files after flush.
    assert(!fs::exists(dir / "tile-0.rels.tmp"));
    assert(!fs::exists(dir / "tile-1.rels.tmp"));

    // Heuristic dedup must be rejected against an existing raw-v2 directory.
    bool rejected = false;
    try {
      AsyncShardWriter bad(dir.string(), fp, /*geometric=*/true);
    } catch (const std::runtime_error&) {
      rejected = true;
    }
    assert(rejected);

    // Resume into same raw-v2 directory with exact mode must succeed.
    AsyncShardWriter resumed(dir.string(), fp, /*geometric=*/false);
    assert(resumed.done(0));
    assert(resumed.done(1));

    // Settings mismatch must be rejected.
    bool mismatch = false;
    try {
      AsyncShardWriter bad(dir.string(), "GNFS031 99999 different", /*geometric=*/false);
    } catch (const std::runtime_error&) {
      mismatch = true;
    }
    assert(mismatch);
  }

  // 2. Crash safety: leftover .tmp file is NOT treated as done().
  {
    auto dir = base / "crash_tmp";
    const std::string fp = "GNFS031 12345 crash";
    AsyncShardWriter writer(dir.string(), fp, false);
    {
      std::ofstream partial(dir / "tile-5.rels.tmp", std::ios::binary | std::ios::trunc);
      partial << "# partial interrupted write\n";
    }
    assert(!writer.done(5));
    Tile t{1, 0, 0, 1, -4, 1, 8, 4};
    writer.commit(5, 13, 2, t, {}, 0.1);
    writer.flush();
    assert(writer.done(5));
    assert(!fs::exists(dir / "tile-5.rels.tmp"));
  }

  // 3. Backpressure & high-throughput async writes (many tiles with tiny queue).
  {
    auto dir = base / "backpressure";
    const std::string fp = "GNFS031 12345 bp";
    std::atomic<int> writes{0};
    AsyncShardWriter writer(
        dir.string(), fp, false, true, /*max_queue=*/4,
        [&](const fs::path& p, const std::string& payload) {
          writes.fetch_add(1, std::memory_order_relaxed);
          auto tmp = p;
          tmp += ".tmp";
          std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
          assert(out.is_open());
          out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
          out.close();
          assert(out.good());
          fs::rename(tmp, p);
        });
    Tile t{1, 0, 0, 1, -4, 1, 8, 4};
    constexpr U N = 64;
    for (U i = 0; i < N; ++i) {
      writer.commit(i, 17, 3, t, {ShardRelation{I(i), 1, {{{2}, {3}}}}}, 0.01);
    }
    writer.flush();
    assert(writes.load() == int(N));
    assert(writer.written_shards() == N);
    assert(writer.written_relations() == N);
    assert(writer.queue_peak() <= 4);
    for (U i = 0; i < N; ++i) {
      assert(writer.done(i));
    }
  }

  // 4. Error propagation: background write failure is rethrown on flush().
  {
    auto dir = base / "io_error";
    const std::string fp = "GNFS031 12345 err";
    AsyncShardWriter writer(
        dir.string(), fp, false, true, /*max_queue=*/8,
        [](const fs::path& p, const std::string&) {
          if (p.filename() == "tile-2.rels") {
            throw std::runtime_error("simulated disk full");
          }
        });
    Tile t{1, 0, 0, 1, -4, 1, 8, 4};
    writer.commit(0, 11, 1, t, {}, 0.0);
    writer.commit(1, 11, 1, t, {}, 0.0);
    writer.commit(2, 11, 1, t, {}, 0.0);
    bool got_error = false;
    try {
      writer.flush();
    } catch (const std::runtime_error& e) {
      got_error = std::string(e.what()).find("simulated disk full") != std::string::npos;
    }
    assert(got_error);
    assert(!writer.done(2));

    // Subsequent commits must also surface the failure instead of silently succeeding.
    bool commit_failed = false;
    try {
      writer.commit(3, 11, 1, t, {}, 0.0);
    } catch (const std::runtime_error&) {
      commit_failed = true;
    }
    assert(commit_failed);
  }

  // 5. Disabled writer (empty directory) is a no-op.
  {
    AsyncShardWriter noop("", "fp", false);
    assert(!noop.enabled());
    assert(!noop.done(0));
    Tile t{1, 0, 0, 1, 0, 1, 8, 4};
    noop.commit(0, 1, 0, t, {}, 0.0);
    noop.flush();
    assert(noop.written_shards() == 0);
  }

  fs::remove_all(base);
  std::cout << "shard_writer_unit OK\n";
  return 0;
}
