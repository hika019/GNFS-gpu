#include "src/journal.hpp"
#include "src/math_core.hpp"
#include "src/planner.hpp"
#include "src/tile_reorder.hpp"
#include "src/verification.hpp"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace gnfs;

namespace {

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
  if (_putenv_s(name, value ? value : "") != 0)
    throw std::runtime_error("failed to update environment variable");
#else
  if (value) {
    if (setenv(name, value, 1) != 0)
      throw std::runtime_error("failed to set environment variable");
  } else {
    if (unsetenv(name) != 0)
      throw std::runtime_error("failed to unset environment variable");
  }
#endif
}

struct EnvGuard {
  std::string name;
  std::optional<std::string> saved;
  explicit EnvGuard(const char* key) : name(key) {
    if (const char* v = std::getenv(key)) saved = std::string(v);
  }
  ~EnvGuard() {
    set_env_var(name.c_str(), saved ? saved->c_str() : nullptr);
  }
};

PlanConfig parse_vec(const std::vector<std::string>& args) {
  std::vector<const char*> ptrs;
  ptrs.reserve(args.size());
  for (const auto& s : args) ptrs.push_back(s.c_str());
  return parse_plan(static_cast<int>(ptrs.size()), ptrs.data());
}

template <class Ex, class Fn>
void expect_throw(Fn&& fn) {
  bool threw = false;
  try {
    fn();
  } catch (const Ex&) {
    threw = true;
  }
  assert(threw);
}

void test_math_core(const fs::path& base) {
  const Big N("1000036000099");  // 1000003 * 1000033 (40-bit)
  Polynomial f = choose(N, 3, 2000, 64, 16);
  assert(f.degree() == 3);
  assert(f.c.back() == 1);
  assert(f.g1 == 1 && f.g0 == -f.m);
  Big val = 0;
  for (size_t i = f.c.size(); i--;) val = val * f.m + f.c[i];
  assert(val == N);
  assert(witness_ok(f, 64));

  // write_polyfile / read_polyfile roundtrip and N-mismatch rejection.
  const fs::path poly_path = base / "roundtrip.poly";
  write_polyfile(poly_path.string(), f, N);
  Polynomial f2 = read_polyfile(poly_path.string(), N, 64, false);
  assert(f2.degree() == f.degree());
  assert(f2.c == f.c);
  assert(f2.g0 == f.g0 && f2.g1 == f.g1 && f2.m == f.m);
  assert(f2.skew_exp == f.skew_exp);
  expect_throw<std::runtime_error>([&] { (void)read_polyfile(poly_path.string(), N + 1, 64, false); });

  // factorbase determinism, ordering, root validity, and fb_hash stability.
  auto fb1 = factorbase(f, 200, 512);
  auto fb2 = factorbase(f, 200, 512);
  assert(!fb1[0].empty() && !fb1[1].empty());
  assert(fb1[0].size() == fb2[0].size() && fb1[1].size() == fb2[1].size());
  assert(fb_hash(fb1[0]) == fb_hash(fb2[0]));
  assert(fb_hash(fb1[1]) == fb_hash(fb2[1]));
  for (int side = 0; side < 2; ++side) {
    for (size_t i = 0; i < fb1[side].size(); ++i) {
      const auto& z = fb1[side][i];
      if (i > 0) assert(fb1[side][i - 1].mod <= z.mod);
      if (side == 0 && !z.projective) {
        assert(bm(f.g1 * Big(z.r) + f.g0, Big(z.mod)) == 0);
      }
      if (side == 1 && !z.projective) {
        assert(eval(f, z.r, z.mod) == 0);
      }
    }
  }

  // lattice skew reduction: determinant == q, congruence preserved, skew shifts aspect ratio.
  U q = 0, r = 0;
  for (U p = 1009; p < 5000; p += 2) {
    if (!prime(p)) continue;
    auto rs = roots(f, p);
    if (!rs.empty()) {
      q = p;
      r = rs.front();
      break;
    }
  }
  assert(q > 0);
  for (int skew : {0, 3, -3}) {
    Tile t = lattice(q, r, 64, 16, 1, skew);
    assert(tile_q(t) == q);
    assert(bm(Big(t.a0) - Big(r) * Big(t.b0), Big(q)) == 0);
    assert(bm(Big(t.a1) - Big(r) * Big(t.b1), Big(q)) == 0);
  }
  Tile t_pos = lattice(q, r, 64, 16, 1, 6);
  Tile t_neg = lattice(q, r, 64, 16, 1, -6);
  U max_b_pos = std::max(mag(t_pos.b0), mag(t_pos.b1));
  U max_b_neg = std::max(mag(t_neg.b0), mag(t_neg.b1));
  assert(max_b_pos <= max_b_neg);

  // layout asymmetric L0 < L1 bounds.
  Polynomial fp;
  fp.g0 = -Big("1000000000000");
  fp.g1 = 1;
  fp.m = Big("1000000000000");
  fp.c = {Big("100000000000000000000"), Big("987654321"), Big("111111111"), Big("222222222"),
          Big("333333333"), Big(1)};
  Options o;
  o.lp = 100000;
  o.k = 2;
  o.mfb0 = 64;
  o.mfb1 = 64;
  Layout l = layout(fp, lattice(0, 0, 1024, 128, 1, 0), o);
  const V L0 = spec_limbs(l.spec, 0);
  const V L1 = spec_limbs(l.spec, 1);
  assert(L0 < L1);
  assert(l.co.size() == size_t(2) * L0 + size_t(fp.degree() + 1) * L1);
  assert(l.sg.size() == size_t(2) + size_t(fp.degree() + 1));
  assert(l.bound.size() == size_t(L0) + size_t(L1));
  assert(fromlimbs(l.bound.data(), L0) == side_bound(o, 0));
  assert(fromlimbs(l.bound.data() + L0, L1) == side_bound(o, 1));

  // square_root on a small degree-3 integral model.
  Polynomial h = integral_model(f);
  P z = {Big(3), Big(-2), Big(5)};
  P A = pmul(z, z, h);
  P root;
  assert(square_root(A, h, 64, root));
  assert(pmul(root, root, h) == A);
  P neg_z = {Big(-3), Big(2), Big(-5)};
  assert(root == z || root == neg_z);
}

void test_planner() {
  // Small N defaults (<= 120 bits).
  PlanConfig small_cfg = parse_vec({"gnfs", "1000036000099"});
  assert(small_cfg.degree == 3);
  assert(small_cfg.B == 100);
  assert(small_cfg.o.lp == 1000);
  assert(small_cfg.w == 256 && small_cfg.h == 32);
  assert(small_cfg.tiles == 12);
  assert(small_cfg.q == 0 && small_cfg.qmin == 0 && small_cfg.qmax == 0);
  assert(small_cfg.la_every == 1);
  assert(small_cfg.settings_json() ==
         "{\"degree\":3,\"B\":100,\"lp\":1000,\"k\":2,\"width\":256,\"height\":32,"
         "\"q\":0,\"q_min\":0,\"q_max\":0,\"lpb0\":0,\"lpb1\":0,\"mfb0\":128,\"mfb1\":128}");

  // >200-bit parameter table lookup (75 decimal digits -> digits <= 80 row).
  const std::string n75 = "1" + std::string(74, '0');
  PlanConfig mid_cfg = parse_vec({"gnfs", n75});
  assert(mid_cfg.degree == 5);
  assert(mid_cfg.B == 300000);
  assert(mid_cfg.o.lp == (U(1) << 21));
  assert(mid_cfg.w == 2048 && mid_cfg.h == 1024);
  assert(mid_cfg.qmin == 70000 && mid_cfg.qmax == (U(1) << 21));
  assert(mid_cfg.la_every == 16);
  assert(mid_cfg.tiles == 100);

  // >150-digit large-input defaults (k=4, lpb0=38, lpb1=39).
  const std::string n155 = "1" + std::string(154, '0');
  PlanConfig big_cfg = parse_vec({"gnfs", n155});
  assert(big_cfg.o.k == 4);
  assert(big_cfg.o.lpb0 == 38 && big_cfg.o.lpb1 == 39);
  assert(big_cfg.o.lp == (U(1) << 39));
  assert(big_cfg.o.curves == 8 && big_cfg.o.ecm_b1 == 2000);

  // Fingerprint compatibility: GNFS029 (no lpb/mfb) vs GNFS031 (with lpb/mfb).
  PlanConfig legacy_cfg = parse_vec({"gnfs", "1000036000099", "--mfb0", "0", "--mfb1", "0"});
  const std::string fp29 = legacy_cfg.fingerprint("degree=3 m=10000");
  assert(fp29.rfind("GNFS029 ", 0) == 0);
  PlanConfig ext_cfg = parse_vec({"gnfs", "1000036000099", "--lpb0", "20", "--mfb0", "64"});
  const std::string fp31 = ext_cfg.fingerprint("degree=3 m=10000");
  assert(fp31.rfind("GNFS031 ", 0) == 0);
  const std::string expected_tail = " 20 0 64 128";
  assert(fp31.size() >= expected_tail.size() &&
         fp31.substr(fp31.size() - expected_tail.size()) == expected_tail);

  // Invalid flag and range rejections.
  expect_throw<std::runtime_error>([] { (void)parse_vec({"gnfs"}); });
  expect_throw<std::runtime_error>([] { (void)parse_vec({"gnfs", "abc"}); });
  expect_throw<std::runtime_error>([] { (void)parse_vec({"gnfs", "3"}); });
  expect_throw<std::runtime_error>([] { (void)parse_vec({"gnfs", "1000036000099", "--bogus"}); });
  expect_throw<std::runtime_error>([] { (void)parse_vec({"gnfs", "1000036000099", "--B"}); });
  expect_throw<std::runtime_error>(
      [] { (void)parse_vec({"gnfs", "1000036000099", "--degree", "2"}); });
  expect_throw<std::runtime_error>(
      [] { (void)parse_vec({"gnfs", "1000036000099", "--lpb0", "64"}); });
  expect_throw<std::runtime_error>(
      [] { (void)parse_vec({"gnfs", "1000036000099", "--mfb1", "129"}); });
  expect_throw<std::runtime_error>(
      [] { (void)parse_vec({"gnfs", "1000036000099", "--auto-q", "--q", "101"}); });
  expect_throw<std::runtime_error>(
      [] { (void)parse_vec({"gnfs", "1000036000099", "--sieve-only"}); });
  expect_throw<std::runtime_error>([] {
    (void)parse_vec({"gnfs", "1000036000099", "--relation-dir", "out", "--checkpoint", "ckpt"});
  });
  expect_throw<std::runtime_error>([] {
    (void)parse_vec({"gnfs", "1000036000099", "--gpu-dispatch-profile", "invalid"});
  });
  expect_throw<std::runtime_error>(
      [] { (void)parse_vec({"gnfs", "1000036000099", "--gpu-inflight", "0"}); });

  // resolve_fb_cache_dir precedence: --fb-cache > GNFS_FB_CACHE > --relation-dir.
  EnvGuard guard("GNFS_FB_CACHE");
  set_env_var("GNFS_FB_CACHE", nullptr);
  assert(parse_vec({"gnfs", "1000036000099"}).resolve_fb_cache_dir().empty());
  assert(parse_vec({"gnfs", "1000036000099", "--relation-dir", "rel_out"}).resolve_fb_cache_dir() ==
         (fs::path("rel_out") / ".fb-cache"));

  set_env_var("GNFS_FB_CACHE", "env_cache_dir");
  assert(parse_vec({"gnfs", "1000036000099", "--relation-dir", "rel_out"}).resolve_fb_cache_dir() ==
         fs::path("env_cache_dir"));
  assert(parse_vec({"gnfs", "1000036000099", "--relation-dir", "rel_out", "--fb-cache",
                    "cli_cache_dir"})
             .resolve_fb_cache_dir() == fs::path("cli_cache_dir"));
  assert(parse_vec({"gnfs", "1000036000099", "--relation-dir", "rel_out", "--fb-cache", "off"})
             .resolve_fb_cache_dir()
             .empty());

  set_env_var("GNFS_FB_CACHE", "off");
  assert(parse_vec({"gnfs", "1000036000099", "--relation-dir", "rel_out"})
             .resolve_fb_cache_dir()
             .empty());
}

void test_verification() {
  const Big N("1000036000099");
  Polynomial f = choose(N, 3, 2000, 64, 16);
  const V B = 100;
  auto fb = factorbase(f, B, 4096);
  Tile t = lattice(0, 0, 64, 16, 1, 0);
  std::array<std::vector<Entry>, 2> es{entries(fb[0], t), entries(fb[1], t)};
  Options o;
  o.lp = 1000;
  o.k = 2;
  o.all = true;
  o.rho = 10000;
  Layout l = layout(f, t, o);

  // cpu_wide + verify must match exact_relations on the tile.
  WideBatch batch = cpu_wide(t, es, o, l);
  HitLists hits = collect_hits(t, es, batch.candidates);
  auto chars = characters(f, o.lp, 8);
  const size_t res_stride = size_t(batch.res_limbs[0]) + batch.res_limbs[1];

  std::set<V> verified_positions;
  size_t good_ci = batch.candidates.size();
  bool any_full_rel = false;
  for (size_t i = 0; i < batch.candidates.size(); ++i) {
    Rel raw_rel;
    if (verify(f, t, hits, i, chars, o, batch.candidates[i],
               batch.residuals.data() + i * res_stride, raw_rel, batch, true)) {
      verified_positions.insert(batch.candidates[i].pos);
      if (good_ci == batch.candidates.size()) good_ci = i;
      Rel full_rel;
      if (verify(f, t, hits, i, chars, o, batch.candidates[i],
                 batch.residuals.data() + i * res_stride, full_rel, batch, false)) {
        assert(std::is_sorted(full_rel.odd.begin(), full_rel.odd.end()));
        assert(std::adjacent_find(full_rel.odd.begin(), full_rel.odd.end()) == full_rel.odd.end());
        any_full_rel = true;
      }
    }
  }
  std::vector<V> trial_primes;
  for (V p = 2; p <= B; ++p)
    if (prime(p)) trial_primes.push_back(p);
  auto exact_vec = exact_relations(f, t, 0, trial_primes, o);
  std::set<V> exact_positions(exact_vec.begin(), exact_vec.end());
  assert(!verified_positions.empty());
  assert(any_full_rel);
  assert(verified_positions == exact_positions);
  assert(good_ci < batch.candidates.size());

  // 1) Forged residual must throw std::logic_error.
  {
    std::vector<V> bad_res(batch.residuals.begin() + good_ci * res_stride,
                           batch.residuals.begin() + (good_ci + 1) * res_stride);
    bad_res[0] ^= 1u;
    Rel tmp;
    expect_throw<std::logic_error>([&] {
      (void)verify(f, t, hits, good_ci, chars, o, batch.candidates[good_ci], bad_res.data(), tmp,
                   batch, true);
    });
  }

  // 2) Non-coprime (a, b) must be rejected.
  {
    Candidate non_coprime{0, 2, 2};
    Rel tmp;
    assert(!verify(f, t, hits, good_ci, chars, o, non_coprime,
                   batch.residuals.data() + good_ci * res_stride, tmp, batch, true));
  }

  // 3) COF_STATUS_ARITH_ERROR must throw std::logic_error.
  {
    WideBatch err_batch = batch;
    err_batch.factor_status.assign(batch.candidates.size() * 2, COF_STATUS_FALLBACK);
    err_batch.factor_status[2 * good_ci] = COF_STATUS_ARITH_ERROR;
    Rel tmp;
    expect_throw<std::logic_error>([&] {
      (void)verify(f, t, hits, good_ci, chars, o, err_batch.candidates[good_ci],
                   err_batch.residuals.data() + good_ci * res_stride, tmp, err_batch, true);
    });
  }

  // 4a) Forged GPU cofactor product mismatch must throw std::logic_error.
  {
    WideBatch bad_prod = batch;
    bad_prod.factor_stride = 2;
    bad_prod.factor_status.assign(batch.candidates.size() * 2, COF_STATUS_FALLBACK);
    bad_prod.factors.assign(batch.candidates.size() * 4, 0);
    const Big side0_res = fromlimbs(batch.residuals.data() + good_ci * res_stride,
                                    batch.res_limbs[0]);
    const U forged_p = (side0_res == 997) ? 991 : 997;
    bad_prod.factor_status[2 * good_ci] = 1;
    bad_prod.factors[2 * good_ci * 2] = forged_p;
    Rel tmp;
    expect_throw<std::logic_error>([&] {
      (void)verify(f, t, hits, good_ci, chars, o, bad_prod.candidates[good_ci],
                   bad_prod.residuals.data() + good_ci * res_stride, tmp, bad_prod, true);
    });
  }

  // 4b) Forged composite "prime" certificate matching exact residual must be rejected.
  {
    // Choose (a, b) = (f.m + 15, 1) so rational norm = 15 (composite, <= lp).
    const I a_forge = (f.m + 15).convert_to<I>();
    Tile t_forge{1, 0, 0, 1, a_forge, 1, 1, 1};
    Candidate c_forge = point(t_forge, 0);
    assert(c_forge.a == a_forge && c_forge.b == 1);
    assert(ab(norm(f, c_forge, 0)) == 15);
    WideBatch forge_batch;
    forge_batch.points = 1;
    forge_batch.res_limbs = {1, 1};
    forge_batch.candidates = {c_forge};
    forge_batch.residuals = {15u, 1u};
    forge_batch.factor_stride = 2;
    forge_batch.factor_status = {1u, COF_STATUS_FALLBACK};
    forge_batch.factors = {15u, 0u, 0u, 0u};
    HitLists empty_hits;
    empty_hits[0].resize(1);
    empty_hits[1].resize(1);
    Rel tmp;
    assert(!verify(f, t_forge, empty_hits, 0, chars, o, c_forge, forge_batch.residuals.data(), tmp,
                   forge_batch, true));
  }

  // 5) merge_wide_batch: striped sub-tiles merge with shifted positions, CSR hits, and 32->64 widening.
  {
    auto parts = split_tile_stripes(t, 3);
    assert(parts.size() == 3);
    WideBatch merged;
    V pos_offset = 0;
    for (size_t idx = 0; idx < parts.size(); ++idx) {
      WideBatch sub = cpu_wide(parts[idx], es, o, l);
      HitLists sh = collect_hits(parts[idx], es, sub.candidates);
      sub.has_hits = true;
      for (int s = 0; s < 2; ++s) {
        sub.hit_offsets[s].push_back(0);
        for (const auto& vec : sh[s]) {
          sub.hit_primes[s].insert(sub.hit_primes[s].end(), vec.begin(), vec.end());
          sub.hit_offsets[s].push_back(sub.hit_primes[s].size());
        }
      }
      sub.factor_stride = 2;
      sub.factor_status.assign(sub.candidates.size() * 2, COF_STATUS_FALLBACK);
      if (idx == 0) {
        sub.factors_are_32 = true;
        sub.factors32.assign(sub.candidates.size() * 4, 0u);
      } else {
        sub.factors_are_32 = false;
        sub.factors.assign(sub.candidates.size() * 4, 0u);
      }
      merge_wide_batch(merged, sub, pos_offset);
      pos_offset += V(U(parts[idx].w) * parts[idx].h);
    }
    assert(merged.points == batch.points);
    assert(merged.rejected == batch.rejected);
    assert(merged.candidates.size() == batch.candidates.size());
    for (size_t i = 0; i < batch.candidates.size(); ++i) {
      assert(merged.candidates[i].pos == batch.candidates[i].pos);
      assert(merged.candidates[i].a == batch.candidates[i].a);
      assert(merged.candidates[i].b == batch.candidates[i].b);
    }
    assert(merged.residuals == batch.residuals);
    assert(!merged.factors_are_32);
    assert(merged.factors.size() == merged.candidates.size() * 4);
    check_hit_layout(merged);
    audit_wide(t, es, o, l, merged);
  }
}

void test_relation_store(const fs::path& base) {
  const Big N("1000036000099");
  Polynomial f = choose(N, 3, 2000, 64, 16);
  const std::string fp = "GNFS031 1000036000099 unit_test_journal";
  const fs::path jpath = base / "checkpoint.journal";

  // Write header + 2 tiles.
  {
    Journal j(jpath.string(), fp, f);
    assert(j.next == 0 && j.rs.empty());
    Rel r0{{0, 3, 1}, {key(0, 2, 0), key(1, 5, 1)}, norm(f, {0, 3, 1}, 0), {}};
    Rel r1{{0, 5, 2}, {key(2, 0, 0)}, norm(f, {0, 5, 2}, 0), {}};
    j.rs.push_back(r0);
    j.rs.push_back(r1);
    j.commit(0, 0);
    assert(j.next == 1);

    Rel r2{{0, -7, 3}, {key(0, 11, 0), key(3, 0, 0)}, norm(f, {0, -7, 3}, 0), {}};
    j.rs.push_back(r2);
    j.commit(1, 2);
    assert(j.next == 2);
  }

  // Reopen & verify exact Rel recovery.
  {
    Journal j(jpath.string(), fp, f);
    assert(j.next == 2);
    assert(j.rs.size() == 3);
    assert(j.rs[0].c.a == 3 && j.rs[0].c.b == 1 && j.rs[0].rat == norm(f, {0, 3, 1}, 0));
    assert(j.rs[0].odd == (std::vector<FactorKey>{key(0, 2, 0), key(1, 5, 1)}));
    assert(j.rs[1].c.a == 5 && j.rs[1].c.b == 2 && j.rs[1].odd == (std::vector<FactorKey>{key(2, 0, 0)}));
    assert(j.rs[2].c.a == -7 && j.rs[2].c.b == 3 &&
           j.rs[2].odd == (std::vector<FactorKey>{key(0, 11, 0), key(3, 0, 0)}));
  }

  // Append truncated partial line (no trailing newline) -> reopen trims tail cleanly.
  const uintmax_t clean_size = fs::file_size(jpath);
  {
    std::ofstream append(jpath, std::ios::binary | std::ios::app);
    append << "2 1 13 4 1 0:2:0";
  }
  assert(fs::file_size(jpath) > clean_size);
  {
    Journal j(jpath.string(), fp, f);
    assert(j.next == 2);
    assert(j.rs.size() == 3);
    assert(fs::file_size(jpath) == clean_size);
    Rel r3{{0, 13, 4}, {key(0, 17, 0)}, norm(f, {0, 13, 4}, 0), {}};
    j.rs.push_back(r3);
    j.commit(2, 3);
    assert(j.next == 3);
  }
  {
    Journal j(jpath.string(), fp, f);
    assert(j.next == 3 && j.rs.size() == 4);
    assert(j.rs[3].c.a == 13 && j.rs[3].c.b == 4);
  }

  // Settings mismatch must throw.
  expect_throw<std::runtime_error>([&] { Journal bad(jpath.string(), "GNFS031 mismatched", f); });

  // ShardWriter adapter commits verified Rel vector cleanly.
  {
    const fs::path sdir = base / "shards";
    ShardWriter sw(sdir.string(), fp, /*geometric=*/false, /*async_mode=*/true);
    Tile t{1, 0, 0, 1, -8, 1, 16, 4};
    Rel rel;
    rel.c = {0, 11, 3};
    rel.factors = {{{2, 5}, {3, 7}}};
    sw.commit(0, 101, 5, t, {rel}, 0.25);
    sw.flush();
    assert(sw.done(0));
    assert(sw.written_shards() == 1);
    assert(sw.written_relations() == 1);
  }
}

}  // namespace

int main() {
  const fs::path base =
      fs::temp_directory_path() /
      ("gnfs_modules_unit_" +
       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  fs::remove_all(base);
  fs::create_directories(base);

  test_math_core(base);
  test_planner();
  test_verification();
  test_relation_store(base);

  fs::remove_all(base);
  std::cout << "modules_unit ok\n";
  return 0;
}
