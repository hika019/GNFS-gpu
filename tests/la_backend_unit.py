"""End-to-end CPU tests for LA backend separation (#29) and Msieve LA/sqrt hardening (#35).

Covers:
  1. #29 Identical-matrix equivalence: build a real GNFS matrix via gnfs_cpu + Msieve -nc1,
     solve the IDENTICAL job.dat.mat with BOTH NativeGaussOracle AND MsieveLanczosBackend,
     verify both pass independent M*v == 0 with rank > 0, compare metrics, feed BOTH
     dependency files into Msieve -nc3 sqrt and verify prod(factors) == N, and validate
     ADR-0003 GNFSGF2M v1 round-trip + FNV-1a corruption detection.
  2. #35 Non-monic polynomial (c_d > 1, Y1 > 1) & algebraic sqrt congruence X^2 == Y^2 (mod N):
     sieve with gnfs_cpu, run Msieve -nc1/-nc2/-nc3, verify Av == 0 and prod(factors) == N,
     independently compute the algebraic square root gamma(y) in Z[y]/(f_hat(y)) via q-adic
     Newton lift, verify gamma^2 == f_hat'^2 * prod(c_d*a - b*y) (mod f_hat) and X^2 == Y^2 (mod N),
     and exercise multi-dependency retry.
  3. #35 Real LA interrupt & -ncr resume: run real Msieve -nc2 with chk_interval=64,
     chk_stop_after=64, assert job.dat.chk exists and passes binary framing + manifest checks
     while job.dat.dep does NOT exist, verify tampered checkpoint is rejected, resume via
     MsieveLanczosBackend (-ncr), assert resumed == True and syndrome_zero == True, and
     verify Msieve -nc3 produces prod(factors) == N.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

from tools import checkpoint, la_backend, msieve


MSIEVE_BIN: Path | None = None
GNFS_CPU_BIN: Path | None = None


def _locate(value: str) -> Path:
    path = Path(value)
    if path.is_file():
        return path.resolve()
    from python.runfiles import runfiles
    resolved = runfiles.Create().Rlocation(value)
    if not resolved:
        raise FileNotFoundError(f'cannot locate runfile: {value}')
    return Path(resolved).resolve()


def _run(command, cwd: Path, timeout: int = 180) -> str:
    proc = subprocess.run(
        [str(c) for c in command],
        cwd=cwd,
        text=True,
        encoding='utf-8',
        errors='replace',
        capture_output=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f'command {command} exited {proc.returncode}\nSTDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-2000:]}'
        )
    return proc.stdout + proc.stderr


def _write_fb_from_poly(poly_path: Path, fb_path: Path) -> dict:
    values = {}
    for line in poly_path.read_text(encoding='ascii').splitlines():
        if ':' in line:
            k, v = map(str.strip, line.split(':', 1))
            values[k] = int(v)
    degree = max(int(k[1:]) for k in values if re.fullmatch(r'c\d+', k))
    fb = f'N {values["n"]}\nR0 {values["Y0"]}\nR1 {values["Y1"]}\n'
    fb += ''.join(f'A{i} {values[f"c{i}"]}\n' for i in range(degree + 1))
    fb_path.write_text(fb, encoding='ascii')
    return {
        'n': values['n'],
        'degree': degree,
        'y0': values['Y0'],
        'y1': values['Y1'],
        'coefficients': [values[f'c{i}'] for i in range(degree + 1)],
    }


def _collect_dedup_job_dat(rels_dir: Path, job_dat: Path, n: int) -> int:
    seen = {}
    for shard in sorted(rels_dir.glob('tile-*.rels')):
        for line in shard.read_text(encoding='ascii').splitlines():
            if not line or line.startswith('#'):
                continue
            ab = line.split(':', 1)[0]
            a_s, b_s = ab.split(',')
            key = (int(a_s), int(b_s))
            if key not in seen:
                seen[key] = line
    ordered = [seen[k] for k in sorted(seen)]
    job_dat.write_text(f'N {n}\n' + '\n'.join(ordered) + '\n', encoding='ascii')
    return len(ordered)


def _run_sqrt_and_verify(msieve_bin: Path, src_dir: Path, dep_path: Path, n: int,
                         *, extra_args: str | None = None) -> tuple[list[int], str]:
    with tempfile.TemporaryDirectory() as tmp:
        trial = Path(tmp)
        for name in ('job.dat', 'job.fb', 'job.dat.cyc'):
            shutil.copyfile(src_dir / name, trial / name)
        shutil.copyfile(dep_path, trial / 'job.dat.dep')
        cmd = [msieve_bin, '-nc3']
        if extra_args:
            cmd.append(extra_args)
        cmd.extend(['-z', '-s', 'job.dat', '-nf', 'job.fb', '-l', 'backend.log', '-t', '1', '-v', str(n)])
        out = _run(cmd, trial)
        factors, _ = msieve.parse_output(out)
        factors = msieve.complete_factors(factors, n)
        return factors, out


# ---------------------------------------------------------------------------
# Pure-Python polynomial arithmetic & q-adic Newton algebraic sqrt verifier
# ---------------------------------------------------------------------------

def _poly_trim(p: list[int]) -> list[int]:
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    return p if p else [0]


def _poly_mul_mod_f(a: list[int], b: list[int], f_monic: list[int], mod: int | None = None) -> list[int]:
    d = len(f_monic) - 1
    prod = [0] * (len(a) + len(b) - 1)
    for i, ai in enumerate(a):
        if ai:
            for j, bj in enumerate(b):
                if bj:
                    prod[i + j] += ai * bj
    # Reduce modulo monic f_monic (leading coeff == 1).
    for deg in range(len(prod) - 1, d - 1, -1):
        c = prod[deg]
        if c:
            for k in range(d):
                prod[deg - d + k] -= c * f_monic[k]
            prod[deg] = 0
    res = prod[:d]
    if mod is not None:
        res = [x % mod for x in res]
    return _poly_trim(res)


def _poly_pow_mod(base: list[int], exp: int, f_monic: list[int], mod: int) -> list[int]:
    res = [1]
    cur = [x % mod for x in base]
    while exp > 0:
        if exp & 1:
            res = _poly_mul_mod_f(res, cur, f_monic, mod)
        cur = _poly_mul_mod_f(cur, cur, f_monic, mod)
        exp >>= 1
    return res


def _poly_gcd_mod_p(a: list[int], b: list[int], p: int) -> list[int]:
    a = _poly_trim([x % p for x in a])
    b = _poly_trim([x % p for x in b])
    while b != [0]:
        inv_lc = pow(b[-1], -1, p)
        b_monic = [(x * inv_lc) % p for x in b]
        rem = list(a)
        db = len(b_monic) - 1
        while len(rem) - 1 >= db and rem != [0]:
            c = rem[-1]
            shift = len(rem) - 1 - db
            for k in range(db + 1):
                rem[shift + k] = (rem[shift + k] - c * b_monic[k]) % p
            _poly_trim(rem)
        a, b = b_monic, rem
    inv_lc = pow(a[-1], -1, p)
    return _poly_trim([(x * inv_lc) % p for x in a])


def _is_irreducible_deg3_mod_p(f_monic: list[int], p: int) -> bool:
    """Degree-3 polynomial over F_p is irreducible iff it has no root in F_p."""
    # Check gcd(x^p - x, f) == 1.
    xp = _poly_pow_mod([0, 1], p, f_monic, p)
    if len(xp) < 2:
        xp += [0] * (2 - len(xp))
    xp[1] = (xp[1] - 1) % p
    _poly_trim(xp)
    return _poly_gcd_mod_p(f_monic, xp, p) == [1]


def _find_inert_prime(f_monic: list[int], start: int = 1009) -> int:
    q = start | 1
    while True:
        # Simple primality check for small q.
        if all(q % d != 0 for d in range(3, int(math.isqrt(q)) + 1, 2)):
            if _is_irreducible_deg3_mod_p(f_monic, q):
                return q
        q += 2


def _poly_inv_mod_p(a: list[int], f_monic: list[int], p: int) -> list[int]:
    """Invert a(y) in F_p[y]/(f_monic) via Fermat: a^(p^d - 2)."""
    d = len(f_monic) - 1
    return _poly_pow_mod(a, p ** d - 2, f_monic, p)


def _poly_sqrt_mod_p(a: list[int], f_monic: list[int], p: int) -> list[int] | None:
    """Tonelli-Shanks square root in F_{p^d} = F_p[y]/(f_monic) for odd prime p."""
    d = len(f_monic) - 1
    order = p ** d - 1
    # Euler criterion: a^(order/2) == 1.
    if _poly_pow_mod(a, order // 2, f_monic, p) != [1]:
        return None
    s = 0
    q = order
    while q % 2 == 0:
        q //= 2
        s += 1
    if s == 1:
        return _poly_pow_mod(a, (q + 1) // 2, f_monic, p)
    # Find quadratic non-residue z in F_{p^d}.
    z = None
    for c0 in range(2, p):
        for c1 in range(0, min(p, 5)):
            cand = _poly_trim([c0, c1])
            if _poly_pow_mod(cand, order // 2, f_monic, p) == [p - 1]:
                z = cand
                break
        if z is not None:
            break
    assert z is not None
    c = _poly_pow_mod(z, q, f_monic, p)
    r = _poly_pow_mod(a, (q + 1) // 2, f_monic, p)
    t = _poly_pow_mod(a, q, f_monic, p)
    m = s
    while t != [1]:
        i = 1
        t2 = _poly_mul_mod_f(t, t, f_monic, p)
        while t2 != [1]:
            t2 = _poly_mul_mod_f(t2, t2, f_monic, p)
            i += 1
        b = _poly_pow_mod(c, 1 << (m - i - 1), f_monic, p)
        r = _poly_mul_mod_f(r, b, f_monic, p)
        c = _poly_mul_mod_f(b, b, f_monic, p)
        t = _poly_mul_mod_f(t, c, f_monic, p)
        m = i
    return r


def _alg_sqrt_in_z_theta(prod_poly: list[int], f_monic: list[int]) -> list[int] | None:
    """Compute exact gamma(y) in Z[y]/(f_monic) with gamma^2 == prod_poly (mod f_monic)."""
    bound = max(abs(x) for x in prod_poly)
    q = _find_inert_prime(f_monic, start=1009)
    a_mod_q = [x % q for x in prod_poly]
    if _poly_trim(list(a_mod_q)) == [0]:
        return None
    r = _poly_sqrt_mod_p(a_mod_q, f_monic, q)
    if r is None:
        return None
    # Inverse square root s = r^{-1} mod q, lift via Newton: s' = s * (3 - a * s^2) / 2 (mod Q^2).
    s = _poly_inv_mod_p(r, f_monic, q)
    mod = q
    target = 4 * max(1, math.isqrt(bound) + 1)
    while mod <= target:
        next_mod = mod * mod
        a_cur = [x % next_mod for x in prod_poly]
        s2 = _poly_mul_mod_f(s, s, f_monic, next_mod)
        as2 = _poly_mul_mod_f(a_cur, s2, f_monic, next_mod)
        three_minus = [(-x) % next_mod for x in as2]
        three_minus[0] = (three_minus[0] + 3) % next_mod
        num = _poly_mul_mod_f(s, three_minus, f_monic, next_mod)
        inv2 = (next_mod + 1) // 2  # mod is odd
        s = [(x * inv2) % next_mod for x in num]
        mod = next_mod
    gamma_mod = _poly_mul_mod_f([x % mod for x in prod_poly], s, f_monic, mod)
    half = mod // 2
    gamma = [x - mod if x > half else x for x in gamma_mod]
    # Exact verification over Z[y]/(f_monic)!
    check = _poly_mul_mod_f(gamma, gamma, f_monic, None)
    if _poly_trim(check) != _poly_trim(list(prod_poly)):
        return None
    return gamma


def _expand_msieve_dependency(directory: Path, dep_path: Path, dep_index: int) -> list[tuple[int, int]]:
    """Expand 1-based Msieve dependency index via job.dat.cyc + job.dat -> list of (a, b)."""
    # Read all relation lines in job.dat (skipping non-relation lines like 'N ...').
    relations: list[tuple[int, int]] = []
    with (directory / 'job.dat').open('r', encoding='ascii') as src:
        for line in src:
            if line and (line[0] == '-' or line[0].isdigit()):
                ab = line.split(':', 1)[0]
                a_s, b_s = ab.split(',')
                relations.append((int(a_s), int(b_s)))

    mask = 1 << (dep_index - 1)
    selected_rel_ids: list[int] = []
    with (directory / 'job.dat.cyc').open('rb') as cyc_f, dep_path.open('rb') as dep_f:
        (num_cycles,) = struct.unpack('<I', cyc_f.read(4))
        for _ in range(num_cycles):
            (num_rels,) = struct.unpack('<I', cyc_f.read(4))
            rel_ids = struct.unpack(f'<{num_rels}I', cyc_f.read(4 * num_rels))
            (dep_word,) = struct.unpack('<Q', dep_f.read(8))
            if dep_word & mask:
                selected_rel_ids.extend(rel_ids)
    # Match Msieve's nfs_read_cycles: keep exact relation multiplicity mod 2 cancellation?
    # Note: Msieve keeps every occurrence in the selected cycles (even multiplicities cancel
    # in ideal parity and square cleanly in both rational and algebraic products).
    return [relations[idx] for idx in selected_rel_ids]


def _verify_nonmonic_congruence(directory: Path, dep_path: Path, job: dict, dep_index: int) -> tuple[int, int] | None:
    """Independently compute (X, Y) mod N for a non-monic polynomial dependency and assert X^2 == Y^2 (mod N)."""
    pairs = _expand_msieve_dependency(directory, dep_path, dep_index)
    if not pairs or len(pairs) % 2 != 0:
        return None
    n = job['n']
    y0, y1 = job['y0'], job['y1']
    coeffs = job['coefficients']
    d = job['degree']
    c_d = coeffs[d]
    assert c_d > 1 and y1 > 1

    # Rational side exact product (including free relations b == 0 -> rational norm = a).
    rat_prod = 1
    num_free = 0
    for a, b in pairs:
        if b == 0:
            num_free += 1
            rat_prod *= a
        else:
            rat_prod *= (y1 * a + y0 * b)
    if num_free % 2 != 0:
        return None
    if rat_prod < 0:
        return None
    rat_root = math.isqrt(rat_prod)
    if rat_root * rat_root != rat_prod:
        return None

    # Monicized polynomial f_hat(y) = c_d^(d-1) * f(y / c_d).
    f_monic = [0] * (d + 1)
    f_monic[d] = 1
    f_monic[d - 1] = coeffs[d - 1]
    c_pow = c_d
    for i in range(d - 2, -1, -1):
        f_monic[i] = coeffs[i] * c_pow
        c_pow *= c_d

    # Exact product P(y) = f_hat'(y)^2 * prod(c_d*a - b*y) mod f_hat(y) over Z.
    def product_tree(lo: int, hi: int) -> list[int]:
        if lo == hi:
            a, b = pairs[lo]
            return _poly_trim([c_d * a, -b])
        mid = (lo + hi) // 2
        return _poly_mul_mod_f(product_tree(lo, mid), product_tree(mid + 1, hi), f_monic)

    prod_poly = product_tree(0, len(pairs) - 1)
    f_deriv = [i * f_monic[i] for i in range(1, d + 1)]
    f_deriv_sq = _poly_mul_mod_f(f_deriv, f_deriv, f_monic)
    full_poly = _poly_mul_mod_f(prod_poly, f_deriv_sq, f_monic)

    gamma = _alg_sqrt_in_z_theta(full_poly, f_monic)
    if gamma is None:
        return None

    # Evaluate homogeneous gamma(-y0 * c_d, y1) mod N (matching Msieve convert_to_integer).
    m0c = (-y0 * c_d) % n
    gamma_padded = gamma + [0] * (d - len(gamma))
    sqrt_a = 0
    m1_pow = 1
    # gamma_padded has degree <= d - 1; Horner with homogeneous y1 factor:
    # sum_{i=0}^{d-1} gamma_i * (-y0*c_d)^i * y1^(d-1-i)
    for i in range(d - 1, -1, -1):
        sqrt_a = (sqrt_a * m0c + gamma_padded[i] * m1_pow) % n
        if i > 0:
            m1_pow = (m1_pow * y1) % n

    # Evaluate homogeneous f'(-y0, y1) mod N (matching Msieve eval_poly_derivative).
    f_deriv_val = 0
    m1_pow = 1
    neg_y0 = (-y0) % n
    for i in range(d, 0, -1):
        f_deriv_val = (f_deriv_val * neg_y0 + (i * coeffs[i]) * m1_pow) % n
        if i > 1:
            m1_pow = (m1_pow * y1) % n

    x_val = (rat_root % n) * f_deriv_val % n
    x_val = x_val * pow(c_d, len(pairs) // 2 + d - 2, n) % n
    y_val = sqrt_a * pow(y1 % n, (len(pairs) - num_free) // 2, n) % n
    assert pow(x_val, 2, n) == pow(y_val, 2, n), (x_val, y_val, n)
    return x_val, y_val


class LaBackendAndHardeningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert MSIEVE_BIN is not None and GNFS_CPU_BIN is not None

    def test_1_same_matrix_oracle_vs_msieve_and_gf2m_roundtrip(self):
        """#29: Identical job.dat.mat solved by NativeGaussOracle AND MsieveLanczosBackend."""
        n = 1000000016000000063
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rels, poly = root / 'rels', root / 'job.poly'
            _run([
                GNFS_CPU_BIN, n, '--cpu', '--B', 3000, '--lp', 60000,
                '--width', 256, '--height', 128, '--q-min', 1000, '--q-max', 1400,
                '--tiles', 0, '--relation-dir', rels, '--write-poly', poly,
            ], root)
            _write_fb_from_poly(poly, root / 'job.fb')
            distinct = _collect_dedup_job_dat(rels, root / 'job.dat', n)
            self.assertGreater(distinct, 0)

            # Filter (-nc1) then initial -nc2 to build job.dat.mat.
            _run([MSIEVE_BIN, '-nc1', '-z', '-s', 'job.dat', '-nf', 'job.fb',
                  '-l', 'backend.log', '-t', '2', '-v', str(n)], root)
            build_backend = la_backend.MsieveLanczosBackend(MSIEVE_BIN, n, threads=2, allow_resume=False)
            build_res = build_backend.solve(root / 'job.dat.mat', root / 'job.dat.dep', workdir=root)
            self.assertTrue(build_res.syndrome_zero)
            self.assertGreater(build_res.rank, 0)
            self.assertGreater(build_res.rows, 0)
            self.assertGreater(build_res.cols, build_res.rows)

            mat_path = root / 'job.dat.mat'

            # Backend A: NativeGaussOracle on the IDENTICAL job.dat.mat.
            oracle = la_backend.NativeGaussOracle(max_cols=8192)
            oracle_dep = root / 'oracle.dep'
            oracle_res = oracle.solve(mat_path, oracle_dep)
            self.assertEqual(oracle_res.backend, 'native_gauss_oracle')
            self.assertTrue(oracle_res.syndrome_zero)
            self.assertGreater(oracle_res.rank, 0)
            self.assertGreater(oracle_res.nonzero_vectors, 0)
            self.assertEqual(oracle_res.matrix_sha256, build_res.matrix_sha256)
            self.assertEqual((oracle_res.rows, oracle_res.cols, oracle_res.dense_rows),
                             (build_res.rows, build_res.cols, build_res.dense_rows))
            self.assertGreater(oracle_res.fill_in_ratio, 0.0)

            # Backend B: MsieveLanczosBackend (skip_matbuild=True) on the IDENTICAL job.dat.mat.
            ms_dir = root / 'msieve_same'
            ms_dir.mkdir()
            for name in ('job.dat', 'job.fb', 'job.dat.cyc', 'job.dat.mat'):
                shutil.copyfile(root / name, ms_dir / name)
            ms_backend = la_backend.MsieveLanczosBackend(
                MSIEVE_BIN, n, threads=2, skip_matbuild=True, allow_resume=False
            )
            ms_dep = ms_dir / 'job.dat.dep'
            ms_res = ms_backend.solve(ms_dir / 'job.dat.mat', ms_dep, workdir=ms_dir)
            self.assertEqual(ms_res.backend, 'msieve_lanczos')
            self.assertTrue(ms_res.syndrome_zero)
            self.assertGreater(ms_res.rank, 0)
            self.assertEqual(ms_res.matrix_sha256, oracle_res.matrix_sha256)
            self.assertEqual((ms_res.rows, ms_res.cols), (oracle_res.rows, oracle_res.cols))

            # Feed BOTH dependency files into Msieve -nc3 sqrt -> prod(factors) == N.
            for label, dep in (('oracle', oracle_dep), ('msieve', ms_dep)):
                with self.subTest(backend=label):
                    factors, out = _run_sqrt_and_verify(MSIEVE_BIN, root, dep, n)
                    self.assertTrue(msieve.verified_factors(factors, n), (label, factors, out))

            # ADR-0003 GNFSGF2M v1 binary round-trip + FNV-1a corruption integrity check.
            gf2m_path = root / 'matrix.gf2m'
            exp = la_backend.export_gnfs_gf2m(mat_path, gf2m_path)
            loaded = la_backend.read_gnfs_gf2m(gf2m_path)
            orig = la_backend.read_msieve_matrix(mat_path)
            self.assertEqual((loaded['rows'], loaded['cols'], loaded['nnz']),
                             (orig['rows'], orig['cols'], orig['nnz']))
            self.assertEqual(loaded['fnv1a_tag'], exp['fnv1a_tag'])
            # Reconstruct columns from CSR rows and verify bit-for-bit equality.
            rebuilt_cols = [[] for _ in range(loaded['cols'])]
            offsets = loaded['row_offsets']
            col_idx = loaded['col_indices']
            for r in range(loaded['rows']):
                for k in range(offsets[r], offsets[r + 1]):
                    rebuilt_cols[col_idx[k]].append(r)
            self.assertEqual(rebuilt_cols, orig['columns'])

            # Flip 1 bit in payload -> FNV-1a checksum MUST fail.
            corrupt = bytearray(gf2m_path.read_bytes())
            corrupt[40] ^= 0x01
            corrupt_path = root / 'matrix_corrupt.gf2m'
            corrupt_path.write_bytes(bytes(corrupt))
            with self.assertRaisesRegex(ValueError, 'FNV-1a checksum mismatch'):
                la_backend.read_gnfs_gf2m(corrupt_path)

    def test_2_nonmonic_polynomial_sqrt_congruence_and_multi_dep_retry(self):
        """#35: Non-monic c_d > 1 & Y1 > 1 full pipeline + exact X^2 == Y^2 (mod N) check."""
        # N = 100000007 * 100000037 = 10000004400000259 (54-bit semiprime)
        # g(x) = 2*x - 149381  (Y1 = 2 > 1)
        # f(x) = 3*x^3 - 4*x^2 + 23199*x - 39219  (c3 = 3 > 1, irreducible over Q)
        # Exact identity: F(149381, 2) = 3*149381^3 - 4*2*149381^2 + 23199*4*149381 - 39219*8 = N.
        n = 10000004400000259
        y0, y1 = -149381, 2
        coeffs = [-39219, 23199, -4, 3]
        assert sum(c * ((-y0) ** i) * (y1 ** (3 - i)) for i, c in enumerate(coeffs)) == n

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            poly = root / 'nonmonic.poly'
            poly.write_text(
                f'n: {n}\nY0: {y0}\nY1: {y1}\n'
                f'c0: {coeffs[0]}\nc1: {coeffs[1]}\nc2: {coeffs[2]}\nc3: {coeffs[3]}\n',
                encoding='ascii',
            )
            rels = root / 'rels'
            _run([
                GNFS_CPU_BIN, n, '--cpu', '--poly-file', poly,
                '--B', 3000, '--lp', 60000, '--width', 256, '--height', 128,
                '--q-min', 1000, '--q-max', 1450, '--tiles', 0, '--relation-dir', rels,
            ], root)
            job = _write_fb_from_poly(poly, root / 'job.fb')
            self.assertEqual(job['y1'], 2)
            self.assertEqual(job['coefficients'][-1], 3)
            distinct = _collect_dedup_job_dat(rels, root / 'job.dat', n)
            self.assertGreater(distinct, 0)

            _run([MSIEVE_BIN, '-nc1', '-z', '-s', 'job.dat', '-nf', 'job.fb',
                  '-l', 'backend.log', '-t', '2', '-v', str(n)], root)
            la_res = la_backend.MsieveLanczosBackend(MSIEVE_BIN, n, threads=2, allow_resume=False).solve(
                root / 'job.dat.mat', root / 'job.dat.dep', workdir=root
            )
            self.assertTrue(la_res.syndrome_zero)
            self.assertGreater(la_res.rank, 0)

            # Verify Msieve -nc3 factors N with the non-monic polynomial.
            factors, sqrt_out = _run_sqrt_and_verify(MSIEVE_BIN, root, root / 'job.dat.dep', n)
            self.assertTrue(msieve.verified_factors(factors, n), (factors, sqrt_out))
            self.assertEqual(sorted(factors), [100000007, 100000037])

            # Multi-dependency retry check: test dep_first=2 dep_last=64 also factors N cleanly.
            factors_retry, retry_out = _run_sqrt_and_verify(
                MSIEVE_BIN, root, root / 'job.dat.dep', n, extra_args='dep_first=2 dep_last=64'
            )
            self.assertTrue(msieve.verified_factors(factors_retry, n), (factors_retry, retry_out))

            # Independent pure-Python non-monic algebraic square root congruence X^2 == Y^2 (mod N).
            congruences_verified = 0
            nontrivial_factors = set()
            for dep_idx in range(1, min(16, la_res.nonzero_vectors) + 1):
                xy = _verify_nonmonic_congruence(root, root / 'job.dat.dep', job, dep_idx)
                if xy is not None:
                    x_val, y_val = xy
                    self.assertEqual(pow(x_val, 2, n), pow(y_val, 2, n))
                    congruences_verified += 1
                    g = math.gcd((x_val - y_val) % n, n)
                    if 1 < g < n:
                        nontrivial_factors.add(g)
                        nontrivial_factors.add(n // g)
                    if congruences_verified >= 3 and nontrivial_factors:
                        break
            self.assertGreaterEqual(congruences_verified, 1)
            self.assertEqual(sorted(nontrivial_factors), [100000007, 100000037])

    def test_3_real_la_checkpoint_interrupt_and_ncr_resume(self):
        """#35: Real Msieve -nc2 deterministic interrupt -> .chk framing/manifest -> -ncr resume -> sqrt."""
        n = 1000000016000000063
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rels, poly = root / 'rels', root / 'job.poly'
            _run([
                GNFS_CPU_BIN, n, '--cpu', '--B', 3000, '--lp', 60000,
                '--width', 256, '--height', 128, '--q-min', 1000, '--q-max', 1400,
                '--tiles', 0, '--relation-dir', rels, '--write-poly', poly,
            ], root)
            _write_fb_from_poly(poly, root / 'job.fb')
            _collect_dedup_job_dat(rels, root / 'job.dat', n)
            _run([MSIEVE_BIN, '-nc1', '-z', '-s', 'job.dat', '-nf', 'job.fb',
                  '-l', 'backend.log', '-t', '2', '-v', str(n)], root)

            # Part A: Deterministic mid-Lanczos checkpoint + graceful stop at dim_solved >= 64.
            stop_backend = la_backend.MsieveLanczosBackend(
                MSIEVE_BIN,
                n,
                threads=2,
                chk_interval=64,
                chk_stop_after=64,
                allow_resume=False,
            )
            stop_res = stop_backend.solve(
                root / 'job.dat.mat',
                root / 'job.dat.dep',
                workdir=root,
                logfile=root / 'la_stop.log',
            )
            self.assertTrue(stop_res.checkpoint_used)
            self.assertFalse(stop_res.resumed)
            self.assertIsNone(stop_res.dep_sha256)
            self.assertFalse((root / 'job.dat.dep').exists())

            chk_path = root / 'job.dat.chk'
            mat_path = root / 'job.dat.mat'
            self.assertTrue(chk_path.is_file())
            ok_frame, reason = checkpoint.validate_msieve_chk_binary_framing(chk_path, mat_path)
            self.assertTrue(ok_frame, reason)
            la_val = checkpoint.validate_la_checkpoint(
                root,
                expected_stage='msieve_lanczos',
                expected_matrix_path=mat_path,
                expected_block_width=64,
            )
            self.assertTrue(la_val.valid, la_val.reasons)
            self.assertTrue(msieve.valid_checkpoint(root))

            # Part B: Tampering a copy of job.dat.chk or job.dat.mat must reject resume!
            tamper_dir = root / 'tamper'
            tamper_dir.mkdir()
            for fname in ('job.dat', 'job.fb', 'job.dat.cyc', 'job.dat.mat',
                          'job.dat.chk', checkpoint.LA_MANIFEST_FILENAME):
                shutil.copyfile(root / fname, tamper_dir / fname)
            corrupt_chk = bytearray((tamper_dir / 'job.dat.chk').read_bytes())
            corrupt_chk[-1] ^= 0xFF
            (tamper_dir / 'job.dat.chk').write_bytes(bytes(corrupt_chk))
            self.assertFalse(msieve.valid_checkpoint(tamper_dir))
            with self.assertRaisesRegex(ValueError, 'refusing to resume invalid Msieve LA checkpoint'):
                la_backend.MsieveLanczosBackend(MSIEVE_BIN, n, threads=2, allow_resume=True).solve(
                    tamper_dir / 'job.dat.mat', tamper_dir / 'job.dat.dep', workdir=tamper_dir
                )

            # Part C: Resume via -ncr on the intact checkpoint, verify Av == 0 and sqrt factors N.
            resume_log = root / 'la_resume.log'
            resume_backend = la_backend.MsieveLanczosBackend(
                MSIEVE_BIN, n, threads=2, allow_resume=True
            )
            resume_res = resume_backend.solve(
                mat_path, root / 'job.dat.dep', workdir=root, logfile=resume_log
            )
            self.assertTrue(resume_res.resumed)
            self.assertTrue(resume_res.checkpoint_used)
            self.assertTrue(resume_res.syndrome_zero)
            self.assertGreater(resume_res.rank, 0)
            self.assertGreater(resume_res.nonzero_vectors, 0)
            self.assertIn('restarting at iteration', resume_log.read_text(encoding='utf-8'))

            factors, sqrt_out = _run_sqrt_and_verify(MSIEVE_BIN, root, root / 'job.dat.dep', n)
            self.assertTrue(msieve.verified_factors(factors, n), (factors, sqrt_out))


def _resolve_binaries() -> list[str]:
    global MSIEVE_BIN, GNFS_CPU_BIN
    args = list(sys.argv)
    if len(args) >= 3 and not args[1].startswith('-') and not args[2].startswith('-'):
        MSIEVE_BIN = _locate(args[1])
        GNFS_CPU_BIN = _locate(args[2])
        return [args[0], *args[3:]]
    ms_env = os.environ.get('GNFS_MSIEVE_BIN')
    cpu_env = os.environ.get('GNFS_CPU_BIN')
    if ms_env and cpu_env:
        MSIEVE_BIN = Path(ms_env).resolve()
        GNFS_CPU_BIN = Path(cpu_env).resolve()
        return args
    raise SystemExit('Usage: la_backend_unit.py <msieve_bin> <gnfs_cpu_bin> [unittest args]')


if __name__ == '__main__':
    unittest.main(argv=_resolve_binaries())
