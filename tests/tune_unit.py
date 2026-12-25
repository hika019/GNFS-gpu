"""Unit tests for filter-yield-driven tuning and fixed-region benchmarking (PERF-11)."""
from __future__ import annotations

import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from tools import tune
from tools.finish import read_job


def _make_manifest(job_n: int = 10763, *, raw_v: str = 'raw-v2') -> str:
    # GNFS031 with all 21 FIELDS:
    # B lp k width height power q q_min q_max q_tiles chars slack all rho curves ecm_b1 ecm_b2 lpb0 lpb1 mfb0 mfb1
    return (
        f'GNFS031 {job_n} degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
        'coefficients=-5,3,-1,5, '
        f'100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 0 0 128 128 {raw_v}\n'
    )


def _factor_trial(n: int) -> list[int]:
    n = abs(n)
    out: list[int] = []
    d = 2
    while d * d <= n:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1 if d == 2 else 2
    if n > 1:
        out.append(n)
    return out


def _make_valid_relation(a: int, b: int, y0: int, y1: int, coeffs: list[int]) -> str:
    rat_norm = y1 * a + y0 * b
    alg_norm = tune.homogeneous_eval(coeffs, a, b)
    rat_hex = ','.join(f'{p:x}' for p in _factor_trial(rat_norm))
    alg_hex = ','.join(f'{p:x}' for p in _factor_trial(alg_norm))
    return f'{a},{b}:{rat_hex}:{alg_hex}'


def _write_shard(path: Path, tile_idx: int, rows: list[str], *, q: int = 0) -> None:
    header = (
        f'# GNFS-GPU tile {tile_idx} q={q} root=0 a0=1 b0=0 a1=0 b1=1 '
        'lo=-32 j0=1 w=64 h=16\n'
    )
    body = ''.join(r + '\n' for r in rows)
    footer = f'# Total {len(rows)} reports [0.00s/r, {len(rows)}r/sq]\n'
    path.write_text(header + body + footer, encoding='utf-8')


class TuneUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.ref_dir = self.root / 'ref'
        self.ref_dir.mkdir()
        self.poly_file = self.root / 'job.poly'
        self.poly_text = 'n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n'
        self.poly_file.write_text(self.poly_text, encoding='utf-8')
        (self.ref_dir / 'manifest.txt').write_text(_make_manifest(), encoding='utf-8')
        self.job = read_job(self.ref_dir, self.poly_file)
        # Valid relations for Y0=-13, Y1=2, c=[-5,3,-1,5]:
        # (2,1): rat=-9 (3,3), alg=37 (25)
        # (3,1): rat=-7 (7), alg=130 (2,5,d)
        # (1,1): rat=-11 (b), alg=2 (2)
        self.rel_a = _make_valid_relation(2, 1, -13, 2, [-5, 3, -1, 5])
        self.rel_b = _make_valid_relation(3, 1, -13, 2, [-5, 3, -1, 5])
        self.rel_c = _make_valid_relation(1, 1, -13, 2, [-5, 3, -1, 5])
        _write_shard(self.ref_dir / 'tile-0.rels', 0, [self.rel_a, self.rel_b])

        self.fake_bin = self.root / 'gnfs_after'
        self.fake_base = self.root / 'gnfs_before'
        self.fake_msieve = self.root / 'msieve_bin'
        for path in (self.fake_bin, self.fake_base, self.fake_msieve):
            path.write_text('stub', encoding='utf-8')

    # ------------------------------------------------------------------
    # 1. Mode separation: fixed-region vs yield-sweep
    # ------------------------------------------------------------------
    def test_fixed_region_rejects_all_sweep_flags(self) -> None:
        parser = tune.build_parser()
        base = [
            '--mode', 'fixed-region',
            '--binary', str(self.fake_bin),
            '--baseline-binary', str(self.fake_base),
            '--poly-file', str(self.poly_file),
            '--reference-dir', str(self.ref_dir),
            '--work-dir', str(self.root / 'w'),
        ]
        sweep_cases = [
            ['--lp-values', '300', '200'],
            ['--lpb0-values', '24', '26'],
            ['--lpb1-values', '24', '26'],
            ['--mfb0-values', '48', '56'],
            ['--mfb1-values', '48', '56'],
            ['--geometries', '4096x2048'],
            ['--fk-min-scales', '32'],
            ['--cofactor-profiles', 'fast'],
            ['--q-bands', '100:200'],
            ['--poly-files', str(self.poly_file)],
        ]
        for extra in sweep_cases:
            with self.subTest(extra=extra):
                args = parser.parse_args(base + extra)
                with self.assertRaisesRegex(ValueError, 'fixed-region mode forbids parameter sweep flags'):
                    tune.resolve_mode(args)

    def test_yield_sweep_rejects_baseline_and_auto_mode_resolution(self) -> None:
        parser = tune.build_parser()
        base = [
            '--binary', str(self.fake_bin),
            '--poly-file', str(self.poly_file),
            '--reference-dir', str(self.ref_dir),
            '--work-dir', str(self.root / 'w'),
        ]
        # Explicit yield-sweep + baseline-binary -> error.
        args_bad = parser.parse_args(base + ['--mode', 'yield-sweep', '--baseline-binary', str(self.fake_base)])
        with self.assertRaisesRegex(ValueError, 'yield-sweep mode cannot be combined with --baseline-binary'):
            tune.resolve_mode(args_bad)

        # Auto + baseline-binary + sweep flag -> error.
        args_mix = parser.parse_args(base + ['--baseline-binary', str(self.fake_base), '--lp-values', '300'])
        with self.assertRaisesRegex(ValueError, 'cannot combine --baseline-binary'):
            tune.resolve_mode(args_mix)

        # Auto + baseline-binary alone -> fixed-region.
        args_fixed = parser.parse_args(base + ['--baseline-binary', str(self.fake_base)])
        self.assertEqual(tune.resolve_mode(args_fixed), 'fixed-region')

        # Auto + sweep flag -> yield-sweep.
        args_sweep = parser.parse_args(base + ['--geometries', '64x16', '128x32'])
        self.assertEqual(tune.resolve_mode(args_sweep), 'yield-sweep')

    def test_fixed_region_enforces_exact_sha256_and_detects_mismatch(self) -> None:
        def make_runner(differ_on_baseline: bool):
            def fake_run(cmd, stdout=None, stderr=None, env=None, check=False):
                rel_dir = Path(cmd[cmd.index('--relation-dir') + 1])
                is_before = Path(cmd[0]).name == 'gnfs_before'
                rows = [self.rel_a, self.rel_c] if (differ_on_baseline and is_before) else [self.rel_a, self.rel_b]
                _write_shard(rel_dir / 'tile-0.rels', 0, rows, q=100)
                (rel_dir / 'manifest.txt').write_text(_make_manifest(), encoding='utf-8')
                wall = 2.0 if is_before else 1.0
                stdout.write(
                    f'factor base: rational=10 algebraic=10 fb_cache=miss fb_setup_seconds=0.10 seconds=0.12\n'
                    f'time backend_seconds={wall * 0.8:.3f} host_seconds=0.100 wall_seconds={wall:.3f}\n'
                )
                return subprocess.CompletedProcess(cmd, 0)
            return fake_run

        # Matching relation_sha256 succeeds and reports speedup.
        work_ok = self.root / 'fixed-ok'
        with patch('tools.tune.subprocess.run', side_effect=make_runner(False)):
            rc = tune.main([
                '--mode', 'fixed-region',
                '--binary', str(self.fake_bin),
                '--baseline-binary', str(self.fake_base),
                '--poly-file', str(self.poly_file),
                '--reference-dir', str(self.ref_dir),
                '--work-dir', str(work_ok),
                '--tiles', '1',
                '--repeat', '2',
                '--skip-warmup',
            ])
        self.assertEqual(rc, 0)
        summary = json.loads((work_ok / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['mode'], 'fixed-region')
        self.assertTrue(summary['comparison']['relation_sha256_match'])
        self.assertAlmostEqual(summary['comparison']['sieve_speedup'], 2.0, places=3)
        self.assertTrue((work_ok / 'summary.md').is_file())

        # Differing relation_sha256 between before and after MUST raise ValueError.
        work_bad = self.root / 'fixed-bad'
        args = tune.build_parser().parse_args([
            '--mode', 'fixed-region',
            '--binary', str(self.fake_bin),
            '--baseline-binary', str(self.fake_base),
            '--poly-file', str(self.poly_file),
            '--reference-dir', str(self.ref_dir),
            '--work-dir', str(work_bad),
            '--tiles', '1',
            '--repeat', '1',
            '--skip-warmup',
        ])
        with patch('tools.tune.subprocess.run', side_effect=make_runner(True)):
            with self.assertRaisesRegex(ValueError, 'relation set mismatch'):
                tune.run_tuning(args)

    def test_yield_sweep_allows_different_relation_sets_and_verifies_certificates(self) -> None:
        def fake_run(cmd, stdout=None, stderr=None, env=None, check=False):
            rel_dir = Path(cmd[cmd.index('--relation-dir') + 1])
            lp = int(cmd[cmd.index('--lp') + 1])
            # Different lp values produce intentionally different relation sets!
            rows = [self.rel_a, self.rel_b] if lp == 300 else [self.rel_a, self.rel_c]
            _write_shard(rel_dir / 'tile-0.rels', 0, rows, q=100)
            (rel_dir / 'manifest.txt').write_text(_make_manifest(), encoding='utf-8')
            stdout.write(
                'factor base: rational=10 algebraic=10 seconds=0.05\n'
                'time backend_seconds=0.400 host_seconds=0.050 wall_seconds=0.500\n'
            )
            return subprocess.CompletedProcess(cmd, 0)

        work = self.root / 'yield-ok'
        with patch('tools.tune.subprocess.run', side_effect=fake_run):
            rc = tune.main([
                '--mode', 'yield-sweep',
                '--binary', str(self.fake_bin),
                '--poly-file', str(self.poly_file),
                '--reference-dir', str(self.ref_dir),
                '--work-dir', str(work),
                '--lp-values', '300', '200',
                '--tiles', '1',
                '--repeat', '1',
                '--skip-warmup',
            ])
        self.assertEqual(rc, 0)
        summary = json.loads((work / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['mode'], 'yield-sweep')
        self.assertEqual(len(summary['trials']), 2)
        hashes = {t['relation_sha256'] for t in summary['trials']}
        self.assertEqual(len(hashes), 2)
        for trial in summary['trials']:
            self.assertEqual(trial['certificates_checked'], 2)
            self.assertEqual(trial['certificates_valid'], 2)
            self.assertEqual(trial['certificates_invalid'], 0)
            self.assertTrue(trial['certificates_all_valid'])

    # ------------------------------------------------------------------
    # 2. Exact independent certificate verification
    # ------------------------------------------------------------------
    def test_verify_relation_certificates_valid_and_invalid_cases(self) -> None:
        cert_dir = self.root / 'certs'
        cert_dir.mkdir()
        _write_shard(cert_dir / 'tile-0.rels', 0, [self.rel_a, self.rel_b, self.rel_c])
        ok = tune.verify_relation_certificates(cert_dir, self.job, lpb0=8, lpb1=8)
        self.assertEqual(ok['certificates_checked'], 3)
        self.assertEqual(ok['certificates_valid'], 3)
        self.assertEqual(ok['certificates_invalid'], 0)
        self.assertEqual(ok['certificate_errors'], [])

        # Check max_checks cap.
        capped = tune.verify_relation_certificates(cert_dir, self.job, lpb0=8, lpb1=8, max_checks=2)
        self.assertEqual(capped['certificates_checked'], 2)
        self.assertEqual(capped['certificates_valid'], 2)

        # Check side bound violation: rel_a has algebraic prime 37 > 2^5 (32).
        bound_fail = tune.verify_relation_certificates(cert_dir, self.job, lpb0=8, lpb1=5)
        self.assertEqual(bound_fail['certificates_invalid'], 1)
        self.assertTrue(any('exceeds bound' in err for err in bound_fail['certificate_errors']))

        # Test all corruption modes: composite factor, wrong norm, non-coprime, b<=0.
        bad_dir = self.root / 'certs-bad'
        bad_dir.mkdir()
        bad_rows = [
            self.rel_a,                      # valid
            '2,1:9:25',                      # composite factor 9 instead of 3,3
            '2,1:3:25',                      # wrong norm (3 != 9)
            '4,2:3,3:25',                    # non-coprime gcd(4,2)=2
            '2,0:3,3:25',                    # b == 0
            '2,-1:3,3:25',                   # b < 0
            '3,1:7:2,5,e',                   # wrong algebraic product & composite 14
        ]
        _write_shard(bad_dir / 'tile-0.rels', 0, bad_rows)
        res = tune.verify_relation_certificates(bad_dir, self.job, lpb0=10, lpb1=10)
        self.assertEqual(res['certificates_checked'], 7)
        self.assertEqual(res['certificates_valid'], 1)
        self.assertEqual(res['certificates_invalid'], 6)
        self.assertFalse(res['certificates_all_valid'])
        joined = '\n'.join(res['certificate_errors'])
        self.assertIn('composite factor', joined)
        self.assertIn('factor product', joined)
        self.assertIn('non-coprime', joined)
        self.assertIn('invalid b=0', joined)
        self.assertIn('invalid b=-1', joined)

    # ------------------------------------------------------------------
    # 3. Per-tile variance, IQR, zero-yield fraction, multi-q-band aggregation
    # ------------------------------------------------------------------
    def test_per_tile_variance_iqr_zero_yield_and_q_band_aggregation(self) -> None:
        counts = [0, 0, 2, 4, 6, 10]
        summary = tune.summarize_tile_counts(counts)
        self.assertEqual(summary['tile_count'], 6)
        self.assertAlmostEqual(summary['mean_per_tile'], 22.0 / 6.0)
        self.assertAlmostEqual(summary['median_per_tile'], 3.0)
        # Q1 at index 1.25 -> 0.5; Q3 at index 3.75 -> 5.5; IQR = 5.0
        self.assertAlmostEqual(summary['iqr_per_tile'], 5.0)
        self.assertGreater(summary['stdev_per_tile'], 0.0)
        self.assertEqual(summary['zero_yield_tiles'], 2)
        self.assertAlmostEqual(summary['zero_yield_fraction'], 2.0 / 6.0)

        # Create shards spanning two q-bands, including zero-yield tiles and duplicates.
        tile_dir = self.root / 'qband-tiles'
        tile_dir.mkdir()
        _write_shard(tile_dir / 'tile-0.rels', 0, [self.rel_a, self.rel_b, self.rel_b], q=105)
        _write_shard(tile_dir / 'tile-1.rels', 1, [], q=115)
        _write_shard(tile_dir / 'tile-2.rels', 2, [self.rel_c], q=510)
        _write_shard(tile_dir / 'tile-3.rels', 3, [], q=520)

        stats = tune.relation_stats(tile_dir, bound=5)
        self.assertEqual(stats['tile_count'], 4)
        self.assertEqual(stats['raw_reports'], 4)
        self.assertEqual(stats['unique_relations'], 3)
        self.assertEqual(stats['duplicate_relations'], 1)
        self.assertAlmostEqual(stats['duplicate_rate'], 0.25)
        self.assertEqual(stats['zero_yield_tiles'], 2)
        self.assertAlmostEqual(stats['zero_yield_fraction'], 0.5)
        self.assertGreater(stats['side0_large_prime_relations'], 0)
        self.assertGreater(stats['side1_large_prime_relations'], 0)

        records = tune.collect_tile_records(tile_dir)
        breakdown = tune.group_tiles_by_q_bands(records, [(100, 200), (500, 600)])
        self.assertEqual(len(breakdown), 2)
        self.assertEqual(breakdown[0]['label'], '100:200')
        self.assertEqual(breakdown[0]['tile_count'], 2)
        self.assertEqual(breakdown[0]['unique_relations'], 2)
        self.assertAlmostEqual(breakdown[0]['zero_yield_fraction'], 0.5)
        self.assertEqual(breakdown[1]['label'], '500:600')
        self.assertEqual(breakdown[1]['tile_count'], 2)
        self.assertEqual(breakdown[1]['unique_relations'], 1)
        self.assertAlmostEqual(breakdown[1]['zero_yield_fraction'], 0.5)

    # ------------------------------------------------------------------
    # 4. Small-sample extrapolation guard
    # ------------------------------------------------------------------
    def test_small_sample_extrapolation_guard(self) -> None:
        # 3 tiles / 2 relations MUST be blocked and NEVER emit an extrapolated estimate.
        tiny = tune.evaluate_extrapolation_guard(
            tile_count=3,
            unique_relations=2,
            unique_per_sieve_second=1.5,
            min_tiles=10,
            min_relations=100,
            target_relations=1_000_000,
        )
        self.assertFalse(tiny['extrapolation_allowed'])
        self.assertIsNotNone(tiny['extrapolation_warning'])
        self.assertIn('tile_count=3', tiny['extrapolation_warning'])
        self.assertIn('unique_relations=2', tiny['extrapolation_warning'])
        self.assertIsNone(tiny['extrapolated_sieve_seconds'])
        self.assertIsNone(tiny['extrapolated_sieve_hours'])

        # Enough tiles, too few relations -> blocked.
        few_rels = tune.evaluate_extrapolation_guard(12, 40, 10.0, target_relations=10000)
        self.assertFalse(few_rels['extrapolation_allowed'])
        self.assertIsNone(few_rels['extrapolated_sieve_seconds'])

        # Too few tiles, enough relations -> blocked.
        few_tiles = tune.evaluate_extrapolation_guard(5, 500, 10.0, target_relations=10000)
        self.assertFalse(few_tiles['extrapolation_allowed'])
        self.assertIsNone(few_tiles['extrapolated_sieve_hours'])

        # >= 10 tiles and >= 100 relations -> allowed!
        ok = tune.evaluate_extrapolation_guard(
            tile_count=10,
            unique_relations=100,
            unique_per_sieve_second=20.0,
            min_tiles=10,
            min_relations=100,
            target_relations=72_000,
        )
        self.assertTrue(ok['extrapolation_allowed'])
        self.assertIsNone(ok['extrapolation_warning'])
        self.assertAlmostEqual(ok['extrapolated_sieve_seconds'], 3600.0)
        self.assertAlmostEqual(ok['extrapolated_sieve_hours'], 1.0)

    # ------------------------------------------------------------------
    # 5. Conditional search plan, side bounds, geometries, FK scales, cofactor profiles
    # ------------------------------------------------------------------
    def test_parameter_parsers_and_apply_trial_config(self) -> None:
        self.assertEqual(tune.parse_q_band('100000:200000'), (100000, 200000))
        with self.assertRaises(ValueError):
            tune.parse_q_band('200:100')
        self.assertEqual(tune.parse_geometry('4096x2048'), (4096, 2048))
        with self.assertRaises(ValueError):
            tune.parse_geometry('0x2048')

        cp = tune.parse_cofactor_profile('fast:curves=2,ecm_b1=100,rho=65536')
        self.assertEqual(cp['name'], 'fast')
        self.assertEqual(cp['overrides']['curves'], 2)
        self.assertEqual(cp['overrides']['ecm_b1'], 100)
        self.assertEqual(cp['overrides']['rho'], 65536)

        preset = tune.parse_cofactor_profile('balanced')
        self.assertEqual(preset['overrides']['curves'], 4)

        cfg = {
            'poly_file': str(self.poly_file),
            'lp': 300,
            'lpb0': 26,
            'lpb1': 28,
            'mfb0': 52,
            'mfb1': 56,
            'width': 4096,
            'height': 2048,
            'fk_min_scale': 32.0,
            'cofactor_profile': cp,
            'q_bands': [[1000, 2000]],
        }
        tjob, env_over = tune.apply_trial_config(self.job, cfg)
        self.assertEqual(tjob['lpb0'], 26)
        self.assertEqual(tjob['lpb1'], 28)
        self.assertEqual(tjob['mfb0'], 52)
        self.assertEqual(tjob['mfb1'], 56)
        self.assertEqual(tjob['width'], 4096)
        self.assertEqual(tjob['height'], 2048)
        self.assertEqual(tjob['curves'], 2)
        self.assertEqual(tjob['ecm_b1'], 100)
        self.assertEqual(tjob['rho'], 65536)
        self.assertEqual(env_over['GNFS_FK_MIN'], str(4096 * 32))

    def test_conditional_search_plan_and_budget_pruning(self) -> None:
        # 2 lpb0 * 2 lpb1 * 2 mfb0 * 3 geometries * 2 fk_scales * 2 cofactor_profiles = 96 combos.
        axes = {
            'poly_files': [self.poly_file],
            'lp_values': [300],
            'lpb0_values': [24, 26],
            'lpb1_values': [24, 26],
            'mfb0_values': [48, 56],
            'mfb1_values': [48],
            'geometries': [(4096, 2048), (8192, 4096), (16384, 4096)],
            'fk_min_scales': [32.0, 64.0],
            'cofactor_profiles': [
                tune.parse_cofactor_profile('fast:curves=2,ecm_b1=100,rho=65536'),
                tune.parse_cofactor_profile('balanced:curves=4,ecm_b1=400,rho=131072'),
            ],
            'q_bands': [(1000, 2000), (5000, 6000)],
        }

        def synthetic_eval(cfg, idx):
            # Favor lpb0=26, lpb1=26, width=8192, balanced profile.
            score = 10.0
            if cfg['lpb0'] == 26:
                score += 20.0
            if cfg['lpb1'] == 26:
                score += 15.0
            if cfg['width'] == 8192:
                score += 12.0
            if cfg['cofactor_profile'] and cfg['cofactor_profile']['name'] == 'balanced':
                score += 5.0
            return {
                'trial_id': tune.format_trial_id(cfg, idx),
                'config': cfg,
                'certificates_invalid': 0,
                'effective_yield_score': score,
                'unique_per_sieve_second': score,
                'post_filter_excess': int(score * 10),
            }

        results_a, plan_a = tune.run_conditional_search(axes, synthetic_eval, max_trials=12, top_k=2, seed=42)
        results_b, plan_b = tune.run_conditional_search(axes, synthetic_eval, max_trials=12, top_k=2, seed=42)

        self.assertEqual(plan_a['strategy'], 'staged_conditional')
        self.assertEqual(plan_a['full_cartesian_size'], 96)
        self.assertLessEqual(plan_a['evaluated_count'], 12)
        self.assertEqual(plan_a['pruned_count'], 96 - plan_a['evaluated_count'])
        self.assertGreater(len(plan_a['pruned_candidates']), 0)
        self.assertEqual(len(plan_a['stages']), 3)
        # All three stages executed within budget.
        self.assertGreater(plan_a['stages'][0]['evaluated'], 0)
        self.assertGreater(plan_a['stages'][1]['evaluated'], 0)
        self.assertGreater(plan_a['stages'][2]['evaluated'], 0)
        # Determinism for identical seed.
        self.assertEqual([r['config'] for r in results_a], [r['config'] for r in results_b])
        self.assertEqual(plan_a['evaluated_count'], plan_b['evaluated_count'])

    # ------------------------------------------------------------------
    # 6. Native Msieve -nc1 filter integration + LA cost + effective ranking
    # ------------------------------------------------------------------
    def test_msieve_filter_integration_la_cost_and_effective_ranking(self) -> None:
        # Filter backend resolution checks.
        parser = tune.build_parser()
        base = [
            '--binary', str(self.fake_bin),
            '--poly-file', str(self.poly_file),
            '--reference-dir', str(self.ref_dir),
            '--work-dir', str(self.root / 'w'),
        ]
        self.assertEqual(tune.resolve_filter_backend(parser.parse_args(base)), 'none')
        self.assertEqual(tune.resolve_filter_backend(parser.parse_args(base + ['--filter'])), 'msieve')
        self.assertEqual(
            tune.resolve_filter_backend(parser.parse_args(base + ['--msieve-binary', str(self.fake_msieve)])),
            'msieve',
        )
        self.assertEqual(
            tune.resolve_filter_backend(parser.parse_args(base + ['--filter-backend', 'cado'])),
            'cado',
        )
        with self.assertRaises(ValueError):
            tune.resolve_filter_backend(parser.parse_args(base + ['--filter', '--filter-backend', 'none']))

        # Mocked Msieve -nc1 subprocess returning realistic log.
        msieve_log = (
            'added 12 free relations\n'
            'found 0 duplicates and 512 unique relations\n'
            'begin with 512 relations and 600 unique ideals\n'
            'reduce to 420 relations and 360 ideals in 4 passes\n'
            'removing 20 relations and 10 ideals in 5 cliques\n'
            'after clique removal: 400 relations, 350 ideals\n'
            'target excess is 32\n'
            'matrix is 350 x 400 (with weight 64000)\n'
        )
        fake_proc = MagicMock()
        fake_proc.stdout = io.StringIO(msieve_log)
        fake_proc.wait.return_value = 0
        fake_proc._handle = None

        filter_work = self.root / 'msieve-filter-work'
        with patch('tools.tune.subprocess.Popen', return_value=fake_proc) as popen_mock:
            filt = tune.run_msieve_filter(
                [self.ref_dir],
                filter_work,
                self.job,
                self.fake_msieve,
                threads=2,
                poly_file=self.poly_file,
                la_ops_per_sec=1.0e6,
            )

        # Verify Msieve -nc1 -z invocation and generated job.fb / job.dat.
        invoked_cmd = popen_mock.call_args.args[0]
        self.assertIn('-nc1', invoked_cmd)
        self.assertIn('-z', invoked_cmd)
        self.assertTrue((filter_work / 'msieve' / 'job.fb').is_file())
        self.assertTrue((filter_work / 'msieve' / 'job.dat').is_file())
        self.assertTrue((filter_work / 'filtering.json').is_file())
        self.assertEqual(filt['backend'], 'msieve')
        self.assertEqual(filt['purge_relations'], 400)
        self.assertEqual(filt['purge_ideals'], 350)
        self.assertEqual(filt['purge_excess'], 50)
        self.assertEqual(filt['post_filter_excess'], 50)
        self.assertEqual(filt['matrix_rows'], 350)
        self.assertEqual(filt['matrix_cols'], 400)
        self.assertEqual(filt['matrix_nnz'], 64000)
        self.assertEqual(filt['singletons'], 92)
        self.assertEqual(filt['cliques'], 5)
        self.assertFalse(filt['needs_more_relations'])
        # work_ops = 350 * 64000 / 64 = 350000; at 1e6 ops/s => 0.35s
        self.assertAlmostEqual(filt['la_estimate']['la_work_ops'], 350_000.0)
        self.assertAlmostEqual(filt['estimated_la_seconds'], 0.35)

        # Ranking check: high raw rel/s with bloated LA matrix & poor purge MUST lose
        # to lower raw rel/s with strong post-filter excess and small LA cost.
        high_raw_poor_filter = {
            'trial_id': 'high_raw_bloated',
            'unique_relations': 1000,
            'full_smooth_relations': 50,
            'singleton_ideal_fraction': 0.85,
            'sieve_seconds': 1.0,
            'unique_per_sieve_second': 1000.0,
            'certificates_invalid': 0,
            'post_filter_excess': -80,
            'filter_result': {
                'filter_seconds': 1.0,
                'purge_relations': 120,
                'purge_ideals': 200,
                'post_filter_excess': -80,
                'estimated_la_seconds': 50.0,
            },
        }
        moderate_raw_good_filter = {
            'trial_id': 'moderate_raw_clean',
            'unique_relations': 500,
            'full_smooth_relations': 120,
            'singleton_ideal_fraction': 0.20,
            'sieve_seconds': 1.0,
            'unique_per_sieve_second': 500.0,
            'certificates_invalid': 0,
            'post_filter_excess': 100,
            'filter_result': {
                'filter_seconds': 0.5,
                'purge_relations': 400,
                'purge_ideals': 300,
                'post_filter_excess': 100,
                'estimated_la_seconds': 1.5,
            },
        }
        invalid_cert_trial = {
            'trial_id': 'invalid_certs',
            'unique_relations': 9999,
            'full_smooth_relations': 9999,
            'singleton_ideal_fraction': 0.0,
            'sieve_seconds': 0.1,
            'unique_per_sieve_second': 99990.0,
            'certificates_invalid': 1,
            'post_filter_excess': 5000,
            'filter_result': {
                'filter_seconds': 0.1,
                'purge_relations': 9000,
                'purge_ideals': 4000,
                'post_filter_excess': 5000,
                'estimated_la_seconds': 0.1,
            },
        }
        for item in (high_raw_poor_filter, moderate_raw_good_filter, invalid_cert_trial):
            score, _ = tune.compute_effective_yield_score(item)
            item['effective_yield_score'] = score

        ranked = tune.rank_trials([high_raw_poor_filter, moderate_raw_good_filter, invalid_cert_trial])
        self.assertEqual(ranked[0]['trial_id'], 'moderate_raw_clean')
        self.assertEqual(ranked[1]['trial_id'], 'high_raw_bloated')
        self.assertEqual(ranked[2]['trial_id'], 'invalid_certs')
        self.assertEqual(ranked[2]['effective_yield_score'], 0.0)

    def test_end_to_end_yield_sweep_with_msieve_and_q_bands(self) -> None:
        def fake_sieve(cmd, stdout=None, stderr=None, env=None, check=False):
            rel_dir = Path(cmd[cmd.index('--relation-dir') + 1])
            q_min = int(cmd[cmd.index('--q-min') + 1]) if '--q-min' in cmd else 0
            lp = int(cmd[cmd.index('--lp') + 1])
            rows = [self.rel_a, self.rel_b] if q_min == 100 else [self.rel_c]
            if lp == 200:
                rows = [self.rel_a, self.rel_b, self.rel_c]
            _write_shard(rel_dir / 'tile-0.rels', 0, rows, q=q_min + 5)
            _write_shard(rel_dir / 'tile-1.rels', 1, [], q=q_min + 15)
            (rel_dir / 'manifest.txt').write_text(_make_manifest(), encoding='utf-8')
            stdout.write(
                'factor base: rational=10 algebraic=10 fb_cache=hit fb_setup_seconds=0.01 seconds=0.02\n'
                'time backend_seconds=0.300 host_seconds=0.050 wall_seconds=0.400\n'
            )
            return subprocess.CompletedProcess(cmd, 0)

        msieve_call = {'n': 0}

        def fake_popen(cmd, **kwargs):
            msieve_call['n'] += 1
            proc = MagicMock()
            if msieve_call['n'] == 1:
                log = (
                    'begin with 100 relations and 140 unique ideals\n'
                    'reduce to 40 relations and 60 ideals in 2 passes\n'
                    'filtering wants 30 more relations\n'
                )
            else:
                log = (
                    'begin with 300 relations and 220 unique ideals\n'
                    'reduce to 260 relations and 180 ideals in 2 passes\n'
                    'matrix is 180 x 260 with weight 32000\n'
                )
            proc.stdout = io.StringIO(log)
            proc.wait.return_value = 0
            proc._handle = None
            return proc

        work = self.root / 'e2e-yield'
        with patch('tools.tune.subprocess.run', side_effect=fake_sieve), \
             patch('tools.tune.subprocess.Popen', side_effect=fake_popen):
            rc = tune.main([
                '--mode', 'yield-sweep',
                '--binary', str(self.fake_bin),
                '--poly-file', str(self.poly_file),
                '--reference-dir', str(self.ref_dir),
                '--work-dir', str(work),
                '--lp-values', '300', '200',
                '--q-bands', '100:200', '500:600',
                '--filter',
                '--msieve-binary', str(self.fake_msieve),
                '--tiles', '2',
                '--repeat', '1',
                '--skip-warmup',
            ])
        self.assertEqual(rc, 0)
        summary = json.loads((work / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(summary['filter_backend'], 'msieve')
        self.assertEqual(len(summary['ranking']), 2)
        # Second trial (lp=200) had positive excess & matrix and should rank #1.
        self.assertEqual(summary['ranking'][0]['config']['lp'], 200)
        self.assertEqual(summary['ranking'][0]['post_filter_excess'], 80)
        self.assertIsNotNone(summary['ranking'][0]['estimated_la_seconds'])
        self.assertEqual(len(summary['ranking'][0]['q_band_breakdown']), 2)
        # Only 4 tiles & <=3 unique rels -> extrapolation MUST be blocked.
        self.assertFalse(summary['ranking'][0]['extrapolation_allowed'])
        self.assertIsNone(summary['ranking'][0]['extrapolated_sieve_hours'])
        md_text = (work / 'summary.md').read_text(encoding='utf-8')
        self.assertIn('Per-q-Band Breakdown', md_text)
        self.assertIn('BLOCKED', md_text)

    def test_multi_poly_sweep_and_backward_compat_help_and_minimal_stats(self) -> None:
        # 1. Direct script --help outside repository cwd.
        result = subprocess.run(
            [sys.executable, str(Path(tune.__file__).resolve()), '--help'],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ('--mode', '--filter', '--filter-backend', '--q-bands', '--poly-files',
                     '--lpb0-values', '--geometries', '--fk-min-scales', '--cofactor-profiles',
                     '--max-trials', '--min-tiles-for-extrapolation'):
            self.assertIn(flag, result.stdout)

        # 2. Backward-compatible relation_stats on minimal shard without header/footer.
        minimal_dir = self.root / 'minimal'
        minimal_dir.mkdir()
        (minimal_dir / 'tile-0.rels').write_text(
            '# synthetic parity matrix fixture\n'
            '3,1:7:d\n4,1:7:d\n4,1:7:d\n5,1:7,7:d,d\n',
            encoding='utf-8',
        )
        mstats = tune.relation_stats(minimal_dir, 5)
        self.assertEqual(mstats['raw_reports'], 4)
        self.assertEqual(mstats['unique_relations'], 3)
        self.assertEqual(mstats['large_prime_ideals'], 3)
        self.assertEqual(mstats['singleton_large_prime_ideals'], 2)
        self.assertEqual(mstats['large_prime_occurrences'], 4)
        self.assertEqual(mstats['no_large_prime_parity_relations'], 1)
        self.assertEqual(mstats['full_smooth_relations'], 0)

        # 3. Multiple polynomials (--poly-files) verified against each candidate polynomial.
        poly2 = self.root / 'job2.poly'
        # Alternate polynomial with Y0=-11, Y1=2, c=[-3, 1, 0, 5]
        poly2.write_text('n: 10763\nY0: -11\nY1: 2\nc0: -3\nc1: 1\nc2: 0\nc3: 5\n', encoding='utf-8')
        rel_p2 = _make_valid_relation(2, 1, -11, 2, [-3, 1, 0, 5])

        def fake_sieve(cmd, stdout=None, stderr=None, env=None, check=False):
            rel_dir = Path(cmd[cmd.index('--relation-dir') + 1])
            poly_arg = Path(cmd[cmd.index('--poly-file') + 1]).resolve()
            rows = [rel_p2] if poly_arg == poly2 else [self.rel_a, self.rel_b]
            _write_shard(rel_dir / 'tile-0.rels', 0, rows, q=100)
            stdout.write(
                'factor base: rational=10 algebraic=10 seconds=0.02\n'
                'time backend_seconds=0.200 host_seconds=0.020 wall_seconds=0.250\n'
            )
            return subprocess.CompletedProcess(cmd, 0)

        work = self.root / 'multi-poly'
        with patch('tools.tune.subprocess.run', side_effect=fake_sieve):
            rc = tune.main([
                '--mode', 'yield-sweep',
                '--binary', str(self.fake_bin),
                '--poly-file', str(self.poly_file),
                '--poly-files', str(self.poly_file), str(poly2),
                '--reference-dir', str(self.ref_dir),
                '--work-dir', str(work),
                '--tiles', '1',
                '--repeat', '1',
                '--skip-warmup',
            ])
        self.assertEqual(rc, 0)
        summary = json.loads((work / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(len(summary['trials']), 2)
        for trial in summary['trials']:
            self.assertEqual(trial['certificates_invalid'], 0)
            self.assertGreaterEqual(trial['certificates_valid'], 1)

    def test_msieve_cycle_weight_fallback_and_fatal_error(self) -> None:
        cycle_log = (
            'begin with 800 relations and 700 unique ideals\n'
            'reduce to 620 relations and 540 ideals in 3 passes\n'
            'found 500 cycles, need 450\n'
            'weight of 500 cycles is about 64000\n'
        )
        parsed = tune.parse_msieve_filter_output(cycle_log)
        self.assertTrue(parsed['matrix_estimated'])
        self.assertEqual(parsed['matrix_rows'], 500)
        self.assertEqual(parsed['matrix_cols'], 500)
        self.assertEqual(parsed['matrix_nnz'], 64000)
        self.assertEqual(parsed['post_filter_excess'], 80)

        bad_proc = MagicMock()
        bad_proc.stdout = io.StringIO('error: relation product is incorrect\n')
        bad_proc.wait.return_value = 1
        bad_proc._handle = None
        with patch('tools.tune.subprocess.Popen', return_value=bad_proc):
            with self.assertRaisesRegex(RuntimeError, 'Msieve filter failed'):
                tune.run_msieve_filter([self.ref_dir], self.root / 'msieve-fail', self.job, self.fake_msieve)


if __name__ == '__main__':
    unittest.main()
