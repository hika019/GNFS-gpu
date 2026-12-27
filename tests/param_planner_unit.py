"""Unit tests for empirical measurement-driven GNFS parameter planner (Issue #30 / ARCH-07)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import param_planner
from tools.msieve import MAX_RELATIONS


def _c130_static_baseline() -> dict[str, int]:
    """Static table baseline matching gnfs_native --settings for a 130-digit input."""
    return {
        'degree': 5,
        'B': 6_000_000,
        'lp': 1 << 28,
        'k': 2,
        'width': 8192,
        'height': 4096,
        'q': 0,
        'q_min': 1_000_000,
        'q_max': 1 << 28,
        'lpb0': 0,
        'lpb1': 0,
        'mfb0': 56,
        'mfb1': 56,
    }


def _sample_poly_text(n: int = 10763) -> str:
    return (
        f'n: {n}\n'
        'Y0: -13\n'
        'Y1: 2\n'
        'skew: 12.5\n'
        '# MurphyE(Bf=268435456,Bg=268435456,area=1e12) = 1.23e-07\n'
        'c0: -5\n'
        'c1: 3\n'
        'c2: -1\n'
        'c3: 5\n'
    )


class ParamPlannerUnitTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.poly_file = self.root / 'job.poly'
        self.poly_file.write_text(_sample_poly_text(10763), encoding='utf-8')
        self.fake_bin = self.root / 'gnfs_native'
        self.fake_msieve = self.root / 'msieve'
        self.fake_bin.write_text('stub', encoding='utf-8')
        self.fake_msieve.write_text('stub', encoding='utf-8')

    # ------------------------------------------------------------------
    # 1. Candidate generation anchored to static baseline + poly quality
    # ------------------------------------------------------------------
    def test_generate_candidates_baseline_first_axes_and_determinism(self) -> None:
        baseline = _c130_static_baseline()
        poly_quality = {
            'alpha_alg': -0.5,
            'alpha_rat': 0.0,
            'skew': 24.0,
            'log_norm': 48.0,
            'murphy_E_common': 2.5e-8,
        }
        budget = param_planner.load_budget_profile()

        cands_a, space_a = param_planner.generate_candidates(
            baseline, poly_quality, budget_limits=budget, max_trials=8, seed=42
        )
        cands_b, space_b = param_planner.generate_candidates(
            baseline, poly_quality, budget_limits=budget, max_trials=8, seed=42
        )
        cands_c, _ = param_planner.generate_candidates(
            baseline, poly_quality, budget_limits=budget, max_trials=8, seed=99
        )

        # Strict determinism for identical seed.
        self.assertEqual(cands_a, cands_b)
        self.assertEqual(space_a, space_b)
        self.assertEqual(len(cands_a), 8)

        # Index 0 is ALWAYS static_baseline.
        self.assertEqual(cands_a[0]['trial_id'], 'static_baseline')
        self.assertTrue(cands_a[0]['is_static_baseline'])
        self.assertEqual(cands_a[0]['params']['B'], baseline['B'])
        self.assertEqual(cands_a[0]['params']['width'], baseline['width'])
        self.assertEqual(cands_a[0]['params']['height'], baseline['height'])

        # All four active axes are represented in the scheduled trials.
        axes_covered = {c['axis'] for c in cands_a[1:]}
        self.assertEqual(axes_covered, {'lim_lpb_mfb', 'q_range', 'geometry', 'cofactor'})

        # Different seed changes selection/order while preserving baseline at index 0.
        self.assertEqual(cands_c[0]['trial_id'], 'static_baseline')
        self.assertNotEqual(
            [c['trial_id'] for c in cands_a],
            [c['trial_id'] for c in cands_c],
        )

        # Multi-q-band probes generated for special-q candidates.
        self.assertGreaterEqual(len(cands_a[0]['q_bands']), 2)

        # Every candidate has valid, unique parameter tuples and CLI flags.
        keys = [param_planner._canonical_param_key(c['params']) for c in cands_a]
        self.assertEqual(len(keys), len(set(keys)))
        for cand in cands_a:
            self.assertIn('--B', cand['cli_flags'])
            self.assertIn('--width', cand['cli_flags'])
            self.assertIn('--curves', cand['cli_flags'])

    def test_generate_candidates_respects_max_trials_one(self) -> None:
        cands, space = param_planner.generate_candidates(
            _c130_static_baseline(), max_trials=1, seed=7
        )
        self.assertEqual(len(cands), 1)
        self.assertEqual(cands[0]['trial_id'], 'static_baseline')
        self.assertEqual(space['scheduled_total'], 1)

    # ------------------------------------------------------------------
    # 2. Resource estimation & single-GPU budget enforcement
    # ------------------------------------------------------------------
    def test_resource_budget_m1_pass_and_violations(self) -> None:
        m1 = param_planner.load_budget_profile()
        c130_params = param_planner.normalize_params(_c130_static_baseline(), digits=130)
        res = param_planner.estimate_resources(
            c130_params,
            target_unique_relations=20_198_567,
            est_raw_relations=38_728_355,
            est_matrix_rows=940_735,
            est_matrix_nnz=107_356_465,
        )
        check = param_planner.check_resource_budget(
            c130_params,
            res,
            m1,
            est_raw_relations=38_728_355,
            target_unique_relations=20_198_567,
        )
        self.assertTrue(check['passed'], msg=check['violations'])
        self.assertEqual(check['violations'], [])
        # Sanity check c130 estimates are realistic (within 2x of measured 431 MiB / 729 MiB / 13.0 GiB).
        self.assertGreater(res['vram_estimate_bytes'], 200 * 1024 * 1024)
        self.assertLess(res['vram_estimate_bytes'], 2 * 1024 ** 3)
        self.assertGreater(res['host_ram_estimate_bytes'], 500 * 1024 * 1024)
        self.assertGreater(res['disk_estimate_bytes'], 8 * 1024 ** 3)

        # VRAM violation: huge B + huge tile geometry against M1 20 GiB budget.
        huge_vram_params = dict(c130_params, B=500_000_000, width=65536, height=32768)
        huge_res = param_planner.estimate_resources(huge_vram_params)
        huge_check = param_planner.check_resource_budget(huge_vram_params, huge_res, m1)
        self.assertFalse(huge_check['passed'])
        self.assertTrue(any('VRAM estimate' in v for v in huge_check['violations']))

        # VRAM violation via tiny CLI budget override (--vram-budget-mib 128).
        tiny_vram = param_planner.load_budget_profile(vram_budget_mib=128)
        tiny_vram_check = param_planner.check_resource_budget(c130_params, res, tiny_vram)
        self.assertFalse(tiny_vram_check['passed'])
        self.assertTrue(any('VRAM estimate' in v for v in tiny_vram_check['violations']))

        # Host RAM & Disk violations via overrides.
        tiny_ram = param_planner.load_budget_profile(ram_budget_mib=128)
        tiny_ram_check = param_planner.check_resource_budget(c130_params, res, tiny_ram)
        self.assertFalse(tiny_ram_check['passed'])
        self.assertTrue(any('host RAM estimate' in v for v in tiny_ram_check['violations']))

        tiny_disk = param_planner.load_budget_profile(disk_budget_gib=1.0)
        tiny_disk_check = param_planner.check_resource_budget(c130_params, res, tiny_disk)
        self.assertFalse(tiny_disk_check['passed'])
        self.assertTrue(any('disk estimate' in v for v in tiny_disk_check['violations']))

        # Msieve hard lpb < 48 violation.
        bad_lpb = dict(c130_params, lpb0=48, lpb1=48, lp=1 << 48)
        bad_lpb_check = param_planner.check_resource_budget(bad_lpb, res, m1)
        self.assertFalse(bad_lpb_check['passed'])
        self.assertTrue(any('lpb0=48' in v for v in bad_lpb_check['violations']))
        self.assertTrue(any('lpb1=48' in v for v in bad_lpb_check['violations']))

        # Msieve MAX_RELATIONS uint32 cap violation.
        bad_rels_check = param_planner.check_resource_budget(
            c130_params, res, m1, est_raw_relations=MAX_RELATIONS
        )
        self.assertFalse(bad_rels_check['passed'])
        self.assertTrue(any('MAX_RELATIONS' in v for v in bad_rels_check['violations']))

    # ------------------------------------------------------------------
    # 3. Full-pipeline cost model & c130 calibration sanity
    # ------------------------------------------------------------------
    def test_cost_model_actual_filter_c130_calibration_and_pilot_mode(self) -> None:
        c130_params = param_planner.normalize_params(_c130_static_baseline(), digits=130)
        cal = param_planner.CostModelCalibration()

        # Mode A: actual post-filter matrix reproducing c130 PR #96 empirical timings.
        pilot_actual = {
            'tile_count': 64,
            'raw_reports': 38_728_355,
            'unique_relations': 20_198_567,
            'duplicate_rate': 18_529_788 / 38_728_355,
            'setup_seconds': 0.062,
            'unique_per_sieve_second': 20_198_567 / 2119.29,
            'filter_result': {
                'needs_more_relations': False,
                'distinct_relations': 20_198_567,
                'raw_reports': 38_728_355,
                'matrix_rows': 940_735,
                'matrix_cols': 940_914,
                'matrix_nnz': 107_356_465,
                'filter_seconds': 256.384,
            },
        }
        cost_16t = param_planner.estimate_e2e_cost(
            c130_params, pilot_actual, calibration=cal, threads=16, polyselect_seconds=143.0
        )
        self.assertEqual(cost_16t['estimation_mode'], 'actual_post_filter_matrix')
        self.assertTrue(cost_16t['extrapolation_allowed'])
        # Calibrated c130 Block Lanczos median is 518.3 s at 16T.
        self.assertAlmostEqual(cost_16t['la_seconds'], 518.3064646, places=2)
        self.assertAlmostEqual(cost_16t['sqrt_seconds'], 164.2176394, places=2)
        self.assertAlmostEqual(cost_16t['filter_seconds'], 256.384, places=3)
        self.assertAlmostEqual(cost_16t['import_dedup_seconds'], 139.286 + 1535.227, places=1)

        # Thread scaling: 8T should double LA cost vs 16T.
        cost_8t = param_planner.estimate_e2e_cost(
            c130_params, pilot_actual, calibration=cal, threads=8, polyselect_seconds=143.0
        )
        self.assertAlmostEqual(cost_8t['la_seconds'], cost_16t['la_seconds'] * 2.0, places=2)

        # Mode B: pilot extrapolation mode (no filter result, small tile sample trips guard).
        pilot_small = {
            'tile_count': 4,
            'raw_reports': 80,
            'unique_relations': 60,
            'duplicate_rate': 0.25,
            'setup_seconds': 0.2,
            'unique_per_sieve_second': 120.0,
            'filter_result': None,
        }
        cost_pilot = param_planner.estimate_e2e_cost(
            c130_params, pilot_small, calibration=cal, threads=16
        )
        self.assertEqual(cost_pilot['estimation_mode'], 'pilot_yield_extrapolated_cost_model')
        self.assertFalse(cost_pilot['extrapolation_allowed'])
        self.assertIsNotNone(cost_pilot['extrapolation_warning'])
        self.assertGreater(cost_pilot['total_estimated_seconds'], 0.0)

    # ------------------------------------------------------------------
    # 4. Selection policy: hysteresis & certificate / budget disqualification
    # ------------------------------------------------------------------
    def test_selection_hysteresis_and_disqualification(self) -> None:
        def make_cand(
            trial_id: str,
            total_sec: float,
            *,
            is_base: bool = False,
            certs_ok: bool = True,
            budget_ok: bool = True,
        ) -> dict:
            return {
                'trial_id': trial_id,
                'is_static_baseline': is_base,
                'params': param_planner.normalize_params(_c130_static_baseline()),
                'cli_flags': [],
                'pilot_metrics': {
                    'unique_per_sieve_second': 1000.0,
                    'duplicate_rate': 0.1,
                    'certificates_all_valid': certs_ok,
                    'certificates_invalid': 0 if certs_ok else 3,
                },
                'resource_check': {
                    'passed': budget_ok,
                    'violations': [] if budget_ok else ['VRAM exceeded'],
                    'margins': {'vram_utilization_pct': 10.0},
                },
                'cost_model': {'total_estimated_seconds': total_sec},
            }

        # Case 1: Alternative is only 1% faster (< 2% hysteresis) -> keep static_baseline.
        cands_noise = [
            make_cand('static_baseline', 1000.0, is_base=True),
            make_cand('noisy_alt', 990.0),
        ]
        sel, reason, comp = param_planner.select_best_candidate(cands_noise, hysteresis_margin=0.02)
        self.assertEqual(sel['trial_id'], 'static_baseline')
        self.assertEqual(reason, 'retained_static_baseline_within_hysteresis')
        self.assertAlmostEqual(comp['estimated_speedup_ratio'], 1.0)

        # Case 2: Faster candidates with invalid certs or failed budget are disqualified;
        # next valid candidate beating baseline by > 2% wins.
        cands_mixed = [
            make_cand('static_baseline', 1000.0, is_base=True),
            make_cand('bad_certs', 500.0, certs_ok=False),
            make_cand('bad_budget', 550.0, budget_ok=False),
            make_cand('good_winner', 850.0, certs_ok=True, budget_ok=True),
        ]
        sel2, reason2, comp2 = param_planner.select_best_candidate(cands_mixed, hysteresis_margin=0.02)
        self.assertEqual(sel2['trial_id'], 'good_winner')
        self.assertEqual(reason2, 'lowest_estimated_e2e_cost_within_budget')
        self.assertAlmostEqual(comp2['estimated_speedup_ratio'], 1000.0 / 850.0, places=4)
        self.assertEqual(comp2['eligible_count'], 2)

    # ------------------------------------------------------------------
    # 5. Polynomial quality scoring (polyselect hook + fallback)
    # ------------------------------------------------------------------
    def test_evaluate_polynomial_quality_uses_polyselect_when_available_and_falls_back(self) -> None:
        poly_info = param_planner.read_poly_file(self.poly_file)
        settings = param_planner.normalize_params(_c130_static_baseline())

        # Fallback path (when score_polynomial is absent).
        with patch.object(param_planner._polyselect_mod, 'score_polynomial', None, create=True):
            q_fallback = param_planner.evaluate_polynomial_quality(
                poly_info, settings, poly_file=self.poly_file
            )
        for key in ('alpha_alg', 'alpha_rat', 'skew', 'log_norm', 'murphy_E_common', 'bf', 'bg', 'area', 'alpha_bound'):
            self.assertIn(key, q_fallback)
        self.assertEqual(q_fallback['parsed_murphy_E'], 1.23e-07)

        # Native tools.polyselect.score_polynomial path when exported.
        fake_score = {
            'alpha_alg': -3.25,
            'alpha_rat': -0.1,
            'skew': 12.5,
            'log_norm': 42.0,
            'murphy_E_common': 9.87e-08,
            'bf': 1 << 28,
            'bg': 1 << 28,
            'area': 1e12,
            'alpha_bound': 2000,
        }
        with patch.object(
            param_planner._polyselect_mod,
            'score_polynomial',
            return_value=fake_score,
            create=True,
        ) as mock_scorer:
            q_native = param_planner.evaluate_polynomial_quality(
                poly_info, settings, poly_file=self.poly_file
            )
        mock_scorer.assert_called_once()
        self.assertEqual(q_native['alpha_alg'], -3.25)
        self.assertEqual(q_native['murphy_E_common'], 9.87e-08)

    # ------------------------------------------------------------------
    # 6. End-to-end run_planner (mocked) + load_plan_cli_flags validation
    # ------------------------------------------------------------------
    def test_run_planner_end_to_end_and_load_plan_cli_flags(self) -> None:
        work_dir = self.root / 'plan_work'
        base_settings = {
            'degree': 3,
            'B': 4000,
            'lp': 1 << 16,
            'k': 2,
            'width': 512,
            'height': 128,
            'q': 0,
            'q_min': 2000,
            'q_max': 1 << 16,
            'lpb0': 0,
            'lpb1': 0,
            'mfb0': 32,
            'mfb1': 32,
        }

        def fake_run_sample(binary, poly, directory, job, tiles, env):
            directory.mkdir(parents=True, exist_ok=True)
            # Make wider B or deeper cofactor yield notably higher unique/s so an alternative wins.
            boost = 1.45 if (job['B'] > 4000 or job['curves'] >= 8) else 1.0
            sieve_sec = 2.0 / boost
            unique = int(400 * boost)
            raw = int(unique * 1.15)
            return {
                'tile_count': tiles,
                'raw_reports': raw,
                'unique_relations': unique,
                'duplicate_relations': raw - unique,
                'duplicate_rate': (raw - unique) / float(raw),
                'full_smooth_relations': unique // 2,
                'process_seconds': sieve_sec + 0.1,
                'setup_seconds': 0.05,
                'backend_seconds': sieve_sec * 0.9,
                'sieve_seconds': sieve_sec,
                'unique_per_sieve_second': unique / sieve_sec,
                'unique_per_process_second': unique / (sieve_sec + 0.1),
                'peak_rss_bytes': 128 * 1024 * 1024,
            }

        def fake_verify_certs(dirs, trial_job, **kwargs):
            return {
                'certificates_checked': 100,
                'certificates_valid': 100,
                'certificates_invalid': 0,
                'certificates_all_valid': True,
                'certificate_errors': [],
            }

        def fake_msieve_filter(dirs, fwork, trial_job, msieve_exec, **kwargs):
            return {
                'backend': 'msieve',
                'needs_more_relations': False,
                'distinct_relations': 1200,
                'raw_reports': 1380,
                'post_filter_excess': 80,
                'matrix_rows': 400,
                'matrix_cols': 480,
                'matrix_nnz': 12000,
                'filter_seconds': 0.8,
                'peak_rss_bytes': 96 * 1024 * 1024,
            }

        parser = param_planner.build_parser()
        args = parser.parse_args([
            '--binary', str(self.fake_bin),
            '--n', '10763',
            '--poly-file', str(self.poly_file),
            '--msieve-binary', str(self.fake_msieve),
            '--work-dir', str(work_dir),
            '--pilot-tiles', '16',
            '--repeat', '2',
            '--max-trials', '5',
            '--seed', '42',
            '--filter',
            '--threads', '8',
            '--holdout-label', 'unit-holdout-10763',
            '--skip-warmup',
        ])

        with (
            patch.object(param_planner.subprocess, 'check_output', return_value=json.dumps(base_settings)),
            patch.object(param_planner, 'run_sample', side_effect=fake_run_sample),
            patch.object(param_planner, 'verify_relation_certificates', side_effect=fake_verify_certs),
            patch.object(param_planner, 'run_msieve_filter', side_effect=fake_msieve_filter),
        ):
            plan = param_planner.run_planner(args)

        plan_json_path = work_dir / 'plan.json'
        plan_md_path = work_dir / 'plan.md'
        self.assertTrue(plan_json_path.is_file())
        self.assertTrue(plan_md_path.is_file())

        self.assertEqual(plan['schema_version'], param_planner.PLAN_SCHEMA_VERSION)
        self.assertEqual(plan['seed'], 42)
        self.assertEqual(plan['n'], '10763')
        self.assertEqual(plan['holdout_label'], 'unit-holdout-10763')
        self.assertEqual(plan['completion_status'], 'pilot_only_estimated')
        self.assertEqual(len(plan['candidates']), 5)
        self.assertTrue(plan['candidates'][0]['is_static_baseline'])
        self.assertEqual(plan['candidates'][0]['trial_id'], 'static_baseline')
        for cand in plan['candidates']:
            self.assertEqual(cand['completion_status'], 'pilot_only_estimated')
            self.assertEqual(cand['cost_model']['estimation_mode'], 'actual_post_filter_matrix')
            self.assertTrue(cand['pilot_metrics']['certificates_all_valid'])
            self.assertTrue(cand['resource_check']['passed'])

        # Markdown report includes table, disclaimer, and selected flags.
        md_text = plan_md_path.read_text(encoding='utf-8')
        self.assertIn('pilot_only_estimated', md_text)
        self.assertIn('static_baseline', md_text)
        self.assertIn('## Selected CLI Flags', md_text)

        # load_plan_cli_flags succeeds for matching N and polynomial.
        loaded_plan, cli_flags = param_planner.load_plan_cli_flags(
            plan_json_path, expected_n=10763, poly_file=self.poly_file
        )
        self.assertEqual(loaded_plan['selected_trial_id'], plan['selected_trial_id'])
        self.assertEqual(cli_flags, plan['selected_cli_flags'])
        for required_flag in ('--B', '--lp', '--lpb0', '--lpb1', '--mfb0', '--mfb1', '--k', '--width', '--height', '--curves', '--ecm-b1', '--ecm-b2', '--rho'):
            self.assertIn(required_flag, cli_flags)

        # Reject mismatched N.
        with self.assertRaisesRegex(ValueError, 'plan N mismatch'):
            param_planner.load_plan_cli_flags(
                plan_json_path, expected_n=99999, poly_file=self.poly_file
            )

        # Reject tampered polynomial file.
        tampered_poly = self.root / 'tampered.poly'
        tampered_poly.write_text(_sample_poly_text(10763) + '# tampered\n', encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'SHA-256 mismatch'):
            param_planner.load_plan_cli_flags(
                plan_json_path, expected_n=10763, poly_file=tampered_poly
            )

        # Reject disallowed CLI flag injected into plan.json.
        bad_plan_path = self.root / 'bad_plan.json'
        bad_plan = json.loads(plan_json_path.read_text(encoding='utf-8'))
        bad_plan['selected_cli_flags'] = ['--evil-flag', '1']
        bad_plan_path.write_text(json.dumps(bad_plan), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'disallowed CLI flag'):
            param_planner.load_plan_cli_flags(bad_plan_path, expected_n=10763, poly_file=self.poly_file)

        # Reject selected_params with lpb >= 48.
        bad_lpb_plan = json.loads(plan_json_path.read_text(encoding='utf-8'))
        bad_lpb_plan['selected_params']['lpb1'] = 48
        bad_lpb_path = self.root / 'bad_lpb_plan.json'
        bad_lpb_path.write_text(json.dumps(bad_lpb_plan), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'violate Msieve lpb < 48'):
            param_planner.load_plan_cli_flags(bad_lpb_path, expected_n=10763, poly_file=self.poly_file)

    def test_run_planner_pilot_only_and_tight_vram_fallback(self) -> None:
        work_dir = self.root / 'plan_tight_vram'
        # Baseline 8192x4096 uses ~506 MiB VRAM; set tight 350 MiB budget so baseline
        # violates VRAM while smaller geometry 4096x4096 (~300 MiB) passes!
        base_settings = {
            'degree': 3,
            'B': 50_000,
            'lp': 1 << 20,
            'k': 2,
            'width': 8192,
            'height': 4096,
            'q': 0,
            'q_min': 1_000_000,
            'q_max': 1 << 20,
            'lpb0': 0,
            'lpb1': 0,
            'mfb0': 40,
            'mfb1': 40,
        }

        def fake_run_sample(binary, poly, directory, job, tiles, env):
            directory.mkdir(parents=True, exist_ok=True)
            return {
                'tile_count': tiles,
                'raw_reports': 500,
                'unique_relations': 450,
                'duplicate_relations': 50,
                'duplicate_rate': 0.1,
                'full_smooth_relations': 200,
                'process_seconds': 1.2,
                'setup_seconds': 0.05,
                'backend_seconds': 1.0,
                'sieve_seconds': 1.0,
                'unique_per_sieve_second': 450.0,
                'unique_per_process_second': 375.0,
                'peak_rss_bytes': 128 * 1024 * 1024,
            }

        def fake_verify_certs(dirs, trial_job, **kwargs):
            return {
                'certificates_checked': 100,
                'certificates_valid': 100,
                'certificates_invalid': 0,
                'certificates_all_valid': True,
                'certificate_errors': [],
            }

        parser = param_planner.build_parser()
        args = parser.parse_args([
            '--binary', str(self.fake_bin),
            '--n', '10763',
            '--poly-file', str(self.poly_file),
            '--work-dir', str(work_dir),
            '--vram-budget-mib', '350',
            '--pilot-tiles', '16',
            '--repeat', '1',
            '--max-trials', '8',
            '--seed', '42',
            '--threads', '8',
            '--skip-warmup',
        ])

        with (
            patch.object(param_planner, 'run_sample', side_effect=fake_run_sample),
            patch.object(param_planner, 'verify_relation_certificates', side_effect=fake_verify_certs),
        ):
            plan = param_planner.run_planner(args, static_baseline_override=base_settings)

        self.assertFalse(plan['candidates'][0]['resource_check']['passed'])
        self.assertEqual(
            plan['baseline_vs_selected']['selection_reason'],
            'baseline_ineligible_selected_best_feasible',
        )
        self.assertNotEqual(plan['selected_trial_id'], 'static_baseline')
        selected_cand = next(c for c in plan['candidates'] if c['trial_id'] == plan['selected_trial_id'])
        self.assertTrue(selected_cand['resource_check']['passed'])
        self.assertEqual(selected_cand['cost_model']['estimation_mode'], 'pilot_yield_extrapolated_cost_model')
        self.assertLess(selected_cand['params']['width'] * selected_cand['params']['height'], 8192 * 4096)

    def test_cross_q_duplicate_model_and_ample_vram_geometry_priority(self):
        # Under ample single-GPU VRAM (20 GiB), larger tile area (2w x 2h) is prioritized first,
        # and qmin_05x is not generated when q_min < B.
        budget = param_planner.load_budget_profile(None, param_planner.DEFAULT_BUDGET_PROFILE)
        base = {
            'degree': 4, 'B': 400000, 'lp': 1 << 23, 'k': 2,
            'width': 2048, 'height': 1024, 'q': 0, 'q_min': 200000, 'q_max': 1 << 23,
            'lpb0': 0, 'lpb1': 0, 'mfb0': 128, 'mfb1': 128,
        }
        cands, _ = param_planner.generate_candidates(
            base, {'skew': 50000.0, 'alpha_alg': -5.0}, budget_limits=budget, max_trials=6, seed=30,
        )
        ids = [c['trial_id'] for c in cands]
        self.assertIn('geometry_4096x2048', ids)
        self.assertNotIn('q_range_qmin_05x', ids)

        # Lowering q_min well below B increases modeled cumulative raw relations / E2E cost
        # even when a tiny pilot reports near-zero local duplicate_rate.
        pilot = {'tile_count': 64, 'unique_relations': 3000, 'duplicate_rate': 0.002, 'unique_per_sieve_second': 10000.0}
        cost_hi_q = param_planner.estimate_e2e_cost(dict(base, q_min=200000), pilot, threads=16)
        cost_lo_q = param_planner.estimate_e2e_cost(dict(base, q_min=25000), pilot, threads=16)
        self.assertGreater(cost_lo_q['est_raw_relations'], cost_hi_q['est_raw_relations'])
        self.assertGreater(cost_lo_q['total_estimated_seconds'], cost_hi_q['total_estimated_seconds'])


if __name__ == '__main__':
    unittest.main()
