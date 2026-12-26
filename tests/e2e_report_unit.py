"""Unit tests for tools/e2e_report.py and docs/budgets/m1-m2-budget.json."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from tools import e2e_report


def _sample_budget():
    return {
        'schema_version': 1,
        'stage_share_gates': {
            'issue_25_gpu_idle_pct': 10.0,
            'issue_34_la_e2e_pct': 20.0,
            'issue_37_collection_e2e_pct': 70.0,
        },
        'profiles': {
            'M1_single_gpu_e2e_24gib': {
                'verified_on_hardware': True,
                'basis': 'measured_rtx4090_24gib_windows11_wddm',
                'vram_reserved_budget_bytes': 20 * 1024 ** 3,
                'host_ram_budget_bytes': 24 * 1024 ** 3,
                'disk_budget_bytes': 64 * 1024 ** 3,
                'wddm_dispatch_p99_ms': 250.0,
                'wddm_dispatch_max_ms': 1000.0,
                'measurement_overhead_max_pct': 5.0,
                'checkpoint_overhead_max_pct': 2.0,
                'max_lost_work_units': 1,
            },
            'M2_large_scale_96gib_envelope': {
                'verified_on_hardware': False,
                'basis': 'model_extrapolation_adr_0006',
                'vram_reserved_budget_bytes': 88 * 1024 ** 3,
                'host_ram_budget_bytes': 64 * 1024 ** 3,
                'disk_budget_bytes': 1024 * 1024 ** 3,
                'wddm_dispatch_p99_ms': 250.0,
                'wddm_dispatch_max_ms': 1000.0,
                'measurement_overhead_max_pct': 5.0,
                'checkpoint_overhead_max_pct': 2.0,
                'max_lost_work_units': 1,
            },
        },
    }


def _sample_polyselect():
    return {
        'n': '12345',
        'wall_seconds': 50.0,
        'peak_rss_bytes': 200_000_000,
        'disk_bytes': 5_000_000,
    }


def _sample_timing_study():
    return {
        'overhead': {
            'cold': {'process_wall_seconds': 0.01, 'wall_seconds': 0.012},
            'warm': {'process_wall_seconds': 0.005, 'wall_seconds': 0.002},
        },
        'identical_relations_and_certificates': True,
        'complete_timing_samples': True,
        'groups': {
            'cold-off': {'nvrtc_compile_seconds': {'median': 18.0}},
            'warm-on': {
                'wall_seconds': {'median': 400.0},
                'fb_setup_seconds': {'median': 5.0},
                'nvrtc_compile_seconds': {'median': 0.0},
                'gpu_estimated_sum_ms': {'median': 900_000.0},
                'gpu_stage_setup_ms': {'median': 45_000.0},
                'gpu_stage_sieve_ms': {'median': 450_000.0},
                'gpu_stage_resieve_ms': {'median': 270_000.0},
                'gpu_stage_cofactor_ms': {'median': 90_000.0},
                'gpu_stage_certificate_ms': {'median': 45_000.0},
                'gpu_stage_setup_work_share': {'median': 0.05},
                'gpu_stage_sieve_work_share': {'median': 0.50},
                'gpu_stage_resieve_work_share': {'median': 0.30},
                'gpu_stage_cofactor_work_share': {'median': 0.10},
                'gpu_stage_certificate_work_share': {'median': 0.05},
                'verify_seconds': {'median': 80.0},
                'commit_seconds': {'median': 25.0},
                'queue_wait_seconds': {'median': 10.0},
                'host_other_seconds': {'median': 5.0},
                'backend_seconds': {'median': 1100.0},
                'gpu_memory_requested_peak': {'max': 1_200_000_000},
                'gpu_memory_live_bucket_peak': {'max': 1_400_000_000},
                'gpu_memory_reserved_peak': {'max': 1_600_000_000},
                'gpu_memory_h2d_bytes': {'max': 300_000_000},
                'gpu_memory_d2h_bytes': {'max': 500_000_000},
                'stage_rss_fb_peak_bytes': {'max': 150_000_000},
                'stage_rss_collection_peak_bytes': {'max': 450_000_000},
                'process_vram_peak_bytes': {'max': 2_500_000_000},
                'process_vram_samples': {'max': 12},
            },
        },
        'runs': [
            {
                'cache_state': 'warm',
                'timing': 'on',
                'process_vram_peak_bytes': 2_500_000_000,
                'process_vram_samples': 12,
                'process_vram_method': 'pdh_sampled',
                'process_vram_is_lifetime_upper_bound': False,
                'kernel_times': [
                    {'stage': 'sieve', 'kernel': 'walk', 'p99_upper_ms': 12.5, 'max_ms': 18.0},
                ],
            }
        ],
    }


def _sample_filtering(*, la_seconds=50.0, product_verified=True, la_rss=800_000_000):
    return {
        'backend': 'msieve',
        'collection_seconds': 505.0,
        'collection_sieve_seconds': 500.0,
        'fb_setup_seconds': 5.0,
        'shard_scan_seconds': 2.0,
        'import_seconds': 8.0,
        'dedup_seconds': 150.0,
        'product_verified': product_verified,
        'phases': {
            'filter': [{'seconds': 120.0, 'peak_rss_bytes': 600_000_000}],
            'la': [{'seconds': la_seconds, 'peak_rss_bytes': la_rss}],
            'sqrt': [{'seconds': 25.0, 'peak_rss_bytes': 300_000_000}],
        },
        'stage_rss_bytes': {
            'fb': 150_000_000,
            'collection': 450_000_000,
            'import': {'peak_bytes': 220_000_000},
            'dedup': 550_000_000,
            'filter': 600_000_000,
            'la': la_rss,
            'sqrt': 300_000_000,
        },
        'stage_disk_bytes': {
            'relation_dir_bytes': 1_000_000_000,
            'imports_dir_bytes': 400_000_000,
            'imports_sqlite_bytes': 50_000_000,
            'msieve_dir_bytes': 800_000_000,
            'work_dir_bytes': 1_500_000_000,
            'peak_disk_bytes': 2_500_000_000,
        },
    }


def _sample_comparison(*, syndrome_zero=True, product_verified=True):
    return {
        'msieve': {'product_verified': product_verified},
        'same_matrix': {
            'msieve_dependencies': {'syndrome_zero': syndrome_zero, 'rank': 64},
        },
    }


def _sample_checkpoint_overhead(*, overhead_pct=0.8, lost_units=1):
    return {
        'uninterrupted_wall_seconds': 100.0,
        'interrupted_resumed_wall_seconds': 101.5,
        'checkpoint_write_seconds': overhead_pct,
        'checkpoint_bytes_written': 2_000_000,
        'checkpoint_overhead_pct': overhead_pct,
        'lost_work_units': lost_units,
    }


class E2EReportTest(unittest.TestCase):
    def test_budget_manifest_schema_and_96gib_flag(self):
        candidates = [
            Path(__file__).resolve().parent.parent / 'docs' / 'budgets' / 'm1-m2-budget.json',
            Path('docs/budgets/m1-m2-budget.json'),
        ]
        manifest_path = next((p for p in candidates if p.is_file()), None)
        self.assertIsNotNone(manifest_path, f'budget manifest not found in {candidates}')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        self.assertEqual(manifest['schema_version'], 1)
        self.assertIn('M1_single_gpu_e2e_24gib', manifest['profiles'])
        self.assertIn('M2_large_scale_24gib_partial', manifest['profiles'])
        self.assertIn('M2_large_scale_96gib_envelope', manifest['profiles'])
        env96 = manifest['profiles']['M2_large_scale_96gib_envelope']
        self.assertFalse(env96['verified_on_hardware'])
        self.assertEqual(env96['basis'], 'model_extrapolation_adr_0006')
        self.assertEqual(manifest['stage_share_gates']['issue_25_gpu_idle_pct'], 10.0)
        self.assertEqual(manifest['stage_share_gates']['issue_34_la_e2e_pct'], 20.0)
        self.assertEqual(manifest['stage_share_gates']['issue_37_collection_e2e_pct'], 70.0)

    def test_non_overlapping_wall_partition_and_overlapping_gpu_isolation(self):
        report = e2e_report.build_e2e_report(
            budget=_sample_budget(),
            polyselect=_sample_polyselect(),
            timing_study=_sample_timing_study(),
            filtering=_sample_filtering(),
            comparison=_sample_comparison(),
            checkpoint_overhead=_sample_checkpoint_overhead(),
            gpu_idle_pct=7.9,
            total_active_wall_seconds=915.0,
        )
        part = report['top_level_wall_partition']
        stages = part['stages_seconds']
        # polyselect(50) + fb(5) + collection_active(500) + import(10) + dedup(150) + filter(120) + la(50) + sqrt(25) = 910.0
        self.assertAlmostEqual(stages['polyselect'], 50.0)
        self.assertAlmostEqual(stages['fb'], 5.0)
        self.assertAlmostEqual(stages['collection_active'], 500.0)
        self.assertAlmostEqual(stages['import'], 10.0)
        self.assertAlmostEqual(stages['dedup'], 150.0)
        self.assertAlmostEqual(stages['filter'], 120.0)
        self.assertAlmostEqual(stages['la'], 50.0)
        self.assertAlmostEqual(stages['sqrt'], 25.0)
        self.assertAlmostEqual(part['e2e_stage_sum_seconds'], 910.0)
        self.assertAlmostEqual(part['unaccounted_seconds'], 5.0)
        self.assertTrue(part['overlap_free'])
        # Top-level shares must sum to exactly 1.0 (never contaminated by overlapping GPU/host views).
        self.assertAlmostEqual(sum(part['stage_shares'].values()), 1.0, places=9)

        # Overlapping GPU kernel work shares & async host threads remain strictly separated.
        ov = report['overlapping_intra_collection']
        self.assertTrue(ov['overlaps_with_wall'])
        self.assertFalse(ov['added_to_e2e_wall'])
        self.assertAlmostEqual(ov['gpu_kernel_work_shares']['sieve'], 0.50)
        self.assertAlmostEqual(ov['gpu_kernel_work_shares']['resieve'], 0.30)
        self.assertAlmostEqual(ov['async_host_threads']['verify_seconds'], 80.0)
        self.assertAlmostEqual(ov['async_host_threads']['queue_wait_seconds'], 10.0)

        # Fallback subtraction when legacy filtering.json lacks collection_sieve_seconds.
        legacy_filt = _sample_filtering()
        legacy_filt.pop('collection_sieve_seconds')
        rep_legacy = e2e_report.build_e2e_report(filtering=legacy_filt)
        self.assertAlmostEqual(rep_legacy['top_level_wall_partition']['stages_seconds']['fb'], 5.0)
        self.assertAlmostEqual(rep_legacy['top_level_wall_partition']['stages_seconds']['collection_active'], 500.0)

        # Overlap violation detection if provided total wall < sum of stages.
        rep_overlap = e2e_report.build_e2e_report(
            filtering=_sample_filtering(),
            total_active_wall_seconds=100.0,
        )
        self.assertFalse(rep_overlap['top_level_wall_partition']['overlap_free'])
        self.assertLess(rep_overlap['top_level_wall_partition']['unaccounted_seconds'], 0.0)

    def test_missing_optional_stages_handled_cleanly(self):
        bench_only = {
            'stats': {
                'fb_setup_seconds': {'median': 1.2},
                'wall_seconds': {'median': 10.8},
                'gpu_memory_reserved_peak': {'max': 500_000_000},
            },
            'runs': [{'fb_setup_seconds': 1.2, 'wall_seconds': 10.8}],
        }
        report = e2e_report.build_e2e_report(bench=bench_only)
        part = report['top_level_wall_partition']
        self.assertIsNone(part['stages_seconds']['polyselect'])
        self.assertIsNone(part['stages_seconds']['la'])
        self.assertAlmostEqual(part['e2e_stage_sum_seconds'], 12.0)
        self.assertEqual(report['measurement_overhead']['status'], 'not_measured')
        self.assertEqual(report['checkpoint_overhead']['status'], 'not_measured')
        self.assertEqual(report['gates']['issue_25']['status'], 'insufficient_data')
        self.assertEqual(report['gates']['issue_34']['verdict'], 'insufficient_data')

    def test_issue_34_gate_defer_vs_adopt_triggers(self):
        # 1. LA < 20%, syndrome_zero=True, product_verified=True, RAM within budget -> defer_cpu_sufficient.
        rep_defer = e2e_report.build_e2e_report(
            budget=_sample_budget(),
            polyselect=_sample_polyselect(),
            filtering=_sample_filtering(la_seconds=50.0, product_verified=True),
            comparison=_sample_comparison(syndrome_zero=True, product_verified=True),
        )
        g34 = rep_defer['gates']['issue_34']
        self.assertEqual(g34['verdict'], 'defer_cpu_sufficient')
        self.assertLess(g34['la_e2e_share'], 0.20)
        self.assertTrue(g34['msieve_correctness_ok'])
        self.assertTrue(g34['wddm_spmv_chunking']['spmv_chunking_required_under_wddm'])

        # 2. LA >= 20% -> adopt_gpu_la_needed.
        rep_high_la = e2e_report.build_e2e_report(
            budget=_sample_budget(),
            polyselect=_sample_polyselect(),
            filtering=_sample_filtering(la_seconds=400.0, product_verified=True),
            comparison=_sample_comparison(syndrome_zero=True, product_verified=True),
        )
        g34_high = rep_high_la['gates']['issue_34']
        self.assertEqual(g34_high['verdict'], 'adopt_gpu_la_needed')
        self.assertGreaterEqual(g34_high['la_e2e_share'], 0.20)
        self.assertIn('la_e2e_share_ge_20pct', g34_high['reasons'])

        # 3. LA < 20% BUT Msieve syndrome_zero=False -> adopt_gpu_la_needed.
        rep_bad_syn = e2e_report.build_e2e_report(
            budget=_sample_budget(),
            filtering=_sample_filtering(la_seconds=10.0, product_verified=True),
            comparison=_sample_comparison(syndrome_zero=False, product_verified=True),
        )
        self.assertEqual(rep_bad_syn['gates']['issue_34']['verdict'], 'adopt_gpu_la_needed')
        self.assertIn('msieve_syndrome_nonzero', rep_bad_syn['gates']['issue_34']['reasons'])

        # 4. LA < 20% BUT product_verified=False -> adopt_gpu_la_needed.
        rep_bad_prod = e2e_report.build_e2e_report(
            budget=_sample_budget(),
            filtering=_sample_filtering(la_seconds=10.0, product_verified=False),
            comparison=_sample_comparison(syndrome_zero=True, product_verified=False),
        )
        self.assertEqual(rep_bad_prod['gates']['issue_34']['verdict'], 'adopt_gpu_la_needed')
        self.assertIn('msieve_product_not_verified', rep_bad_prod['gates']['issue_34']['reasons'])

        # 5. LA RSS exceeds host RAM budget -> adopt_gpu_la_needed.
        rep_ram = e2e_report.build_e2e_report(
            budget=_sample_budget(),
            filtering=_sample_filtering(la_seconds=10.0, product_verified=True, la_rss=30 * 1024 ** 3),
            comparison=_sample_comparison(syndrome_zero=True, product_verified=True),
        )
        self.assertEqual(rep_ram['gates']['issue_34']['verdict'], 'adopt_gpu_la_needed')
        self.assertIn('la_host_rss_exceeds_budget', rep_ram['gates']['issue_34']['reasons'])

    def test_gates_25_36_37_and_m1_m2_budget_pass_fail(self):
        # Passing M1 run
        rep_pass = e2e_report.build_e2e_report(
            budget=_sample_budget(),
            profile='M1_single_gpu_e2e_24gib',
            polyselect=_sample_polyselect(),
            timing_study=_sample_timing_study(),
            filtering=_sample_filtering(),
            comparison=_sample_comparison(),
            checkpoint_overhead=_sample_checkpoint_overhead(overhead_pct=0.9, lost_units=1),
            gpu_idle_pct=8.5,
        )
        self.assertTrue(rep_pass['budget_compliance']['compliant'])
        self.assertTrue(rep_pass['budget_compliance']['verified_on_hardware'])
        self.assertEqual(rep_pass['gates']['issue_25']['status'], 'deferred')
        self.assertEqual(rep_pass['gates']['issue_36']['status'], 'within_budget')
        self.assertEqual(rep_pass['gates']['issue_37']['gate_a_collection']['status'], 'deferred')
        self.assertFalse(rep_pass['gates']['issue_37']['gate_b_la_capacity']['multi_gpu_allowed'])

        # Failing M1 run (VRAM > 20 GiB, overhead > 5%, ckpt > 2%, idle >= 10%, collection > 70%)
        bad_study = _sample_timing_study()
        bad_study['overhead']['warm']['wall_seconds'] = 0.08
        bad_study['groups']['warm-on']['gpu_memory_reserved_peak']['max'] = 22 * 1024 ** 3
        bad_study['runs'][0]['kernel_times'][0]['p99_upper_ms'] = 300.0
        bad_filt = _sample_filtering(la_seconds=10.0)
        bad_filt['collection_sieve_seconds'] = 2000.0
        rep_fail = e2e_report.build_e2e_report(
            budget=_sample_budget(),
            profile='M1_single_gpu_e2e_24gib',
            timing_study=bad_study,
            filtering=bad_filt,
            checkpoint_overhead=_sample_checkpoint_overhead(overhead_pct=3.5, lost_units=2),
            gpu_idle_pct=12.5,
        )
        self.assertFalse(rep_fail['budget_compliance']['compliant'])
        failed = set(rep_fail['budget_compliance']['failed_checks'])
        self.assertTrue({
            'vram_reserved_bytes', 'measurement_overhead_pct',
            'checkpoint_overhead_pct', 'lost_work_units', 'wddm_dispatch_p99_ms',
        }.issubset(failed))
        self.assertEqual(rep_fail['gates']['issue_25']['status'], 'triggered')
        self.assertEqual(rep_fail['gates']['issue_36']['status'], 'exceeded_ooc_required')
        self.assertEqual(rep_fail['gates']['issue_37']['gate_a_collection']['status'], 'triggered')

        # 96 GiB envelope explicitly reports verified_on_hardware=False
        rep_96 = e2e_report.build_e2e_report(
            budget=_sample_budget(),
            profile='M2_large_scale_96gib_envelope',
            timing_study=_sample_timing_study(),
            filtering=_sample_filtering(),
        )
        self.assertFalse(rep_96['budget_compliance']['verified_on_hardware'])
        self.assertEqual(rep_96['budget_compliance']['basis'], 'model_extrapolation_adr_0006')

    def test_cli_json_and_csv_export(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'budget.json').write_text(json.dumps(_sample_budget()), encoding='utf-8')
            (root / 'selection.json').write_text(json.dumps(_sample_polyselect()), encoding='utf-8')
            (root / 'study.json').write_text(json.dumps(_sample_timing_study()), encoding='utf-8')
            (root / 'filtering.json').write_text(json.dumps(_sample_filtering()), encoding='utf-8')
            (root / 'comparison.json').write_text(json.dumps(_sample_comparison()), encoding='utf-8')
            (root / 'ckpt.json').write_text(json.dumps(_sample_checkpoint_overhead()), encoding='utf-8')
            out_json = root / 'out' / 'e2e_baseline.json'
            out_csv = root / 'out' / 'e2e_baseline.csv'

            rc = e2e_report.main([
                '--budget', str(root / 'budget.json'),
                '--polyselect', str(root / 'selection.json'),
                '--timing-study', str(root / 'study.json'),
                '--filtering', str(root / 'filtering.json'),
                '--comparison', str(root / 'comparison.json'),
                '--checkpoint-overhead', str(root / 'ckpt.json'),
                '--out-json', str(out_json),
                '--out-csv', str(out_csv),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_csv.is_file())

            saved = json.loads(out_json.read_text(encoding='utf-8'))
            self.assertEqual(saved['schema_version'], 1)
            self.assertTrue(saved['top_level_wall_partition']['overlap_free'])
            self.assertEqual(saved['gates']['issue_34']['verdict'], 'defer_cpu_sufficient')

            with out_csv.open('r', encoding='utf-8', newline='') as f:
                rows = list(csv.DictReader(f))
            metrics = {r['metric']: r for r in rows}
            self.assertIn('e2e_stage_sum_seconds', metrics)
            self.assertEqual(metrics['e2e_stage_sum_seconds']['overlap_free'], 'True')
            self.assertIn('gpu_stage_sieve_work_share', metrics)
            self.assertEqual(metrics['gpu_stage_sieve_work_share']['overlap_free'], 'False')
            self.assertEqual(metrics['issue_34_verdict']['value'], 'defer_cpu_sufficient')


if __name__ == '__main__':
    unittest.main()
