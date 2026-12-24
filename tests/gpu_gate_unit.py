"""CPU-only unit tests for tools/gpu_gate.py (report validation, parsers, CLI)."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tools import gpu_gate


VALID_COMMIT = 'a' * 40
VALID_SHA_NATIVE = '1' * 64
VALID_SHA_CPU = '2' * 64


def make_valid_report() -> dict:
    return {
        'schema_version': gpu_gate.SCHEMA_VERSION,
        'overall_status': 'PASS',
        'provenance': {
            'timestamp_utc': '2026-12-24T00:00:00+00:00',
            'git_commit': VALID_COMMIT,
            'git_dirty': False,
            'os': 'Windows-11-10.0.26100-SP0',
            'system': 'Windows',
            'machine': 'AMD64',
            'python_version': '3.12.10',
            'gpu_index': 0,
            'gpu_name': 'NVIDIA GeForce RTX 4090',
            'driver_version': '580.12',
            'cuda_version': '13.0',
            'binaries': {
                'gnfs_native': {'path': '/bin/gnfs_native', 'sha256': VALID_SHA_NATIVE},
                'gnfs_cpu': {'path': '/bin/gnfs_cpu', 'sha256': VALID_SHA_CPU},
            },
        },
        'gates': {
            name: {
                'status': 'PASS',
                'duration_seconds': 1.25,
                'evidence': f'{name} verified ok',
            }
            for name in gpu_gate.REQUIRED_GATES
        },
    }


class GpuGateValidationTest(unittest.TestCase):
    def test_valid_six_gate_report_passes(self):
        report = make_valid_report()
        ok, errors = gpu_gate.validate_report(report)
        self.assertTrue(ok, errors)
        self.assertEqual(errors, [])

    def test_rejects_not_run_skipped_fail_and_missing_gates(self):
        for bad_status in ('NOT_RUN', 'SKIPPED', 'FAIL', 'UNKNOWN'):
            report = make_valid_report()
            report['gates']['operational_profile']['status'] = bad_status
            ok, errors = gpu_gate.validate_report(report)
            self.assertFalse(ok)
            self.assertTrue(
                any('operational_profile' in e and bad_status in e for e in errors),
                errors,
            )

        report_missing = make_valid_report()
        del report_missing['gates']['resume']
        ok, errors = gpu_gate.validate_report(report_missing)
        self.assertFalse(ok)
        self.assertTrue(any('resume' in e for e in errors), errors)

    def test_rejects_missing_or_invalid_provenance_and_old_cuda(self):
        cases = [
            ('git_commit', ''),
            ('git_commit', 'shortsha'),
            ('gpu_name', ''),
            ('driver_version', None),
            ('cuda_version', None),
            ('cuda_version', '12.8'),
            ('os', ''),
        ]
        for field, bad_val in cases:
            report = make_valid_report()
            report['provenance'][field] = bad_val
            ok, errors = gpu_gate.validate_report(report)
            self.assertFalse(ok, (field, bad_val))
            self.assertTrue(any(field in e for e in errors), (field, errors))

        report_bad_bin = make_valid_report()
        report_bad_bin['provenance']['binaries']['gnfs_native']['sha256'] = 'deadbeef'
        ok, errors = gpu_gate.validate_report(report_bad_bin)
        self.assertFalse(ok)
        self.assertTrue(any('gnfs_native' in e for e in errors), errors)

    def test_render_markdown_contains_provenance_all_gates_and_verdict(self):
        report = make_valid_report()
        md = gpu_gate.render_markdown(report)
        self.assertIn(VALID_COMMIT, md)
        self.assertIn('580.12', md)
        self.assertIn('13.0', md)
        self.assertIn('NVIDIA GeForce RTX 4090', md)
        self.assertIn('`PASS`', md)
        for gate_name in gpu_gate.REQUIRED_GATES:
            self.assertIn(f'`{gate_name}`', md)


class GpuGateParserTest(unittest.TestCase):
    def test_parse_exact_audit_valid_and_malformed(self):
        log = (
            '[2026-12-24 12:00:00.000] exact_audit tile=0 exact=120 backend=120 '
            'both=120 missed_by_sieve=0 missed_by_cofactor=0 backend_only=0\n'
            '[2026-12-24 12:00:01.000] exact_audit tile=1 exact=80 backend=80 '
            'both=80 missed_by_sieve=0 missed_by_cofactor=0 backend_only=0\n'
            '[2026-12-24 12:00:01.500] exact_audit total exact=200 backend=200 '
            'both=200 missed_by_sieve=0 missed_by_cofactor=0 recall=1\n'
        )
        parsed = gpu_gate.parse_exact_audit(log)
        self.assertEqual(parsed['exact'], 200)
        self.assertEqual(parsed['backend_only'], 0)
        self.assertEqual(parsed['missed_by_sieve'], 0)
        self.assertEqual(parsed['missed_by_cofactor'], 0)
        self.assertEqual(parsed['recall'], 1.0)
        self.assertEqual(len(parsed['tiles']), 2)

        with self.assertRaises(ValueError):
            gpu_gate.parse_exact_audit('no audit lines here')

        bad_tile = (
            'exact_audit tile=0 exact=10 backend=11 both=10 '
            'missed_by_sieve=0 missed_by_cofactor=0 backend_only=0\n'
            'exact_audit total exact=10 backend=11 both=10 '
            'missed_by_sieve=0 missed_by_cofactor=0 recall=1\n'
        )
        with self.assertRaises(ValueError):
            gpu_gate.parse_exact_audit(bad_tile)

    def test_parse_bitmap_audit_valid_and_mismatch(self):
        log = (
            '[2026-12-24 12:00:00.000] sieve_bitmap_audit width=4096 height=2048 '
            'matched_words=262144 points=8388608\n'
        )
        recs = gpu_gate.parse_bitmap_audit(log)
        self.assertEqual(len(recs), 1)
        self.assertEqual(recs[0]['matched_words'], 262144)

        with self.assertRaises(ValueError):
            gpu_gate.parse_bitmap_audit(
                'error: fused/unfused exact mark bitmap mismatch at word 42\n'
            )

        with self.assertRaises(ValueError):
            gpu_gate.parse_bitmap_audit(
                'sieve_bitmap_audit width=4096 height=2048 matched_words=100 points=8388608\n'
            )

    def test_parse_gpu_memory_valid_and_missing(self):
        log = (
            '[2026-12-24 12:00:00.000] gpu_pool budget_bytes=1048576 available_bytes=8000000 '
            'total_bytes=16000000 requested_budget_bytes=1048576\n'
            '[2026-12-24 12:00:01.000] gpu_pool current_requested=0 current_live_rounded=0 '
            'current_reserved=65536 free_cached=65536 padding=0 padding_peak=4096 '
            'cache_limit=268435456 budget=1048576 evictions=3 budget_retries=4 '
            'allocation_ooms=0 cross_stream_hits=2\n'
            '[2026-12-24 12:00:01.000] gpu_memory requested_peak=524288 reserved_peak=917504 '
            'live_bucket_peak=786432 allocs=10 cache_hits=25 trims=3 h2d_bytes=100 d2h_bytes=200\n'
        )
        mem = gpu_gate.parse_gpu_memory(log)
        self.assertEqual(mem['budget'], 1048576)
        self.assertEqual(mem['reserved_peak'], 917504)
        self.assertEqual(mem['budget_retries'], 4)

        with self.assertRaises(ValueError):
            gpu_gate.parse_gpu_memory('gpu_memory requested_peak=100\n')

    def test_parse_factors_and_filter_stats(self):
        p, q = gpu_gate.parse_factors(
            'factor 1000000009 1000000007\n',
            gpu_gate.SMALL_N,
        )
        self.assertEqual((p, q), (1000000007, 1000000009))

        with self.assertRaises(ValueError):
            gpu_gate.parse_factors('factor 1 1000000016000000063\n', gpu_gate.SMALL_N)
        with self.assertRaises(ValueError):
            gpu_gate.parse_factors('factor 1000000007 1000000007\n', gpu_gate.SMALL_N)
        with self.assertRaises(ValueError):
            gpu_gate.parse_factors('no factor here\n', gpu_gate.SMALL_N)

        stats = gpu_gate.parse_filter_stats(
            'filter: 312 rows, singleton_removed=41 degree2_merged=19 '
            'reduced_rank=280 dependencies=32 initial_nnz=5000\n'
        )
        self.assertEqual(len(stats), 1)
        self.assertEqual(stats[0]['dependencies'], 32)
        self.assertEqual(stats[0]['reduced_rank'], 280)

    def test_canonical_shard_digest_order_invariance_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            d1 = Path(tmp) / 'run1'
            d2 = Path(tmp) / 'run2'
            d1.mkdir()
            d2.mkdir()

            (d1 / 'tile-0.rels').write_text(
                '# GNFS-GPU tile 0 q=1009 root=5 a0=1 b0=0 a1=0 b1=1 lo=0 j0=1 w=8 h=4\n'
                '3,2:5,2:b,3\n'
                '-5,1:7:11\n'
                '# Total 2 reports [0.00s/r, 2r/sq]\n',
                encoding='ascii',
            )
            (d1 / 'tile-1.rels').write_text(
                '# GNFS-GPU tile 1 q=1013 root=7 a0=1 b0=0 a1=0 b1=1 lo=0 j0=1 w=8 h=4\n'
                '3,2:2,5:3,b\n'
                '# Total 1 reports [0.00s/r, 1r/sq]\n',
                encoding='ascii',
            )
            # Reordered rows across tiles: multiset & dedup digests must match d1.
            (d2 / 'tile-0.rels').write_text(
                '# GNFS-GPU tile 0 q=1009 root=5 a0=1 b0=0 a1=0 b1=1 lo=0 j0=1 w=8 h=4\n'
                '-5,1:7:11\n'
                '# Total 1 reports [0.00s/r, 1r/sq]\n',
                encoding='ascii',
            )
            (d2 / 'tile-1.rels').write_text(
                '# GNFS-GPU tile 1 q=1013 root=7 a0=1 b0=0 a1=0 b1=1 lo=0 j0=1 w=8 h=4\n'
                '3,2:2,5:3,b\n'
                '3,2:5,2:b,3\n'
                '# Total 2 reports [0.00s/r, 2r/sq]\n',
                encoding='ascii',
            )

            dig1 = gpu_gate.canonical_shard_digest(d1)
            dig2 = gpu_gate.canonical_shard_digest(d2)
            self.assertEqual(dig1['raw_count'], 3)
            self.assertEqual(dig1['distinct_count'], 2)
            self.assertEqual(dig1['multiset_sha256'], dig2['multiset_sha256'])
            self.assertEqual(dig1['dedup_sha256'], dig2['dedup_sha256'])
            self.assertNotEqual(dig1['per_tile_sha256'], dig2['per_tile_sha256'])

            # Conflicting factorization for duplicate (a, b) must raise ValueError.
            bad = Path(tmp) / 'bad'
            bad.mkdir()
            (bad / 'tile-0.rels').write_text(
                '# GNFS-GPU tile 0 q=1009 root=5 a0=1 b0=0 a1=0 b1=1 lo=0 j0=1 w=8 h=4\n'
                '3,2:2,5:3,b\n'
                '3,2:2,7:3,b\n'
                '# Total 2 reports [0.00s/r, 2r/sq]\n',
                encoding='ascii',
            )
            with self.assertRaises(ValueError):
                gpu_gate.canonical_shard_digest(bad)


class GpuGateCliAndSubsetTest(unittest.TestCase):
    def test_cli_validate_report_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            valid_path = Path(tmp) / 'valid.json'
            valid_path.write_text(json.dumps(make_valid_report()), encoding='utf-8')
            self.assertEqual(gpu_gate.main(['--validate-report', str(valid_path)]), 0)

            not_run = make_valid_report()
            not_run['gates']['la_kernel']['status'] = 'NOT_RUN'
            bad_path = Path(tmp) / 'not_run.json'
            bad_path.write_text(json.dumps(not_run), encoding='utf-8')
            self.assertEqual(gpu_gate.main(['--validate-report', str(bad_path)]), 1)

            missing_path = Path(tmp) / 'does_not_exist.json'
            self.assertEqual(gpu_gate.main(['--validate-report', str(missing_path)]), 1)

    def test_subset_run_marks_omitted_gates_not_run_and_fails_overall(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_native = root / 'gnfs_native'
            fake_cpu = root / 'gnfs_cpu'
            fake_native.write_bytes(b'native-binary')
            fake_cpu.write_bytes(b'cpu-binary')
            out_dir = root / 'out'

            fake_prov = make_valid_report()['provenance']
            fake_runners = {
                name: (lambda _ctx, n=name: {'evidence': f'{n} ok', 'metrics': {}})
                for name in gpu_gate.REQUIRED_GATES
            }

            with patch.object(gpu_gate, 'collect_provenance', return_value=fake_prov), \
                 patch.dict(gpu_gate._GATE_RUNNERS, fake_runners, clear=True):
                rc = gpu_gate.main([
                    '--native-binary', str(fake_native),
                    '--cpu-binary', str(fake_cpu),
                    '--output-dir', str(out_dir),
                    '--gates', 'exact_audit,resume',
                ])

            self.assertEqual(rc, 1)
            saved = json.loads((out_dir / 'gpu_gate_report.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['overall_status'], 'FAIL')
            self.assertEqual(saved['gates']['exact_audit']['status'], 'PASS')
            self.assertEqual(saved['gates']['resume']['status'], 'PASS')
            for omitted in ('operational_profile', 'dedup_order', 'oom_budget', 'la_kernel'):
                self.assertEqual(saved['gates'][omitted]['status'], 'NOT_RUN')
            md = (out_dir / 'gpu_gate_summary.md').read_text(encoding='utf-8')
            self.assertIn('`NOT_RUN`', md)
            self.assertIn('`FAIL`', md)
            self.assertEqual(
                gpu_gate.main(['--validate-report', str(out_dir / 'gpu_gate_report.json')]),
                1,
            )

    def test_collect_provenance_parses_git_and_nvidia_smi(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / '.git').mkdir()
            native = root / 'gnfs_native'
            cpu = root / 'gnfs_cpu'
            native.write_bytes(b'abc')
            cpu.write_bytes(b'def')

            def fake_run(cmd, **kwargs):
                if cmd[:1] == ['git'] and 'rev-parse' in cmd:
                    return subprocess.CompletedProcess(cmd, 0, VALID_COMMIT + '\n', '')
                if cmd[:1] == ['git'] and 'status' in cmd:
                    return subprocess.CompletedProcess(cmd, 0, ' M tools/gpu_gate.py\n', '')
                if cmd[:1] == ['nvidia-smi'] and '--query-gpu=name,driver_version' in cmd:
                    return subprocess.CompletedProcess(
                        cmd, 0, 'NVIDIA GeForce RTX 4090, 580.12\n', ''
                    )
                if cmd == ['nvidia-smi']:
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        '| NVIDIA-SMI 580.12  Driver Version: 580.12  CUDA Version: 13.0 |\n',
                        '',
                    )
                raise AssertionError(f'unexpected command: {cmd}')

            prov = gpu_gate.collect_provenance(
                root,
                {'gnfs_native': native, 'gnfs_cpu': cpu},
                run_cmd=fake_run,
            )
            self.assertEqual(prov['git_commit'], VALID_COMMIT)
            self.assertTrue(prov['git_dirty'])
            self.assertEqual(prov['gpu_name'], 'NVIDIA GeForce RTX 4090')
            self.assertEqual(prov['driver_version'], '580.12')
            self.assertEqual(prov['cuda_version'], '13.0')
            self.assertEqual(len(prov['binaries']['gnfs_native']['sha256']), 64)
            self.assertEqual(len(prov['binaries']['gnfs_cpu']['sha256']), 64)


if __name__ == '__main__':
    unittest.main()
