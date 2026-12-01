"""Log parser, relation statistics and summary of tools/bench.py."""
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

from tools import bench

LOG = '''[2026-12-01 10:00:00.000+09:00] N_bits=60 degree=3 m=1 backend=CUDA
[2026-12-01 10:00:00.010+09:00] factor base: rational=430 algebraic=425 seconds=0.0123 cofactor rho_budget=1959 ecm_curves=4 B1=100
[2026-12-01 10:00:00.500+09:00] tile=9 first_tile=0 batch_tiles=10 q=1031:200 limbs=3 points=327680 residual_candidates=1500 rejected=20 gpu_cofactor_sides=3000 gpu_rejected_sides=40 cpu_cofactor_sides=0 verified=1000 total=1000 backend_seconds=0.5 audit_verify_seconds=0.1 rels_per_sec=2000
[2026-12-01 10:00:00.900+09:00] tile=12 first_tile=10 batch_tiles=3 q=1049:7 limbs=3 points=98304 residual_candidates=500 rejected=5 gpu_cofactor_sides=1000 gpu_rejected_sides=10 cpu_cofactor_sides=2 verified=300 total=1300 backend_seconds=0.2 audit_verify_seconds=0.05 rels_per_sec=1444
[2026-12-01 10:00:01.000+09:00] time backend_seconds=0.7 host_seconds=0.15 wall_seconds=0.9 progress_log_seconds=0.001 progress_lines=2
[2026-12-01 10:00:01.000+09:00] gpu_memory requested_peak=1000 reserved_peak=4096 live_bucket_peak=2048 allocs=7 cache_hits=90 trims=0 h2d_bytes=123 d2h_bytes=456
[2026-12-01 10:00:01.000+09:00] sieve-only: new relations=1300 duplicates_skipped=0 dedup=exact factorization=not_attempted
'''


class BenchTest(unittest.TestCase):
    def test_parse_log(self):
        r = bench.parse_log(LOG)
        self.assertEqual((r['fb_rational'], r['fb_algebraic'], r['fb_seconds']), (430, 425, 0.0123))
        self.assertEqual((r['backend_seconds'], r['host_seconds'], r['wall_seconds']), (0.7, 0.15, 0.9))
        self.assertEqual(r['progress_lines'], 2)
        self.assertEqual(r['progress_batch_tiles'], 13)
        self.assertEqual(r['progress_residual_candidates'], 2000)
        self.assertEqual(r['progress_rejected'], 25)
        self.assertEqual(r['progress_gpu_rejected_sides'], 50)
        self.assertEqual(r['progress_cpu_cofactor_sides'], 2)
        self.assertEqual(r['progress_verified'], 1300)
        self.assertEqual(r['gpu_memory_reserved_peak'], 4096)
        self.assertEqual(r['gpu_memory_d2h_bytes'], 456)
        self.assertEqual((r['new_relations'], r['duplicates_skipped'], r['dedup']), (1300, 0, 'exact'))

    def test_parse_cpu_log_without_optional_lines(self):
        r = bench.parse_log('[x] time backend_seconds=1 host_seconds=2 wall_seconds=3 progress_log_seconds=0 progress_lines=0\n')
        self.assertEqual(r, {'backend_seconds': 1.0, 'host_seconds': 2.0, 'wall_seconds': 3.0,
                             'progress_log_seconds': 0.0})

    def test_factor_base_hashes_stay_hex_strings(self):
        r = bench.parse_log('[x] factor base: rational=1 algebraic=2 seconds=0.1 fb_hash0=0123456789012345 fb_hash1=abcdef0123456789\n')
        self.assertEqual((r['fb_hash0'], r['fb_hash1']), ('0123456789012345', 'abcdef0123456789'))

    def test_summary(self):
        runs = [{'run': 1, 'wall': 3.0, 'n': 5, 'dedup': 'exact', 'peak': None},
                {'run': 2, 'wall': 1.0, 'n': 5, 'dedup': 'exact', 'peak': 7},
                {'run': 3, 'wall': 2.0, 'n': 6, 'dedup': 'exact', 'peak': 9}]
        s = bench.summarize(runs)
        self.assertEqual(s['wall'], {'median': 2.0, 'min': 1.0, 'max': 3.0, 'n': 3})
        self.assertEqual(s['n'], {'median': 5, 'min': 5, 'max': 6, 'n': 3})
        self.assertNotIn('run', s)
        self.assertNotIn('dedup', s)
        self.assertNotIn('peak', s)
        self.assertEqual(bench.summarize(runs[:2])['wall']['median'], 2.0)

    def test_relation_stats(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            (d / 'manifest.txt').write_text('GNFS029 x raw-v2\n')
            (d / 'tile-0.rels').write_text('# GNFS-GPU tile 0 q=7 root=1\n2,1:3,3:25\n-3,1:7:2,5\n# Total 2 reports\n')
            (d / 'tile-1.rels').write_text('# GNFS-GPU tile 1 q=11 root=2\n2,1:3,3:25\n-5,-2:3:5\n# Total 2 reports\n')
            r = bench.relation_stats(d)
            keys = sorted({(2, 1), (-3, 1), (5, 2)})
            expected = hashlib.sha256(''.join(f'{a},{b}\n' for a, b in keys).encode()).hexdigest()
            size = sum(p.stat().st_size for p in d.glob('tile-*.rels'))
            self.assertEqual(r, {'tiles': 2, 'raw_relations': 4, 'unique_relations': 3,
                                 'unique_sha256': expected, 'shard_bytes': size})

    def test_runs_command_with_fresh_relation_dirs(self):
        script = ('import sys,pathlib;d=pathlib.Path(sys.argv[1]);d.mkdir();'
                  '(d/"tile-0.rels").write_text("# h\\n1,1:2:3\\n# Total 1 reports\\n");'
                  'sys.stderr.write("[t] time backend_seconds=1 host_seconds=0.5 wall_seconds=2 progress_log_seconds=0 progress_lines=0\\n")')
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'b'
            result = bench.main(['--out', str(out), '--runs', '2', '--label', 'test', '--',
                                 sys.executable, '-c', script, '{rels}'])
            self.assertEqual([r['raw_relations'] for r in result['runs']], [1, 1])
            self.assertTrue((out / 'run-1' / 'rels' / 'tile-0.rels').is_file())
            self.assertTrue((out / 'run-2' / 'rels' / 'tile-0.rels').is_file())
            saved = json.loads((out / 'bench.json').read_text())
            self.assertEqual(saved['manifest']['label'], 'test')
            self.assertEqual(saved['stats']['wall_seconds']['median'], 2.0)
            self.assertGreater(saved['stats']['process_wall_seconds']['min'], 0)
            self.assertIn('median', (out / 'bench.csv').read_text())
            with self.assertRaises(SystemExit):
                bench.main(['--out', str(out), '--runs', '1', '--', sys.executable, '-c', 'pass'])


if __name__ == '__main__':
    unittest.main()
