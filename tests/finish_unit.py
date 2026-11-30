"""Safety of the CADO handoff: damaged exports must not become verified factors."""
import argparse
import gzip
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.finish import (cado_command, checked_shard, prepare, prime32,
                          read_job, run_cado)
from tools.tune import relation_stats
from tools import gnfs as cli


class HandoffTest(unittest.TestCase):
    def test_unified_sieve_only_preserves_native_budget(self):
        with patch('tools.gnfs.native_binary', return_value='backend'), \
             patch('tools.gnfs.subprocess.run') as run:
            run.return_value.returncode = 0
            self.assertEqual(cli.main(['10763', '--poly-file', str(self.poly),
                                       '--relation-dir', str(self.rels), '--sieve-only',
                                       '--tiles', '2000', '--log-every', '1']), 0)
            command = run.call_args.args[0]
            self.assertIn('--sieve-only', command)
            self.assertEqual(command[command.index('--tiles') + 1], '2000')
            self.assertEqual(command[command.index('--log-every') + 1], '1')

    def test_unified_factorization_defaults_workdir_and_gpu(self):
        with patch('tools.gnfs.native_binary', return_value='backend'), \
             patch('tools.gnfs.finish.main', return_value=0) as finish_main:
            self.assertEqual(cli.main(['10763', '--poly-file', str(self.poly),
                                       '--relation-dir', str(self.rels), '--tiles', '2000']), 0)
            command = finish_main.call_args.args[0]
            self.assertEqual(command[command.index('--work-dir') + 1], str(self.root / 'rels.work'))
            self.assertEqual(command[command.index('--gpu-binary') + 1], 'backend')
            self.assertEqual(command[command.index('--tiles-per-round') + 1], '2000')
            native = finish_main.call_args.kwargs['native_options']
            self.assertEqual(native[native.index('--log-every') + 1], '10')
        with patch('tools.gnfs.native_binary', return_value='backend'):
            with self.assertRaisesRegex(ValueError, 'N does not match'):
                cli.main(['10765', '--poly-file', str(self.poly), '--relation-dir', str(self.rels)])

    def test_quality_counts_use_parity_prime_ideals_and_unique_coordinates(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'tile-0.rels').write_text(
                '# synthetic parity matrix fixture\n'
                '3,1:7:d\n4,1:7:d\n4,1:7:d\n5,1:7,7:d,d\n')
            stats = relation_stats(root, 5)
            self.assertEqual(stats['raw_reports'], 4)
            self.assertEqual(stats['unique_relations'], 3)
            # One rational ideal of degree 2; two different algebraic roots.
            self.assertEqual(stats['large_prime_ideals'], 3)
            self.assertEqual(stats['singleton_large_prime_ideals'], 2)
            self.assertEqual(stats['large_prime_occurrences'], 4)
            self.assertEqual(stats['no_large_prime_parity_relations'], 1)
            self.assertEqual(stats['full_smooth_relations'], 0)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.rels = self.root / 'rels'
        self.rels.mkdir()
        self.work = self.root / 'work'
        self.work.mkdir()
        self.poly = self.root / 'job.poly'
        self.poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
        manifest = ('GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
                    'coefficients=-5,3,-1,5, '
                    '100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v1\n')
        (self.rels / 'manifest.txt').write_text(manifest)
        self.job = read_job(self.rels, self.poly)
        # (a,b)=(2,1): g=-9, f=37; (3,1): g=-7, f=130.
        self.valid = ('# GNFS-GPU tile 0 q=0 root=0 a0=1 b0=0 a1=0 b1=1 '
                      'lo=-32 j0=1 w=64 h=16\n'
                      '2,1:3,3:25\n3,1:7:2,5,d\n'
                      '# Total 2 reports [0s/r, 2r/sq]\n')
        self.shard = self.rels / 'tile-0.rels'
        self.shard.write_text(self.valid)

    def test_full_certificates_and_immutable_incremental_bundles(self):
        self.assertEqual(prepare(self.rels, self.work, self.job), (2, 1))
        state = json.loads((self.work / 'imports.json').read_text())
        self.assertEqual(len(state['bundles']), 1)
        bundle = self.work / state['bundles'][0]
        saved_bundle = bundle.read_bytes()
        with gzip.open(bundle, 'rt') as source:
            text = source.read()
        self.assertNotIn('tile 0', text)
        self.assertEqual(text.count('# Total'), 1)
        self.assertEqual(prepare(self.rels, self.work, self.job), (2, 1))
        (self.rels / 'tile-1.rels').write_text(self.valid.replace('tile 0', 'tile 1'))
        self.assertEqual(prepare(self.rels, self.work, self.job), (4, 1))
        state = json.loads((self.work / 'imports.json').read_text())
        self.assertEqual(len(state['bundles']), 2)
        self.assertEqual(saved_bundle, bundle.read_bytes())
        self.shard.write_text(self.valid.replace('3,3', '3,5'))
        with self.assertRaisesRegex(ValueError, 'shard changed'):
            prepare(self.rels, self.work, self.job)

    def test_bad_certificates_and_truncated_shards(self):
        for invalid in (self.valid.replace('3,3', '9'),  # composite factor, same product
                        self.valid.replace('3,3', '3'),  # missing factor
                        self.valid.replace('Total 2', 'Total 3'),
                        self.valid.replace('2,1:', '2,0:'),
                        self.valid.replace('tile 0', 'tile 1'),
                        self.valid.split('# Total')[0],
                        self.valid.rstrip('\n'),
                        self.valid + '2,1:3,3:25\n'):
            with self.subTest(invalid=invalid):
                self.shard.write_text(invalid)
                with self.assertRaises(ValueError):
                    checked_shard(self.shard, self.job, io.BytesIO(), set())

    def test_parallel_bundles_match_serial_and_default_uses_all_cpus(self):
        for tile in range(1, 258):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} '))
        parallel = self.root / 'parallel'
        parallel.mkdir()
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (516, 1))
        log = io.StringIO()
        with patch('tools.finish.os.cpu_count', return_value=3), \
             patch('sys.stderr', log):
            self.assertEqual(prepare(self.rels, parallel, self.job), (516, 1))
        self.assertIn('workers=3 requested_threads=3', log.getvalue())
        inventory = json.loads((self.work / 'imports.json').read_text())
        self.assertEqual(inventory, json.loads((parallel / 'imports.json').read_text()))
        saved = {name: (parallel / name).read_bytes() for name in inventory['bundles']}
        for name, data in saved.items():
            self.assertEqual(data, (self.work / name).read_bytes())
        self.assertEqual(prepare(self.rels, parallel, self.job, threads=2), (516, 1))
        self.assertEqual(saved, {name: (parallel / name).read_bytes() for name in saved})
        self.assertFalse(list((parallel / 'imports').glob('.verify-*')))

    def test_worker_failure_keeps_commits_and_recovers_without_staging_files(self):
        for tile in range(1, 129):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} '))
        damaged = self.rels / 'tile-128.rels'
        correct = damaged.read_text()
        damaged.write_text(correct.replace('3,3', '9'))
        with self.assertRaisesRegex(ValueError, 'nonprime factor'):
            prepare(self.rels, self.work, self.job, threads=2)
        inventory = json.loads((self.work / 'imports.json').read_text())
        self.assertEqual(len(inventory['sources']), 128)
        committed = self.work / inventory['bundles'][0]
        saved = committed.read_bytes()
        self.assertFalse(list((self.work / 'imports').glob('.verify-*')))
        damaged.write_text(correct)
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=2), (258, 1))
        self.assertEqual(committed.read_bytes(), saved)

    def test_mismatched_polynomial(self):
        self.poly.write_text(self.poly.read_text().replace('c3: 5', 'c3: 7'))
        with self.assertRaisesRegex(ValueError, 'polynomial does not match'):
            read_job(self.rels, self.poly)

    def test_prime_boundaries(self):
        for n in (2, 3, 37, 4294967291):
            self.assertTrue(prime32(n))
        for n in (0, 1, 9, 3215031751, 4294967295, 4294967311):
            self.assertFalse(prime32(n))

    def test_no_cpu_work_in_gpu_or_filter_only_mode(self):
        args = argparse.Namespace(work_dir=self.work, image='cado-nfs-local', threads=2,
                                  gpu_binary=None, filter_only=False)
        self.assertNotIn('tasks.sieve.qmax=751', cado_command(args, self.job, 751))
        self.assertIn('slaves.hostnames=localhost', cado_command(args, self.job, 751))
        for gpu, only in ((Path('gnfs'), False), (None, True)):
            args.gpu_binary, args.filter_only = gpu, only
            self.assertIn('tasks.sieve.qmax=751', cado_command(args, self.job, 751))

    def fake_cado(self, output, rc):
        fake = unittest.mock.Mock()
        fake.stdout = io.StringIO(output)
        fake.wait.return_value = rc
        return patch('tools.finish.subprocess.Popen', return_value=fake)

    def test_factor_result_requires_product_and_success(self):
        for output, rc in (('101 103\n', 0), ('factor 83 97\n', 0), ('83 97\n', 1), ('', 0)):
            with self.subTest(output=output, rc=rc), self.fake_cado(output, rc):
                with self.assertRaises(RuntimeError):
                    run_cado([], self.work / 'test.log', 8051)
        with self.fake_cado('83 97\n', 0):
            self.assertEqual(run_cado([], self.work / 'test.log', 8051), ([83, 97], False))
        with self.fake_cado('Total number of relations: 2\n'
                            '2 unique relations remain in total\n'
                            'After purge, 1 relations with 4 primes remain with excess -3\n'
                            'Could not reach target of 20 relations, we only have 2 '
                            '-- sieving has failed\n', 1):
            self.assertEqual(run_cado([], self.work / 'test.log', 8051), (None, True))
        summary = json.loads((self.work / 'filtering.json').read_text())
        self.assertEqual(summary['cado_raw_reports'], 2)
        self.assertEqual(summary['unique_relations'], 2)
        self.assertEqual(summary['excess'], -3)
        self.assertFalse(summary['product_verified'])


if __name__ == '__main__':
    unittest.main()
