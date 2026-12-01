"""Check CADO candidate parsing and the automatic large-input handoff."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import gnfs, polyselect


PAIR = 'n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\nskew: 1.25\n'
MANIFEST = ('GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
            'coefficients=-5,3,-1,5, '
            '100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v1\n')


class PolynomialTest(unittest.TestCase):
    def test_parameter_probe_bypasses_container_banner(self):
        metadata = dict(file='/cado/parameters/factor/params.c280', values={}, revision='test')

        def output(command, **kwargs):
            if command[:3] == ['docker', 'image', 'inspect']:
                return 'image-id\n'
            payload = json.dumps(metadata)
            return payload if command[3:5] == ['--entrypoint', 'python3'] else '\n== CUDA ==\n' + payload

        with patch('tools.polyselect.subprocess.check_output', side_effect=output):
            self.assertEqual(polyselect.parameters(10**279 + 7, 'cado-nfs-cognition'),
                             dict(metadata, image_id='image-id'))

    def test_common_root_and_primitive_pair_required(self):
        for damaged in (PAIR.replace('10763', '10765'),
                        PAIR.replace('c0: -5', 'c0: -4'),
                        PAIR.replace('Y1: 2', 'Y1: 0'),
                        PAIR.replace('skew: 1.25', 'skew: 0'),
                        PAIR[:PAIR.index('c3:')]):
            with self.subTest(damaged=damaged):
                self.assertEqual(polyselect.parse_candidates(damaged, 10763), [])
        pair = polyselect.parse_candidates(PAIR, 10763)[0]
        signed = dict(pair, Y0=13, Y1=-2, c0=5, c1=-3, c2=1, c3=-5)
        self.assertEqual(polyselect.validate(signed, 10763), pair)
        with self.assertRaises(ValueError):
            polyselect.validate(dict(pair, c0=-10, c1=6, c2=-2, c3=10), 10763)

    def test_commented_best_summary_cannot_change_last_candidate_score(self):
        second = PAIR.replace('1.25', '2.5')
        text = (PAIR + '# side 1 MurphyE(Bf=10,Bg=10,area=100) = 2e-6\n' +
                second + '# side 1 MurphyE(Bf=10,Bg=10,area=100) = 1e-6\n' +
                '# n: 10763\n# Y0: -13\n# side 1 MurphyE(Bf=10,Bg=10,area=100) = 2e-6\n')
        candidates = polyselect.parse_candidates(text, 10763)
        self.assertEqual([p['murphy_E'] for p in candidates], [2e-6, 1e-6])
        self.assertEqual(polyselect.parse_candidates(text + 'n: 10763\nY0: -13\n', 10763), candidates)
        self.assertEqual(len(polyselect.parse_candidates(text + PAIR, 10763)), 2)

    def test_size_candidate_metadata(self):
        candidate = polyselect.parse_candidates(PAIR + '# exp_E 32.33, skew 17.5\n', 10763)[0]
        self.assertEqual(candidate['exp_E'], 32.33)
        self.assertEqual(candidate['skew'], 17.5)

    def test_selected_polynomial_cache_detects_damage_and_wrong_job(self):
        import hashlib
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = root / 'candidate-0.poly'
            selected.write_text(PAIR)
            settings = dict(degree=3, width=64, height=16, q_min=0, lp=300)
            saved = dict(n='10763', settings=settings, selected=selected.name,
                         selected_sha256=hashlib.sha256(selected.read_bytes()).hexdigest())
            (root / 'selection.json').write_text(json.dumps(saved))
            self.assertEqual(polyselect.select(10763, root, settings, 'unused'), selected)
            with self.assertRaisesRegex(ValueError, 'different N/settings'):
                polyselect.select(10765, root, settings, 'unused')
            selected.write_text(PAIR.replace('c0: -5', 'c0: -4'))
            with self.assertRaisesRegex(ValueError, 'modified'):
                polyselect.select(10763, root, settings, 'unused')

    def test_native_validation_can_reject_highest_scored_candidate(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            seed, size_log = root / 'seed.poly', root / 'previous-size.log'
            seed.write_text(PAIR)
            size_log.write_text('')
            output = (PAIR + '# MurphyE(Bf=300,Bg=300,area=1024)=2e-6\n' +
                      PAIR.replace('1.25', '2.5') +
                      '# MurphyE(Bf=300,Bg=300,area=1024)=1e-6\n')

            def stage(image, work, binary, options, seconds, logfile):
                logfile.write_text(output)
                return 124  # completed candidates survive a time limit

            with patch('tools.polyselect.parameters', return_value={'values': {}}), \
                 patch('tools.polyselect.stage', side_effect=stage), \
                 patch('tools.polyselect.subprocess.run', side_effect=[
                     SimpleNamespace(returncode=2, stderr='no inert prime witness'),
                     SimpleNamespace(returncode=0, stderr='')]):
                selected = polyselect.select(10763, root / 'work',
                                            dict(width=64, height=16, q_min=0, lp=300),
                                            'backend', seed=seed, reuse_size_log=size_log)
            self.assertEqual(selected.name, 'candidate-1.poly')
            saved = json.loads((selected.parent / 'selection.json').read_text())
            self.assertEqual(saved['candidates'][0]['murphy_E'], 1e-6)
            self.assertEqual(saved['root_exit_code'], 124)
            self.assertIn('no inert prime witness',
                          (selected.parent / 'candidate-0.check.log').read_text())

    def test_large_fresh_job_selects_before_gpu_bootstrap(self):
        n = str((1 << 256) + 17)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            selected = root / 'best.poly'
            selected.write_text(PAIR)
            settings = dict(degree=5, width=8192, height=4096, q_min=250000, lp=268435456)
            with patch('tools.gnfs.native_binary', return_value='backend'), \
                 patch('tools.gnfs.subprocess.check_output', return_value=json.dumps(settings)) as query, \
                 patch('tools.gnfs.polyselect.select', return_value=selected) as select, \
                 patch('tools.gnfs.subprocess.run') as run:
                run.return_value.returncode = 7  # stop after observing bootstrap
                self.assertEqual(gnfs.main([n, '--relation-dir', str(root / 'rels'),
                                           '--poly-seconds', '45', '--threads', '2', '--tiles', '13']), 7)
                self.assertEqual(query.call_args.args[0], ['backend', n, '--settings'])
                self.assertEqual(select.call_args.args[2], settings)
                self.assertEqual(select.call_args.kwargs['seconds'], 45)
                command = run.call_args.args[0]
                snapshot = root / 'rels.work/job.poly'
                self.assertEqual(command[command.index('--poly-file') + 1], str(snapshot))
                self.assertEqual(snapshot.read_bytes(), selected.read_bytes())
                self.assertEqual(command[command.index('--tiles') + 1], '0')
                self.assertEqual(int(command[command.index('--relations-target') + 1]),
                                 gnfs.finish.relation_target(settings))
                self.assertIn('--sieve-only', command)

    def test_explicit_polynomial_skips_search(self):
        n = str((1 << 256) + 17)
        with tempfile.TemporaryDirectory() as temp, \
             patch('tools.gnfs.native_binary', return_value='backend'), \
             patch('tools.gnfs.subprocess.check_output', return_value=json.dumps({'lp': 268435456})), \
             patch('tools.gnfs.polyselect.select') as select, \
             patch('tools.gnfs.subprocess.run') as run:
            run.return_value.returncode = 7
            given = Path(temp) / 'given.poly'
            given.write_text(PAIR)
            self.assertEqual(gnfs.main([n, '--poly-file', str(given),
                                       '--relation-dir', str(Path(temp) / 'rels')]), 7)
            select.assert_not_called()

    def test_interrupted_initial_collection_already_has_polynomial_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            given = root / 'given.poly'
            given.write_text(PAIR)

            def interrupted(command, **kwargs):
                snapshot = root / 'rels.work/job.poly'
                self.assertEqual(snapshot.read_bytes(), given.read_bytes())
                self.assertEqual(command[command.index('--poly-file') + 1], str(snapshot))
                raise KeyboardInterrupt

            with patch('tools.gnfs.native_binary', return_value='backend'), \
                 patch('tools.gnfs.subprocess.check_output', return_value=json.dumps({'lp': 300})), \
                 patch('tools.gnfs.subprocess.run', side_effect=interrupted):
                with self.assertRaises(KeyboardInterrupt):
                    gnfs.main(['10763', '--poly-file', str(given), '--relation-dir', str(root / 'rels')])
            self.assertEqual(list((root / 'rels.work').glob('*.tmp')), [])
            with self.assertRaisesRegex(ValueError, 'differs'):
                given.write_text(PAIR.replace('c0: -5', 'c0: -4'))
                gnfs.save_job_polynomial(given, root / 'rels.work/job.poly')

    def test_legacy_interrupted_job_restores_only_matching_cached_polynomial(self):
        for damage in (None, 'hash', 'manifest', 'n', 'path'):
            with self.subTest(damage=damage), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                rels, work = root / 'rels', root / 'rels.work'
                cache = work / 'polyselect'
                rels.mkdir()
                cache.mkdir(parents=True)
                (rels / 'manifest.txt').write_text(MANIFEST)
                selected = cache / 'candidate-0.poly'
                selected.write_text(PAIR)
                saved = dict(n='10763', selected=selected.name,
                             selected_sha256=hashlib.sha256(selected.read_bytes()).hexdigest())
                if damage == 'hash':
                    selected.write_text(PAIR + '# changed\n')
                elif damage == 'manifest':
                    (rels / 'manifest.txt').write_text(MANIFEST.replace('-5,3,-1,5,', '-4,3,-1,5,'))
                elif damage == 'n':
                    saved['n'] = '10765'
                elif damage == 'path':
                    saved['selected'] = '../elsewhere.poly'
                (cache / 'selection.json').write_text(json.dumps(saved))
                if damage:
                    with self.assertRaises(ValueError):
                        gnfs.recover_job_polynomial(rels, work, 10763)
                    self.assertFalse((work / 'job.poly').exists())
                else:
                    with patch('tools.gnfs.native_binary', return_value='backend'), \
                         patch('tools.gnfs.polyselect.select') as select, \
                         patch('tools.gnfs.finish.main', return_value=0) as finish:
                        self.assertEqual(gnfs.main(['10763', '--relation-dir', str(rels), '--prepare-only']), 0)
                    select.assert_not_called()
                    self.assertIn(str(work / 'job.poly'), finish.call_args.args[0])
                    self.assertEqual((work / 'job.poly').read_bytes(), selected.read_bytes())

    def test_native_poly_option_is_forwarded_without_abbreviation(self):
        args, other, _ = gnfs.parse_args(['10763', '--poly', '-5,3,-1,13', '--sieve-only',
                                         '--relation-dir', 'out/test-poly-forward'])
        self.assertIsNone(args.poly_file)
        self.assertEqual(other, ['--poly', '-5,3,-1,13'])


if __name__ == '__main__':
    unittest.main()
