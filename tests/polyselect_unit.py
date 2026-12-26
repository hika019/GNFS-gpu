"""Unit tests for native Msieve/CADO polynomial selection and Murphy E scoring."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import gnfs, polyselect


PAIR = 'n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\nskew: 1.25\n'

# Exact c130 polynomial pair from validation/arch-through3/c130.poly.
C130_N = 5673240622824398920158407627532058554155495110359339129716003498017253788027031141492734976438144479212482275364929482713767496711
C130_POLY = {
    'n': C130_N,
    'Y0': -16849267457721531953027568,
    'Y1': 1665957949173400063,
    'skew': 97343.511,
    'c0': 273968584272649623728807892610,
    'c1': -10266931865644482602401321,
    'c2': -120418727600542566034,
    'c3': 3217552631232223,
    'c4': 7725446526,
    'c5': 7560,
}


def _find_msieve_binary():
    env_bin = os.environ.get('GNFS_MSIEVE_BINARY')
    if env_bin and Path(env_bin).is_file():
        return env_bin
    try:
        from python.runfiles import runfiles
        rf = runfiles.Create()
        if rf is not None:
            name = 'msieve/msieve' + ('.exe' if os.name == 'nt' else '')
            resolved = rf.Rlocation(name, source_repo='')
            if resolved and Path(resolved).is_file():
                return str(Path(resolved).resolve())
    except Exception:
        pass
    ext = '.exe' if os.name == 'nt' else ''
    for rel in (
        f'bazel-bin/external/+_repo_rules+msieve/msieve{ext}',
        f'bazel-bin/external/_main~_repo_rules~msieve/msieve{ext}',
    ):
        cand = Path(rel)
        if cand.is_file():
            return str(cand.resolve())
    return None


class PolynomialTest(unittest.TestCase):
    def test_missing_docker_fails_before_collection_with_poly_file_hint(self):
        with tempfile.TemporaryDirectory() as temp, \
             patch('tools.gnfs.native_binary', return_value='backend'), \
             patch('tools.gnfs.shutil.which', return_value=None), \
             patch('tools.gnfs.subprocess.run') as run:
            with self.assertRaisesRegex(ValueError, 'pass --poly-file'):
                gnfs.main([str((1 << 256) + 17), '--polyselect-backend', 'cado',
                           '--relation-dir', str(Path(temp) / 'rels')])
            run.assert_not_called()

    def test_default_msieve_backend_works_without_docker(self):
        n = str((1 << 256) + 17)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            selected = root / 'best.poly'
            selected.write_text(PAIR, encoding='utf-8')
            settings = dict(degree=5, width=8192, height=4096, q_min=250000,
                            lp=268435456, k=2, mfb0=128, mfb1=128)
            with patch('tools.gnfs.native_binary', return_value='backend'), \
                 patch('tools.gnfs.msieve_binary', return_value='msieve-bin'), \
                 patch('tools.gnfs.shutil.which', return_value=None), \
                 patch('tools.gnfs.subprocess.check_output', return_value=json.dumps(settings)), \
                 patch('tools.gnfs.polyselect.select', return_value=selected) as select, \
                 patch('tools.gnfs.collect_initial', return_value=(7, 0)):
                rc = gnfs.main([n, '--relation-dir', str(root / 'rels'),
                                '--poly-seconds', '30', '--poly-seed', '42',
                                '--threads', '2', '--tiles', '5'])
            self.assertEqual(rc, 7)
            self.assertEqual(select.call_args.kwargs['polyselect_backend'], 'msieve')
            self.assertEqual(select.call_args.kwargs['msieve_binary'], 'msieve-bin')
            self.assertEqual(select.call_args.kwargs['rng_seed'], 42)
            self.assertEqual(select.call_args.kwargs['seconds'], 30)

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

    def test_dickman_rho_accuracy(self):
        refs = (
            (-1.0, 1.0),
            (0.0, 1.0),
            (0.5, 1.0),
            (1.0, 1.0),
            (2.0, 1.0 - math.log(2.0)),
            (3.0, 0.0486083882911316),
            (4.0, 0.00491092564776083),
            (5.0, 0.00035472470045604),
        )
        for u, expected in refs:
            with self.subTest(u=u):
                got = polyselect.dickman_rho(u)
                self.assertAlmostEqual(got, expected, delta=expected * 1e-10)
        # Strictly decreasing for u >= 1 and smooth positive asymptotic tail.
        self.assertGreater(polyselect.dickman_rho(10.0), polyselect.dickman_rho(15.0))
        self.assertGreater(polyselect.dickman_rho(30.0), 0.0)
        self.assertGreater(polyselect.dickman_rho(31.0), 0.0)
        self.assertLess(polyselect.dickman_rho(31.0), polyselect.dickman_rho(30.0))

    def test_alpha_log_norm_optimize_skew_and_score_polynomial(self):
        validated = polyselect.validate(C130_POLY, C130_N)
        coeffs = [validated[f'c{i}'] for i in range(6)]
        alpha_alg = polyselect.compute_alpha(coeffs, bound=2000)
        alpha_rat = polyselect.compute_alpha([validated['Y0'], validated['Y1']], bound=2000)
        # Matches Msieve root_score.c on c130.poly (-5.591037).
        self.assertAlmostEqual(alpha_alg, -5.591037, places=4)
        self.assertAlmostEqual(alpha_rat, 0.5695, places=3)

        opt_skew = polyselect.optimize_skew(coeffs)
        opt_norm = polyselect.compute_log_norm(coeffs, opt_skew)
        self.assertLess(opt_norm, polyselect.compute_log_norm(coeffs, opt_skew * 2.0))
        self.assertLess(opt_norm, polyselect.compute_log_norm(coeffs, opt_skew * 0.5))
        self.assertLess(opt_norm, polyselect.compute_log_norm(coeffs, 1.0))

        # Score under Msieve's reference parameters (Bf=1e7, Bg=5e6, area=1e16)
        # should match Msieve analyze_one_poly's combined score (~8.41e-11).
        score = polyselect.score_polynomial(validated, bf=1e7, bg=5e6, area=1e16)
        for key in ('alpha_alg', 'alpha_rat', 'skew', 'log_norm',
                    'murphy_E_common', 'bf', 'bg', 'area', 'alpha_bound'):
            self.assertIn(key, score)
        self.assertAlmostEqual(score['murphy_E_common'], 8.41e-11, delta=5e-12)
        self.assertEqual(score['skew'], C130_POLY['skew'])

        # Missing skew falls back to optimize_skew automatically.
        no_skew = {k: v for k, v in validated.items() if k != 'skew'}
        score_auto = polyselect.score_polynomial(no_skew, bf=1e7, bg=5e6, area=1e16)
        self.assertAlmostEqual(score_auto['skew'], opt_skew, places=3)
        self.assertGreater(score_auto['murphy_E_common'], 0.0)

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

    def test_parse_msieve_candidates_and_fb(self):
        p_entry_1 = (
            '# norm 1.250000e+13 alpha -4.512300 e 2.345e-08 rroots 3\n'
            'skew: 1.25\n'
            'c0: -5\nc1: 3\nc2: -1\nc3: 5\n'
            'Y0: -13\nY1: 2\n'
        )
        p_entry_2 = (
            '# norm 2.500000e+13 alpha -3.100000 e 1.100e-08 rroots 1\n'
            'skew: 2.50\n'
            'c0: -5\nc1: 3\nc2: -1\nc3: 5\n'
            'Y0: -13\nY1: 2\n'
        )
        corrupted = (
            '# norm 1.0e+13 alpha -5.0 e 9.0e-08 rroots 2\n'
            'skew: 1.50\n'
            'c0: -4\nc1: 3\nc2: -1\nc3: 5\n'  # bad common root
            'Y0: -13\nY1: 2\n'
            '# norm 1.0e+13 alpha -5.0 e 9.0e-08 rroots 2\n'
            'skew: 1.50\n'
            'c0: -10\nc1: 6\nc2: -2\nc3: 10\n'  # non-primitive
            'Y0: -13\nY1: 2\n'
            '# norm 1.0e+13 alpha -5.0 e 9.0e-08 rroots 2\n'
            'skew: 1.50\n'
            'c0: -5\nc1: 3\n'  # truncated
        )
        parsed = polyselect.parse_msieve_candidates(p_entry_1 + corrupted + p_entry_2 + p_entry_1, 10763)
        self.assertEqual(len(parsed), 2)
        self.assertAlmostEqual(parsed[0]['msieve_e'], 2.345e-8)
        self.assertAlmostEqual(parsed[0]['msieve_alpha'], -4.5123)
        self.assertEqual(parsed[0]['rroots'], 3)
        self.assertEqual(parsed[1]['rroots'], 1)
        # Wrong N rejects all candidates.
        self.assertEqual(polyselect.parse_msieve_candidates(p_entry_1, 10765), [])

        fb_text = (
            'N 10763\n'
            'SKEW 1.25\n'
            'R0 -13\n'
            'R1 2\n'
            'A0 -5\n'
            'A1 3\n'
            'A2 -1\n'
            'A3 5\n'
        )
        fb_poly = polyselect.parse_msieve_fb(fb_text, 10763)
        self.assertEqual(fb_poly['n'], 10763)
        self.assertEqual(fb_poly['Y0'], -13)
        self.assertEqual(fb_poly['c3'], 5)
        self.assertEqual(fb_poly['skew'], 1.25)

        for bad_fb in (
            fb_text.replace('N 10763', 'N 10765'),
            fb_text.replace('A0 -5', 'A0 -4'),
            fb_text.replace('A0 -5\nA1 3\nA2 -1\nA3 5', 'A0 -10\nA1 6\nA2 -2\nA3 10'),
            fb_text.replace('SKEW 1.25', 'SKEW 0'),
            fb_text + 'R2 1\n',
        ):
            with self.subTest(bad_fb=bad_fb):
                with self.assertRaises(ValueError):
                    polyselect.parse_msieve_fb(bad_fb, 10763)

    def test_msieve_poly_params_across_digit_ranges(self):
        cases = (
            (65, 3, 30, 4, 4),     # degree 3 mapped to 4; extrapolated < 80 digits
            (65, 4, 30, 4, 4),
            (85, 4, 60, 4, 4),
            (100, 5, 120, 4, 5),
            (130, 5, 300, 8, 5),
            (210, 6, 300, 8, 6),
            (130, None, 180, 4, 5),
            (85, None, 180, 4, 4),
            (230, None, 180, 4, 6),
        )
        prev_deg4 = None
        for digits, req_deg, seconds, threads, exp_deg in cases:
            with self.subTest(digits=digits, req_deg=req_deg):
                params = polyselect.msieve_poly_params(digits, req_deg, seconds, threads)
                self.assertEqual(params['degree'], exp_deg)
                self.assertGreater(params['stage1_norm'], 0.0)
                self.assertGreater(params['stage2_norm'], 0.0)
                self.assertTrue(math.isfinite(params['stage1_norm']))
                self.assertTrue(math.isfinite(params['stage2_norm']))
                self.assertLessEqual(params['min_evalue'], 1e-20)
                self.assertGreaterEqual(params['poly_deadline'], 2)
                self.assertIn(f'polydegree={exp_deg}', params['nfs_args'])
                self.assertIn('min_evalue=', params['nfs_args'])
                self.assertIn('poly_deadline=', params['nfs_args'])
        # Monotonicity of extrapolated stage1_norm across digits for degree 4.
        p65 = polyselect.msieve_poly_params(65, 4, 300, 4)
        p85 = polyselect.msieve_poly_params(85, 4, 300, 4)
        p115 = polyselect.msieve_poly_params(115, 4, 300, 4)
        self.assertLess(p65['stage1_norm'], p85['stage1_norm'])
        self.assertLess(p85['stage1_norm'], p115['stage1_norm'])
        # Short budget relaxes stage2_norm compared to long budget.
        p_short = polyselect.msieve_poly_params(100, 5, 30, 4)
        p_long = polyselect.msieve_poly_params(100, 5, 300, 4)
        self.assertGreater(p_short['stage2_norm'], p_long['stage2_norm'])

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
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            selected = root / 'candidate-0.poly'
            selected.write_text(PAIR, encoding='utf-8')
            settings = dict(degree=3, width=64, height=16, q_min=0, lp=300)
            saved = dict(n='10763', settings=settings, selected=selected.name,
                         polyselect_backend='msieve',
                         selected_sha256=hashlib.sha256(selected.read_bytes()).hexdigest())
            (root / 'selection.json').write_text(json.dumps(saved), encoding='utf-8')
            self.assertEqual(polyselect.select(10763, root, settings, 'unused'), selected)
            self.assertEqual(
                polyselect.select(10763, root, settings, 'unused',
                                  polyselect_backend='msieve', msieve_binary='unused'),
                selected,
            )
            with self.assertRaisesRegex(ValueError, 'belongs to backend'):
                polyselect.select(10763, root, settings, 'unused', polyselect_backend='cado')
            with self.assertRaisesRegex(ValueError, 'different N/settings'):
                polyselect.select(10765, root, settings, 'unused')
            selected.write_text(PAIR.replace('c0: -5', 'c0: -4'), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'modified'):
                polyselect.select(10763, root, settings, 'unused')

    def test_select_msieve_mocked_ranking_witness_and_timeout_recovery(self):
        # Construct two distinct valid pairs for C130_N (different skews -> different common E).
        p_good = (
            f'# norm 1.0e+16 alpha -5.59 e 1.0e-11 rroots 3\n'
            f'skew: {C130_POLY["skew"]}\n' +
            ''.join(f'c{i}: {C130_POLY[f"c{i}"]}\n' for i in range(6)) +
            f'Y0: {C130_POLY["Y0"]}\nY1: {C130_POLY["Y1"]}\n'
        )
        # Same polynomial with terrible skew=1.0 but artificially higher msieve_e:
        # murphy_E_common must rank skew=97343.511 ABOVE skew=1.0!
        p_bad_skew = (
            '# norm 1.0e+16 alpha -5.59 e 9.9e-09 rroots 3\n'
            'skew: 1.0\n' +
            ''.join(f'c{i}: {C130_POLY[f"c{i}"]}\n' for i in range(6)) +
            f'Y0: {C130_POLY["Y0"]}\nY1: {C130_POLY["Y1"]}\n'
        )
        p_mid = (
            '# norm 1.0e+16 alpha -5.59 e 2.0e-11 rroots 3\n'
            'skew: 50000.0\n' +
            ''.join(f'c{i}: {C130_POLY[f"c{i}"]}\n' for i in range(6)) +
            f'Y0: {C130_POLY["Y0"]}\nY1: {C130_POLY["Y1"]}\n'
        )
        captured_cmd = []

        class FakeProc:
            def __init__(self, cmd, cwd=None, stdout=None, stderr=None):
                captured_cmd.append(list(cmd))
                self.cwd = Path(cwd)
                self.stdout = stdout
                self.terminated = False
                if stdout is not None:
                    stdout.write('Msieve v. 1.53 (SVN 1136)\n')
                    stdout.flush()
                (self.cwd / 'msieve.dat.p').write_text(p_bad_skew + p_good + p_mid, encoding='utf-8')

            def wait(self, timeout=None):
                if not self.terminated and timeout is not None:
                    raise subprocess.TimeoutExpired(captured_cmd[-1], timeout)
                return 0

            def terminate(self):
                self.terminated = True

            def kill(self):
                self.terminated = True

        settings = dict(degree=5, width=16384, height=4096, q_min=250000, lp=1 << 28)
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp).resolve() / 'msieve-work'
            with patch('tools.polyselect.subprocess.Popen', side_effect=FakeProc), \
                 patch('tools.polyselect.peak_rss', return_value=123456), \
                 patch('tools.polyselect.subprocess.run', side_effect=[
                     SimpleNamespace(returncode=2, stderr='no inert prime witness'),
                     SimpleNamespace(returncode=0, stderr=''),
                     SimpleNamespace(returncode=0, stderr=''),
                 ]):
                selected = polyselect.select(
                    C130_N, work, settings, 'backend',
                    threads=2, seconds=20,
                    polyselect_backend='msieve', msieve_binary='msieve-bin',
                    rng_seed=0,
                )
            # Check deterministic seed flag `-R 00000001,00000002` for rng_seed=0.
            cmd = captured_cmd[0]
            self.assertIn('-R', cmd)
            self.assertEqual(cmd[cmd.index('-R') + 1], '00000001,00000002')
            # Candidate 0 (best common E) failed --plan witness, so candidate-1 was selected.
            self.assertEqual(selected.name, 'candidate-1.poly')
            saved = json.loads((work / 'selection.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['polyselect_backend'], 'msieve')
            self.assertEqual(saved['msieve_version'], '1.53 (SVN 1136)')
            self.assertEqual(saved['rng_seed'], 0)
            self.assertEqual(saved['msieve_seeds'], [1, 2])
            self.assertTrue(saved['timed_out'])
            self.assertEqual(saved['peak_rss_bytes'], 123456)
            self.assertGreater(saved['disk_bytes'], 0)
            self.assertIn('cado_diff_notes', saved)
            self.assertEqual(len(saved['candidates']), 2)
            # Verify ranking was strictly by murphy_E_common descending (not msieve_e).
            self.assertGreater(
                saved['candidates'][0]['murphy_E_common'],
                saved['candidates'][1]['murphy_E_common'],
            )
            self.assertIn('no inert prime witness',
                          (work / 'candidate-0.check.log').read_text(encoding='utf-8'))
            # Cached call returns immediately without re-invoking Msieve.
            with patch('tools.polyselect.subprocess.Popen', side_effect=AssertionError('should use cache')):
                again = polyselect.select(
                    C130_N, work, settings, 'backend',
                    polyselect_backend='msieve', msieve_binary='msieve-bin',
                )
            self.assertEqual(again, selected)

    def test_select_msieve_requires_binary(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'msieve_binary'):
                polyselect.select(
                    10763, Path(temp), dict(degree=4, width=64, height=16, q_min=0, lp=300),
                    'backend', polyselect_backend='msieve', msieve_binary=None,
                )

    def test_native_validation_can_reject_highest_scored_candidate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            seed, size_log = root / 'seed.poly', root / 'previous-size.log'
            seed.write_text(PAIR, encoding='utf-8')
            size_log.write_text('', encoding='utf-8')
            output = (PAIR + '# MurphyE(Bf=300,Bg=300,area=1024)=2e-6\n' +
                      PAIR.replace('1.25', '2.5') +
                      '# MurphyE(Bf=300,Bg=300,area=1024)=1e-6\n')

            def stage(image, work, binary, options, seconds, logfile):
                logfile.write_text(output, encoding='utf-8')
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
            saved = json.loads((selected.parent / 'selection.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['polyselect_backend'], 'cado')
            self.assertEqual(saved['candidates'][0]['murphy_E'], 1e-6)
            self.assertIn('murphy_E_common', saved['candidates'][0])
            self.assertIn('alpha_alg', saved['candidates'][0])
            self.assertIn('log_norm', saved['candidates'][0])
            self.assertEqual(saved['root_exit_code'], 124)
            self.assertIn('no inert prime witness',
                          (selected.parent / 'candidate-0.check.log').read_text(encoding='utf-8'))

    def test_large_fresh_job_selects_before_gpu_bootstrap(self):
        n = str((1 << 256) + 17)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            selected = root / 'best.poly'
            selected.write_text(PAIR, encoding='utf-8')
            settings = dict(degree=5, width=8192, height=4096, q_min=250000, lp=268435456, k=2, mfb0=128, mfb1=128)
            with patch('tools.gnfs.native_binary', return_value='backend'), \
                 patch('tools.gnfs.msieve_binary', return_value='msieve-bin'), \
                 patch('tools.gnfs.subprocess.check_output', return_value=json.dumps(settings)) as query, \
                 patch('tools.gnfs.polyselect.select', return_value=selected) as select, \
                 patch('tools.gnfs.collect_initial', return_value=(7, 0)) as run:
                self.assertEqual(gnfs.main([n, '--relation-dir', str(root / 'rels'),
                                            '--poly-seconds', '45', '--threads', '2', '--tiles', '13']), 7)
                self.assertEqual(query.call_args.args[0], ['backend', n, '--settings'])
                self.assertEqual(select.call_args.args[2], settings)
                self.assertEqual(select.call_args.kwargs['seconds'], 45)
                self.assertEqual(select.call_args.kwargs['polyselect_backend'], 'msieve')
                self.assertEqual(select.call_args.kwargs['msieve_binary'], 'msieve-bin')
                command = run.call_args.args[0]
                self.assertEqual(Path(command[command.index('--poly-file') + 1]), root / 'rels.work/job.poly')
                self.assertEqual(command[command.index('--tiles') + 1], '13')
                self.assertEqual(int(command[command.index('--relations-target') + 1]),
                                 gnfs.finish.relation_target(settings))
                self.assertIn('--sieve-only', command)

    def test_explicit_polynomial_skips_search(self):
        n = str((1 << 256) + 17)
        with tempfile.TemporaryDirectory() as temp, \
             patch('tools.gnfs.native_binary', return_value='backend'), \
             patch('tools.gnfs.subprocess.check_output', return_value=json.dumps({'lp': 268435456, 'k': 2, 'mfb0': 128, 'mfb1': 128})), \
             patch('tools.gnfs.polyselect.select') as select, \
             patch('tools.gnfs.collect_initial', return_value=(7, 0)):
            (Path(temp) / 'given.poly').write_text(PAIR, encoding='utf-8')
            self.assertEqual(gnfs.main([n, '--poly-file', str(Path(temp) / 'given.poly'),
                                        '--relation-dir', str(Path(temp) / 'rels')]), 7)
            select.assert_not_called()

    def test_native_poly_option_is_forwarded_without_abbreviation(self):
        args, other, _ = gnfs.parse_args(['10763', '--poly', '-5,3,-1,13', '--sieve-only',
                                          '--relation-dir', 'out/test-poly-forward'])
        self.assertIsNone(args.poly_file)
        self.assertEqual(args.polyselect_backend, 'msieve')
        self.assertIsNone(args.poly_seed)
        self.assertEqual(other, ['--poly', '-5,3,-1,13'])

    def test_real_msieve_polyselect_smoke(self):
        msieve_bin = _find_msieve_binary()
        if not msieve_bin:
            self.skipTest('msieve binary not available in test environment')
        # 65-digit semiprime (213 bits, below Msieve MIN_NFS_BITS=264 -> exercises driver.c patch).
        n65 = 100000000000000000000000000000029 * 100000000000000000000000000001053
        settings = dict(degree=4, width=8192, height=2048, q_min=50000, lp=1 << 25)
        with tempfile.TemporaryDirectory() as temp:
            work = Path(temp).resolve() / 'real-msieve'
            with patch('tools.polyselect.subprocess.run',
                       return_value=SimpleNamespace(returncode=0, stderr='')):
                selected = polyselect.select(
                    n65, work, settings, 'unused-backend',
                    threads=2, seconds=10,
                    polyselect_backend='msieve', msieve_binary=msieve_bin,
                    rng_seed=7,
                )
            self.assertTrue(selected.is_file())
            parsed = polyselect.parse_candidates(selected.read_text(encoding='utf-8'), n65)
            self.assertEqual(len(parsed), 1)
            saved = json.loads((work / 'selection.json').read_text(encoding='utf-8'))
            self.assertEqual(saved['polyselect_backend'], 'msieve')
            self.assertEqual(saved['rng_seed'], 7)
            self.assertGreater(len(saved['candidates']), 0)
            self.assertGreater(saved['candidates'][0]['murphy_E_common'], 0.0)


if __name__ == '__main__':
    unittest.main()
