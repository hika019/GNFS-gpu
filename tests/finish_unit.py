"""Native import framing, optional certificate audit, and verified CADO factors."""
import argparse
from datetime import datetime
import gzip
import io
import json
import math
import os
import random
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.finish import (cado_command, checked_shard, prepare, prime32,
                          read_job, run_cado)
from tools.tune import relation_stats
from tools import gnfs as cli
from tools import feedback
from tools import finish
from tools import msieve
from tools import tune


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
        self.root = Path(self.tmp.name).resolve()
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

    def test_tuning_script_help_outside_repository(self):
        result = subprocess.run([sys.executable, str(Path(tune.__file__).resolve()), '--help'],
                                cwd=self.root, capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('--filter', result.stdout)

    @staticmethod
    def windows_lock_error(code):
        error = PermissionError(13, 'simulated Windows file lock')
        error.winerror = code
        return error

    def test_finish_kernel_lock_blocks_second_owner_and_releases(self):
        with finish.FinishLock(self.work):
            self.assertEqual(json.loads((self.work / 'finish.lock').read_text())['pid'], os.getpid())
            with self.assertRaisesRegex(RuntimeError, 'another finish process'):
                finish.FinishLock(self.work).acquire()
        self.assertFalse((self.work / 'finish.lock').exists())
        self.assertTrue((self.work / '.finish.guard').exists())
        with finish.FinishLock(self.work):
            pass

    def test_finish_kernel_lock_blocks_other_process_and_recovers_hard_exit(self):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, sys.path)))
        code = ('import sys; from pathlib import Path; from tools.finish import FinishLock; '
                'lock=FinishLock(Path(sys.argv[1])); lock.acquire(); ')
        with finish.FinishLock(self.work):
            child = subprocess.run([sys.executable, '-c', code, str(self.work)],
                                   env=env, text=True, capture_output=True, timeout=30)
            self.assertNotEqual(child.returncode, 0)
            self.assertIn('another finish process', child.stderr)
        child = subprocess.run([sys.executable, '-c', code + 'import os; os._exit(0)', str(self.work)],
                               env=env, text=True, capture_output=True, timeout=30)
        self.assertEqual(child.returncode, 0, child.stderr)
        self.assertTrue((self.work / 'finish.lock').exists())
        # os._exit skips cleanup, but the OS released the lock automatically.
        with finish.FinishLock(self.work):
            pass
        self.assertFalse((self.work / 'finish.lock').exists())

    def test_finish_stale_child_and_container_recovery(self):
        marker = self.work / 'finish.lock'
        state = dict(version=1, pid=os.getpid(), child_pid=os.getpid(),
                     container=None, pending_launch=False)
        marker.write_text(json.dumps(state))
        with self.assertRaisesRegex(RuntimeError, 'child PID .* still running'):
            finish.FinishLock(self.work).acquire()
        self.assertEqual(json.loads(marker.read_text()), state)
        with patch('tools.finish._pid_alive', return_value=False):
            with finish.FinishLock(self.work):
                pass
        state.update(child_pid=None, container='gnfs-test-orphan')
        marker.write_text(json.dumps(state))
        with patch('tools.finish.subprocess.check_output', return_value='gnfs-test-orphan\n'):
            with self.assertRaisesRegex(RuntimeError, 'container .* still running'):
                finish.FinishLock(self.work).acquire()
        self.assertEqual(json.loads(marker.read_text()), state)
        with patch('tools.finish.subprocess.check_output', side_effect=OSError('Docker unavailable')):
            with self.assertRaises(OSError):
                finish.FinishLock(self.work).acquire()
        with patch('tools.finish.subprocess.check_output', return_value='unrelated-container\n'):
            with finish.FinishLock(self.work):
                pass
        self.assertFalse(marker.exists())

    def test_finish_refuses_legacy_or_uncertain_launch_without_deleting_marker(self):
        marker = self.work / 'finish.lock'
        for text in (f'{os.getpid()}\n', '0\n', 'broken json',
                     json.dumps(dict(version=1, pending_launch=True))):
            with self.subTest(text=text):
                marker.write_text(text)
                with self.assertRaises(RuntimeError):
                    finish.FinishLock(self.work).acquire()
                self.assertEqual(marker.read_text(), text)
        marker.unlink()
        with finish.FinishLock(self.work):
            pass

    def test_finish_refuses_unconfirmed_remote_mpi_ranks(self):
        marker = self.work / 'finish.lock'
        state = dict(version=1, pid=123, child_pid=None, container=None,
                     pending_launch=False, remote_hosts='node-a,node-b')
        marker.write_text(json.dumps(state))
        with self.assertRaisesRegex(RuntimeError, 'previous MPI ranks may still run'):
            finish.FinishLock(self.work).acquire()
        self.assertEqual(json.loads(marker.read_text()), state)

    def test_failed_remote_mpi_preserves_writer_marker(self):
        cmd = ['docker', 'run', '--name', 'gnfs-test', '-e', 'BWC_MPI=2x1',
               '-e', 'BWC_HOSTS=a,b', 'image']
        with finish.FinishLock(self.work) as lock, self.fake_cado('', 2) as popen:
            popen.return_value.pid = 123
            with self.assertRaisesRegex(RuntimeError, 'CADO exited 2'):
                run_cado(cmd, self.work / 'finish.log', 8051, lock)
            self.assertEqual(lock.state['remote_hosts'], 'a,b')
            with self.assertRaisesRegex(RuntimeError, 'previous MPI ranks'):
                lock.popen(['another-writer'])
        self.assertTrue((self.work / 'finish.lock').exists())

    def test_finish_tracks_child_and_keeps_orphan_container_marker(self):
        with finish.FinishLock(self.work) as lock:
            child = lock.popen([sys.executable, '-c', 'pass'])
            state = json.loads(lock.path.read_text())
            self.assertEqual(state['child_pid'], child.pid)
            self.assertFalse(state['pending_launch'])
            child.wait(timeout=30)
            lock.child_done()
            with self.assertRaises(FileNotFoundError):
                lock.popen([str(self.root / 'missing-executable')])
            self.assertFalse(lock.state['pending_launch'])
        with finish.FinishLock(self.work) as lock:
            lock.state.update(container='gnfs-test-orphan', child_pid=123)
            finish.atomic_json(lock.path, lock.state)
            with patch('tools.finish.subprocess.check_output', return_value='gnfs-test-orphan\n'):
                with self.assertRaisesRegex(RuntimeError, 'still running'):
                    lock.child_done()
        self.assertTrue((self.work / 'finish.lock').exists())

    def test_failed_native_collection_releases_child_and_kernel_lock(self):
        args = argparse.Namespace(gpu_binary='missing-backend', poly_file=self.poly,
                                  relation_dir=self.rels)
        for rc in (0, 2):
            with self.subTest(returncode=rc), finish.FinishLock(self.work) as lock:
                args.work_lock = lock
                proc = unittest.mock.Mock(pid=123)
                proc.wait.return_value = rc
                proc.poll.return_value = rc
                with patch('tools.finish.subprocess.Popen', return_value=proc):
                    if rc:
                        with self.assertRaises(subprocess.CalledProcessError):
                            finish.collect(args, self.job, 1)
                    else:
                        finish.collect(args, self.job, 1)
                self.assertIsNone(lock.state['child_pid'])
        self.assertFalse((self.work / 'finish.lock').exists())

    def test_atomic_json_retries_windows_locks_with_closed_unique_temp(self):
        path = self.work / 'state.json'
        legacy = path.with_suffix('.tmp')
        legacy.write_text('old interrupted update')
        for code in (5, 32, 33):
            with self.subTest(winerror=code):
                path.write_text('{"old": true}')
                original_replace = Path.replace
                attempts = []
                def locked(source, target):
                    attempts.append(source)
                    self.assertEqual(source.parent, path.parent)
                    self.assertNotEqual(source, legacy)
                    self.assertEqual(json.loads(source.read_text()), {'new': code})
                    self.assertEqual(json.loads(path.read_text()), {'old': True})
                    if len(attempts) <= 2:
                        raise self.windows_lock_error(code)
                    return original_replace(source, target)
                with patch.object(Path, 'replace', locked), \
                     patch('tools.finish.time.sleep') as sleep:
                    finish.atomic_json(path, {'new': code})
                self.assertEqual(len(attempts), 3)
                self.assertEqual(sleep.call_count, 2)
                self.assertEqual(len(set(attempts)), 1)
                self.assertEqual(json.loads(path.read_text()), {'new': code})
                self.assertFalse(attempts[0].exists())
        self.assertEqual(legacy.read_text(), 'old interrupted update')

    def test_atomic_json_timeout_and_other_errors_keep_previous_inventory(self):
        path = self.work / 'state.json'
        previous = b'{"committed": true}\n'
        path.write_bytes(previous)
        error = self.windows_lock_error(5)
        with patch.object(Path, 'replace', side_effect=error), \
             patch('tools.finish.time.monotonic', side_effect=[0, 0, 6]), \
             patch('tools.finish.time.sleep') as sleep:
            with self.assertRaises(PermissionError) as caught:
                finish.atomic_json(path, {'uncommitted': True})
        self.assertIs(caught.exception, error)
        self.assertEqual(sleep.call_count, 1)
        self.assertEqual(path.read_bytes(), previous)
        self.assertFalse(list(self.work.glob('.state.json.*.tmp')))
        # Real permission / disk errors on other platforms fail immediately.
        for error in (PermissionError(13, 'denied'), OSError(28, 'disk full')):
            with self.subTest(error=error), \
                 patch.object(Path, 'replace', side_effect=error), \
                 patch('tools.finish.time.sleep') as sleep:
                with self.assertRaises(OSError):
                    finish.atomic_json(path, {'uncommitted': True})
                sleep.assert_not_called()
            self.assertEqual(path.read_bytes(), previous)

    @unittest.skipUnless(os.name == 'nt', 'native Windows sharing semantics')
    def test_atomic_json_with_real_windows_reader_without_delete_sharing(self):
        import ctypes
        from ctypes import wintypes
        import threading
        path = self.work / 'state.json'
        path.write_text('{"old": true}')
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        create = kernel.CreateFileW
        create.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                           wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        create.restype = wintypes.HANDLE
        close = kernel.CloseHandle
        close.argtypes, close.restype = [wintypes.HANDLE], wintypes.BOOL
        handle = create(str(path), 0x80000000, 1 | 2, None, 3, 0x80, None)
        self.assertNotEqual(handle, wintypes.HANDLE(-1).value, ctypes.get_last_error())
        released = threading.Event()
        def release():
            close(handle)
            released.set()
        timer = threading.Timer(0.1, release)
        try:
            probe = self.work / 'probe.tmp'
            probe.write_text('probe')
            with self.assertRaises(OSError) as caught:
                probe.replace(path)
            self.assertIn(caught.exception.winerror, (5, 32, 33))
            timer.start()
            finish.atomic_json(path, {'new': True})
        finally:
            timer.cancel()
            if timer.ident is not None:
                timer.join()
            if not released.is_set():
                release()
        self.assertEqual(json.loads(path.read_text()), {'new': True})

    def test_bundle_promotion_lock_retry_commits_once(self):
        original_replace = Path.replace
        attempts = 0
        def locked(source, target):
            nonlocal attempts
            if target.parent == self.work / 'imports' and target.suffix == '.gz':
                attempts += 1
                if attempts == 1:
                    raise self.windows_lock_error(5)
            return original_replace(source, target)
        with patch.object(Path, 'replace', locked), \
             patch('tools.finish.time.sleep'), \
             patch('tools.finish._checked_bundle', wraps=finish._checked_bundle) as checked:
            self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (2, 1))
        self.assertEqual(checked.call_count, 1)
        state = finish.read_inventory(self.work)
        self.assertEqual(len(state['bundles']), 1)
        self.assertEqual(len(state['sources']), 1)
        self.assertEqual(attempts, 2)

    def test_failed_inventory_commit_resumes_from_last_committed_bundle(self):
        for tile in range(1, 129):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} '))
        original_insert = finish.ImportInventory._insert_sources
        def denied(inventory, records):
            original_insert(inventory, records)
            if inventory.db.execute('SELECT COUNT(*) FROM bundles').fetchone()[0] == 2:
                raise PermissionError(13, 'failure after inserting rows in the second transaction')
        with patch.object(finish.ImportInventory, '_insert_sources', denied):
            with self.assertRaises(PermissionError):
                prepare(self.rels, self.work, self.job, threads=1)
        state = finish.read_inventory(self.work)
        self.assertEqual(len(state['sources']), 128)
        self.assertEqual(len(state['bundles']), 1)
        first = self.work / state['bundles'][0]
        saved = first.read_bytes()
        self.assertFalse(list((self.work / 'imports').glob('.verify-*')))
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (258, 1))
        state = finish.read_inventory(self.work)
        self.assertEqual(len(state['sources']), 129)
        self.assertEqual(len(state['bundles']), 2)
        self.assertEqual(first.read_bytes(), saved)

    def test_full_certificates_and_immutable_incremental_bundles(self):
        self.assertEqual(prepare(self.rels, self.work, self.job, verify_relations=True), (2, 1))
        state = finish.read_inventory(self.work)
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
        state = finish.read_inventory(self.work)
        self.assertEqual(len(state['bundles']), 2)
        self.assertEqual(saved_bundle, bundle.read_bytes())
        self.shard.write_text(self.valid.replace('3,3', '3,5'))
        # Normal resume consumes immutable bundles without opening old shards.
        original_open = Path.open
        def guard(path, *args, **kwargs):
            if path.parent == self.rels:
                raise AssertionError('old shard opened')
            return original_open(path, *args, **kwargs)
        with patch.object(Path, 'open', guard):
            self.assertEqual(prepare(self.rels, self.work, self.job), (4, 1))
        with self.assertRaisesRegex(ValueError, 'shard changed'):
            prepare(self.rels, self.work, self.job, recheck_imported=True)

    def legacy_inventory(self):
        out = io.BytesIO()
        record = checked_shard(self.shard, self.job, out, set())
        bundle = 'imports/' + 'a' * 64 + '.rels.gz'
        (self.work / 'imports').mkdir(exist_ok=True)
        (self.work / bundle).write_bytes(gzip.compress(out.getvalue(), mtime=0))
        state = dict(manifest=self.job['manifest'], sources={self.shard.name: record}, bundles=[bundle])
        (self.work / 'imports.json').write_text(json.dumps(state))
        return state

    def test_legacy_inventory_migrates_once_without_rewriting_or_rechecking(self):
        old = self.legacy_inventory()
        legacy = self.work / 'imports.json'
        saved = legacy.read_bytes()
        original_open = Path.open
        def no_old_shard(path, *args, **kwargs):
            if path == self.shard:
                raise AssertionError('migrated original reopened')
            return original_open(path, *args, **kwargs)
        (self.rels / 'tile-1.rels').write_text(self.valid.replace('tile 0', 'tile 1'))
        with patch.object(Path, 'open', no_old_shard), \
             patch('tools.finish.atomic_json', side_effect=AssertionError('full JSON rewritten')):
            self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (4, 1))
        state = finish.read_inventory(self.work)
        self.assertEqual(state['sources']['tile-0.rels'], old['sources']['tile-0.rels'])
        self.assertEqual(len(state['sources']), 2)
        self.assertEqual(state['bundles'][0], old['bundles'][0])
        self.assertEqual(legacy.read_bytes(), saved)
        self.assertEqual(finish.next_tile_index(self.work), 2)
        # The database is now authoritative, even if the legacy backup disappears.
        legacy.unlink()
        self.shard.unlink()
        (self.rels / 'tile-1.rels').unlink()
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (4, 1))

    def test_interrupted_legacy_migration_rolls_back_and_retries(self):
        old = self.legacy_inventory()
        original_insert = finish.ImportInventory._insert_sources
        def failed(inventory, records):
            original_insert(inventory, records)
            raise OSError('migration interrupted before readiness marker')
        with patch.object(finish.ImportInventory, '_insert_sources', failed):
            with self.assertRaises(OSError):
                prepare(self.rels, self.work, self.job, threads=1)
        self.assertEqual(finish.read_inventory(self.work), old)
        self.assertEqual(finish.next_tile_index(self.work), 1)
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (2, 1))
        self.assertEqual(finish.read_inventory(self.work), old)
        self.assertEqual(finish.next_tile_index(self.work), 1)

    def test_committed_sqlite_transaction_survives_hard_exit(self):
        old = self.legacy_inventory()
        # Migrate, then append in another process that exits without closing the
        # database. The committed WAL must be recovered without source rechecks.
        inventory = finish.ImportInventory(self.work, self.job['manifest'])
        inventory.close()
        (self.work / 'imports/new.rels.gz').write_bytes((self.work / old['bundles'][0]).read_bytes())
        record = old['sources']['tile-0.rels']
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, sys.path)))
        code = ('import json,os,sys; from pathlib import Path; '
                'from tools.finish import ImportInventory; '
                'i=ImportInventory(Path(sys.argv[1]),sys.argv[2]); '
                'i.commit_bundle("imports/new.rels.gz", {"tile-1.rels":json.loads(sys.argv[3])}); '
                'os._exit(0)')
        child = subprocess.run([sys.executable, '-c', code, str(self.work),
                                self.job['manifest'], json.dumps(record)], env=env,
                               text=True, capture_output=True, timeout=30)
        self.assertEqual(child.returncode, 0, child.stderr)
        state = finish.read_inventory(self.work)
        self.assertEqual(len(state['sources']), 2)
        self.assertEqual(len(state['bundles']), 2)
        self.assertEqual(finish.next_tile_index(self.work), 2)

    def test_inventory_manifest_mismatch_does_not_import_legacy_rows(self):
        old = self.legacy_inventory()
        wrong = dict(self.job, manifest=self.job['manifest'] + ' different')
        with self.assertRaisesRegex(ValueError, 'different job'):
            prepare(self.rels, self.work, wrong, threads=1)
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (2, 1))
        self.assertEqual(finish.read_inventory(self.work), old)

    def test_committed_bundles_allow_removed_original_shards(self):
        prepare(self.rels, self.work, self.job)
        self.shard.unlink()
        # No original shards remain, but the committed bundles are sufficient.
        self.assertEqual(prepare(self.rels, self.work, self.job), (2, 1))
        with self.assertRaisesRegex(ValueError, 'missing|no completed'):
            prepare(self.rels, self.work, self.job, recheck_imported=True)

    def test_initial_collection_precedes_first_filter_and_honors_tile_budget(self):
        opts = ['--cado-backend', 'cpu', '--poly-file', str(self.poly), '--relation-dir', str(self.rels),
                '--work-dir', str(self.work), '--gpu-binary', 'backend', '--threads', '1']
        for limit in (0, 20):
            with self.subTest(limit=limit):
                events = []
                total = 0
                def imported(*args):
                    nonlocal total
                    total = 10 if total == 0 else 100
                    return total, 1
                def collected(args, job, target, relation_count=0):
                    events.append(('collect', target, relation_count))
                def filtered(*args):
                    events.append(('filter',))
                    return [47, 229], False
                with patch('tools.finish.prepare', side_effect=imported), \
                     patch('tools.finish.next_tile_index', return_value=10), \
                     patch('tools.finish.collect', side_effect=collected), \
                     patch('tools.finish.run_cado', side_effect=filtered), \
                     patch('tools.finish.subprocess.check_output', return_value='image-id'):
                    self.assertEqual(finish.main(opts + ['--max-tiles', str(limit)]), 0)
                wanted = finish.relation_target(self.job)
                self.assertEqual(events, [('collect', limit, wanted - 10), ('filter',)])
        # Filter/prepare-only must never precollect.
        with patch('tools.finish.prepare', return_value=(10, 1)), \
             patch('tools.finish.collect') as collect, \
             patch('tools.finish.run_cado', return_value=(None, True)), \
             patch('tools.finish.subprocess.check_output', return_value='image-id'):
            self.assertEqual(finish.main(opts[:-4] + ['--filter-only']), 1)
            collect.assert_not_called()

    def test_filter_can_request_more_after_initial_budget(self):
        opts = ['--cado-backend', 'cpu', '--poly-file', str(self.poly), '--relation-dir', str(self.rels),
                '--work-dir', str(self.work), '--gpu-binary', 'backend', '--threads', '1',
                '--tiles-per-round', '7']
        events = []
        def collected(args, job, target, relation_count=0):
            events.append(('collect', target, relation_count))
        def filtered(*args):
            events.append(('filter',))
            return (None, True) if len(events) == 2 else ([47, 229], False)
        with patch('tools.finish.prepare', side_effect=[(10, 1), (100, 2), (150, 3)]), \
             patch('tools.finish.next_tile_index', side_effect=[10, 40]), \
             patch('tools.finish.collect', side_effect=collected), \
             patch('tools.finish.run_cado', side_effect=filtered), \
             patch('tools.finish.subprocess.check_output', return_value='image-id'):
            self.assertEqual(finish.main(opts), 0)
        self.assertEqual(events, [('collect', 0, finish.relation_target(self.job) - 10),
                                  ('filter',), ('collect', 47, 0), ('filter',)])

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

    def test_default_import_trusts_native_math_and_matches_audited_bundle(self):
        log = io.StringIO()
        with patch('tools.finish.prime32', side_effect=AssertionError('redundant prime check')), \
             patch('sys.stderr', log):
            self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (2, 1))
        self.assertIn('imported raw reports=2 shards=1', log.getvalue())
        self.assertIn('verification=structure', log.getvalue())
        audited = self.root / 'audited'
        audited.mkdir()
        self.assertEqual(prepare(self.rels, audited, self.job, threads=1,
                                 verify_relations=True), (2, 1))
        state = finish.read_inventory(self.work)
        self.assertEqual(state, finish.read_inventory(audited))
        for bundle in state['bundles']:
            self.assertEqual((self.work / bundle).read_bytes(), (audited / bundle).read_bytes())
        # Structural mode never evaluates polynomial coefficients or coordinate GCDs.
        with patch('tools.finish.math.gcd', side_effect=AssertionError('redundant gcd')):
            checked_shard(self.shard, {}, io.BytesIO(), set(), verify_relations=False)

    def test_structural_import_still_rejects_incomplete_and_malformed_files(self):
        for invalid in (self.valid.replace('Total 2', 'Total 3'),
                        self.valid.replace('2,1:', '2,0:'),
                        self.valid.replace('tile 0', 'tile 1'),
                        self.valid.replace('3,3', '3,,3'),
                        self.valid.replace('3,3', ',3'),
                        self.valid.replace('3,3', '3,'),
                        self.valid.replace('3,3', 'xx'),
                        self.valid.split('# Total')[0],
                        self.valid.rstrip('\n'),
                        self.valid + '2,1:3,3:25\n'):
            with self.subTest(invalid=invalid):
                self.shard.write_text(invalid)
                with self.assertRaises(ValueError):
                    prepare(self.rels, self.work, self.job, threads=1)
                self.assertEqual(finish.read_inventory(self.work)['sources'], {})

    def test_cli_audit_flag_reaches_prepare_and_not_native_options(self):
        with patch('tools.gnfs.native_binary', return_value='backend'), \
             patch('tools.gnfs.finish.main', return_value=0) as finish_main:
            self.assertEqual(cli.main(['10763', '--poly-file', str(self.poly),
                                       '--relation-dir', str(self.rels), '--prepare-only',
                                       '--verify-relations']), 0)
            self.assertIn('--verify-relations', finish_main.call_args.args[0])
            self.assertNotIn('--verify-relations', finish_main.call_args.kwargs['native_options'])
        for audit in (False, True):
            with patch('tools.finish.prepare', return_value=(2, 1)) as imported:
                opts = ['--poly-file', str(self.poly), '--relation-dir', str(self.rels),
                        '--work-dir', str(self.work), '--prepare-only', '--threads', '1',
                        '--cado-backend', 'cpu']
                self.assertEqual(finish.main(opts + (['--verify-relations'] if audit else [])), 0)
                self.assertEqual(imported.call_args.args[-1], audit)

    def test_default_parallel_import_skips_certificate_math(self):
        # Deliberately use a composite token with the same product. Default mode
        # trusts C++ and checks framing; explicit audit must reject external data.
        for tile in range(129):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} ').replace('3,3', '9'))
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=2), (258, 1))
        audited = self.root / 'audited'
        audited.mkdir()
        with self.assertRaisesRegex(ValueError, 'nonprime factor'):
            prepare(self.rels, audited, self.job, threads=2, verify_relations=True)
        self.assertEqual(finish.read_inventory(audited)['sources'], {})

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
        inventory = finish.read_inventory(self.work)
        self.assertEqual(inventory, finish.read_inventory(parallel))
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
            prepare(self.rels, self.work, self.job, threads=2, verify_relations=True)
        inventory = finish.read_inventory(self.work)
        self.assertEqual(len(inventory['sources']), 128)
        committed = self.work / inventory['bundles'][0]
        saved = committed.read_bytes()
        self.assertFalse(list((self.work / 'imports').glob('.verify-*')))
        damaged.write_text(correct)
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=2,
                                 verify_relations=True), (258, 1))
        self.assertEqual(committed.read_bytes(), saved)

    def test_manifest_raw_v2_and_unknown_suffix(self):
        # raw-v2: exact collection (every verified relation); raw-v1: may hold geometric-dedup shards.
        manifest = (self.rels / 'manifest.txt').read_text()
        (self.rels / 'manifest.txt').write_text(manifest.replace(' raw-v1', ' raw-v2'))
        job = read_job(self.rels, self.poly)
        self.assertTrue(job['manifest'].endswith(' raw-v2'))
        self.assertEqual({k: v for k, v in job.items() if k != 'manifest'},
                         {k: v for k, v in self.job.items() if k != 'manifest'})
        (self.rels / 'manifest.txt').write_text(manifest.replace(' raw-v1', ' raw-v3'))
        with self.assertRaisesRegex(ValueError, 'unsupported relation manifest'):
            read_job(self.rels, self.poly)

    def test_mismatched_polynomial(self):
        self.poly.write_text(self.poly.read_text().replace('c3: 5', 'c3: 7'))
        with self.assertRaisesRegex(ValueError, 'polynomial does not match'):
            read_job(self.rels, self.poly)

    def test_prime_boundaries(self):
        for n in (2, 3, 37, 4294967291, 4294967311, 34359865769, 18446744073709551557):
            self.assertTrue(prime32(n))
        for n in (0, 1, 9, 3215031751, 4294967295, 341550071728321, 3825123056546413051, 1 << 64):
            self.assertFalse(prime32(n))

    def test_native_large_profile_metadata_resume_and_bounded_bootstrap(self):
        n = str(10**200 + 3)
        source = self.root / 'large.poly'
        source.write_text(self.poly.read_text().replace('10763', n))
        args, other, base = cli.parse_args([n, '--relation-dir', str(self.rels),
                                           '--poly-file', str(source), '--sieve-only', '--cado-backend', 'cpu'])
        values = {'tasks.lpb0': '38', 'tasks.lpb1': '39',
                  'tasks.sieve.mfb0': '109', 'tasks.sieve.mfb1': '120'}
        with patch('tools.gnfs.polyselect.parameters', return_value={'values': values}) as metadata:
            opts = cli.configure_large(args, other, 'unused', base)
        metadata.assert_called_once()
        self.assertEqual(args.relation_dir, self.rels / 'native-large')
        self.assertEqual(args.poly_file.read_bytes(), source.read_bytes())
        self.assertEqual({flag: int(opts[opts.index(flag)+1]) for flag in
                          ('--lpb0','--lpb1','--mfb0','--mfb1','--k')},
                         {'--lpb0':38,'--lpb1':39,'--mfb0':128,'--mfb1':128,'--k':4})
        saved = dict(self.job, lp=1<<39, k=4, lpb0=38, lpb1=39, mfb0=109, mfb1=120)
        args.relation_dir.mkdir()
        manifest = (f'GNFS031 {n} degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
                    'coefficients=-5,3,-1,5, ' +
                    ' '.join(str(saved[k]) for k in finish.FIELDS) + ' raw-v1\n')
        (args.relation_dir / 'manifest.txt').write_text(manifest)
        restored = read_job(args.relation_dir, args.poly_file)
        self.assertEqual(finish.relation_target(restored), 0)
        again, other, base = cli.parse_args([n, '--relation-dir', str(self.rels), '--prepare-only'])
        with patch('tools.gnfs.polyselect.parameters', side_effect=AssertionError('repeat metadata query')):
            resumed = cli.configure_large(again, other, 'unused', base)
        for field in finish.FIELDS:
            if field in ('q_min', 'q_max') and not saved[field]:
                continue
            if field in ('q', 'all'):
                continue
            flag = '--' + field.replace('_','-')
            self.assertEqual(int(resumed[resumed.index(flag)+1]), saved[field])
        cargs = argparse.Namespace(work_dir=self.work, image='cado-nfs-local', threads=2,
                                   gpu_binary=Path('native'), filter_only=False)
        cmd = cado_command(cargs, restored, 751)
        for value in ('tasks.lpb0=38','tasks.lpb1=39','tasks.sieve.mfb0=109','tasks.sieve.mfb1=120'):
            self.assertIn(value,cmd)

    def test_default128_keeps_small_jobs_bounded_and_bulk_collection(self):
        small = dict(self.job, lp=1<<25, k=2, mfb0=128, mfb1=128)
        legacy = dict(small, mfb0=0, mfb1=0)
        self.assertEqual(finish.relation_target(small), finish.relation_target(legacy))
        self.assertGreater(finish.relation_target(small), 0)
        self.assertEqual(finish.cofactor_bits(small, 0), 51)
        args = argparse.Namespace(work_dir=self.work, image='cado-nfs-local', threads=2,
                                  gpu_binary=Path('native'), filter_only=False)
        cmd = cado_command(args, small, 751)
        self.assertIn('tasks.sieve.mfb0=51', cmd)
        self.assertIn('tasks.sieve.mfb1=51', cmd)
        wide = dict(small, lp=1<<39, lpb0=38, lpb1=39, k=4)
        self.assertEqual(finish.cofactor_bits(wide, 0), 128)
        self.assertEqual(finish.relation_target(wide), 0)

    def test_native_large_explicit_mfb_overrides_default128(self):
        n = str(10**200+3)
        source = self.root / 'explicit.poly'
        source.write_text(self.poly.read_text().replace('10763', n))
        args, other, base = cli.parse_args([n, '--relation-dir', str(self.rels),
                                           '--poly-file', str(source), '--sieve-only',
                                           '--mfb0', '99', '--mfb1', '108', '--cado-backend', 'cpu'])
        with patch('tools.gnfs.polyselect.parameters', return_value={'values': {'tasks.lpb0':'35','tasks.lpb1':'36'}}):
            opts = cli.configure_large(args, other, 'unused', base)
        self.assertEqual({flag:int(opts[opts.index(flag)+1]) for flag in ('--mfb0','--mfb1','--k')},
                         {'--mfb0':99,'--mfb1':108,'--k':3})

    def test_no_cpu_work_in_gpu_or_filter_only_mode(self):
        args = argparse.Namespace(work_dir=self.work, image='cado-nfs-local', threads=2,
                                  gpu_binary=None, filter_only=False)
        self.assertNotIn('tasks.sieve.qmax=751', cado_command(args, self.job, 751))
        self.assertIn('slaves.hostnames=localhost', cado_command(args, self.job, 751))
        for gpu, only in ((Path('gnfs'), False), (None, True)):
            args.gpu_binary, args.filter_only = gpu, only
            self.assertIn('tasks.sieve.qmax=751', cado_command(args, self.job, 751))

    def test_cognition_backend_selects_gpu_programs_and_separate_checkpoints(self):
        parser = argparse.ArgumentParser()
        finish.add_cado_options(parser)
        args = parser.parse_args(['--cado-gpus', '0,2', '--cado-mpi', '2x1',
                                  '--cado-hosts', 'node-a,node-b'])
        finish.resolve_cado_options(args, parser)
        args.work_dir, args.threads = self.work, 4
        args.gpu_binary, args.filter_only = Path('gnfs'), False
        cmd = cado_command(args, self.job, 751)
        self.assertEqual(args.image, 'cado-nfs-cognition')
        self.assertEqual(cmd[cmd.index('--gpus') + 1], '"device=0,2"')
        self.assertIn('BWC_MPI=2x1', cmd)
        self.assertIn('BWC_HOSTS=node-a,node-b', cmd)
        self.assertIn('tasks.linalg.bwc.execbin=cognition-bwc', cmd)
        self.assertIn('tasks.workdir=/work/cado-cognition', cmd)
        self.assertIn('tasks.sieve.import=@/work/relations.list', cmd)
        self.assertNotIn('tasks.workdir=/work/cado', cmd)
        args.cado_backend = 'cpu'
        args.image = 'cado-nfs-local'
        cpu = cado_command(args, self.job, 751)
        self.assertNotIn('--gpus', cpu)
        self.assertIn('tasks.workdir=/work/cado', cpu)

    def test_cognition_options_are_not_forwarded_to_native_siever(self):
        with patch('tools.gnfs.native_binary', return_value='backend'), \
             patch('tools.gnfs.finish.main', return_value=0) as main:
            self.assertEqual(cli.main(['10763', '--poly-file', str(self.poly),
                                       '--relation-dir', str(self.rels), '--cado-gpus', '0,1']), 0)
            forwarded = main.call_args.args[0]
            self.assertEqual(forwarded[forwarded.index('--cado-backend') + 1], 'cognition')
            self.assertEqual(forwarded[forwarded.index('--cado-gpus') + 1], '0,1')
            self.assertNotIn('--cado-gpus', main.call_args.kwargs['native_options'])
        args, _, _ = cli.parse_args(['10763', '--cpu'])
        self.assertEqual((args.cado_backend, args.image), ('cpu', 'cado-nfs-local'))

    def test_cognition_gpu_and_rank_options_reject_invalid_values(self):
        for options in (['--cado-gpus', '0,0'], ['--cado-gpus', '0,'],
                        ['--cado-gpus', '-1'], ['--cado-mpi', '0x2'],
                        ['--cado-mpi', '2x2'], ['--cado-hosts', 'host;command'],
                        ['--cado-mpi', '2x1', '--cado-hosts', 'a'],
                        ['--cado-mpi', '2x1', '--cado-hosts', 'a,a']):
            with self.subTest(options=options), patch('sys.stderr', io.StringIO()):
                with self.assertRaises(SystemExit):
                    cli.parse_args(['10763', *options])

    def test_cognition_lingen_auto_uses_all_selected_gpu_capabilities(self):
        for devices, requested, expected in (
                ('GPU 0: Ada, SM 8.9, memory=20000 MiB\n', 'auto', 'cpu'),
                ('GPU 0: Hopper, SM 9.0, memory=80000 MiB\n', 'auto', 'gpu'),
                ('GPU 0: Hopper, SM 9.0, memory=80000 MiB\n'
                 'GPU 1: Ada, SM 8.9, memory=20000 MiB\n', 'auto', 'cpu'),
                ('GPU 0: Hopper, SM 9.0, memory=80000 MiB\n', 'cpu', 'cpu')):
            with self.subTest(devices=devices, requested=requested):
                args, _, _ = cli.parse_args(['10763', '--cado-lingen', requested])
                with patch('tools.finish.subprocess.check_output', return_value=devices):
                    finish.probe_cado_gpu(args)
                self.assertEqual(args.cado_lingen, expected)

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

    def test_cado_console_and_saved_log_have_identical_host_timestamps(self):
        raw = 'Info:Linear Algebra: Starting\n\n83 97\n'
        console = io.StringIO()
        logfile = self.work / 'timestamped.log'
        with self.fake_cado(raw, 0), patch('sys.stderr', console):
            self.assertEqual(run_cado([], logfile, 8051), ([83, 97], False))
        saved = logfile.read_text().splitlines()
        self.assertEqual(console.getvalue().splitlines()[1:], saved)
        for line in console.getvalue().splitlines():
            match = re.match(r'^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}[+-]\d{2}:\d{2})\] ', line)
            self.assertIsNotNone(match, line)
            stamp = datetime.fromisoformat(match[1])
            self.assertEqual(stamp.utcoffset(), stamp.astimezone().utcoffset())
        self.assertEqual([line.split('] ', 1)[1] for line in saved], raw.splitlines())

    def test_external_metadata_numeric_order_incremental_resume_and_recheck(self):
        # Empty directory and empty inventory must still fail with exact error.
        self.shard.unlink()
        empty_work = self.root / 'empty_work'
        empty_work.mkdir()
        with self.assertRaisesRegex(ValueError, 'no completed relation shards'):
            prepare(self.rels, empty_work, self.job, threads=1)

        # Populate out-of-order tiles plus unrelated entries that must be ignored.
        (self.rels / 'notes.txt').write_text('ignore me\n')
        (self.rels / 'tile-2.rels.tmp').write_text('in-progress temp\n')
        (self.rels / 'tile-999.rels').mkdir()
        for tile in (10, 2, 100):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} '))

        serial_work = self.root / 'serial_work'
        parallel_work = self.root / 'parallel_work'
        serial_work.mkdir()
        parallel_work.mkdir()
        with patch.object(finish, 'SCAN_INSERT_CHUNK', 2):
            self.assertEqual(prepare(self.rels, serial_work, self.job, threads=1), (6, 1))
            self.assertEqual(prepare(self.rels, parallel_work, self.job, threads=2), (6, 1))

        serial_inv = finish.read_inventory(serial_work)
        parallel_inv = finish.read_inventory(parallel_work)
        self.assertEqual(serial_inv, parallel_inv)
        # Numeric tile_index order (2, 10, 100), not lexicographic (10, 100, 2).
        self.assertEqual(list(serial_inv['sources'].keys()),
                         ['tile-2.rels', 'tile-10.rels', 'tile-100.rels'])
        self.assertEqual((serial_work / 'relations.list').read_bytes(),
                         (parallel_work / 'relations.list').read_bytes())
        for bundle in serial_inv['bundles']:
            self.assertEqual((serial_work / bundle).read_bytes(),
                             (parallel_work / bundle).read_bytes())

        # Direct _prepare call must clean up temp.scanned in finally.
        inv = finish.ImportInventory(serial_work, self.job['manifest'])
        try:
            finish._prepare(self.rels, serial_work, self.job, 1, False, False,
                            inv, serial_work / 'imports', 0.0)
            self.assertIsNone(inv.db.execute(
                "SELECT name FROM sqlite_temp_master WHERE name='scanned'").fetchone())
        finally:
            inv.close()

        # Incremental resume with additional out-of-order tiles.
        for tile in (20, 1, 3):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} '))
        with patch.object(finish, 'SCAN_INSERT_CHUNK', 2), \
             patch.object(finish, 'RECHECK_CHUNK_SIZE', 2):
            self.assertEqual(prepare(self.rels, serial_work, self.job, threads=1,
                                     recheck_imported=True), (12, 1))
            self.assertEqual(prepare(self.rels, parallel_work, self.job, threads=2,
                                     recheck_imported=True), (12, 1))

        serial_inv = finish.read_inventory(serial_work)
        parallel_inv = finish.read_inventory(parallel_work)
        self.assertEqual(serial_inv, parallel_inv)
        self.assertEqual(list(serial_inv['sources'].keys()),
                         ['tile-2.rels', 'tile-10.rels', 'tile-100.rels',
                          'tile-1.rels', 'tile-3.rels', 'tile-20.rels'])
        self.assertEqual((serial_work / 'relations.list').read_bytes(),
                         (parallel_work / 'relations.list').read_bytes())
        for bundle in serial_inv['bundles']:
            self.assertEqual((serial_work / bundle).read_bytes(),
                             (parallel_work / bundle).read_bytes())

        # recheck_imported detects corrupted shard across chunked hashing.
        tile10 = self.rels / 'tile-10.rels'
        original_tile10 = tile10.read_text()
        tile10.write_text(original_tile10.replace('3,3', '3,5'))
        with patch.object(finish, 'RECHECK_CHUNK_SIZE', 2):
            with self.assertRaisesRegex(ValueError, 'previously imported shard changed'):
                prepare(self.rels, serial_work, self.job, threads=2, recheck_imported=True)
        # Normal resume (recheck_imported=False) does not reopen previously imported shards.
        self.assertEqual(prepare(self.rels, serial_work, self.job, threads=1), (12, 1))

        # recheck_imported detects missing previously imported shard.
        tile10.write_text(original_tile10)
        (self.rels / 'tile-100.rels').unlink()
        with self.assertRaisesRegex(ValueError, 'previously imported source shards are missing'):
            prepare(self.rels, serial_work, self.job, threads=2, recheck_imported=True)

        # Invalid tile-*.rels filename is rejected.
        bad = self.rels / 'tile-abc.rels'
        bad.write_text(self.valid)
        with self.assertRaisesRegex(ValueError, 'invalid relation shard filename'):
            prepare(self.rels, serial_work, self.job, threads=1)

    def test_keyset_pagination_multi_batch_mixed_imported_and_pending(self):
        # First import a scattered subset (every 3rd tile in 0..299 -> 100 imported tiles).
        self.shard.unlink()
        for tile in range(0, 300, 3):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} '))
        serial_work = self.root / 'mixed_serial'
        parallel_work = self.root / 'mixed_parallel'
        serial_work.mkdir()
        parallel_work.mkdir()
        self.assertEqual(prepare(self.rels, serial_work, self.job, threads=1), (200, 1))
        self.assertEqual(prepare(self.rels, parallel_work, self.job, threads=2), (200, 1))

        # Add the remaining 200 interleaved pending tiles (> 128 -> spans 2 pending batches).
        for tile in range(300):
            if tile % 3 != 0:
                (self.rels / f'tile-{tile}.rels').write_text(
                    self.valid.replace('tile 0 ', f'tile {tile} '))
        with patch.object(finish, 'SCAN_INSERT_CHUNK', 64), \
             patch.object(finish, 'RECHECK_CHUNK_SIZE', 32):
            self.assertEqual(prepare(self.rels, serial_work, self.job, threads=1,
                                     recheck_imported=True), (600, 1))
            self.assertEqual(prepare(self.rels, parallel_work, self.job, threads=3,
                                     recheck_imported=True), (600, 1))

        serial_inv = finish.read_inventory(serial_work)
        parallel_inv = finish.read_inventory(parallel_work)
        self.assertEqual(serial_inv, parallel_inv)
        self.assertEqual(len(serial_inv['sources']), 300)
        self.assertEqual(len(serial_inv['bundles']), 3)
        self.assertEqual((serial_work / 'relations.list').read_bytes(),
                         (parallel_work / 'relations.list').read_bytes())
        for bundle in serial_inv['bundles']:
            self.assertEqual((serial_work / bundle).read_bytes(),
                             (parallel_work / bundle).read_bytes())

        # Late-chunk corruption is caught by streamed recheck_imported.
        late = self.rels / 'tile-295.rels'
        orig_late = late.read_text()
        late.write_text(orig_late.replace('3,3', '3,5'))
        with patch.object(finish, 'RECHECK_CHUNK_SIZE', 32):
            with self.assertRaisesRegex(ValueError, 'previously imported shard changed'):
                prepare(self.rels, parallel_work, self.job, threads=2, recheck_imported=True)
        late.write_text(orig_late)

        # Also exercise > 2*workers batches (5 batches with threads=2 -> 2 parallel windows).
        for tile in range(300, 550):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} '))
        full_serial = self.root / 'full_serial'
        full_parallel = self.root / 'full_parallel'
        full_serial.mkdir()
        full_parallel.mkdir()
        self.assertEqual(prepare(self.rels, full_serial, self.job, threads=1), (1100, 1))
        self.assertEqual(prepare(self.rels, full_parallel, self.job, threads=2), (1100, 1))
        inv_s = finish.read_inventory(full_serial)
        inv_p = finish.read_inventory(full_parallel)
        self.assertEqual(inv_s, inv_p)
        self.assertEqual(len(inv_s['bundles']), 5)
        self.assertEqual((full_serial / 'relations.list').read_bytes(),
                         (full_parallel / 'relations.list').read_bytes())
        for bundle in inv_s['bundles']:
            self.assertEqual((full_serial / bundle).read_bytes(),
                             (full_parallel / bundle).read_bytes())

    def test_relations_list_streamed_atomically_and_preserves_previous_on_error(self):
        # Create 3 bundles incrementally and stream relations.list with chunk_size=1.
        with patch.object(finish, 'RELATIONS_LIST_CHUNK', 1):
            self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (2, 1))
            for tile in (1, 2):
                (self.rels / f'tile-{tile}.rels').write_text(
                    self.valid.replace('tile 0 ', f'tile {tile} '))
                prepare(self.rels, self.work, self.job, threads=1)

        rel_list = self.work / 'relations.list'
        state = finish.read_inventory(self.work)
        self.assertEqual(len(state['bundles']), 3)
        expected = ''.join('/work/' + b + '\n' for b in state['bundles']).encode('utf-8')
        self.assertEqual(rel_list.read_bytes(), expected)
        self.assertFalse(list(self.work.glob('.relations.list.*.tmp')))

        inv = finish.ImportInventory(self.work, self.job['manifest'])
        try:
            self.assertEqual(inv.paths(), state['bundles'])
            self.assertEqual(list(inv.iter_paths(chunk_size=1)), state['bundles'])
        finally:
            inv.close()

        # Interrupted atomic replacement keeps previous relations.list intact with no leftover tmp.
        (self.rels / 'tile-3.rels').write_text(self.valid.replace('tile 0 ', 'tile 3 '))
        original_replace = finish._replace_file
        def fail_relations_list(source, target, *args, **kwargs):
            if target == rel_list:
                raise OSError('simulated crash before relations.list rename')
            return original_replace(source, target, *args, **kwargs)
        with patch('tools.finish._replace_file', side_effect=fail_relations_list):
            with self.assertRaisesRegex(OSError, 'simulated crash'):
                prepare(self.rels, self.work, self.job, threads=1)
        self.assertEqual(rel_list.read_bytes(), expected)
        self.assertFalse(list(self.work.glob('.relations.list.*.tmp')))

        # Retry succeeds and publishes all 4 bundles cleanly.
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=1), (8, 1))
        state = finish.read_inventory(self.work)
        self.assertEqual(len(state['bundles']), 4)
        self.assertEqual(rel_list.read_bytes(),
                         ''.join('/work/' + b + '\n' for b in state['bundles']).encode('utf-8'))
        self.assertFalse(list(self.work.glob('.relations.list.*.tmp')))

    def test_worker_prime_cache_budget_division_and_exact_primality(self):
        total = finish.TOTAL_PRIME_CACHE_BUDGET
        for workers in (1, 2, 3, 4, 8, 16):
            cap = finish._worker_prime_cache_limit(workers)
            self.assertEqual(cap, total // workers)
            self.assertLessEqual(cap * workers, total)
        self.assertEqual(finish._worker_prime_cache_limit(total + 10), 1)

        # checked_shard strictly caps primes set size while keeping exact primality checks.
        primes = set()
        checked_shard(self.shard, self.job, io.BytesIO(), primes,
                      verify_relations=True, prime_cache_limit=2)
        self.assertEqual(len(primes), 2)
        self.assertTrue(all(prime32(p) for p in primes))
        # A composite factor encountered when cache is already full must still be rejected.
        self.shard.write_text(self.valid.replace('2,5,d', 'a,d'))  # 0xa = 10 (composite)
        with self.assertRaisesRegex(ValueError, 'nonprime factor 10'):
            checked_shard(self.shard, self.job, io.BytesIO(), primes,
                          verify_relations=True, prime_cache_limit=2)
        self.assertEqual(len(primes), 2)

        # Parallel prepare divides TOTAL_PRIME_CACHE_BUDGET across active workers.
        self.shard.write_text(self.valid)
        for tile in range(1, 258):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} '))
        captured_initargs = []
        spawn_ctx = finish.multiprocessing.get_context('spawn')
        real_pool = spawn_ctx.Pool
        def wrapped_pool(*args, **kwargs):
            captured_initargs.append((kwargs.get('processes'), kwargs.get('initargs')))
            return real_pool(*args, **kwargs)
        with patch.object(finish.multiprocessing, 'get_context', return_value=spawn_ctx), \
             patch.object(spawn_ctx, 'Pool', side_effect=wrapped_pool):
            self.assertEqual(prepare(self.rels, self.work, self.job, threads=3,
                                     verify_relations=True), (516, 1))
        self.assertEqual(len(captured_initargs), 1)
        procs, initargs = captured_initargs[0]
        self.assertEqual(procs, 3)
        self.assertEqual(initargs, (self.job, True, total // 3))

    def test_interrupted_mid_batch_and_corrupted_shard_resume_equivalence(self):
        for tile in range(1, 260):
            (self.rels / f'tile-{tile}.rels').write_text(
                self.valid.replace('tile 0 ', f'tile {tile} '))
        corrupted = self.rels / 'tile-200.rels'
        original = corrupted.read_text()
        corrupted.write_text(original.replace('3,3', '9'))

        # Fails in batch 2 (tiles 128..255), leaving batch 1 (tiles 0..127) committed.
        with self.assertRaisesRegex(ValueError, 'nonprime factor'):
            prepare(self.rels, self.work, self.job, threads=2, verify_relations=True)
        mid_state = finish.read_inventory(self.work)
        self.assertEqual(len(mid_state['sources']), 128)
        self.assertEqual(len(mid_state['bundles']), 1)
        first_bundle = self.work / mid_state['bundles'][0]
        saved_first = first_bundle.read_bytes()
        self.assertFalse(list((self.work / 'imports').glob('.verify-*')))
        self.assertFalse((self.work / 'relations.list').exists())

        # Repair corrupted shard and resume; must match a clean serial run byte-for-byte.
        corrupted.write_text(original)
        self.assertEqual(prepare(self.rels, self.work, self.job, threads=2,
                                 verify_relations=True), (520, 1))
        self.assertEqual(first_bundle.read_bytes(), saved_first)

        clean_work = self.root / 'clean_work'
        clean_work.mkdir()
        self.assertEqual(prepare(self.rels, clean_work, self.job, threads=1,
                                 verify_relations=True), (520, 1))
        resumed_state = finish.read_inventory(self.work)
        clean_state = finish.read_inventory(clean_work)
        self.assertEqual(resumed_state, clean_state)
        self.assertEqual((self.work / 'relations.list').read_bytes(),
                         (clean_work / 'relations.list').read_bytes())
        for bundle in clean_state['bundles']:
            self.assertEqual((self.work / bundle).read_bytes(),
                             (clean_work / bundle).read_bytes())


class MsieveTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.job = dict(n=8051, degree=3, y0=-13, y1=2, coefficients=[-5, 3, -1, 5], manifest='fixture')
        inventory = finish.ImportInventory(self.work, self.job['manifest'])
        inventory.close()

    def bundle(self, name, text):
        path = self.work / name
        path.write_bytes(gzip.compress(text.encode('ascii'), mtime=0))
        db = sqlite3.connect(self.work / 'imports.sqlite3')
        with db:
            db.execute('INSERT INTO bundles(path) VALUES (?)', (name,))
        db.close()
        return name

    def store(self):
        store = msieve.ExactRelationStore(self.work, self.job['manifest'])
        self.addCleanup(store.close)
        return store

    def test_job_file(self):
        fb = self.work / 'job.fb'
        msieve.write_polynomial(fb, self.job)
        self.assertEqual(fb.read_bytes(), b'N 8051\nR0 -13\nR1 2\nA0 -5\nA1 3\nA2 -1\nA3 5\n')
        msieve.write_polynomial(fb, self.job)
        with self.assertRaisesRegex(ValueError, 'different polynomial'):
            msieve.write_polynomial(fb, dict(self.job, y0=-12))
        for bad in (dict(self.job, n=1 << 1024), dict(self.job, degree=9)):
            with self.assertRaises(ValueError):
                msieve.write_polynomial(fb, bad)

    def test_exact_dedup_two_rounds_without_rereading_committed_bundles(self):
        first = self.bundle('a.gz', '3,1:7:2,5,d\n2,1:3,3:25\n3,1:7:d,5,2\n')
        self.bundle('b.gz', '2,1:3,3:25\n4,1:2:3\n')
        store = self.store()
        self.assertEqual(store.update(), dict(raw_reports=5, distinct_relations=3, duplicate_relations=2))
        (self.work / first).unlink()  # committed gzip input is never reopened
        self.bundle('c.gz', '3,1:7:2,5,d\n-1,18446744073709551615:10000000f:2\n')
        self.assertEqual(store.update(), dict(raw_reports=7, distinct_relations=4, duplicate_relations=3))
        output = self.work / 'job.dat'
        store.publish(output, 8051)
        expected = (b'N 8051\n-1,18446744073709551615:10000000f:2\n'
                    b'2,1:3,3:25\n3,1:7:2,5,d\n4,1:2:3\n')
        self.assertEqual(output.read_bytes(), expected)
        store.publish(output, 8051)
        self.assertEqual(output.read_bytes(), expected)

    def test_output_order_and_full_width_keys(self):
        # Values colliding in Msieve's 37/27-bit key must remain distinct.
        lines = ['2,1:3:5', f'{2+(1<<37)},1:3:5', f'2,{1+(1<<27)}:3:5',
                 f'2,{1+(1<<32)}:3:5', f'2,{1+(1<<63)}:3:5']
        self.bundle('a.gz', '\n'.join(reversed(lines)) + '\n')
        store = self.store()
        self.assertEqual(store.update()['distinct_relations'], 5)
        output = self.work / 'job.dat'
        store.publish(output, 8051)
        self.assertEqual(output.read_text().splitlines()[1:],
                         sorted(lines, key=lambda line: tuple(map(int, line.split(':')[0].split(',')))))

    def test_shuffled_commits_and_failed_publish_preserve_canonical_union(self):
        lines = ['3,1:7:2,5,d\n', '2,1:3,3:25\n', '3,1:7:d,2,5\n',
                 '4,1:5:137\n', '2,1:3,3:25\n']
        rng = random.Random(41)
        rng.shuffle(lines)
        output = self.work / 'job.dat'
        store = self.store()
        committed = set()
        for i, line in enumerate(lines):
            name = self.bundle(f'{i}.gz', line)
            store.update()
            committed.add(msieve.checked_relation(line.encode())[2])
            store.publish(output, self.job['n'])
            expected = f'N {self.job["n"]}\n' + ''.join(sorted(
                committed, key=lambda text: tuple(map(int, text.split(':')[0].split(',')))))
            self.assertEqual(output.read_text(), expected)
            self.assertEqual(store.db.execute('SELECT COUNT(*) FROM imported').fetchone()[0], i+1)
            # Retrying an already committed bundle must not double its raw count.
            store.import_bundle(name)
            self.assertEqual(store.update()['raw_reports'], i+1)
        saved = output.read_bytes()
        with patch('tools.msieve._replace_file', side_effect=OSError('publication failed')):
            with self.assertRaisesRegex(OSError, 'publication failed'):
                store.publish(output, self.job['n'])
        self.assertEqual(output.read_bytes(), saved)
        store.publish(output, self.job['n'])
        self.assertEqual(output.read_bytes(), saved)
        self.assertEqual(store.update(), dict(raw_reports=5, distinct_relations=3, duplicate_relations=2))

    def test_hard_crash_mid_bundle_rolls_back_and_resumes(self):
        name = self.bundle('a.gz', '2,1:3:5\n3,1:7:d\n')
        code = '''
import os,sys
from pathlib import Path
from tools import msieve
store=msieve.ExactRelationStore(Path(sys.argv[1]), 'fixture')
original=msieve.checked_relation
def crash(raw):
    if raw.startswith(b'3,'):
        os._exit(19)
    return original(raw)
msieve.checked_relation=crash
store.import_bundle('a.gz')
'''
        result = subprocess.run([sys.executable, '-c', code, str(self.work)],
                                env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, sys.path))), timeout=30)
        self.assertEqual(result.returncode, 19)
        store = self.store()
        self.assertEqual(store.db.execute('SELECT COUNT(*) FROM relations').fetchone()[0], 0)
        self.assertEqual(store.db.execute('SELECT COUNT(*) FROM imported').fetchone()[0], 0)
        self.assertEqual(store.update(), dict(raw_reports=2, distinct_relations=2, duplicate_relations=0))
        self.assertEqual(store.db.execute('SELECT path FROM imported').fetchone()[0], name)

    def test_reject_ranges_even_on_duplicate_coordinates(self):
        for raw in (f'{1<<63},1:2:3\n', f'-{1<<63},1:2:3\n', f'1,{1<<64}:2:3\n',
                    '1,0:2:3\n', '1,-1:2:3\n', '1,1:1000000000000:3\n',
                    '1,1:' + '2,' * 4096 + '2:3\n'):
            with self.subTest(raw=raw[:80]), self.assertRaises(ValueError):
                msieve.checked_relation(raw.encode())
        msieve.checked_relation(f'{(1<<63)-1},{(1<<64)-1}:ffffffffffff:10000000f\n'.encode())
        for size in (8191, 8192):
            raw = b'1,1:' + b'0' * (size-8) + b'2:3\n'
            self.assertEqual(len(raw), size)
            if size == 8191:
                msieve.checked_relation(raw)
            else:
                with self.assertRaisesRegex(ValueError, '8191'):
                    msieve.checked_relation(raw)
        self.bundle('a.gz', '2,1:3:5\n2,1:1000000000000:5\n')
        store = self.store()
        with self.assertRaisesRegex(ValueError, r'2\^48'):
            store.update()
        self.assertEqual(store.db.execute('SELECT COUNT(*) FROM relations').fetchone()[0], 0)

    def test_output_parser_and_product_verification(self):
        factors, result = msieve.parse_output('filtering wants 1000000 more relations\n')
        self.assertTrue(result['needs_more_relations'])
        self.assertEqual(result['requested_additional'], 1000000)
        self.assertFalse(msieve.verified_factors(factors, 8051))
        text = ('reading relations for dependency 1\nalgebraic square root failed\n'
                'reading relations for dependency 2\nGCD is N, no factor found\n'
                'matrix is 100 x 164 (1.0 MB) with weight 1234 (7.52/col)\n'
                'p2 factor: 83\nprp2: 97\n')
        factors, result = msieve.parse_output(text)
        self.assertTrue(msieve.verified_factors(factors, 8051))
        stamped = ''.join('[2026-12-01 12:00:00.000+09:00] ' + line + '\n' for line in text.splitlines())
        self.assertEqual(msieve.parse_output(stamped), (factors, result))
        self.assertEqual(result['matrix'], dict(rows=100, cols=164, nnz=1234, excess=64))
        for bad in ([1, 8051], [83], [83, 97, 97], [83, 101]):
            self.assertFalse(msieve.verified_factors(bad, 8051))
        derived = msieve.complete_factors([83], 8051)
        self.assertTrue(msieve.verified_factors(derived, 8051))
        for bad in ([], [1], [101], [83, 101], [8051]):
            self.assertFalse(msieve.verified_factors(msieve.complete_factors(bad, 8051), 8051))

    def test_checkpoint_framing(self):
        checkpoint = self.work / 'job.dat.chk'
        (self.work / 'job.dat.mat').write_bytes(struct.pack('<3I', 100, 10, 164))
        size = 16 + 7 * 64 * 8 + 64 * 4 + 4 + 5 * 164 * 8
        data = struct.pack('<4I', 164, 64, 1, 64) + bytes(size-16)
        checkpoint.write_bytes(data)
        self.assertTrue(msieve.valid_checkpoint(self.work))
        checkpoint.write_bytes(data[:-1])
        self.assertFalse(msieve.valid_checkpoint(self.work))

    def test_default_backend_and_cado_opt_in(self):
        for options in ([], ['--cpu']):
            args, _, _ = cli.parse_args(['8051', *options])
            self.assertEqual(args.postprocessor, 'msieve')
        for option in (['--cado-backend', 'cpu'], ['--image', 'reference'],
                       ['--cado-gpus', 'all'], ['--cado-lingen', 'auto'], ['--cado-mpi', '1x1']):
            args, _, _ = cli.parse_args(['8051', *option])
            self.assertEqual(args.postprocessor, 'cado')

    def test_phase_resume_threads_and_changed_input_invalidation(self):
        self.bundle('a.gz', '2,1:3:5\n')
        executable = self.work / 'msieve.exe'
        executable.write_bytes(b'fixture executable')
        calls = []

        def phase(command, directory, log, lock):
            flag = command[1]
            calls.append(flag)
            self.assertEqual(command[command.index('-t')+1], '3')
            self.assertNotIn('docker', command)
            text = ''
            if flag == '-nc1':
                (directory / 'job.dat.cyc').write_bytes(b'filter cycles')
            elif flag == '-nc2':
                (directory / 'job.dat.cyc').write_bytes(b'LA cycles')
                raise RuntimeError('simulated LA interruption')
            elif flag == '-ncr':
                (directory / 'job.dat.dep').write_bytes(b'dependencies')
            else:
                text = ('error: cannot recover square root mod q\nalgebraic square root failed\n'
                        'GCD is 1, no factor found\np2: 83\np2: 97\n')
            log.write_text(text)
            return 0, 0.1, None

        with patch('tools.msieve.run_phase', side_effect=phase):
            with self.assertRaisesRegex(RuntimeError, 'simulated LA interruption'):
                msieve.postprocess(self.work, self.job, executable, 3)
            with patch('tools.msieve.valid_checkpoint', return_value=True):
                self.assertEqual(msieve.postprocess(self.work, self.job, executable, 3), ([83, 97], False))
            self.assertEqual(calls, ['-nc1', '-nc2', '-ncr', '-nc3'])
            self.assertEqual(msieve.postprocess(self.work, self.job, executable, 3), ([83, 97], False))
            self.assertEqual(calls[-1], '-nc3')
            self.bundle('b.gz', '3,1:7:d\n')
            with self.assertRaisesRegex(RuntimeError, 'simulated LA interruption'):
                msieve.postprocess(self.work, self.job, executable, 3)
            self.assertEqual(calls[-2:], ['-nc1', '-nc2'])

    def test_filter_more_and_sqrt_failure_do_not_claim_success(self):
        self.bundle('a.gz', '2,1:3:5\n')
        executable = self.work / 'msieve.exe'
        executable.write_bytes(b'fixture executable')

        def more(command, directory, log, lock):
            log.write_text('filtering wants 1000000 more relations\n')
            return 0, 0.1, None

        with patch('tools.msieve.run_phase', side_effect=more):
            self.assertEqual(msieve.postprocess(self.work, self.job, executable, 2), (None, True))
        summary = json.loads((self.work / 'filtering.json').read_text())
        self.assertFalse(summary['product_verified'])
        self.assertEqual(summary['needs_more_rounds'], 1)

        def fail(command, directory, log, lock):
            suffix = {'-nc1': 'cyc', '-nc2': 'dep'}.get(command[1])
            if suffix:
                (directory / ('job.dat.' + suffix)).write_bytes(b'fixture')
            log.write_text('GCD is N, no factor found\n')
            return 0, 0.1, None

        with patch('tools.msieve.run_phase', side_effect=fail), self.assertRaisesRegex(RuntimeError, 'product-verified'):
            msieve.postprocess(self.work, self.job, executable, 2)
        self.assertFalse(json.loads((self.work / 'filtering.json').read_text())['product_verified'])

    def test_msieve_initial_collection_targets_wanted_and_respects_caps(self):
        rels = self.work / 'init_rels'
        work = self.work / 'init_rels.work'
        poly = self.work / 'init.poly'
        poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
        settings = dict(B=100, lp=10000, k=2, lpb0=0, lpb1=0, mfb0=0, mfb1=0)
        wanted = finish.relation_target(settings)
        self.assertGreater(wanted, 0)
        manifest = ('GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
                    'coefficients=-5,3,-1,5, '
                    '100 10000 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v1\n')

        def run_case(extra_args, settings_override=None):
            if rels.exists():
                for child in rels.iterdir():
                    child.unlink()
                rels.rmdir()
            rels.mkdir(exist_ok=True)
            captured = {}

            def fake_collect(command):
                captured['command'] = command
                (rels / 'manifest.txt').write_text(manifest)
                return 0, 1234

            cfg = settings if settings_override is None else settings_override
            with patch('tools.gnfs.native_binary', return_value='backend'), \
                 patch('tools.gnfs.subprocess.check_output', return_value=json.dumps(cfg)), \
                 patch('tools.gnfs.collect_initial', side_effect=fake_collect), \
                 patch('tools.gnfs.finish.main', return_value=0) as finish_main:
                rc = cli.main(['10763', '--poly-file', str(poly),
                               '--relation-dir', str(rels), '--work-dir', str(work), *extra_args])
                self.assertEqual(rc, 0)
                captured['auto_tiles'] = finish_main.call_args.kwargs.get('auto_tiles')
            return captured

        # Default Msieve auto mode: continuous collection to wanted (tiles=0).
        res = run_case([])
        cmd = res['command']
        self.assertEqual(cmd[cmd.index('--tiles') + 1], '0')
        self.assertEqual(cmd[cmd.index('--relations-target') + 1], str(wanted))
        self.assertTrue(res['auto_tiles'])

        # --max-tiles caps initial collection without disabling auto mode.
        res = run_case(['--max-tiles', '50000'])
        self.assertEqual(res['command'][res['command'].index('--tiles') + 1], '50000')
        self.assertEqual(res['command'][res['command'].index('--relations-target') + 1], str(wanted))
        self.assertTrue(res['auto_tiles'])

        # Explicit --tiles preserves bounded batch and disables auto mode.
        res = run_case(['--tiles', '2000'])
        self.assertEqual(res['command'][res['command'].index('--tiles') + 1], '2000')
        self.assertFalse(res['auto_tiles'])

        # Explicit --tiles capped by --max-tiles.
        res = run_case(['--tiles', '2000', '--max-tiles', '500'])
        self.assertEqual(res['command'][res['command'].index('--tiles') + 1], '500')
        self.assertFalse(res['auto_tiles'])

        # Uncalibrated wide profile (wanted == 0) keeps bounded bootstrap.
        wide = dict(B=100, lp=1 << 39, k=4, lpb0=38, lpb1=39, mfb0=128, mfb1=128)
        self.assertEqual(finish.relation_target(wide), 0)
        res = run_case([], settings_override=wide)
        self.assertEqual(res['command'][res['command'].index('--tiles') + 1], '10000')

    def test_estimate_round_tiles_yield_bounds_and_fallbacks(self):
        # Missing / non-positive requested_additional falls back to default.
        for req in (None, 0, -5):
            self.assertEqual(finish.estimate_round_tiles(10000, req, distinct_total=500, tiles_total=10), 10000)
        # Missing yield falls back to default.
        self.assertEqual(finish.estimate_round_tiles(10000, 100000), 10000)
        # Cumulative yield fallback when delta is unavailable: 100 rel / 10 tiles = 10 rel/tile.
        # ceil(200000 * 1.15 / 10) = 23000.
        self.assertEqual(finish.estimate_round_tiles(10000, 200000, distinct_total=100, tiles_total=10), 23000)
        # Recent delta yield takes precedence over cumulative yield: 200 / 10 = 20 rel/tile.
        # ceil(400000 * 1.15 / 20) = 23000.
        self.assertEqual(finish.estimate_round_tiles(
            10000, 400000, distinct_delta=200, tiles_delta=10, distinct_total=1000, tiles_total=1000), 23000)
        # Floor clamp at default_tiles.
        self.assertEqual(finish.estimate_round_tiles(10000, 1000, distinct_total=500, tiles_total=10), 10000)
        # Ceiling clamp at default_tiles * max_scale.
        self.assertEqual(finish.estimate_round_tiles(1000, 10**9, distinct_total=1, tiles_total=10, max_scale=50), 50000)

    def test_msieve_incremental_round_sizing_and_resume(self):
        rels = self.work / 'rels'
        rels.mkdir()
        poly = self.work / 'job.poly'
        poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
        manifest = ('GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
                    'coefficients=-5,3,-1,5, '
                    '100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v1\n')
        (rels / 'manifest.txt').write_text(manifest)
        executable = self.work / 'msieve.exe'
        executable.write_bytes(b'fixture')
        wanted = finish.relation_target(finish.read_job(rels, poly))
        base_opts = ['--poly-file', str(poly), '--relation-dir', str(rels),
                     '--work-dir', str(self.work), '--gpu-binary', 'backend', '--threads', '1']

        # Case 1: Resume before any filter attempt precollects up to wanted in auto mode.
        events = []
        def fake_collect(args, job, target, relation_count=0):
            events.append(('collect', target, relation_count))
        def fake_post(work, job, exe, threads, lock):
            events.append(('post',))
            (work / 'filtering.json').write_text(json.dumps({'backend': 'msieve', 'product_verified': True}))
            return ([47, 229], False)
        with patch('tools.finish.prepare', side_effect=[(10, 1), (wanted, 2)]), \
             patch('tools.finish.next_tile_index', return_value=10), \
             patch('tools.finish.collect', side_effect=fake_collect), \
             patch('tools.msieve.postprocess', side_effect=fake_post):
            self.assertEqual(finish.main(base_opts, msieve_executable=executable, auto_tiles=True), 0)
        self.assertEqual(events, [('collect', 0, wanted - 10), ('post',)])

        # Case 2: After a prior filter requested more relations, skip precollect and
        # size the next round from requested_additional and observed yield, capped by --max-tiles.
        metrics_path = self.work / 'filtering.json'
        metrics_path.write_text(json.dumps({'backend': 'msieve', 'needs_more_rounds': 1, 'phases': {'filter': [{}]}}))
        events.clear()
        def fake_post_more(work, job, exe, threads, lock):
            events.append(('post',))
            if len(events) == 1:
                summary = dict(backend='msieve', needs_more_rounds=2, distinct_relations=100,
                               requested_additional=200000, phases={'filter': [{}, {}]})
                metrics_path.write_text(json.dumps(summary))
                return (None, True)
            metrics_path.write_text(json.dumps({'backend': 'msieve', 'product_verified': True}))
            return ([47, 229], False)
        # yield = 100 / 10 = 10 rel/tile -> ceil(200000 * 1.15 / 10) = 23000 -> target = 10 + 23000 = 23010
        with patch('tools.finish.prepare', side_effect=[(10, 1), (150, 2)]), \
             patch('tools.finish.next_tile_index', return_value=10), \
             patch('tools.finish.tile_count', return_value=10), \
             patch('tools.finish.collect', side_effect=fake_collect), \
             patch('tools.msieve.postprocess', side_effect=fake_post_more):
            self.assertEqual(finish.main(base_opts, msieve_executable=executable, auto_tiles=True), 0)
        self.assertEqual(events, [('post',), ('collect', 23010, 0), ('post',)])

        # Case 3: --max-tiles strictly caps the estimated incremental round target.
        metrics_path.write_text(json.dumps({'backend': 'msieve', 'needs_more_rounds': 1, 'phases': {'filter': [{}]}}))
        events.clear()
        with patch('tools.finish.prepare', side_effect=[(10, 1), (150, 2)]), \
             patch('tools.finish.next_tile_index', return_value=10), \
             patch('tools.finish.tile_count', return_value=10), \
             patch('tools.finish.collect', side_effect=fake_collect), \
             patch('tools.msieve.postprocess', side_effect=fake_post_more):
            self.assertEqual(finish.main(base_opts + ['--max-tiles', '15000'],
                                         msieve_executable=executable, auto_tiles=True), 0)
        self.assertEqual(events, [('post',), ('collect', 15000, 0), ('post',)])

        # Case 4: Explicit --tiles-per-round disables auto sizing.
        metrics_path.write_text(json.dumps({'backend': 'msieve', 'needs_more_rounds': 1, 'phases': {'filter': [{}]}}))
        events.clear()
        with patch('tools.finish.prepare', side_effect=[(10, 1), (150, 2)]), \
             patch('tools.finish.next_tile_index', return_value=10), \
             patch('tools.finish.tile_count', return_value=10), \
             patch('tools.finish.collect', side_effect=fake_collect), \
             patch('tools.msieve.postprocess', side_effect=fake_post_more):
            self.assertEqual(finish.main(base_opts + ['--tiles-per-round', '500'],
                                         msieve_executable=executable, auto_tiles=False), 0)
        self.assertEqual(events, [('post',), ('collect', 510, 0), ('post',)])

    def test_checked_relation_fast_path_and_strict_fallback(self):
        # Canonical sorted lowercase hex lines return exact coordinates and identical text.
        for raw in (b'0,1::\n',
                    b'-123456789012345,18446744073709551615:2,3,f,10,ffffffffffff:5,d\n',
                    f'{(1<<63)-1},{(1<<64)-1}:2:ffffffffffff\n'.encode()):
            a, b_bytes, line = msieve.checked_relation(raw)
            self.assertEqual(line.encode('ascii'), raw)
            self.assertEqual(int.from_bytes(b_bytes, 'big'), int(raw.split(b',')[1].split(b':')[0]))
        # Unsorted factors, leading zeros, and -0 fall back cleanly and normalize.
        a, b_bytes, line = msieve.checked_relation(b'-5,7:0d,2,03:f,5\n')
        self.assertEqual((a, int.from_bytes(b_bytes, 'big'), line), (-5, 7, '-5,7:2,3,d:5,f\n'))
        a, b_bytes, line = msieve.checked_relation(b'-0,1:2:3\n')
        self.assertEqual((a, int.from_bytes(b_bytes, 'big'), line), (0, 1, '0,1:2:3\n'))
        # Invalid inputs are still rejected.
        for bad in (b'1,1:1:2\n', b'1,1:0:2\n', b'1,1:1000000000000:2\n',
                    b'+1,1:2:3\n', b'1,0:2:3\n',
                    b'1,1:2:3:4\n', b'1,1,2:2:3\n', b'1,1:2:G\n', b'1,1:2:3'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                msieve.checked_relation(bad)

    def test_incremental_publish_strips_free_relations_and_appends_deltas(self):
        output = self.work / 'job.dat'
        self.bundle('r1.gz', '10,1:3:5\n2,1:2:3\n10,1:3:5\n')
        store = self.store()
        self.assertEqual(store.update(), dict(raw_reports=3, distinct_relations=2, duplicate_relations=1))
        store.publish(output, 8051, incremental=True)
        self.assertEqual(output.read_text(), 'N 8051\n2,1:2:3\n10,1:3:5\n')

        # Simulate Msieve appending free relations, with no new relations imported.
        with output.open('ab') as out:
            out.write(b'5,0:5:5\n11,0:b:b\n')
        store.publish(output, 8051, incremental=True)
        self.assertEqual(output.read_text(), 'N 8051\n2,1:2:3\n10,1:3:5\n')

        # Simulate Msieve appending free relations AND a new bundle arriving with
        # duplicates, negative a, and >32-bit / >2^63 coordinates.
        with output.open('ab') as out:
            out.write(b'7,0:7:7\n')
        self.bundle('r2.gz', f'2,1:2:3\n-1,{1+(1<<63)}:10000000f:2\n{2+(1<<37)},1:3:5\n')
        self.assertEqual(store.update(), dict(raw_reports=6, distinct_relations=4, duplicate_relations=2))
        store.publish(output, 8051, incremental=True)
        lines = output.read_text().splitlines()
        self.assertEqual(lines[0], 'N 8051')
        self.assertEqual(len(lines) - 1, 4)
        self.assertNotIn('7,0:7:7', lines)
        self.assertEqual(set(lines[1:]), {
            '2,1:2:3', '10,1:3:5', f'-1,{1+(1<<63)}:10000000f:2', f'{2+(1<<37)},1:3:5'})
        # Calling incremental publish again with no changes is a no-op.
        store.publish(output, 8051, incremental=True)
        self.assertEqual(output.read_text().splitlines(), lines)

        # Corrupting the exported prefix forces a clean full atomic canonical rebuild.
        output.write_text('N 8051\ncorrupted\n')
        store.publish(output, 8051, incremental=True)
        self.assertEqual(output.read_text().splitlines(),
                         ['N 8051', f'-1,{1+(1<<63)}:10000000f:2', '2,1:2:3', '10,1:3:5', f'{2+(1<<37)},1:3:5'])

        # Deleting job.dat also cleanly falls back to full rebuild.
        output.unlink()
        store.publish(output, 8051, incremental=True)
        self.assertEqual(output.read_text().splitlines(),
                         ['N 8051', f'-1,{1+(1<<63)}:10000000f:2', '2,1:2:3', '10,1:3:5', f'{2+(1<<37)},1:3:5'])

    def test_batch_ingest_dedups_within_and_across_batches_atomically(self):
        lines = [
            f'{i},1:3:5\n' for i in range(10, 0, -1)
        ] + [
            '5,1:3:5\n', '1,1:3:5\n', f'5,{1+(1<<32)}:3:5\n', f'5,{1+(1<<63)}:3:5\n',
        ]
        self.bundle('batch.gz', ''.join(lines))
        store = self.store()
        with patch.object(msieve, 'INGEST_BATCH_SIZE', 4):
            self.assertEqual(store.update(), dict(raw_reports=14, distinct_relations=12, duplicate_relations=2))
        self.assertEqual(store.db.execute('SELECT COUNT(*) FROM pending_export').fetchone()[0], 12)
        output = self.work / 'job.dat'
        store.publish(output, 8051, incremental=True)
        self.assertEqual(store.db.execute('SELECT COUNT(*) FROM pending_export').fetchone()[0], 0)
        self.assertEqual(len(output.read_text().splitlines()) - 1, 12)

        # Error in a later batch rolls back earlier flushed batches of the same bundle.
        bad = [f'{i},1:2:3\n' for i in range(100, 108)] + ['200,0:2:3\n']
        self.bundle('bad.gz', ''.join(bad))
        with patch.object(msieve, 'INGEST_BATCH_SIZE', 3), self.assertRaises(ValueError):
            store.update()
        self.assertEqual(store.db.execute('SELECT COUNT(*) FROM relations').fetchone()[0], 12)
        self.assertEqual(store.db.execute('SELECT COUNT(*) FROM pending_export').fetchone()[0], 0)

    def test_multi_bundle_batched_ingest_dedup_and_deterministic_parallel_order(self):
        bundle_texts = [
            ('m0.gz', '# Total 3 reports [0s/r, 0r/sq]\n10,1:3:5\n2,1:2:3\n10,1:3:5\n'),
            ('m1.gz', f'2,1:2:3\n-5,{1+(1<<63)}:2,10:f,ffffffffffff\n4,1:7:d,5,2\n'),
            ('m2.gz', ''),  # empty bundle still records imported with reports=0
            ('m3.gz', f'4,1:7:2,5,d\n-5,{1+(1<<63)}:2,10:f,ffffffffffff\n7,1:3,3:5\n'),
            ('m4.gz', '0,1::\n9,1:2:3\n'),
        ]
        outputs = {}
        for threads in (1, 4):
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                inv = finish.ImportInventory(work, self.job['manifest'])
                inv.close()
                db = sqlite3.connect(work / 'imports.sqlite3')
                with db:
                    for name, text in bundle_texts:
                        (work / name).write_bytes(gzip.compress(text.encode('ascii'), mtime=0))
                        db.execute('INSERT INTO bundles(path) VALUES (?)', (name,))
                db.close()
                store = msieve.ExactRelationStore(work, self.job['manifest'])
                try:
                    with patch.object(msieve, 'INGEST_BATCH_SIZE', 3), \
                         patch.object(msieve, 'COMMIT_BUNDLE_BATCH', 2), \
                         patch.object(msieve, 'COMMIT_ROW_LIMIT', 5):
                        counts = store.update(threads=threads)
                    self.assertEqual(counts, dict(raw_reports=11, distinct_relations=7, duplicate_relations=4))
                    self.assertEqual(store.db.execute('SELECT COUNT(*) FROM imported').fetchone()[0], 5)
                    pending = [r[0] for r in store.db.execute('SELECT line FROM pending_export ORDER BY seq')]
                    self.assertEqual(len(pending), 7)
                    out = work / 'job.dat'
                    store.publish(out, 8051, incremental=True)
                    self.assertEqual(store.db.execute('SELECT COUNT(*) FROM pending_export').fetchone()[0], 0)
                    outputs[threads] = (pending, out.read_bytes())
                finally:
                    store.close()
        self.assertEqual(outputs[1], outputs[4])

    def test_multi_bundle_malformed_mid_batch_rolls_back_and_recovers(self):
        for threads in (1, 3):
            with self.subTest(threads=threads), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                inv = finish.ImportInventory(work, self.job['manifest'])
                inv.close()
                db = sqlite3.connect(work / 'imports.sqlite3')
                bundles = [
                    ('ok0.gz', '1,1:2:3\n2,1:3:5\n'),
                    ('ok1.gz', '3,1:5:7\n4,1:7:b\n'),
                    ('bad2.gz', '5,1:2:3\n6,0:2:3\n'),
                    ('ok3.gz', '7,1:3:5\n'),
                ]
                with db:
                    for name, text in bundles:
                        (work / name).write_bytes(gzip.compress(text.encode('ascii'), mtime=0))
                        db.execute('INSERT INTO bundles(path) VALUES (?)', (name,))
                db.close()
                store = msieve.ExactRelationStore(work, self.job['manifest'])
                try:
                    with patch.object(msieve, 'INGEST_BATCH_SIZE', 2), \
                         patch.object(msieve, 'COMMIT_BUNDLE_BATCH', 4), \
                         self.assertRaises(ValueError):
                        store.update(threads=threads)
                    # Entire uncommitted multi-bundle transaction rolled back cleanly.
                    self.assertEqual(store.db.execute('SELECT COUNT(*) FROM relations').fetchone()[0], 0)
                    self.assertEqual(store.db.execute('SELECT COUNT(*) FROM pending_export').fetchone()[0], 0)
                    self.assertEqual(store.db.execute('SELECT COUNT(*) FROM imported').fetchone()[0], 0)
                    # Repair the malformed bundle and verify full recovery.
                    (work / 'bad2.gz').write_bytes(gzip.compress(b'5,1:2:3\n6,1:2:3\n', mtime=0))
                    counts = store.update(threads=threads)
                    self.assertEqual(counts, dict(raw_reports=7, distinct_relations=7, duplicate_relations=0))
                    self.assertEqual(store.db.execute('SELECT COUNT(*) FROM imported').fetchone()[0], 4)
                    self.assertEqual(store.db.execute('SELECT COUNT(*) FROM pending_export').fetchone()[0], 7)
                finally:
                    store.close()

    def test_checked_relation_canonical_and_fallback_boundaries(self):
        # Canonical fast-path boundaries: min/max a, b, and hex primes in [2, 2^48).
        max_a = (1 << 63) - 1
        max_b = (1 << 64) - 1
        for raw in (
            b'0,1::\n',
            f'-{max_a},{max_b}:2,2,f,10,1fffffffffff,ffffffffffff:3\n'.encode(),
            f'{max_a},1:2:10\n'.encode(),
            b'5,2:2,3,5,7,b,d:10,11,ff,100\n',
        ):
            with self.subTest(canonical=raw):
                a, b_bytes, line = msieve.checked_relation(raw)
                self.assertEqual(line.encode('ascii'), raw)
                self.assertEqual(len(b_bytes), 8)
                self.assertEqual(a, int(raw.split(b',', 1)[0]))
        # Non-canonical valid inputs normalize cleanly via fallback.
        for raw, expected in (
            (b'-0,1:2:3\n', '0,1:2:3\n'),
            (b'01,1:02:000f\n', '1,1:2:f\n'),
            (b'-05,1:10,f:b,a\n', '-5,1:f,10:a,b\n'),
        ):
            with self.subTest(normalize=raw):
                _, _, line = msieve.checked_relation(raw)
                self.assertEqual(line, expected)
        # Invalid inputs are rejected identically.
        for bad in (
            f'{1 << 63},1:2:3\n'.encode(),
            f'-{1 << 63},1:2:3\n'.encode(),
            f'1,{1 << 64}:2:3\n'.encode(),
            b'1,01:2:3\n',
            b'1,0:2:3\n',
            b'1,1:0:2\n',
            b'1,1:1:2\n',
            b'1,1:1000000000000:2\n',
            b'1,1:A:2\n',
            b'1,1:2,,3:5\n',
            b'1,1:,2:5\n',
            b'1,1:2,:5\n',
            b'1,1:2:3\r\n',
            b'1,1:2:3',
            b'\n',
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                msieve.checked_relation(bad)

    def test_prepare_timings_and_skip_unchanged_relations_list_with_corruption_rebuild(self):
        rels = self.work / 'p_rels'
        rels.mkdir()
        work = self.work / 'p_work'
        work.mkdir()
        poly = self.work / 'p.poly'
        poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
        manifest = ('GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
                    'coefficients=-5,3,-1,5, '
                    '100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v1\n')
        (rels / 'manifest.txt').write_text(manifest)
        job = read_job(rels, poly)
        valid = ('# GNFS-GPU tile 0 q=0 root=0 a0=1 b0=0 a1=0 b1=1 '
                 'lo=-32 j0=1 w=64 h=16\n'
                 '2,1:3,3:25\n3,1:7:2,5,d\n'
                 '# Total 2 reports [0s/r, 2r/sq]\n')
        (rels / 'tile-0.rels').write_text(valid)

        t1 = {}
        self.assertEqual(prepare(rels, work, job, threads=1, timings=t1), (2, 1))
        self.assertGreaterEqual(t1['shard_scan_seconds'], 0.0)
        self.assertGreaterEqual(t1['import_seconds'], 0.0)
        self.assertGreaterEqual(t1['prepare_seconds'], 0.0)
        self.assertEqual(t1['pending_shards'], 1)
        self.assertTrue(t1['relations_list_rewritten'])
        self.assertEqual(t1['scan_mode'], 'full')

        rel_list = work / 'relations.list'
        expected_bytes = rel_list.read_bytes()

        # No new shards and intact relations.list -> skip rewriting relations.list.
        t2 = {}
        with patch.object(finish.ImportInventory, 'write_relations_list',
                          side_effect=AssertionError('should not rewrite unchanged relations.list')):
            self.assertEqual(prepare(rels, work, job, threads=1, timings=t2), (2, 1))
        self.assertEqual(t2['pending_shards'], 0)
        self.assertFalse(t2['relations_list_rewritten'])
        self.assertGreaterEqual(t2['shard_scan_seconds'], 0.0)
        self.assertGreaterEqual(t2['import_seconds'], 0.0)

        # Corruptions (same-size flip, truncation, deletion) force clean rebuild.
        flipped = bytearray(expected_bytes)
        flipped[6] ^= 0x01
        for mode, action in (
            ('flipped', lambda: rel_list.write_bytes(bytes(flipped))),
            ('truncated', lambda: rel_list.write_bytes(expected_bytes[:-3])),
            ('deleted', lambda: rel_list.unlink()),
        ):
            with self.subTest(mode=mode):
                action()
                tc = {}
                self.assertEqual(prepare(rels, work, job, threads=1, timings=tc), (2, 1))
                self.assertEqual(tc['pending_shards'], 0)
                self.assertTrue(tc['relations_list_rewritten'])
                self.assertEqual(rel_list.read_bytes(), expected_bytes)
                inv = finish.read_inventory(work)
                self.assertEqual(len(inv['sources']), 1)
                self.assertEqual(len(inv['bundles']), 1)

    def test_prepare_incremental_scan_and_fallback_preserves_all_relations(self):
        rels = self.work / 'inc_rels'
        rels.mkdir()
        work = self.work / 'inc_work'
        work.mkdir()
        poly = self.work / 'inc.poly'
        poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
        manifest = ('GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
                    'coefficients=-5,3,-1,5, '
                    '100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v1\n')
        (rels / 'manifest.txt').write_text(manifest)
        job = read_job(rels, poly)
        valid = ('# GNFS-GPU tile 0 q=0 root=0 a0=1 b0=0 a1=0 b1=1 '
                 'lo=-32 j0=1 w=64 h=16\n'
                 '2,1:3,3:25\n3,1:7:2,5,d\n'
                 '# Total 2 reports [0s/r, 2r/sq]\n')
        for idx in range(5):
            (rels / f'tile-{idx}.rels').write_text(valid.replace('tile 0 ', f'tile {idx} '))
        self.assertEqual(prepare(rels, work, job, threads=1), (10, 1))

        # Add contiguous tiles 5..7 and verify incremental scan skips full os.scandir.
        for idx in range(5, 8):
            (rels / f'tile-{idx}.rels').write_text(valid.replace('tile 0 ', f'tile {idx} '))
        t_inc = {}
        with patch('tools.finish._scan_shards_into_temp',
                   side_effect=AssertionError('unexpected full scan during incremental round')):
            self.assertEqual(prepare(rels, work, job, threads=1,
                                     min_tile_index=5, max_tile_index=8, timings=t_inc), (16, 1))
        self.assertEqual(t_inc['scan_mode'], 'incremental')
        self.assertEqual(t_inc['pending_shards'], 3)
        self.assertTrue(t_inc['relations_list_rewritten'])

        # Zero-padded shard name triggers automatic fallback to full scan without losing relations.
        (rels / 'tile-000008.rels').write_text(valid.replace('tile 0 ', 'tile 8 '))
        t_fb = {}
        self.assertEqual(prepare(rels, work, job, threads=1,
                                 min_tile_index=8, max_tile_index=10, timings=t_fb), (18, 1))
        self.assertEqual(t_fb['scan_mode'], 'full')
        self.assertEqual(t_fb['pending_shards'], 1)
        inv = finish.read_inventory(work)
        self.assertEqual(len(inv['sources']), 9)
        self.assertIn('tile-000008.rels', inv['sources'])

    def test_estimate_round_tiles_early_round_guard(self):
        # Early unstable sample (no delta observed) is capped by early_max_scale.
        self.assertEqual(
            finish.estimate_round_tiles(10000, 10**9, distinct_total=1, tiles_total=10,
                                        early_max_scale=4),
            40000,
        )
        # Without early_max_scale, full max_scale applies.
        self.assertEqual(
            finish.estimate_round_tiles(10000, 10**9, distinct_total=1, tiles_total=10),
            1000000,
        )
        # Once incremental delta yield is observed, early_max_scale does not cap scaling.
        # yield = 10 / 10 = 1.0 rel/tile -> ceil(50000 * 1.15 / 1.0) = 57500 > 40000.
        self.assertEqual(
            finish.estimate_round_tiles(10000, 50000, distinct_delta=10, tiles_delta=10,
                                        distinct_total=11, tiles_total=20, early_max_scale=4),
            57500,
        )

    def test_fb_log_parsing_and_collector_stderr_tee(self):
        hit_line = ('[2026-12-24 10:00:00.000+09:00] factor base: rational=42 algebraic=45 '
                    'fb_cache=hit fb_setup_seconds=0.0125 seconds=0.025 fb_hash0=ab fb_hash1=cd\n')
        self.assertEqual(finish.parse_fb_log_line(hit_line),
                         {'fb_cache': 'hit', 'fb_setup_seconds': 0.0125})
        miss_line = 'factor base: rational=10 algebraic=12 fb_cache=miss fb_setup_seconds=1.5 seconds=1.6\n'
        self.assertEqual(finish.parse_fb_log_line(miss_line),
                         {'fb_cache': 'miss', 'fb_setup_seconds': 1.5})
        legacy_line = 'factor base: rational=10 algebraic=12 seconds=0.42 fb_hash0=1 fb_hash1=2\n'
        self.assertEqual(finish.parse_fb_log_line(legacy_line),
                         {'fb_cache': 'disabled', 'fb_setup_seconds': 0.42})
        self.assertIsNone(finish.parse_fb_log_line('unrelated progress line\n'))

        # Verify collect() forwards stderr verbatim and returns parsed FB stats.
        rels = self.work / 'c_rels'
        rels.mkdir()
        poly = self.work / 'c.poly'
        poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
        manifest = ('GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
                    'coefficients=-5,3,-1,5, '
                    '100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v1\n')
        (rels / 'manifest.txt').write_text(manifest)
        job = read_job(rels, poly)
        args = argparse.Namespace(gpu_binary='backend', poly_file=poly, relation_dir=rels)
        fake_proc = unittest.mock.Mock(pid=99)
        fake_proc.stderr = io.StringIO('progress line\n' + hit_line)
        fake_proc.wait.return_value = 0
        fake_proc.poll.return_value = 0
        captured_err = io.StringIO()
        with patch('tools.finish.subprocess.Popen', return_value=fake_proc), \
             patch('sys.stderr', captured_err):
            info = finish.collect(args, job, 1)
        self.assertEqual(info, {'fb_cache': 'hit', 'fb_setup_seconds': 0.0125})
        self.assertIn(hit_line, captured_err.getvalue())

    def test_finish_main_cold_warm_restart_modes_and_phase_timings(self):
        rels = self.work / 'm_rels'
        rels.mkdir()
        work_cold = self.work / 'm_work_cold'
        work_warm = self.work / 'm_work_warm'
        poly = self.work / 'm.poly'
        poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
        manifest = ('GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
                    'coefficients=-5,3,-1,5, '
                    '100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v1\n')
        (rels / 'manifest.txt').write_text(manifest)
        valid = ('# GNFS-GPU tile 0 q=0 root=0 a0=1 b0=0 a1=0 b1=1 '
                 'lo=-32 j0=1 w=64 h=16\n'
                 '2,1:3,3:25\n3,1:7:2,5,d\n'
                 '# Total 2 reports [0s/r, 2r/sq]\n')
        (rels / 'tile-0.rels').write_text(valid)
        executable = self.work / 'msieve.exe'
        executable.write_bytes(b'fixture')

        collect_targets = []
        def fake_collect(args, job, target, relation_count=0):
            collect_targets.append((target, relation_count))
            (rels / 'tile-1.rels').write_text(valid.replace('tile 0 ', 'tile 1 '))
            return {'fb_cache': 'hit', 'fb_setup_seconds': 0.02}

        calls = {'n': 0}
        def fake_post(work, job, exe, threads, lock):
            calls['n'] += 1
            path = work / 'filtering.json'
            if calls['n'] == 1:
                # Request huge additional relations so early-round guard (4x) is exercised.
                summary = {
                    'backend': 'msieve',
                    'needs_more_rounds': 1,
                    'distinct_relations': 2,
                    'requested_additional': 10**9,
                    'dedup_seconds': 0.10,
                    'phases': {'filter': [{'seconds': 0.25}]},
                    'product_verified': False,
                }
                path.write_text(json.dumps(summary))
                return (None, True)
            summary = {
                'backend': 'msieve',
                'needs_more_rounds': 1,
                'distinct_relations': 4,
                'dedup_seconds': 0.18,
                'phases': {
                    'filter': [{'seconds': 0.25}, {'seconds': 0.30}],
                    'la': [{'seconds': 0.40}],
                    'sqrt': [{'seconds': 0.15}],
                },
                'product_verified': True,
            }
            path.write_text(json.dumps(summary))
            return ([47, 229], False)

        # Cold run -> warm in-process retry with incremental scan & early-round guard.
        opts_cold = ['--poly-file', str(poly), '--relation-dir', str(rels),
                     '--work-dir', str(work_cold), '--gpu-binary', 'backend',
                     '--threads', '1', '--tiles-per-round', '10']
        with patch('tools.finish.relation_target', return_value=1), \
             patch('tools.finish.collect', side_effect=fake_collect), \
             patch('tools.msieve.postprocess', side_effect=fake_post):
            rc = finish.main(opts_cold, msieve_executable=executable, auto_tiles=True,
                             fb_stats={'fb_cache': 'miss', 'fb_setup_seconds': 0.50})
        self.assertEqual(rc, 0)
        # next_tile=1 + early_max_scale(4)*default(10) = 41.
        self.assertEqual(collect_targets, [(41, 0)])
        metrics = json.loads((work_cold / 'filtering.json').read_text())
        self.assertEqual(metrics['run_mode'], 'cold')
        self.assertEqual(metrics['fb_cache'], {'hits': 1, 'misses': 1, 'corrupt': 0, 'last': 'hit'})
        pt = metrics['phase_timings']
        self.assertAlmostEqual(pt['fb_setup_seconds'], 0.52, places=6)
        self.assertAlmostEqual(pt['dedup_seconds'], 0.18, places=6)
        self.assertAlmostEqual(pt['filter_seconds'], 0.55, places=6)
        self.assertAlmostEqual(pt['la_seconds'], 0.40, places=6)
        self.assertAlmostEqual(pt['sqrt_seconds'], 0.15, places=6)
        self.assertGreaterEqual(pt['shard_scan_seconds'], 0.0)
        self.assertGreaterEqual(pt['import_seconds'], 0.0)
        self.assertEqual(len(metrics['round_timings']), 2)
        self.assertEqual(metrics['round_timings'][0]['mode'], 'cold')
        self.assertEqual(metrics['round_timings'][0]['scan_mode'], 'full')
        self.assertEqual(metrics['round_timings'][1]['mode'], 'warm')
        self.assertEqual(metrics['round_timings'][1]['scan_mode'], 'incremental')
        self.assertEqual(metrics['round_timings'][1]['pending_shards'], 1)

        # Restart on existing work_dir: mode='restart', skips relations.list rewrite, no duplicate/lost shards.
        def fake_post_restart(work, job, exe, threads, lock):
            path = work / 'filtering.json'
            prev = json.loads(path.read_text())
            prev['product_verified'] = True
            path.write_text(json.dumps(prev))
            return ([47, 229], False)
        with patch('tools.finish.relation_target', return_value=1), \
             patch('tools.msieve.postprocess', side_effect=fake_post_restart):
            rc = finish.main(opts_cold, msieve_executable=executable, auto_tiles=True)
        self.assertEqual(rc, 0)
        metrics_r = json.loads((work_cold / 'filtering.json').read_text())
        self.assertEqual(metrics_r['run_mode'], 'restart')
        self.assertEqual(len(metrics_r['round_timings']), 3)
        self.assertEqual(metrics_r['round_timings'][2]['mode'], 'restart')
        self.assertEqual(metrics_r['round_timings'][2]['pending_shards'], 0)
        self.assertFalse(metrics_r['round_timings'][2]['relations_list_rewritten'])
        inv = finish.read_inventory(work_cold)
        self.assertEqual(sorted(inv['sources'].keys()), ['tile-0.rels', 'tile-1.rels'])
        self.assertEqual(sum(r['count'] for r in inv['sources'].values()), 4)

        # Warm run on fresh work_dir with warm FB cache hit.
        opts_warm = ['--poly-file', str(poly), '--relation-dir', str(rels),
                     '--work-dir', str(work_warm), '--gpu-binary', 'backend', '--threads', '1']
        def fake_post_warm(work, job, exe, threads, lock):
            (work / 'filtering.json').write_text(json.dumps({
                'backend': 'msieve', 'dedup_seconds': 0.05,
                'phases': {'filter': [{'seconds': 0.1}], 'la': [{'seconds': 0.2}], 'sqrt': [{'seconds': 0.05}]},
                'product_verified': True,
            }))
            return ([47, 229], False)
        with patch('tools.finish.relation_target', return_value=1), \
             patch('tools.msieve.postprocess', side_effect=fake_post_warm):
            rc = finish.main(opts_warm, msieve_executable=executable, auto_tiles=True,
                             fb_stats={'fb_cache': 'hit', 'fb_setup_seconds': 0.01})
        self.assertEqual(rc, 0)
        metrics_w = json.loads((work_warm / 'filtering.json').read_text())
        self.assertEqual(metrics_w['run_mode'], 'warm')
        self.assertEqual(metrics_w['fb_cache']['hits'], 1)
        self.assertEqual(metrics_w['fb_cache']['misses'], 0)


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.rels = self.root / 'rels'
        self.rels.mkdir()
        self.work = self.root / 'work'
        self.work.mkdir()
        self.poly = self.root / 'job.poly'
        self.poly.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
        self.manifest_v2 = (
            'GNFS029 10763 degree=3 m=5388 Y0=-13 Y1=2 skew_log2=0 '
            'coefficients=-5,3,-1,5, '
            '100 300 2 64 16 4096 0 0 0 1 16 0 0 1000 4 100 0 raw-v2\n'
        )
        (self.rels / 'manifest.txt').write_text(self.manifest_v2)

    def test_parse_msieve_filter_log_real_r1136_insufficient_and_sufficient(self):
        insufficient_log = (
            '[2026-12-25 10:47:30.986+09:00] Msieve v. 1.54 (SVN 1136)\n'
            '[2026-12-25 10:47:30.986+09:00] added 32770 free relations\n'
            '[2026-12-25 10:47:30.986+09:00] found 0 duplicates and 4386870 unique relations\n'
            '[2026-12-25 10:47:30.986+09:00] keeping 5282332 ideals with weight <= 200, target excess is 25199\n'
            '[2026-12-25 10:47:30.986+09:00] commencing in-memory singleton removal\n'
            '[2026-12-25 10:47:30.986+09:00] begin with 4386870 relations and 5282332 unique ideals\n'
            '[2026-12-25 10:47:30.986+09:00] reduce to 789602 relations and 884653 ideals in 39 passes\n'
            '[2026-12-25 10:47:30.986+09:00] max relations containing the same ideal: 62\n'
            '[2026-12-25 10:47:30.986+09:00] filtering wants 1000000 more relations\n'
        )
        parsed = feedback.parse_msieve_filter_log(insufficient_log)
        self.assertEqual(parsed['free_relations'], 32770)
        self.assertEqual(parsed['msieve_duplicates'], 0)
        self.assertEqual(parsed['unique_relations_including_free'], 4386870)
        self.assertEqual(parsed['target_excess'], 25199)
        self.assertEqual(parsed['singletons'], 4386870 - 789602)
        self.assertEqual(parsed['purge_relations'], 789602)
        self.assertEqual(parsed['purge_ideals'], 884653)
        self.assertEqual(parsed['purge_excess'], 789602 - 884653)
        self.assertEqual(parsed['recommended_more'], 1000000)
        self.assertTrue(parsed['needs_more_relations'])

        # msieve.parse_output exposes the parsed filter snapshot fields cleanly.
        _, msieve_parsed = msieve.parse_output(insufficient_log)
        self.assertEqual(msieve_parsed['requested_additional'], 1000000)
        self.assertEqual(msieve_parsed['recommended_more'], 1000000)
        self.assertEqual(msieve_parsed['singletons'], 4386870 - 789602)
        self.assertEqual(msieve_parsed['purge_relations'], 789602)
        self.assertEqual(msieve_parsed['purge_ideals'], 884653)
        self.assertEqual(msieve_parsed['purge_excess'], -95051)
        self.assertTrue(msieve_parsed['needs_more_relations'])

        sufficient_log = (
            '[2026-12-25 10:52:38.803+09:00] added 33044 free relations\n'
            '[2026-12-25 10:52:38.803+09:00] found 0 duplicates and 5809399 unique relations\n'
            '[2026-12-25 10:52:38.803+09:00] keeping 5911978 ideals with weight <= 200, target excess is 35418\n'
            '[2026-12-25 10:52:38.804+09:00] begin with 5809399 relations and 5911978 unique ideals\n'
            '[2026-12-25 10:52:38.804+09:00] reduce to 2728815 relations and 2350385 ideals in 16 passes\n'
            '[2026-12-25 10:52:38.804+09:00] removing 755618 relations and 586945 ideals in 168673 cliques\n'
            '[2026-12-25 10:52:39.618+09:00] begin with 1973197 relations and 2350385 unique ideals\n'
            '[2026-12-25 10:52:39.618+09:00] reduce to 1810876 relations and 1588206 ideals in 11 passes\n'
            '[2026-12-25 10:52:39.618+09:00] removing 590926 relations and 422253 ideals in 168673 cliques\n'
            '[2026-12-25 10:52:40.030+09:00] begin with 1219950 relations and 1588206 unique ideals\n'
            '[2026-12-25 10:52:40.030+09:00] reduce to 1079700 relations and 1011754 ideals in 9 passes\n'
            '[2026-12-25 10:52:40.030+09:00] removing 144282 relations and 117421 ideals in 26861 cliques\n'
            '[2026-12-25 10:52:48.127+09:00] begin with 935418 relations and 1011754 unique ideals\n'
            '[2026-12-25 10:52:48.127+09:00] reduce to 921753 relations and 880361 ideals in 7 passes\n'
            '[2026-12-25 10:52:48.127+09:00] found 238475 cycles, need 234529\n'
            '[2026-12-25 10:52:48.127+09:00] weight of 234529 cycles is about 21590259 (92.06/cycle)\n'
            '[2026-12-25 10:53:35.799+09:00] matrix is 234256 x 234481 (83.9 MB) with weight 22662691 (96.65/col)\n'
        )
        ok = feedback.parse_msieve_filter_log(sufficient_log)
        self.assertEqual(ok['free_relations'], 33044)
        self.assertEqual(ok['singletons'], (5809399 - 2728815) + (1973197 - 1810876) +
                         (1219950 - 1079700) + (935418 - 921753))
        self.assertEqual(ok['cliques'], 168673 + 168673 + 26861)
        self.assertEqual(ok['purge_relations'], 921753)
        self.assertEqual(ok['purge_ideals'], 880361)
        self.assertEqual(ok['purge_excess'], 41392)
        self.assertEqual(ok['cycles_found'], 238475)
        self.assertEqual(ok['cycles_needed'], 234529)
        self.assertEqual(ok['estimated_matrix_nnz'], 21590259)
        self.assertEqual((ok['matrix_rows'], ok['matrix_cols'], ok['matrix_nnz']),
                         (234256, 234481, 22662691))
        self.assertFalse(ok['needs_more_relations'])

        # Alternative log phrasings are also handled cleanly.
        alt = feedback.parse_msieve_filter_log(
            'after singleton removal: 120000 relations, 145000 ideals\n'
            'need at least 250000 more relations\n'
        )
        self.assertEqual(alt['purge_relations'], 120000)
        self.assertEqual(alt['purge_ideals'], 145000)
        self.assertEqual(alt['purge_excess'], -25000)
        self.assertEqual(alt['recommended_more'], 250000)
        self.assertTrue(alt['needs_more_relations'])

    def test_compute_next_collection_plan_dup_rates_slope_clamping_and_no_drop_invariant(self):
        # Safety invariant: dropping verified relations is strictly prohibited.
        with self.assertRaisesRegex(ValueError, 'drop_relations_allowed'):
            feedback.FeedbackPolicy(drop_relations_allowed=True)
        with self.assertRaisesRegex(ValueError, 'drop_relations_allowed'):
            feedback.CollectionPlan(
                round_index=1, policy_mode='adaptive', additional_raw_relations=100,
                next_raw_target=200, estimated_additional_distinct=100,
                effective_duplicate_rate=0.0, effective_unique_yield=1.0,
                strategy='test', drop_relations_allowed=True,
            )

        policy = feedback.FeedbackPolicy(mode='adaptive', safety_margin=1.12)
        # Rising duplicate rates (0%, 28%, 45%) inflate required raw relations accordingly.
        for dup_rate in (0.0, 0.28, 0.45):
            raw = 2_000_000
            dups = int(raw * dup_rate)
            distinct = raw - dups
            snap = feedback.FilteringSnapshot(
                round_index=1, backend='msieve', dedup_mode='exact',
                raw_reports=raw, distinct_relations=distinct, duplicate_relations=dups,
                msieve_recommended_more=500_000, purge_excess=-100_000,
                tiles_collected=1000, needs_more=True,
            )
            plan = feedback.compute_next_collection_plan(
                [snap], current_raw_target=raw, min_batch_relations=10_000,
                max_overshoot_ratio=1.5, policy=policy,
            )
            expected_raw = math.ceil((500_000 * 1.12) / (1.0 - dup_rate))
            self.assertFalse(plan.drop_relations_allowed)
            self.assertAlmostEqual(plan.effective_duplicate_rate, dup_rate, places=6)
            self.assertEqual(plan.additional_raw_relations, expected_raw)
            self.assertEqual(plan.strategy, 'msieve_recommended_more')

        # Extreme duplicate rate (95%) is floored at unique_yield = 0.15 and clamped by overshoot.
        extreme = feedback.FilteringSnapshot(
            round_index=1, backend='msieve', dedup_mode='exact',
            raw_reports=1_000_000, distinct_relations=50_000, duplicate_relations=950_000,
            msieve_recommended_more=400_000, tiles_collected=500, needs_more=True,
        )
        clamped = feedback.compute_next_collection_plan(
            [extreme], current_raw_target=1_000_000, min_batch_relations=10_000,
            max_overshoot_ratio=1.5, policy=policy,
        )
        self.assertAlmostEqual(clamped.effective_unique_yield, 0.15, places=6)
        self.assertTrue(clamped.clamped_max)
        self.assertEqual(clamped.additional_raw_relations, 1_500_000)
        self.assertFalse(clamped.drop_relations_allowed)

        # Two consecutive snapshots with rising dup rate and improving purge excess use
        # marginal dup rate + linear excess slope to avoid Msieve's 1M overshoot.
        r1 = feedback.FilteringSnapshot(
            round_index=1, backend='msieve', dedup_mode='exact',
            raw_reports=1_000_000, distinct_relations=900_000, duplicate_relations=100_000,
            purge_relations=300_000, purge_ideals=420_000, purge_excess=-120_000,
            msieve_recommended_more=1_000_000, tiles_collected=1000, needs_more=True,
        )
        # Round 2 adds 500k raw -> 300k distinct (marginal dup rate = 40% vs cumulative 20%),
        # excess improves from -120k to -40k (+80k over 300k distinct -> slope = 4/15).
        r2 = feedback.FilteringSnapshot(
            round_index=2, backend='msieve', dedup_mode='exact',
            raw_reports=1_500_000, distinct_relations=1_200_000, duplicate_relations=300_000,
            purge_relations=520_000, purge_ideals=560_000, purge_excess=-40_000,
            msieve_recommended_more=1_000_000, tiles_collected=1500, needs_more=True,
        )
        slope_plan = feedback.compute_next_collection_plan(
            [r1, r2], current_raw_target=1_500_000, min_batch_relations=10_000,
            max_overshoot_ratio=1.5, policy=policy,
        )
        self.assertEqual(slope_plan.strategy, 'excess_slope_extrapolation')
        self.assertAlmostEqual(slope_plan.effective_duplicate_rate, 0.40, places=6)
        self.assertAlmostEqual(slope_plan.excess_slope, 80_000 / 300_000, places=6)
        # gap = 40,000 / (80,000 / 300,000) = 150,000 distinct -> ceil(150,000 * 1.12 / 0.60).
        self.assertEqual(slope_plan.estimated_additional_distinct, 150_000)
        self.assertEqual(slope_plan.additional_raw_relations,
                         math.ceil((150_000 * 1.12) / (1.0 - 0.40)))
        self.assertFalse(slope_plan.clamped_min)
        self.assertFalse(slope_plan.clamped_max)
        self.assertFalse(slope_plan.drop_relations_allowed)

        # Min-batch floor clamping works cleanly.
        tiny = feedback.FilteringSnapshot(
            round_index=1, backend='msieve', dedup_mode='exact',
            raw_reports=100_000, distinct_relations=95_000, duplicate_relations=5_000,
            msieve_recommended_more=500, tiles_collected=100, needs_more=True,
        )
        min_plan = feedback.compute_next_collection_plan(
            [tiny], current_raw_target=100_000, min_batch_relations=20_000,
            max_overshoot_ratio=1.5, policy=policy,
        )
        self.assertTrue(min_plan.clamped_min)
        self.assertEqual(min_plan.additional_raw_relations, 20_000)

        # Sufficient snapshot requests 0 additional relations.
        done_snap = feedback.FilteringSnapshot(
            round_index=3, backend='msieve', dedup_mode='exact',
            raw_reports=1_780_000, distinct_relations=1_368_000, duplicate_relations=412_000,
            purge_excess=12_000, needs_more=False,
        )
        done_plan = feedback.compute_next_collection_plan([r1, r2, done_snap], 1_780_000, policy=policy)
        self.assertEqual(done_plan.additional_raw_relations, 0)
        self.assertEqual(done_plan.strategy, 'sufficient')

    def test_feedback_store_atomic_persistence_crash_recovery_and_resume(self):
        policy = feedback.FeedbackPolicy(mode='adaptive', safety_margin=1.12)
        store = feedback.FeedbackStore(self.work, manifest=self.manifest_v2.strip(), policy=policy)
        snap1 = feedback.FilteringSnapshot(
            round_index=1, backend='msieve', dedup_mode='exact',
            raw_reports=50_000, distinct_relations=40_000, duplicate_relations=10_000,
            free_relations=500, singletons=12_000, cliques=0,
            purge_relations=20_000, purge_ideals=28_000, purge_excess=-8_000,
            msieve_recommended_more=30_000, tiles_collected=50, needs_more=True,
        )
        with patch('tools.feedback.os.fsync', wraps=os.fsync) as fsync_mock:
            store.record_snapshot(snap1)
            plan1 = feedback.compute_next_collection_plan([snap1], 50_000, policy=policy)
            store.record_decision(plan1)
        self.assertGreaterEqual(fsync_mock.call_count, 2)
        saved_bytes = (self.work / 'filtering_feedback.json').read_bytes()

        # Simulate interrupted crash leaving a truncated temp file and failing rename.
        truncated = self.work / '.filtering_feedback.json.crash.tmp'
        truncated.write_text('{"schema_version": 1, "snapshots": [')
        snap2 = feedback.FilteringSnapshot(
            round_index=2, backend='msieve', dedup_mode='exact',
            raw_reports=90_000, distinct_relations=68_000, duplicate_relations=22_000,
            purge_excess=1_500, needs_more=False,
        )
        with patch('tools.feedback._atomic_replace', side_effect=OSError('simulated power loss')):
            with self.assertRaisesRegex(OSError, 'simulated power loss'):
                store.record_snapshot(snap2)
        self.assertEqual((self.work / 'filtering_feedback.json').read_bytes(), saved_bytes)

        # Fresh FeedbackStore recovers committed history cleanly, ignoring truncated tmp.
        reloaded = feedback.FeedbackStore(self.work, manifest=self.manifest_v2.strip())
        self.assertEqual(len(reloaded.snapshots), 1)
        self.assertEqual(len(reloaded.decisions), 1)
        self.assertEqual(reloaded.snapshots[0].to_dict(), snap1.to_dict())
        self.assertEqual(reloaded.decisions[0].to_dict(), plan1.to_dict())
        self.assertEqual(reloaded.next_round_index(), 2)

        # Manifest mismatch is rejected.
        with self.assertRaisesRegex(ValueError, 'different job'):
            feedback.FeedbackStore(self.work, manifest='different manifest raw-v2')

        # Corrupted ledger attempting drop_relations_allowed=True is rejected.
        bad_payload = json.loads(saved_bytes.decode('utf-8'))
        bad_payload['policy']['drop_relations_allowed'] = True
        (self.work / 'filtering_feedback.json').write_text(json.dumps(bad_payload))
        with self.assertRaisesRegex(ValueError, 'drop_relations_allowed'):
            feedback.FeedbackStore(self.work, manifest=self.manifest_v2.strip())

    def test_heuristic_legacy_vs_exact_shard_detection(self):
        # Explicit shard header dedup=geometric flags heuristic_legacy even with raw-v2 manifest.
        geom_dir = self.root / 'geom'
        geom_dir.mkdir()
        (geom_dir / 'tile-0.rels').write_text(
            '# GNFS-GPU tile 0 q=0 root=0 a0=1 b0=0 a1=0 b1=1 lo=-32 j0=1 w=64 h=16 dedup=exact\n'
            '2,1:3,3:25\n# Total 1 reports [0s/r, 1r/sq]\n'
        )
        self.assertEqual(
            feedback.detect_dedup_mode(manifest=self.manifest_v2, relation_dir=geom_dir),
            'exact',
        )
        (geom_dir / 'tile-1.rels').write_text(
            '# GNFS-GPU tile 1 q=1 root=0 a0=1 b0=0 a1=0 b1=1 lo=-32 j0=1 w=64 h=16 dedup=geometric\n'
            '3,1:7:2,5,d\n# Total 1 reports [0s/r, 1r/sq]\n'
        )
        self.assertEqual(
            feedback.detect_dedup_mode(manifest=self.manifest_v2, relation_dir=geom_dir),
            'heuristic_legacy',
        )

        # Without explicit dedup= shard header, manifest suffix distinguishes raw-v2 vs raw-v1.
        untagged = self.root / 'untagged'
        untagged.mkdir()
        (untagged / 'tile-0.rels').write_text(
            '# GNFS-GPU tile 0 q=0 root=0 a0=1 b0=0 a1=0 b1=1 lo=-32 j0=1 w=64 h=16\n'
            '2,1:3,3:25\n# Total 1 reports [0s/r, 1r/sq]\n'
        )
        self.assertEqual(
            feedback.detect_dedup_mode(manifest=self.manifest_v2, relation_dir=untagged),
            'exact',
        )
        self.assertEqual(
            feedback.detect_dedup_mode(
                manifest=self.manifest_v2.replace(' raw-v2', ' raw-v1'),
                relation_dir=untagged,
            ),
            'heuristic_legacy',
        )

    def test_adaptive_vs_legacy_ab_comparison_and_resume_consistency(self):
        # Simulate a realistic multi-round insufficient-relations scenario with rising
        # duplicate rate and improving purge excess, comparing --feedback-policy legacy
        # (and GNFS_FEEDBACK_POLICY=legacy) vs --feedback-policy adaptive, plus crash/resume.
        executable = self.root / 'msieve.exe'
        executable.write_bytes(b'fixture')

        def run_simulation(name, extra_cli=(), env_override=None, stop_after_first_filter=False):
            sim_rels = self.root / f'rels_{name}'
            sim_work = self.root / f'work_{name}'
            sim_rels.mkdir(exist_ok=True)
            sim_work.mkdir(exist_ok=True)
            (sim_rels / 'manifest.txt').write_text(self.manifest_v2)
            # Initial sample: 10 tiles, 1000 raw / 900 distinct (10% dup).
            state = {'tiles': 10}

            def metrics_for_tiles(tiles):
                # 100 raw reports per tile; marginal dup rate rises from 10% -> 30% -> 40%.
                raw = tiles * 100
                t1 = min(tiles, 10)
                t2 = max(0, min(tiles - 10, 30))
                t3 = max(0, tiles - 40)
                distinct = int(t1 * 90 + t2 * 70 + t3 * 60)
                dups = raw - distinct
                # Excess becomes >= 0 once distinct >= 3600 (tiles >= 50).
                # Linear slope: +0.5 excess per distinct relation above 900.
                purge_ideals = 5000
                purge_excess = int(-1350 + 0.5 * (distinct - 900))
                purge_relations = purge_ideals + purge_excess
                return raw, distinct, dups, purge_relations, purge_ideals, purge_excess

            filter_rounds = []

            def fake_prepare(*args, **kwargs):
                raw, *_ = metrics_for_tiles(state['tiles'])
                return raw, state['tiles'] + 1

            def fake_collect(args, job, target, relation_count=0):
                state['tiles'] = max(state['tiles'], target)
                return {'fb_cache': 'hit', 'fb_setup_seconds': 0.01}

            def fake_post(work, job, exe, threads, lock):
                raw, distinct, dups, p_rels, p_ideals, p_excess = metrics_for_tiles(state['tiles'])
                filter_rounds.append((state['tiles'], raw, distinct, p_excess))
                needs_more = p_excess < 0
                summary_path = work / 'filtering.json'
                prev = json.loads(summary_path.read_text()) if summary_path.exists() else {}
                prev_filters = list((prev.get('phases') or {}).get('filter') or [])
                prev_filters.append({'exit_code': 0, 'seconds': 0.2})
                summary = {
                    'backend': 'msieve',
                    'raw_reports': raw,
                    'distinct_relations': distinct,
                    'duplicate_relations': dups,
                    'free_relations': 50,
                    'singletons': max(0, distinct - max(0, p_rels)),
                    'cliques': 0 if needs_more else 120,
                    'purge_relations': p_rels,
                    'purge_ideals': p_ideals,
                    'purge_excess': p_excess,
                    'requested_additional': 2700 if needs_more else None,
                    'recommended_more': 2700 if needs_more else None,
                    'needs_more_relations': needs_more,
                    'needs_more_rounds': sum(1 for r in filter_rounds if r[3] < 0),
                    'phases': {'filter': prev_filters} if needs_more else {
                        'filter': prev_filters, 'la': [{'seconds': 0.1}], 'sqrt': [{'seconds': 0.05}],
                    },
                    'matrix': None if needs_more else {'rows': 400, 'cols': 464, 'nnz': 4800, 'excess': 64},
                    'matrix_rows': None if needs_more else 400,
                    'matrix_cols': None if needs_more else 464,
                    'matrix_nnz': None if needs_more else 4800,
                    'product_verified': not needs_more,
                }
                summary_path.write_text(json.dumps(summary))
                if needs_more:
                    return (None, True)
                return ([47, 229], False)

            base_opts = [
                '--poly-file', str(self.poly), '--relation-dir', str(sim_rels),
                '--work-dir', str(sim_work), '--threads', '1', '--tiles-per-round', '5',
                *extra_cli,
            ]
            if stop_after_first_filter:
                opts = base_opts + ['--filter-only']
            else:
                opts = base_opts + ['--gpu-binary', 'backend']

            env_ctx = patch.dict(os.environ, env_override, clear=False) if env_override else patch.dict(os.environ, {}, clear=False)
            with env_ctx, \
                 patch('tools.finish.relation_target', return_value=1), \
                 patch('tools.finish.prepare', side_effect=fake_prepare), \
                 patch('tools.finish.next_tile_index', side_effect=lambda _: state['tiles']), \
                 patch('tools.finish.tile_count', side_effect=lambda _: state['tiles']), \
                 patch('tools.finish.collect', side_effect=fake_collect), \
                 patch('tools.msieve.postprocess', side_effect=fake_post):
                rc = finish.main(opts, msieve_executable=executable, auto_tiles=True)
                if stop_after_first_filter:
                    self.assertEqual(rc, 1)
                    # Resume with GPU collection from the persisted feedback ledger!
                    rc = finish.main(base_opts + ['--gpu-binary', 'backend'],
                                     msieve_executable=executable, auto_tiles=True)
            self.assertEqual(rc, 0)
            return {
                'filter_rounds': filter_rounds,
                'final_tiles': state['tiles'],
                'filtering': json.loads((sim_work / 'filtering.json').read_text()),
                'feedback': json.loads((sim_work / 'filtering_feedback.json').read_text()),
                'factors': json.loads((sim_work / 'factors.json').read_text()),
            }

        legacy_res = run_simulation('legacy', env_override={'GNFS_FEEDBACK_POLICY': 'legacy'})
        adaptive_res = run_simulation('adaptive', extra_cli=['--feedback-policy', 'adaptive'])
        resumed_res = run_simulation('resumed', extra_cli=['--feedback-policy', 'adaptive'],
                                     stop_after_first_filter=True)

        # Identical verified factorization result across legacy, adaptive, and crash/resume.
        self.assertEqual(legacy_res['factors']['factors'], ['47', '229'])
        self.assertEqual(adaptive_res['factors']['factors'], ['47', '229'])
        self.assertEqual(resumed_res['factors']['factors'], ['47', '229'])

        # Adaptive finishes in strictly fewer filtering rounds than legacy fixed-step retries
        # (legacy: 10->15->20->25->30->35->40->45->50 = 9 filter rounds; adaptive: <= 3 rounds).
        self.assertGreaterEqual(len(legacy_res['filter_rounds']), 8)
        self.assertLessEqual(len(adaptive_res['filter_rounds']), 3)
        self.assertLess(len(adaptive_res['filter_rounds']), len(legacy_res['filter_rounds']))
        # Controlled collection volume (no runaway overshoot).
        self.assertLessEqual(adaptive_res['final_tiles'], 75)

        # Schema, dedup_mode, and no-drop invariants hold in both filtering.json and ledger.
        for res in (legacy_res, adaptive_res, resumed_res):
            fb = res['filtering']['feedback']
            self.assertEqual(fb['schema_version'], 1)
            self.assertFalse(fb['policy']['drop_relations_allowed'])
            self.assertEqual(fb['snapshots'], res['feedback']['snapshots'])
            self.assertEqual(fb['decisions'], res['feedback']['decisions'])
            self.assertTrue(all(s['dedup_mode'] == 'exact' for s in fb['snapshots']))
            self.assertTrue(all(not d['drop_relations_allowed'] for d in fb['decisions']))

        # Resume continues cleanly from persisted round 1 snapshot without losing history.
        self.assertGreaterEqual(len(resumed_res['feedback']['snapshots']), 2)
        self.assertEqual(
            [s['round_index'] for s in resumed_res['feedback']['snapshots']],
            list(range(1, len(resumed_res['feedback']['snapshots']) + 1)),
        )


if __name__ == '__main__':
    unittest.main()
