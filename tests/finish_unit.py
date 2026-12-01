"""Native import framing, optional certificate audit, and verified CADO factors."""
import argparse
from datetime import datetime
import gzip
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from tools.finish import (cado_command, checked_shard, prepare, prime32,
                          read_job, run_cado)
from tools.tune import relation_stats
from tools import gnfs as cli
from tools import finish
from tools import large_sieve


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
                        '--work-dir', str(self.work), '--prepare-only', '--threads', '1']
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

    def test_mismatched_polynomial(self):
        self.poly.write_text(self.poly.read_text().replace('c3: 5', 'c3: 7'))
        with self.assertRaisesRegex(ValueError, 'polynomial does not match'):
            read_job(self.rels, self.poly)

    def test_prime_boundaries(self):
        for n in (2, 3, 37, 4294967291, 4294967311, 34359865769, 18446744073709551557):
            self.assertTrue(prime32(n))
        for n in (0, 1, 9, 3215031751, 4294967295, 341550071728321, 3825123056546413051, 1 << 64):
            self.assertFalse(prime32(n))

    def cognition_job(self):
        job = dict(self.job, collector='cognition', lim0=100, lim1=100,
                   lp=1 << 39, lpb0=38, lpb1=39, mfb0=109, mfb1=120,
                   q_min=101, q_max=1001, qrange=100, I=12, width=4096, height=2048,
                   ncurves0=28, ncurves1=31, sieve_image='cado-nfs-cognition')
        job.pop('manifest')
        return job

    def test_cognition_manifest_and_side_specific_cado_bounds(self):
        job = self.cognition_job()
        manifest = self.rels / 'manifest.txt'
        manifest.write_text('GNFS030 ' + json.dumps(job))
        restored = read_job(self.rels, self.poly)
        self.assertEqual({k: v for k, v in restored.items() if k != 'manifest'}, job)
        args = argparse.Namespace(work_dir=self.work, image='cado-nfs-local', threads=2,
                                  gpu_binary=Path('backend'), filter_only=False)
        cmd = cado_command(args, restored, 201)
        for setting in ('tasks.lpb0=38', 'tasks.lpb1=39',
                        'tasks.sieve.mfb0=109', 'tasks.sieve.mfb1=120'):
            self.assertIn(setting, cmd)
        for changed in ([], dict(job, lpb0=64), dict(job, mfb1=121),
                        dict(job, height=1), dict(job, coefficients='wrong'),
                        dict(job, qrange=0), dict(job, lp=1 << 31)):
            manifest.write_text('GNFS030 ' + json.dumps(changed))
            with self.assertRaises(ValueError):
                read_job(self.rels, self.poly)

    def test_cognition_profile_uses_wide_bounds_and_supported_geometry(self):
        settings = {k: self.job[k] for k in ('B', 'lp', 'k', 'width', 'height', 'q', 'q_min', 'q_max')}
        metadata = dict(file='params.c270', values={'tasks.lpb0': 38, 'tasks.lpb1': 39,
                        'tasks.sieve.mfb0': 109, 'tasks.sieve.mfb1': 120})
        def profile(options=(), **overrides):
            return large_sieve.profile(10763, self.poly, dict(settings, **overrides),
                                       metadata, options, 100, 'cado-nfs-cognition')
        job = profile()
        self.assertEqual((job['lpb0'], job['lpb1'], job['mfb0'], job['mfb1']), (38, 39, 109, 120))
        self.assertEqual((job['width'], job['height'], job['I']), (4096, 2048, 12))
        with self.assertRaisesRegex(ValueError, 'width'):
            profile(['--width', '2048'], width=2048, height=1024)
        with self.assertRaisesRegex(ValueError, 'power of two'):
            profile(['--lp', '300'])
        fixed = profile(['--q', '503'], q=503)
        self.assertEqual((fixed['q_min'], fixed['q_max']), (503, 504))

    def test_uint64_certificate_import_and_side_bound(self):
        prime = 34359865769
        job = self.cognition_job()
        job['y0'] = prime - 4
        self.shard.write_text('# GNFS-GPU tile 0 q=101 root=0 source=cognition-glas\n'
                              f'2,1:{prime:x}:25\n# Total 1 reports [test]\n')
        out = io.BytesIO()
        self.assertEqual(checked_shard(self.shard, job, out, set())['count'], 1)
        self.assertIn(f'{prime:x}'.encode(), out.getvalue())
        job['lpb0'] = 31
        with self.assertRaisesRegex(ValueError, 'side-0 large-prime bound'):
            checked_shard(self.shard, job, io.BytesIO(), set())

    def test_cognition_cursor_recovers_published_shard_without_resieving(self):
        args = argparse.Namespace(work_dir=self.work, relation_dir=self.rels,
                                  native_options=[], threads=1)
        before = self.shard.read_bytes(), self.shard.stat().st_mtime_ns
        with patch('tools.large_sieve._run', side_effect=AssertionError('resieved committed tile')):
            large_sieve.collect(args, self.cognition_job(), 1)
        self.assertEqual(json.loads((self.work / 'sieve-cursor.json').read_text()),
                         dict(next_tile=1, reports=2))
        self.assertEqual((self.shard.read_bytes(), self.shard.stat().st_mtime_ns), before)

    def test_external_collector_bootstraps_before_any_shards_exist(self):
        self.shard.unlink()
        def collector(args, job, target, relation_count=0):
            self.assertEqual(finish.next_tile_index(self.work), 0)
            self.assertEqual(relation_count, 2)
            self.shard.write_text(self.valid)
        opts = ['--poly-file', str(self.poly), '--relation-dir', str(self.rels),
                '--work-dir', str(self.work), '--gpu-binary', 'backend', '--threads', '1',
                '--cado-backend', 'cpu']
        with patch('tools.finish.subprocess.check_output', return_value='image-id'), \
             patch('tools.finish.relation_target', return_value=2), \
             patch('tools.finish.run_cado', return_value=([101, 107], False)):
            self.assertEqual(finish.main(opts, collector=collector), 0)
        self.assertEqual(sum(r['count'] for r in finish.read_inventory(self.work)['sources'].values()), 2)

    def test_cognition_rejects_bad_certificate_before_publication(self):
        self.shard.unlink()
        args = argparse.Namespace(work_dir=self.work, relation_dir=self.rels,
                                  native_options=['--cpu'], threads=1)
        def bad_kernel(command, unused):
            output = Path(command[command.index('--output') + 1]).name
            (self.work / output).write_text('2,1:9:25\n')
        with patch('tools.large_sieve._run', side_effect=bad_kernel):
            with self.assertRaisesRegex(ValueError, 'nonprime factor'):
                large_sieve.collect(args, self.cognition_job(), 1)
        self.assertFalse(self.shard.exists())
        self.assertEqual(json.loads((self.work / 'sieve-cursor.json').read_text()),
                         dict(next_tile=0, reports=0))

    def test_large_inputs_route_to_cognition_unless_native_requested(self):
        n = str(10 ** 200 + 3)
        with patch('tools.gnfs.native_binary', return_value='backend'), \
             patch('tools.large_sieve.main', return_value=0) as collector, \
             patch('tools.gnfs.subprocess.run') as native:
            native.return_value.returncode = 0
            self.assertEqual(cli.main([n, '--sieve-only', '--relation-dir', str(self.rels)]), 0)
            self.assertEqual(collector.call_count, 1)
            native.assert_not_called()
            self.assertEqual(cli.main([n, '--sieve-backend', 'native', '--sieve-only',
                                       '--relation-dir', str(self.rels)]), 0)
            self.assertEqual(collector.call_count, 1)
            native.assert_called_once()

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


if __name__ == '__main__':
    unittest.main()
