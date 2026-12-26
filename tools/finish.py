#!/usr/bin/env python3
"""Finish verified raw shards with Msieve, or explicitly selected CADO."""
import argparse
import errno
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import gzip
import hashlib
import io
import json
import math
import multiprocessing
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import uuid

from .bench import peak_rss, process_rss_bytes
from .feedback import (
    FeedbackPolicy,
    FeedbackStore,
    build_snapshot_from_summary,
    compute_next_collection_plan,
    detect_dedup_mode,
)


FIELDS = ('B lp k width height power q q_min q_max q_tiles chars slack all '
          'rho curves ecm_b1 ecm_b2 lpb0 lpb1 mfb0 mfb1').split()
_FACTORS = r'(?:[0-9a-f]+(?:,[0-9a-f]+)*)?'
_RELATION_LINE = re.compile(r'-?\d+,[1-9]\d*:' + _FACTORS + ':' + _FACTORS)
TOTAL_PRIME_CACHE_BUDGET = 1_000_000
SHARD_BATCH_SIZE = 128
SCAN_INSERT_CHUNK = 4096
RECHECK_CHUNK_SIZE = 128
RELATIONS_LIST_CHUNK = 4096
INCREMENTAL_SCAN_MAX_SPAN = 65536
_FB_LOG_RE = re.compile(
    r'factor base:.*\bfb_cache=(\S+)\s+fb_setup_seconds=([0-9.eE+-]+)'
)
_FB_LOG_LEGACY_RE = re.compile(
    r'factor base:.*\bseconds=([0-9.eE+-]+)'
)
_STAGE_RSS_RE = re.compile(
    r'\bstage_rss\s+stage=(\S+)\s+current_rss_bytes=(\d+)\s+peak_rss_bytes=(\d+)'
)


def _measure_dir_bytes(path):
    """Lightweight recursive byte counter (matches tools/checkpoint.py:measure_dir_bytes)."""
    root = Path(path)
    if not root.exists():
        return 0
    if root.is_file():
        try:
            return root.stat().st_size
        except OSError:
            return 0
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            try:
                total += (Path(dirpath) / fn).stat().st_size
            except OSError:
                pass
    return total


def _measure_sqlite_bytes(work, basename):
    total = 0
    for suffix in ('', '-wal', '-shm'):
        p = Path(work) / (basename + suffix)
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return total


def _max_phase_peak_rss(phases, name):
    if not isinstance(phases, dict):
        return None
    peaks = [
        int(r['peak_rss_bytes'])
        for r in (phases.get(name) or [])
        if isinstance(r, dict) and isinstance(r.get('peak_rss_bytes'), int) and r['peak_rss_bytes'] > 0
    ]
    return max(peaks) if peaks else None


def parse_fb_log_line(line):
    match = _FB_LOG_RE.search(line)
    if match:
        try:
            return {'fb_cache': match.group(1), 'fb_setup_seconds': float(match.group(2))}
        except ValueError:
            return None
    match = _FB_LOG_LEGACY_RE.search(line)
    if match:
        try:
            return {'fb_cache': 'disabled', 'fb_setup_seconds': float(match.group(1))}
        except ValueError:
            return None
    return None


def _tee_collector_stderr(stream, stage_rss=None):
    fb_info = {}
    if stream is None or not hasattr(stream, '__iter__'):
        return fb_info
    for line in stream:
        if not isinstance(line, str):
            break
        sys.stderr.write(line)
        sys.stderr.flush()
        parsed = parse_fb_log_line(line)
        if parsed is not None:
            fb_info = parsed
        if stage_rss is not None:
            m_rss = _STAGE_RSS_RE.search(line)
            if m_rss:
                stage_name = m_rss.group(1)
                cur_b = int(m_rss.group(2))
                pk_b = int(m_rss.group(3))
                prev = stage_rss.get(stage_name) or {}
                stage_rss[stage_name] = {
                    'current_rss_bytes': cur_b,
                    'peak_rss_bytes': max(int(prev.get('peak_rss_bytes') or 0), pk_b),
                }
    return fb_info


def _sum_phase_seconds(phases, name):
    if not isinstance(phases, dict):
        return 0.0
    records = phases.get(name) or []
    return sum(float(r.get('seconds', 0.0) or 0.0) for r in records if isinstance(r, dict))


def log_message(message, *, file=None):
    """Timestamp human-readable logs; optionally persist the same console text."""
    stamp = datetime.now().astimezone().isoformat(sep=' ', timespec='milliseconds')
    lines = str(message).splitlines() or ['']
    text = ''.join(f'[{stamp}] {line}\n' for line in lines)
    if file is not None:
        file.write(text)
        file.flush()
    sys.stderr.write(text)
    sys.stderr.flush()


def _replace_file(source, target, timeout=5.0):
    """Keep atomic replacement; tolerate transient Windows sharing/access errors."""
    deadline, delay = time.monotonic() + timeout, 0.01
    waiting = False
    while True:
        try:
            source.replace(target)
            return
        except OSError as error:
            # A Windows reader without FILE_SHARE_DELETE can briefly prevent a
            # rename even after our writer has closed. Do not retry other I/O
            # errors (including ordinary Linux permission errors).
            if getattr(error, 'winerror', None) not in (5, 32, 33):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            if not waiting:
                log_message(f'waiting for Windows file access: {target} '
                      f'(error={error.winerror}, retry up to {timeout:g}s)')
                waiting = True
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.25)


def atomic_json(path, value):
    # Unique, same-directory temporary files keep replacement atomic and avoid
    # collisions with remnants of an interrupted update. Close before rename.
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as out:
            out.write(json.dumps(value, indent=2) + '\n')
        _replace_file(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            # A scanner may still hold an uncommitted temp after failure. Only
            # the last successfully replaced JSON is authoritative on resume.
            pass


def _pid_alive(pid):
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.WaitForSingleObject.restype = wintypes.DWORD
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            if ctypes.get_last_error() == 87:  # invalid PID
                return False
            raise OSError(ctypes.get_last_error(), f'cannot check process {pid}')
        try:
            status = kernel.WaitForSingleObject(handle, 0)
            if status not in (0, 258):
                raise OSError(f'cannot check process {pid}')
            return status == 258
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class FinishLock:
    """Kernel-held guard plus diagnostic/recovery state, not an existence lock.

    Never unlink the guard inode: otherwise two POSIX owners can lock different
    inodes. Child/container state prevents takeover of an orphaned writer after
    the controller is killed. Only the controller commits Python import bundles.
    """
    def __init__(self, work):
        self.path = work / 'finish.lock'
        self.guard = work / '.finish.guard'
        self.fd = None
        self.state = dict(version=1, pid=os.getpid(), pending_launch=False,
                          child_pid=None, container=None, remote_hosts=None)

    def _unlock(self):
        try:
            if os.name == 'nt':
                import msvcrt
                os.lseek(self.fd, 0, os.SEEK_SET)
                msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_UN)
        finally:
            os.close(self.fd)
            self.fd = None

    def acquire(self):
        self.fd = os.open(self.guard, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(self.fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            os.close(self.fd)
            self.fd = None
            if error.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise RuntimeError(f'another finish process holds {self.path}; '
                                   'wait for it to finish; do not delete the guard') from error
            raise
        try:
            if self.path.exists():
                text = self.path.read_text(encoding='utf-8').strip()
                if text.isdecimal():
                    pid = int(text)
                    state = 'running' if pid > 0 and _pid_alive(pid) else 'stale'
                    raise RuntimeError(f'{state} legacy finish.lock (PID {pid}): {self.path}; '
                                       'check for GPU processes/CADO containers before removing it')
                try:
                    previous = json.loads(text)
                except ValueError as error:
                    raise RuntimeError(f'unrecognized finish.lock: {self.path}; '
                                       'check existing writers before removing it') from error
                if (not isinstance(previous, dict) or previous.get('version') != 1 or
                        not {'pid', 'pending_launch', 'child_pid', 'container'} <= previous.keys()):
                    raise RuntimeError(f'unrecognized finish.lock: {self.path}')
                child = previous['child_pid']
                container = previous['container']
                if ((child is not None and (type(child) is not int or not 0 < child <= 0xffffffff)) or
                        (container is not None and (not isinstance(container, str) or
                                                   not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', container)))):
                    raise RuntimeError(f'unrecognized finish.lock: {self.path}')
                if previous.get('pending_launch'):
                    raise RuntimeError(f'finish was interrupted while launching a child: {self.path}; '
                                       'check GPU processes/containers before removing it')
                if previous.get('remote_hosts'):
                    raise RuntimeError(f'previous MPI ranks may still run on {previous["remote_hosts"]}; '
                                       f'check all remote writers before removing {self.path}')
                if child and _pid_alive(child):
                    raise RuntimeError(f'previous finish child PID {child} is still running; '
                                       f'cannot take over {self.path}')
                if container:
                    running = subprocess.check_output(
                        ['docker', 'ps', '--format', '{{.Names}}'], text=True, timeout=15)
                    if container in running.splitlines():
                        raise RuntimeError(f'previous CADO container {container} is still running; '
                                           f'cannot take over {self.path}')
                log_message(f'recovered interrupted finish: {self.path}')
            atomic_json(self.path, self.state)
        except BaseException:
            self._unlock()
            raise
        return self

    def popen(self, cmd, container=None, remote_hosts=None, **kwargs):
        if self.state.get('remote_hosts'):
            raise RuntimeError('previous MPI ranks have not been confirmed stopped; '
                               f'cannot launch another writer for {self.path}')
        self.state.update(pending_launch=True, container=container, remote_hosts=remote_hosts)
        atomic_json(self.path, self.state)
        proc = None
        try:
            proc = subprocess.Popen(cmd, **kwargs)
            self.state.update(pending_launch=False, child_pid=proc.pid)
            atomic_json(self.path, self.state)
            return proc
        except BaseException as error:
            if proc is not None:
                proc.terminate()
                proc.wait()
            elif isinstance(error, FileNotFoundError):
                self.state.update(pending_launch=False, container=None, remote_hosts=None)
                atomic_json(self.path, self.state)
            # Preserve pending/child/container state if publication failed.
            raise

    def child_done(self):
        if self.state['container']:
            running = subprocess.check_output(
                ['docker', 'ps', '--format', '{{.Names}}'], text=True, timeout=15)
            if self.state['container'] in running.splitlines():
                raise RuntimeError(f'CADO container {self.state["container"]} is still running')
        self.state.update(pending_launch=False, child_pid=None, container=None, remote_hosts=None)
        atomic_json(self.path, self.state)

    def release(self):
        try:
            if not any(self.state[k] for k in ('pending_launch', 'child_pid', 'container', 'remote_hosts')):
                try:
                    self.path.unlink(missing_ok=True)
                except OSError:
                    # The next owner can safely recover this diagnostic marker.
                    pass
        finally:
            self._unlock()

    def __enter__(self):
        return self.acquire()

    def __exit__(self, *exc):
        self.release()


def read_job(directory, polynomial):
    manifest = (directory / 'manifest.txt').read_text(encoding='utf-8').strip()
    match = re.fullmatch(r'GNFS0(?:29|31) (\d+) degree=(\d+) m=(\d+) Y0=(-?\d+) '
                         r'Y1=(\d+) skew_log2=(-?\d+) coefficients=([-\d,]+) '
                         r'([\d ]+) raw-v[12]', manifest)
    if not match:
        raise ValueError('unsupported relation manifest (expected GNFS029/GNFS031 raw-v1 or raw-v2)')
    n, degree, _, y0, y1, _, coefficients, settings = match.groups()
    values = list(map(int, settings.split()))
    if len(values) != (len(FIELDS) if manifest.startswith('GNFS031 ') else len(FIELDS)-4):
        raise ValueError('invalid manifest settings')
    job = dict(zip(FIELDS, values + [0] * (len(FIELDS)-len(values))))
    job.update(n=int(n), degree=int(degree), y0=int(y0), y1=int(y1),
               coefficients=list(map(int, coefficients.rstrip(',').split(','))),
               manifest=manifest)
    parsed = {}
    for line in polynomial.read_text(encoding='utf-8').splitlines():
        line = line.split('#', 1)[0]
        if ':' in line:
            key, value = map(str.strip, line.split(':', 1))
            if key in ('n', 'Y0', 'Y1') or re.fullmatch(r'c\d+', key):
                if key in parsed:
                    raise ValueError(f'duplicate polynomial key: {key}')
                parsed[key] = int(value)
    expected = {'n': job['n'], 'Y0': job['y0'], 'Y1': job['y1']}
    expected.update({f'c{i}': c for i, c in enumerate(job['coefficients'])})
    if parsed != expected or len(job['coefficients']) != job['degree'] + 1:
        raise ValueError('polynomial does not match relation manifest')
    return job


def prime32(n):
    if not 2 <= n <= 0xffffffffffffffff:
        return False
    for p in (2, 3, 5, 7, 11):
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    # Deterministic over the full uint64 certificate range.
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _worker_prime_cache_limit(workers, total_budget=None):
    if total_budget is None:
        total_budget = TOTAL_PRIME_CACHE_BUDGET
    return max(1, total_budget // max(1, workers))


def checked_shard(path, job, out, primes, verify_relations=True,
                  prime_cache_limit=None):
    """Check framing/format/count; optionally recheck mathematical certificates.

    Memory is bounded by one line and a prime cache, independent of raw count.
    Native exports already passed exact C++ verification before atomic publication.
    prepare() trusts that verification by default; external data can opt into a
    full Python recheck. Keep the low-level checker's default strict.
    CADO performs global deduplication; raw reports are never called unique.
    """
    if prime_cache_limit is None:
        prime_cache_limit = TOTAL_PRIME_CACHE_BUDGET
    count, footer, q = 0, None, None
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for number, raw in enumerate(source, 1):
            digest.update(raw)
            if not raw.endswith(b'\n'):
                raise ValueError(f'{path}:{number}: incomplete line')
            line = raw.decode('ascii').rstrip('\r\n')
            if number == 1:
                m = re.fullmatch(r'# GNFS-GPU tile (\d+) q=(\d+) root=(\d+) .*', line)
                if not m or int(m[1]) != int(path.stem.split('-')[1]):
                    raise ValueError(f'{path}: invalid shard header')
                q = int(m[2])
                continue
            if footer is not None:
                raise ValueError(f'{path}: content after footer')
            if line.startswith('# Total '):
                m = re.fullmatch(r'# Total (\d+) reports \[.*\]', line)
                if not m or int(m[1]) != count:
                    raise ValueError(f'{path}: incorrect relation count')
                footer = count
                continue
            if not line or line.startswith('#'):
                raise ValueError(f'{path}:{number}: unexpected content')
            if not _RELATION_LINE.fullmatch(line):
                raise ValueError(f'{path}:{number}: invalid relation format')
            if verify_relations:
                ab, *sides = line.split(':')
                a, b = map(int, ab.split(','))
                if math.gcd(a, b) != 1:
                    raise ValueError(f'{path}:{number}: nonprimitive coordinates')
                alg = job['coefficients'][-1]
                bp = 1
                for c in reversed(job['coefficients'][:-1]):
                    bp *= b
                    alg = alg * a + c * bp
                for text, norm in zip(sides, (job['y1'] * a + job['y0'] * b, alg)):
                    product = 1
                    for token in text.split(',') if text else ():
                        p = int(token, 16)
                        if p not in primes:
                            if not prime32(p):
                                raise ValueError(f'{path}:{number}: nonprime factor {p}')
                            # Bound cache memory even for very large jobs.
                            if len(primes) < prime_cache_limit:
                                primes.add(p)
                        product *= p
                    if product != abs(norm):
                        raise ValueError(f'{path}:{number}: factor product != norm')
            out.write((line + '\n').encode('ascii'))
            count += 1
    if footer is None:
        raise ValueError(f'{path}: missing terminal count')
    return dict(sha256=digest.hexdigest(), count=count, q=q)


def _check_imported(item):
    path, expected = item
    with path.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != expected:
        raise ValueError(f'previously imported shard changed: {path}')


def _checked_bundle(batch, job, primes, tmp, verify_relations=True,
                    prime_cache_limit=None):
    if prime_cache_limit is None:
        prime_cache_limit = TOTAL_PRIME_CACHE_BUDGET
    records, count = {}, 0
    # No temporary filename or timestamp in the gzip header: serial and parallel
    # verification produce identical bundles, independent of completion order.
    with tmp.open('wb') as target, gzip.GzipFile(
            filename='', mode='wb', fileobj=target, compresslevel=1, mtime=0) as out:
        for path in batch:
            record = checked_shard(path, job, out, primes, verify_relations,
                                   prime_cache_limit=prime_cache_limit)
            records[path.name] = record
            count += record['count']
        out.write(f'# Total {count} reports [0.00s/r, 0.00r/sq]\n'.encode())
    return records, count, tmp


def _verification_init(job, verify_relations, prime_cache_limit=None):
    global _verification_job, _verification_primes, _verify_relations, _verification_prime_limit
    _verification_job = job
    _verification_primes = set()
    _verify_relations = verify_relations
    _verification_prime_limit = (TOTAL_PRIME_CACHE_BUDGET if prime_cache_limit is None
                                 else prime_cache_limit)


def _verification_task(task):
    batch, tmp = task
    return _checked_bundle(batch, _verification_job, _verification_primes, tmp,
                           _verify_relations, prime_cache_limit=_verification_prime_limit)


class ImportInventory:
    """Incremental, transactional import history; only the parent writes it."""
    def __init__(self, work, manifest):
        self.db = sqlite3.connect(work / 'imports.sqlite3', timeout=30)
        try:
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute('PRAGMA temp_store=FILE')
            self.db.executescript('''
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS sources (
                    name TEXT PRIMARY KEY, tile_index INTEGER NOT NULL,
                    sha256 TEXT NOT NULL, reports INTEGER NOT NULL, q INTEGER NOT NULL);
                CREATE INDEX IF NOT EXISTS source_tiles ON sources(tile_index);
                CREATE TABLE IF NOT EXISTS bundles (id INTEGER PRIMARY KEY, path TEXT UNIQUE NOT NULL);
            ''')
            saved = self.db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
            if saved is None:
                legacy = work / 'imports.json'
                state = json.loads(legacy.read_text()) if legacy.exists() else {
                    'manifest': manifest, 'sources': {}, 'bundles': []}
                if state['manifest'] != manifest:
                    raise ValueError('work directory belongs to a different job')
                if legacy.exists():
                    log_message(f'migrating import inventory: shards={len(state["sources"])}')
                # The readiness marker commits in the same transaction as all
                # legacy records. An interrupted migration can be retried whole.
                with self.db:
                    self._insert_sources(state['sources'])
                    self.db.executemany('INSERT INTO bundles(path) VALUES (?)',
                                        ((p,) for p in state['bundles']))
                    self.db.execute('INSERT INTO metadata VALUES (?,?)', ('manifest', manifest))
            elif saved[0] != manifest:
                raise ValueError('work directory belongs to a different job')
        except BaseException:
            self.db.close()
            raise

    def _insert_sources(self, records):
        self.db.executemany('INSERT INTO sources VALUES (?,?,?,?,?)',
            ((name, int(Path(name).stem.split('-')[1]), r['sha256'], r['count'], r['q'])
             for name, r in records.items()))

    def commit_bundle(self, bundle, records):
        # The gzip/stats files have been promoted before this transaction. If it
        # fails, those files are unreferenced and can be regenerated on resume.
        with self.db:
            self.db.execute('INSERT INTO bundles(path) VALUES (?)', (bundle,))
            self._insert_sources(records)

    def iter_paths(self, chunk_size=None):
        if chunk_size is None:
            chunk_size = RELATIONS_LIST_CHUNK
        cursor = self.db.execute('SELECT path FROM bundles ORDER BY id')
        try:
            while True:
                rows = cursor.fetchmany(chunk_size)
                if not rows:
                    break
                for (path,) in rows:
                    yield path
        finally:
            cursor.close()

    def paths(self):
        return list(self.iter_paths())

    def _relations_list_signature(self):
        count, last_id = self.db.execute(
            'SELECT COUNT(*), COALESCE(MAX(id), 0) FROM bundles'
        ).fetchone()
        return int(count), int(last_id)

    def relations_list_matches(self, dest):
        dest = Path(dest)
        if not dest.is_file():
            return False
        row = self.db.execute(
            "SELECT value FROM metadata WHERE key='relations_list_state'"
        ).fetchone()
        if row is None:
            return False
        try:
            state = json.loads(row[0])
        except ValueError:
            return False
        if not isinstance(state, dict):
            return False
        bundle_count, last_bundle_id = self._relations_list_signature()
        if (state.get('bundle_count') != bundle_count or
                state.get('last_bundle_id') != last_bundle_id):
            return False
        expected_size = state.get('size')
        expected_sha = state.get('sha256')
        if not isinstance(expected_size, int) or not isinstance(expected_sha, str):
            return False
        try:
            if dest.stat().st_size != expected_size:
                return False
            with dest.open('rb') as source:
                digest = hashlib.file_digest(source, 'sha256').hexdigest()
        except OSError:
            return False
        return digest == expected_sha

    def write_relations_list(self, dest, chunk_size=None):
        # Stream bundle paths in bounded chunks and replace atomically so large
        # jobs keep O(1) memory and interrupted writes never corrupt the list.
        fd, name = tempfile.mkstemp(prefix=f'.{dest.name}.', suffix='.tmp', dir=dest.parent)
        tmp = Path(name)
        hasher = hashlib.sha256()
        size = 0
        try:
            with os.fdopen(fd, 'wb') as out:
                for path in self.iter_paths(chunk_size=chunk_size):
                    chunk = ('/work/' + path + '\n').encode('utf-8')
                    out.write(chunk)
                    hasher.update(chunk)
                    size += len(chunk)
                out.flush()
            _replace_file(tmp, dest)
        finally:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        bundle_count, last_bundle_id = self._relations_list_signature()
        state = {
            'bundle_count': bundle_count,
            'last_bundle_id': last_bundle_id,
            'sha256': hasher.hexdigest(),
            'size': size,
        }
        with self.db:
            self.db.execute(
                'INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)',
                ('relations_list_state', json.dumps(state, sort_keys=True)),
            )

    def totals(self):
        count, reports, q = self.db.execute(
            'SELECT COUNT(*), COALESCE(SUM(reports),0), COALESCE(MAX(q),0) FROM sources').fetchone()
        return count, reports, q + 1

    def close(self):
        self.db.close()


def read_inventory(work):
    """Read committed metadata for diagnostics/tests, including legacy work dirs."""
    path = work / 'imports.sqlite3'
    if not path.exists():
        return json.loads((work / 'imports.json').read_text())
    db = sqlite3.connect(path)
    try:
        db.execute('BEGIN')
        manifest = db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
        if manifest is None:
            # A migration that never committed still has its authoritative JSON.
            return json.loads((work / 'imports.json').read_text())
        return dict(manifest=manifest[0],
                    sources={n: dict(sha256=s, count=c, q=q) for n, s, c, q in db.execute(
                        'SELECT name,sha256,reports,q FROM sources ORDER BY rowid')},
                    bundles=[r[0] for r in db.execute('SELECT path FROM bundles ORDER BY id')])
    finally:
        db.close()


def _parse_shard_tile_index(name):
    if not (name.startswith('tile-') and name.endswith('.rels')):
        return None
    body = name[5:-5]
    if not (body.isascii() and body.isdigit()):
        raise ValueError(f'invalid relation shard filename: {name}')
    return int(body)


def _scan_shards_into_temp(db, directory, chunk_size=None):
    if chunk_size is None:
        chunk_size = SCAN_INSERT_CHUNK
    if not directory.exists():
        return
    chunk = []
    try:
        with db:
            with os.scandir(directory) as entries:
                for entry in entries:
                    name = entry.name
                    if not (name.startswith('tile-') and name.endswith('.rels')) or entry.is_dir():
                        continue
                    tile_index = _parse_shard_tile_index(name)
                    chunk.append((tile_index, name))
                    if len(chunk) >= chunk_size:
                        db.executemany(
                            'INSERT INTO temp.scanned(tile_index, name) VALUES (?, ?)',
                            chunk,
                        )
                        chunk.clear()
            if chunk:
                db.executemany(
                    'INSERT INTO temp.scanned(tile_index, name) VALUES (?, ?)',
                    chunk,
                )
                chunk.clear()
    except sqlite3.IntegrityError as error:
        raise ValueError('duplicate tile index in relation directory') from error


def _scan_shards_incremental_into_temp(db, directory, min_tile_index, max_tile_index,
                                       chunk_size=None):
    if chunk_size is None:
        chunk_size = SCAN_INSERT_CHUNK
    if not directory.exists():
        return 0
    chunk = []
    found = 0
    with db:
        for idx in range(min_tile_index, max_tile_index):
            name = f'tile-{idx}.rels'
            if (directory / name).is_file():
                chunk.append((idx, name))
                found += 1
                if len(chunk) >= chunk_size:
                    db.executemany(
                        'INSERT INTO temp.scanned(tile_index, name) VALUES (?, ?)',
                        chunk,
                    )
                    chunk.clear()
        if chunk:
            db.executemany(
                'INSERT INTO temp.scanned(tile_index, name) VALUES (?, ?)',
                chunk,
            )
            chunk.clear()
    return found


def _build_scanned_index(db):
    try:
        db.execute('CREATE UNIQUE INDEX temp.scanned_tile ON scanned(tile_index)')
    except sqlite3.IntegrityError as error:
        raise ValueError('duplicate tile index in relation directory') from error


def prepare(directory, work, job, threads=None, recheck_imported=False, verify_relations=False,
            *, min_tile_index=None, max_tile_index=None, timings=None):
    threads = (os.cpu_count() or 1) if threads is None else threads
    if threads < 1:
        raise ValueError('threads must be positive')
    began = time.monotonic()
    imports = work / 'imports'
    imports.mkdir(exist_ok=True)
    inventory = ImportInventory(work, job['manifest'])
    try:
        return _prepare(directory, work, job, threads, recheck_imported,
                        verify_relations, inventory, imports, began,
                        min_tile_index=min_tile_index, max_tile_index=max_tile_index,
                        timings=timings)
    finally:
        inventory.close()


def _prepare(directory, work, job, threads, recheck_imported, verify_relations,
             inventory, imports, began, *, min_tile_index=None, max_tile_index=None,
             timings=None):
    directory = Path(directory)
    # Keep all shard discovery, diffing, ordering, and recheck metadata in a
    # disk-backed SQLite temp table so Python memory stays O(1) in shard count.
    # Append sequentially first, then build a single unique B-tree via SQLite's
    # external merge sort to avoid random page-cache thrashing on large directories.
    inventory.db.execute('PRAGMA main.cache_size = -16384')
    inventory.db.execute('PRAGMA temp.cache_size = -16384')
    inventory.db.execute('DROP TABLE IF EXISTS temp.pending_tiles')
    inventory.db.execute('DROP TABLE IF EXISTS temp.scanned')
    inventory.db.execute(
        'CREATE TEMP TABLE scanned (tile_index INTEGER NOT NULL, name TEXT NOT NULL)'
    )
    try:
        scan_began = time.perf_counter()
        has_sources = bool(
            inventory.db.execute('SELECT EXISTS(SELECT 1 FROM sources)').fetchone()[0]
        )
        can_incremental = (
            min_tile_index is not None and
            not recheck_imported and
            max_tile_index is not None and
            max_tile_index > min_tile_index and
            (max_tile_index - min_tile_index) <= INCREMENTAL_SCAN_MAX_SPAN
        )
        scan_mode = 'full'
        if can_incremental:
            found = _scan_shards_incremental_into_temp(
                inventory.db, directory, min_tile_index, max_tile_index
            )
            if found > 0:
                scan_mode = 'incremental'
            else:
                # Safety fallback for zero-padded or non-contiguous shard names.
                _scan_shards_into_temp(inventory.db, directory)
                scan_mode = 'full'
        else:
            _scan_shards_into_temp(inventory.db, directory)
        _build_scanned_index(inventory.db)
        has_scanned = bool(
            inventory.db.execute('SELECT EXISTS(SELECT 1 FROM temp.scanned)').fetchone()[0]
        )
        if not has_scanned and not has_sources:
            raise ValueError('no completed relation shards')

        # Materialize pending tiles in a single covering-index anti-join pass
        # against sources(name) so counting and keyset batching never re-scan
        # already-imported shards or touch the sources table heap.
        inventory.db.execute(
            'CREATE TEMP TABLE pending_tiles (tile_index INTEGER PRIMARY KEY, name TEXT NOT NULL)'
        )
        with inventory.db:
            inventory.db.execute(
                'INSERT INTO temp.pending_tiles(tile_index, name) '
                'SELECT d.tile_index, d.name FROM temp.scanned d '
                'LEFT JOIN sources s ON s.name = d.name '
                'WHERE s.name IS NULL'
            )
        pending_count = inventory.db.execute(
            'SELECT COUNT(*) FROM temp.pending_tiles'
        ).fetchone()[0]
        shard_scan_seconds = time.perf_counter() - scan_began

        import_began = time.perf_counter()
        if recheck_imported:
            missing = inventory.db.execute(
                'SELECT 1 FROM sources s LEFT JOIN temp.scanned d '
                'ON d.tile_index = s.tile_index AND d.name = s.name '
                'WHERE d.tile_index IS NULL LIMIT 1'
            ).fetchone()
            if missing is not None:
                raise ValueError('previously imported source shards are missing')
            cursor = inventory.db.execute(
                'SELECT s.name, s.sha256 FROM sources s '
                'JOIN temp.scanned d ON d.tile_index = s.tile_index AND d.name = s.name '
                'ORDER BY s.tile_index'
            )
            try:
                first_chunk = cursor.fetchmany(RECHECK_CHUNK_SIZE)
                if first_chunk:
                    with ThreadPoolExecutor(max_workers=threads) as pool:
                        chunk = first_chunk
                        while chunk:
                            items = [(directory / name, expected) for name, expected in chunk]
                            list(pool.map(_check_imported, items))
                            chunk = cursor.fetchmany(RECHECK_CHUNK_SIZE)
            finally:
                cursor.close()
        inventory.db.execute('DROP TABLE IF EXISTS temp.scanned')

        def commit(result):
            records, count, tmp = result
            identity = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
            bundle = f'imports/{identity}.rels.gz'
            _replace_file(tmp, work / bundle)
            (work / (bundle + '.stats.txt')).write_text(
                f'# Total {count} reports [0.00s/r, 0.00r/sq]\n', encoding='ascii')
            inventory.commit_bundle(bundle, records)
            action = 'validated' if verify_relations else 'imported'
            log_message(f'{action} raw reports={sum(r["count"] for r in records.values())} '
                  f'shards={len(records)}')

        def next_pending_batch(last_tile_index):
            if last_tile_index is None:
                rows = inventory.db.execute(
                    'SELECT tile_index, name FROM temp.pending_tiles '
                    'ORDER BY tile_index LIMIT ?',
                    (SHARD_BATCH_SIZE,),
                ).fetchall()
            else:
                rows = inventory.db.execute(
                    'SELECT tile_index, name FROM temp.pending_tiles '
                    'WHERE tile_index > ? ORDER BY tile_index LIMIT ?',
                    (last_tile_index, SHARD_BATCH_SIZE),
                ).fetchall()
            if not rows:
                return [], last_tile_index
            return [directory / name for _, name in rows], rows[-1][0]

        batch_count = (pending_count + SHARD_BATCH_SIZE - 1) // SHARD_BATCH_SIZE
        workers = min(threads, batch_count)
        if pending_count:
            prime_cache_limit = _worker_prime_cache_limit(workers)
            log_message(f'preparing pending_shards={pending_count} workers={workers} '
                  f'requested_threads={threads} verification={"full" if verify_relations else "structure"}')
            # Workers only write isolated staging files. Only the parent commits
            # complete results and updates the inventory, in source order. On any
            # error/interruption the pool stops before staging cleanup and unlock.
            with tempfile.TemporaryDirectory(prefix='.verify-', dir=imports) as staging:
                staging_dir = Path(staging)
                batch_index = 0
                last_tile_index = None
                if workers == 1:
                    primes = set()
                    while True:
                        batch, last_tile_index = next_pending_batch(last_tile_index)
                        if not batch:
                            break
                        tmp = staging_dir / f'bundle-{batch_index}.tmp'
                        batch_index += 1
                        commit(_checked_bundle(batch, job, primes, tmp, verify_relations,
                                               prime_cache_limit=prime_cache_limit))
                else:
                    window_size = 2 * workers
                    with multiprocessing.get_context('spawn').Pool(
                            processes=workers, initializer=_verification_init,
                            initargs=(job, verify_relations, prime_cache_limit)) as pool:
                        while True:
                            window = []
                            while len(window) < window_size:
                                batch, last_tile_index = next_pending_batch(last_tile_index)
                                if not batch:
                                    break
                                window.append((batch, staging_dir / f'bundle-{batch_index}.tmp'))
                                batch_index += 1
                            if not window:
                                break
                            for result in pool.imap(_verification_task, window, chunksize=1):
                                commit(result)
        # All paths are container paths, independent of Windows host spelling.
        relations_list = work / 'relations.list'
        if pending_count == 0 and inventory.relations_list_matches(relations_list):
            relations_list_rewritten = False
        else:
            inventory.write_relations_list(relations_list)
            relations_list_rewritten = True
        import_seconds = time.perf_counter() - import_began
        prepare_seconds = time.monotonic() - began
        if timings is not None:
            timings.update(
                shard_scan_seconds=shard_scan_seconds,
                import_seconds=import_seconds,
                prepare_seconds=prepare_seconds,
                pending_shards=pending_count,
                relations_list_rewritten=relations_list_rewritten,
                scan_mode=scan_mode,
            )
        shard_count, total, qnext = inventory.totals()
        log_message(f'available raw reports={total} shards={shard_count}')
        log_message(
            f'prepare_seconds={prepare_seconds:.6f} '
            f'shard_scan_seconds={shard_scan_seconds:.6f} '
            f'import_seconds={import_seconds:.6f} '
            f'scan_mode={scan_mode} '
            f'relations_list_rewritten={int(relations_list_rewritten)} '
            f'verification_workers={workers}'
        )
        return total, qnext
    finally:
        inventory.db.execute('DROP TABLE IF EXISTS temp.pending_tiles')
        inventory.db.execute('DROP TABLE IF EXISTS temp.scanned')


def add_cado_options(parser):
    # Defaults are resolved only after detecting explicit CADO options. --cpu
    # controls collection and must not opt into a Docker postprocessor.
    parser.add_argument('--cado-backend', choices=('cpu', 'cognition'),
                        help='CADO linear algebra backend (default: cognition; --cpu selects cpu)')
    parser.add_argument('--image', help='override the selected backend Docker image')
    parser.add_argument('--cado-gpus', help='all or comma-separated GPU indices')
    parser.add_argument('--cado-lingen', choices=('auto', 'cpu', 'gpu'),
                        help='auto: GPU Lingen on SM>=90, CPU on older architectures')
    parser.add_argument('--cado-mpi', help='MPI rank grid; one rank per node')
    parser.add_argument('--cado-hosts', help='comma-separated MPI hosts for multi-node runs')


def resolve_cado_options(args, parser):
    args.postprocessor = 'cado' if any(getattr(args, k) is not None for k in
        ('cado_backend', 'image', 'cado_gpus', 'cado_lingen', 'cado_mpi', 'cado_hosts')) else 'msieve'
    args.cado_gpus = args.cado_gpus or 'all'
    args.cado_lingen = args.cado_lingen or 'auto'
    args.cado_mpi = args.cado_mpi or '1x1'
    args.cado_backend = args.cado_backend or ('cpu' if getattr(args, 'cpu', False) else 'cognition')
    args.image = args.image or ('cado-nfs-cognition' if args.cado_backend == 'cognition' else 'cado-nfs-local')
    if args.cado_gpus != 'all':
        if not re.fullmatch(r'\d+(?:,\d+)*', args.cado_gpus):
            parser.error('--cado-gpus must be all or comma-separated GPU indices')
        ids = args.cado_gpus.split(',')
        if len(set(map(int, ids))) != len(ids):
            parser.error('--cado-gpus contains duplicate indices')
    if not re.fullmatch(r'[1-9]\d*x[1-9]\d*', args.cado_mpi):
        parser.error('--cado-mpi must be a positive rank grid such as 1x1 or 2x2')
    if args.cado_hosts and not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]*', h)
                                  for h in args.cado_hosts.split(',')):
        parser.error('--cado-hosts must be comma-separated host names')
    if args.cado_mpi != '1x1' and not args.cado_hosts:
        parser.error('multi-node --cado-mpi requires --cado-hosts and shared /work storage')
    if args.cado_hosts:
        hosts = args.cado_hosts.split(',')
        ranks = math.prod(map(int, args.cado_mpi.split('x')))
        if len(hosts) != ranks or len(set(hosts)) != ranks:
            parser.error('--cado-hosts must list one distinct host per MPI rank')


def cado_gpu_options(args):
    if getattr(args, 'cado_backend', 'cpu') != 'cognition':
        return []
    # Docker's --gpus flag is itself CSV: quote the device value so a list of
    # indices is one device= field, even when invoked without a shell.
    gpus = 'all' if args.cado_gpus == 'all' else f'"device={args.cado_gpus}"'
    options = ['--gpus', gpus, '--shm-size=2g', '--ulimit', 'memlock=-1',
               '-e', f'OMP_NUM_THREADS={args.threads}', '-e', f'BWC_MPI={args.cado_mpi}',
               '-e', f'BWC_LINGEN={getattr(args, "cado_lingen", "auto")}']
    if args.cado_hosts:
        options += ['-e', f'BWC_HOSTS={args.cado_hosts}']
    return options


def probe_cado_gpu(args):
    info = subprocess.check_output(
        ['docker', 'run', '--rm', *cado_gpu_options(args), args.image,
         '/usr/local/bin/cognition-info'], text=True, timeout=30)
    if args.cado_lingen == 'auto':
        capabilities = [10 * int(major) + int(minor) for major, minor in
                        re.findall(r'^GPU \d+:.* SM (\d+)\.(\d+),', info, re.M)]
        if not capabilities:
            raise RuntimeError('Cognition probe returned no GPU capabilities')
        args.cado_lingen = 'gpu' if min(capabilities) >= 90 else 'cpu'
    log_message(f'CADO backend=cognition image={args.image} mpi={args.cado_mpi} '
                f'lingen={args.cado_lingen}\n{info}')
    return info


def cado_command(args, job, qnext):
    # Match the actual symmetric export bounds, rather than silently using c130's
    # different side-1 parameters. CADO can still append compatible relations.
    lpb = (job['lp'] - 1).bit_length()
    cmd = ['docker', 'run', '--rm', '--name', 'gnfs-finish-' + uuid.uuid4().hex[:12],
           '--hostname', 'buildkitsandbox', *cado_gpu_options(args),
           '--mount', f'type=bind,source={args.work_dir},target=/work',
           args.image, '/cado/cado-nfs.py', '--nfs', '--no-colors',
           '-t', str(args.threads)]
    if len(str(job['n'])) < 30:
        cmd += ['--parameters', '/cado/parameters/factor/params.c30']
    if args.gpu_binary or args.filter_only:
        cmd += ['--server']
    cmd += [str(job['n']),
           'tasks.workdir=/work/' + ('cado-cognition' if getattr(args, 'cado_backend', 'cpu') == 'cognition' else 'cado'),
           'tasks.name=gnfs',
           'tasks.polyselect.import=/work/job.poly',
           'tasks.sieve.import=@/work/relations.list',
           'tasks.sieve.rels_wanted=1', f'tasks.qmin={qnext}',
           f'tasks.lim0={job["B"]}', f'tasks.lim1={job["B"]}',
           f'tasks.lpb0={job.get("lpb0") or lpb}', f'tasks.lpb1={job.get("lpb1") or lpb}',
           f'tasks.sieve.mfb0={cofactor_bits(job, 0) if job.get("mfb0") else lpb * job["k"]}',
           f'tasks.sieve.mfb1={cofactor_bits(job, 1) if job.get("mfb1") else lpb * job["k"]}',
           'tasks.filter.add_ratio=0.10']
    if getattr(args, 'cado_backend', 'cpu') == 'cognition':
        cmd += ['tasks.linalg.bwc.execpath=/usr/local/bin',
                'tasks.linalg.bwc.execbin=cognition-bwc']
    if args.gpu_binary or args.filter_only:
        # No CPU sieve jobs: CADO attempts filtering on available reports, then
        # requests more if necessary. qmax=qmin makes that request return failure.
        cmd += [f'tasks.sieve.qmax={qnext}']
    else:
        # Explicit parameter files (including the small-input c30 fallback) do
        # not automatically start local clients. Never leave CPU mode waiting
        # forever on a work queue without any workers.
        cmd += ['slaves.hostnames=localhost']
    return cmd


def run_cado(cmd, logfile, n, lock=None):
    log_message('running CADO filtering / linear algebra / sqrt')
    factors, needs_more, summary = None, False, {}
    with logfile.open('w', encoding='utf-8') as log:
        options = dict(stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding='utf-8', errors='replace')
        container = cmd[cmd.index('--name') + 1] if '--name' in cmd else None
        remote_hosts = next((arg.split('=', 1)[1] for arg in cmd if arg.startswith('BWC_HOSTS=')), None)
        proc = (lock.popen(cmd, container=container, remote_hosts=remote_hosts, **options) if lock else
                subprocess.Popen(cmd, **options))
        try:
            for line in proc.stdout:
                # Parse the original line below, while recording exactly the
                # same host timestamp in the terminal and persisted CADO log.
                log_message(line, file=log)
                if ' -- sieving has failed' in line and 'Could not reach target' in line:
                    needs_more = True
                m = re.search(r'Total number of relations: (\d+)', line)
                if m:
                    summary['cado_raw_reports'] = int(m[1])
                m = re.search(r'(\d+) unique relations remain in total', line)
                if m:
                    summary['unique_relations'] = int(m[1])
                m = re.search(r'After purge, (\d+) relations with (\d+) primes remain.* '
                              r'excess (-?\d+)', line)
                if m:
                    summary.update(purged_relations=int(m[1]), purged_ideals=int(m[2]),
                                   excess=int(m[3]))
                if re.fullmatch(r'\s*\d+(?:\s+\d+)+\s*', line):
                    values = list(map(int, line.split()))
                    if all(1 < f < n for f in values) and math.prod(values) == n:
                        factors = values
            rc = proc.wait()
            if lock and (rc == 0 or not remote_hosts):
                lock.child_done()
        except BaseException:
            if '--name' in cmd:
                # Terminating only the Docker client can leave the writer alive.
                # Stop this invocation's uniquely named container before unlock.
                stopped = subprocess.run(['docker', 'stop', '-t', '10', container],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                         timeout=30, check=False)
            else:
                stopped = None
            proc.terminate()
            proc.wait()
            if lock and not remote_hosts and (stopped is None or stopped.returncode == 0):
                lock.child_done()
            raise
    summary.update(cado_exit_code=rc, needs_more_relations=needs_more,
                   product_verified=bool(rc == 0 and factors))
    atomic_json(logfile.with_name('filtering.json'), summary)
    # A successful early stop or an imported relation count is not factorization.
    if rc == 0 and factors:
        return factors, False
    if needs_more and rc != 0:
        return None, True
    raise RuntimeError(f'CADO exited {rc} without verified factors; see {logfile}')


def cofactor_bits(job, side):
    """Effective residual width under both the MFB and factor-count policies."""
    lp = (1 << job[f'lpb{side}']) if job.get(f'lpb{side}') else job['lp']
    bound = lp ** job['k']
    mfb = job.get(f'mfb{side}', 0)
    if mfb:
        bound = min(bound, (1 << mfb) - 1)
    return bound.bit_length()


def relation_target(job):
    """Starting raw budget, not a guarantee of enough independent relations."""
    if max(cofactor_bits(job, side) for side in (0, 1)) > 64:
        return 0  # Wide profiles need measured filtering, not an extrapolated 27-billion budget.
    lp = job['lp']
    return math.ceil(0.83 * 0.81 * 2 * lp / math.log(lp))


def next_tile_index(work):
    path = work / 'imports.sqlite3'
    if not path.exists():
        inventory = read_inventory(work)
        return max((int(Path(s).stem.split('-')[1]) for s in inventory['sources']), default=-1) + 1
    db = sqlite3.connect(path)
    try:
        if db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone() is None:
            inventory = read_inventory(work)
            return max((int(Path(s).stem.split('-')[1]) for s in inventory['sources']), default=-1) + 1
        return db.execute('SELECT COALESCE(MAX(tile_index),-1)+1 FROM sources').fetchone()[0]
    finally:
        db.close()


def tile_count(work):
    path = work / 'imports.sqlite3'
    if not path.exists():
        return len(read_inventory(work)['sources'])
    db = sqlite3.connect(path)
    try:
        if db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone() is None:
            return len(read_inventory(work)['sources'])
        return db.execute('SELECT COUNT(*) FROM sources').fetchone()[0]
    finally:
        db.close()


def estimate_round_tiles(default_tiles, requested_additional=None, *,
                         distinct_delta=0, tiles_delta=0,
                         distinct_total=0, tiles_total=0,
                         safety_factor=1.15, max_scale=100,
                         early_max_scale=None):
    """Estimate additional tiles for an incremental round from Msieve's request.

    Uses recent observed unique yield (distinct relations per tile) when
    available, falling back to cumulative yield, and bounds the estimate to
    [default_tiles, default_tiles * effective_max_scale]. When early_max_scale
    is set and no incremental delta yield has been observed yet, caps scaling
    so unstable early samples do not over-collect.
    """
    if not requested_additional or requested_additional <= 0:
        return default_tiles
    if tiles_delta > 0 and distinct_delta > 0:
        yield_per_tile = distinct_delta / tiles_delta
        effective_max_scale = max_scale
    elif tiles_total > 0 and distinct_total > 0:
        yield_per_tile = distinct_total / tiles_total
        effective_max_scale = (min(max_scale, early_max_scale)
                               if early_max_scale is not None else max_scale)
    else:
        return default_tiles
    needed = math.ceil((requested_additional * safety_factor) / yield_per_tile)
    return max(default_tiles, min(needed, default_tiles * effective_max_scale))


def collect(args, job, target, relation_count=0):
    cmd = [str(args.gpu_binary), str(job['n']), '--poly-file', str(args.poly_file),
           '--relation-dir', str(args.relation_dir), '--sieve-only', '--tiles', str(target)]
    if relation_count:
        cmd += ['--relations-target', str(relation_count)]
    for key in FIELDS:
        value = job[key]
        if key == 'all':
            if value:
                cmd.append('--all')
        elif key == 'q':
            if value or not job['q_min']:
                cmd += ['--q', str(value)]
        elif key in ('q_min', 'q_max'):
            if value:
                cmd += ['--' + key.replace('_', '-'), str(value)]
        else:
            cmd += ['--' + key.replace('_', '-'), str(value)]
    cmd += list(getattr(args, 'native_options', ()))
    lock = getattr(args, 'work_lock', None)
    stage_rss = getattr(args, 'collector_stage_rss', None)
    popen_opts = dict(stderr=subprocess.PIPE, text=True, encoding='utf-8', errors='replace')
    if lock is None:
        proc = subprocess.Popen(cmd, **popen_opts)
        try:
            fb_info = _tee_collector_stderr(getattr(proc, 'stderr', None), stage_rss=stage_rss)
            rc = proc.wait()
            if rc:
                raise subprocess.CalledProcessError(rc, cmd)
            return fb_info
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
            raise
        finally:
            stderr_stream = getattr(proc, 'stderr', None)
            if isinstance(stderr_stream, io.IOBase):
                stderr_stream.close()
    proc = lock.popen(cmd, **popen_opts)
    try:
        fb_info = _tee_collector_stderr(getattr(proc, 'stderr', None), stage_rss=stage_rss)
        rc = proc.wait()
        if rc:
            raise subprocess.CalledProcessError(rc, cmd)
        return fb_info
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        raise
    finally:
        stderr_stream = getattr(proc, 'stderr', None)
        if isinstance(stderr_stream, io.IOBase):
            stderr_stream.close()
        if proc.poll() is not None:
            args.collection_peak_rss_bytes = max(getattr(args, 'collection_peak_rss_bytes', 0),
                                                peak_rss(proc) or 0)
            lock.child_done()


def _invoke_prepare(directory, work, job, threads, recheck_imported, verify_relations,
                    *, min_tile_index=None, max_tile_index=None, timings=None):
    kwargs = {}
    if min_tile_index is not None:
        kwargs['min_tile_index'] = min_tile_index
    if max_tile_index is not None:
        kwargs['max_tile_index'] = max_tile_index
    if timings is not None:
        kwargs['timings'] = timings
    if kwargs:
        try:
            return prepare(directory, work, job, threads, recheck_imported,
                           verify_relations, **kwargs)
        except TypeError as error:
            if 'unexpected keyword argument' not in str(error):
                raise
    return prepare(directory, work, job, threads, recheck_imported, verify_relations)


def _safe_tile_count(work):
    try:
        return tile_count(work)
    except (FileNotFoundError, OSError):
        return 0


def _resolve_feedback_policy_mode(cli_value, parser):
    if cli_value is not None:
        return cli_value
    env_value = os.environ.get('GNFS_FEEDBACK_POLICY', '').strip().lower()
    if not env_value:
        return 'adaptive'
    if env_value in ('adaptive', 'legacy'):
        return env_value
    parser.error(f'invalid GNFS_FEEDBACK_POLICY={env_value!r}; expected adaptive or legacy')


def main(argv=None, native_options=(), msieve_executable=None, collection_seconds=0,
         collection_peak_rss_bytes=0, auto_tiles=None, fb_stats=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--poly-file', type=Path, required=True)
    p.add_argument('--relation-dir', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    add_cado_options(p)
    p.add_argument('--threads', type=int, default=os.cpu_count() or 1,
                   help='Python import workers and postprocessor threads; default: all logical CPUs')
    p.add_argument('--gpu-binary', type=Path,
                   help='continue GPU collection when filtering needs more reports')
    p.add_argument('--tiles-per-round', type=int, default=None)
    p.add_argument('--max-tiles', type=int, default=0, help='0 = unlimited GPU tile budget')
    p.add_argument('--feedback-policy', choices=('adaptive', 'legacy'), default=None,
                   help='feedback sizing policy between filtering and collection '
                        '(default: GNFS_FEEDBACK_POLICY or adaptive)')
    p.add_argument('--filter-only', action='store_true', help='do not collect missing reports')
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--recheck-imported', action='store_true',
                   help='rehash original shards already committed to import bundles')
    p.add_argument('--verify-relations', action='store_true',
                   help='fully recheck certificates of newly imported relations (for external data/audit)')
    args = p.parse_args(argv)
    resolve_cado_options(args, p)
    args.feedback_policy = _resolve_feedback_policy_mode(args.feedback_policy, p)
    args.native_options = list(native_options)
    if auto_tiles is None:
        auto_tiles = (args.postprocessor == 'msieve' and args.tiles_per_round is None)
    if args.tiles_per_round is None:
        args.tiles_per_round = 10000
    if args.threads < 1 or args.tiles_per_round < 1 or args.max_tiles < 0:
        p.error('threads and tiles-per-round must be positive; max-tiles must be >=0')
    if args.filter_only and args.gpu_binary:
        p.error('--filter-only and --gpu-binary are mutually exclusive')
    for key in ('poly_file', 'relation_dir', 'work_dir', 'gpu_binary'):
        value = getattr(args, key)
        if value is not None:
            setattr(args, key, value.resolve())
    args.work_dir.mkdir(parents=True, exist_ok=True)
    lock = FinishLock(args.work_dir).acquire()
    args.work_lock = lock
    started = time.monotonic()
    try:
        metrics_path = args.work_dir / 'filtering.json'
        is_restart = (
            (args.work_dir / 'imports.sqlite3').exists()
            or (args.work_dir / 'imports.json').exists()
            or metrics_path.exists()
        )
        previous_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
        collection_seconds += previous_metrics.get('collection_seconds', 0)
        args.collection_peak_rss_bytes = max(collection_peak_rss_bytes,
                                            previous_metrics.get('collection_peak_rss_bytes') or 0)
        fb_setup_seconds = float(previous_metrics.get('fb_setup_seconds', 0.0) or 0.0)
        shard_scan_seconds = float(previous_metrics.get('shard_scan_seconds', 0.0) or 0.0)
        import_seconds = float(previous_metrics.get('import_seconds', 0.0) or 0.0)
        prev_fb_cache = previous_metrics.get('fb_cache') if isinstance(previous_metrics.get('fb_cache'), dict) else {}
        fb_cache_counts = {
            'hits': int(prev_fb_cache.get('hits', 0) or 0),
            'misses': int(prev_fb_cache.get('misses', 0) or 0),
            'corrupt': int(prev_fb_cache.get('corrupt', 0) or 0),
            'last': prev_fb_cache.get('last'),
        }
        round_timings = list(previous_metrics.get('round_timings') or [])
        prev_stage_rss = (
            previous_metrics.get('stage_rss_bytes')
            if isinstance(previous_metrics.get('stage_rss_bytes'), dict)
            else {}
        )
        prev_stage_disk = (
            previous_metrics.get('stage_disk_bytes')
            if isinstance(previous_metrics.get('stage_disk_bytes'), dict)
            else {}
        )
        args.collector_stage_rss = {}
        if isinstance(prev_stage_rss.get('fb'), int):
            args.collector_stage_rss['fb'] = {'peak_rss_bytes': prev_stage_rss['fb']}
        if isinstance(prev_stage_rss.get('collection'), int):
            args.collector_stage_rss['collection'] = {'peak_rss_bytes': prev_stage_rss['collection']}
        prev_import_rss = (
            dict(prev_stage_rss['import'])
            if isinstance(prev_stage_rss.get('import'), dict)
            else {}
        )
        import_rss_state = {
            'before_current_bytes': prev_import_rss.get('before_current_bytes'),
            'before_peak_bytes': prev_import_rss.get('before_peak_bytes'),
            'after_current_bytes': prev_import_rss.get('after_current_bytes'),
            'after_peak_bytes': prev_import_rss.get('after_peak_bytes'),
            'peak_bytes': prev_import_rss.get('peak_bytes'),
        }
        peak_disk_bytes = int(prev_stage_disk.get('peak_disk_bytes') or 0)

        def record_fb_stats(stats):
            nonlocal fb_setup_seconds
            if not isinstance(stats, dict) or not stats:
                return None, 0.0
            sec = float(stats.get('fb_setup_seconds', 0.0) or 0.0)
            status = stats.get('fb_cache')
            fb_setup_seconds += sec
            if status == 'hit':
                fb_cache_counts['hits'] += 1
            elif status == 'miss':
                fb_cache_counts['misses'] += 1
            elif status == 'corrupt':
                fb_cache_counts['corrupt'] += 1
            if status is not None:
                fb_cache_counts['last'] = status
            return status, sec

        initial_fb_cache, initial_fb_sec = record_fb_stats(fb_stats)

        def resolve_run_mode():
            if is_restart:
                return 'restart'
            if initial_fb_cache == 'hit' or (
                fb_cache_counts['hits'] > 0 and
                fb_cache_counts['misses'] == 0 and
                fb_cache_counts['corrupt'] == 0
            ):
                return 'warm'
            return 'cold'

        def apply_metrics(summary):
            nonlocal peak_disk_bytes
            phases = summary.get('phases') or {}
            dedup_seconds = float(summary.get('dedup_seconds', 0.0) or 0.0)
            filter_seconds = _sum_phase_seconds(phases, 'filter')
            la_seconds = _sum_phase_seconds(phases, 'la')
            sqrt_seconds = _sum_phase_seconds(phases, 'sqrt')
            collection_sieve_seconds = max(0.0, float(collection_seconds) - float(fb_setup_seconds))

            rel_bytes = _measure_dir_bytes(args.relation_dir)
            imports_bytes = _measure_dir_bytes(args.work_dir / 'imports')
            imports_sqlite_bytes = _measure_sqlite_bytes(args.work_dir, 'imports.sqlite3')
            msieve_dir_bytes = _measure_dir_bytes(args.work_dir / 'msieve')
            work_bytes = _measure_dir_bytes(args.work_dir)
            try:
                if args.work_dir.is_relative_to(args.relation_dir):
                    current_disk_total = rel_bytes
                elif args.relation_dir.is_relative_to(args.work_dir):
                    current_disk_total = work_bytes
                else:
                    current_disk_total = rel_bytes + work_bytes
            except AttributeError:
                current_disk_total = rel_bytes + work_bytes
            peak_disk_bytes = max(peak_disk_bytes, current_disk_total)

            fb_stage_peak = (args.collector_stage_rss.get('fb') or {}).get('peak_rss_bytes')
            coll_stage_peak = (args.collector_stage_rss.get('collection') or {}).get('peak_rss_bytes')
            coll_candidates = [v for v in (coll_stage_peak, args.collection_peak_rss_bytes) if v]
            stage_rss_bytes = {
                'fb': int(fb_stage_peak) if fb_stage_peak else None,
                'collection': int(max(coll_candidates)) if coll_candidates else None,
                'import': dict(import_rss_state),
                'dedup': summary.get('controller_peak_rss_bytes'),
                'filter': _max_phase_peak_rss(phases, 'filter'),
                'la': _max_phase_peak_rss(phases, 'la'),
                'sqrt': _max_phase_peak_rss(phases, 'sqrt'),
            }
            stage_disk_bytes = {
                'relation_dir_bytes': rel_bytes,
                'imports_dir_bytes': imports_bytes,
                'imports_sqlite_bytes': imports_sqlite_bytes,
                'msieve_dir_bytes': msieve_dir_bytes,
                'work_dir_bytes': work_bytes,
                'peak_disk_bytes': peak_disk_bytes,
            }
            summary.update(
                run_mode=resolve_run_mode(),
                collection_seconds=collection_seconds,
                collection_sieve_seconds=collection_sieve_seconds,
                fb_setup_seconds=fb_setup_seconds,
                shard_scan_seconds=shard_scan_seconds,
                import_seconds=import_seconds,
                fb_cache=dict(fb_cache_counts),
                phase_timings={
                    'fb_setup_seconds': fb_setup_seconds,
                    'collection_sieve_seconds': collection_sieve_seconds,
                    'shard_scan_seconds': shard_scan_seconds,
                    'import_seconds': import_seconds,
                    'dedup_seconds': dedup_seconds,
                    'filter_seconds': filter_seconds,
                    'la_seconds': la_seconds,
                    'sqrt_seconds': sqrt_seconds,
                },
                round_timings=list(round_timings),
                collection_peak_rss_bytes=args.collection_peak_rss_bytes or None,
                stage_rss_bytes=stage_rss_bytes,
                stage_disk_bytes=stage_disk_bytes,
            )
            return summary

        job = read_job(args.relation_dir, args.poly_file)
        dest = args.work_dir / 'job.poly'
        if dest.exists() and dest.read_bytes() != args.poly_file.read_bytes():
            raise ValueError('polynomial differs from the existing work directory')
        if not dest.exists():
            shutil.copyfile(args.poly_file, dest)
        image_id = None
        if not args.prepare_only and args.postprocessor == 'cado':
            image_id = subprocess.check_output(
                ['docker', 'image', 'inspect', '--format', '{{.Id}}', args.image], text=True).strip()
            if args.cado_backend == 'cognition':
                probe_cado_gpu(args)

        def run_prepare_round(*, round_mode, min_tile_index=None, max_tile_index=None,
                              round_fb_cache=None, round_fb_seconds=0.0):
            nonlocal shard_scan_seconds, import_seconds
            prep_timings = {}
            before_cur, before_peak = process_rss_bytes()
            prep_started = time.perf_counter()
            res_total, res_qnext = _invoke_prepare(
                args.relation_dir, args.work_dir, job, args.threads,
                args.recheck_imported, args.verify_relations,
                min_tile_index=min_tile_index, max_tile_index=max_tile_index,
                timings=prep_timings,
            )
            elapsed = time.perf_counter() - prep_started
            after_cur, after_peak = process_rss_bytes()
            if before_cur is not None:
                import_rss_state['before_current_bytes'] = before_cur
            if before_peak is not None:
                import_rss_state['before_peak_bytes'] = before_peak
            if after_cur is not None:
                import_rss_state['after_current_bytes'] = after_cur
            if after_peak is not None:
                prev_ap = import_rss_state.get('after_peak_bytes') or 0
                import_rss_state['after_peak_bytes'] = max(prev_ap, after_peak)
            peak_vals = [
                v for v in (
                    import_rss_state.get('peak_bytes'),
                    import_rss_state.get('after_peak_bytes'),
                    after_cur,
                ) if isinstance(v, int) and v > 0
            ]
            import_rss_state['peak_bytes'] = max(peak_vals) if peak_vals else None
            r_scan = float(prep_timings.get('shard_scan_seconds', 0.0))
            r_imp = float(prep_timings.get('import_seconds', elapsed))
            shard_scan_seconds += r_scan
            import_seconds += r_imp
            round_timings.append({
                'round': len(round_timings) + 1,
                'mode': round_mode,
                'scan_mode': prep_timings.get('scan_mode', 'full'),
                'pending_shards': int(prep_timings.get('pending_shards', 0)),
                'relations_list_rewritten': bool(prep_timings.get('relations_list_rewritten', False)),
                'fb_cache': round_fb_cache,
                'fb_setup_seconds': round_fb_seconds,
                'shard_scan_seconds': r_scan,
                'import_seconds': r_imp,
            })
            return res_total, res_qnext

        total, qnext = run_prepare_round(
            round_mode=resolve_run_mode(),
            round_fb_cache=initial_fb_cache,
            round_fb_seconds=initial_fb_sec,
        )
        if args.postprocessor == 'msieve':
            from . import msieve
            if msieve_executable is None:
                from .gnfs import msieve_binary
                msieve_executable = msieve_binary()
            msieve_executable = Path(msieve_executable)
            if args.prepare_only:
                msieve.postprocess(args.work_dir, job, msieve_executable, args.threads,
                                   lock, prepare_only=True)
                summary = json.loads(metrics_path.read_text())
                apply_metrics(summary)
                atomic_json(metrics_path, summary)
        if args.prepare_only:
            return 0
        wanted = relation_target(job)
        if wanted:
            log_message(f'initial raw relation target={wanted} available={total}; filtering determines sufficiency')
        else:
            log_message(f'wide-input raw relation target=uncalibrated available={total}; filtering current sample')
        has_filtered = bool(previous_metrics.get('needs_more_rounds') or
                            (previous_metrics.get('phases') or {}).get('filter'))
        while (args.gpu_binary and total < wanted and
               (args.postprocessor == 'cado' or (auto_tiles and not has_filtered))):
            next_tile = next_tile_index(args.work_dir)
            if args.max_tiles and next_tile >= args.max_tiles:
                break
            # Native collection stops on actual accepted reports, not an extrapolated yield.
            collect_started = time.perf_counter()
            fb_info = collect(args, job, args.max_tiles, relation_count=wanted - total)
            collection_seconds += time.perf_counter() - collect_started
            c_fb_cache, c_fb_sec = record_fb_stats(fb_info)
            previous = total
            total, qnext = run_prepare_round(
                round_mode='warm' if c_fb_cache == 'hit' else resolve_run_mode(),
                round_fb_cache=c_fb_cache,
                round_fb_seconds=c_fb_sec,
            )
            if total <= previous:
                raise RuntimeError('GPU collection produced no new reports; q range may be exhausted')
        feedback_policy = FeedbackPolicy(mode=args.feedback_policy)
        feedback_store = FeedbackStore(args.work_dir, manifest=job['manifest'], policy=feedback_policy)
        while True:
            summary = {}
            prev_summary = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
            prev_filter_count = len((prev_summary.get('phases') or {}).get('filter') or [])
            filter_started = time.perf_counter()
            if args.postprocessor == 'msieve':
                factors, needs_more = msieve.postprocess(args.work_dir, job, msieve_executable,
                                                        args.threads, lock)
                summary_path = args.work_dir / 'filtering.json'
                summary = json.loads(summary_path.read_text())
                apply_metrics(summary)
            else:
                factors, needs_more = run_cado(cado_command(args, job, qnext),
                                               args.work_dir / 'finish.log', job['n'], lock)
                summary_path = metrics_path
                if metrics_path.exists():
                    summary = json.loads(metrics_path.read_text())
                    apply_metrics(summary)
            filter_elapsed = time.perf_counter() - filter_started
            filter_records = (summary.get('phases') or {}).get('filter') or []
            new_filter_count = len(filter_records)
            filter_ran = (
                args.postprocessor == 'cado'
                or needs_more
                or new_filter_count > prev_filter_count
                or not feedback_store.snapshots
            )
            if filter_ran:
                last_filter_sec = (
                    float(filter_records[-1].get('seconds', filter_elapsed) or 0.0)
                    if filter_records and isinstance(filter_records[-1], dict)
                    else filter_elapsed
                )
                tiles_now = _safe_tile_count(args.work_dir)
                dedup_mode = detect_dedup_mode(manifest=job['manifest'], relation_dir=args.relation_dir)
                snapshot = build_snapshot_from_summary(
                    summary,
                    round_index=feedback_store.next_round_index(),
                    backend=args.postprocessor,
                    dedup_mode=dedup_mode,
                    total_raw_fallback=total,
                    tiles_collected=tiles_now,
                    collection_seconds=collection_seconds,
                    filter_seconds=last_filter_sec,
                    needs_more=needs_more,
                )
                feedback_store.record_snapshot(snapshot)
            if summary or args.postprocessor == 'msieve':
                summary['feedback'] = feedback_store.to_summary_dict()
                atomic_json(summary_path, summary)
            if factors:
                if not all(1 < f < job['n'] for f in factors) or math.prod(factors) != job['n']:
                    raise RuntimeError('postprocessor factor verification failed')
                atomic_json(args.work_dir / 'factors.json', {
                    'n': str(job['n']), 'factors': list(map(str, factors)),
                    'product_verified': True, 'backend': args.postprocessor,
                    'source': 'Msieve computation' if args.postprocessor == 'msieve' else 'CADO-NFS computation',
                    'cado_image_id': image_id, 'imported_raw_reports': total,
                    'cado_backend': args.cado_backend if args.postprocessor == 'cado' else None,
                    'cado_gpus': args.cado_gpus if args.postprocessor == 'cado' and args.cado_backend == 'cognition' else None,
                    'cado_lingen': args.cado_lingen if args.postprocessor == 'cado' and args.cado_backend == 'cognition' else None,
                    'cado_mpi': args.cado_mpi if args.postprocessor == 'cado' and args.cado_backend == 'cognition' else None,
                    'manifest_sha256': hashlib.sha256(job['manifest'].encode()).hexdigest(),
                    'wall_seconds': time.monotonic() - started})
                log_message('factorization completed')
                print('factor ' + ' '.join(map(str, factors)), flush=True)
                return 0
            if not needs_more:
                raise RuntimeError('unexpected postprocessor state')
            if not args.gpu_binary:
                log_message('insufficient relations after filtering; no factors found')
                return 1
            next_tile = next_tile_index(args.work_dir)
            current_tiles = _safe_tile_count(args.work_dir) or next_tile
            if feedback_store.snapshots and feedback_store.snapshots[-1].tiles_collected == 0 and current_tiles > 0:
                latest_snap = feedback_store.snapshots[-1]
                latest_snap.tiles_collected = current_tiles
                latest_snap.distinct_per_tile = (
                    float(latest_snap.distinct_relations) / float(current_tiles)
                    if current_tiles > 0 else 0.0
                )
                feedback_store.save()
            use_adaptive = bool(auto_tiles and args.feedback_policy == 'adaptive')
            effective_policy = feedback_policy if use_adaptive else FeedbackPolicy(mode='legacy')
            latest_raw = feedback_store.snapshots[-1].raw_reports if feedback_store.snapshots else total
            base_raw = max(1, wanted, total, latest_raw)
            plan_min_batch = effective_policy.min_batch_relations
            plan_max_ratio = effective_policy.max_overshoot_ratio
            if use_adaptive and current_tiles > 0 and latest_raw > 0:
                raw_per_tile = latest_raw / float(current_tiles)
                has_delta = (
                    len(feedback_store.snapshots) >= 2
                    and feedback_store.snapshots[-2].needs_more
                    and feedback_store.snapshots[-1].tiles_collected > feedback_store.snapshots[-2].tiles_collected
                    and feedback_store.snapshots[-1].raw_reports > feedback_store.snapshots[-2].raw_reports
                )
                if has_delta:
                    delta_t = feedback_store.snapshots[-1].tiles_collected - feedback_store.snapshots[-2].tiles_collected
                    delta_r = feedback_store.snapshots[-1].raw_reports - feedback_store.snapshots[-2].raw_reports
                    raw_per_tile = delta_r / float(delta_t)
                cap_scale = effective_policy.max_tile_scale if has_delta else effective_policy.early_max_scale
                tile_min_raw = max(1, math.ceil(args.tiles_per_round * raw_per_tile))
                tile_max_raw = max(tile_min_raw, math.ceil(args.tiles_per_round * cap_scale * raw_per_tile))
                plan_min_batch = tile_min_raw
                plan_max_ratio = max(effective_policy.max_overshoot_ratio, tile_max_raw / float(base_raw))
            plan = compute_next_collection_plan(
                feedback_store.snapshots,
                current_raw_target=base_raw,
                min_batch_relations=plan_min_batch,
                max_overshoot_ratio=plan_max_ratio,
                policy=effective_policy,
                default_tiles=args.tiles_per_round,
            )
            feedback_store.record_decision(plan)
            if summary or args.postprocessor == 'msieve':
                summary['feedback'] = feedback_store.to_summary_dict()
                atomic_json(summary_path, summary)
            round_tiles = (
                plan.additional_tiles
                if (use_adaptive and plan.additional_tiles is not None)
                else args.tiles_per_round
            )
            if use_adaptive:
                log_message(
                    f'incremental sizing: policy={plan.policy_mode} strategy={plan.strategy} '
                    f'dup_rate={plan.effective_duplicate_rate:.4f} '
                    f'needed_distinct={plan.estimated_additional_distinct} '
                    f'needed_raw={plan.additional_raw_relations} '
                    f'distinct={feedback_store.snapshots[-1].distinct_relations} '
                    f'tiles={current_tiles} next_round_tiles={round_tiles}'
                )
            target = next_tile + round_tiles
            if args.max_tiles:
                target = min(target, args.max_tiles)
            if target <= next_tile:
                log_message('GPU tile budget exhausted; no factors found')
                return 1
            collect_started = time.perf_counter()
            fb_info = collect(args, job, target)
            collection_seconds += time.perf_counter() - collect_started
            c_fb_cache, c_fb_sec = record_fb_stats(fb_info)
            previous = total
            total, qnext = run_prepare_round(
                round_mode='warm' if c_fb_cache == 'hit' else resolve_run_mode(),
                min_tile_index=next_tile,
                max_tile_index=target,
                round_fb_cache=c_fb_cache,
                round_fb_seconds=c_fb_sec,
            )
            if total <= previous:
                raise RuntimeError('GPU collection produced no new reports; q range may be exhausted')
    finally:
        lock.release()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, sqlite3.Error, subprocess.SubprocessError) as error:
        log_message(f'error: {error}')
        sys.exit(2)
