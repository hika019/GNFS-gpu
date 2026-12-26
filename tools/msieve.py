"""Disk-backed exact relation input and native Msieve postprocessing."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import subprocess
import tempfile
import time

from .feedback import parse_msieve_filter_log
from .finish import _replace_file, atomic_json, log_message
from .bench import peak_rss
try:
    from . import checkpoint as _checkpoint
except ImportError:
    _checkpoint = None
try:
    from . import la_backend as _la_backend
except ImportError:
    _la_backend = None


MAX_LINE_BYTES = 8191
MAX_RELATIONS = (1 << 32) - (1 << 28) - 1  # leave room for free relations
INGEST_BATCH_SIZE = 65536
COMMIT_BUNDLE_BATCH = 64
COMMIT_ROW_LIMIT = 500000
MAX_PARSE_WORKERS = 8
GZIP_READ_CHUNK_BYTES = 262144
EXPORT_FETCH_ROWS = 16384
CACHE_SIZE_KIB = 262144  # 256 MiB bounded SQLite page cache
MMAP_SIZE_BYTES = 268435456  # 256 MiB memory-mapped I/O window
HASH_CHUNK_BYTES = 1024 * 1024
_MAX_A = 1 << 63
_MAX_B = 1 << 64
_CANONICAL_PRIME = rb'(?:1[0-9a-f]{1,11}|[2-9a-f][0-9a-f]{0,11})'
_CANONICAL_SIDE = rb'(?:' + _CANONICAL_PRIME + rb'(?:,' + _CANONICAL_PRIME + rb')*)?'
_CANONICAL_RELATION = re.compile(
    rb'(0|-?[1-9][0-9]{0,18}),([1-9][0-9]{0,19}):(' + _CANONICAL_SIDE + rb'):(' + _CANONICAL_SIDE + rb')\n'
)
RELATION = re.compile(rb'(-?\d+),([1-9]\d*):([0-9a-f,]*):([0-9a-f,]*)\n')


def write_polynomial(path, job):
    if not 4 <= job['n'] or job['n'].bit_length() > 1024:
        raise ValueError('Msieve supports N of at most 1024 bits')
    if not 3 <= job['degree'] <= 8 or len(job['coefficients']) != job['degree'] + 1:
        raise ValueError('Msieve supports polynomial degree 3..8')
    if job['coefficients'][-1] <= 0:
        raise ValueError('Msieve requires positive leading algebraic coefficient')
    text = f'N {job["n"]}\nR0 {job["y0"]}\nR1 {job["y1"]}\n'
    text += ''.join(f'A{i} {c}\n' for i, c in enumerate(job['coefficients']))
    if path.exists():
        if path.read_text(encoding='ascii') != text:
            raise ValueError('Msieve work directory contains a different polynomial')
        return
    fd, name = tempfile.mkstemp(prefix='.job.fb-', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='ascii', newline='\n') as out:
            out.write(text)
        _replace_file(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _is_sorted_hex_tokens(side):
    """Return True iff canonical hex prime tokens in side are in non-decreasing order."""
    if b',' not in side:
        return True
    prev_len = 0
    prev_tok = b''
    for tok in side.split(b','):
        n = len(tok)
        if n < prev_len or (n == prev_len and tok < prev_tok):
            return False
        prev_len = n
        prev_tok = tok
    return True


def checked_relation(raw):
    # Limit includes the newline consumed by fgets(LINE_BUF_SIZE).
    if len(raw) > MAX_LINE_BYTES or not raw.endswith(b'\n'):
        raise ValueError(f'Msieve relation exceeds {MAX_LINE_BYTES} bytes or is incomplete')
    match = _CANONICAL_RELATION.fullmatch(raw)
    if match is not None:
        a_raw, b_raw, s0, s1 = match.groups()
        a = int(a_raw)
        b = int(b_raw)
        if a >= _MAX_A or a <= -_MAX_A or b >= _MAX_B:
            raise ValueError('Msieve requires |a| < 2^63 and 0 < b < 2^64')
        if _is_sorted_hex_tokens(s0) and _is_sorted_hex_tokens(s1):
            return a, b.to_bytes(8, 'big'), raw.decode('ascii')
    match = RELATION.fullmatch(raw)
    if match is None:
        raise ValueError('invalid canonical Msieve relation (requires b > 0)')
    a, b = map(int, match.groups()[:2])
    if a >= _MAX_A or a <= -_MAX_A or b >= _MAX_B:
        raise ValueError('Msieve requires |a| < 2^63 and 0 < b < 2^64')
    sides = []
    for side in match.groups()[2:]:
        try:
            primes = sorted(int(p, 16) for p in side.split(b',')) if side else []
        except ValueError as error:
            raise ValueError('invalid Msieve prime list') from error
        if any(p < 2 or p >= 1 << 48 for p in primes):
            raise ValueError('Msieve requires prime factors < 2^48 (and >= 2)')
        sides.append(','.join(f'{p:x}' for p in primes))
    line = f'{a},{b}:{sides[0]}:{sides[1]}\n'
    return a, b.to_bytes(8, 'big'), line


def _iter_bundle_lines(full_path):
    """Stream raw lines from a gzip bundle with bounded memory and line-length checks."""
    pending = b''
    with gzip.open(full_path, 'rb') as source:
        while True:
            chunk = source.read(GZIP_READ_CHUNK_BYTES)
            if not chunk:
                if pending:
                    yield pending
                break
            data = pending + chunk if pending else chunk
            parts = data.split(b'\n')
            pending = parts.pop()
            for part in parts:
                yield part + b'\n'
            if len(pending) > MAX_LINE_BYTES:
                yield pending
                pending = b''


def _parse_bundle(work, path):
    """Decompress and validate all relations in a single import bundle."""
    full_path = work / path
    rows = []
    count = 0
    for raw in _iter_bundle_lines(full_path):
        if raw.startswith(b'#'):
            if len(raw) > MAX_LINE_BYTES:
                raise ValueError('oversized import bundle comment')
            continue
        try:
            parsed = checked_relation(raw)
        except ValueError as error:
            raise ValueError(f'{full_path}: relation {count+1}: {error}') from error
        rows.append(parsed)
        count += 1
    return path, count, rows


class ExactRelationStore:
    """Read each committed import bundle once, in a single SQLite transaction.

    uint64 b is an eight-byte big-endian BLOB; SQLite INTEGER is signed. The
    primary key therefore preserves every coordinate bit, including b > 2^63.
    Cache, batching, and temporary sorting memory do not grow with the relation count.
    """
    def __init__(self, work, manifest):
        self.work = work
        self.db = sqlite3.connect(work / 'msieve.sqlite3', timeout=30)
        try:
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute(f'PRAGMA cache_size=-{CACHE_SIZE_KIB}')
            self.db.execute(f'PRAGMA mmap_size={MMAP_SIZE_BYTES}')
            self.db.execute('PRAGMA temp_store=FILE')
            self.db.executescript('''
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS relations (
                    a INTEGER NOT NULL, b BLOB NOT NULL, line TEXT NOT NULL,
                    PRIMARY KEY(a,b)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS imported (
                    path TEXT PRIMARY KEY, reports INTEGER NOT NULL);
                CREATE TABLE IF NOT EXISTS pending_export (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, line TEXT NOT NULL);
                CREATE TEMP TRIGGER IF NOT EXISTS _record_pending_export
                AFTER INSERT ON relations
                BEGIN
                    INSERT INTO pending_export(line) VALUES (NEW.line);
                END;
            ''')
            saved = self.db.execute("SELECT value FROM metadata WHERE key='manifest'").fetchone()
            if saved is not None and saved[0] != manifest:
                raise ValueError('exact relation store belongs to a different job')
            with self.db:
                self.db.execute('INSERT OR IGNORE INTO metadata VALUES (?,?)', ('manifest', manifest))
            self.db.execute('ATTACH DATABASE ? AS inventory', (str(work / 'imports.sqlite3'),))
        except BaseException:
            self.db.close()
            raise

    def _flush_batch(self, batch):
        if not batch:
            return
        # Sorting each bounded batch improves B-tree leaf locality on insert
        # and eliminates in-batch duplicates before touching SQLite.
        batch.sort()
        deduped = []
        prev_a = None
        prev_b = None
        for item in batch:
            a, b, _ = item
            if a == prev_a and b == prev_b:
                continue
            prev_a = a
            prev_b = b
            deduped.append(item)
        # TEMP TRIGGER _record_pending_export records newly inserted rows into
        # pending_export inside SQLite C code (skipped rows do not fire AFTER INSERT).
        self.db.executemany('INSERT OR IGNORE INTO relations VALUES (?,?,?)', deduped)
        batch.clear()

    def _import_bundle_in_tx(self, path, batch):
        if self.db.execute('SELECT 1 FROM imported WHERE path=?', (path,)).fetchone():
            return 0
        count = 0
        full_path = self.work / path
        for raw in _iter_bundle_lines(full_path):
            if raw.startswith(b'#'):
                if len(raw) > MAX_LINE_BYTES:
                    raise ValueError('oversized import bundle comment')
                continue
            try:
                parsed = checked_relation(raw)
            except ValueError as error:
                raise ValueError(f'{full_path}: relation {count+1}: {error}') from error
            batch.append(parsed)
            count += 1
            if len(batch) >= INGEST_BATCH_SIZE:
                self._flush_batch(batch)
        self.db.execute('INSERT INTO imported VALUES (?,?)', (path, count))
        return count

    def import_bundle(self, path):
        # The readiness record and all keys commit together, including an empty
        # bundle. A killed writer leaves neither a partial bundle nor its count.
        with self.db:
            batch = []
            self._import_bundle_in_tx(path, batch)
            self._flush_batch(batch)

    def _ingest_chunk_serial(self, pending):
        with self.db:
            batch = []
            rows_in_tx = 0
            for path in pending:
                rows_in_tx += self._import_bundle_in_tx(path, batch)
                if rows_in_tx >= COMMIT_ROW_LIMIT:
                    self._flush_batch(batch)
                    self.db.commit()
                    rows_in_tx = 0
            self._flush_batch(batch)

    def _ingest_chunk_parallel(self, pending, pool, max_in_flight):
        inflight = deque()
        pending_iter = iter(pending)
        for _ in range(max_in_flight):
            path = next(pending_iter, None)
            if path is None:
                break
            inflight.append(pool.submit(_parse_bundle, self.work, path))
        with self.db:
            batch = []
            rows_in_tx = 0
            try:
                while inflight:
                    future = inflight.popleft()
                    next_path = next(pending_iter, None)
                    if next_path is not None:
                        inflight.append(pool.submit(_parse_bundle, self.work, next_path))
                    path, count, rows = future.result()
                    if self.db.execute('SELECT 1 FROM imported WHERE path=?', (path,)).fetchone():
                        continue
                    batch_limit = INGEST_BATCH_SIZE
                    for start in range(0, len(rows), batch_limit):
                        batch.extend(rows[start:start + batch_limit])
                        if len(batch) >= batch_limit:
                            self._flush_batch(batch)
                    del rows
                    self.db.execute('INSERT INTO imported VALUES (?,?)', (path, count))
                    rows_in_tx += count
                    if rows_in_tx >= COMMIT_ROW_LIMIT:
                        self._flush_batch(batch)
                        self.db.commit()
                        rows_in_tx = 0
                self._flush_batch(batch)
            except BaseException:
                for future in inflight:
                    future.cancel()
                raise

    def update(self, threads=None):
        if threads is None:
            workers = min(os.cpu_count() or 1, MAX_PARSE_WORKERS)
        elif threads < 1:
            raise ValueError('threads must be positive')
        else:
            workers = min(threads, MAX_PARSE_WORKERS)
        # Fetch bounded slices of pending bundle paths so no read cursor remains
        # open across write transactions and memory stays bounded.
        pool = None
        try:
            while True:
                pending = [
                    row[0] for row in self.db.execute(
                        '''SELECT b.path FROM inventory.bundles b
                           LEFT JOIN imported i ON i.path=b.path
                           WHERE i.path IS NULL ORDER BY b.id LIMIT ?''',
                        (COMMIT_BUNDLE_BATCH,),
                    )
                ]
                if not pending:
                    break
                if workers <= 1 or len(pending) <= 1:
                    self._ingest_chunk_serial(pending)
                else:
                    if pool is None:
                        pool = ThreadPoolExecutor(max_workers=workers)
                    self._ingest_chunk_parallel(pending, pool, min(workers * 2, len(pending)))
        finally:
            if pool is not None:
                pool.shutdown(wait=True)
        raw = self.db.execute('SELECT COALESCE(SUM(reports),0) FROM imported').fetchone()[0]
        distinct = self.db.execute('SELECT COUNT(*) FROM relations').fetchone()[0]
        if distinct > MAX_RELATIONS:
            raise ValueError(f'Msieve relation-ID capacity exceeded: {distinct}')
        return dict(raw_reports=raw, distinct_relations=distinct, duplicate_relations=raw-distinct)

    def _get_export_meta(self):
        keys = ('job_dat_valid', 'job_dat_path', 'job_dat_n', 'job_dat_bytes', 'job_dat_sha256')
        rows = self.db.execute(
            f'SELECT key, value FROM metadata WHERE key IN ({",".join("?" * len(keys))})',
            keys).fetchall()
        return dict(rows)

    def _set_export_meta(self, path, n, byte_len, digest):
        resolved = str(Path(path).resolve())
        with self.db:
            self.db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)', (
                ('job_dat_valid', '1'),
                ('job_dat_path', resolved),
                ('job_dat_n', str(n)),
                ('job_dat_bytes', str(byte_len)),
                ('job_dat_sha256', digest),
            ))

    def _clear_export_valid(self):
        with self.db:
            self.db.execute("DELETE FROM metadata WHERE key='job_dat_valid'")

    def _verify_prefix_hash(self, path, expected_bytes, expected_sha256):
        """Stream-verify [0:expected_bytes] and return the running SHA-256 hasher on match."""
        try:
            if not path.is_file() or path.stat().st_size < expected_bytes:
                return None
            hasher = hashlib.sha256()
            remaining = expected_bytes
            with path.open('rb') as source:
                while remaining > 0:
                    chunk = source.read(min(HASH_CHUNK_BYTES, remaining))
                    if not chunk:
                        return None
                    hasher.update(chunk)
                    remaining -= len(chunk)
            if hasher.hexdigest() != expected_sha256:
                return None
            return hasher
        except OSError:
            return None

    def _publish_full(self, path, n):
        fd, name = tempfile.mkstemp(prefix='.relations-', dir=path.parent)
        tmp = Path(name)
        hasher = hashlib.sha256()
        byte_len = 0
        try:
            with os.fdopen(fd, 'wb') as out:
                header = f'N {n}\n'.encode('ascii')
                out.write(header)
                hasher.update(header)
                byte_len += len(header)
                cursor = self.db.execute('SELECT line FROM relations ORDER BY a,b')
                while rows := cursor.fetchmany(EXPORT_FETCH_ROWS):
                    data = ''.join(r[0] for r in rows).encode('ascii')
                    out.write(data)
                    hasher.update(data)
                    byte_len += len(data)
            _replace_file(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
        digest = hasher.hexdigest()
        resolved = str(Path(path).resolve())
        with self.db:
            self.db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)', (
                ('job_dat_valid', '1'),
                ('job_dat_path', resolved),
                ('job_dat_n', str(n)),
                ('job_dat_bytes', str(byte_len)),
                ('job_dat_sha256', digest),
            ))
            self.db.execute('DELETE FROM pending_export')

    def publish(self, path, n, incremental=False):
        """Export relations to path, atomically by default or incrementally when requested.

        Msieve appends free relations to its input. In incremental mode, the saved
        prefix digest and byte offset allow stripping appended free relations and
        appending only newly imported relations without rewriting the full file.
        Any mismatch or missing metadata falls back to a full atomic rebuild.
        """
        path = Path(path)
        if not incremental:
            self._publish_full(path, n)
            return
        meta = self._get_export_meta()
        resolved = str(path.resolve())
        if (meta.get('job_dat_valid') != '1' or
                meta.get('job_dat_path') != resolved or
                meta.get('job_dat_n') != str(n)):
            self._publish_full(path, n)
            return
        try:
            expected_bytes = int(meta['job_dat_bytes'])
            expected_sha256 = meta['job_dat_sha256']
        except (KeyError, ValueError):
            self._publish_full(path, n)
            return
        hasher = self._verify_prefix_hash(path, expected_bytes, expected_sha256)
        if hasher is None:
            self._publish_full(path, n)
            return
        file_size = path.stat().st_size
        max_seq = self.db.execute('SELECT COALESCE(MAX(seq), 0) FROM pending_export').fetchone()[0]
        if max_seq == 0 and file_size == expected_bytes:
            return
        # Invalidate export metadata before mutating job.dat in place so any crash
        # during truncate/append forces a clean full atomic rebuild on resume.
        self._clear_export_valid()
        byte_len = expected_bytes
        with path.open('r+b') as out:
            if file_size > expected_bytes:
                out.truncate(expected_bytes)
            if max_seq > 0:
                out.seek(expected_bytes)
                cursor = self.db.execute(
                    'SELECT line FROM pending_export WHERE seq <= ? ORDER BY seq', (max_seq,))
                while rows := cursor.fetchmany(EXPORT_FETCH_ROWS):
                    data = ''.join(r[0] for r in rows).encode('ascii')
                    out.write(data)
                    hasher.update(data)
                    byte_len += len(data)
            out.flush()
            os.fsync(out.fileno())
        digest = hasher.hexdigest()
        with self.db:
            self.db.executemany('INSERT OR REPLACE INTO metadata VALUES (?,?)', (
                ('job_dat_valid', '1'),
                ('job_dat_path', resolved),
                ('job_dat_n', str(n)),
                ('job_dat_bytes', str(byte_len)),
                ('job_dat_sha256', digest),
            ))
            if max_seq > 0:
                self.db.execute('DELETE FROM pending_export WHERE seq <= ?', (max_seq,))

    def close(self):
        self.db.close()


def parse_output(text):
    text = re.sub(r'^\[[^\]\r\n]+\] ', '', text, flags=re.M)
    result = {}
    patterns = {
        'requested_additional': r'filtering wants (\d+) more relations',
        'free_relations': r'added (\d+) free relations',
        'msieve_duplicates': r'found (\d+) duplicates and \d+ unique relations',
        'unique_relations_including_free': r'found \d+ duplicates and (\d+) unique relations',
    }
    for key, pattern in patterns.items():
        matches = re.findall(pattern, text)
        if matches:
            result[key] = int(matches[-1])
    parsed_filter = parse_msieve_filter_log(text)
    for key in ('singletons', 'cliques', 'purge_relations', 'purge_ideals',
                'purge_excess', 'target_excess', 'recommended_more',
                'matrix_rows', 'matrix_cols', 'matrix_nnz'):
        if parsed_filter.get(key) is not None:
            result[key] = parsed_filter[key]
    if 'requested_additional' not in result and parsed_filter.get('recommended_more'):
        result['requested_additional'] = parsed_filter['recommended_more']
    result['needs_more_relations'] = bool(result.get('requested_additional'))
    matrices = re.findall(r'matrix is (\d+) x (\d+).*?with weight (\d+)', text)
    if matrices:
        result['matrices'] = [dict(rows=int(r), cols=int(c), nnz=int(w), excess=int(c)-int(r))
                              for r, c, w in matrices]
        result['matrix'] = result['matrices'][-1]
        result['excess'] = result['matrix']['excess']
        result['matrix_rows'] = result['matrix']['rows']
        result['matrix_cols'] = result['matrix']['cols']
        result['matrix_nnz'] = result['matrix']['nnz']
        initial_nnz = result['matrices'][0]['nnz']
        reduced_nnz = result['matrices'][-1]['nnz']
        result['initial_matrix_nnz'] = initial_nnz
        result['reduced_matrix_nnz'] = reduced_nnz
        if initial_nnz > 0:
            result['fill_in_ratio'] = reduced_nnz / initial_nnz
    factors = [int(m[1]) for m in re.finditer(r'^p(?:rp)?\d+(?: factor)?:\s*(\d+)\s*$', text, re.M)]
    return factors, result


def verified_factors(factors, n):
    return len(factors) >= 2 and all(1 < f < n for f in factors) and math.prod(factors) == n


def complete_factors(factors, n):
    # In NFS-only mode Msieve's list starts empty; sqrt can report just the
    # divisor it discovered. Recover the complement by exact division of N.
    product = math.prod(factors)
    if factors and all(1 < f < n for f in factors) and 1 < product < n and n % product == 0:
        return factors + [n // product]
    return factors


def file_hash(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def _file_size(path):
    try:
        return int(path.stat().st_size) if path.is_file() else 0
    except OSError:
        return 0


def _dir_size(root):
    if not root.exists():
        return 0
    total = 0
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            try:
                total += (Path(dirpath) / fn).stat().st_size
            except OSError:
                pass
    return total


def _measure_disk_bytes(work, directory):
    sqlite_bytes = (
        _file_size(work / 'msieve.sqlite3') +
        _file_size(work / 'msieve.sqlite3-wal') +
        _file_size(work / 'msieve.sqlite3-shm')
    )
    return {
        'msieve_sqlite_bytes': sqlite_bytes,
        'job_dat_bytes': _file_size(directory / 'job.dat'),
        'matrix_bytes': _file_size(directory / 'job.dat.mat'),
        'checkpoint_bytes': _file_size(directory / 'job.dat.chk'),
        'workdir_bytes': _dir_size(work),
    }


def _current_peak_rss():
    value = peak_rss()
    if value is not None:
        return value
    if _la_backend is not None:
        return _la_backend.current_peak_rss_bytes()
    return None


def _env_positive_int(name):
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        val = int(raw)
        return val if val > 0 else None
    except ValueError:
        return None


def _publish_la_checkpoint_manifest(directory, state):
    mat_path = directory / 'job.dat.mat'
    chk_path = directory / 'job.dat.chk'
    if not mat_path.is_file() or not mat_path.stat().st_size:
        return
    mat_sha = file_hash(mat_path)
    state['la_matrix_sha256'] = mat_sha
    if not chk_path.is_file() or _checkpoint is None:
        return
    ok, _ = _checkpoint.validate_msieve_chk_binary_framing(chk_path, mat_path)
    if not ok:
        return
    try:
        with chk_path.open('rb') as source:
            _, _, iteration, _ = struct.unpack('<4I', source.read(16))
        _checkpoint.write_la_checkpoint_manifest(
            directory,
            stage='msieve_lanczos',
            matrix_path=mat_path,
            iteration=iteration,
            total_iterations=0,
            block_width=64,
            random_seed=0,
            vector_files=['job.dat.chk'],
            expected_matrix_sha256=mat_sha,
        )
    except (OSError, ValueError, struct.error):
        pass


def valid_checkpoint(directory):
    """Check VBITS=64 checkpoint framing, matrix hash binding, and LA manifest.

    Provenance comes from the phase state and LA checkpoint manifest: artifacts
    are removed before every fresh filter, and `-ncr` only resumes when matrix
    dimensions, binary framing, and recorded `job.dat.mat` SHA-256 all match.
    """
    checkpoint, matrix = directory / 'job.dat.chk', directory / 'job.dat.mat'
    if not checkpoint.is_file() or not matrix.is_file():
        return False
    state_path = directory / 'state.json'
    if state_path.is_file():
        try:
            saved_state = json.loads(state_path.read_text(encoding='utf-8'))
            expected_mat_sha = saved_state.get('la_matrix_sha256')
            if expected_mat_sha and file_hash(matrix) != expected_mat_sha:
                return False
        except (OSError, ValueError):
            pass
    if _checkpoint is not None:
        manifest_path = directory / _checkpoint.LA_MANIFEST_FILENAME
        if manifest_path.is_file():
            validation = _checkpoint.validate_la_checkpoint(
                directory,
                expected_stage='msieve_lanczos',
                expected_matrix_path=matrix,
                expected_block_width=64,
            )
            return validation.valid
        ok, _ = _checkpoint.validate_msieve_chk_binary_framing(checkpoint, matrix)
        return ok
    try:
        with checkpoint.open('rb') as source:
            n, solved, iteration, bits = struct.unpack('<4I', source.read(16))
            source.seek(16 + 7 * 64 * 8 + 64 * 4)
            dim, = struct.unpack('<I', source.read(4))
        with matrix.open('rb') as source:
            rows, dense, cols = struct.unpack('<3I', source.read(12))
        expected = 16 + 7 * 64 * 8 + 64 * 4 + 4 + 5 * n * 8
        return (bits == 64 and n == cols and 0 < dense <= rows <= cols and
                solved <= rows and iteration > 0 and dim <= 64 and checkpoint.stat().st_size == expected)
    except (OSError, struct.error):
        return False


def run_phase(command, directory, logfile, lock):
    started = time.perf_counter()
    with logfile.open('w', encoding='utf-8') as log:
        options = dict(cwd=directory, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding='utf-8', errors='replace')
        proc = lock.popen(command, **options) if lock else subprocess.Popen(command, **options)
        try:
            for line in proc.stdout:
                log_message(line, file=log)
            rc = proc.wait()
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
        finally:
            if lock:
                lock.child_done()
        peak = peak_rss(proc)
    return rc, time.perf_counter()-started, peak


def postprocess(work, job, executable, threads, lock=None, prepare_only=False,
                *, chk_interval=None, chk_stop_after=None):
    directory = work / 'msieve'
    directory.mkdir(exist_ok=True)
    write_polynomial(directory / 'job.fb', job)
    if chk_interval is None:
        chk_interval = _env_positive_int('GNFS_MSIEVE_CHK_INTERVAL')
    if chk_stop_after is None:
        chk_stop_after = _env_positive_int('GNFS_MSIEVE_CHK_STOP_AFTER')
    began = time.perf_counter()
    store = ExactRelationStore(work, job['manifest'])
    try:
        counts = store.update(threads=threads)
        state_path = directory / 'state.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        identity = dict(manifest=job['manifest'], distinct_relations=counts['distinct_relations'],
                        executable_sha256=file_hash(executable))
        if state.get('identity') != identity:
            state = dict(identity=identity, attempts=state.get('attempts', 0), phases={}, artifacts={})
        # Missing/changed completed artifacts invalidate all downstream work.
        for name, digest in state['artifacts'].items():
            path = directory / name
            if not path.is_file() or file_hash(path) != digest:
                state = dict(identity=identity, attempts=state['attempts'], phases={}, artifacts={})
                break
        summary_path = work / 'filtering.json'
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        if summary.get('backend') != 'msieve':
            summary = dict(backend='msieve', identity=identity, phases={}, needs_more_rounds=0)
        if summary.get('identity') != identity:
            for key in ('matrix', 'matrices', 'excess', 'requested_additional', 'recommended_more',
                        'singletons', 'cliques', 'purge_relations', 'purge_ideals', 'purge_excess',
                        'target_excess', 'matrix_rows', 'matrix_cols', 'matrix_nnz',
                        'initial_matrix_nnz', 'reduced_matrix_nnz', 'fill_in_ratio', 'la_verification'):
                summary.pop(key, None)
        summary.update(counts, identity=identity, product_verified=False)
        if not state['phases'].get('filter'):
            # Publish invalidation before touching any backend input/artifacts.
            state['artifacts'] = {}
            state.pop('la_matrix_sha256', None)
            atomic_json(state_path, state)
            for path in directory.glob('job.dat.*'):
                path.unlink()
            (directory / 'la_checkpoint_manifest.json').unlink(missing_ok=True)
            store.publish(directory / 'job.dat', job['n'], incremental=True)
        summary['dedup_seconds'] = summary.get('dedup_seconds', 0) + time.perf_counter()-began
        # Record isolated dedup/controller peak RSS and disk footprint.
        summary['dedup_peak_rss_bytes'] = _current_peak_rss()
        summary['controller_peak_rss_bytes'] = peak_rss()
        summary['disk_bytes'] = _measure_disk_bytes(work, directory)
        atomic_json(summary_path, summary)
        if prepare_only:
            return None, False
    finally:
        store.close()
    for phase, flag in (('filter', '-nc1'), ('la', '-nc2'), ('sqrt', '-nc3')):
        if state['phases'].get(phase):
            continue
        if phase == 'la' and valid_checkpoint(directory):
            flag = '-ncr'
        if phase == 'la':
            # Matrix construction rewrites cycles, including before a possible
            # interrupted Lanczos run. The untouched input and filter marker
            # still bind that run's matrix/checkpoint to this job.
            state['artifacts'].pop('job.dat.cyc', None)
        state['attempts'] += 1
        atomic_json(state_path, state)
        log = directory / f'{state["attempts"]:04d}-{phase}.log'
        # -z bypasses trial division/rho/ECM before NFS. Those could otherwise
        # factor a small fixture at random without running the requested phase.
        command = [str(executable), flag]
        if phase == 'la':
            la_args = []
            if chk_interval is not None and chk_interval > 0:
                la_args.append(f'chk_interval={int(chk_interval)}')
            if chk_stop_after is not None and chk_stop_after > 0:
                la_args.append(f'chk_stop_after={int(chk_stop_after)}')
            if la_args:
                command.append(','.join(la_args))
        command.extend(['-z', '-s', 'job.dat', '-nf', 'job.fb', '-l', 'backend.log',
                        '-t', str(threads), '-v', str(job['n'])])
        log_message(f'Msieve phase={phase} flag={flag} threads={threads} log={log}')
        rc, seconds, peak = run_phase(command, directory, log, lock)
        text = log.read_text(encoding='utf-8')
        factors, parsed = parse_output(text)
        summary.update({k: v for k, v in parsed.items() if k != 'needs_more_relations'})
        if phase == 'filter':
            summary['needs_more_relations'] = parsed['needs_more_relations']
        record = dict(exit_code=rc, seconds=seconds, peak_rss_bytes=peak, flag=flag, log=str(log))
        summary['phases'].setdefault(phase, []).append(record)
        summary['disk_bytes'] = _measure_disk_bytes(work, directory)
        if phase == 'la':
            _publish_la_checkpoint_manifest(directory, state)
            atomic_json(state_path, state)
        atomic_json(summary_path, summary)
        fatal = re.search(r'skipped \d+ relations|error[: ].*(?:reading relation|relation product is incorrect)',
                          text, re.I)
        # Individual dependencies can fail to yield an algebraic square root.
        # The final independently checked factor product decides sqrt success.
        if rc or fatal or (phase != 'sqrt' and re.search(r'error[: ]', text, re.I)):
            raise RuntimeError(f'Msieve {phase} failed (exit {rc}); see {log}')
        if phase == 'filter' and parsed.get('msieve_duplicates', 0):
            raise RuntimeError('Msieve discarded relations despite exact (a,b) dedup; '
                               f'possible truncated duplicate-key collision; see {log}')
        if phase == 'filter' and parsed['needs_more_relations']:
            summary.update(needs_more_relations=True, product_verified=False)
            summary['needs_more_rounds'] += 1
            atomic_json(summary_path, summary)
            log_message('Msieve needs_more_relations; collecting another round')
            return None, True
        artifact = {'filter': 'job.dat.cyc', 'la': 'job.dat.dep'}.get(phase)
        if artifact:
            path = directory / artifact
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f'Msieve {phase} produced no {artifact}; see {log}')
            if phase == 'la' and _la_backend is not None:
                mat_path = directory / 'job.dat.mat'
                if mat_path.is_file() and mat_path.stat().st_size:
                    try:
                        la_ver = _la_backend.verify_gf2_dependencies(mat_path, path)
                    except ValueError as error:
                        raise RuntimeError(
                            f'Msieve LA dependency GF(2) verification failed: {error}; see {log}'
                        ) from error
                    if not la_ver.get('syndrome_zero') or la_ver.get('nonzero_vectors', 0) <= 0:
                        raise RuntimeError(
                            f'Msieve LA produced invalid/zero dependencies: {la_ver}; see {log}'
                        )
                    summary['la_verification'] = la_ver
                    atomic_json(summary_path, summary)
            # LA rewrites cycles while building/reducing the matrix.
            for name in ('job.dat', 'job.dat.cyc', 'job.dat.mat', 'job.dat.dep'):
                artifact_path = directory / name
                if artifact_path.exists():
                    state['artifacts'][name] = file_hash(artifact_path)
            state['phases'][phase] = True
            atomic_json(state_path, state)
        else:
            factors = complete_factors(factors, job['n'])
            if not verified_factors(factors, job['n']):
                raise RuntimeError(f'Msieve returned no product-verified factors; see {log}')
            summary.update(product_verified=True, needs_more_relations=False)
            summary['disk_bytes'] = _measure_disk_bytes(work, directory)
            atomic_json(summary_path, summary)
            return factors, False
    raise RuntimeError('Msieve state has no unfinished phase')
