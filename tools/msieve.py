"""Disk-backed exact relation input and native Msieve postprocessing."""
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

from .finish import _replace_file, atomic_json, log_message
from .bench import peak_rss


MAX_LINE_BYTES = 8191
MAX_RELATIONS = (1 << 32) - (1 << 28) - 1  # leave room for free relations
RELATION = re.compile(rb'(-?\d+),([1-9]\d*):([0-9a-f,]*):([0-9a-f,]*)\n')


def write_polynomial(path, job):
    if not 4 <= job['n'] or job['n'].bit_length() > 1024:
        raise ValueError('Msieve supports N of at most 1024 bits')
    if not 3 <= job['degree'] <= 8 or len(job['coefficients']) != job['degree'] + 1:
        raise ValueError('Msieve supports polynomial degree 3..8')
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


def checked_relation(raw):
    # Limit includes the newline consumed by fgets(LINE_BUF_SIZE).
    if len(raw) > MAX_LINE_BYTES or not raw.endswith(b'\n'):
        raise ValueError(f'Msieve relation exceeds {MAX_LINE_BYTES} bytes or is incomplete')
    match = RELATION.fullmatch(raw)
    if match is None:
        raise ValueError('invalid canonical Msieve relation (requires b > 0)')
    a, b = map(int, match.groups()[:2])
    if abs(a) >= 1 << 63 or b >= 1 << 64:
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


class ExactRelationStore:
    """Read each committed import bundle once, in a single SQLite transaction.

    uint64 b is an eight-byte big-endian BLOB; SQLite INTEGER is signed. The
    primary key therefore preserves every coordinate bit, including b > 2^63.
    Cache and temporary sorting memory do not grow with the relation count.
    """
    def __init__(self, work, manifest):
        self.work = work
        self.db = sqlite3.connect(work / 'msieve.sqlite3', timeout=30)
        try:
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA synchronous=FULL')
            self.db.execute('PRAGMA cache_size=-8192')
            self.db.execute('PRAGMA temp_store=FILE')
            self.db.executescript('''
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS relations (
                    a INTEGER NOT NULL, b BLOB NOT NULL, line TEXT NOT NULL,
                    PRIMARY KEY(a,b)) WITHOUT ROWID;
                CREATE TABLE IF NOT EXISTS imported (
                    path TEXT PRIMARY KEY, reports INTEGER NOT NULL);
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

    def import_bundle(self, path):
        # The readiness record and all keys commit together, including an empty
        # bundle. A killed writer leaves neither a partial bundle nor its count.
        with self.db:
            if self.db.execute('SELECT 1 FROM imported WHERE path=?', (path,)).fetchone():
                return
            count = 0
            with gzip.open(self.work / path, 'rb') as source:
                while raw := source.readline(MAX_LINE_BYTES + 1):
                    if raw.startswith(b'#'):
                        if len(raw) > MAX_LINE_BYTES:
                            raise ValueError('oversized import bundle comment')
                        continue
                    try:
                        a, b, line = checked_relation(raw)
                    except ValueError as error:
                        raise ValueError(f'{self.work / path}: relation {count+1}: {error}') from error
                    self.db.execute('INSERT OR IGNORE INTO relations VALUES (?,?,?)', (a, b, line))
                    count += 1
            self.db.execute('INSERT INTO imported VALUES (?,?)', (path, count))

    def update(self):
        # Cursor iteration avoids materializing inventory or relation lists.
        for path, in self.db.execute('''SELECT b.path FROM inventory.bundles b
                LEFT JOIN imported i ON i.path=b.path WHERE i.path IS NULL ORDER BY b.id'''):
            self.import_bundle(path)
        raw = self.db.execute('SELECT COALESCE(SUM(reports),0) FROM imported').fetchone()[0]
        distinct = self.db.execute('SELECT COUNT(*) FROM relations').fetchone()[0]
        if distinct > MAX_RELATIONS:
            raise ValueError(f'Msieve relation-ID capacity exceeded: {distinct}')
        return dict(raw_reports=raw, distinct_relations=distinct, duplicate_relations=raw-distinct)

    def publish(self, path, n):
        """Export in canonical numeric order, atomically, without rereading shards.

        Msieve appends free relations to its input. Rebuild from the database
        whenever filtering must start afresh; never ingest those free relations.
        """
        fd, name = tempfile.mkstemp(prefix='.relations-', dir=path.parent)
        tmp = Path(name)
        try:
            with os.fdopen(fd, 'w', encoding='ascii', newline='\n') as out:
                out.write(f'N {n}\n')
                for line, in self.db.execute('SELECT line FROM relations ORDER BY a,b'):
                    out.write(line)
            _replace_file(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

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
    result['needs_more_relations'] = bool(result.get('requested_additional'))
    matrices = re.findall(r'matrix is (\d+) x (\d+).*?with weight (\d+)', text)
    if matrices:
        result['matrices'] = [dict(rows=int(r), cols=int(c), nnz=int(w), excess=int(c)-int(r))
                              for r, c, w in matrices]
        result['matrix'] = result['matrices'][-1]
        result['excess'] = result['matrix']['excess']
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


def valid_checkpoint(directory):
    """Check the pinned VBITS=64 checkpoint framing and matrix dimensions.

    Provenance comes from the phase state: artifacts are removed before every
    fresh filter, and that state is bound to the executable and exact input.
    Msieve itself verifies the recovered vectors before continuing Lanczos.
    """
    checkpoint, matrix = directory / 'job.dat.chk', directory / 'job.dat.mat'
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


def postprocess(work, job, executable, threads, lock=None, prepare_only=False):
    directory = work / 'msieve'
    directory.mkdir(exist_ok=True)
    write_polynomial(directory / 'job.fb', job)
    began = time.perf_counter()
    store = ExactRelationStore(work, job['manifest'])
    try:
        counts = store.update()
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
            for key in ('matrix', 'matrices', 'excess', 'requested_additional'):
                summary.pop(key, None)
        summary.update(counts, identity=identity, product_verified=False)
        if not state['phases'].get('filter'):
            # Publish invalidation before touching any backend input/artifacts.
            state['artifacts'] = {}
            atomic_json(state_path, state)
            for path in directory.glob('job.dat*'):
                path.unlink()
            store.publish(directory / 'job.dat', job['n'])
        summary['dedup_seconds'] = summary.get('dedup_seconds', 0) + time.perf_counter()-began
        # This is the controller's lifetime peak, not an isolated phase peak.
        summary['controller_peak_rss_bytes'] = peak_rss()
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
        command = [str(executable), flag, '-z', '-s', 'job.dat', '-nf', 'job.fb', '-l', 'backend.log',
                   '-t', str(threads), '-v', str(job['n'])]
        log_message(f'Msieve phase={phase} flag={flag} threads={threads} log={log}')
        rc, seconds, peak = run_phase(command, directory, log, lock)
        text = log.read_text(encoding='utf-8')
        factors, parsed = parse_output(text)
        summary.update({k: v for k, v in parsed.items() if k != 'needs_more_relations'})
        if phase == 'filter':
            summary['needs_more_relations'] = parsed['needs_more_relations']
        record = dict(exit_code=rc, seconds=seconds, peak_rss_bytes=peak, flag=flag, log=str(log))
        summary['phases'].setdefault(phase, []).append(record)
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
            # LA rewrites cycles while building/reducing the matrix.
            for name in ('job.dat', 'job.dat.cyc', 'job.dat.dep'):
                path = directory / name
                if path.exists():
                    state['artifacts'][name] = file_hash(path)
            state['phases'][phase] = True
            atomic_json(state_path, state)
        else:
            factors = complete_factors(factors, job['n'])
            if not verified_factors(factors, job['n']):
                raise RuntimeError(f'Msieve returned no product-verified factors; see {log}')
            summary.update(product_verified=True, needs_more_relations=False)
            atomic_json(summary_path, summary)
            return factors, False
    raise RuntimeError('Msieve state has no unfinished phase')
