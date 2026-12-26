"""Linear algebra backend contracts, GF(2) verification, and pluggable solvers.

Implements the #29 LA backend separation & exchange contract:
  - Unified MatrixMetrics / LaSolveResult schema across backends
  - Msieve `.mat` reader & strict structural validator
  - Transposed CADO binary matrix exporter (`.bin` + `.rw.bin` + `.cw.bin`)
  - ADR-0003 `GNFSGF2M` v1 CSR binary matrix exporter/reader with FNV-1a checksum
  - Independent bit-sliced GF(2) nullspace verifier (`M * v == 0`, rank, nonzero count)
  - Pluggable backends sharing `LaBackend`:
      1. `NativeGaussOracle`   (pure-Python bit-packed GF(2) RREF reference solver)
      2. `MsieveLanczosBackend` (native Msieve `-nc2`/`-ncr` with checkpoint validation)
      3. `CadoBwcBackend`      (opt-in Docker CADO `bwc.pl` reference with peak RSS capture)

Standard library only.
"""
from __future__ import annotations

from array import array
import ctypes
from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator, Optional, Sequence
import uuid

try:
    from . import checkpoint as _checkpoint
except ImportError:  # pragma: no cover - fallback before BUILD.bazel dep wiring
    _checkpoint = None


GNFS_GF2M_MAGIC = b'GNFSGF2M'
GNFS_GF2M_VERSION = 1
_FNV1A_OFFSET_BASIS = 14695981039346656037
_FNV1A_PRIME = 1099511628211
_UINT64_MASK = (1 << 64) - 1
_DOCKER_MEM_UNITS = {
    'b': 1,
    'kib': 1024,
    'mib': 1024 ** 2,
    'gib': 1024 ** 3,
    'tib': 1024 ** 4,
    'kb': 1000,
    'mb': 1000 ** 2,
    'gb': 1000 ** 3,
    'tb': 1000 ** 4,
}


class _WinMemoryCounters(ctypes.Structure):
    _fields_ = [
        ('cb', ctypes.c_ulong),
        ('PageFaultCount', ctypes.c_ulong),
        ('PeakWorkingSetSize', ctypes.c_size_t),
        ('WorkingSetSize', ctypes.c_size_t),
        ('QuotaPeakPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPagedPoolUsage', ctypes.c_size_t),
        ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t),
        ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
        ('PagefileUsage', ctypes.c_size_t),
        ('PeakPagefileUsage', ctypes.c_size_t),
    ]


@dataclass
class MatrixMetrics:
    rows: int
    cols: int
    dense_rows: int
    initial_nnz: int
    reduced_nnz: int
    fill_in_ratio: float
    matrix_sha256: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class LaSolveResult:
    backend: str
    rows: int
    cols: int
    dense_rows: int
    initial_nnz: int
    reduced_nnz: int
    fill_in_ratio: float
    matrix_sha256: str
    dep_sha256: Optional[str]
    wall_seconds: float
    peak_rss_bytes: Optional[int]
    peak_vram_bytes: Optional[int]
    syndrome_zero: bool
    nonzero_vectors: int
    rank: int
    resumed: bool
    checkpoint_used: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def file_sha256(path: Path | str) -> str:
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def current_peak_rss_bytes() -> Optional[int]:
    """Return current process lifetime peak RSS in bytes (best-effort)."""
    if sys.platform == 'win32':
        counters = _WinMemoryCounters()
        counters.cb = ctypes.sizeof(_WinMemoryCounters)
        ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(
            ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(rss if sys.platform == 'darwin' else rss * 1024)
    except (ImportError, OSError):
        return None


def _child_peak_rss_windows(proc: subprocess.Popen[Any]) -> Optional[int]:
    handle = getattr(proc, '_handle', None)
    if not isinstance(handle, int):
        return None
    counters = _WinMemoryCounters()
    counters.cb = ctypes.sizeof(_WinMemoryCounters)
    ok = ctypes.windll.kernel32.K32GetProcessMemoryInfo(
        ctypes.c_void_p(int(handle)), ctypes.byref(counters), counters.cb
    )
    return int(counters.PeakWorkingSetSize) if ok else None


def run_process_logged(
    command: Sequence[str | Path],
    log_path: Path | str,
    *,
    cwd: Optional[Path | str] = None,
    timeout: Optional[float] = None,
    on_abort: Optional[Any] = None,
) -> tuple[int, float, Optional[int]]:
    """Run command logging merged stdout/stderr to log_path, capturing child peak RSS."""
    cmd = [str(part) for part in command]
    log = Path(log_path)
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    if sys.platform == 'win32':
        with log.open('wb') as out:
            proc = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT)
            try:
                rc = proc.wait(timeout=timeout)
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                if on_abort is not None:
                    on_abort()
                raise
            wall = time.perf_counter() - started
            peak = _child_peak_rss_windows(proc)
        return rc, wall, peak

    # POSIX: wait4 captures this exact child's ru_maxrss (KiB on Linux, bytes on macOS).
    with log.open('wb') as out:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT)
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        status = 0
        usage = None
        try:
            while True:
                pid, st, ru = os.wait4(proc.pid, os.WNOHANG if deadline is not None else 0)
                if pid == proc.pid:
                    status = st
                    usage = ru
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    if on_abort is not None:
                        on_abort()
                    raise subprocess.TimeoutExpired(cmd, timeout)
                time.sleep(0.01)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            if on_abort is not None:
                on_abort()
            raise
        wall = time.perf_counter() - started
        rc = os.waitstatus_to_exitcode(status)
        proc.returncode = rc
        peak = None
        if usage is not None:
            peak = int(usage.ru_maxrss if sys.platform == 'darwin' else usage.ru_maxrss * 1024)
        return rc, wall, peak


def _read_u32_words(source: Any, count: int) -> array:
    data = source.read(count * 4)
    if len(data) != count * 4:
        raise ValueError('truncated Msieve matrix')
    result = array('I')
    result.frombytes(data)
    if sys.byteorder != 'little':
        result.byteswap()
    return result


def iter_msieve_columns(path: Path | str) -> Iterator[Any]:
    """Stream r1136 Readme.nfs / common/lanczos/lanczos_io.c dump_matrix format.

    Yields `(rows, dense_rows, cols)` first, then one sorted list of row indices per column.
    """
    mat_path = Path(path)
    with mat_path.open('rb') as source:
        rows, dense, cols = _read_u32_words(source, 3)
        if not 0 <= dense <= rows or not rows or not cols:
            raise ValueError('invalid matrix dimensions')
        yield rows, dense, cols
        dense_words = (dense + 31) // 32
        for _ in range(cols):
            (weight,) = _read_u32_words(source, 1)
            if weight > rows - dense:
                raise ValueError('invalid sparse column weight')
            sparse = list(_read_u32_words(source, weight))
            if any(r < dense or r >= rows for r in sparse) or len(set(sparse)) != weight:
                raise ValueError('invalid sparse row index')
            for i, bits in enumerate(_read_u32_words(source, dense_words)):
                while bits:
                    bit = (bits & -bits).bit_length() - 1
                    row = 32 * i + bit
                    if row >= dense:
                        raise ValueError('nonzero dense padding')
                    sparse.append(row)
                    bits &= bits - 1
            yield sorted(sparse)
        if source.read(1):
            raise ValueError('trailing Msieve matrix bytes')


def read_msieve_matrix(path: Path | str) -> dict[str, Any]:
    """Read and validate an entire Msieve `.mat` file into memory."""
    mat_path = Path(path)
    iterator = iter_msieve_columns(mat_path)
    rows, dense_rows, cols = next(iterator)
    columns = list(iterator)
    nnz = sum(len(col) for col in columns)
    return {
        'rows': rows,
        'dense_rows': dense_rows,
        'cols': cols,
        'nnz': nnz,
        'columns': columns,
        'sha256': file_sha256(mat_path),
    }


def export_msieve_to_cado(source: Path | str, target: Path | str) -> dict[str, Any]:
    """Emit M^T as CADO binary rows; left dependencies are Msieve's M*x = 0.

    No row/column permutation or filtering is applied. Emits `.rw.bin` and `.cw.bin` sidecars.
    """
    src = Path(source)
    dst = Path(target)
    iterator = iter_msieve_columns(src)
    rows, dense, cols = next(iterator)
    nnz = 0
    col_weights = array('I', [0]) * rows
    with dst.open('wb') as output, dst.with_suffix('.rw.bin').open('wb') as weights:
        for indices in iterator:
            output.write(struct.pack('<I', len(indices)))
            weights.write(struct.pack('<I', len(indices)))
            for row in indices:
                col_weights[row] += 1
            values = array('I', indices)
            if sys.byteorder != 'little':
                values.byteswap()
            output.write(values.tobytes())
            nnz += len(indices)
    if sys.byteorder != 'little':
        col_weights.byteswap()
    dst.with_suffix('.cw.bin').write_bytes(col_weights.tobytes())
    return {
        'rows': rows,
        'cols': cols,
        'dense_rows': dense,
        'nnz': nnz,
        'msieve_sha256': file_sha256(src),
        'cado_transpose_sha256': file_sha256(dst),
    }


def verify_gf2_dependencies(mat_path: Path | str, dep_path: Path | str) -> dict[str, Any]:
    """Independently check every bit-sliced dependency vector against the original matrix.

    Raises ValueError on dimension mismatch, nonzero GF(2) syndrome, or all-zero vectors.
    """
    matrix = Path(mat_path)
    dependency = Path(dep_path)
    iterator = iter_msieve_columns(matrix)
    rows, _, cols = next(iterator)
    if dependency.stat().st_size != cols * 8:
        raise ValueError('dependency length differs from matrix columns')
    syndrome = array('Q', [0]) * rows
    pivots: dict[int, int] = {}
    active = 0
    with dependency.open('rb') as source:
        for indices in iterator:
            (value,) = struct.unpack('<Q', source.read(8))
            active |= value
            for row in indices:
                syndrome[row] ^= value
            while value:
                bit = value.bit_length() - 1
                if bit not in pivots:
                    pivots[bit] = value
                    break
                value ^= pivots[bit]
    if any(syndrome):
        raise ValueError('dependency has nonzero GF(2) syndrome')
    if not active:
        raise ValueError('all dependencies are zero')
    return {
        'nonzero_vectors': active.bit_count(),
        'rank': len(pivots),
        'syndrome_zero': True,
        'sha256': file_sha256(dependency),
    }


def _fnv1a64_update(h: int, data: bytes | memoryview) -> int:
    for byte in data:
        h = ((h ^ byte) * _FNV1A_PRIME) & _UINT64_MASK
    return h


def export_gnfs_gf2m(mat_path: Path | str, out_path: Path | str) -> dict[str, Any]:
    """Convert Msieve `.mat` (column-major) into ADR-0003 `GNFSGF2M` v1 CSR binary format.

    Wire layout matches `gnfs::GF2SparseMatrix` in `src/stage_contracts.hpp`:
      - 8B magic `GNFSGF2M`
      - uint32 version (1), uint32 flags (0)
      - uint64 num_rows, uint64 num_cols, uint64 nnz
      - (num_rows + 1) uint64 row_offsets
      - nnz uint64 col_indices (strictly sorted unique per row)
      - uint64 FNV-1a 64-bit integrity trailer over all preceding bytes
    """
    src = Path(mat_path)
    dst = Path(out_path)
    iterator = iter_msieve_columns(src)
    rows, dense, cols = next(iterator)
    row_cols: list[list[int]] = [[] for _ in range(rows)]
    nnz = 0
    for col_idx, indices in enumerate(iterator):
        for r in indices:
            row_cols[r].append(col_idx)
        nnz += len(indices)

    row_offsets = array('Q')
    col_indices = array('Q')
    offset = 0
    row_offsets.append(0)
    for rlist in row_cols:
        col_indices.extend(rlist)
        offset += len(rlist)
        row_offsets.append(offset)

    header = struct.pack('<8sIIQQQ', GNFS_GF2M_MAGIC, GNFS_GF2M_VERSION, 0, rows, cols, nnz)
    if sys.byteorder != 'little':
        row_offsets.byteswap()
        col_indices.byteswap()
    off_bytes = row_offsets.tobytes()
    col_bytes = col_indices.tobytes()

    tag = _FNV1A_OFFSET_BASIS
    tag = _fnv1a64_update(tag, header)
    tag = _fnv1a64_update(tag, off_bytes)
    tag = _fnv1a64_update(tag, col_bytes)
    trailer = struct.pack('<Q', tag)

    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open('wb') as out:
        out.write(header)
        out.write(off_bytes)
        out.write(col_bytes)
        out.write(trailer)

    return {
        'rows': rows,
        'cols': cols,
        'dense_rows': dense,
        'nnz': nnz,
        'fnv1a_tag': tag,
        'sha256': file_sha256(dst),
    }


def read_gnfs_gf2m(path: Path | str) -> dict[str, Any]:
    """Read and validate an ADR-0003 `GNFSGF2M` v1 binary matrix file."""
    data = Path(path).read_bytes()
    if len(data) < 48:
        raise ValueError('GNFSGF2M file shorter than header + trailer')
    magic, version, flags, num_rows, num_cols, nnz = struct.unpack('<8sIIQQQ', data[:40])
    if magic != GNFS_GF2M_MAGIC:
        raise ValueError('GNFSGF2M invalid magic bytes')
    if version != GNFS_GF2M_VERSION:
        raise ValueError(f'GNFSGF2M unsupported format version: {version}')
    if flags != 0:
        raise ValueError(f'GNFSGF2M unsupported non-zero flags: {flags}')

    expected_len = 40 + (num_rows + 1 + nnz) * 8 + 8
    if len(data) != expected_len:
        raise ValueError(f'GNFSGF2M byte length {len(data)} != expected {expected_len}')

    computed_tag = _fnv1a64_update(_FNV1A_OFFSET_BASIS, memoryview(data)[:-8])
    (stored_tag,) = struct.unpack('<Q', data[-8:])
    if computed_tag != stored_tag:
        raise ValueError(f'GNFSGF2M FNV-1a checksum mismatch: {computed_tag:#x} != {stored_tag:#x}')

    off_end = 40 + (num_rows + 1) * 8
    row_offsets = array('Q')
    row_offsets.frombytes(data[40:off_end])
    col_indices = array('Q')
    col_indices.frombytes(data[off_end:-8])
    if sys.byteorder != 'little':
        row_offsets.byteswap()
        col_indices.byteswap()

    if row_offsets[0] != 0 or row_offsets[-1] != nnz:
        raise ValueError('GNFSGF2M row_offsets boundary mismatch')
    for r in range(num_rows):
        start = row_offsets[r]
        end = row_offsets[r + 1]
        if start > end or end > nnz:
            raise ValueError('GNFSGF2M non-monotonic row_offsets')
        prev = -1
        for k in range(start, end):
            c = col_indices[k]
            if c >= num_cols:
                raise ValueError('GNFSGF2M column index out of bounds')
            if c <= prev:
                raise ValueError('GNFSGF2M row column indices must be strictly sorted and unique')
            prev = c

    return {
        'rows': num_rows,
        'cols': num_cols,
        'nnz': nnz,
        'row_offsets': list(row_offsets),
        'col_indices': list(col_indices),
        'fnv1a_tag': stored_tag,
    }


def _validate_msieve_chk_fallback(checkpoint_path: Path, matrix_path: Path) -> tuple[bool, str]:
    try:
        with checkpoint_path.open('rb') as src:
            hdr = src.read(16)
            if len(hdr) != 16:
                return False, 'msieve checkpoint header truncated'
            n, solved, iteration, bits = struct.unpack('<4I', hdr)
            src.seek(16 + 7 * 64 * 8 + 64 * 4)
            dim_raw = src.read(4)
            if len(dim_raw) != 4:
                return False, 'msieve checkpoint dimension field truncated'
            (dim,) = struct.unpack('<I', dim_raw)
        with matrix_path.open('rb') as src:
            mat_hdr = src.read(12)
            if len(mat_hdr) != 12:
                return False, 'msieve matrix header truncated'
            rows, dense, cols = struct.unpack('<3I', mat_hdr)
        expected = 16 + 7 * 64 * 8 + 64 * 4 + 4 + 5 * n * 8
        if (bits == 64 and n == cols and 0 < dense <= rows <= cols and
                solved <= rows and iteration > 0 and dim <= 64 and
                checkpoint_path.stat().st_size == expected):
            return True, 'ok'
        return False, 'msieve checkpoint framing mismatch'
    except (OSError, struct.error) as error:
        return False, str(error)


def validate_msieve_checkpoint(directory: Path | str) -> tuple[bool, str]:
    """Validate `job.dat.chk` binary framing and optional LA checkpoint manifest."""
    cdir = Path(directory)
    chk_path = cdir / 'job.dat.chk'
    mat_path = cdir / 'job.dat.mat'
    if not chk_path.is_file() or not mat_path.is_file():
        return False, 'missing job.dat.chk or job.dat.mat'
    if _checkpoint is not None:
        manifest_path = cdir / _checkpoint.LA_MANIFEST_FILENAME
        if manifest_path.is_file():
            validation = _checkpoint.validate_la_checkpoint(
                cdir,
                expected_stage='msieve_lanczos',
                expected_matrix_path=mat_path,
                expected_block_width=64,
            )
            if not validation.valid:
                return False, '; '.join(validation.reasons)
            return True, 'ok'
        return _checkpoint.validate_msieve_chk_binary_framing(chk_path, mat_path)
    return _validate_msieve_chk_fallback(chk_path, mat_path)


def read_msieve_chk_header(checkpoint_path: Path | str) -> dict[str, int]:
    with Path(checkpoint_path).open('rb') as src:
        n, solved, iteration, bits = struct.unpack('<4I', src.read(16))
        src.seek(16 + 7 * 64 * 8 + 64 * 4)
        (dim,) = struct.unpack('<I', src.read(4))
    return {'n': n, 'dim_solved': solved, 'iteration': iteration, 'vbits': bits, 'dim1': dim}


def parse_msieve_matrix_weights(log_text: str) -> dict[str, Optional[int]]:
    """Extract initial vs reduced matrix dimensions and nnz from Msieve LA log text."""
    clean = re.sub(r'^\[[^\]\r\n]+\] ', '', log_text, flags=re.M)
    matches = re.findall(r'matrix is (\d+) x (\d+).*?with weight (\d+)', clean)
    if not matches:
        return {'initial_nnz': None, 'reduced_nnz': None, 'rows': None, 'cols': None}
    first = matches[0]
    last = matches[-1]
    return {
        'initial_nnz': int(first[2]),
        'reduced_nnz': int(last[2]),
        'rows': int(last[0]),
        'cols': int(last[1]),
    }


def _parse_docker_mem_bytes(text: str) -> Optional[int]:
    """Parse docker stats MemUsage prefix like '123.4MiB / 31.2GiB' -> bytes."""
    used = text.split('/', 1)[0].strip()
    m = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)\s*([A-Za-z]+)', used)
    if not m:
        return None
    factor = _DOCKER_MEM_UNITS.get(m.group(2).lower())
    if factor is None:
        return None
    return int(float(m.group(1)) * factor)


def stop_docker_container(name: str) -> None:
    try:
        subprocess.run(
            ['docker', 'stop', '-t', '2', name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        pass


class DockerPeakMemoryPoller:
    """Best-effort background poller for container peak RSS via `docker stats`."""

    def __init__(self, container_name: str, interval: float = 0.25) -> None:
        self.container_name = container_name
        self.interval = interval
        self.peak_bytes: Optional[int] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ['docker', 'stats', '--no-stream', '--format', '{{.MemUsage}}', self.container_name],
                    stderr=subprocess.DEVNULL,
                    text=True,
                    timeout=5,
                ).strip()
                val = _parse_docker_mem_bytes(out)
                if val is not None:
                    self.peak_bytes = val if self.peak_bytes is None else max(self.peak_bytes, val)
            except (OSError, subprocess.SubprocessError):
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> 'DockerPeakMemoryPoller':
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)


class LaBackend:
    """Common interface for pluggable GF(2) linear algebra solvers."""

    name: str = 'abstract'

    def solve(self, matrix_path: Path | str, dep_path: Path | str, **kwargs: Any) -> LaSolveResult:
        raise NotImplementedError


class NativeGaussOracle(LaBackend):
    """Pure-Python bit-packed GF(2) RREF solver for small/medium reference matrices."""

    name = 'native_gauss_oracle'

    def __init__(self, max_cols: int = 8192, max_vectors: int = 64) -> None:
        if max_cols < 1 or not (1 <= max_vectors <= 64):
            raise ValueError('max_cols must be >= 1 and max_vectors in [1, 64]')
        self.max_cols = max_cols
        self.max_vectors = max_vectors

    def solve(self, matrix_path: Path | str, dep_path: Path | str, **kwargs: Any) -> LaSolveResult:
        started = time.perf_counter()
        mat = Path(matrix_path)
        dep = Path(dep_path)
        info = read_msieve_matrix(mat)
        rows = info['rows']
        dense_rows = info['dense_rows']
        cols = info['cols']
        initial_nnz = info['nnz']
        if cols > self.max_cols:
            raise ValueError(
                f'NativeGaussOracle supports at most {self.max_cols} columns (got {cols})'
            )

        # Build row bitmasks (bit c = M[r, c]).
        row_masks = [0] * rows
        for c, col_rows in enumerate(info['columns']):
            bit = 1 << c
            for r in col_rows:
                row_masks[r] ^= bit

        # Forward elimination using lowest set bit as pivot column.
        pivots: dict[int, int] = {}
        for mask in row_masks:
            while mask:
                pcol = (mask & -mask).bit_length() - 1
                pivot_row = pivots.get(pcol)
                if pivot_row is None:
                    pivots[pcol] = mask
                    break
                mask ^= pivot_row

        # Back-substitution to Reduced Row Echelon Form (RREF).
        sorted_pivots = sorted(pivots.keys())
        for idx in range(len(sorted_pivots) - 1, -1, -1):
            pcol = sorted_pivots[idx]
            prow = pivots[pcol]
            pbit = 1 << pcol
            for earlier_idx in range(idx):
                qcol = sorted_pivots[earlier_idx]
                qrow = pivots[qcol]
                if qrow & pbit:
                    pivots[qcol] = qrow ^ prow

        reduced_nnz = sum(mask.bit_count() for mask in pivots.values())
        fill_in_ratio = (reduced_nnz / initial_nnz) if initial_nnz > 0 else 0.0

        free_cols = [c for c in range(cols) if c not in pivots]
        if not free_cols:
            raise ValueError('matrix has trivial GF(2) nullspace (rank == cols)')

        selected_free = free_cols[: self.max_vectors]
        dep_words = [0] * cols
        for k, fcol in enumerate(selected_free):
            vec_bit = 1 << k
            dep_words[fcol] |= vec_bit
            for pcol, prow in pivots.items():
                if (prow >> fcol) & 1:
                    dep_words[pcol] |= vec_bit

        dep.parent.mkdir(parents=True, exist_ok=True)
        dep.write_bytes(struct.pack(f'<{cols}Q', *dep_words))
        wall = time.perf_counter() - started
        verified = verify_gf2_dependencies(mat, dep)

        return LaSolveResult(
            backend=self.name,
            rows=rows,
            cols=cols,
            dense_rows=dense_rows,
            initial_nnz=initial_nnz,
            reduced_nnz=reduced_nnz,
            fill_in_ratio=fill_in_ratio,
            matrix_sha256=info['sha256'],
            dep_sha256=verified['sha256'],
            wall_seconds=wall,
            peak_rss_bytes=current_peak_rss_bytes(),
            peak_vram_bytes=None,
            syndrome_zero=verified['syndrome_zero'],
            nonzero_vectors=verified['nonzero_vectors'],
            rank=verified['rank'],
            resumed=False,
            checkpoint_used=False,
        )


class MsieveLanczosBackend(LaBackend):
    """Native Msieve Block Lanczos backend (`-nc2` / `-ncr`) with checkpoint validation."""

    name = 'msieve_lanczos'

    def __init__(
        self,
        executable: Path | str,
        n: int,
        *,
        threads: int = 1,
        skip_matbuild: bool = False,
        chk_interval: Optional[int] = None,
        chk_stop_after: Optional[int] = None,
        allow_resume: bool = True,
        timeout: Optional[float] = None,
    ) -> None:
        self.executable = Path(executable).resolve()
        self.n = int(n)
        self.threads = int(threads)
        self.skip_matbuild = bool(skip_matbuild)
        self.chk_interval = chk_interval
        self.chk_stop_after = chk_stop_after
        self.allow_resume = bool(allow_resume)
        self.timeout = timeout

    def _build_nfs_args(self, *, resuming: bool) -> Optional[str]:
        parts: list[str] = []
        if self.skip_matbuild and not resuming:
            parts.append('skip_matbuild=1')
        if self.chk_interval is not None and self.chk_interval > 0:
            parts.append(f'chk_interval={int(self.chk_interval)}')
        if self.chk_stop_after is not None and self.chk_stop_after > 0:
            parts.append(f'chk_stop_after={int(self.chk_stop_after)}')
        return ','.join(parts) if parts else None

    def solve(
        self,
        matrix_path: Path | str,
        dep_path: Path | str,
        *,
        workdir: Optional[Path | str] = None,
        logfile: Optional[Path | str] = None,
        **kwargs: Any,
    ) -> LaSolveResult:
        mat = Path(matrix_path)
        dep = Path(dep_path)
        cwd = Path(workdir) if workdir is not None else mat.parent
        log = Path(logfile) if logfile is not None else (cwd / 'la_msieve.log')

        chk_path = cwd / 'job.dat.chk'
        resumed = False
        checkpoint_used = False
        if self.allow_resume and chk_path.is_file():
            ok, reason = validate_msieve_checkpoint(cwd)
            if not ok:
                raise ValueError(f'refusing to resume invalid Msieve LA checkpoint: {reason}')
            resumed = True
            checkpoint_used = True

        flag = '-ncr' if resumed else '-nc2'
        command: list[str] = [str(self.executable), flag]
        nfs_args = self._build_nfs_args(resuming=resumed)
        if nfs_args:
            command.append(nfs_args)
        command.extend([
            '-z', '-s', 'job.dat', '-nf', 'job.fb', '-l', 'backend.log',
            '-t', str(self.threads), '-v', str(self.n),
        ])

        rc, wall, peak = run_process_logged(command, log, cwd=cwd, timeout=self.timeout)
        log_text = log.read_text(encoding='utf-8', errors='replace')
        if rc != 0:
            raise RuntimeError(f'Msieve LA ({flag}) exited {rc}; see {log}')

        if not mat.is_file():
            raise RuntimeError(f'Msieve LA did not leave {mat}; see {log}')

        iterator = iter_msieve_columns(mat)
        rows, dense_rows, cols = next(iterator)
        mat_nnz = sum(len(col) for col in iterator)
        mat_sha = file_sha256(mat)

        parsed_weights = parse_msieve_matrix_weights(log_text)
        initial_nnz = parsed_weights['initial_nnz'] or mat_nnz
        reduced_nnz = parsed_weights['reduced_nnz'] or mat_nnz
        fill_in_ratio = (reduced_nnz / initial_nnz) if initial_nnz > 0 else 1.0

        # If chk_stop_after intentionally interrupted Lanczos, publish manifest & return partial result.
        if chk_path.is_file():
            checkpoint_used = True
            if _checkpoint is not None:
                ok_chk, _ = _checkpoint.validate_msieve_chk_binary_framing(chk_path, mat)
                if ok_chk:
                    hdr = read_msieve_chk_header(chk_path)
                    _checkpoint.write_la_checkpoint_manifest(
                        cwd,
                        stage='msieve_lanczos',
                        matrix_path=mat,
                        iteration=hdr['iteration'],
                        total_iterations=0,
                        block_width=64,
                        random_seed=0,
                        vector_files=['job.dat.chk'],
                        expected_matrix_sha256=mat_sha,
                    )

        produced_dep = cwd / 'job.dat.dep'
        if not produced_dep.is_file() or not produced_dep.stat().st_size:
            if self.chk_stop_after is not None and self.chk_stop_after > 0:
                return LaSolveResult(
                    backend=self.name,
                    rows=rows,
                    cols=cols,
                    dense_rows=dense_rows,
                    initial_nnz=initial_nnz,
                    reduced_nnz=reduced_nnz,
                    fill_in_ratio=fill_in_ratio,
                    matrix_sha256=mat_sha,
                    dep_sha256=None,
                    wall_seconds=wall,
                    peak_rss_bytes=peak,
                    peak_vram_bytes=None,
                    syndrome_zero=False,
                    nonzero_vectors=0,
                    rank=0,
                    resumed=resumed,
                    checkpoint_used=checkpoint_used,
                )
            raise RuntimeError(f'Msieve LA produced no dependency file {produced_dep}; see {log}')

        if dep.resolve() != produced_dep.resolve():
            dep.parent.mkdir(parents=True, exist_ok=True)
            dep.write_bytes(produced_dep.read_bytes())

        verified = verify_gf2_dependencies(mat, dep)
        return LaSolveResult(
            backend=self.name,
            rows=rows,
            cols=cols,
            dense_rows=dense_rows,
            initial_nnz=initial_nnz,
            reduced_nnz=reduced_nnz,
            fill_in_ratio=fill_in_ratio,
            matrix_sha256=mat_sha,
            dep_sha256=verified['sha256'],
            wall_seconds=wall,
            peak_rss_bytes=peak,
            peak_vram_bytes=None,
            syndrome_zero=verified['syndrome_zero'],
            nonzero_vectors=verified['nonzero_vectors'],
            rank=verified['rank'],
            resumed=resumed,
            checkpoint_used=checkpoint_used,
        )


def _read_cgroup_peak_file(path: Path) -> Optional[int]:
    try:
        raw = path.read_text(encoding='utf-8').strip()
        if raw.isdigit():
            val = int(raw)
            return val if val > 0 else None
    except OSError:
        pass
    return None


class CadoBwcBackend(LaBackend):
    """Opt-in Docker CADO-NFS `bwc.pl` reference backend on an exported transposed matrix."""

    name = 'cado_bwc'

    def __init__(
        self,
        image: str = 'cado-nfs-local',
        *,
        threads: int = 2,
        timeout: int = 600,
        seed: int = 42,
        bwc_path: str = '/cado/build/buildkitsandbox/linalg/bwc/bwc.pl',
        extra_docker_args: Optional[Sequence[str]] = None,
    ) -> None:
        self.image = image
        self.threads = int(threads)
        self.timeout = int(timeout)
        self.seed = int(seed)
        self.bwc_path = bwc_path
        self.extra_docker_args = list(extra_docker_args or ())

    def solve(
        self,
        matrix_path: Path | str,
        dep_path: Path | str,
        *,
        workdir: Optional[Path | str] = None,
        logfile: Optional[Path | str] = None,
        matrix_bin: Optional[Path | str] = None,
        export_info: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> LaSolveResult:
        mat = Path(matrix_path).resolve()
        dep = Path(dep_path).resolve()
        trial = Path(workdir).resolve() if workdir is not None else dep.parent.resolve()
        trial.mkdir(parents=True, exist_ok=True)
        log = Path(logfile) if logfile is not None else (trial / 'bwc.log')

        if matrix_bin is None:
            matrix_bin = trial / 'matrix.bin'
        else:
            matrix_bin = Path(matrix_bin).resolve()
        if export_info is None:
            export_info = export_msieve_to_cado(mat, matrix_bin)

        container = 'gnfs-bwc-' + uuid.uuid4().hex[:12]
        peak_file = trial / '.bwc_peak_rss.txt'
        peak_file.unlink(missing_ok=True)

        # Wrapper inside container captures exact cgroup v2/v1 memory peak before exit.
        bwc_args = (
            f'"{self.bwc_path}" :complete matrix=/work/{matrix_bin.name} '
            f'wdir=/work/bwc nullspace=left m=64 n=64 solutions=0-64 '
            f'thr=1x{self.threads} seed={self.seed} interleaving=0'
        )
        shell_cmd = (
            f'{bwc_args}; rc=$?; '
            'if [ -r /sys/fs/cgroup/memory.peak ]; then '
            '  cat /sys/fs/cgroup/memory.peak > /work/.bwc_peak_rss.txt 2>/dev/null || true; '
            'elif [ -r /sys/fs/cgroup/memory/memory.max_usage_in_bytes ]; then '
            '  cat /sys/fs/cgroup/memory/memory.max_usage_in_bytes > /work/.bwc_peak_rss.txt 2>/dev/null || true; '
            'fi; exit $rc'
        )
        command = [
            'docker', 'run', '--rm', '--hostname', 'buildkitsandbox',
            '--name', container,
            '--mount', f'type=bind,src={trial},dst=/work',
            *self.extra_docker_args,
            '--entrypoint', '/bin/sh',
            self.image, '-c', shell_cmd,
        ]

        with DockerPeakMemoryPoller(container) as poller:
            rc, wall, _ = run_process_logged(
                command,
                log,
                timeout=self.timeout,
                on_abort=lambda: stop_docker_container(container),
            )
        if rc != 0:
            raise RuntimeError(f'CADO bwc.pl exited {rc}; see {log}')

        cgroup_peak = _read_cgroup_peak_file(peak_file)
        peak_rss = cgroup_peak if cgroup_peak is not None else poller.peak_bytes
        peak_file.unlink(missing_ok=True)

        solution = trial / 'bwc' / 'W.sols0-64'
        if not solution.is_file():
            alt_solution = trial / 'bwc' / 'W'
            if alt_solution.is_file():
                solution = alt_solution
        if not solution.is_file():
            raise RuntimeError(f'CADO bwc.pl produced no solution file {solution}; see {log}')
        if dep != solution.resolve():
            dep.parent.mkdir(parents=True, exist_ok=True)
            dep.write_bytes(solution.read_bytes())

        verified = verify_gf2_dependencies(mat, dep)
        nnz = int(export_info['nnz'])
        return LaSolveResult(
            backend=self.name,
            rows=int(export_info['rows']),
            cols=int(export_info['cols']),
            dense_rows=int(export_info['dense_rows']),
            initial_nnz=nnz,
            reduced_nnz=nnz,
            fill_in_ratio=1.0,
            matrix_sha256=export_info['msieve_sha256'],
            dep_sha256=verified['sha256'],
            wall_seconds=wall,
            peak_rss_bytes=peak_rss,
            peak_vram_bytes=None,
            syndrome_zero=verified['syndrome_zero'],
            nonzero_vectors=verified['nonzero_vectors'],
            rank=verified['rank'],
            resumed=False,
            checkpoint_used=False,
        )
