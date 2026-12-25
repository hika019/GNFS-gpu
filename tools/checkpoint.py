"""Long-running checkpointing, versioned job manifest, preflight resource checks,
atomic publish, LA Krylov/Mksol/Msieve resume validation, and shard recovery.

Aligned 1:1 with src/checkpoint_manifest.hpp (schema_version = 1),
src/shard_writer.hpp (raw-v2 tile-<idx>.rels layout), tools/finish.py, and
tools/msieve.py (VBITS=64 job.dat.chk / -ncr).

Power-loss durability contract (Issue #38):
  - File payloads are written to a unique same-directory `.tmp` file, flushed,
    synced with `os.fsync(fd)`, closed, and promoted via atomic `os.replace()`.
  - On POSIX platforms, the parent directory is additionally fsynced best-effort
    after `os.replace()` (`file_and_dir_fsync_and_atomic_replace`).
  - On Windows NTFS, directory fsync is not exposed via POSIX `os.fsync(dir_fd)`;
    durability is `file_fsync_and_atomic_replace` backed by NTFS metadata
    journaling.
  - Explicit caveat: `os.fsync()` requests flush through the OS page cache, but
    power-loss survival still depends on storage controller / SSD volatile
    write-back cache settings (FUA / barrier support). Any unpromoted `.tmp` or
    corrupted shard is detected by checksum/framing audit and cleanly
    recomputed on resume.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Optional, Sequence


SCHEMA_VERSION = 1
DEDUP_MODE_EXACT = 'exact'
DURABLE_FSYNC_MODE_FILE = 'file_fsync_and_atomic_replace'
DURABLE_FSYNC_MODE_FILE_AND_DIR = 'file_and_dir_fsync_and_atomic_replace'
DEFAULT_TARGET_OVERHEAD_FRACTION = 0.02
VALID_LA_STAGES = ('krylov', 'lingen', 'mksol', 'msieve_lanczos')

WORK_STATUS_PENDING = 'PENDING'
WORK_STATUS_COMMITTED_PARTIAL = 'COMMITTED_PARTIAL'
WORK_STATUS_COMPLETED = 'COMPLETED'
WORK_STATUS_FAILED_RETRYABLE = 'FAILED_RETRYABLE'
VALID_WORK_STATUSES = (
    WORK_STATUS_PENDING,
    WORK_STATUS_COMMITTED_PARTIAL,
    WORK_STATUS_COMPLETED,
    WORK_STATUS_FAILED_RETRYABLE,
)

DURABILITY_CONTRACT_NOTE = (
    'Atomic publish writes to a same-directory temporary file, flushes Python '
    'buffers, calls os.fsync(fd), closes the descriptor, and atomically replaces '
    'the target via os.replace(). On POSIX, the parent directory is also fsynced '
    'when supported. Caveat: survival across sudden power loss remains subject to '
    'OS/filesystem journaling and hardware/SSD volatile write-back cache flushing.'
)

_SHA256_RE = re.compile(r'^[0-9a-f]{64}$')
_FACTORS_RE = r'(?:[0-9a-f]+(?:,[0-9a-f]+)*)?'
_RELATION_LINE_RE = re.compile(r'-?\d+,[1-9]\d*:' + _FACTORS_RE + ':' + _FACTORS_RE)
_SHARD_HEADER_RE = re.compile(r'^# GNFS-GPU tile (\d+) q=(\d+) root=(\d+) .*$')
_SHARD_FOOTER_RE = re.compile(r'^# Total (\d+) reports \[.*\]$')
_SHARD_NAME_RE = re.compile(r'^tile-(\d+)\.rels$')
_SHARD_TMP_RE = re.compile(r'^tile-(\d+)\.rels\.tmp$')
_HASH_CHUNK_BYTES = 1024 * 1024


class ResourcePreflightError(RuntimeError):
    """Raised when pre-flight RAM/VRAM/disk resource checks fail."""


class ManifestCorruptionError(ValueError):
    """Raised when a versioned manifest fails schema or integrity validation."""


def is_valid_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as src:
        while True:
            chunk = src.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _replace_file_atomic(source: Path, target: Path, timeout: float = 5.0) -> None:
    """Atomic os.replace with transient Windows sharing retry (mirrors tools/finish.py)."""
    deadline = time.monotonic() + timeout
    delay = 0.01
    while True:
        try:
            os.replace(source, target)
            return
        except OSError as error:
            if getattr(error, 'winerror', None) not in (5, 32, 33):
                raise
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 0.25)


def _fsync_directory_best_effort(directory: Path) -> bool:
    """Fsync parent directory on POSIX where supported; returns True if synced."""
    if os.name == 'nt':
        return False
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
    try:
        dir_fd = os.open(str(directory), flags)
    except OSError:
        return False
    try:
        os.fsync(dir_fd)
        return True
    except OSError:
        return False
    finally:
        os.close(dir_fd)


def atomic_write_bytes(path: Path | str, data: bytes) -> tuple[int, float, str]:
    """Durably write bytes to `path` via temp file -> flush -> fsync -> os.replace.

    Returns (bytes_written, elapsed_seconds, durable_fsync_mode).
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{target.name}.', suffix='.tmp', dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, 'wb') as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        _replace_file_atomic(tmp_path, target)
        dir_synced = _fsync_directory_best_effort(target.parent)
        mode = DURABLE_FSYNC_MODE_FILE_AND_DIR if dir_synced else DURABLE_FSYNC_MODE_FILE
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
    elapsed = time.perf_counter() - started
    return len(data), elapsed, mode


def atomic_write_json(path: Path | str, payload: Mapping[str, Any]) -> tuple[int, float, str]:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + '\n').encode('utf-8')
    return atomic_write_bytes(path, raw)


# ---------------------------------------------------------------------------
# 1. Pre-flight Resource Diagnostics (Host RAM / Disk / GPU VRAM)
# ---------------------------------------------------------------------------

def detect_host_memory_bytes() -> tuple[Optional[int], Optional[int]]:
    """Return (total_ram_bytes, available_ram_bytes) using OS-native APIs."""
    if sys.platform == 'win32':
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ('dwLength', ctypes.c_ulong),
                ('dwMemoryLoad', ctypes.c_ulong),
                ('ullTotalPhys', ctypes.c_ulonglong),
                ('ullAvailPhys', ctypes.c_ulonglong),
                ('ullTotalPageFile', ctypes.c_ulonglong),
                ('ullAvailPageFile', ctypes.c_ulonglong),
                ('ullTotalVirtual', ctypes.c_ulonglong),
                ('ullAvailVirtual', ctypes.c_ulonglong),
                ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullTotalPhys), int(status.ullAvailPhys)
        return None, None

    meminfo = Path('/proc/meminfo')
    if meminfo.is_file():
        values: dict[str, int] = {}
        try:
            for line in meminfo.read_text(encoding='utf-8', errors='replace').splitlines():
                if ':' not in line:
                    continue
                key, rest = line.split(':', 1)
                parts = rest.strip().split()
                if parts and parts[0].isdigit():
                    # /proc/meminfo reports KiB
                    values[key] = int(parts[0]) * 1024
        except OSError:
            values = {}
        total = values.get('MemTotal')
        avail = values.get('MemAvailable')
        if avail is None and 'MemFree' in values:
            avail = values['MemFree'] + values.get('Buffers', 0) + values.get('Cached', 0)
        if total is not None:
            return total, avail

    try:
        page_size = os.sysconf('SC_PAGE_SIZE')
        phys_pages = os.sysconf('SC_PHYS_PAGES')
        avail_pages = os.sysconf('SC_AVPHYS_PAGES')
        return int(page_size * phys_pages), int(page_size * avail_pages)
    except (AttributeError, OSError, ValueError):
        return None, None


def detect_disk_space_bytes(path: Path | str) -> tuple[Optional[int], Optional[int]]:
    """Return (total_disk_bytes, free_disk_bytes) for the filesystem hosting `path`."""
    probe = Path(path).resolve()
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
        return int(usage.total), int(usage.free)
    except OSError:
        return None, None


def detect_gpu_vram_bytes(device_index: int = 0) -> tuple[Optional[int], Optional[int]]:
    """Return (total_vram_bytes, free_vram_bytes) via nvidia-smi if available."""
    try:
        proc = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.total,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if device_index < 0 or device_index >= len(lines):
        return None, None
    parts = [p.strip() for p in lines[device_index].split(',')]
    if len(parts) < 2:
        return None, None
    try:
        total_mib = float(parts[0])
        free_mib = float(parts[1])
        return int(total_mib * 1024 * 1024), int(free_mib * 1024 * 1024)
    except ValueError:
        return None, None


@dataclass
class PreflightReport:
    ok: bool
    work_dir: str
    host_ram_total_bytes: Optional[int]
    host_ram_available_bytes: Optional[int]
    host_ram_required_bytes: int
    disk_total_bytes: Optional[int]
    disk_free_bytes: Optional[int]
    disk_required_bytes: int
    vram_total_bytes: Optional[int]
    vram_available_bytes: Optional[int]
    vram_required_bytes: int
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    diagnostics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            'ok': self.ok,
            'work_dir': self.work_dir,
            'host_ram_total_bytes': self.host_ram_total_bytes,
            'host_ram_available_bytes': self.host_ram_available_bytes,
            'host_ram_required_bytes': self.host_ram_required_bytes,
            'disk_total_bytes': self.disk_total_bytes,
            'disk_free_bytes': self.disk_free_bytes,
            'disk_required_bytes': self.disk_required_bytes,
            'vram_total_bytes': self.vram_total_bytes,
            'vram_available_bytes': self.vram_available_bytes,
            'vram_required_bytes': self.vram_required_bytes,
            'checks': self.checks,
            'diagnostics': list(self.diagnostics),
        }

    def raise_if_failed(self) -> None:
        if not self.ok:
            summary = '; '.join(self.diagnostics) or 'resource preflight failed'
            raise ResourcePreflightError(f'pre-flight resource check failed: {summary}')


def preflight_resource_check(
    work_dir: Path | str,
    *,
    vram_budget_bytes: int = 0,
    host_ram_budget_bytes: int = 0,
    disk_budget_bytes: int = 0,
    safety_headroom_fraction: float = 0.0,
    device_index: int = 0,
    available_ram_bytes: Optional[int] = None,
    available_disk_bytes: Optional[int] = None,
    available_vram_bytes: Optional[int] = None,
    total_ram_bytes: Optional[int] = None,
    total_disk_bytes: Optional[int] = None,
    total_vram_bytes: Optional[int] = None,
) -> PreflightReport:
    """Measure available host RAM, free disk, and GPU VRAM before starting a run.

    Explicitly fails early with actionable diagnostics when requested budgets
    exceed available capacity (preventing silent mid-run OOM or disk-full crashes).
    """
    if vram_budget_bytes < 0 or host_ram_budget_bytes < 0 or disk_budget_bytes < 0:
        raise ValueError('resource budgets must be non-negative')
    if not (0.0 <= safety_headroom_fraction < 1.0):
        raise ValueError('safety_headroom_fraction must be in [0, 1)')

    scale = 1.0 + safety_headroom_fraction
    req_ram = int(math.ceil(host_ram_budget_bytes * scale))
    req_disk = int(math.ceil(disk_budget_bytes * scale))
    req_vram = int(math.ceil(vram_budget_bytes * scale))

    det_ram_tot, det_ram_avail = (
        (total_ram_bytes, available_ram_bytes)
        if available_ram_bytes is not None
        else detect_host_memory_bytes()
    )
    if total_ram_bytes is not None:
        det_ram_tot = total_ram_bytes

    det_disk_tot, det_disk_free = (
        (total_disk_bytes, available_disk_bytes)
        if available_disk_bytes is not None
        else detect_disk_space_bytes(work_dir)
    )
    if total_disk_bytes is not None:
        det_disk_tot = total_disk_bytes

    if available_vram_bytes is not None:
        det_vram_tot = total_vram_bytes if total_vram_bytes is not None else available_vram_bytes
        det_vram_avail: Optional[int] = available_vram_bytes
    elif req_vram > 0:
        det_vram_tot, det_vram_avail = detect_gpu_vram_bytes(device_index=device_index)
    else:
        det_vram_tot, det_vram_avail = total_vram_bytes, None

    diagnostics: list[str] = []
    checks: dict[str, dict[str, Any]] = {}

    def _eval_resource(
        name: str,
        required: int,
        available: Optional[int],
        unit_label: str,
    ) -> bool:
        if required == 0:
            checks[name] = {
                'ok': True,
                'status': 'not_required',
                'required_bytes': 0,
                'available_bytes': available,
                'message': f'{name}: no minimum budget requested',
            }
            return True
        if available is None:
            msg = (
                f'{name}: requested {required} bytes ({required / (1024**2):.1f} MiB) '
                f'but {unit_label} capacity could not be detected'
            )
            checks[name] = {
                'ok': False,
                'status': 'unavailable',
                'required_bytes': required,
                'available_bytes': None,
                'message': msg,
            }
            diagnostics.append(msg)
            return False
        if available < required:
            msg = (
                f'{name}: insufficient capacity: required {required} bytes '
                f'({required / (1024**2):.1f} MiB), available {available} bytes '
                f'({available / (1024**2):.1f} MiB)'
            )
            checks[name] = {
                'ok': False,
                'status': 'insufficient',
                'required_bytes': required,
                'available_bytes': available,
                'message': msg,
            }
            diagnostics.append(msg)
            return False
        checks[name] = {
            'ok': True,
            'status': 'ok',
            'required_bytes': required,
            'available_bytes': available,
            'message': (
                f'{name}: OK ({available / (1024**2):.1f} MiB available >= '
                f'{required / (1024**2):.1f} MiB required)'
            ),
        }
        return True

    ram_ok = _eval_resource('host_ram', req_ram, det_ram_avail, 'host RAM')
    disk_ok = _eval_resource('disk', req_disk, det_disk_free, 'filesystem disk')
    vram_ok = _eval_resource('vram', req_vram, det_vram_avail, 'GPU VRAM')

    return PreflightReport(
        ok=(ram_ok and disk_ok and vram_ok),
        work_dir=str(Path(work_dir)),
        host_ram_total_bytes=det_ram_tot,
        host_ram_available_bytes=det_ram_avail,
        host_ram_required_bytes=req_ram,
        disk_total_bytes=det_disk_tot,
        disk_free_bytes=det_disk_free,
        disk_required_bytes=req_disk,
        vram_total_bytes=det_vram_tot,
        vram_available_bytes=det_vram_avail,
        vram_required_bytes=req_vram,
        checks=checks,
        diagnostics=diagnostics,
    )


# ---------------------------------------------------------------------------
# 2. Versioned Job Manifest & Atomic Publish (Issue #38 & #41)
# ---------------------------------------------------------------------------

def _manifest_payload_for_hash(state: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in state.items() if k != 'manifest_sha256'}


def compute_manifest_sha256(state: Mapping[str, Any]) -> str:
    return sha256_bytes(canonical_json_bytes(_manifest_payload_for_hash(state)))


class JobManifestStore:
    """Versioned, checksummed, atomically published job manifest & work ledger.

    Distinguishes durable verified-relation commits (`record_durable_commit`)
    from logical work completion (`mark_work_completed`) per Issue #41:
      - A killed/failed worker leaves unprocessed subregions retryable
        (`COMMITTED_PARTIAL` or `FAILED_RETRYABLE`) while preserving any
        durably committed relation checksums.
      - `completed_watermark` advances only across contiguous `COMPLETED` work
        units whose `processed_subregions == total_subregions`.
    """

    def __init__(self, manifest_path: Path | str) -> None:
        self.path = Path(manifest_path)
        self.state: dict[str, Any] = {}
        self.last_write_seconds: float = 0.0
        self.last_write_bytes: int = 0
        self.total_write_seconds: float = 0.0
        self.total_bytes_written: int = 0
        self.orphan_tmps_cleaned: int = 0

    def cleanup_orphan_tmps(self) -> int:
        if not self.path.parent.exists():
            return 0
        cleaned = 0
        prefix = f'.{self.path.name}.'
        for entry in self.path.parent.iterdir():
            if entry.is_file() and entry.name.startswith(prefix) and entry.name.endswith('.tmp'):
                try:
                    entry.unlink()
                    cleaned += 1
                except OSError:
                    pass
        self.orphan_tmps_cleaned += cleaned
        return cleaned

    @staticmethod
    def _validate_loaded_state(state: Any) -> dict[str, Any]:
        if not isinstance(state, dict):
            raise ManifestCorruptionError('job manifest root must be a JSON object')
        if state.get('schema_version') != SCHEMA_VERSION:
            raise ManifestCorruptionError(
                f'unsupported manifest schema_version: {state.get("schema_version")}'
            )
        required_keys = (
            'schema_version', 'job_id', 'n_decimal', 'poly_sha256',
            'settings_fingerprint', 'deterministic_seed', 'dedup_mode',
            'durable_fsync_mode', 'budgets', 'max_lost_work_units',
            'artifacts', 'work_ledger', 'completed_watermark', 'manifest_sha256',
        )
        missing = [k for k in required_keys if k not in state]
        if missing:
            raise ManifestCorruptionError(f'manifest missing required keys: {missing}')
        if not isinstance(state['job_id'], str) or not state['job_id']:
            raise ManifestCorruptionError('invalid job_id in manifest')
        if not isinstance(state['n_decimal'], str) or not state['n_decimal'].isdigit():
            raise ManifestCorruptionError('invalid n_decimal in manifest')
        if not is_valid_sha256_hex(state['poly_sha256']):
            raise ManifestCorruptionError('invalid poly_sha256 in manifest')
        if state['dedup_mode'] != DEDUP_MODE_EXACT:
            raise ManifestCorruptionError(f'unsupported dedup_mode: {state["dedup_mode"]}')
        if state['durable_fsync_mode'] not in (
            DURABLE_FSYNC_MODE_FILE,
            DURABLE_FSYNC_MODE_FILE_AND_DIR,
        ):
            raise ManifestCorruptionError(
                f'unsupported durable_fsync_mode: {state["durable_fsync_mode"]}'
            )
        expected_hash = state.get('manifest_sha256')
        if not is_valid_sha256_hex(expected_hash):
            raise ManifestCorruptionError('invalid manifest_sha256 format')
        actual_hash = compute_manifest_sha256(state)
        if actual_hash != expected_hash:
            raise ManifestCorruptionError(
                f'manifest checksum mismatch: expected {expected_hash}, computed {actual_hash}'
            )
        return state

    def load(self) -> dict[str, Any]:
        self.cleanup_orphan_tmps()
        try:
            raw = self.path.read_text(encoding='utf-8')
            parsed = json.loads(raw)
        except (OSError, ValueError) as error:
            raise ManifestCorruptionError(f'cannot parse job manifest {self.path}: {error}') from error
        self.state = self._validate_loaded_state(parsed)
        return self.state

    def _persist(self) -> None:
        self.state['completed_watermark'] = self._compute_watermark()
        # Predict fsync mode for canonical hash before writing
        fsync_mode = (
            DURABLE_FSYNC_MODE_FILE if os.name == 'nt' else DURABLE_FSYNC_MODE_FILE_AND_DIR
        )
        self.state['durable_fsync_mode'] = fsync_mode
        self.state['manifest_sha256'] = compute_manifest_sha256(self.state)
        nbytes, elapsed, actual_mode = atomic_write_json(self.path, self.state)
        if actual_mode != fsync_mode:
            # Rare fallback on POSIX filesystems that disallow directory fsync.
            self.state['durable_fsync_mode'] = actual_mode
            self.state['manifest_sha256'] = compute_manifest_sha256(self.state)
            nbytes2, elapsed2, _ = atomic_write_json(self.path, self.state)
            nbytes += nbytes2
            elapsed += elapsed2
        self.last_write_bytes = nbytes
        self.last_write_seconds = elapsed
        self.total_bytes_written += nbytes
        self.total_write_seconds += elapsed

    def _compute_watermark(self) -> int:
        ledger = self.state.get('work_ledger', {})
        w = 0
        while True:
            rec = ledger.get(str(w))
            if not rec:
                break
            if (
                rec.get('status') == WORK_STATUS_COMPLETED
                and rec.get('processed_subregions') == rec.get('total_subregions')
                and is_valid_sha256_hex(rec.get('relations_sha256'))
            ):
                w += 1
            else:
                break
        return w

    def create_or_load(
        self,
        *,
        job_id: str,
        n_decimal: str,
        poly_sha256: str,
        settings_fingerprint: str,
        deterministic_seed: int,
        vram_budget_bytes: int = 0,
        host_ram_budget_bytes: int = 0,
        disk_budget_bytes: int = 0,
        checkpoint_interval_seconds: float = 60.0,
        checkpoint_io_budget_bytes_per_min: int = 0,
        max_lost_work_units: int = 1,
        dedup_mode: str = DEDUP_MODE_EXACT,
    ) -> dict[str, Any]:
        if not job_id:
            raise ValueError('job_id must not be empty')
        if not str(n_decimal).isdigit():
            raise ValueError('n_decimal must be a decimal integer string')
        if not is_valid_sha256_hex(poly_sha256):
            raise ValueError('poly_sha256 must be a 64-char lowercase hex SHA-256')
        if not settings_fingerprint:
            raise ValueError('settings_fingerprint must not be empty')
        if dedup_mode != DEDUP_MODE_EXACT:
            raise ValueError("dedup_mode must be 'exact' per Issue #41 contract")
        if checkpoint_interval_seconds <= 0:
            raise ValueError('checkpoint_interval_seconds must be positive')
        if max_lost_work_units < 1:
            raise ValueError('max_lost_work_units must be >= 1')

        new_budgets = {
            'vram_budget_bytes': int(vram_budget_bytes),
            'host_ram_budget_bytes': int(host_ram_budget_bytes),
            'disk_budget_bytes': int(disk_budget_bytes),
            'checkpoint_interval_seconds': float(checkpoint_interval_seconds),
            'checkpoint_io_budget_bytes_per_min': int(checkpoint_io_budget_bytes_per_min),
        }

        self.cleanup_orphan_tmps()
        if self.path.exists():
            loaded = self.load()
            identity_checks = (
                ('job_id', job_id),
                ('n_decimal', str(n_decimal)),
                ('poly_sha256', poly_sha256),
                ('settings_fingerprint', settings_fingerprint),
                ('deterministic_seed', int(deterministic_seed)),
                ('dedup_mode', dedup_mode),
            )
            for key, expected in identity_checks:
                if loaded.get(key) != expected:
                    raise ManifestCorruptionError(
                        f'manifest resume identity mismatch on {key}: '
                        f'existing={loaded.get(key)!r} requested={expected!r}'
                    )
            if loaded.get('budgets') != new_budgets:
                history = loaded.setdefault('budget_history', [])
                history.append(loaded['budgets'])
                loaded['budgets'] = new_budgets
                loaded['resume_count'] = int(loaded.get('resume_count', 0)) + 1
                self._persist()
            else:
                loaded['resume_count'] = int(loaded.get('resume_count', 0)) + 1
                self._persist()
            return self.state

        self.state = {
            'schema_version': SCHEMA_VERSION,
            'job_id': job_id,
            'n_decimal': str(n_decimal),
            'poly_sha256': poly_sha256,
            'settings_fingerprint': settings_fingerprint,
            'deterministic_seed': int(deterministic_seed),
            'dedup_mode': dedup_mode,
            'durable_fsync_mode': DURABLE_FSYNC_MODE_FILE,
            'durability_note': DURABILITY_CONTRACT_NOTE,
            'budgets': new_budgets,
            'budget_history': [],
            'max_lost_work_units': int(max_lost_work_units),
            'resume_count': 0,
            'artifacts': {},
            'work_ledger': {},
            'completed_watermark': 0,
        }
        self._persist()
        return self.state

    def register_work(self, logical_work_id: int, total_subregions: int = 1) -> dict[str, Any]:
        if logical_work_id < 0 or total_subregions < 1:
            raise ValueError('logical_work_id >= 0 and total_subregions >= 1 required')
        key = str(int(logical_work_id))
        ledger = self.state['work_ledger']
        if key not in ledger:
            ledger[key] = {
                'logical_work_id': int(logical_work_id),
                'status': WORK_STATUS_PENDING,
                'relations_committed': 0,
                'relations_sha256': '',
                'processed_subregions': 0,
                'total_subregions': int(total_subregions),
                'attempt_count': 0,
                'last_error': '',
            }
            self._persist()
        return ledger[key]

    def record_durable_commit(
        self,
        logical_work_id: int,
        *,
        relations_committed: int,
        relations_sha256: str,
        processed_subregions: int,
        total_subregions: Optional[int] = None,
        artifact_name: Optional[str] = None,
        artifact_size_bytes: Optional[int] = None,
        artifact_stage: str = 'collection',
    ) -> dict[str, Any]:
        """Record durable verified-relation commit WITHOUT marking logical work complete (#41)."""
        if not is_valid_sha256_hex(relations_sha256):
            raise ValueError('record_durable_commit requires valid 64-hex relations_sha256')
        if relations_committed < 0 or processed_subregions < 0:
            raise ValueError('relations_committed and processed_subregions must be >= 0')
        key = str(int(logical_work_id))
        ledger = self.state['work_ledger']
        if key not in ledger:
            tot = int(total_subregions) if total_subregions is not None else max(1, processed_subregions)
            ledger[key] = {
                'logical_work_id': int(logical_work_id),
                'status': WORK_STATUS_PENDING,
                'relations_committed': 0,
                'relations_sha256': '',
                'processed_subregions': 0,
                'total_subregions': tot,
                'attempt_count': 0,
                'last_error': '',
            }
        rec = ledger[key]
        if total_subregions is not None:
            if total_subregions < 1:
                raise ValueError('total_subregions must be >= 1')
            rec['total_subregions'] = int(total_subregions)
        if processed_subregions > rec['total_subregions']:
            raise ValueError('processed_subregions exceeds total_subregions')

        rec['relations_committed'] = int(relations_committed)
        rec['relations_sha256'] = relations_sha256
        rec['processed_subregions'] = int(processed_subregions)
        if rec['status'] != WORK_STATUS_COMPLETED:
            rec['status'] = WORK_STATUS_COMMITTED_PARTIAL

        if artifact_name is not None:
            self.state['artifacts'][artifact_name] = {
                'sha256': relations_sha256,
                'size_bytes': int(artifact_size_bytes) if artifact_size_bytes is not None else 0,
                'stage': artifact_stage,
            }
        self._persist()
        return rec

    def mark_work_completed(self, logical_work_id: int) -> dict[str, Any]:
        """Mark logical work COMPLETED only if all subregions are durably committed (#41)."""
        key = str(int(logical_work_id))
        ledger = self.state['work_ledger']
        if key not in ledger:
            raise ValueError(f'unknown logical_work_id: {logical_work_id}')
        rec = ledger[key]
        if rec['processed_subregions'] < rec['total_subregions']:
            raise ValueError(
                f'cannot mark work {logical_work_id} COMPLETED: '
                f'processed_subregions={rec["processed_subregions"]} < '
                f'total_subregions={rec["total_subregions"]}'
            )
        if not is_valid_sha256_hex(rec.get('relations_sha256')):
            raise ValueError(
                f'cannot mark work {logical_work_id} COMPLETED without durable commit checksum'
            )
        rec['status'] = WORK_STATUS_COMPLETED
        rec['last_error'] = ''
        self._persist()
        return rec

    def mark_work_failed(self, logical_work_id: int, reason: str = '') -> dict[str, Any]:
        """Mark logical work FAILED_RETRYABLE while preserving durable commit metadata."""
        key = str(int(logical_work_id))
        ledger = self.state['work_ledger']
        if key not in ledger:
            self.register_work(logical_work_id)
        rec = ledger[key]
        rec['status'] = WORK_STATUS_FAILED_RETRYABLE
        rec['attempt_count'] = int(rec.get('attempt_count', 0)) + 1
        rec['last_error'] = str(reason)
        self._persist()
        return rec

    def pending_or_retryable_work_ids(self) -> list[int]:
        out = [
            int(rec['logical_work_id'])
            for rec in self.state.get('work_ledger', {}).values()
            if rec.get('status') != WORK_STATUS_COMPLETED
        ]
        out.sort()
        return out

    def completed_work_ids(self) -> list[int]:
        out = [
            int(rec['logical_work_id'])
            for rec in self.state.get('work_ledger', {}).values()
            if rec.get('status') == WORK_STATUS_COMPLETED
        ]
        out.sort()
        return out

    def publish_artifact(self, name: str, path: Path | str, stage: str) -> dict[str, Any]:
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f'cannot publish missing artifact: {target}')
        entry = {
            'sha256': file_sha256(target),
            'size_bytes': int(target.stat().st_size),
            'stage': stage,
        }
        self.state['artifacts'][name] = entry
        self._persist()
        return entry

    def verify_artifacts(self, base_dir: Path | str) -> tuple[bool, list[str]]:
        base = Path(base_dir)
        errors: list[str] = []
        for name, meta in sorted(self.state.get('artifacts', {}).items()):
            path = base / name
            if not path.is_file():
                errors.append(f'missing artifact: {name}')
                continue
            expected_size = meta.get('size_bytes')
            if isinstance(expected_size, int) and expected_size > 0:
                actual_size = path.stat().st_size
                if actual_size != expected_size:
                    errors.append(
                        f'artifact size mismatch for {name}: expected {expected_size}, got {actual_size}'
                    )
                    continue
            actual_sha = file_sha256(path)
            if actual_sha != meta.get('sha256'):
                errors.append(
                    f'artifact sha256 mismatch for {name}: expected {meta.get("sha256")}, got {actual_sha}'
                )
        return (len(errors) == 0), errors


# ---------------------------------------------------------------------------
# 3. Checkpoint Interval & I/O Budget Scheduler
# ---------------------------------------------------------------------------

class CheckpointIntervalPlanner:
    """Compute checkpoint interval from wall-time lost-work bound and I/O budget,
    and measure actual checkpoint overhead and peak disk usage.
    """

    def __init__(
        self,
        *,
        max_lost_work_seconds: float,
        max_io_bytes_per_second: float,
        max_overhead_fraction: float = DEFAULT_TARGET_OVERHEAD_FRACTION,
        disk_write_bytes_per_second: Optional[float] = None,
    ) -> None:
        if max_lost_work_seconds <= 0.0:
            raise ValueError('max_lost_work_seconds must be positive')
        if max_io_bytes_per_second <= 0.0:
            raise ValueError('max_io_bytes_per_second must be positive')
        if not (0.0 < max_overhead_fraction < 1.0):
            raise ValueError('max_overhead_fraction must be in (0, 1)')
        if disk_write_bytes_per_second is not None and disk_write_bytes_per_second <= 0.0:
            raise ValueError('disk_write_bytes_per_second must be positive')

        self.max_lost_work_seconds = float(max_lost_work_seconds)
        self.max_io_bytes_per_second = float(max_io_bytes_per_second)
        self.max_overhead_fraction = float(max_overhead_fraction)
        self.disk_write_bytes_per_second = (
            float(disk_write_bytes_per_second)
            if disk_write_bytes_per_second is not None
            else float(max_io_bytes_per_second)
        )
        self.checkpoint_count: int = 0
        self.checkpoint_write_seconds: float = 0.0
        self.checkpoint_bytes_written: int = 0
        self.peak_disk_bytes: int = 0

    def compute_interval_seconds(self, checkpoint_size_bytes: int) -> dict[str, Any]:
        if checkpoint_size_bytes < 0:
            raise ValueError('checkpoint_size_bytes must be non-negative')
        io_bound = checkpoint_size_bytes / self.max_io_bytes_per_second
        est_write = checkpoint_size_bytes / self.disk_write_bytes_per_second
        overhead_bound = est_write / self.max_overhead_fraction
        floor_seconds = max(io_bound, overhead_bound)

        if self.max_lost_work_seconds >= floor_seconds:
            interval = self.max_lost_work_seconds
            constrained_by = 'time_budget'
        else:
            interval = floor_seconds
            constrained_by = 'io_or_overhead_budget'

        expected_overhead = (est_write / interval) if interval > 0.0 else 0.0
        return {
            'interval_seconds': interval,
            'io_bound_seconds': io_bound,
            'overhead_bound_seconds': overhead_bound,
            'time_budget_seconds': self.max_lost_work_seconds,
            'estimated_write_seconds': est_write,
            'expected_overhead_fraction': expected_overhead,
            'max_lost_work_seconds_effective': interval,
            'constrained_by': constrained_by,
        }

    def should_checkpoint(self, elapsed_since_last_seconds: float, checkpoint_size_bytes: int) -> bool:
        plan = self.compute_interval_seconds(checkpoint_size_bytes)
        return elapsed_since_last_seconds >= plan['interval_seconds']

    def record_checkpoint_write(
        self,
        write_seconds: float,
        bytes_written: int,
        *,
        current_disk_bytes: Optional[int] = None,
    ) -> None:
        self.checkpoint_count += 1
        self.checkpoint_write_seconds += max(0.0, float(write_seconds))
        self.checkpoint_bytes_written += max(0, int(bytes_written))
        if current_disk_bytes is not None:
            self.peak_disk_bytes = max(self.peak_disk_bytes, int(current_disk_bytes))
        else:
            self.peak_disk_bytes = max(self.peak_disk_bytes, self.checkpoint_bytes_written)

    def metrics(self, total_wall_seconds: float) -> dict[str, Any]:
        overhead_pct = (
            (100.0 * self.checkpoint_write_seconds / total_wall_seconds)
            if total_wall_seconds > 0.0
            else 0.0
        )
        return {
            'checkpoint_count': self.checkpoint_count,
            'checkpoint_write_seconds': self.checkpoint_write_seconds,
            'checkpoint_bytes_written': self.checkpoint_bytes_written,
            'checkpoint_overhead_pct': overhead_pct,
            'peak_disk_bytes': self.peak_disk_bytes,
        }


# ---------------------------------------------------------------------------
# 4. Krylov / Lingen / Mksol / Msieve -ncr Resume Contract Validator
# ---------------------------------------------------------------------------

LA_MANIFEST_FILENAME = 'la_checkpoint_manifest.json'


def validate_msieve_chk_binary_framing(checkpoint_path: Path, matrix_path: Path) -> tuple[bool, str]:
    """Validate pinned Msieve VBITS=64 job.dat.chk binary framing against job.dat.mat.

    Matches tools/msieve.py:valid_checkpoint exactly.
    """
    try:
        with checkpoint_path.open('rb') as src:
            hdr = src.read(16)
            if len(hdr) != 16:
                return False, 'msieve checkpoint header truncated'
            n, solved, iteration, bits = struct.unpack('<4I', hdr)
            offset = 16 + 7 * 64 * 8 + 64 * 4
            src.seek(offset)
            dim_raw = src.read(4)
            if len(dim_raw) != 4:
                return False, 'msieve checkpoint dimension field truncated'
            (dim,) = struct.unpack('<I', dim_raw)
        with matrix_path.open('rb') as src:
            mat_hdr = src.read(12)
            if len(mat_hdr) != 12:
                return False, 'msieve matrix header truncated'
            rows, dense, cols = struct.unpack('<3I', mat_hdr)
        expected_size = 16 + 7 * 64 * 8 + 64 * 4 + 4 + 5 * n * 8
        actual_size = checkpoint_path.stat().st_size
        if bits != 64:
            return False, f'msieve checkpoint bits={bits} (expected 64)'
        if n != cols:
            return False, f'msieve checkpoint n={n} != matrix cols={cols}'
        if not (0 < dense <= rows <= cols):
            return False, f'invalid matrix dimensions dense={dense} rows={rows} cols={cols}'
        if solved > rows or iteration == 0 or dim > 64:
            return False, f'invalid msieve progress solved={solved} iteration={iteration} dim={dim}'
        if actual_size != expected_size:
            return False, f'msieve checkpoint size {actual_size} != expected {expected_size}'
        return True, 'ok'
    except (OSError, struct.error) as error:
        return False, f'msieve checkpoint I/O or framing error: {error}'


@dataclass
class LACheckpointValidation:
    valid: bool
    stage: Optional[str]
    iteration: Optional[int]
    matrix_sha256: Optional[str]
    reasons: list[str] = field(default_factory=list)
    safe_action: str = 'restart_from_last_valid_checkpoint'

    def to_dict(self) -> dict[str, Any]:
        return {
            'valid': self.valid,
            'stage': self.stage,
            'iteration': self.iteration,
            'matrix_sha256': self.matrix_sha256,
            'reasons': list(self.reasons),
            'safe_action': self.safe_action,
        }


def write_la_checkpoint_manifest(
    checkpoint_dir: Path | str,
    *,
    stage: str,
    matrix_path: Path | str,
    iteration: int,
    total_iterations: int,
    block_width: int,
    random_seed: int,
    vector_files: Sequence[str | Path],
    max_lost_iterations: int = 1,
    expected_matrix_sha256: Optional[str] = None,
) -> dict[str, Any]:
    """Atomically publish a checksummed LA resume manifest for Krylov/Lingen/Mksol/Msieve."""
    if stage not in VALID_LA_STAGES:
        raise ValueError(f'invalid LA stage {stage!r}; expected one of {VALID_LA_STAGES}')
    if block_width <= 0 or (block_width % 64) != 0:
        raise ValueError('block_width must be a positive multiple of 64')
    if iteration < 0 or total_iterations < 0:
        raise ValueError('iteration and total_iterations must be non-negative')
    if total_iterations > 0 and iteration > total_iterations:
        raise ValueError('iteration exceeds total_iterations')
    if max_lost_iterations < 1:
        raise ValueError('max_lost_iterations must be >= 1')
    if not vector_files:
        raise ValueError('vector_files must contain at least one checkpoint vector file')

    cdir = Path(checkpoint_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    mpath = Path(matrix_path)
    if not mpath.is_file():
        raise FileNotFoundError(f'matrix file not found: {mpath}')
    matrix_sha = file_sha256(mpath)
    if expected_matrix_sha256 is not None and matrix_sha != expected_matrix_sha256:
        raise ValueError(
            f'matrix sha256 mismatch: expected {expected_matrix_sha256}, got {matrix_sha}'
        )

    vec_hashes: dict[str, str] = {}
    vec_sizes: dict[str, int] = {}
    for item in vector_files:
        rel = Path(item)
        full = rel if rel.is_absolute() else (cdir / rel)
        if not full.is_file():
            raise FileNotFoundError(f'LA vector/checkpoint file missing: {full}')
        name = rel.name if rel.is_absolute() else rel.as_posix()
        vec_hashes[name] = file_sha256(full)
        vec_sizes[name] = int(full.stat().st_size)

    if stage == 'msieve_lanczos':
        chk_path = cdir / 'job.dat.chk'
        if chk_path.is_file():
            ok, reason = validate_msieve_chk_binary_framing(chk_path, mpath)
            if not ok:
                raise ValueError(f'refusing to publish invalid Msieve checkpoint: {reason}')

    manifest: dict[str, Any] = {
        'schema_version': SCHEMA_VERSION,
        'stage': stage,
        'matrix_name': mpath.name,
        'matrix_sha256': matrix_sha,
        'iteration': int(iteration),
        'total_iterations': int(total_iterations),
        'block_width': int(block_width),
        'random_seed': int(random_seed),
        'max_lost_iterations': int(max_lost_iterations),
        'vector_files_sha256': vec_hashes,
        'vector_files_sizes': vec_sizes,
    }
    manifest['manifest_sha256'] = compute_manifest_sha256(manifest)
    atomic_write_json(cdir / LA_MANIFEST_FILENAME, manifest)
    return manifest


def validate_la_checkpoint(
    checkpoint_dir: Path | str,
    *,
    expected_stage: Optional[str] = None,
    expected_matrix_path: Optional[Path | str] = None,
    expected_matrix_sha256: Optional[str] = None,
    expected_random_seed: Optional[int] = None,
    expected_block_width: Optional[int] = None,
    min_iteration: int = 0,
) -> LACheckpointValidation:
    """Validate an LA checkpoint directory before resuming Krylov/Mksol/Msieve -ncr.

    Cleanly rejects truncated, bit-flipped, or matrix-mismatched checkpoints so
    the caller restarts safely from the last valid checkpoint instead of silently
    continuing with corrupted vectors.
    """
    cdir = Path(checkpoint_dir)
    manifest_path = cdir / LA_MANIFEST_FILENAME
    reasons: list[str] = []

    if not manifest_path.is_file():
        return LACheckpointValidation(
            valid=False,
            stage=None,
            iteration=None,
            matrix_sha256=None,
            reasons=[f'missing LA checkpoint manifest: {manifest_path}'],
            safe_action='restart_from_last_valid_checkpoint',
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        return LACheckpointValidation(
            valid=False,
            stage=None,
            iteration=None,
            matrix_sha256=None,
            reasons=[f'corrupted LA checkpoint manifest JSON: {error}'],
            safe_action='restart_from_last_valid_checkpoint',
        )

    if not isinstance(manifest, dict):
        return LACheckpointValidation(
            valid=False,
            stage=None,
            iteration=None,
            matrix_sha256=None,
            reasons=['LA checkpoint manifest root is not a JSON object'],
            safe_action='restart_from_last_valid_checkpoint',
        )

    if manifest.get('schema_version') != SCHEMA_VERSION:
        reasons.append(f'unsupported schema_version: {manifest.get("schema_version")}')

    saved_hash = manifest.get('manifest_sha256')
    if not is_valid_sha256_hex(saved_hash):
        reasons.append('missing or invalid manifest_sha256')
    elif compute_manifest_sha256(manifest) != saved_hash:
        reasons.append('LA checkpoint manifest_sha256 mismatch (manifest corrupted)')

    stage = manifest.get('stage')
    if stage not in VALID_LA_STAGES:
        reasons.append(f'invalid LA stage: {stage!r}')
    elif expected_stage is not None and stage != expected_stage:
        reasons.append(f'stage mismatch: expected {expected_stage!r}, got {stage!r}')

    block_width = manifest.get('block_width')
    if not isinstance(block_width, int) or block_width <= 0 or (block_width % 64) != 0:
        reasons.append(f'invalid block_width: {block_width!r}')
    elif expected_block_width is not None and block_width != expected_block_width:
        reasons.append(f'block_width mismatch: expected {expected_block_width}, got {block_width}')

    iteration = manifest.get('iteration')
    total_iterations = manifest.get('total_iterations')
    if not isinstance(iteration, int) or iteration < 0:
        reasons.append(f'invalid iteration: {iteration!r}')
    else:
        if iteration < min_iteration:
            reasons.append(f'non-monotonic iteration {iteration} < min_iteration {min_iteration}')
        if isinstance(total_iterations, int) and total_iterations > 0 and iteration > total_iterations:
            reasons.append(f'iteration {iteration} > total_iterations {total_iterations}')

    if expected_random_seed is not None and manifest.get('random_seed') != expected_random_seed:
        reasons.append(
            f'random_seed mismatch: expected {expected_random_seed}, got {manifest.get("random_seed")}'
        )

    matrix_sha = manifest.get('matrix_sha256')
    if not is_valid_sha256_hex(matrix_sha):
        reasons.append('invalid matrix_sha256 in LA checkpoint manifest')
    else:
        if expected_matrix_sha256 is not None and matrix_sha != expected_matrix_sha256:
            reasons.append(
                f'matrix_sha256 mismatch: expected {expected_matrix_sha256}, got {matrix_sha}'
            )
        if expected_matrix_path is not None:
            mpath = Path(expected_matrix_path)
            if not mpath.is_file():
                reasons.append(f'expected matrix file missing: {mpath}')
            else:
                live_matrix_sha = file_sha256(mpath)
                if live_matrix_sha != matrix_sha:
                    reasons.append(
                        f'live matrix file hash {live_matrix_sha} != checkpoint matrix_sha256 {matrix_sha}'
                    )

    vec_hashes = manifest.get('vector_files_sha256')
    vec_sizes = manifest.get('vector_files_sizes') or {}
    if not isinstance(vec_hashes, dict) or not vec_hashes:
        reasons.append('vector_files_sha256 missing or empty')
    else:
        for rel_name, expected_sha in sorted(vec_hashes.items()):
            if not is_valid_sha256_hex(expected_sha):
                reasons.append(f'invalid sha256 entry for vector file {rel_name}')
                continue
            full_path = cdir / rel_name
            if not full_path.is_file():
                reasons.append(f'missing vector/checkpoint file: {rel_name}')
                continue
            expected_size = vec_sizes.get(rel_name)
            actual_size = full_path.stat().st_size
            if isinstance(expected_size, int) and actual_size != expected_size:
                reasons.append(
                    f'truncated/resized vector file {rel_name}: expected {expected_size} B, got {actual_size} B'
                )
                continue
            actual_sha = file_sha256(full_path)
            if actual_sha != expected_sha:
                reasons.append(
                    f'checksum mismatch (bit-flip/corruption) in {rel_name}: '
                    f'expected {expected_sha}, got {actual_sha}'
                )

    if stage == 'msieve_lanczos':
        chk_path = cdir / 'job.dat.chk'
        mpath = Path(expected_matrix_path) if expected_matrix_path is not None else (cdir / 'job.dat.mat')
        if chk_path.is_file() and mpath.is_file():
            ok, framing_msg = validate_msieve_chk_binary_framing(chk_path, mpath)
            if not ok:
                reasons.append(f'msieve binary framing check failed: {framing_msg}')

    is_valid = len(reasons) == 0
    return LACheckpointValidation(
        valid=is_valid,
        stage=stage if isinstance(stage, str) else None,
        iteration=iteration if isinstance(iteration, int) else None,
        matrix_sha256=matrix_sha if isinstance(matrix_sha, str) else None,
        reasons=reasons,
        safe_action='resume' if is_valid else 'restart_from_last_valid_checkpoint',
    )


# ---------------------------------------------------------------------------
# 5. Shard Integrity & Recovery Scanner (AsyncShardWriter tile-*.rels)
# ---------------------------------------------------------------------------

@dataclass
class ShardRecoveryReport:
    relation_dir: str
    valid_tiles: list[int] = field(default_factory=list)
    valid_tile_checksums: dict[str, str] = field(default_factory=dict)
    corrupted_tiles_recovered: list[int] = field(default_factory=list)
    corrupted_reasons: dict[int, str] = field(default_factory=dict)
    quarantined_paths: list[str] = field(default_factory=list)
    tmp_cleaned: list[str] = field(default_factory=list)
    max_lost_work_tiles: int = 0
    total_valid_relations: int = 0
    disk_bytes_valid: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            'relation_dir': self.relation_dir,
            'valid_tiles': list(self.valid_tiles),
            'valid_tile_checksums': dict(self.valid_tile_checksums),
            'corrupted_tiles_recovered': list(self.corrupted_tiles_recovered),
            'corrupted_reasons': {str(k): v for k, v in self.corrupted_reasons.items()},
            'quarantined_paths': list(self.quarantined_paths),
            'tmp_cleaned': list(self.tmp_cleaned),
            'max_lost_work_tiles': self.max_lost_work_tiles,
            'total_valid_relations': self.total_valid_relations,
            'disk_bytes_valid': self.disk_bytes_valid,
        }


def _validate_single_shard(
    path: Path,
    tile_index: int,
    expected_sha256: Optional[str] = None,
) -> tuple[bool, Optional[str], int, str]:
    """Stream-validate framing, relation syntax, count, and optional SHA-256."""
    digest = hashlib.sha256()
    count = 0
    footer_count: Optional[int] = None
    try:
        with path.open('rb') as src:
            for line_no, raw in enumerate(src, 1):
                digest.update(raw)
                if not raw.endswith(b'\n'):
                    return False, None, 0, f'line {line_no}: incomplete/truncated line (missing newline)'
                try:
                    line = raw.decode('ascii').rstrip('\r\n')
                except UnicodeDecodeError:
                    return False, None, 0, f'line {line_no}: non-ASCII byte corruption'
                if line_no == 1:
                    m = _SHARD_HEADER_RE.fullmatch(line)
                    if not m or int(m.group(1)) != tile_index:
                        return False, None, 0, 'invalid shard header or tile index mismatch'
                    continue
                if footer_count is not None:
                    return False, None, 0, f'line {line_no}: trailing content after footer'
                if line.startswith('# Total '):
                    m = _SHARD_FOOTER_RE.fullmatch(line)
                    if not m or int(m.group(1)) != count:
                        return False, None, 0, 'footer relation count mismatch or malformed footer'
                    footer_count = count
                    continue
                if not line or line.startswith('#'):
                    return False, None, 0, f'line {line_no}: unexpected blank or comment line'
                if not _RELATION_LINE_RE.fullmatch(line):
                    return False, None, 0, f'line {line_no}: malformed relation syntax'
                count += 1
    except OSError as error:
        return False, None, 0, f'I/O error reading shard: {error}'

    if footer_count is None:
        return False, None, 0, 'missing terminal # Total footer (truncated shard)'

    actual_sha = digest.hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        return (
            False,
            actual_sha,
            count,
            f'sha256 mismatch: expected {expected_sha256}, got {actual_sha}',
        )
    return True, actual_sha, count, 'ok'


def audit_and_recover_relation_dir(
    relation_dir: Path | str,
    *,
    expected_checksums: Optional[Mapping[str, str]] = None,
    quarantine: bool = True,
) -> ShardRecoveryReport:
    """Audit a relation directory, remove orphan `.tmp` files, and quarantine/remove
    ONLY corrupted or truncated `tile-*.rels` shards.

    Valid committed shards are NEVER modified (preserving exact sha256 and mtime).
    """
    rdir = Path(relation_dir)
    report = ShardRecoveryReport(relation_dir=str(rdir))
    if not rdir.is_dir():
        return report

    expected = expected_checksums or {}
    quarantine_dir = rdir / '.corrupted_quarantine'
    orphan_tmp_tiles: set[int] = set()

    entries = sorted(rdir.iterdir(), key=lambda p: p.name)
    for entry in entries:
        if not entry.is_file():
            continue
        name = entry.name
        if name.endswith('.tmp'):
            m_tmp = _SHARD_TMP_RE.fullmatch(name)
            if m_tmp:
                orphan_tmp_tiles.add(int(m_tmp.group(1)))
            try:
                entry.unlink()
                report.tmp_cleaned.append(name)
            except OSError:
                pass
            continue

        m_shard = _SHARD_NAME_RE.fullmatch(name)
        if not m_shard:
            continue
        tile_idx = int(m_shard.group(1))
        ok, sha, count, reason = _validate_single_shard(
            entry, tile_idx, expected_sha256=expected.get(name)
        )
        if ok and sha is not None:
            report.valid_tiles.append(tile_idx)
            report.valid_tile_checksums[name] = sha
            report.total_valid_relations += count
            report.disk_bytes_valid += int(entry.stat().st_size)
        else:
            report.corrupted_tiles_recovered.append(tile_idx)
            report.corrupted_reasons[tile_idx] = reason
            if quarantine:
                quarantine_dir.mkdir(exist_ok=True)
                dest = quarantine_dir / f'{name}.corrupt.{int(time.time() * 1000)}'
                counter = 0
                while dest.exists():
                    counter += 1
                    dest = quarantine_dir / f'{name}.corrupt.{int(time.time() * 1000)}.{counter}'
                _replace_file_atomic(entry, dest)
                report.quarantined_paths.append(str(dest))
            else:
                entry.unlink(missing_ok=True)

    report.valid_tiles.sort()
    report.corrupted_tiles_recovered.sort()
    lost_tile_ids = set(report.corrupted_tiles_recovered) | (
        orphan_tmp_tiles - set(report.valid_tiles)
    )
    report.max_lost_work_tiles = len(lost_tile_ids)
    return report


# ---------------------------------------------------------------------------
# 6. Cross-platform Resource & Canonical Relation Measurement Helpers
# ---------------------------------------------------------------------------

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


def current_process_peak_rss_bytes() -> Optional[int]:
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


def measure_dir_bytes(path: Path | str) -> int:
    root = Path(path)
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


def run_with_resource_metrics(
    command: Sequence[str],
    *,
    cwd: Optional[Path | str] = None,
    env: Optional[Mapping[str, str]] = None,
    timeout: Optional[float] = None,
) -> dict[str, Any]:
    """Run a child process and return exit_code, stdout, stderr, wall_seconds, peak_rss_bytes."""
    started = time.perf_counter()
    if sys.platform == 'win32':
        proc = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding='utf-8',
            errors='replace',
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise
        wall = time.perf_counter() - started
        peak_rss: Optional[int] = None
        handle = getattr(proc, '_handle', None)
        if isinstance(handle, int):
            counters = _WinMemoryCounters()
            counters.cb = ctypes.sizeof(_WinMemoryCounters)
            if ctypes.windll.kernel32.K32GetProcessMemoryInfo(
                ctypes.c_void_p(int(handle)), ctypes.byref(counters), counters.cb
            ):
                peak_rss = int(counters.PeakWorkingSetSize)
        return {
            'returncode': proc.returncode,
            'stdout': stdout,
            'stderr': stderr,
            'wall_seconds': wall,
            'peak_rss_bytes': peak_rss,
        }

    # POSIX: capture stdout/stderr to temp files so os.wait4 can reap the child and
    # read exact child-only ru_maxrss (without mixing with sibling children).
    with tempfile.TemporaryFile(mode='w+b') as out_f, tempfile.TemporaryFile(mode='w+b') as err_f:
        proc = subprocess.Popen(
            list(command),
            cwd=cwd,
            env=dict(env) if env is not None else None,
            stdout=out_f,
            stderr=err_f,
        )
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        status = 0
        usage = None
        while True:
            pid, st, ru = os.wait4(proc.pid, os.WNOHANG if deadline is not None else 0)
            if pid == proc.pid:
                status = st
                usage = ru
                break
            if deadline is not None and time.monotonic() >= deadline:
                proc.kill()
                _, status, usage = os.wait4(proc.pid, 0)
                raise subprocess.TimeoutExpired(list(command), timeout)
            time.sleep(0.01)
        wall = time.perf_counter() - started
        proc.returncode = os.waitstatus_to_exitcode(status)
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read().decode('utf-8', errors='replace')
        stderr = err_f.read().decode('utf-8', errors='replace')
        peak_rss = None
        if usage is not None:
            peak_rss = int(usage.ru_maxrss if sys.platform == 'darwin' else usage.ru_maxrss * 1024)
        return {
            'returncode': proc.returncode,
            'stdout': stdout,
            'stderr': stderr,
            'wall_seconds': wall,
            'peak_rss_bytes': peak_rss,
        }


def canonical_relations_digest(relation_dir: Path | str) -> dict[str, Any]:
    """Compute canonical sorted relation SHA-256 and exact counts across all valid shards."""
    rdir = Path(relation_dir)
    raw_lines: list[str] = []
    distinct_ab: set[tuple[int, int]] = set()
    tiles = 0
    total_bytes = 0
    shard_paths = sorted(
        (p for p in rdir.glob('tile-*.rels') if _SHARD_NAME_RE.fullmatch(p.name)),
        key=lambda p: int(_SHARD_NAME_RE.fullmatch(p.name).group(1)),  # type: ignore[union-attr]
    )
    for shard in shard_paths:
        tiles += 1
        total_bytes += shard.stat().st_size
        with shard.open('r', encoding='ascii') as src:
            for line in src:
                s = line.strip()
                if not s or s.startswith('#'):
                    continue
                ab = s.split(':', 1)[0]
                a_str, b_str = ab.split(',')
                a, b = int(a_str), int(b_str)
                if b < 0:
                    a, b = -a, -b
                distinct_ab.add((a, b))
                raw_lines.append(s)

    raw_lines.sort()
    h = hashlib.sha256()
    for ln in raw_lines:
        h.update((ln + '\n').encode('ascii'))
    h_distinct = hashlib.sha256()
    for a, b in sorted(distinct_ab):
        h_distinct.update(f'{a},{b}\n'.encode('ascii'))
    return {
        'tiles': tiles,
        'raw_count': len(raw_lines),
        'distinct_count': len(distinct_ab),
        'canonical_sha256': h.hexdigest(),
        'distinct_ab_sha256': h_distinct.hexdigest(),
        'shard_bytes': total_bytes,
    }
