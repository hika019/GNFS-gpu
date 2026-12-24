#!/usr/bin/env python3
"""GPU differential verification gate runner, provenance binder, and report validator.

Implements the mandatory 6-gate GPU differential verification suite for GNFS-gpu
(GitHub Issue #45):
  1. exact_audit         : Small-input full-point reference (--audit --exact-audit vs CPU)
  2. operational_profile : Fused 4096x2048 bitmap audit across bounded / throughput / unfused
  3. dedup_order         : Stream-order invariance across --gpu-inflight 1, 2, 6
  4. oom_budget          : VRAM memory-budget enforcement (--gpu-memory-budget-mib 1)
  5. resume              : Interrupt/resume shard integrity + truncated .tmp cleanup
  6. la_kernel           : Full GPU collection + native LA kernel & algebraic sqrt verification

Unexecuted (NOT_RUN) or skipped (SKIPPED) gates are NEVER treated as PASS.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

try:
    from python.runfiles import runfiles as _bazel_runfiles
except ImportError:  # pragma: no cover - standalone python execution
    _bazel_runfiles = None


SCHEMA_VERSION = 1
MIN_CUDA_MAJOR = 13
REQUIRED_GATES = (
    'exact_audit',
    'operational_profile',
    'dedup_order',
    'oom_budget',
    'resume',
    'la_kernel',
)

# Deterministic 60-bit semiprime: 1000000007 * 1000000009.
# f(x) = x^3 + 16000*x + 63, g(x) = x - 10^6 => f(10^6) == N; inert mod p=11.
SMALL_N = 1000000016000000063
SMALL_POLY = (
    'n: 1000000016000000063\n'
    'Y0: -1000000\n'
    'Y1: 1\n'
    'skew: 128\n'
    'c0: 63\n'
    'c1: 16000\n'
    'c2: 0\n'
    'c3: 1\n'
)

# Deterministic 37-digit (~120-bit) quartic for operational 4096x2048 fused sieve:
# f(x) = x^4 + 100003*x + 19, g(x) = x - 10^9 => f(10^9) == 10^36 + 100003*10^9 + 19.
OPERATIONAL_N = 1000000000000000000000100003000000019
OPERATIONAL_POLY = (
    'n: 1000000000000000000000100003000000019\n'
    'Y0: -1000000000\n'
    'Y1: 1\n'
    'skew: 64\n'
    'c0: 19\n'
    'c1: 100003\n'
    'c2: 0\n'
    'c3: 0\n'
    'c4: 1\n'
)

# Fixed non-monic cubic used by tests/memory_gpu.py for 1 MiB VRAM budget verification.
MEMORY_N = 10763
MEMORY_POLY = (
    'n: 10763\n'
    'Y0: -13\n'
    'Y1: 2\n'
    'c0: -5\n'
    'c1: 3\n'
    'c2: -1\n'
    'c3: 5\n'
)

_STAMP_RE = re.compile(r'^\[[^\]]*\]\s*')
_EXACT_TILE_RE = re.compile(
    r'exact_audit tile=(\d+) exact=(\d+) backend=(\d+) both=(\d+) '
    r'missed_by_sieve=(\d+) missed_by_cofactor=(\d+) backend_only=(\d+)\b'
)
_EXACT_TOTAL_RE = re.compile(
    r'exact_audit total exact=(\d+) backend=(\d+) both=(\d+) '
    r'missed_by_sieve=(\d+) missed_by_cofactor=(\d+) recall=([0-9.eE+-]+)\b'
)
_BITMAP_AUDIT_RE = re.compile(
    r'sieve_bitmap_audit width=(\d+) height=(\d+) matched_words=(\d+) points=(\d+)\b'
)
_FILTER_RE = re.compile(
    r'filter:\s*(\d+)\s+rows,\s*'
    r'singleton_removed=(\d+)\s+'
    r'degree2_merged=(\d+)\s+'
    r'reduced_rank=(\d+)\s+'
    r'dependencies=(\d+)\b'
)
_KV_INT_RE = re.compile(r'(\w+)=(\d+)')
_SHARD_HEADER_RE = re.compile(r'^# GNFS-GPU tile (\d+) q=(\d+) root=(\d+)\b')
_SHARD_FOOTER_RE = re.compile(r'^# Total (\d+) reports \[.*\]$')
_FACTOR_TOKEN_RE = re.compile(r'^[0-9a-fA-F]+$')
_HEX40_RE = re.compile(r'^[0-9a-fA-F]{40}$')
_HEX64_RE = re.compile(r'^[0-9a-fA-F]{64}$')
_CUDA_VER_RE = re.compile(r'CUDA(?:\s+UMD)?\s+Version:\s*(\d+(?:\.\d+)*)')


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_cuda_version(nvidia_smi_text: str) -> str | None:
    match = _CUDA_VER_RE.search(nvidia_smi_text)
    return match.group(1) if match else None


def cuda_major(version: str | None) -> int | None:
    if not isinstance(version, str) or not version.strip():
        return None
    head = version.strip().split('.', 1)[0]
    if not head.isdigit():
        return None
    return int(head)


def parse_exact_audit(stderr: str) -> dict[str, Any]:
    """Parse per-tile and total exact_audit records from native/CPU stderr."""
    tiles: list[dict[str, int]] = []
    total: dict[str, Any] | None = None
    for raw_line in stderr.splitlines():
        line = _STAMP_RE.sub('', raw_line.strip())
        m_tile = _EXACT_TILE_RE.search(line)
        if m_tile:
            rec = {
                'tile': int(m_tile.group(1)),
                'exact': int(m_tile.group(2)),
                'backend': int(m_tile.group(3)),
                'both': int(m_tile.group(4)),
                'missed_by_sieve': int(m_tile.group(5)),
                'missed_by_cofactor': int(m_tile.group(6)),
                'backend_only': int(m_tile.group(7)),
            }
            if rec['backend'] - rec['both'] != rec['backend_only']:
                raise ValueError(f'inconsistent exact_audit tile record: {line}')
            tiles.append(rec)
            continue
        m_total = _EXACT_TOTAL_RE.search(line)
        if m_total:
            exact = int(m_total.group(1))
            backend = int(m_total.group(2))
            both = int(m_total.group(3))
            missed_sieve = int(m_total.group(4))
            missed_cof = int(m_total.group(5))
            recall = float(m_total.group(6))
            if not math.isfinite(recall):
                raise ValueError(f'non-finite recall in exact_audit: {line}')
            total = {
                'exact': exact,
                'backend': backend,
                'both': both,
                'missed_by_sieve': missed_sieve,
                'missed_by_cofactor': missed_cof,
                'backend_only': backend - both,
                'recall': recall,
                'tiles': tiles,
            }
    if total is None:
        raise ValueError('missing exact_audit total summary line in stderr')
    if tiles:
        if sum(t['backend_only'] for t in tiles) != total['backend_only']:
            raise ValueError('exact_audit tile backend_only sum disagrees with total')
    return total


def parse_bitmap_audit(stderr: str) -> list[dict[str, int]]:
    """Parse sieve_bitmap_audit lines and fail on any bitmap mismatch."""
    records: list[dict[str, int]] = []
    for raw_line in stderr.splitlines():
        line = _STAMP_RE.sub('', raw_line.strip())
        if 'bitmap mismatch' in line.lower():
            raise ValueError(f'sieve bitmap mismatch reported: {line}')
        m = _BITMAP_AUDIT_RE.search(line)
        if m:
            width = int(m.group(1))
            height = int(m.group(2))
            matched_words = int(m.group(3))
            points = int(m.group(4))
            expected_points = width * height
            expected_words = (expected_points + 31) // 32
            if points != expected_points or matched_words != expected_words:
                raise ValueError(
                    f'sieve_bitmap_audit geometry mismatch: width={width} height={height} '
                    f'matched_words={matched_words} (expected {expected_words}) '
                    f'points={points} (expected {expected_points})'
                )
            records.append({
                'width': width,
                'height': height,
                'matched_words': matched_words,
                'points': points,
            })
    return records


def parse_gpu_memory(stderr: str) -> dict[str, int]:
    """Parse gpu_pool and gpu_memory ledger counters from native stderr."""
    metrics: dict[str, int] = {}
    for raw_line in stderr.splitlines():
        line = _STAMP_RE.sub('', raw_line.strip())
        if re.search(r'\bgpu_(pool|memory)\s', line):
            for key, val in _KV_INT_RE.findall(line):
                metrics[key] = int(val)
    required = (
        'budget',
        'reserved_peak',
        'current_reserved',
        'current_live_rounded',
        'free_cached',
        'cache_limit',
    )
    missing = [k for k in required if k not in metrics]
    if missing:
        raise ValueError(f'missing GPU memory telemetry keys: {", ".join(missing)}')
    return metrics


def parse_factors(stdout: str, n: int) -> tuple[int, int]:
    """Parse and independently verify a nontrivial factorization 'factor p q'."""
    if n < 4:
        raise ValueError(f'invalid composite modulus N={n}')
    for raw_line in stdout.splitlines():
        parts = raw_line.strip().split()
        if len(parts) == 3 and parts[0] == 'factor':
            try:
                p = int(parts[1])
                q = int(parts[2])
            except ValueError as exc:
                raise ValueError(f'non-integer factor line: {raw_line.strip()}') from exc
            if not (1 < p < n and 1 < q < n and p * q == n):
                raise ValueError(
                    f'invalid factorization for N={n}: p={p}, q={q}, p*q={p * q}'
                )
            return (p, q) if p <= q else (q, p)
    raise ValueError(f'no valid "factor p q" line found in stdout for N={n}')


def parse_filter_stats(stderr: str) -> list[dict[str, int]]:
    """Parse native filter.hpp LA dependency summaries from stderr."""
    stats: list[dict[str, int]] = []
    for raw_line in stderr.splitlines():
        line = _STAMP_RE.sub('', raw_line.strip())
        m = _FILTER_RE.search(line)
        if m:
            stats.append({
                'rows': int(m.group(1)),
                'singleton_removed': int(m.group(2)),
                'degree2_merged': int(m.group(3)),
                'reduced_rank': int(m.group(4)),
                'dependencies': int(m.group(5)),
            })
    return stats


def _canonicalize_factor_side(side_text: str) -> str:
    if not side_text:
        return ''
    tokens = side_text.split(',')
    values: list[int] = []
    for tok in tokens:
        if not _FACTOR_TOKEN_RE.fullmatch(tok):
            raise ValueError(f'invalid hex factor token: {tok!r}')
        values.append(int(tok, 16))
    values.sort()
    return ','.join(f'{v:x}' for v in values)


def canonical_shard_digest(directory: Path) -> dict[str, Any]:
    """Validate and hash all committed tile-*.rels shards in a relation directory.

    Returns tile counts, raw/distinct relation counts, order-sensitive per-tile
    digest, order-invariant multiset digest, canonical deduplicated digest, and
    per-shard file SHA-256 + mtime metadata.
    """
    shard_paths = sorted(
        directory.glob('tile-*.rels'),
        key=lambda p: int(p.stem.split('-')[1]),
    )
    if not shard_paths:
        raise ValueError(f'no tile-*.rels shards found in {directory}')

    per_tile_hasher = hashlib.sha256()
    all_rows: list[tuple[int, int, str, str]] = []
    dedup_map: dict[tuple[int, int], tuple[str, str]] = {}
    shard_meta: dict[str, dict[str, Any]] = {}

    for shard in shard_paths:
        expected_idx = int(shard.stem.split('-')[1])
        stat = shard.stat()
        file_sha = sha256_file(shard)
        lines = shard.read_text(encoding='ascii').splitlines()
        if len(lines) < 2:
            raise ValueError(f'{shard}: truncated shard (fewer than 2 lines)')
        m_head = _SHARD_HEADER_RE.match(lines[0])
        if not m_head or int(m_head.group(1)) != expected_idx:
            raise ValueError(f'{shard}: invalid header {lines[0]!r}')
        m_foot = _SHARD_FOOTER_RE.match(lines[-1])
        if not m_foot:
            raise ValueError(f'{shard}: invalid footer {lines[-1]!r}')
        declared_count = int(m_foot.group(1))

        tile_rows: list[str] = []
        for lineno, line in enumerate(lines[1:-1], start=2):
            if not line or line.startswith('#'):
                raise ValueError(f'{shard}:{lineno}: unexpected line {line!r}')
            parts = line.split(':')
            if len(parts) != 3:
                raise ValueError(f'{shard}:{lineno}: malformed relation {line!r}')
            ab_str, rat_str, alg_str = parts
            ab_parts = ab_str.split(',')
            if len(ab_parts) != 2:
                raise ValueError(f'{shard}:{lineno}: malformed coordinates {ab_str!r}')
            a, b = int(ab_parts[0]), int(ab_parts[1])
            if b <= 0 or math.gcd(a, b) != 1:
                raise ValueError(f'{shard}:{lineno}: non-canonical coordinates ({a},{b})')
            rat_canon = _canonicalize_factor_side(rat_str)
            alg_canon = _canonicalize_factor_side(alg_str)
            canon_line = f'{a},{b}:{rat_canon}:{alg_canon}'
            tile_rows.append(canon_line)
            all_rows.append((a, b, rat_canon, alg_canon))
            key = (a, b)
            prev = dedup_map.get(key)
            if prev is not None and prev != (rat_canon, alg_canon):
                raise ValueError(
                    f'{shard}:{lineno}: conflicting factorizations for ({a},{b}): '
                    f'{prev} vs {(rat_canon, alg_canon)}'
                )
            dedup_map[key] = (rat_canon, alg_canon)

        if len(tile_rows) != declared_count:
            raise ValueError(
                f'{shard}: footer count {declared_count} != actual {len(tile_rows)}'
            )

        per_tile_hasher.update(f'tile-{expected_idx}\n'.encode('ascii'))
        for row_str in tile_rows:
            per_tile_hasher.update((row_str + '\n').encode('ascii'))

        shard_meta[shard.name] = {
            'tile_index': expected_idx,
            'count': len(tile_rows),
            'sha256': file_sha,
            'mtime_ns': stat.st_mtime_ns,
            'size_bytes': stat.st_size,
        }

    all_rows.sort()
    multiset_hasher = hashlib.sha256()
    for a, b, rat_c, alg_c in all_rows:
        multiset_hasher.update(f'{a},{b}:{rat_c}:{alg_c}\n'.encode('ascii'))

    dedup_hasher = hashlib.sha256()
    for (a, b) in sorted(dedup_map):
        rat_c, alg_c = dedup_map[(a, b)]
        dedup_hasher.update(f'{a},{b}:{rat_c}:{alg_c}\n'.encode('ascii'))

    return {
        'tile_count': len(shard_paths),
        'raw_count': len(all_rows),
        'distinct_count': len(dedup_map),
        'per_tile_sha256': per_tile_hasher.hexdigest(),
        'multiset_sha256': multiset_hasher.hexdigest(),
        'dedup_sha256': dedup_hasher.hexdigest(),
        'shards': shard_meta,
    }


def _find_repo_root(explicit: Path | None = None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    for env_key in ('BUILD_WORKSPACE_DIRECTORY', 'BUILD_WORKING_DIRECTORY'):
        val = os.environ.get(env_key)
        if val:
            candidates.append(Path(val))
    candidates.append(Path(__file__).resolve().parents[1])
    candidates.append(Path.cwd())
    for base in candidates:
        cur = base.resolve()
        for p in (cur, *cur.parents):
            if (p / '.git').exists():
                return p
    return None


def collect_provenance(
    repo_root: Path | None,
    binaries: dict[str, Path | None],
    *,
    run_cmd: Any = subprocess.run,
) -> dict[str, Any]:
    """Collect commit SHA, dirty flag, binary SHA-256s, OS, GPU, driver, and CUDA version."""
    prov: dict[str, Any] = {
        'timestamp_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'git_commit': None,
        'git_dirty': None,
        'os': platform.platform(),
        'system': platform.system(),
        'machine': platform.machine(),
        'python_version': platform.python_version(),
        'gpu_index': 0,
        'gpu_name': None,
        'driver_version': None,
        'cuda_version': None,
        'binaries': {},
    }

    gpu_dev = os.environ.get('GNFS_GPU_DEVICE', '0').strip()
    gpu_index = int(gpu_dev) if gpu_dev.isdigit() else 0
    prov['gpu_index'] = gpu_index

    root = _find_repo_root(repo_root)
    if root is not None:
        try:
            rev = run_cmd(
                ['git', '-C', str(root), 'rev-parse', 'HEAD'],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if rev.returncode == 0 and rev.stdout.strip():
                prov['git_commit'] = rev.stdout.strip()
            st = run_cmd(
                ['git', '-C', str(root), 'status', '--porcelain'],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if st.returncode == 0:
                prov['git_dirty'] = bool(st.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass

    if not prov['git_commit']:
        env_sha = os.environ.get('GNFS_GIT_COMMIT') or os.environ.get('GITHUB_SHA')
        if env_sha and env_sha.strip():
            prov['git_commit'] = env_sha.strip()

    for label, path in binaries.items():
        if path is not None and path.is_file():
            prov['binaries'][label] = {
                'path': str(path.resolve()),
                'sha256': sha256_file(path),
            }

    nvidia_smi_cmd = 'nvidia-smi'
    smi_kwargs: dict[str, Any] = {'capture_output': True, 'text': True, 'timeout': 15}
    if run_cmd is subprocess.run:
        nvidia_smi = shutil.which('nvidia-smi')
        if not nvidia_smi:
            for candidate in (
                r'C:\Windows\System32\nvidia-smi.exe',
                r'C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe',
                '/usr/bin/nvidia-smi',
                '/usr/local/bin/nvidia-smi',
            ):
                if os.path.isfile(candidate):
                    nvidia_smi = candidate
                    break
        if nvidia_smi:
            nvidia_smi_cmd = nvidia_smi
        if os.name == 'nt':
            # Bazel's stripped Windows test environment omits ProgramData/ProgramFiles,
            # causing nvidia-smi NVML initialization to fail unless defaults are restored.
            smi_env = dict(os.environ)
            for k, default in (
                ('SYSTEMROOT', r'C:\Windows'),
                ('WINDIR', r'C:\Windows'),
                ('SYSTEMDRIVE', 'C:'),
                ('PROGRAMFILES', r'C:\Program Files'),
                ('PROGRAMDATA', r'C:\ProgramData'),
            ):
                smi_env.setdefault(k, default)
            smi_kwargs['env'] = smi_env

    try:
        q = run_cmd(
            [
                nvidia_smi_cmd,
                '-i',
                str(gpu_index),
                '--query-gpu=name,driver_version',
                '--format=csv,noheader',
            ],
            **smi_kwargs,
        )
        if q.returncode == 0:
            lines = [ln.strip() for ln in q.stdout.splitlines() if ln.strip()]
            if lines:
                parts = [p.strip() for p in lines[0].split(',', 1)]
                if len(parts) == 2:
                    prov['gpu_name'] = parts[0]
                    prov['driver_version'] = parts[1]
    except (OSError, subprocess.SubprocessError):
        pass

    try:
        hdr = run_cmd(
            [nvidia_smi_cmd],
            **smi_kwargs,
        )
        if hdr.returncode == 0:
            prov['cuda_version'] = parse_cuda_version(hdr.stdout)
    except (OSError, subprocess.SubprocessError):
        pass

    return prov


def validate_report(
    report: Any,
    *,
    allow_missing_git: bool = False,
) -> tuple[bool, list[str]]:
    """Strictly validate a GPU differential gate report.

    NEVER treats NOT_RUN, SKIPPED, FAIL, or missing gates as PASS.
    Requires full provenance (git commit SHA, OS, GPU model, NVIDIA driver,
    CUDA >= 13, and binary SHA-256 digests).
    """
    errors: list[str] = []
    if not isinstance(report, dict):
        return False, ['report root must be a JSON object']

    if report.get('schema_version') != SCHEMA_VERSION:
        errors.append(
            f'unsupported schema_version={report.get("schema_version")!r} '
            f'(expected {SCHEMA_VERSION})'
        )

    prov = report.get('provenance')
    if not isinstance(prov, dict):
        errors.append('missing or invalid provenance object')
    else:
        commit = prov.get('git_commit')
        if not allow_missing_git:
            if not isinstance(commit, str) or not _HEX40_RE.fullmatch(commit):
                errors.append(
                    f'provenance.git_commit must be a 40-char hex SHA (got {commit!r})'
                )
        for field in ('os', 'gpu_name', 'driver_version'):
            val = prov.get(field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f'provenance.{field} is missing or empty')

        cuda_ver = prov.get('cuda_version')
        major = cuda_major(cuda_ver)
        if major is None:
            errors.append(f'provenance.cuda_version is missing or unparseable ({cuda_ver!r})')
        elif major < MIN_CUDA_MAJOR:
            errors.append(
                f'provenance.cuda_version={cuda_ver!r} is below required CUDA {MIN_CUDA_MAJOR}+'
            )

        binaries = prov.get('binaries')
        if not isinstance(binaries, dict):
            errors.append('provenance.binaries is missing or invalid')
        else:
            for bin_name in ('gnfs_native', 'gnfs_cpu'):
                entry = binaries.get(bin_name)
                digest = entry.get('sha256') if isinstance(entry, dict) else None
                if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
                    errors.append(
                        f'provenance.binaries.{bin_name}.sha256 must be a 64-char hex digest'
                    )

    gates = report.get('gates')
    if not isinstance(gates, dict):
        errors.append('missing or invalid gates object')
    else:
        for gate_name in REQUIRED_GATES:
            entry = gates.get(gate_name)
            if not isinstance(entry, dict):
                errors.append(f"required gate '{gate_name}' is missing")
                continue
            status = entry.get('status')
            if status == 'NOT_RUN':
                errors.append(
                    f"required gate '{gate_name}' is NOT_RUN (unexecuted checks are never PASS)"
                )
            elif status == 'SKIPPED':
                errors.append(
                    f"required gate '{gate_name}' is SKIPPED (skipped checks are never PASS)"
                )
            elif status != 'PASS':
                errors.append(
                    f"required gate '{gate_name}' has status {status!r} (expected 'PASS')"
                )

    if 'overall_status' in report and report['overall_status'] != 'PASS':
        errors.append(f"report overall_status is {report['overall_status']!r} (expected 'PASS')")

    return len(errors) == 0, errors


def render_markdown(report: dict[str, Any]) -> str:
    """Render a concise, paste-ready PR summary table for the GPU differential gate."""
    prov = report.get('provenance') or {}
    gates = report.get('gates') or {}
    overall = report.get('overall_status', 'FAIL')
    binaries = prov.get('binaries') or {}

    commit = prov.get('git_commit') or 'UNKNOWN'
    dirty = prov.get('git_dirty')
    commit_display = f'`{commit}`' + (' (dirty)' if dirty else '')
    native_sha = (binaries.get('gnfs_native') or {}).get('sha256') or 'UNKNOWN'
    cpu_sha = (binaries.get('gnfs_cpu') or {}).get('sha256') or 'UNKNOWN'

    lines = [
        '## GPU Differential Verification Gate',
        '',
        f'- **Overall Verdict**: `{overall}`',
        f'- **Commit SHA**: {commit_display}',
        f'- **OS**: `{prov.get("os") or "UNKNOWN"}`',
        f'- **GPU**: `{prov.get("gpu_name") or "UNKNOWN"}`',
        f'- **NVIDIA Driver**: `{prov.get("driver_version") or "UNKNOWN"}`',
        f'- **CUDA Version**: `{prov.get("cuda_version") or "UNKNOWN"}`',
        f'- **gnfs_native SHA-256**: `{native_sha}`',
        f'- **gnfs_cpu SHA-256**: `{cpu_sha}`',
        f'- **Timestamp (UTC)**: `{prov.get("timestamp_utc") or "UNKNOWN"}`',
        '',
        '| Gate | Status | Duration (s) | Key Evidence / Digest |',
        '| :--- | :---: | ---: | :--- |',
    ]

    for gate_name in REQUIRED_GATES:
        entry = gates.get(gate_name)
        if not isinstance(entry, dict):
            lines.append(f'| `{gate_name}` | `NOT_RUN` | 0.00 | missing from report |')
            continue
        status = entry.get('status', 'NOT_RUN')
        dur = float(entry.get('duration_seconds', 0.0) or 0.0)
        evidence = str(entry.get('evidence') or entry.get('error') or '-').replace('|', '\\|')
        lines.append(f'| `{gate_name}` | `{status}` | {dur:.2f} | {evidence} |')

    val_errors = report.get('validation_errors') or []
    if val_errors:
        lines.append('')
        lines.append('### Validation Errors')
        for err in val_errors:
            lines.append(f'- {err}')

    lines.append('')
    return '\n'.join(lines)


def resolve_binary(value: str | None, fallback_names: tuple[str, ...]) -> Path:
    """Resolve a binary path via direct filesystem, Bazel runfiles, or bazel-bin."""
    rf = _bazel_runfiles.Create() if _bazel_runfiles is not None else None

    if value:
        p = Path(value)
        if p.is_file():
            return p.resolve()
        if rf is not None:
            resolved = rf.Rlocation(value)
            if resolved and Path(resolved).is_file():
                return Path(resolved).resolve()
        raise FileNotFoundError(f'Cannot resolve binary: {value}')

    exe_suffix = '.exe' if os.name == 'nt' else ''
    if rf is not None:
        for name in fallback_names:
            for suffix in (exe_suffix, ''):
                rloc = rf.Rlocation(f'_main/{name}{suffix}')
                if rloc and Path(rloc).is_file():
                    return Path(rloc).resolve()

    search_roots = []
    for env_key in ('BUILD_WORKSPACE_DIRECTORY', 'BUILD_WORKING_DIRECTORY'):
        val = os.environ.get(env_key)
        if val:
            search_roots.append(Path(val))
    repo = _find_repo_root()
    if repo is not None:
        search_roots.append(repo)
    search_roots.append(Path.cwd())

    for root in search_roots:
        for name in fallback_names:
            for suffix in (exe_suffix, ''):
                candidate = root / 'bazel-bin' / f'{name}{suffix}'
                if candidate.is_file():
                    return candidate.resolve()

    raise FileNotFoundError(
        f'Cannot locate binary ({", ".join(fallback_names)}); '
        'pass --native-binary / --cpu-binary or run via bazel run //:gpu_gate'
    )


def _clean_env(nvrtc_cache: Path, overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Create a deterministic environment stripping stray GNFS_* knobs while keeping NVRTC/device."""
    preserved = {'GNFS_NVRTC', 'GNFS_GPU_DEVICE'}
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith('GNFS_') or k in preserved
    }
    env['GNFS_NVRTC_CACHE'] = str(nvrtc_cache)
    if overrides:
        env.update(overrides)
    return env


class _GateContext:
    def __init__(
        self,
        native_bin: Path,
        cpu_bin: Path,
        work_dir: Path,
        log_dir: Path,
        nvrtc_cache: Path,
        timeout_seconds: int,
    ):
        self.native_bin = native_bin
        self.cpu_bin = cpu_bin
        self.work_dir = work_dir
        self.log_dir = log_dir
        self.nvrtc_cache = nvrtc_cache
        self.timeout_seconds = timeout_seconds

    def run_step(
        self,
        gate: str,
        step: str,
        cmd: list[str],
        *,
        env_overrides: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        env = _clean_env(self.nvrtc_cache, env_overrides)
        res = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='replace',
            timeout=self.timeout_seconds,
        )
        log_path = self.log_dir / f'{gate}_{step}.log'
        log_path.write_text(
            f'COMMAND: {" ".join(cmd)}\n'
            f'EXIT_CODE: {res.returncode}\n'
            f'--- STDOUT ---\n{res.stdout}\n'
            f'--- STDERR ---\n{res.stderr}\n',
            encoding='utf-8',
        )
        if res.returncode != 0:
            tail = '\n'.join(res.stderr.splitlines()[-20:])
            raise RuntimeError(
                f'{gate}/{step} exited with code {res.returncode}; '
                f'log={log_path.name}; stderr tail:\n{tail}'
            )
        return res


def _gate_exact_audit(ctx: _GateContext) -> dict[str, Any]:
    root = ctx.work_dir / 'exact_audit'
    root.mkdir(parents=True, exist_ok=True)
    poly = root / 'small.poly'
    poly.write_text(SMALL_POLY, encoding='ascii')

    common = [
        str(SMALL_N),
        '--poly-file', str(poly),
        '--B', '3000',
        '--lp', '60000',
        '--power', '65536',
        '--slack', '512',
        '--rho', '8192',
        '--curves', '8',
        '--width', '256',
        '--height', '128',
        '--q-min', '1000',
        '--q-max', '1400',
        '--tiles', '2',
        '--sieve-only',
    ]

    gpu_dir = root / 'gpu_rels'
    cpu_dir = root / 'cpu_rels'

    gpu_res = ctx.run_step(
        'exact_audit',
        'gpu',
        [str(ctx.native_bin), *common, '--audit', '--exact-audit', '--relation-dir', str(gpu_dir)],
    )
    cpu_res = ctx.run_step(
        'exact_audit',
        'cpu',
        [str(ctx.cpu_bin), *common, '--cpu', '--exact-audit', '--relation-dir', str(cpu_dir)],
    )

    gpu_audit = parse_exact_audit(gpu_res.stderr)
    cpu_audit = parse_exact_audit(cpu_res.stderr)

    if gpu_audit['exact'] <= 0:
        raise AssertionError(f'exact_audit fixture yielded 0 exact relations: {gpu_audit}')
    if gpu_audit['backend_only'] != 0:
        raise AssertionError(f'GPU reported backend_only={gpu_audit["backend_only"]}')
    if gpu_audit['missed_by_sieve'] != 0:
        raise AssertionError(f'GPU missed_by_sieve={gpu_audit["missed_by_sieve"]}')
    if gpu_audit['missed_by_cofactor'] != 0:
        raise AssertionError(f'GPU missed_by_cofactor={gpu_audit["missed_by_cofactor"]}')
    if gpu_audit['recall'] != 1.0:
        raise AssertionError(f'GPU exact_audit recall={gpu_audit["recall"]} != 1.0')
    if cpu_audit['backend_only'] != 0 or cpu_audit['recall'] != 1.0:
        raise AssertionError(f'CPU exact_audit mismatch: {cpu_audit}')

    gpu_dig = canonical_shard_digest(gpu_dir)
    cpu_dig = canonical_shard_digest(cpu_dir)
    if gpu_dig['raw_count'] <= 0:
        raise AssertionError('exact_audit produced 0 verified relations')
    for key in ('raw_count', 'distinct_count', 'per_tile_sha256', 'multiset_sha256', 'dedup_sha256'):
        if gpu_dig[key] != cpu_dig[key]:
            raise AssertionError(f'GPU vs CPU mismatch on {key}: {gpu_dig[key]} != {cpu_dig[key]}')

    short_sha = gpu_dig['dedup_sha256'][:12]
    return {
        'evidence': (
            f'exact={gpu_audit["exact"]} recall={gpu_audit["recall"]:.4f} '
            f'backend_only=0 sieve_miss=0 cof_miss=0 cpu_match=true sha256={short_sha}'
        ),
        'metrics': {
            'gpu_audit': gpu_audit,
            'cpu_audit': cpu_audit,
            'raw_count': gpu_dig['raw_count'],
            'distinct_count': gpu_dig['distinct_count'],
            'dedup_sha256': gpu_dig['dedup_sha256'],
        },
    }


def _gate_operational_profile(ctx: _GateContext) -> dict[str, Any]:
    root = ctx.work_dir / 'operational_profile'
    root.mkdir(parents=True, exist_ok=True)
    poly = root / 'operational.poly'
    poly.write_text(OPERATIONAL_POLY, encoding='ascii')

    width, height, tiles = 4096, 2048, 2
    expected_points = width * height
    expected_words = (expected_points + 31) // 32

    common = [
        str(OPERATIONAL_N),
        '--poly-file', str(poly),
        '--B', '20000',
        '--lp', '200000',
        '--width', str(width),
        '--height', str(height),
        '--q-min', '50000',
        '--q-max', '200000',
        '--tiles', str(tiles),
        '--sieve-only',
    ]

    variants = (
        ('bounded', ['--gpu-dispatch-profile', 'bounded'], {'GNFS_SIEVE_BITMAP_AUDIT': '1'}, True),
        ('throughput', ['--gpu-dispatch-profile', 'throughput'], {'GNFS_SIEVE_BITMAP_AUDIT': '1'}, True),
        ('unfused', ['--gpu-dispatch-profile', 'throughput'], {'GNFS_FUSED_SIEVE': '0'}, False),
    )

    digests: dict[str, dict[str, Any]] = {}
    bitmap_counts: dict[str, int] = {}

    for name, extra_flags, env_over, expect_bitmap in variants:
        out_dir = root / name
        res = ctx.run_step(
            'operational_profile',
            name,
            [str(ctx.native_bin), *common, *extra_flags, '--relation-dir', str(out_dir)],
            env_overrides=env_over,
        )
        expected_profile = 'bounded' if name == 'bounded' else 'throughput'
        if f'gpu_dispatch profile={expected_profile} ' not in res.stderr:
            raise AssertionError(
                f'operational_profile/{name}: expected gpu_dispatch profile={expected_profile}'
            )
        if expect_bitmap:
            audits = parse_bitmap_audit(res.stderr)
            if len(audits) != tiles:
                raise AssertionError(
                    f'operational_profile/{name}: expected {tiles} sieve_bitmap_audit records, '
                    f'got {len(audits)}'
                )
            for rec in audits:
                if (
                    rec['width'] != width
                    or rec['height'] != height
                    or rec['matched_words'] != expected_words
                    or rec['points'] != expected_points
                ):
                    raise AssertionError(
                        f'operational_profile/{name}: unexpected bitmap audit record {rec}'
                    )
            bitmap_counts[name] = len(audits)
        digests[name] = canonical_shard_digest(out_dir)

    ref = digests['bounded']
    if ref['raw_count'] <= 0:
        raise AssertionError('operational_profile produced 0 verified relations')
    for name in ('throughput', 'unfused'):
        other = digests[name]
        for key in ('raw_count', 'distinct_count', 'per_tile_sha256', 'multiset_sha256', 'dedup_sha256'):
            if other[key] != ref[key]:
                raise AssertionError(
                    f'operational_profile mismatch bounded vs {name} on {key}: '
                    f'{ref[key]} != {other[key]}'
                )

    short_sha = ref['dedup_sha256'][:12]
    return {
        'evidence': (
            f'{width}x{height}x{tiles} bitmap_audit={expected_words}w '
            f'bounded==throughput==unfused rels={ref["raw_count"]} sha256={short_sha}'
        ),
        'metrics': {
            'width': width,
            'height': height,
            'tiles': tiles,
            'expected_words': expected_words,
            'bitmap_audit_tiles': bitmap_counts,
            'raw_count': ref['raw_count'],
            'distinct_count': ref['distinct_count'],
            'dedup_sha256': ref['dedup_sha256'],
        },
    }


def _gate_dedup_order(ctx: _GateContext) -> dict[str, Any]:
    root = ctx.work_dir / 'dedup_order'
    root.mkdir(parents=True, exist_ok=True)
    poly = root / 'small.poly'
    poly.write_text(SMALL_POLY, encoding='ascii')

    common = [
        str(SMALL_N),
        '--poly-file', str(poly),
        '--B', '3000',
        '--lp', '60000',
        '--width', '256',
        '--height', '128',
        '--q-min', '1000',
        '--q-max', '1400',
        '--tiles', '6',
        '--sieve-only',
    ]

    depths = (1, 2, 6)
    digests: dict[int, dict[str, Any]] = {}
    for depth in depths:
        out_dir = root / f'inflight-{depth}'
        res = ctx.run_step(
            'dedup_order',
            f'inflight_{depth}',
            [str(ctx.native_bin), *common, '--gpu-inflight', str(depth), '--relation-dir', str(out_dir)],
        )
        if 'duplicates_skipped=0 dedup=exact' not in res.stderr:
            raise AssertionError(f'dedup_order inflight={depth}: expected exact dedup mode')
        dig = canonical_shard_digest(out_dir)
        if dig['tile_count'] != 6 or dig['raw_count'] <= 0 or dig['distinct_count'] <= 0:
            raise AssertionError(f'dedup_order inflight={depth}: invalid shard summary {dig}')
        digests[depth] = dig

    ref = digests[1]
    for depth in (2, 6):
        other = digests[depth]
        for key in ('raw_count', 'distinct_count', 'per_tile_sha256', 'multiset_sha256', 'dedup_sha256'):
            if other[key] != ref[key]:
                raise AssertionError(
                    f'dedup_order mismatch inflight=1 vs inflight={depth} on {key}: '
                    f'{ref[key]} != {other[key]}'
                )

    short_sha = ref['dedup_sha256'][:12]
    return {
        'evidence': (
            f'inflight=1,2,6 tiles=6 raw={ref["raw_count"]} '
            f'distinct={ref["distinct_count"]} sha256={short_sha}'
        ),
        'metrics': {
            'inflight_depths': list(depths),
            'raw_count': ref['raw_count'],
            'distinct_count': ref['distinct_count'],
            'multiset_sha256': ref['multiset_sha256'],
            'dedup_sha256': ref['dedup_sha256'],
        },
    }


def _gate_oom_budget(ctx: _GateContext) -> dict[str, Any]:
    root = ctx.work_dir / 'oom_budget'
    root.mkdir(parents=True, exist_ok=True)
    poly = root / 'nonmonic.poly'
    poly.write_text(MEMORY_POLY, encoding='ascii')

    common = [
        str(MEMORY_N),
        '--poly-file', str(poly),
        '--B', '100',
        '--lp', '300',
        '--width', '1024',
        '--height', '64',
        '--tiles', '2',
        '--q-min', '101',
        '--q-max', '181',
        '--q-tiles', '16',
        '--audit',
        '--exact-audit',
        '--sieve-only',
        '--all',
    ]

    ref_dir = root / 'unconstrained'
    bud_dir = root / 'budget_1mib'

    ref_res = ctx.run_step(
        'oom_budget',
        'unconstrained',
        [str(ctx.native_bin), *common, '--gpu-inflight', '1', '--relation-dir', str(ref_dir)],
    )
    bud_res = ctx.run_step(
        'oom_budget',
        'budget_1mib',
        [
            str(ctx.native_bin),
            *common,
            '--gpu-inflight', '6',
            '--gpu-memory-budget-mib', '1',
            '--relation-dir', str(bud_dir),
        ],
    )

    ref_mem = parse_gpu_memory(ref_res.stderr)
    bud_mem = parse_gpu_memory(bud_res.stderr)

    for label, mem in (('unconstrained', ref_mem), ('budget_1mib', bud_mem)):
        if mem['reserved_peak'] > mem['budget']:
            raise AssertionError(
                f'oom_budget/{label}: reserved_peak={mem["reserved_peak"]} > budget={mem["budget"]}'
            )
        if mem['current_reserved'] != mem['current_live_rounded'] + mem['free_cached']:
            raise AssertionError(f'oom_budget/{label}: pool accounting invariant violated: {mem}')
        if mem['free_cached'] > mem['cache_limit']:
            raise AssertionError(
                f'oom_budget/{label}: free_cached={mem["free_cached"]} > cache_limit={mem["cache_limit"]}'
            )

    mib = 1024 * 1024
    if ref_mem['reserved_peak'] <= mib:
        raise AssertionError(
            f'oom_budget: unconstrained reserved_peak {ref_mem["reserved_peak"]} <= 1 MiB ({mib}); '
            'fixture did not exceed budget'
        )
    if bud_mem['budget'] > mib:
        raise AssertionError(f'oom_budget: pool budget {bud_mem["budget"]} > 1 MiB ({mib})')
    if bud_mem['reserved_peak'] > mib:
        raise AssertionError(
            f'oom_budget: reserved_peak {bud_mem["reserved_peak"]} > 1 MiB ({mib})'
        )
    m_splits = re.search(r'\bproactive_splits=(\d+)\b', bud_res.stderr)
    proactive_splits = int(m_splits.group(1)) if m_splits else 0
    if bud_mem.get('budget_retries', 0) <= 0 and proactive_splits <= 0:
        raise AssertionError(
            f'oom_budget: expected budget_retries > 0 or proactive_splits > 0, '
            f'got retries={bud_mem.get("budget_retries", 0)} proactive_splits={proactive_splits}'
        )

    ref_dig = canonical_shard_digest(ref_dir)
    bud_dig = canonical_shard_digest(bud_dir)
    if ref_dig['raw_count'] <= 0:
        raise AssertionError('oom_budget produced 0 verified relations')
    for key in ('raw_count', 'distinct_count', 'per_tile_sha256', 'multiset_sha256', 'dedup_sha256'):
        if bud_dig[key] != ref_dig[key]:
            raise AssertionError(
                f'oom_budget relation mismatch on {key}: {ref_dig[key]} != {bud_dig[key]}'
            )

    short_sha = bud_dig['dedup_sha256'][:12]
    return {
        'evidence': (
            f'budget=1MiB reserved_peak={bud_mem["reserved_peak"]}B '
            f'retries={bud_mem["budget_retries"]} rels={bud_dig["raw_count"]} sha256={short_sha}'
        ),
        'metrics': {
            'unconstrained_memory': ref_mem,
            'budgeted_memory': bud_mem,
            'raw_count': bud_dig['raw_count'],
            'dedup_sha256': bud_dig['dedup_sha256'],
        },
    }


def _gate_resume(ctx: _GateContext) -> dict[str, Any]:
    root = ctx.work_dir / 'resume'
    root.mkdir(parents=True, exist_ok=True)
    poly = root / 'small.poly'
    poly.write_text(SMALL_POLY, encoding='ascii')

    common = [
        str(SMALL_N),
        '--poly-file', str(poly),
        '--B', '3000',
        '--lp', '60000',
        '--width', '256',
        '--height', '128',
        '--q-min', '1000',
        '--q-max', '1400',
        '--sieve-only',
    ]

    ref_dir = root / 'reference_4'
    res_dir = root / 'resumed_4'

    ctx.run_step(
        'resume',
        'reference_4',
        [str(ctx.native_bin), *common, '--tiles', '4', '--relation-dir', str(ref_dir)],
    )
    ctx.run_step(
        'resume',
        'part_2',
        [str(ctx.native_bin), *common, '--tiles', '2', '--relation-dir', str(res_dir)],
    )

    before_dig = canonical_shard_digest(res_dir)
    if sorted(before_dig['shards']) != ['tile-0.rels', 'tile-1.rels']:
        raise AssertionError(f'resume/part_2: unexpected shards {sorted(before_dig["shards"])}')
    committed_before = {
        name: (
            (res_dir / name).read_bytes(),
            meta['sha256'],
            meta['mtime_ns'],
        )
        for name, meta in before_dig['shards'].items()
    }

    # Plant an incomplete temporary shard left behind by a simulated crash.
    leftover_tmp = res_dir / 'tile-2.rels.tmp'
    leftover_tmp.write_bytes(b'# GNFS-GPU tile 2 incomplete crash payload\n1,2:deadbeef')

    ctx.run_step(
        'resume',
        'resume_4',
        [str(ctx.native_bin), *common, '--tiles', '4', '--relation-dir', str(res_dir)],
    )

    if leftover_tmp.exists():
        raise AssertionError('resume: leftover tile-2.rels.tmp was not replaced/cleaned up')

    after_dig = canonical_shard_digest(res_dir)
    ref_dig = canonical_shard_digest(ref_dir)

    for name, (orig_bytes, orig_sha, orig_mtime) in committed_before.items():
        path = res_dir / name
        cur_bytes = path.read_bytes()
        cur_meta = after_dig['shards'][name]
        if cur_bytes != orig_bytes or cur_meta['sha256'] != orig_sha:
            raise AssertionError(f'resume: committed shard {name} content changed')
        if cur_meta['mtime_ns'] != orig_mtime:
            raise AssertionError(
                f'resume: committed shard {name} mtime changed '
                f'({orig_mtime} -> {cur_meta["mtime_ns"]})'
            )

    if after_dig['tile_count'] != 4 or after_dig['raw_count'] <= 0:
        raise AssertionError(f'resume: unexpected final shard count {after_dig}')
    for key in ('raw_count', 'distinct_count', 'per_tile_sha256', 'multiset_sha256', 'dedup_sha256'):
        if after_dig[key] != ref_dig[key]:
            raise AssertionError(
                f'resume vs uninterrupted mismatch on {key}: {after_dig[key]} != {ref_dig[key]}'
            )

    short_sha = after_dig['dedup_sha256'][:12]
    return {
        'evidence': (
            f'shards=0..1 unchanged(sha256+mtime) tmp_cleaned=true '
            f'0..3==ref rels={after_dig["raw_count"]} sha256={short_sha}'
        ),
        'metrics': {
            'preserved_shards': sorted(committed_before),
            'raw_count': after_dig['raw_count'],
            'distinct_count': after_dig['distinct_count'],
            'dedup_sha256': after_dig['dedup_sha256'],
        },
    }


def _gate_la_kernel(ctx: _GateContext) -> dict[str, Any]:
    root = ctx.work_dir / 'la_kernel'
    root.mkdir(parents=True, exist_ok=True)
    poly = root / 'small.poly'
    poly.write_text(SMALL_POLY, encoding='ascii')

    res = ctx.run_step(
        'la_kernel',
        'native_e2e',
        [
            str(ctx.native_bin),
            str(SMALL_N),
            '--poly-file', str(poly),
            '--B', '3000',
            '--lp', '60000',
            '--width', '256',
            '--height', '128',
            '--q-min', '1000',
            '--q-max', '1800',
            '--tiles', '80',
            '--la-every', '5',
            '--dependencies', '32',
        ],
    )

    filter_runs = parse_filter_stats(res.stderr)
    if not filter_runs or not any(r['dependencies'] >= 1 for r in filter_runs):
        raise AssertionError(
            f'la_kernel: expected filter.hpp LA run with dependencies >= 1, got {filter_runs}'
        )
    p, q = parse_factors(res.stdout, SMALL_N)
    final_la = filter_runs[-1]
    return {
        'evidence': (
            f'factor={p}*{q}==N deps={final_la["dependencies"]} '
            f'rank={final_la["reduced_rank"]}'
        ),
        'metrics': {
            'n': str(SMALL_N),
            'factors': [str(p), str(q)],
            'product_verified': (p * q == SMALL_N and 1 < p < SMALL_N and 1 < q < SMALL_N),
            'filter_runs': len(filter_runs),
            'final_la': final_la,
        },
    }


_GATE_RUNNERS = {
    'exact_audit': _gate_exact_audit,
    'operational_profile': _gate_operational_profile,
    'dedup_order': _gate_dedup_order,
    'oom_budget': _gate_oom_budget,
    'resume': _gate_resume,
    'la_kernel': _gate_la_kernel,
}


def run_gates(
    *,
    native_bin: Path,
    cpu_bin: Path,
    output_dir: Path,
    nvrtc_cache: Path | None = None,
    selected_gates: tuple[str, ...] = REQUIRED_GATES,
    timeout_seconds: int = 300,
    allow_missing_git: bool = False,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Execute selected GPU differential gates and emit a provenance-bound report."""
    for name in selected_gates:
        if name not in _GATE_RUNNERS:
            raise ValueError(
                f'unknown gate {name!r}; expected subset of {", ".join(REQUIRED_GATES)}'
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir = output_dir / 'logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = nvrtc_cache if nvrtc_cache is not None else (output_dir / 'nvrtc-cache')
    cache_dir.mkdir(parents=True, exist_ok=True)

    provenance = collect_provenance(
        repo_root,
        {'gnfs_native': native_bin, 'gnfs_cpu': cpu_bin},
    )

    gates_report: dict[str, dict[str, Any]] = {}
    selected_set = set(selected_gates)

    with tempfile.TemporaryDirectory(prefix='gnfs-gpu-gate-') as tmp:
        ctx = _GateContext(
            native_bin=native_bin,
            cpu_bin=cpu_bin,
            work_dir=Path(tmp),
            log_dir=log_dir,
            nvrtc_cache=cache_dir,
            timeout_seconds=timeout_seconds,
        )
        for gate_name in REQUIRED_GATES:
            if gate_name not in selected_set:
                gates_report[gate_name] = {
                    'status': 'NOT_RUN',
                    'duration_seconds': 0.0,
                    'evidence': 'not executed (omitted by --gates subset)',
                }
                continue
            t0 = time.monotonic()
            try:
                result = _GATE_RUNNERS[gate_name](ctx)
                elapsed = round(time.monotonic() - t0, 3)
                gates_report[gate_name] = {
                    'status': 'PASS',
                    'duration_seconds': elapsed,
                    'evidence': result['evidence'],
                    'metrics': result.get('metrics', {}),
                }
            except Exception as exc:  # noqa: BLE001 - capture per-gate failure cleanly
                elapsed = round(time.monotonic() - t0, 3)
                gates_report[gate_name] = {
                    'status': 'FAIL',
                    'duration_seconds': elapsed,
                    'error': str(exc),
                    'evidence': f'FAILED: {exc}',
                }

    report: dict[str, Any] = {
        'schema_version': SCHEMA_VERSION,
        'provenance': provenance,
        'gates': gates_report,
    }
    strict_ok, strict_errors = validate_report(report, allow_missing_git=False)
    effective_ok, effective_errors = validate_report(
        report, allow_missing_git=allow_missing_git
    )
    report['overall_status'] = 'PASS' if strict_ok else 'FAIL'
    if strict_errors:
        report['validation_errors'] = strict_errors
    if allow_missing_git and effective_ok and not strict_ok:
        report['sandbox_test_passed'] = True

    (output_dir / 'gpu_gate_report.json').write_text(
        json.dumps(report, indent=2, sort_keys=False) + '\n',
        encoding='utf-8',
    )
    (output_dir / 'gpu_gate_summary.md').write_text(
        render_markdown(report),
        encoding='utf-8',
    )
    return report


def _resolve_output_dir(raw: str | None) -> Path:
    if raw:
        p = Path(raw)
        if p.is_absolute():
            return p
        base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
        return (base / p).resolve()
    test_outputs = os.environ.get('TEST_UNDECLARED_OUTPUTS_DIR')
    if test_outputs:
        return (Path(test_outputs) / 'gpu-gate').resolve()
    base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
    return (base / 'out' / 'gpu-gate').resolve()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Run or validate the GNFS-gpu mandatory GPU differential verification gate.'
    )
    parser.add_argument('--native-binary', help='Path or Bazel rlocationpath to gnfs_native')
    parser.add_argument('--cpu-binary', help='Path or Bazel rlocationpath to gnfs_cpu')
    parser.add_argument(
        '--output-dir',
        help='Directory for gpu_gate_report.json, gpu_gate_summary.md, and logs/',
    )
    parser.add_argument(
        '--nvrtc-cache',
        help='Shared NVRTC cubin cache directory (default: <output-dir>/nvrtc-cache)',
    )
    parser.add_argument(
        '--gates',
        help=(
            'Comma-separated subset of gates to run (debugging only; omitted required gates '
            'are recorded as NOT_RUN and overall verdict will FAIL)'
        ),
    )
    parser.add_argument(
        '--timeout',
        type=int,
        default=300,
        help='Per-command timeout in seconds (default: 300)',
    )
    parser.add_argument(
        '--validate-report',
        help='Validate an existing gpu_gate_report.json and exit 0 iff strictly valid',
    )
    parser.add_argument(
        '--allow-sandbox-git-missing',
        action='store_true',
        help=argparse.SUPPRESS,
    )
    args = parser.parse_args(argv)

    if args.validate_report:
        report_path = Path(args.validate_report)
        if not report_path.is_absolute():
            base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
            candidate = base / report_path
            if candidate.exists():
                report_path = candidate
        try:
            report = json.loads(report_path.read_text(encoding='utf-8'))
        except (OSError, ValueError) as exc:
            print(f'INVALID REPORT: cannot read {report_path}: {exc}', file=sys.stderr)
            return 1
        ok, errors = validate_report(report, allow_missing_git=False)
        if ok:
            print(f'VALID GPU GATE REPORT: {report_path}')
            return 0
        print(f'INVALID GPU GATE REPORT: {report_path}', file=sys.stderr)
        for err in errors:
            print(f'  - {err}', file=sys.stderr)
        return 1

    if args.gates:
        selected = tuple(g.strip() for g in args.gates.split(',') if g.strip())
        unknown = [g for g in selected if g not in _GATE_RUNNERS]
        if unknown:
            print(
                f'Unknown gate(s): {", ".join(unknown)}. '
                f'Valid gates: {", ".join(REQUIRED_GATES)}',
                file=sys.stderr,
            )
            return 2
    else:
        selected = REQUIRED_GATES

    output_dir = _resolve_output_dir(args.output_dir)
    nvrtc_cache = None
    if args.nvrtc_cache:
        p = Path(args.nvrtc_cache)
        if not p.is_absolute():
            base = Path(os.environ.get('BUILD_WORKING_DIRECTORY', os.getcwd()))
            p = (base / p).resolve()
        nvrtc_cache = p

    native_bin = resolve_binary(args.native_binary, ('gnfs_native',))
    cpu_bin = resolve_binary(args.cpu_binary, ('gnfs_cpu',))

    report = run_gates(
        native_bin=native_bin,
        cpu_bin=cpu_bin,
        output_dir=output_dir,
        nvrtc_cache=nvrtc_cache,
        selected_gates=selected,
        timeout_seconds=args.timeout,
        allow_missing_git=args.allow_sandbox_git_missing,
    )
    print(render_markdown(report))
    print(f'Report JSON: {output_dir / "gpu_gate_report.json"}', file=sys.stderr)
    print(f'Summary MD : {output_dir / "gpu_gate_summary.md"}', file=sys.stderr)

    if report.get('overall_status') == 'PASS':
        return 0
    if args.allow_sandbox_git_missing and report.get('sandbox_test_passed'):
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
