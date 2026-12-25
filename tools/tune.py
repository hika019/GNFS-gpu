#!/usr/bin/env python3
"""Filter-yield-driven tuning and fixed-region benchmarking for GNFS-gpu (PERF-11).

Strictly separates two workflows:
- ``fixed-region``: Implementation performance comparison (``--binary`` vs
  ``--baseline-binary``) on an identical region, polynomial, and parameter set.
  Enforces exact ``relation_sha256`` equality across variants and repeats and
  rejects parameter-sweep flags.
- ``yield-sweep``: Parameter and polynomial evaluation where relation sets
  differ intentionally. Performs independent relation certificate verification,
  yield/loss and per-tile variance diagnostics, staged conditional search with
  budget pruning, native Msieve ``-nc1`` (or optional CADO) post-filter
  evaluation, Block Lanczos LA cost estimation, and small-sample extrapolation
  guards.
"""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Iterable

if not __package__:
    # Direct script execution puts tools/ on sys.path. Import tools.* within the
    # package so relative imports work, including outside the repository cwd.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools.bench import peak_rss
from tools.feedback import parse_msieve_filter_log
from tools.finish import (
    FIELDS,
    ImportInventory,
    atomic_json,
    cado_command,
    prepare,
    prime32,
    read_job,
    run_cado,
)
from tools.msieve import ExactRelationStore, write_polynomial


SUMMARY_SCHEMA_VERSION = 2
DEFAULT_LA_OPS_PER_SEC = 1.0e9
DEFAULT_MIN_TILES_FOR_EXTRAPOLATION = 10
DEFAULT_MIN_RELATIONS_FOR_EXTRAPOLATION = 100
DEFAULT_MAX_CERT_CHECKS = 10_000
MAX_PRUNED_RECORDED = 200
MAX_CERT_ERRORS_RECORDED = 20

COFACTOR_PRESETS: dict[str, dict[str, int]] = {
    'fast': {'curves': 2, 'ecm_b1': 100, 'ecm_b2': 0, 'rho': 65536},
    'balanced': {'curves': 4, 'ecm_b1': 400, 'ecm_b2': 0, 'rho': 131072},
    'deep': {'curves': 8, 'ecm_b1': 800, 'ecm_b2': 16000, 'rho': 262144},
}
ALLOWED_COFACTOR_KEYS = frozenset({'curves', 'ecm_b1', 'ecm_b2', 'rho', 'k', 'slack'})

SWEEP_FLAGS: tuple[tuple[str, str], ...] = (
    ('lp_values', '--lp-values'),
    ('lpb0_values', '--lpb0-values'),
    ('lpb1_values', '--lpb1-values'),
    ('mfb0_values', '--mfb0-values'),
    ('mfb1_values', '--mfb1-values'),
    ('q_bands', '--q-bands'),
    ('poly_files', '--poly-files'),
    ('geometries', '--geometries'),
    ('fk_min_scales', '--fk-min-scales'),
    ('cofactor_profiles', '--cofactor-profiles'),
)

_TILE_HEADER_RE = re.compile(r'^# GNFS-GPU tile (\d+) q=(\d+) root=(\d+)\b')
_MATRIX_PAREN_RE = re.compile(r'matrix is (\d+) x (\d+)\s*\((\d+)\s+total entries\)', re.I)
_MATRIX_WEIGHT_RE = re.compile(r'matrix is (\d+) x (\d+).*?with weight (\d+)', re.I)
_HEX_TOKEN_RE = re.compile(r'^[0-9a-fA-F]+$')
_MILLER_RABIN_LARGE_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


def is_probable_prime(n: int) -> bool:
    """Deterministic primality test up to 2^64 and 12-base strong MR above."""
    if n < 2:
        return False
    if n <= 0xFFFFFFFFFFFFFFFF:
        return prime32(n)
    for p in _MILLER_RABIN_LARGE_BASES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for base in _MILLER_RABIN_LARGE_BASES:
        x = pow(base, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def homogeneous_eval(coefficients: list[int], a: int, b: int) -> int:
    """Evaluate sum_{i=0..d} c_i * a^i * b^(d-i) using Horner's method."""
    if not coefficients:
        raise ValueError('polynomial coefficients must be non-empty')
    value = coefficients[-1]
    b_pow = 1
    for c in reversed(coefficients[:-1]):
        b_pow *= b
        value = value * a + c * b_pow
    return value


def read_poly_file(path: Path | str) -> dict[str, Any]:
    """Parse a CADO-format polynomial file into structured coefficients."""
    poly_path = Path(path)
    parsed: dict[str, int] = {}
    skew: float | None = None
    for raw_line in poly_path.read_text(encoding='utf-8').splitlines():
        line = raw_line.split('#', 1)[0]
        if ':' not in line:
            continue
        key, value = map(str.strip, line.split(':', 1))
        if key == 'skew':
            skew = float(value)
            continue
        if key in ('n', 'Y0', 'Y1') or re.fullmatch(r'c\d+', key):
            if key in parsed:
                raise ValueError(f'{poly_path}: duplicate polynomial key {key}')
            parsed[key] = int(value)
    for required in ('n', 'Y0', 'Y1'):
        if required not in parsed:
            raise ValueError(f'{poly_path}: missing required polynomial key {required}')
    coeff_indices = sorted(int(k[1:]) for k in parsed if k.startswith('c'))
    if not coeff_indices or coeff_indices != list(range(len(coeff_indices))) or len(coeff_indices) < 4:
        raise ValueError(f'{poly_path}: expected contiguous c0..cd with degree >= 3')
    coefficients = [parsed[f'c{i}'] for i in coeff_indices]
    return {
        'n': parsed['n'],
        'degree': len(coefficients) - 1,
        'y0': parsed['Y0'],
        'y1': parsed['Y1'],
        'coefficients': coefficients,
        'skew': skew,
        'poly_file': str(poly_path.resolve()),
    }


def parse_q_band(spec: str) -> tuple[int, int]:
    """Parse a QMIN:QMAX band specification."""
    parts = spec.strip().split(':')
    if len(parts) != 2:
        raise ValueError(f'invalid q-band {spec!r}; expected QMIN:QMAX')
    try:
        q_min, q_max = int(parts[0]), int(parts[1])
    except ValueError as error:
        raise ValueError(f'invalid q-band integers in {spec!r}') from error
    if q_min < 0 or q_max < 0 or q_min > q_max:
        raise ValueError(f'invalid q-band range {spec!r}; require 0 <= QMIN <= QMAX')
    return q_min, q_max


def parse_geometry(spec: str) -> tuple[int, int]:
    """Parse a WxH tile geometry specification (e.g. 4096x2048)."""
    match = re.fullmatch(r'\s*(\d+)\s*[xX]\s*(\d+)\s*', spec)
    if not match:
        raise ValueError(f'invalid geometry {spec!r}; expected WxH (e.g. 4096x2048)')
    width, height = int(match.group(1)), int(match.group(2))
    if width < 1 or height < 1:
        raise ValueError(f'geometry dimensions must be positive: {spec!r}')
    return width, height


def parse_cofactor_profile(spec: str) -> dict[str, Any]:
    """Parse ``name:k=v,...`` or a built-in cofactor preset name."""
    text = spec.strip()
    if not text:
        raise ValueError('empty cofactor profile')
    if ':' not in text:
        if text in COFACTOR_PRESETS:
            return {'name': text, 'overrides': dict(COFACTOR_PRESETS[text])}
        raise ValueError(
            f'unknown cofactor profile {spec!r}; use name:k=v,... or preset '
            f'{", ".join(sorted(COFACTOR_PRESETS))}'
        )
    name, body = text.split(':', 1)
    name = name.strip()
    if not name or not re.fullmatch(r'[A-Za-z0-9_.-]+', name):
        raise ValueError(f'invalid cofactor profile name: {name!r}')
    overrides: dict[str, int] = dict(COFACTOR_PRESETS.get(name, {}))
    for item in body.split(','):
        item = item.strip()
        if not item:
            continue
        if '=' not in item:
            raise ValueError(f'invalid cofactor setting {item!r} in {spec!r}; expected key=value')
        key, raw_val = map(str.strip, item.split('=', 1))
        if key not in ALLOWED_COFACTOR_KEYS:
            raise ValueError(
                f'unsupported cofactor parameter {key!r} in {spec!r}; '
                f'allowed: {", ".join(sorted(ALLOWED_COFACTOR_KEYS))}'
            )
        try:
            val = int(raw_val)
        except ValueError as error:
            raise ValueError(f'cofactor parameter {key} must be an integer in {spec!r}') from error
        if val < 0:
            raise ValueError(f'cofactor parameter {key} must be nonnegative in {spec!r}')
        overrides[key] = val
    if not overrides:
        raise ValueError(f'cofactor profile {spec!r} specified no parameters')
    return {'name': name, 'overrides': overrides}


def compute_fk_min(width: int, scale: float) -> int:
    """Compute GNFS_FK_MIN integer value from tile width and scale multiplier."""
    if width < 1:
        raise ValueError('width must be positive')
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f'fk-min scale must be positive and finite: {scale}')
    return max(1, min(int(round(width * scale)), 0xFFFFFFFF))


def effective_lp_bound(job: dict[str, Any], side: int) -> int:
    """Return effective upper prime bound for side 0 (rational) or side 1 (algebraic)."""
    lpb = int(job.get(f'lpb{side}', 0) or 0)
    if lpb > 0:
        return 1 << lpb
    return int(job['lp'])


def _iter_directories(directory: Path | str | Iterable[Path | str]) -> list[Path]:
    if isinstance(directory, (Path, str)):
        return [Path(directory)]
    return [Path(d) for d in directory]


def _sorted_tile_paths(directory: Path) -> list[tuple[int, Path]]:
    items: list[tuple[int, Path]] = []
    for path in directory.glob('tile-*.rels'):
        body = path.stem[5:]
        if body.isascii() and body.isdigit():
            items.append((int(body), path))
    items.sort(key=lambda item: item[0])
    return items


def _percentile(sorted_vals: list[float], pct: float) -> float:
    """Linear-interpolation percentile on a non-empty sorted list."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def summarize_tile_counts(counts: list[int]) -> dict[str, Any]:
    """Compute per-tile mean, stdev, median, IQR, min, max, and zero-yield stats."""
    n = len(counts)
    if n == 0:
        return {
            'tile_count': 0,
            'mean_per_tile': 0.0,
            'stdev_per_tile': 0.0,
            'median_per_tile': 0.0,
            'iqr_per_tile': 0.0,
            'min_per_tile': 0,
            'max_per_tile': 0,
            'zero_yield_tiles': 0,
            'zero_yield_fraction': 0.0,
        }
    ordered = sorted(float(c) for c in counts)
    mean_v = float(statistics.fmean(ordered))
    stdev_v = float(statistics.stdev(ordered)) if n >= 2 else 0.0
    median_v = _percentile(ordered, 50.0)
    q1 = _percentile(ordered, 25.0)
    q3 = _percentile(ordered, 75.0)
    zeros = sum(1 for c in counts if c == 0)
    return {
        'tile_count': n,
        'mean_per_tile': mean_v,
        'stdev_per_tile': stdev_v,
        'median_per_tile': median_v,
        'iqr_per_tile': q3 - q1,
        'min_per_tile': int(min(counts)),
        'max_per_tile': int(max(counts)),
        'zero_yield_tiles': zeros,
        'zero_yield_fraction': zeros / float(n),
    }


def collect_tile_records(directory: Path | str | Iterable[Path | str]) -> list[dict[str, Any]]:
    """Inspect all ``tile-*.rels`` shards and collect per-tile yield and q metadata."""
    records: list[dict[str, Any]] = []
    for root in _iter_directories(directory):
        for tile_idx, path in _sorted_tile_paths(root):
            q_val: int | None = None
            raw_count = 0
            seen_local: set[tuple[int, int]] = set()
            with path.open('r', encoding='utf-8', errors='replace') as source:
                for line_no, raw_line in enumerate(source, 1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith('#'):
                        if line_no == 1:
                            m = _TILE_HEADER_RE.match(line)
                            if m:
                                q_val = int(m.group(2))
                        continue
                    raw_count += 1
                    ab = line.split(':', 1)[0]
                    parts = ab.split(',')
                    if len(parts) == 2:
                        try:
                            seen_local.add((int(parts[0]), int(parts[1])))
                        except ValueError:
                            pass
            records.append({
                'path': str(path),
                'tile_index': tile_idx,
                'q': q_val,
                'raw_reports': raw_count,
                'unique_relations': len(seen_local),
            })
    return records


def group_tiles_by_q_bands(
    tile_records: list[dict[str, Any]],
    q_bands: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    """Aggregate per-tile yield statistics across explicit ``(q_min, q_max)`` bands."""
    breakdown: list[dict[str, Any]] = []
    for q_min, q_max in q_bands:
        matched = [
            rec for rec in tile_records
            if rec.get('q') is not None and q_min <= int(rec['q']) <= q_max
        ]
        counts = [int(rec['unique_relations']) for rec in matched]
        raw_total = sum(int(rec['raw_reports']) for rec in matched)
        uniq_total = sum(counts)
        entry = {
            'q_min': q_min,
            'q_max': q_max,
            'label': f'{q_min}:{q_max}',
            'raw_reports': raw_total,
            'unique_relations': uniq_total,
        }
        entry.update(summarize_tile_counts(counts))
        breakdown.append(entry)
    return breakdown


def relation_stats(
    directory: Path | str | Iterable[Path | str],
    bound: int,
    *,
    bound0: int | None = None,
    bound1: int | None = None,
) -> dict[str, Any]:
    """Compute exact deduplicated yield, large-prime loss diagnostics, and per-tile variance.

    Backward-compatible with the original 2-argument call ``relation_stats(dir, B)``.
    Primes strictly greater than ``bound0`` (side 0) or ``bound1`` (side 1) are
    counted as large primes.
    """
    b0 = bound if bound0 is None else bound0
    b1 = bound if bound1 is None else bound1
    side_bounds = (b0, b1)

    seen: set[tuple[int, int]] = set()
    ideals: Counter[tuple[int, int, int]] = Counter()
    digest = hashlib.sha256()
    raw = 0
    smooth = 0
    parity_free = 0
    side0_lp_rels = 0
    side1_lp_rels = 0
    both_lp_rels = 0
    per_tile_raw: list[int] = []
    per_tile_unique: list[int] = []

    for root in _iter_directories(directory):
        for _, path in _sorted_tile_paths(root):
            rows = [
                line.strip()
                for line in path.read_text(encoding='utf-8', errors='replace').splitlines()
                if line.strip() and not line.startswith('#')
            ]
            per_tile_raw.append(len(rows))
            tile_seen: set[tuple[int, int]] = set()
            for line in sorted(rows):
                digest.update((line + '\n').encode('ascii'))
                raw += 1
                ab, rat, alg = line.split(':')
                a, b = map(int, ab.split(','))
                tile_seen.add((a, b))
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                full_smooth = True
                odd_count = 0
                has_lp = [False, False]
                for side, text in enumerate((rat, alg)):
                    factors = Counter(int(p, 16) for p in text.split(',') if p)
                    sb = side_bounds[side]
                    for p, count in factors.items():
                        if p <= sb:
                            continue
                        full_smooth = False
                        has_lp[side] = True
                        if count % 2:
                            # Algebraic columns are prime ideals, not just primes.
                            root_val = (a * pow(b, -1, p)) % p if side and b % p else (p if side else 0)
                            ideals[side, p, root_val] += 1
                            odd_count += 1
                if has_lp[0]:
                    side0_lp_rels += 1
                if has_lp[1]:
                    side1_lp_rels += 1
                if has_lp[0] and has_lp[1]:
                    both_lp_rels += 1
                smooth += int(full_smooth)
                parity_free += int(odd_count == 0)
            per_tile_unique.append(len(tile_seen))

    unique_count = len(seen)
    duplicates = raw - unique_count
    singleton = sum(1 for count in ideals.values() if count == 1)
    side0_ideals = sum(1 for (side, _, _) in ideals if side == 0)
    side1_ideals = sum(1 for (side, _, _) in ideals if side == 1)
    tile_summary = summarize_tile_counts(per_tile_unique)

    result = {
        'raw_reports': raw,
        'unique_relations': unique_count,
        'duplicate_relations': duplicates,
        'duplicate_rate': duplicates / float(raw) if raw > 0 else 0.0,
        'relation_sha256': digest.hexdigest(),
        'full_smooth_relations': smooth,
        'no_large_prime_parity_relations': parity_free,
        'side0_large_prime_relations': side0_lp_rels,
        'side1_large_prime_relations': side1_lp_rels,
        'both_large_prime_relations': both_lp_rels,
        'side0_large_prime_ideals': side0_ideals,
        'side1_large_prime_ideals': side1_ideals,
        'large_prime_ideals': len(ideals),
        'singleton_large_prime_ideals': singleton,
        'singleton_ideal_fraction': singleton / float(len(ideals)) if ideals else 0.0,
        'large_prime_occurrences': sum(ideals.values()),
    }
    result.update(tile_summary)
    return result


def _resolve_bound_limit(lpb: int | None, lp_explicit: int | None, fallback_lp: int | None) -> int | None:
    if lp_explicit is not None and lp_explicit > 0:
        return int(lp_explicit)
    if lpb is not None and lpb > 0:
        lpb_i = int(lpb)
        return (1 << lpb_i) if lpb_i <= 63 else lpb_i
    if fallback_lp is not None and fallback_lp > 0:
        return int(fallback_lp)
    return None


def verify_relation_certificates(
    directory: Path | str | Iterable[Path | str],
    poly_info: dict[str, Any],
    lpb0: int = 0,
    lpb1: int = 0,
    max_checks: int | None = DEFAULT_MAX_CERT_CHECKS,
    *,
    lp: int | None = None,
    lp0: int | None = None,
    lp1: int | None = None,
    max_errors: int = MAX_CERT_ERRORS_RECORDED,
    prime_cache_limit: int = 200_000,
) -> dict[str, Any]:
    """Independently verify mathematical relation certificates across ``tile-*.rels``.

    Checks for each relation ``a,b:rat_hex:alg_hex``:
    - ``b > 0`` and ``gcd(|a|, b) == 1``
    - ``|Y1 * a + Y0 * b|`` equals the exact product of rational prime factors
    - ``|sum(c_i * a^i * b^(d-i))|`` equals the exact product of algebraic prime factors
    - Every reported factor is prime (deterministic Miller-Rabin) and ``<= lp_side``
      when side large-prime bounds are provided.
    """
    y0 = int(poly_info['y0'] if 'y0' in poly_info else poly_info['Y0'])
    y1 = int(poly_info['y1'] if 'y1' in poly_info else poly_info['Y1'])
    coefficients = [int(c) for c in poly_info['coefficients']]
    fallback_lp = lp if lp is not None else poly_info.get('lp')
    bound0 = _resolve_bound_limit(lpb0, lp0, fallback_lp)
    bound1 = _resolve_bound_limit(lpb1, lp1, fallback_lp)
    bounds = (bound0, bound1)

    checked = 0
    valid = 0
    invalid = 0
    errors: list[str] = []
    prime_cache: set[int] = set()
    limit = max_checks if (max_checks is not None and max_checks > 0) else None

    def record_error(location: str, reason: str) -> None:
        nonlocal invalid
        invalid += 1
        if len(errors) < max_errors:
            errors.append(f'{location}: {reason}')

    stop = False
    for root in _iter_directories(directory):
        if stop:
            break
        for _, path in _sorted_tile_paths(root):
            if stop:
                break
            with path.open('r', encoding='utf-8', errors='replace') as source:
                for line_no, raw_line in enumerate(source, 1):
                    line = raw_line.strip()
                    if not line or line.startswith('#'):
                        continue
                    if limit is not None and checked >= limit:
                        stop = True
                        break
                    checked += 1
                    loc = f'{path.name}:{line_no}'
                    parts = line.split(':')
                    if len(parts) != 3:
                        record_error(loc, 'invalid relation format (expected a,b:rat:alg)')
                        continue
                    ab_text, rat_text, alg_text = parts
                    ab_parts = ab_text.split(',')
                    if len(ab_parts) != 2:
                        record_error(loc, 'invalid (a,b) coordinate pair')
                        continue
                    try:
                        a, b = int(ab_parts[0]), int(ab_parts[1])
                    except ValueError:
                        record_error(loc, 'non-integer (a,b) coordinates')
                        continue
                    if b <= 0:
                        record_error(loc, f'invalid b={b} (must be > 0)')
                        continue
                    if math.gcd(abs(a), b) != 1:
                        record_error(loc, f'non-coprime coordinates gcd(|{a}|,{b})!=1')
                        continue
                    rat_norm = y1 * a + y0 * b
                    alg_norm = homogeneous_eval(coefficients, a, b)
                    if rat_norm == 0 or alg_norm == 0:
                        record_error(loc, 'zero norm encountered')
                        continue

                    side_ok = True
                    for side, (text, norm_val, sb) in enumerate(
                        ((rat_text, rat_norm, bounds[0]), (alg_text, alg_norm, bounds[1]))
                    ):
                        product = 1
                        if text:
                            tokens = text.split(',')
                            for tok in tokens:
                                if not tok or not _HEX_TOKEN_RE.match(tok):
                                    record_error(loc, f'side {side}: invalid hex factor {tok!r}')
                                    side_ok = False
                                    break
                                p = int(tok, 16)
                                if p < 2:
                                    record_error(loc, f'side {side}: factor < 2 ({p})')
                                    side_ok = False
                                    break
                                if p not in prime_cache:
                                    if not is_probable_prime(p):
                                        record_error(loc, f'side {side}: composite factor {p}')
                                        side_ok = False
                                        break
                                    if len(prime_cache) < prime_cache_limit:
                                        prime_cache.add(p)
                                if sb is not None and p > sb:
                                    record_error(loc, f'side {side}: factor {p} exceeds bound {sb}')
                                    side_ok = False
                                    break
                                product *= p
                        if not side_ok:
                            break
                        if product != abs(norm_val):
                            record_error(
                                loc,
                                f'side {side}: factor product {product} != |norm| {abs(norm_val)}',
                            )
                            side_ok = False
                            break
                    if side_ok:
                        valid += 1

    return {
        'certificates_checked': checked,
        'certificates_valid': valid,
        'certificates_invalid': invalid,
        'certificates_all_valid': invalid == 0,
        'certificate_errors': errors,
        'bound0': bound0,
        'bound1': bound1,
    }


def evaluate_extrapolation_guard(
    tile_count: int,
    unique_relations: int,
    unique_per_sieve_second: float = 0.0,
    *,
    min_tiles: int = DEFAULT_MIN_TILES_FOR_EXTRAPOLATION,
    min_relations: int = DEFAULT_MIN_RELATIONS_FOR_EXTRAPOLATION,
    target_relations: int = 0,
) -> dict[str, Any]:
    """Block total-time extrapolation on undersized tile or relation samples."""
    reasons: list[str] = []
    if tile_count < min_tiles:
        reasons.append(f'tile_count={tile_count} < min_tiles={min_tiles}')
    if unique_relations < min_relations:
        reasons.append(f'unique_relations={unique_relations} < min_relations={min_relations}')
    if reasons:
        return {
            'extrapolation_allowed': False,
            'extrapolation_warning': (
                'Extrapolation blocked (' + '; '.join(reasons) + '): '
                'small samples MUST NOT be extrapolated to total factorization time.'
            ),
            'extrapolated_sieve_seconds': None,
            'extrapolated_sieve_hours': None,
            'min_tiles_for_extrapolation': min_tiles,
            'min_relations_for_extrapolation': min_relations,
        }
    est_seconds: float | None = None
    est_hours: float | None = None
    if target_relations and target_relations > 0 and unique_per_sieve_second > 0:
        est_seconds = float(target_relations) / float(unique_per_sieve_second)
        est_hours = est_seconds / 3600.0
    return {
        'extrapolation_allowed': True,
        'extrapolation_warning': None,
        'extrapolated_sieve_seconds': est_seconds,
        'extrapolated_sieve_hours': est_hours,
        'min_tiles_for_extrapolation': min_tiles,
        'min_relations_for_extrapolation': min_relations,
    }


def estimate_la_cost(
    rows: int | None,
    cols: int | None,
    nnz: int | None,
    la_ops_per_sec: float = DEFAULT_LA_OPS_PER_SEC,
) -> dict[str, Any]:
    """Estimate GF(2) Block Lanczos linear-algebra cost from post-filter matrix dims.

    Uses ``work_ops = rows * nnz / 64`` (64-bit word-packed iterations) divided
    by the configurable ``la_ops_per_sec`` calibration constant.
    """
    if not math.isfinite(la_ops_per_sec) or la_ops_per_sec <= 0:
        raise ValueError(f'la_ops_per_sec must be positive and finite: {la_ops_per_sec}')
    if rows is None or nnz is None or rows <= 0 or nnz <= 0:
        return {
            'matrix_rows': rows,
            'matrix_cols': cols,
            'matrix_nnz': nnz,
            'la_work_ops': None,
            'la_ops_per_sec': la_ops_per_sec,
            'estimated_la_seconds': None,
            'avg_row_weight': None,
            'matrix_density': None,
        }
    work_ops = (float(rows) * float(nnz)) / 64.0
    est_sec = work_ops / float(la_ops_per_sec)
    avg_weight = float(nnz) / float(rows)
    density = (float(nnz) / (float(rows) * float(cols))) if (cols is not None and cols > 0) else None
    return {
        'matrix_rows': int(rows),
        'matrix_cols': int(cols) if cols is not None else None,
        'matrix_nnz': int(nnz),
        'la_work_ops': work_ops,
        'la_ops_per_sec': float(la_ops_per_sec),
        'estimated_la_seconds': est_sec,
        'avg_row_weight': avg_weight,
        'matrix_density': density,
    }


def parse_msieve_filter_output(log_text: str) -> dict[str, Any]:
    """Parse Msieve ``-nc1`` output via ``tools.feedback`` plus matrix fallbacks."""
    parsed = parse_msieve_filter_log(log_text)
    cleaned = re.sub(r'^\[[^\]\r\n]+\] ', '', log_text, flags=re.M)
    matrix_estimated = False

    if parsed.get('matrix_rows') is None:
        m_weight = _MATRIX_WEIGHT_RE.findall(cleaned)
        if m_weight:
            r, c, w = map(int, m_weight[-1])
            parsed['matrix_rows'] = r
            parsed['matrix_cols'] = c
            parsed['matrix_nnz'] = w
        else:
            m_paren = _MATRIX_PAREN_RE.findall(cleaned)
            if m_paren:
                r, c, w = map(int, m_paren[-1])
                parsed['matrix_rows'] = r
                parsed['matrix_cols'] = c
                parsed['matrix_nnz'] = w
            elif parsed.get('cycles_found') and parsed.get('estimated_matrix_nnz'):
                cycles = int(parsed['cycles_found'])
                parsed['matrix_rows'] = cycles
                parsed['matrix_cols'] = cycles
                parsed['matrix_nnz'] = int(parsed['estimated_matrix_nnz'])
                matrix_estimated = True

    parsed['matrix_estimated'] = matrix_estimated
    if (
        not matrix_estimated
        and parsed.get('matrix_rows') is not None
        and parsed.get('matrix_cols') is not None
    ):
        parsed['post_filter_excess'] = int(parsed['matrix_cols']) - int(parsed['matrix_rows'])
    elif parsed.get('purge_excess') is not None:
        parsed['post_filter_excess'] = int(parsed['purge_excess'])
    else:
        parsed['post_filter_excess'] = None
    return parsed


def _export_relations_for_msieve(
    relation_dirs: list[Path],
    work_dir: Path,
    msieve_dir: Path,
    job: dict[str, Any],
    threads: int,
    poly_file: Path | None = None,
) -> dict[str, int]:
    """Deduplicate relations via ExactRelationStore and publish ``job.dat``."""
    manifest = job.get('manifest')
    if len(relation_dirs) == 1 and poly_file is not None and (relation_dirs[0] / 'manifest.txt').is_file():
        actual_job = read_job(relation_dirs[0], poly_file)
        prepare(relation_dirs[0], work_dir, actual_job, threads=threads)
        store = ExactRelationStore(work_dir, actual_job['manifest'])
        try:
            counts = store.update(threads=threads)
            store.publish(msieve_dir / 'job.dat', actual_job['n'])
            return counts
        finally:
            store.close()

    # Multi-q-band or manifest-free test fixture path: bundle all shards into
    # one gzip stream and ingest through ExactRelationStore for exact (a, b) dedup.
    synth_manifest = manifest or f'tune-msieve n={job["n"]}'
    imports_dir = work_dir / 'imports'
    imports_dir.mkdir(parents=True, exist_ok=True)
    bundle_rel = 'imports/tune-merged.rels.gz'
    bundle_path = work_dir / bundle_rel
    with gzip.open(bundle_path, 'wb', compresslevel=1) as out:
        for rel_dir in relation_dirs:
            for _, shard in _sorted_tile_paths(rel_dir):
                with shard.open('rb') as src:
                    for raw_line in src:
                        stripped = raw_line.rstrip(b'\r\n')
                        if not stripped or stripped.startswith(b'#'):
                            continue
                        out.write(stripped + b'\n')
    # Ensure imports.sqlite3 exists so ExactRelationStore can ATTACH inventory.
    inv = ImportInventory(work_dir, synth_manifest)
    inv.close()
    store = ExactRelationStore(work_dir, synth_manifest)
    try:
        store.import_bundle(bundle_rel)
        raw = store.db.execute('SELECT COALESCE(SUM(reports),0) FROM imported').fetchone()[0]
        distinct = store.db.execute('SELECT COUNT(*) FROM relations').fetchone()[0]
        store.publish(msieve_dir / 'job.dat', job['n'])
        return {
            'raw_reports': int(raw),
            'distinct_relations': int(distinct),
            'duplicate_relations': int(raw - distinct),
        }
    finally:
        store.close()


def run_msieve_filter(
    relation_dirs: Path | str | Iterable[Path | str],
    work_dir: Path,
    job: dict[str, Any],
    msieve_executable: Path | str,
    threads: int = 1,
    *,
    poly_file: Path | None = None,
    la_ops_per_sec: float = DEFAULT_LA_OPS_PER_SEC,
) -> dict[str, Any]:
    """Run native Msieve ``-z -nc1`` filtering without Docker and estimate LA cost."""
    dirs = _iter_directories(relation_dirs)
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    msieve_dir = work_dir / 'msieve'
    msieve_dir.mkdir(parents=True, exist_ok=True)

    write_polynomial(msieve_dir / 'job.fb', job)
    dedup_started = time.perf_counter()
    counts = _export_relations_for_msieve(dirs, work_dir, msieve_dir, job, threads, poly_file=poly_file)
    dedup_seconds = time.perf_counter() - dedup_started

    cmd = [
        str(msieve_executable),
        '-nc1',
        '-z',
        '-s',
        'job.dat',
        '-nf',
        'job.fb',
        '-l',
        'backend.log',
        '-t',
        str(threads),
        '-v',
        str(job['n']),
    ]
    logfile = msieve_dir / 'filter.log'
    started = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=msieve_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding='utf-8',
        errors='replace',
    )
    chunks: list[str] = []
    try:
        if proc.stdout is not None:
            for line in proc.stdout:
                chunks.append(line)
        rc = proc.wait()
    except BaseException:
        proc.terminate()
        proc.wait()
        raise
    filter_seconds = time.perf_counter() - started
    peak_bytes = peak_rss(proc)
    log_text = ''.join(chunks)
    logfile.write_text(log_text, encoding='utf-8')

    parsed = parse_msieve_filter_output(log_text)
    fatal = re.search(
        r'skipped \d+ relations|error[: ].*(?:reading relation|relation product is incorrect)',
        log_text,
        re.I,
    )
    if fatal or (rc != 0 and not parsed.get('needs_more_relations')):
        raise RuntimeError(f'Msieve filter failed (exit {rc}); see {logfile}')

    la = estimate_la_cost(
        parsed.get('matrix_rows'),
        parsed.get('matrix_cols'),
        parsed.get('matrix_nnz'),
        la_ops_per_sec=la_ops_per_sec,
    )
    result = {
        'backend': 'msieve',
        'exit_code': rc,
        'dedup_seconds': dedup_seconds,
        'filter_seconds': filter_seconds,
        'peak_rss_bytes': peak_bytes,
        'raw_reports': counts['raw_reports'],
        'distinct_relations': counts['distinct_relations'],
        'duplicate_relations': counts['duplicate_relations'],
        'free_relations': parsed.get('free_relations'),
        'msieve_duplicates': parsed.get('msieve_duplicates'),
        'singletons': parsed.get('singletons'),
        'cliques': parsed.get('cliques'),
        'purge_relations': parsed.get('purge_relations'),
        'purge_ideals': parsed.get('purge_ideals'),
        'purge_excess': parsed.get('purge_excess'),
        'post_filter_excess': parsed.get('post_filter_excess'),
        'target_excess': parsed.get('target_excess'),
        'recommended_more': parsed.get('recommended_more'),
        'needs_more_relations': bool(parsed.get('needs_more_relations', False)),
        'matrix_rows': parsed.get('matrix_rows'),
        'matrix_cols': parsed.get('matrix_cols'),
        'matrix_nnz': parsed.get('matrix_nnz'),
        'matrix_estimated': bool(parsed.get('matrix_estimated', False)),
        'estimated_la_seconds': la['estimated_la_seconds'],
        'la_estimate': la,
        'log': str(logfile),
    }
    atomic_json(work_dir / 'filtering.json', result)
    return result


def run_cado_filter(
    relation_dir: Path,
    work_dir: Path,
    poly_file: Path,
    image: str,
    threads: int,
    *,
    la_ops_per_sec: float = DEFAULT_LA_OPS_PER_SEC,
) -> dict[str, Any]:
    """Run optional CADO-NFS singleton/purge filter and normalize metrics."""
    actual = read_job(relation_dir, poly_file)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / 'job.poly').write_bytes(poly_file.read_bytes())
    started = time.perf_counter()
    _, qnext = prepare(relation_dir, work_dir, actual, threads)
    cargs = argparse.Namespace(
        work_dir=work_dir,
        image=image,
        threads=threads,
        gpu_binary=None,
        filter_only=True,
        cado_backend='cpu',
        cado_gpus=1,
        cado_lingen='auto',
        cado_mpi=None,
        cado_hosts=None,
    )
    run_cado(cado_command(cargs, actual, qnext), work_dir / 'finish.log', actual['n'])
    filter_seconds = time.perf_counter() - started
    cado = json.loads((work_dir / 'filtering.json').read_text(encoding='utf-8'))
    matrix = cado.get('matrix') if isinstance(cado.get('matrix'), dict) else {}
    rows = cado.get('matrix_rows', matrix.get('rows'))
    cols = cado.get('matrix_cols', matrix.get('cols'))
    nnz = cado.get('matrix_nnz', matrix.get('nnz'))
    la = estimate_la_cost(rows, cols, nnz, la_ops_per_sec=la_ops_per_sec)
    return {
        'backend': 'cado',
        'filter_seconds': filter_seconds,
        'purge_relations': cado.get('purged_relations'),
        'purge_ideals': cado.get('purged_ideals'),
        'purge_excess': cado.get('excess'),
        'post_filter_excess': cado.get('excess'),
        'needs_more_relations': bool(cado.get('needs_more_relations', False)),
        'matrix_rows': rows,
        'matrix_cols': cols,
        'matrix_nnz': nnz,
        'matrix_estimated': False,
        'estimated_la_seconds': la['estimated_la_seconds'],
        'la_estimate': la,
        'cado_filter': cado,
    }


def compute_effective_yield_score(metrics: dict[str, Any]) -> tuple[float, dict[str, Any]]:
    """Compute post-filter, LA-aware effective yield score (not raw rel/s).

    Invalid certificates always force score 0.0. When filter results exist,
    scores surviving post-purge relations weighted by excess ratio divided by
    combined ``sieve_seconds + filter_seconds + estimated_la_seconds``. Without
    filtering, discounts large-prime relations by ``1 - singleton_ideal_fraction``.
    """
    if int(metrics.get('certificates_invalid', 0) or 0) > 0:
        return 0.0, {'basis': 'invalid_certificates', 'effective_relations': 0.0, 'effective_seconds': 0.0}

    unique_rels = float(metrics.get('unique_relations', 0) or 0)
    sieve_sec = float(metrics.get('sieve_seconds', 0.0) or 0.0)
    if unique_rels <= 0.0 or sieve_sec <= 0.0:
        return 0.0, {'basis': 'zero_yield', 'effective_relations': 0.0, 'effective_seconds': sieve_sec}

    filt = metrics.get('filter_result') if isinstance(metrics.get('filter_result'), dict) else None
    singleton_frac = float(metrics.get('singleton_ideal_fraction', 0.0) or 0.0)
    full_smooth = float(metrics.get('full_smooth_relations', 0) or 0)

    if filt is not None:
        filter_sec = float(filt.get('filter_seconds', 0.0) or 0.0)
        la_sec = float(filt.get('estimated_la_seconds', 0.0) or 0.0)
        effective_sec = max(1e-9, sieve_sec + filter_sec + la_sec)
        purge_rels = filt.get('purge_relations')
        purge_ideals = filt.get('purge_ideals')
        if purge_rels is not None and purge_ideals is not None:
            eff_rels = max(0.0, float(purge_rels))
            surplus_factor = (eff_rels / float(purge_ideals)) if purge_ideals > 0 else 1.0
            score = (eff_rels * surplus_factor) / effective_sec
            return score, {
                'basis': 'post_filter_purge_and_la',
                'effective_relations': eff_rels,
                'surplus_factor': surplus_factor,
                'sieve_seconds': sieve_sec,
                'filter_seconds': filter_sec,
                'estimated_la_seconds': la_sec,
                'effective_seconds': effective_sec,
            }
        # Fallback if filter ran but did not report purge_relations/ideals.
        non_singleton = full_smooth + max(0.0, unique_rels - full_smooth) * max(0.0, 1.0 - singleton_frac)
        score = non_singleton / effective_sec
        return score, {
            'basis': 'post_filter_la_fallback',
            'effective_relations': non_singleton,
            'sieve_seconds': sieve_sec,
            'filter_seconds': filter_sec,
            'estimated_la_seconds': la_sec,
            'effective_seconds': effective_sec,
        }

    # Unfiltered fallback: full-smooth relations keep full weight; LP relations
    # are discounted by singleton fraction so bloated LP bounds do not dominate.
    lp_rels = max(0.0, unique_rels - full_smooth)
    eff_rels = full_smooth + lp_rels * max(0.0, 1.0 - singleton_frac)
    score = eff_rels / max(1e-9, sieve_sec)
    return score, {
        'basis': 'unfiltered_non_singleton_yield',
        'effective_relations': eff_rels,
        'singleton_ideal_fraction': singleton_frac,
        'sieve_seconds': sieve_sec,
        'effective_seconds': sieve_sec,
    }


def rank_trials(trials: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rank evaluated trials by effective yield score (certificates valid first)."""
    def sort_key(item: dict[str, Any]) -> tuple[int, float, float, float]:
        certs_ok = 1 if int(item.get('certificates_invalid', 0) or 0) == 0 else 0
        eff_score = float(item.get('effective_yield_score', 0.0) or 0.0)
        excess = item.get('post_filter_excess')
        excess_key = float(excess) if excess is not None else float('-inf')
        uniq_rate = float(item.get('unique_per_sieve_second', 0.0) or 0.0)
        return (certs_ok, eff_score, excess_key, uniq_rate)

    ranked = sorted(trials, key=sort_key, reverse=True)
    for idx, entry in enumerate(ranked, 1):
        entry['rank'] = idx
    return ranked


def _config_key(cfg: dict[str, Any]) -> tuple[Any, ...]:
    cp = cfg.get('cofactor_profile')
    cp_key = (cp['name'], tuple(sorted(cp['overrides'].items()))) if cp else None
    return (
        str(cfg['poly_file']),
        cfg.get('lp'),
        cfg.get('lpb0'),
        cfg.get('lpb1'),
        cfg.get('mfb0'),
        cfg.get('mfb1'),
        cfg.get('width'),
        cfg.get('height'),
        cfg.get('fk_min_scale'),
        cp_key,
    )


def format_trial_id(cfg: dict[str, Any], index: int) -> str:
    """Create a deterministic, filesystem-safe identifier for a trial config."""
    parts = [f't{index:03d}']
    if cfg.get('lpb0') or cfg.get('lpb1'):
        parts.append(f'lpb{cfg.get("lpb0", 0)}-{cfg.get("lpb1", 0)}')
    else:
        parts.append(f'lp{cfg.get("lp", 0)}')
    if cfg.get('mfb0') or cfg.get('mfb1'):
        parts.append(f'mfb{cfg.get("mfb0", 0)}-{cfg.get("mfb1", 0)}')
    parts.append(f'{cfg["width"]}x{cfg["height"]}')
    if cfg.get('fk_min_scale') is not None:
        parts.append(f'fk{cfg["fk_min_scale"]:g}')
    if cfg.get('cofactor_profile'):
        parts.append(f'cf-{cfg["cofactor_profile"]["name"]}')
    return '_'.join(parts)


def build_search_axes(base_job: dict[str, Any], args: argparse.Namespace) -> dict[str, list[Any]]:
    """Build candidate lists for every search axis from CLI args and base job."""
    poly_files = [Path(p).resolve() for p in args.poly_files] if getattr(args, 'poly_files', None) else [args.poly_file]

    lpb0_vals = list(dict.fromkeys(args.lpb0_values)) if getattr(args, 'lpb0_values', None) else [base_job.get('lpb0', 0)]
    lpb1_vals = list(dict.fromkeys(args.lpb1_values)) if getattr(args, 'lpb1_values', None) else [base_job.get('lpb1', 0)]
    mfb0_vals = list(dict.fromkeys(args.mfb0_values)) if getattr(args, 'mfb0_values', None) else [base_job.get('mfb0', 0)]
    mfb1_vals = list(dict.fromkeys(args.mfb1_values)) if getattr(args, 'mfb1_values', None) else [base_job.get('mfb1', 0)]

    has_side_lp = bool(getattr(args, 'lpb0_values', None) or getattr(args, 'lpb1_values', None))
    if getattr(args, 'lp_values', None):
        lp_vals = list(dict.fromkeys(args.lp_values))
    elif has_side_lp or any(
        getattr(args, name, None)
        for name in ('mfb0_values', 'mfb1_values', 'poly_files', 'geometries', 'fk_min_scales', 'cofactor_profiles', 'q_bands')
    ):
        lp_vals = [base_job['lp']]
    else:
        # Backward-compatible default sweep when no sweep flags are passed.
        lp_vals = list(dict.fromkeys([
            base_job['lp'],
            max(base_job['B'], base_job['lp'] // 2),
            max(base_job['B'], base_job['lp'] // 4),
        ]))

    if getattr(args, 'geometries', None):
        geometries = list(dict.fromkeys(parse_geometry(g) for g in args.geometries))
    else:
        geometries = [(int(base_job['width']), int(base_job['height']))]

    if getattr(args, 'fk_min_scales', None):
        fk_scales: list[float | None] = list(dict.fromkeys(float(s) for s in args.fk_min_scales))
    else:
        fk_scales = [None]

    if getattr(args, 'cofactor_profiles', None):
        cofactor_profiles: list[dict[str, Any] | None] = [
            parse_cofactor_profile(spec) for spec in args.cofactor_profiles
        ]
    else:
        cofactor_profiles = [None]

    if getattr(args, 'q_bands', None):
        q_bands = list(dict.fromkeys(parse_q_band(b) for b in args.q_bands))
    elif args.q_min is not None or args.q_max is not None:
        q_bands = [(args.q_min or 0, args.q_max or 0)]
    elif base_job.get('q_min') or base_job.get('q_max'):
        q_bands = [(int(base_job.get('q_min', 0)), int(base_job.get('q_max', 0)))]
    else:
        q_bands = [(0, 0)]

    return {
        'poly_files': poly_files,
        'lp_values': lp_vals,
        'lpb0_values': lpb0_vals,
        'lpb1_values': lpb1_vals,
        'mfb0_values': mfb0_vals,
        'mfb1_values': mfb1_vals,
        'geometries': geometries,
        'fk_min_scales': fk_scales,
        'cofactor_profiles': cofactor_profiles,
        'q_bands': q_bands,
    }


def apply_trial_config(
    base_job: dict[str, Any],
    config: dict[str, Any],
    *,
    poly_cache: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Materialize a job dict and env overrides for a single trial configuration."""
    job = dict(base_job)
    poly_path = Path(config['poly_file']).resolve()
    if poly_cache is not None and str(poly_path) in poly_cache:
        poly_info = poly_cache[str(poly_path)]
    elif poly_path.is_file():
        poly_info = read_poly_file(poly_path)
        if poly_cache is not None:
            poly_cache[str(poly_path)] = poly_info
    else:
        poly_info = None

    if poly_info is not None:
        job.update(
            n=poly_info['n'],
            degree=poly_info['degree'],
            y0=poly_info['y0'],
            y1=poly_info['y1'],
            coefficients=list(poly_info['coefficients']),
        )

    lp = int(config['lp'])
    old_lp = int(base_job['lp'])
    job['lp'] = lp
    job['lpb0'] = int(config['lpb0'])
    job['lpb1'] = int(config['lpb1'])
    job['mfb0'] = int(config['mfb0'])
    job['mfb1'] = int(config['mfb1'])
    job['width'] = int(config['width'])
    job['height'] = int(config['height'])

    # Preserve default rho auto-scaling when LP changes unless overridden.
    default_old_rho = int(max(1000, min(1 << 24, 8 * math.sqrt(max(1, old_lp)))))
    if int(base_job.get('rho', 0)) == default_old_rho:
        eff_lp = max(effective_lp_bound(job, 0), effective_lp_bound(job, 1))
        job['rho'] = int(max(1000, min(1 << 24, 8 * math.sqrt(max(1, eff_lp)))))

    cp = config.get('cofactor_profile')
    if cp is not None:
        for key, value in cp['overrides'].items():
            job[key] = int(value)

    env_overrides: dict[str, str] = {}
    if config.get('fk_min_scale') is not None:
        env_overrides['GNFS_FK_MIN'] = str(compute_fk_min(job['width'], float(config['fk_min_scale'])))

    return job, env_overrides


def _make_config(
    poly_file: Path,
    lp: int,
    lpb0: int,
    lpb1: int,
    mfb0: int,
    mfb1: int,
    geom: tuple[int, int],
    fk_scale: float | None,
    cofactor_profile: dict[str, Any] | None,
    q_bands: list[tuple[int, int]],
) -> dict[str, Any]:
    return {
        'poly_file': str(poly_file),
        'lp': int(lp),
        'lpb0': int(lpb0),
        'lpb1': int(lpb1),
        'mfb0': int(mfb0),
        'mfb1': int(mfb1),
        'width': int(geom[0]),
        'height': int(geom[1]),
        'fk_min_scale': float(fk_scale) if fk_scale is not None else None,
        'cofactor_profile': cofactor_profile,
        'q_bands': [list(b) for b in q_bands],
    }


def _select_within_budget(
    candidates: list[dict[str, Any]],
    budget: int,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically keep anchor + seeded subset up to budget."""
    if budget <= 0 or len(candidates) <= budget:
        return list(candidates), []
    if budget == 1:
        return [candidates[0]], candidates[1:]
    # Always retain the anchor candidate (index 0), then deterministically sample.
    rest = list(candidates[1:])
    chosen_indices = set(rng.sample(range(len(rest)), budget - 1))
    kept = [candidates[0]] + [rest[i] for i in range(len(rest)) if i in chosen_indices]
    pruned = [rest[i] for i in range(len(rest)) if i not in chosen_indices]
    return kept, pruned


def run_conditional_search(
    axes: dict[str, list[Any]],
    evaluator: Callable[[dict[str, Any], int], dict[str, Any]],
    *,
    max_trials: int = 24,
    top_k: int = 2,
    seed: int = 0,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Execute full-grid or deterministic staged conditional search with pruning.

    Stages when ``full_cartesian_size > max_trials > 0``:
      1. Primary yield axes (``poly_files``, ``lp``, ``lpb0``, ``lpb1``, ``mfb0``, ``mfb1``)
         at anchor geometry/FK/cofactor settings.
      2. Tile geometry & FK threshold axes (``geometries``, ``fk_min_scales``)
         expanded around the top-``top_k`` Stage 1 winners.
      3. Cofactor strategy axis (``cofactor_profiles``) expanded around the
         top-``top_k`` winners from Stages 1+2.
    """
    if top_k < 1:
        raise ValueError('top_k must be >= 1')
    rng = random.Random(seed)
    q_bands = axes['q_bands']

    primary_tuples = list(itertools.product(
        axes['poly_files'],
        axes['lp_values'],
        axes['lpb0_values'],
        axes['lpb1_values'],
        axes['mfb0_values'],
        axes['mfb1_values'],
    ))
    stage2_tuples = list(itertools.product(axes['geometries'], axes['fk_min_scales']))
    stage3_vals = list(axes['cofactor_profiles'])

    full_size = len(primary_tuples) * len(stage2_tuples) * len(stage3_vals)
    plan: dict[str, Any] = {
        'strategy': 'full_grid' if (max_trials <= 0 or full_size <= max_trials) else 'staged_conditional',
        'seed': seed,
        'max_trials': max_trials,
        'top_k': top_k,
        'full_cartesian_size': full_size,
        'axes': {
            'poly_files': [str(p) for p in axes['poly_files']],
            'lp_values': list(axes['lp_values']),
            'lpb0_values': list(axes['lpb0_values']),
            'lpb1_values': list(axes['lpb1_values']),
            'mfb0_values': list(axes['mfb0_values']),
            'mfb1_values': list(axes['mfb1_values']),
            'geometries': [f'{w}x{h}' for w, h in axes['geometries']],
            'fk_min_scales': list(axes['fk_min_scales']),
            'cofactor_profiles': [cp['name'] if cp else None for cp in axes['cofactor_profiles']],
            'q_bands': [f'{a}:{b}' for a, b in q_bands],
        },
        'stages': [],
        'pruned_candidates': [],
    }

    evaluated: list[dict[str, Any]] = []
    seen_keys: set[tuple[Any, ...]] = set()
    trial_counter = 0

    def record_pruned(cfg: dict[str, Any], reason: str) -> None:
        if len(plan['pruned_candidates']) < MAX_PRUNED_RECORDED:
            plan['pruned_candidates'].append({
                'config': cfg,
                'reason': reason,
            })

    def eval_cfg(cfg: dict[str, Any], stage_name: str) -> dict[str, Any]:
        nonlocal trial_counter
        trial_counter += 1
        key = _config_key(cfg)
        seen_keys.add(key)
        res = evaluator(cfg, trial_counter)
        res.setdefault('trial_id', format_trial_id(cfg, trial_counter))
        res.setdefault('config', cfg)
        res['search_stage'] = stage_name
        evaluated.append(res)
        return res

    if plan['strategy'] == 'full_grid':
        for p_tup, s2_tup, cf in itertools.product(primary_tuples, stage2_tuples, stage3_vals):
            cfg = _make_config(*p_tup, s2_tup[0], s2_tup[1], cf, q_bands)
            eval_cfg(cfg, 'full_grid')
        plan['stages'].append({
            'stage': 'full_grid',
            'scheduled': len(evaluated),
            'evaluated': len(evaluated),
            'pruned': 0,
        })
        plan['evaluated_count'] = len(evaluated)
        plan['pruned_count'] = 0
        return evaluated, plan

    # Staged conditional search with deterministic budget allocation.
    anchor_geom, anchor_fk = stage2_tuples[0]
    anchor_cf = stage3_vals[0]

    has_s2 = len(stage2_tuples) > 1
    has_s3 = len(stage3_vals) > 1
    # Reserve slots for secondary stages when they have multiple options,
    # keeping Stage 1 >= 1 and total evaluations strictly <= max_trials.
    reserve_s3 = (
        min(top_k * (len(stage3_vals) - 1), max(1, max_trials // 4))
        if has_s3 and max_trials >= 3 else 0
    )
    reserve_s2 = (
        min(top_k * (len(stage2_tuples) - 1), max(1, (max_trials - reserve_s3) // 3))
        if has_s2 and (max_trials - reserve_s3) >= 2 else 0
    )
    s1_budget = max(1, max_trials - reserve_s2 - reserve_s3)

    s1_all = [_make_config(*p_tup, anchor_geom, anchor_fk, anchor_cf, q_bands) for p_tup in primary_tuples]
    s1_run, s1_pruned = _select_within_budget(s1_all, s1_budget, rng)
    for cfg in s1_pruned:
        record_pruned(cfg, 'stage1_budget_limit')

    s1_results = [eval_cfg(cfg, 'stage1_primary') for cfg in s1_run]
    s1_ranked = rank_trials(list(s1_results))
    s1_winners = s1_ranked[: min(top_k, len(s1_ranked))]
    for loser in s1_ranked[len(s1_winners):]:
        record_pruned(loser['config'], 'stage1_screen_not_promoted')
    plan['stages'].append({
        'stage': 'stage1_primary',
        'total_candidates': len(s1_all),
        'evaluated': len(s1_results),
        'promoted_top_k': [w['trial_id'] for w in s1_winners],
        'pruned': len(s1_pruned) + max(0, len(s1_ranked) - len(s1_winners)),
    })

    # Stage 2: expand geometry & FK scale around Stage 1 winners.
    remaining = max(0, max_trials - len(evaluated))
    s2_budget = max(0, remaining - reserve_s3) if has_s3 else remaining
    s2_candidates: list[dict[str, Any]] = []
    if has_s2 and s2_budget > 0:
        for winner in s1_winners:
            wc = winner['config']
            for geom, fk_scale in stage2_tuples:
                cfg = _make_config(
                    Path(wc['poly_file']),
                    wc['lp'],
                    wc['lpb0'],
                    wc['lpb1'],
                    wc['mfb0'],
                    wc['mfb1'],
                    geom,
                    fk_scale,
                    anchor_cf,
                    q_bands,
                )
                if _config_key(cfg) not in seen_keys:
                    s2_candidates.append(cfg)
    s2_run, s2_pruned = _select_within_budget(s2_candidates, s2_budget, rng)
    for cfg in s2_pruned:
        record_pruned(cfg, 'stage2_budget_limit')
    s2_results = [eval_cfg(cfg, 'stage2_geometry_fk') for cfg in s2_run]
    combined_12 = rank_trials(list(evaluated))
    s2_winners = combined_12[: min(top_k, len(combined_12))]
    plan['stages'].append({
        'stage': 'stage2_geometry_fk',
        'total_candidates': len(s2_candidates),
        'evaluated': len(s2_results),
        'promoted_top_k': [w['trial_id'] for w in s2_winners],
        'pruned': len(s2_pruned),
    })

    # Stage 3: expand cofactor profiles around top-K Stage 1+2 winners.
    remaining = max(0, max_trials - len(evaluated))
    s3_candidates: list[dict[str, Any]] = []
    if has_s3 and remaining > 0:
        for winner in s2_winners:
            wc = winner['config']
            for cf in stage3_vals:
                cfg = _make_config(
                    Path(wc['poly_file']),
                    wc['lp'],
                    wc['lpb0'],
                    wc['lpb1'],
                    wc['mfb0'],
                    wc['mfb1'],
                    (wc['width'], wc['height']),
                    wc['fk_min_scale'],
                    cf,
                    q_bands,
                )
                if _config_key(cfg) not in seen_keys:
                    s3_candidates.append(cfg)
    s3_run, s3_pruned = _select_within_budget(s3_candidates, remaining, rng)
    for cfg in s3_pruned:
        record_pruned(cfg, 'stage3_budget_limit')
    s3_results = [eval_cfg(cfg, 'stage3_cofactor') for cfg in s3_run]
    plan['stages'].append({
        'stage': 'stage3_cofactor',
        'total_candidates': len(s3_candidates),
        'evaluated': len(s3_results),
        'pruned': len(s3_pruned),
    })

    plan['evaluated_count'] = len(evaluated)
    plan['pruned_count'] = max(0, full_size - len(evaluated))
    return evaluated, plan


def command(
    binary: Path | str,
    n: int,
    poly: Path | str,
    directory: Path | str,
    job: dict[str, Any],
    tiles: int,
) -> list[str]:
    """Construct the native GNFS ``--sieve-only`` CLI invocation."""
    cmd = [
        str(binary),
        str(n),
        '--poly-file',
        str(poly),
        '--relation-dir',
        str(directory),
        '--sieve-only',
        '--tiles',
        str(tiles),
    ]
    for field in FIELDS:
        value = job[field]
        if field == 'all':
            if value:
                cmd.append('--all')
        elif field == 'q':
            if value or not job['q_min']:
                cmd += ['--q', str(value)]
        elif field not in ('q_min', 'q_max') or value:
            cmd += ['--' + field.replace('_', '-'), str(value)]
    return cmd


def run_sample(
    binary: Path | str,
    poly: Path | str,
    directory: Path,
    job: dict[str, Any],
    tiles: int,
    env: dict[str, str],
) -> dict[str, Any]:
    """Run one sieve sample and collect timing, yield, and per-tile statistics."""
    if directory.exists():
        raise ValueError(f'benchmark directory already exists: {directory}; use a new --work-dir')
    directory.mkdir(parents=True)
    logfile = directory / 'sieve.log'
    started = time.perf_counter()
    with logfile.open('w', encoding='utf-8') as log:
        subprocess.run(
            command(binary, job['n'], poly, directory, job, tiles),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            check=True,
        )
    process_seconds = time.perf_counter() - started
    text = logfile.read_text(encoding='utf-8', errors='replace')
    wall = re.search(
        r'time backend_seconds=([\d.eE+-]+) host_seconds=([\d.eE+-]+) wall_seconds=([\d.eE+-]+)',
        text,
    )
    fb = re.search(r'factor base:.*?(?:fb_setup_seconds|seconds)=([\d.eE+-]+)', text)
    if not wall or not fb:
        raise ValueError(f'incomplete sieve timing: {logfile}')
    sieve_seconds = float(wall[3])
    stats = relation_stats(directory, job['B'])
    stats.update(
        process_seconds=process_seconds,
        setup_seconds=float(fb[1]),
        backend_seconds=float(wall[1]),
        sieve_seconds=sieve_seconds,
        directory=str(directory),
    )
    stats['unique_per_sieve_second'] = stats['unique_relations'] / sieve_seconds if sieve_seconds > 0 else 0.0
    stats['unique_per_process_second'] = stats['unique_relations'] / process_seconds if process_seconds > 0 else 0.0
    stats['full_smooth_per_sieve_second'] = stats['full_smooth_relations'] / sieve_seconds if sieve_seconds > 0 else 0.0
    return stats


def has_sweep_args(args: argparse.Namespace) -> list[str]:
    """Return CLI names of any parameter-sweep arguments provided."""
    found: list[str] = []
    for attr, flag in SWEEP_FLAGS:
        val = getattr(args, attr, None)
        if val:
            found.append(flag)
    return found


def resolve_mode(args: argparse.Namespace) -> str:
    """Resolve and strictly enforce separation between fixed-region and yield-sweep."""
    sweep_flags = has_sweep_args(args)
    has_baseline = getattr(args, 'baseline_binary', None) is not None
    mode = getattr(args, 'mode', 'auto')

    if mode == 'fixed-region':
        if sweep_flags:
            raise ValueError(
                'fixed-region mode forbids parameter sweep flags ('
                + ', '.join(sweep_flags)
                + '); use --mode yield-sweep for parameter comparisons'
            )
        return 'fixed-region'

    if mode == 'yield-sweep':
        if has_baseline:
            raise ValueError(
                'yield-sweep mode cannot be combined with --baseline-binary; '
                'use --mode fixed-region for implementation A/B benchmarks'
            )
        return 'yield-sweep'

    # Auto mode: infer cleanly, rejecting mixed A/B + sweep requests.
    if has_baseline and sweep_flags:
        raise ValueError(
            'cannot combine --baseline-binary (fixed-region) with parameter sweep flags ('
            + ', '.join(sweep_flags)
            + '); pass --mode fixed-region without sweep flags or --mode yield-sweep without --baseline-binary'
        )
    if sweep_flags:
        return 'yield-sweep'
    if has_baseline:
        return 'fixed-region'
    return 'yield-sweep'


def resolve_filter_backend(args: argparse.Namespace) -> str:
    """Resolve filtering backend with native Msieve first and CADO optional."""
    backend = getattr(args, 'filter_backend', 'auto')
    want_filter = bool(getattr(args, 'filter', False))
    msieve_bin = getattr(args, 'msieve_binary', None)
    if backend == 'none':
        if want_filter:
            raise ValueError('--filter cannot be combined with --filter-backend none')
        return 'none'
    if backend in ('msieve', 'cado'):
        return backend
    if want_filter or msieve_bin is not None:
        return 'msieve'
    return 'none'


def resolve_msieve_executable(explicit: Path | None) -> Path:
    """Locate the native Msieve executable (explicit path, Bazel runfile, or PATH)."""
    if explicit is not None:
        resolved = Path(explicit).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f'msieve binary not found: {resolved}')
        return resolved
    try:
        from tools.gnfs import msieve_binary  # optional; not required by tune_lib
        return Path(msieve_binary())
    except (ImportError, FileNotFoundError, OSError):
        pass
    which = shutil.which('msieve')
    if which:
        return Path(which).resolve()
    raise FileNotFoundError(
        'native msieve binary not found; pass --msieve-binary PATH or use --filter-backend cado|none'
    )


def render_summary_markdown(summary: dict[str, Any]) -> str:
    """Render a concise Markdown comparison report for ``summary.md``."""
    lines: list[str] = []
    mode = summary['mode']
    lines.append(f'# GNFS-gpu Tuning Summary (`{mode}`)')
    lines.append('')
    lines.append(f'- **Mode**: `{mode}`')
    lines.append(f'- **Filter backend**: `{summary["filter_backend"]}`')
    lines.append(f'- **LA calibration**: `{summary["la_ops_per_sec"]:.3g}` ops/s (`work_ops = rows * nnz / 64`)')
    guard = summary['extrapolation_guard']
    lines.append(
        f'- **Extrapolation guard**: `min_tiles >= {guard["min_tiles"]}`, '
        f'`min_relations >= {guard["min_relations"]}`'
    )
    plan = summary.get('search_plan')
    if plan:
        lines.append(
            f'- **Search plan**: `{plan["strategy"]}` '
            f'({plan["evaluated_count"]} evaluated / {plan["full_cartesian_size"]} total, '
            f'{plan["pruned_count"]} pruned, seed={plan["seed"]})'
        )
    if summary.get('best_trial_id'):
        lines.append(f'- **Best trial**: `{summary["best_trial_id"]}`')
    lines.append('')

    comp = summary.get('comparison')
    if comp:
        lines.append('## Fixed-Region Comparison (`before` vs `after`)')
        lines.append('')
        lines.append(f'- **Exact relation SHA-256 match**: `{comp["relation_sha256_match"]}` (`{comp["relation_sha256"][:16]}...`)')
        lines.append(f'- **Sieve speedup**: `{comp["sieve_speedup"]:.3f}x`')
        lines.append(f'- **Process speedup**: `{comp["process_speedup"]:.3f}x`')
        lines.append(f'- **Backend speedup**: `{comp["backend_speedup"]:.3f}x`')
        lines.append('')

    trials = summary.get('ranking') or summary.get('trials') or []
    lines.append('## Trials')
    lines.append('')
    lines.append(
        '| Rank | Trial / Variant | Config | Unique | Dup % | Zero-Tile % | Certs (ok/bad) '
        '| Excess | Matrix (RxC / NNZ) | Est LA (s) | Uniq/s (sieve) | Eff Score | Extrap |'
    )
    lines.append('|---:|---|---|---:|---:|---:|---|---:|---|---:|---:|---:|---|')
    for t in trials:
        rank = t.get('rank', '-')
        ident = t.get('trial_id') or t.get('variant', '-')
        cfg = t.get('config') or {}
        if cfg:
            lpb_s = (
                f'lpb={cfg.get("lpb0", 0)}/{cfg.get("lpb1", 0)}'
                if (cfg.get('lpb0') or cfg.get('lpb1'))
                else f'lp={cfg.get("lp", t.get("lp", "-"))}'
            )
            geom_s = f'{cfg.get("width", "-")}x{cfg.get("height", "-")}'
            cfg_str = f'{lpb_s} {geom_s}'
            if cfg.get('fk_min_scale') is not None:
                cfg_str += f' fk={cfg["fk_min_scale"]:g}'
            if cfg.get('cofactor_profile'):
                cfg_str += f' cf={cfg["cofactor_profile"]["name"]}'
        else:
            cfg_str = f'lp={t.get("lp", "-")}'
        uniq = t.get('unique_relations', 0)
        dup_pct = 100.0 * float(t.get('duplicate_rate', 0.0) or 0.0)
        zero_pct = 100.0 * float(t.get('zero_yield_fraction', 0.0) or 0.0)
        c_ok = t.get('certificates_valid', '-')
        c_bad = t.get('certificates_invalid', '-')
        cert_s = f'{c_ok}/{c_bad}'
        excess = t.get('post_filter_excess')
        excess_s = str(excess) if excess is not None else '-'
        mr, mc, mn = t.get('matrix_rows'), t.get('matrix_cols'), t.get('matrix_nnz')
        mat_s = f'{mr}x{mc} / {mn}' if (mr is not None and mn is not None) else '-'
        la_s = f'{t["estimated_la_seconds"]:.2f}' if t.get('estimated_la_seconds') is not None else '-'
        u_rate = float(t.get('unique_per_sieve_second', 0.0) or 0.0)
        eff = float(t.get('effective_yield_score', 0.0) or 0.0)
        extrap_s = 'OK' if t.get('extrapolation_allowed') else 'BLOCKED'
        lines.append(
            f'| {rank} | `{ident}` | {cfg_str} | {uniq} | {dup_pct:.1f}% | {zero_pct:.1f}% '
            f'| {cert_s} | {excess_s} | {mat_s} | {la_s} | {u_rate:.2f} | {eff:.2f} | {extrap_s} |'
        )
    lines.append('')

    warnings = [
        (t.get('trial_id') or t.get('variant', '-'), t['extrapolation_warning'])
        for t in trials
        if t.get('extrapolation_warning')
    ]
    if warnings:
        lines.append('## Extrapolation Guard Warnings')
        lines.append('')
        for ident, msg in warnings:
            lines.append(f'- `{ident}`: {msg}')
        lines.append('')

    multi_band_trials = [t for t in trials if t.get('q_band_breakdown') and len(t['q_band_breakdown']) > 1]
    if multi_band_trials:
        lines.append('## Per-q-Band Breakdown')
        lines.append('')
        lines.append('| Trial | q-Band | Tiles | Unique | Mean/Tile | Stdev | Median | IQR | Zero-Tile % |')
        lines.append('|---|---|---:|---:|---:|---:|---:|---:|---:|')
        for t in multi_band_trials:
            ident = t.get('trial_id', '-')
            for b in t['q_band_breakdown']:
                lines.append(
                    f'| `{ident}` | `{b["label"]}` | {b["tile_count"]} | {b["unique_relations"]} '
                    f'| {b["mean_per_tile"]:.2f} | {b["stdev_per_tile"]:.2f} '
                    f'| {b["median_per_tile"]:.2f} | {b["iqr_per_tile"]:.2f} '
                    f'| {100.0 * b["zero_yield_fraction"]:.1f}% |'
                )
        lines.append('')

    return '\n'.join(lines)


def _aggregate_repeats(runs: list[dict[str, Any]], *, require_identical_hash: bool) -> dict[str, Any]:
    if not runs:
        raise ValueError('no runs to aggregate')
    if require_identical_hash and len({r['relation_sha256'] for r in runs}) != 1:
        raise ValueError('relation output changed across repeated identical runs')
    summary = dict(runs[0])
    summary.pop('repeat', None)
    summary['repeats'] = len(runs)
    for key in (
        'process_seconds',
        'setup_seconds',
        'backend_seconds',
        'sieve_seconds',
        'unique_per_sieve_second',
        'unique_per_process_second',
        'full_smooth_per_sieve_second',
    ):
        summary[key] = float(statistics.median(float(r[key]) for r in runs))
    return summary


def _run_q_bands_once(
    binary: Path,
    poly_file: Path,
    trial_dir: Path,
    job: dict[str, Any],
    q_bands: list[tuple[int, int]],
    tiles: int,
    env: dict[str, str],
) -> tuple[dict[str, Any], list[Path], list[dict[str, Any]]]:
    """Run one repeat across one or more q-bands and aggregate tile/yield stats."""
    if len(q_bands) == 1:
        q_min, q_max = q_bands[0]
        band_job = dict(job)
        if q_min or q_max:
            band_job.update(q=0, q_min=q_min, q_max=q_max)
        stats = run_sample(binary, poly_file, trial_dir, band_job, tiles, env)
        breakdown = [{
            'q_min': q_min,
            'q_max': q_max,
            'label': f'{q_min}:{q_max}',
            'tile_count': stats['tile_count'],
            'raw_reports': stats['raw_reports'],
            'unique_relations': stats['unique_relations'],
            'mean_per_tile': stats['mean_per_tile'],
            'stdev_per_tile': stats['stdev_per_tile'],
            'median_per_tile': stats['median_per_tile'],
            'iqr_per_tile': stats['iqr_per_tile'],
            'zero_yield_tiles': stats['zero_yield_tiles'],
            'zero_yield_fraction': stats['zero_yield_fraction'],
            'sieve_seconds': stats['sieve_seconds'],
            'unique_per_sieve_second': stats['unique_per_sieve_second'],
        }]
        return stats, [trial_dir], breakdown

    band_dirs: list[Path] = []
    breakdown: list[dict[str, Any]] = []
    proc_sec = 0.0
    setup_sec = 0.0
    backend_sec = 0.0
    sieve_sec = 0.0
    for idx, (q_min, q_max) in enumerate(q_bands):
        band_job = dict(job, q=0, q_min=q_min, q_max=q_max)
        bdir = trial_dir / f'qband-{idx}-{q_min}-{q_max}'
        bstats = run_sample(binary, poly_file, bdir, band_job, tiles, env)
        band_dirs.append(bdir)
        proc_sec += bstats['process_seconds']
        setup_sec += bstats['setup_seconds']
        backend_sec += bstats['backend_seconds']
        sieve_sec += bstats['sieve_seconds']
        breakdown.append({
            'q_min': q_min,
            'q_max': q_max,
            'label': f'{q_min}:{q_max}',
            'tile_count': bstats['tile_count'],
            'raw_reports': bstats['raw_reports'],
            'unique_relations': bstats['unique_relations'],
            'mean_per_tile': bstats['mean_per_tile'],
            'stdev_per_tile': bstats['stdev_per_tile'],
            'median_per_tile': bstats['median_per_tile'],
            'iqr_per_tile': bstats['iqr_per_tile'],
            'zero_yield_tiles': bstats['zero_yield_tiles'],
            'zero_yield_fraction': bstats['zero_yield_fraction'],
            'sieve_seconds': bstats['sieve_seconds'],
            'unique_per_sieve_second': bstats['unique_per_sieve_second'],
        })

    combined = relation_stats(band_dirs, job['B'])
    combined.update(
        process_seconds=proc_sec,
        setup_seconds=setup_sec,
        backend_seconds=backend_sec,
        sieve_seconds=sieve_sec,
        directory=str(trial_dir),
        unique_per_sieve_second=combined['unique_relations'] / sieve_sec if sieve_sec > 0 else 0.0,
        unique_per_process_second=combined['unique_relations'] / proc_sec if proc_sec > 0 else 0.0,
        full_smooth_per_sieve_second=combined['full_smooth_relations'] / sieve_sec if sieve_sec > 0 else 0.0,
    )
    return combined, band_dirs, breakdown


def _attach_filter_and_score(
    summary: dict[str, Any],
    relation_dirs: list[Path],
    filter_work: Path,
    job: dict[str, Any],
    poly_file: Path,
    *,
    filter_backend: str,
    msieve_exec: Path | None,
    cado_image: str,
    threads: int,
    la_ops_per_sec: float,
    min_tiles: int,
    min_relations: int,
    target_relations: int,
) -> dict[str, Any]:
    """Attach optional filter metrics, LA estimate, effective score, and extrapolation guard."""
    filter_result: dict[str, Any] | None = None
    if filter_backend == 'msieve':
        assert msieve_exec is not None
        filter_result = run_msieve_filter(
            relation_dirs,
            filter_work,
            job,
            msieve_exec,
            threads=threads,
            poly_file=poly_file,
            la_ops_per_sec=la_ops_per_sec,
        )
    elif filter_backend == 'cado':
        if len(relation_dirs) != 1:
            raise ValueError('CADO filter backend only supports a single relation directory; use --filter-backend msieve for multi-q-band sweeps')
        filter_result = run_cado_filter(
            relation_dirs[0],
            filter_work,
            poly_file,
            cado_image,
            threads,
            la_ops_per_sec=la_ops_per_sec,
        )
        summary['cado_filter'] = filter_result['cado_filter']

    if filter_result is not None:
        summary['filter_result'] = filter_result
        summary['post_filter_excess'] = filter_result.get('post_filter_excess')
        summary['matrix_rows'] = filter_result.get('matrix_rows')
        summary['matrix_cols'] = filter_result.get('matrix_cols')
        summary['matrix_nnz'] = filter_result.get('matrix_nnz')
        summary['estimated_la_seconds'] = filter_result.get('estimated_la_seconds')
    else:
        summary['filter_result'] = None
        summary['post_filter_excess'] = None
        summary['matrix_rows'] = None
        summary['matrix_cols'] = None
        summary['matrix_nnz'] = None
        summary['estimated_la_seconds'] = None

    eff_score, components = compute_effective_yield_score(summary)
    summary['effective_yield_score'] = eff_score
    summary['score_components'] = components

    guard = evaluate_extrapolation_guard(
        int(summary.get('tile_count', 0)),
        int(summary.get('unique_relations', 0)),
        float(summary.get('unique_per_sieve_second', 0.0)),
        min_tiles=min_tiles,
        min_relations=min_relations,
        target_relations=target_relations,
    )
    summary.update(guard)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('auto', 'fixed-region', 'yield-sweep'), default='auto',
                   help='strict comparison mode: fixed-region (A/B same relations) or yield-sweep (parameter search)')
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--baseline-binary', type=Path,
                   help='baseline binary for fixed-region implementation comparison')
    p.add_argument('--poly-file', type=Path, required=True)
    p.add_argument('--poly-files', type=Path, nargs='+',
                   help='multiple candidate polynomial files for yield-sweep mode')
    p.add_argument('--reference-dir', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, required=True)
    p.add_argument('--tiles', type=int, default=220)
    p.add_argument('--repeat', type=int, default=3)
    p.add_argument('--q-min', type=int)
    p.add_argument('--q-max', type=int)
    p.add_argument('--q-bands', nargs='+', metavar='QMIN:QMAX',
                   help='evaluate each candidate across one or more q-bands (e.g. 100000:110000 500000:510000)')
    p.add_argument('--lp-values', type=int, nargs='+', help='large-prime bounds (uint32, >= B)')
    p.add_argument('--lpb0-values', type=int, nargs='+', help='rational side large-prime bits (lpb0)')
    p.add_argument('--lpb1-values', type=int, nargs='+', help='algebraic side large-prime bits (lpb1)')
    p.add_argument('--mfb0-values', type=int, nargs='+', help='rational side cofactor bit bound (mfb0)')
    p.add_argument('--mfb1-values', type=int, nargs='+', help='algebraic side cofactor bit bound (mfb1)')
    p.add_argument('--geometries', nargs='+', metavar='WxH',
                   help='tile geometries to sweep (e.g. 4096x2048 8192x4096)')
    p.add_argument('--fk-min-scales', type=float, nargs='+',
                   help='GNFS_FK_MIN multipliers of tile width w (e.g. 16 32 64 128)')
    p.add_argument('--cofactor-profiles', nargs='+',
                   help='cofactor profiles name:k=v,... or preset (fast, balanced, deep)')
    p.add_argument('--max-trials', type=int, default=24,
                   help='max trials in yield-sweep before conditional staged pruning (0 = unlimited)')
    p.add_argument('--top-k', type=int, default=2,
                   help='top candidates promoted between conditional search stages')
    p.add_argument('--seed', type=int, default=0,
                   help='deterministic RNG seed for conditional search pruning')
    p.add_argument('--filter', action='store_true',
                   help='run post-filter evaluation (defaults to native Msieve unless --filter-backend cado)')
    p.add_argument('--filter-backend', choices=('none', 'auto', 'msieve', 'cado'), default='auto',
                   help='filter backend: native msieve (default with --filter/--msieve-binary), cado, or none')
    p.add_argument('--msieve-binary', type=Path, help='path to native Msieve executable')
    p.add_argument('--la-ops-per-sec', type=float, default=DEFAULT_LA_OPS_PER_SEC,
                   help='Block Lanczos calibration throughput in bit-packed element ops/s')
    p.add_argument('--max-cert-checks', type=int, default=DEFAULT_MAX_CERT_CHECKS,
                   help='max relations verified per trial in yield-sweep (0 = verify all)')
    p.add_argument('--min-tiles-for-extrapolation', type=int, default=DEFAULT_MIN_TILES_FOR_EXTRAPOLATION,
                   help='minimum tiles required before allowing total-time extrapolation')
    p.add_argument('--min-relations-for-extrapolation', type=int, default=DEFAULT_MIN_RELATIONS_FOR_EXTRAPOLATION,
                   help='minimum unique relations required before allowing total-time extrapolation')
    p.add_argument('--target-relations', type=int, default=0,
                   help='optional target relation count for guarded total sieve-time extrapolation')
    p.add_argument('--summary-md', type=Path,
                   help='output path for Markdown summary (default: <work-dir>/summary.md)')
    p.add_argument('--image', default='cado-nfs-local')
    p.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    p.add_argument('--skip-warmup', action='store_true',
                   help='skip the 1-tile NVRTC/cubin warmup run before measuring')
    return p


def run_tuning(args: argparse.Namespace) -> dict[str, Any]:
    """Execute fixed-region or yield-sweep tuning and write summary.json & summary.md."""
    if min(args.tiles, args.repeat, args.threads) < 1:
        raise ValueError('tiles, repeat, threads must be positive')
    if args.max_trials < 0:
        raise ValueError('max-trials must be >= 0')
    if args.top_k < 1:
        raise ValueError('top-k must be >= 1')
    if not math.isfinite(args.la_ops_per_sec) or args.la_ops_per_sec <= 0:
        raise ValueError('la-ops-per-sec must be positive and finite')
    if args.min_tiles_for_extrapolation < 1 or args.min_relations_for_extrapolation < 1:
        raise ValueError('extrapolation thresholds must be positive')

    mode = resolve_mode(args)
    filter_backend = resolve_filter_backend(args)

    for key in ('binary', 'baseline_binary', 'poly_file', 'reference_dir', 'work_dir', 'msieve_binary', 'summary_md'):
        val = getattr(args, key, None)
        if val is not None:
            setattr(args, key, Path(val).resolve())

    msieve_exec = resolve_msieve_executable(args.msieve_binary) if filter_backend == 'msieve' else None

    job = read_job(args.reference_dir, args.poly_file)
    if args.q_min is not None:
        job.update(q=0, q_min=args.q_min)
    if args.q_max is not None:
        job['q_max'] = args.q_max

    args.work_dir.mkdir(parents=True, exist_ok=True)
    base_env = os.environ.copy()
    base_env.pop('GNFS_PROFILE', None)
    base_env['GNFS_NVRTC_CACHE'] = str(args.work_dir / 'nvrtc-cache')

    # Warm NVRTC/cubin caches separately; never counted in measurements.
    if not getattr(args, 'skip_warmup', False):
        warm_targets = [('after', args.binary)]
        if mode == 'fixed-region' and args.baseline_binary:
            warm_targets.append(('before', args.baseline_binary))
        for name, binary in warm_targets:
            run_sample(binary, args.poly_file, args.work_dir / ('warm-' + name), job, 1, base_env)

    records: list[dict[str, Any]] = []
    summary_md_path = args.summary_md or (args.work_dir / 'summary.md')

    if mode == 'fixed-region':
        variants = [('after', args.binary)]
        if args.baseline_binary:
            variants.append(('before', args.baseline_binary))
        first_after_dir: Path | None = None
        for repeat in range(args.repeat):
            order = variants if repeat % 2 == 0 else list(reversed(variants))
            for name, binary in order:
                directory = args.work_dir / f'fixed-{name}-{repeat}'
                stats = run_sample(binary, args.poly_file, directory, job, args.tiles, base_env)
                stats.update(lp=job['lp'], variant=name, repeat=repeat, trial_id=name)
                records.append(stats)
                if first_after_dir is None and name == 'after':
                    first_after_dir = directory
                print(json.dumps(stats), flush=True)
                atomic_json(args.work_dir / 'measurements.json', records)

        # Strict exact-equivalence enforcement across repeats AND variants.
        all_hashes = {r['relation_sha256'] for r in records}
        if len(all_hashes) != 1:
            by_var = {name: sorted({r['relation_sha256'] for r in records if r['variant'] == name})
                      for name, _ in variants}
            raise ValueError(
                f'fixed-region mode detected relation set mismatch across variants/repeats: {by_var}'
            )

        trials: list[dict[str, Any]] = []
        for name, _ in variants:
            runs = [r for r in records if r['variant'] == name]
            agg = _aggregate_repeats(runs, require_identical_hash=True)
            agg['variant'] = name
            agg['trial_id'] = name
            trials.append(agg)

        assert first_after_dir is not None
        for agg in trials:
            if agg['variant'] == 'after':
                _attach_filter_and_score(
                    agg,
                    [first_after_dir],
                    args.work_dir / 'filter-fixed-after',
                    job,
                    args.poly_file,
                    filter_backend=filter_backend,
                    msieve_exec=msieve_exec,
                    cado_image=args.image,
                    threads=args.threads,
                    la_ops_per_sec=args.la_ops_per_sec,
                    min_tiles=args.min_tiles_for_extrapolation,
                    min_relations=args.min_relations_for_extrapolation,
                    target_relations=args.target_relations,
                )
            else:
                _attach_filter_and_score(
                    agg,
                    [first_after_dir],
                    args.work_dir / 'filter-fixed-before',
                    job,
                    args.poly_file,
                    filter_backend='none',
                    msieve_exec=None,
                    cado_image=args.image,
                    threads=args.threads,
                    la_ops_per_sec=args.la_ops_per_sec,
                    min_tiles=args.min_tiles_for_extrapolation,
                    min_relations=args.min_relations_for_extrapolation,
                    target_relations=args.target_relations,
                )

        comparison: dict[str, Any] | None = None
        if len(trials) == 2:
            after_s = next(t for t in trials if t['variant'] == 'after')
            before_s = next(t for t in trials if t['variant'] == 'before')
            comparison = {
                'relation_sha256_match': after_s['relation_sha256'] == before_s['relation_sha256'],
                'relation_sha256': after_s['relation_sha256'],
                'sieve_speedup': before_s['sieve_seconds'] / max(1e-9, after_s['sieve_seconds']),
                'process_speedup': before_s['process_seconds'] / max(1e-9, after_s['process_seconds']),
                'backend_speedup': before_s['backend_seconds'] / max(1e-9, after_s['backend_seconds']),
                'unique_per_sieve_second_ratio': (
                    after_s['unique_per_sieve_second'] / max(1e-9, before_s['unique_per_sieve_second'])
                    if before_s['unique_per_sieve_second'] > 0 else None
                ),
            }

        summary = {
            'schema_version': SUMMARY_SCHEMA_VERSION,
            'mode': 'fixed-region',
            'filter_backend': filter_backend,
            'la_ops_per_sec': args.la_ops_per_sec,
            'extrapolation_guard': {
                'min_tiles': args.min_tiles_for_extrapolation,
                'min_relations': args.min_relations_for_extrapolation,
            },
            'comparison': comparison,
            'trials': trials,
            'ranking': trials,
            'best_trial_id': 'after',
        }
        atomic_json(args.work_dir / 'summary.json', summary)
        summary_md_path.write_text(render_summary_markdown(summary), encoding='utf-8')
        return summary

    # Yield-sweep mode: validate axes, run staged conditional search, verify
    # certificates independently (never assert equal relation_sha256 across configs).
    axes = build_search_axes(job, args)
    if any(not job['B'] <= lp <= 0xFFFFFFFF for lp in axes['lp_values']):
        raise ValueError('lp values must fit uint32 and be >= B')
    for axis_name in ('lpb0_values', 'lpb1_values'):
        if any(not 0 <= b <= 48 for b in axes[axis_name]):
            raise ValueError(f'{axis_name} must be in 0..48')
    for axis_name in ('mfb0_values', 'mfb1_values'):
        if any(not 0 <= b <= 256 for b in axes[axis_name]):
            raise ValueError(f'{axis_name} must be in 0..256')

    poly_cache: dict[str, dict[str, Any]] = {}
    q_bands = axes['q_bands']

    def evaluate_trial(cfg: dict[str, Any], trial_idx: int) -> dict[str, Any]:
        trial_id = format_trial_id(cfg, trial_idx)
        trial_job, env_overrides = apply_trial_config(job, cfg, poly_cache=poly_cache)
        trial_env = dict(base_env)
        trial_env.update(env_overrides)
        poly_path = Path(cfg['poly_file']).resolve()

        runs: list[dict[str, Any]] = []
        first_band_dirs: list[Path] = []
        first_breakdown: list[dict[str, Any]] = []
        for repeat in range(args.repeat):
            tdir = args.work_dir / f'{trial_id}-r{repeat}'
            stats, band_dirs, breakdown = _run_q_bands_once(
                args.binary, poly_path, tdir, trial_job, q_bands, args.tiles, trial_env
            )
            stats.update(
                trial_id=trial_id,
                lp=trial_job['lp'],
                lpb0=trial_job['lpb0'],
                lpb1=trial_job['lpb1'],
                mfb0=trial_job['mfb0'],
                mfb1=trial_job['mfb1'],
                width=trial_job['width'],
                height=trial_job['height'],
                variant='after',
                repeat=repeat,
            )
            records.append(stats)
            runs.append(stats)
            if repeat == 0:
                first_band_dirs = band_dirs
                first_breakdown = breakdown
            print(json.dumps(stats), flush=True)
            atomic_json(args.work_dir / 'measurements.json', records)

        # Identical repeats of the same config should be deterministic, while
        # different configs intentionally produce different relation sets.
        agg = _aggregate_repeats(runs, require_identical_hash=True)
        agg['trial_id'] = trial_id
        agg['config'] = cfg
        agg['env_overrides'] = env_overrides
        agg['q_band_breakdown'] = first_breakdown

        certs = verify_relation_certificates(
            first_band_dirs,
            trial_job,
            lpb0=trial_job['lpb0'],
            lpb1=trial_job['lpb1'],
            max_checks=args.max_cert_checks if args.max_cert_checks > 0 else None,
            lp=trial_job['lp'],
        )
        agg.update(certs)

        _attach_filter_and_score(
            agg,
            first_band_dirs,
            args.work_dir / f'filter-{trial_id}',
            trial_job,
            poly_path,
            filter_backend=filter_backend,
            msieve_exec=msieve_exec,
            cado_image=args.image,
            threads=args.threads,
            la_ops_per_sec=args.la_ops_per_sec,
            min_tiles=args.min_tiles_for_extrapolation,
            min_relations=args.min_relations_for_extrapolation,
            target_relations=args.target_relations,
        )
        return agg

    evaluated, search_plan = run_conditional_search(
        axes,
        evaluate_trial,
        max_trials=args.max_trials,
        top_k=args.top_k,
        seed=args.seed,
    )
    ranking = rank_trials(list(evaluated))
    best_id = ranking[0]['trial_id'] if ranking else None

    summary = {
        'schema_version': SUMMARY_SCHEMA_VERSION,
        'mode': 'yield-sweep',
        'filter_backend': filter_backend,
        'la_ops_per_sec': args.la_ops_per_sec,
        'extrapolation_guard': {
            'min_tiles': args.min_tiles_for_extrapolation,
            'min_relations': args.min_relations_for_extrapolation,
        },
        'search_plan': search_plan,
        'best_trial_id': best_id,
        'ranking': ranking,
        'trials': evaluated,
    }
    atomic_json(args.work_dir / 'summary.json', summary)
    summary_md_path.write_text(render_summary_markdown(summary), encoding='utf-8')
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_tuning(args)
    print(f'results: {args.work_dir / "summary.json"}', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.SubprocessError, RuntimeError) as error:
        print(f'error: {error}', file=sys.stderr)
        sys.exit(2)
