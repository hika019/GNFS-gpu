#!/usr/bin/env python3
"""Empirical measurement-driven GNFS parameter optimization planner (Issue #30 / ARCH-07).

Replaces blind static-table guessing with a reproducible, single-GPU budget-aware
search workflow:
1. Anchor trial 0 to the exact ``static_baseline`` reported by ``gnfs_native --settings``.
2. Score polynomial quality (reusing ``tools.polyselect.score_polynomial`` when
   available) and generate structured, seeded candidates across side-specific
   ``B``/``lpb``/``mfb``, multi-band ``q`` ranges, tile ``width x height``
   geometry, and cofactor/ECM presets.
3. Run bounded pilot collection per candidate with independent relation
   certificate verification and optional native Msieve ``-nc1`` filtering.
4. Estimate full-pipeline E2E cost calibrated to measured c130 baselines and
   enforce single-GPU VRAM, host RAM, disk, and Msieve ``lpb < 48`` / ``uint32``
   relation-ID budgets.
5. Persist a self-contained reproducible ``plan.json`` + ``plan.md`` and export
   ``load_plan_cli_flags`` for validated downstream consumption by ``tools/gnfs.py``.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import statistics
import subprocess
import sys
import time
from typing import Any

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tools import polyselect as _polyselect_mod
from tools.bench import peak_rss
from tools.finish import FIELDS, atomic_json, relation_target
from tools.msieve import CACHE_SIZE_KIB, MAX_RELATIONS, MMAP_SIZE_BYTES
from tools.tune import (
    COFACTOR_PRESETS,
    DEFAULT_MAX_CERT_CHECKS,
    DEFAULT_MIN_RELATIONS_FOR_EXTRAPOLATION,
    DEFAULT_MIN_TILES_FOR_EXTRAPOLATION,
    command as tune_command,
    estimate_la_cost,
    evaluate_extrapolation_guard,
    parse_geometry,
    parse_q_band,
    read_poly_file,
    relation_stats,
    resolve_msieve_executable,
    run_msieve_filter,
    run_sample,
    verify_relation_certificates,
)


PLAN_SCHEMA_VERSION = 1
DEFAULT_BUDGET_FILE = Path(__file__).resolve().parent.parent / 'docs' / 'budgets' / 'm1-m2-budget.json'
DEFAULT_BUDGET_PROFILE = 'M1_single_gpu_e2e_24gib'
DEFAULT_HYSTERESIS_MARGIN = 0.02
MSIEVE_MAX_LPB_EXCLUSIVE = 48
NATIVE_MAX_MFB = 128
NATIVE_MAX_B = 0xFFFFFFFF
DEFAULT_GPU_INFLIGHT = 6

# Validated native CLI flags allowed in plan.json -> tools/gnfs.py handoff.
ALLOWED_PLAN_CLI_FLAGS = frozenset({
    '--B',
    '--lp',
    '--lpb0',
    '--lpb1',
    '--mfb0',
    '--mfb1',
    '--k',
    '--width',
    '--height',
    '--q',
    '--q-min',
    '--q-max',
    '--curves',
    '--ecm-b1',
    '--ecm-b2',
    '--rho',
})

# Small primes used by the defensive fallback polynomial quality scorer.
_FALLBACK_ALPHA_PRIMES = (
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71,
    73, 79, 83, 89, 97, 101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151,
    157, 163, 167, 173, 179, 181, 191, 193, 197, 199,
)

# C130 empirical calibration anchors from PR #96:
#   validation/arch-through3/c130-comparison-full.json
#   validation/issue44/e2e_baseline.json
_C130_MATRIX_ROWS = 940_735
_C130_MATRIX_COLS = 940_914
_C130_MATRIX_NNZ = 107_356_465
_C130_LA_MEDIAN_SECONDS = 518.3064646
_C130_UNIQUE_RELATIONS = 20_198_567
_C130_RAW_RELATIONS = 38_728_355
_C130_FILTER_SECONDS = 256.3840615
_C130_FILTER_PEAK_RSS_BYTES = 729_042_944
_C130_IMPORT_DEDUP_SECONDS = 139.286 + 1535.227
_C130_SQRT_SECONDS = 164.2176394
_C130_REFERENCE_THREADS = 16


@dataclass(frozen=True)
class CostModelCalibration:
    """Empirical stage cost calibration anchored to measured c130 baselines (PR #96)."""

    calibration_source: str = 'pr96_c130_empirical_baseline'
    reference_threads: int = _C130_REFERENCE_THREADS
    la_ops_per_sec_at_ref_threads: float = (
        (_C130_MATRIX_ROWS * _C130_MATRIX_NNZ / 64.0) / _C130_LA_MEDIAN_SECONDS
    )
    filter_us_per_unique_rel_at_ref_threads: float = (
        (_C130_FILTER_SECONDS * 1e6) / _C130_UNIQUE_RELATIONS
    )
    filter_rss_bytes_per_unique_rel: float = (
        _C130_FILTER_PEAK_RSS_BYTES / _C130_UNIQUE_RELATIONS
    )
    import_dedup_us_per_raw_rel: float = (
        (_C130_IMPORT_DEDUP_SECONDS * 1e6) / _C130_RAW_RELATIONS
    )
    sqrt_us_per_matrix_row: float = (
        (_C130_SQRT_SECONDS * 1e6) / _C130_MATRIX_ROWS
    )
    fb_setup_us_per_fb_prime: float = 0.15
    matrix_rows_per_unique_rel: float = _C130_MATRIX_ROWS / _C130_UNIQUE_RELATIONS
    matrix_avg_row_weight: float = _C130_MATRIX_NNZ / _C130_MATRIX_ROWS
    target_unique_ideal_ratio: float = 0.83 * 0.81  # matches finish.relation_target

    def effective_la_ops_per_sec(self, threads: int) -> float:
        t = max(1, int(threads))
        return float(self.la_ops_per_sec_at_ref_threads) * (float(t) / float(self.reference_threads))

    def effective_filter_seconds_per_unique(self, threads: int) -> float:
        t = max(1, int(threads))
        base = float(self.filter_us_per_unique_rel_at_ref_threads) * 1e-6
        return base * (float(self.reference_threads) / float(t))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _parse_poly_extra_metrics(poly_path: Path) -> dict[str, float | None]:
    """Extract optional comment/key metadata (murphy_E, exp_E, skew, alpha) from a .poly file."""
    text = poly_path.read_text(encoding='utf-8', errors='replace')
    out: dict[str, float | None] = {
        'parsed_murphy_E': None,
        'parsed_exp_E': None,
        'parsed_skew': None,
        'parsed_alpha': None,
    }
    for line in text.splitlines():
        m_skew = re.match(r'^\s*skew:\s*([-+\d.eE]+)\s*$', line)
        if m_skew:
            out['parsed_skew'] = float(m_skew.group(1))
        m_me = re.search(r'MurphyE(?:\([^)]*\))?\s*=\s*([-+\d.eE]+)', line, re.I)
        if m_me:
            out['parsed_murphy_E'] = float(m_me.group(1))
        m_exp = re.search(r'exp_E\s*[=:]?\s*([-+\d.eE]+)', line, re.I)
        if m_exp:
            out['parsed_exp_E'] = float(m_exp.group(1))
        m_alpha = re.search(r'\balpha\s*[=:]?\s*([-+\d.eE]+)', line, re.I)
        if m_alpha:
            out['parsed_alpha'] = float(m_alpha.group(1))
    return out


def _fallback_score_polynomial(
    poly: dict[str, Any],
    bf: int,
    bg: int,
    area: float,
    *,
    alpha_bound: int = 2000,
) -> dict[str, Any]:
    """Defensive polynomial quality scorer used if ``tools.polyselect.score_polynomial`` is unavailable."""
    coeffs = list(poly.get('coefficients') or [])
    if not coeffs:
        deg_keys = sorted(
            (int(k[1:]) for k in poly if re.fullmatch(r'c\d+', k)),
        )
        coeffs = [int(poly[f'c{i}']) for i in deg_keys]
    degree = max(1, len(coeffs) - 1)
    y0 = int(poly.get('y0', poly.get('Y0', 0)))
    y1 = int(poly.get('y1', poly.get('Y1', 1)))
    skew = poly.get('skew')
    if skew is None or not math.isfinite(float(skew)) or float(skew) <= 0:
        if len(coeffs) >= 2 and abs(coeffs[0]) > 0 and abs(coeffs[-1]) > 0:
            skew = (abs(coeffs[0]) / abs(coeffs[-1])) ** (1.0 / degree)
        else:
            skew = 1.0
    skew = float(max(1.0, skew))

    # Estimate logarithmic L2 norm of F(x, y) over the skewed ellipse (x ~ sqrt(area*skew), y ~ sqrt(area/skew)).
    half_x = math.sqrt(max(1.0, float(area)) * skew)
    half_y = math.sqrt(max(1.0, float(area)) / skew)
    log_terms: list[float] = []
    for i, c in enumerate(coeffs):
        if c == 0:
            continue
        log_terms.append(
            math.log(abs(c)) + i * math.log(max(1.0, half_x)) + (degree - i) * math.log(max(1.0, half_y))
        )
    log_norm = max(log_terms) if log_terms else 0.0

    # Approximate alpha(F) via projective root counts over small primes up to min(alpha_bound, 200).
    alpha_alg = 0.0
    for p in _FALLBACK_ALPHA_PRIMES:
        if p > alpha_bound:
            break
        roots = 0
        for r in range(p):
            val = 0
            for c in reversed(coeffs):
                val = (val * r + c) % p
            if val == 0:
                roots += 1
        if coeffs and coeffs[-1] % p == 0:
            roots += 1
        expected_exp = (roots * p) / float((p + 1) * (p - 1))
        random_exp = 1.0 / float(p - 1)
        alpha_alg += (random_exp - expected_exp) * math.log(p)

    # Rational side linear polynomial has 1 root mod every prime -> alpha_rat ~ 0.
    alpha_rat = 0.0
    # Smoothness proxy (Dickman rho-inspired monotone surrogate).
    log_bf = math.log(max(2.0, float(bf)))
    log_bg = math.log(max(2.0, float(bg)))
    u_alg = max(1.0, (log_norm + alpha_alg) / log_bf)
    rat_norm_log = math.log(max(2.0, abs(y1) * half_x + abs(y0) * half_y))
    u_rat = max(1.0, rat_norm_log / log_bg)
    murphy_e_proxy = math.exp(-(u_alg * math.log(max(1.5, u_alg)) + u_rat * math.log(max(1.5, u_rat))))

    return {
        'alpha_alg': float(alpha_alg),
        'alpha_rat': float(alpha_rat),
        'skew': float(skew),
        'log_norm': float(log_norm),
        'murphy_E_common': float(murphy_e_proxy),
        'bf': int(bf),
        'bg': int(bg),
        'area': float(area),
        'alpha_bound': int(alpha_bound),
        'scorer': 'fallback_heuristic',
    }


def evaluate_polynomial_quality(
    poly_info: dict[str, Any],
    settings: dict[str, Any],
    *,
    poly_file: Path | None = None,
    alpha_bound: int = 2000,
) -> dict[str, Any]:
    """Score polynomial quality via ``tools.polyselect.score_polynomial`` with clean fallback."""
    eff_lpb0 = effective_lpb(settings, 0)
    eff_lpb1 = effective_lpb(settings, 1)
    bf = max(int(settings.get('B', 100)), 1 << min(eff_lpb1, 47))
    bg = max(int(settings.get('B', 100)), 1 << min(eff_lpb0, 47))
    q_ref = max(1, int(settings.get('q_min') or settings.get('q') or 1))
    area = float(max(1, int(settings['width'])) * max(1, int(settings['height'])) * q_ref)

    # Adapt dict to include both Y0/Y1/c0..cd and y0/y1/coefficients forms.
    poly_dict: dict[str, Any] = dict(poly_info)
    if 'y0' in poly_dict and 'Y0' not in poly_dict:
        poly_dict['Y0'] = poly_dict['y0']
    if 'y1' in poly_dict and 'Y1' not in poly_dict:
        poly_dict['Y1'] = poly_dict['y1']
    if 'coefficients' in poly_dict:
        for i, c in enumerate(poly_dict['coefficients']):
            poly_dict.setdefault(f'c{i}', int(c))

    scorer = getattr(_polyselect_mod, 'score_polynomial', None)
    if callable(scorer):
        try:
            quality = dict(scorer(poly_dict, bf, bg, area, alpha_bound=alpha_bound))
            quality.setdefault('scorer', 'tools.polyselect.score_polynomial')
        except Exception:
            quality = _fallback_score_polynomial(poly_dict, bf, bg, area, alpha_bound=alpha_bound)
    else:
        quality = _fallback_score_polynomial(poly_dict, bf, bg, area, alpha_bound=alpha_bound)

    if poly_file is not None and Path(poly_file).is_file():
        extras = _parse_poly_extra_metrics(Path(poly_file))
        quality.update(extras)
        if extras['parsed_skew'] is not None and not quality.get('skew'):
            quality['skew'] = extras['parsed_skew']
    return quality


def load_budget_profile(
    budget_file: Path | str | None = None,
    profile_name: str = DEFAULT_BUDGET_PROFILE,
    *,
    vram_budget_mib: float | None = None,
    ram_budget_mib: float | None = None,
    disk_budget_gib: float | None = None,
) -> dict[str, Any]:
    """Load versioned single-GPU M1/M2 budget limits with optional CLI overrides."""
    path = Path(budget_file) if budget_file is not None else DEFAULT_BUDGET_FILE
    manifest = json.loads(path.read_text(encoding='utf-8'))
    profiles = manifest.get('profiles') or {}
    if profile_name not in profiles:
        available = ', '.join(sorted(profiles))
        raise ValueError(f'unknown budget profile {profile_name!r}; available: {available}')
    profile = dict(profiles[profile_name])

    vram_bytes = int(profile['vram_reserved_budget_bytes'])
    ram_bytes = int(profile['host_ram_budget_bytes'])
    disk_bytes = int(profile['disk_budget_bytes'])

    if vram_budget_mib is not None:
        if vram_budget_mib <= 0:
            raise ValueError('vram_budget_mib must be positive')
        vram_bytes = int(round(vram_budget_mib * 1024 * 1024))
    if ram_budget_mib is not None:
        if ram_budget_mib <= 0:
            raise ValueError('ram_budget_mib must be positive')
        ram_bytes = int(round(ram_budget_mib * 1024 * 1024))
    if disk_budget_gib is not None:
        if disk_budget_gib <= 0:
            raise ValueError('disk_budget_gib must be positive')
        disk_bytes = int(round(disk_budget_gib * 1024 * 1024 * 1024))

    return {
        'budget_file': str(path.resolve()),
        'budget_profile': profile_name,
        'description': profile.get('description', ''),
        'verified_on_hardware': bool(profile.get('verified_on_hardware', False)),
        'partial_benchmark_only': bool(profile.get('partial_benchmark_only', False)),
        'vram_reserved_budget_bytes': vram_bytes,
        'host_ram_budget_bytes': ram_bytes,
        'disk_budget_bytes': disk_bytes,
        'wddm_dispatch_p99_ms': float(profile.get('wddm_dispatch_p99_ms', 250.0)),
        'wddm_dispatch_max_ms': float(profile.get('wddm_dispatch_max_ms', 1000.0)),
        'msieve_max_lpb_exclusive': MSIEVE_MAX_LPB_EXCLUSIVE,
        'msieve_max_relations': MAX_RELATIONS,
        'native_max_mfb': NATIVE_MAX_MFB,
    }


def effective_lpb(params: dict[str, Any], side: int) -> int:
    """Return effective large-prime bit bound for side 0 (rational) or 1 (algebraic)."""
    explicit = int(params.get(f'lpb{side}', 0) or 0)
    if explicit > 0:
        return explicit
    lp = max(2, int(params.get('lp', 2) or 2))
    return max(1, int(math.ceil(math.log2(lp))))


def _default_rho(lp: int) -> int:
    return int(min(1 << 24, max(1000, round(8.0 * math.sqrt(max(1, lp))))))


def normalize_params(raw_settings: dict[str, Any], *, digits: int | None = None) -> dict[str, int]:
    """Normalize ``gnfs_native --settings`` dict into a complete parameter record."""
    b_val = int(raw_settings['B'])
    lp_val = int(raw_settings['lp'])
    lpb0 = int(raw_settings.get('lpb0', 0) or 0)
    lpb1 = int(raw_settings.get('lpb1', 0) or 0)
    if lpb0 > 0 and lpb1 > 0:
        lp_val = max(b_val, 1 << max(lpb0, lpb1))
    else:
        if lpb0 > 0:
            lp_val = max(lp_val, 1 << lpb0)
        if lpb1 > 0:
            lp_val = max(lp_val, 1 << lpb1)
        lp_val = max(lp_val, b_val)

    k_val = max(1, int(raw_settings.get('k', 2) or 2))
    eff0 = lpb0 if lpb0 > 0 else max(1, int(math.ceil(math.log2(max(2, lp_val)))))
    eff1 = lpb1 if lpb1 > 0 else max(1, int(math.ceil(math.log2(max(2, lp_val)))))
    mfb0 = int(raw_settings.get('mfb0', 0) or 0)
    mfb1 = int(raw_settings.get('mfb1', 0) or 0)
    if mfb0 <= 0:
        mfb0 = min(NATIVE_MAX_MFB, eff0 * k_val)
    if mfb1 <= 0:
        mfb1 = min(NATIVE_MAX_MFB, eff1 * k_val)

    large_default = (digits is not None and digits > 150)
    default_curves = 8 if large_default else 4
    default_b1 = 2000 if large_default else 100

    return {
        'degree': int(raw_settings.get('degree', 5) or 5),
        'B': b_val,
        'lp': lp_val,
        'k': k_val,
        'width': int(raw_settings['width']),
        'height': int(raw_settings['height']),
        'power': int(raw_settings.get('power', 4096) or 4096),
        'q': int(raw_settings.get('q', 0) or 0),
        'q_min': int(raw_settings.get('q_min', 0) or 0),
        'q_max': int(raw_settings.get('q_max', 0) or 0),
        'q_tiles': int(raw_settings.get('q_tiles', 1) or 1),
        'chars': int(raw_settings.get('chars', 16) or 16),
        'slack': int(raw_settings.get('slack', 0) or 0),
        'all': int(raw_settings.get('all', 0) or 0),
        'rho': int(raw_settings.get('rho', 0) or _default_rho(lp_val)),
        'curves': int(raw_settings.get('curves', default_curves) if raw_settings.get('curves') is not None else default_curves),
        'ecm_b1': int(raw_settings.get('ecm_b1', default_b1) if raw_settings.get('ecm_b1') is not None else default_b1),
        'ecm_b2': int(raw_settings.get('ecm_b2', 0) if raw_settings.get('ecm_b2') is not None else 0),
        'lpb0': lpb0,
        'lpb1': lpb1,
        'mfb0': min(NATIVE_MAX_MFB, mfb0),
        'mfb1': min(NATIVE_MAX_MFB, mfb1),
    }


def query_static_baseline(
    binary: Path | str,
    n: int | str,
    *,
    extra_args: list[str] | tuple[str, ...] = (),
) -> dict[str, int]:
    """Query exact static table baseline parameters from ``gnfs_native <N> --settings``."""
    n_str = str(n)
    cmd = [str(binary), n_str, *extra_args, '--settings']
    out = subprocess.check_output(cmd, text=True, encoding='utf-8')
    raw = json.loads(out)
    return normalize_params(raw, digits=len(n_str))


def params_to_cli_flags(params: dict[str, Any]) -> list[str]:
    """Convert normalized planner parameters into validated native CLI flags."""
    flags: list[str] = [
        '--B', str(int(params['B'])),
        '--lp', str(int(params['lp'])),
        '--lpb0', str(int(params.get('lpb0', 0))),
        '--lpb1', str(int(params.get('lpb1', 0))),
        '--mfb0', str(int(params.get('mfb0', 0))),
        '--mfb1', str(int(params.get('mfb1', 0))),
        '--k', str(int(params['k'])),
        '--width', str(int(params['width'])),
        '--height', str(int(params['height'])),
    ]
    q_val = int(params.get('q', 0) or 0)
    q_min = int(params.get('q_min', 0) or 0)
    q_max = int(params.get('q_max', 0) or 0)
    if q_min > 0 or q_max > 0:
        if q_min > 0:
            flags += ['--q-min', str(q_min)]
        if q_max > 0:
            flags += ['--q-max', str(q_max)]
    elif q_val > 0:
        flags += ['--q', str(q_val)]
    flags += [
        '--curves', str(int(params.get('curves', 4))),
        '--ecm-b1', str(int(params.get('ecm_b1', 100))),
        '--ecm-b2', str(int(params.get('ecm_b2', 0))),
        '--rho', str(int(params.get('rho', _default_rho(int(params['lp']))))),
    ]
    return flags


def _prime_pi_approx(x: float) -> float:
    if x < 2.0:
        return 0.0
    return float(x) / max(1.0, math.log(float(x)))


def estimate_target_unique_relations(
    params: dict[str, Any],
    *,
    calibration: CostModelCalibration | None = None,
) -> int:
    """Estimate required unique relations from ``relation_target`` / prime-counting model."""
    cal = calibration or CostModelCalibration()
    lpb0 = int(params.get('lpb0', 0) or 0)
    lpb1 = int(params.get('lpb1', 0) or 0)
    if lpb0 == 0 and lpb1 == 0:
        rt = relation_target(params)
        if rt > 0:
            return int(rt)

    eff0 = effective_lpb(params, 0)
    eff1 = effective_lpb(params, 1)
    bound0 = float(1 << min(eff0, 48)) if lpb0 > 0 else float(params['lp'])
    bound1 = float(1 << min(eff1, 48)) if lpb1 > 0 else float(params['lp'])
    ideals = _prime_pi_approx(bound0) + _prime_pi_approx(bound1)
    return max(100, int(math.ceil(cal.target_unique_ideal_ratio * ideals)))


def estimate_resources(
    params: dict[str, Any],
    *,
    target_unique_relations: int | None = None,
    est_raw_relations: int | None = None,
    est_matrix_rows: int | None = None,
    est_matrix_nnz: int | None = None,
    observed_peak_rss_bytes: int | None = None,
    gpu_inflight: int = DEFAULT_GPU_INFLIGHT,
    calibration: CostModelCalibration | None = None,
) -> dict[str, Any]:
    """Estimate single-GPU VRAM, host RAM peak, and disk footprint for a parameter set.

    Calibrated against measured c130 single-GPU telemetry (431 MiB reserved VRAM,
    729 MiB filter peak RSS, 679 MiB dedup peak RSS, 13.03 GiB peak disk).
    """
    cal = calibration or CostModelCalibration()
    b_val = max(2, int(params['B']))
    width = max(1, int(params['width']))
    height = max(1, int(params['height']))
    curves = max(0, int(params.get('curves', 4)))
    inflight = max(1, int(gpu_inflight))

    if target_unique_relations is None:
        target_unique_relations = estimate_target_unique_relations(params, calibration=cal)
    if est_raw_relations is None:
        est_raw_relations = int(math.ceil(target_unique_relations * 1.5))
    if est_matrix_rows is None:
        est_matrix_rows = max(64, int(round(target_unique_relations * cal.matrix_rows_per_unique_rel)))
    if est_matrix_nnz is None:
        est_matrix_nnz = max(est_matrix_rows, int(round(est_matrix_rows * cal.matrix_avg_row_weight)))

    # 1. Single-GPU VRAM footprint:
    #    - Two-sided factor base device tables (~2.15 * pi(B) entries * 24 B)
    #    - Inflight tile sieve & bucket buffers (width * height * inflight * 2 B)
    #    - Cofactor device pool + CUDA runtime / bounded FB overhead (#36)
    fb_entries = 2.15 * _prime_pi_approx(float(b_val))
    fb_vram_bytes = int(math.ceil(fb_entries * 24.0))
    sieve_vram_bytes = int(width * height * inflight * 2)
    cofactor_vram_bytes = max(16 * 1024 * 1024, curves * 4 * 1024 * 1024)
    cuda_overhead_bytes = 64 * 1024 * 1024 + int(math.ceil(fb_entries * 8.0))
    vram_estimate_bytes = fb_vram_bytes + sieve_vram_bytes + cofactor_vram_bytes + cuda_overhead_bytes

    # 2. Host RAM peak across sequential stages (non-simultaneous max):
    fb_sieve_host_bytes = int(math.ceil(fb_entries * 32.0)) + int(width * height * 2) + 64 * 1024 * 1024
    sqlite_dedup_host_bytes = (CACHE_SIZE_KIB * 1024) + MMAP_SIZE_BYTES + 160 * 1024 * 1024
    filter_host_bytes = max(
        64 * 1024 * 1024,
        int(math.ceil(float(target_unique_relations) * cal.filter_rss_bytes_per_unique_rel)),
    )
    la_host_bytes = max(
        64 * 1024 * 1024,
        int(est_matrix_nnz * 4 + est_matrix_rows * 64),
    )
    host_ram_estimate_bytes = max(
        fb_sieve_host_bytes,
        sqlite_dedup_host_bytes,
        filter_host_bytes,
        la_host_bytes,
        int(observed_peak_rss_bytes or 0),
    )

    # 3. Disk footprint (raw shards + gzip bundles + SQLite DBs + Msieve .dat/.mat/.chk):
    raw_and_bundles_bytes = int(est_raw_relations * 110)
    sqlite_disk_bytes = int(target_unique_relations * 210)
    msieve_dat_bytes = int(target_unique_relations * 118)
    msieve_mat_chk_bytes = int(est_matrix_nnz * 4 + est_matrix_rows * 80)
    disk_estimate_bytes = (
        raw_and_bundles_bytes + sqlite_disk_bytes + msieve_dat_bytes + msieve_mat_chk_bytes
    )

    return {
        'vram_estimate_bytes': int(vram_estimate_bytes),
        'host_ram_estimate_bytes': int(host_ram_estimate_bytes),
        'disk_estimate_bytes': int(disk_estimate_bytes),
        'breakdown': {
            'vram_fb_bytes': fb_vram_bytes,
            'vram_sieve_bytes': sieve_vram_bytes,
            'vram_cofactor_bytes': cofactor_vram_bytes,
            'vram_overhead_bytes': cuda_overhead_bytes,
            'host_fb_sieve_bytes': fb_sieve_host_bytes,
            'host_sqlite_dedup_bytes': sqlite_dedup_host_bytes,
            'host_filter_bytes': filter_host_bytes,
            'host_la_bytes': la_host_bytes,
            'disk_raw_and_bundles_bytes': raw_and_bundles_bytes,
            'disk_sqlite_bytes': sqlite_disk_bytes,
            'disk_msieve_dat_bytes': msieve_dat_bytes,
            'disk_msieve_mat_chk_bytes': msieve_mat_chk_bytes,
        },
    }


def check_resource_budget(
    params: dict[str, Any],
    resources: dict[str, Any],
    budget_limits: dict[str, Any],
    *,
    est_raw_relations: int = 0,
    target_unique_relations: int = 0,
) -> dict[str, Any]:
    """Enforce single-GPU VRAM, host RAM, disk, and Msieve ``lpb < 48`` / ``MAX_RELATIONS`` caps."""
    violations: list[str] = []

    vram_est = int(resources['vram_estimate_bytes'])
    vram_lim = int(budget_limits['vram_reserved_budget_bytes'])
    if vram_est > vram_lim:
        violations.append(
            f'VRAM estimate {vram_est / (1024 ** 2):.1f} MiB exceeds budget '
            f'{vram_lim / (1024 ** 2):.1f} MiB'
        )

    ram_est = int(resources['host_ram_estimate_bytes'])
    ram_lim = int(budget_limits['host_ram_budget_bytes'])
    if ram_est > ram_lim:
        violations.append(
            f'host RAM estimate {ram_est / (1024 ** 2):.1f} MiB exceeds budget '
            f'{ram_lim / (1024 ** 2):.1f} MiB'
        )

    disk_est = int(resources['disk_estimate_bytes'])
    disk_lim = int(budget_limits['disk_budget_bytes'])
    if disk_est > disk_lim:
        violations.append(
            f'disk estimate {disk_est / (1024 ** 3):.2f} GiB exceeds budget '
            f'{disk_lim / (1024 ** 3):.2f} GiB'
        )

    max_lpb_excl = int(budget_limits.get('msieve_max_lpb_exclusive', MSIEVE_MAX_LPB_EXCLUSIVE))
    eff0 = effective_lpb(params, 0)
    eff1 = effective_lpb(params, 1)
    if eff0 >= max_lpb_excl:
        violations.append(f'lpb0={eff0} violates Msieve hard limit (< {max_lpb_excl})')
    if eff1 >= max_lpb_excl:
        violations.append(f'lpb1={eff1} violates Msieve hard limit (< {max_lpb_excl})')

    max_mfb = int(budget_limits.get('native_max_mfb', NATIVE_MAX_MFB))
    mfb0 = int(params.get('mfb0', 0) or 0)
    mfb1 = int(params.get('mfb1', 0) or 0)
    if mfb0 > max_mfb:
        violations.append(f'mfb0={mfb0} exceeds native limit ({max_mfb})')
    if mfb1 > max_mfb:
        violations.append(f'mfb1={mfb1} exceeds native limit ({max_mfb})')

    max_rels = int(budget_limits.get('msieve_max_relations', MAX_RELATIONS))
    if est_raw_relations >= max_rels:
        violations.append(
            f'estimated raw relations {est_raw_relations} >= Msieve MAX_RELATIONS ({max_rels})'
        )
    if target_unique_relations >= max_rels:
        violations.append(
            f'target unique relations {target_unique_relations} >= Msieve MAX_RELATIONS ({max_rels})'
        )

    return {
        'passed': len(violations) == 0,
        'violations': violations,
        'margins': {
            'vram_utilization_pct': 100.0 * vram_est / max(1, vram_lim),
            'host_ram_utilization_pct': 100.0 * ram_est / max(1, ram_lim),
            'disk_utilization_pct': 100.0 * disk_est / max(1, disk_lim),
        },
    }


def _build_q_bands_for_params(params: dict[str, Any]) -> list[tuple[int, int]]:
    """Build multi-band probe intervals across a candidate's special-q range."""
    q_min = int(params.get('q_min', 0) or 0)
    q_max = int(params.get('q_max', 0) or 0)
    if q_min <= 0 and q_max <= 0:
        return [(0, 0)]
    lo = max(2, q_min)
    hi = max(lo, q_max if q_max > 0 else max(lo * 4, int(params.get('lp', lo))))
    if hi <= lo:
        return [(lo, hi)]
    span = hi - lo
    if span < 100:
        return [(lo, hi)]
    # Probe low, mid (2x or midpoint), and upper-mid (4x or 75%) bands to observe
    # yield decay and cross-band duplicate accumulation.
    b1_hi = min(hi, lo + max(100, min(span // 4, max(1000, lo // 2))))
    mid_lo = min(hi, max(b1_hi + 1, min(lo * 2, lo + span // 3)))
    mid_hi = min(hi, mid_lo + max(100, min(span // 4, max(1000, mid_lo // 2))))
    hi_lo = min(hi, max(mid_hi + 1, min(lo * 4, lo + (2 * span) // 3)))
    bands = [(lo, b1_hi)]
    if mid_lo <= mid_hi and mid_lo > b1_hi:
        bands.append((mid_lo, mid_hi))
    if hi_lo < hi and hi_lo > mid_hi:
        bands.append((hi_lo, hi))
    return bands


def _canonical_param_key(params: dict[str, Any]) -> tuple[int, ...]:
    return (
        int(params['B']),
        int(params['lp']),
        int(params['lpb0']),
        int(params['lpb1']),
        int(params['mfb0']),
        int(params['mfb1']),
        int(params['k']),
        int(params['width']),
        int(params['height']),
        int(params['q']),
        int(params['q_min']),
        int(params['q_max']),
        int(params['curves']),
        int(params['ecm_b1']),
        int(params['ecm_b2']),
        int(params['rho']),
    )


def _clamp_pow2(val: int, lo: int, hi: int) -> int:
    clamped = max(lo, min(hi, int(val)))
    p = 1
    while p * 2 <= clamped:
        p *= 2
    return max(lo, p)


def generate_candidates(
    static_baseline: dict[str, Any],
    poly_quality: dict[str, Any] | None = None,
    *,
    budget_limits: dict[str, Any] | None = None,
    max_trials: int = 10,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate deterministic, budget-aware candidate trials anchored to ``static_baseline``.

    Trial 0 is ALWAYS ``static_baseline``. Perturbations cover four active axes:
    ``lim_lpb_mfb``, ``q_range``, ``geometry``, and ``cofactor``.
    """
    if max_trials < 1:
        raise ValueError('max_trials must be >= 1')

    base = normalize_params(static_baseline)
    pq = dict(poly_quality or {})
    skew = float(pq.get('skew') or 1.0)
    alpha_alg = float(pq.get('alpha_alg') or 0.0)
    rng = random.Random(seed)

    eff0 = effective_lpb(base, 0)
    eff1 = effective_lpb(base, 1)
    k_val = int(base['k'])
    base_b = int(base['B'])
    base_w = int(base['width'])
    base_h = int(base['height'])
    base_q_min = int(base['q_min'])
    base_q_max = int(base['q_max'])

    def make_entry(
        trial_id: str,
        params: dict[str, int],
        *,
        axis: str,
        rationale: str,
        is_baseline: bool = False,
        q_bands: list[tuple[int, int]] | None = None,
    ) -> dict[str, Any]:
        bands = q_bands if q_bands is not None else _build_q_bands_for_params(params)
        return {
            'trial_id': trial_id,
            'is_static_baseline': is_baseline,
            'axis': axis,
            'rationale': rationale,
            'params': dict(params),
            'q_bands': [list(b) for b in bands],
            'cli_flags': params_to_cli_flags(params),
        }

    baseline_entry = make_entry(
        'static_baseline',
        base,
        axis='baseline',
        rationale='Exact static table baseline from gnfs_native --settings',
        is_baseline=True,
    )

    axis_pools: dict[str, list[dict[str, Any]]] = {
        'lim_lpb_mfb': [],
        'q_range': [],
        'geometry': [],
        'cofactor': [],
    }
    seen: set[tuple[int, ...]] = {_canonical_param_key(base)}

    def add_candidate(axis: str, suffix: str, mutated: dict[str, int], rationale: str) -> None:
        key = _canonical_param_key(mutated)
        if key in seen:
            return
        seen.add(key)
        axis_pools[axis].append(
            make_entry(f'{axis}_{suffix}', mutated, axis=axis, rationale=rationale)
        )

    # ------------------------------------------------------------------
    # Axis 1: Side-specific B / lpb0 / lpb1 / mfb0 / mfb1
    # ------------------------------------------------------------------
    for label, scale in (('B_075x', 0.75), ('B_135x', 1.35)):
        new_b = max(100, min(NATIVE_MAX_B, int(round(base_b * scale))))
        p = dict(base)
        p['B'] = new_b
        p['lp'] = max(new_b, int(p['lp']))
        if p['q_max'] > 0 and p['q_max'] < p['q_min']:
            p['q_max'] = p['q_min']
        add_candidate(
            'lim_lpb_mfb',
            label,
            p,
            f'Scale factor-base bound B by {scale:.2f}x ({base_b} -> {new_b})',
        )

    # Asymmetric side-specific large-prime pairs informed by polynomial root quality.
    lpb_specs: list[tuple[str, int, int, str]] = []
    if eff1 + 1 < MSIEVE_MAX_LPB_EXCLUSIVE:
        lpb_specs.append((
            f'asym_lpb_{eff0}_{eff1 + 1}',
            eff0,
            eff1 + 1,
            'Widen algebraic large-prime bound (+1 bit) to offset larger algebraic norm',
        ))
    if eff0 > 10 and eff1 > 10:
        lpb_specs.append((
            f'tight_lpb_{eff0 - 1}_{eff1 - 1}',
            eff0 - 1,
            eff1 - 1,
            'Tighten both large-prime bounds (-1 bit) to shrink filtered matrix and LA cost',
        ))
    if alpha_alg > -1.0 and eff0 > 10 and eff1 + 1 < MSIEVE_MAX_LPB_EXCLUSIVE:
        lpb_specs.append((
            f'skewed_lpb_{eff0 - 1}_{eff1 + 1}',
            eff0 - 1,
            eff1 + 1,
            f'Compensate weaker algebraic alpha={alpha_alg:.2f} by shifting 1 LP bit to algebraic side',
        ))
    elif eff0 + 1 < MSIEVE_MAX_LPB_EXCLUSIVE and eff1 + 1 < MSIEVE_MAX_LPB_EXCLUSIVE:
        lpb_specs.append((
            f'wide_lpb_{eff0 + 1}_{eff1 + 1}',
            eff0 + 1,
            eff1 + 1,
            'Widen both large-prime bounds (+1 bit) to boost relation yield per tile',
        ))

    for suffix, new_lpb0, new_lpb1, rationale in lpb_specs:
        p = dict(base)
        p['lpb0'] = new_lpb0
        p['lpb1'] = new_lpb1
        new_lp = max(int(p['B']), 1 << max(new_lpb0, new_lpb1))
        p['lp'] = new_lp
        p['mfb0'] = min(NATIVE_MAX_MFB, max(new_lpb0, new_lpb0 * k_val))
        p['mfb1'] = min(NATIVE_MAX_MFB, max(new_lpb1, new_lpb1 * k_val))
        p['rho'] = _default_rho(new_lp)
        if p['q_max'] > 0:
            p['q_max'] = max(p['q_min'], min(p['q_max'], new_lp))
        add_candidate('lim_lpb_mfb', suffix, p, rationale)

    # ------------------------------------------------------------------
    # Axis 2: Special-q range (multiples of q_min & multi-band coverage)
    # ------------------------------------------------------------------
    if base_q_min > 0:
        q_cap = max(base_q_max, int(base['lp']), base_q_min * 8)
        q_mults: list[tuple[str, float]] = [('qmin_2x', 2.0), ('qmin_4x', 4.0)]
        # Only test halving q_min when q_min is still above B; below B, lowering
        # q_min sharply inflates full-run cross-q duplicate overlap (#55).
        if base_q_min >= base_b:
            q_mults.append(('qmin_05x', 0.5))
        for label, mult in q_mults:
            new_qmin = max(2, int(round(base_q_min * mult)))
            new_qmax = max(new_qmin, q_cap)
            p = dict(base)
            p['q'] = 0
            p['q_min'] = new_qmin
            p['q_max'] = new_qmax
            add_candidate(
                'q_range',
                label,
                p,
                f'Probe special-q start at {mult:g}x baseline q_min ({base_q_min} -> {new_qmin})',
            )
    else:
        probe_qmin = max(2, base_b // 2)
        probe_qmax = max(probe_qmin * 2, int(base['lp']))
        p = dict(base)
        p['q'] = 0
        p['q_min'] = probe_qmin
        p['q_max'] = probe_qmax
        add_candidate(
            'q_range',
            'auto_special_q',
            p,
            f'Enable special-q lattice band [{probe_qmin}, {probe_qmax}]',
        )

    # ------------------------------------------------------------------
    # Axis 3: Sieve tile geometry (width x height, power-of-two, skew & VRAM aware)
    # ------------------------------------------------------------------
    geom_candidates: list[tuple[str, int, int, str]] = []
    wide_w = _clamp_pow2(base_w * 2, 64, 65536)
    half_h = _clamp_pow2(max(16, base_h // 2), 16, 32768)
    half_w = _clamp_pow2(max(64, base_w // 2), 64, 65536)
    tall_h = _clamp_pow2(base_h * 2, 16, 32768)

    vram_budget = int(budget_limits['vram_reserved_budget_bytes']) if budget_limits else None
    base_vram_est = estimate_resources(base)['vram_estimate_bytes']
    tight_vram = vram_budget is not None and base_vram_est > int(vram_budget * 0.75)

    if tight_vram:
        # Under tight single-GPU VRAM budgets, prioritize shrinking tile dimensions
        # first so feasible alternatives are guaranteed to be evaluated.
        geom_candidates.extend([
            (f'{half_w}x{half_h}', half_w, half_h, 'Shrink tile dimensions to fit tight single-GPU VRAM budgets'),
            (f'{half_w}x{base_h}', half_w, base_h, 'Halve sieve width to improve cache locality and reduce VRAM footprint'),
            (f'{wide_w}x{half_h}', wide_w, half_h, f'Wider iso-area aspect geometry matched to skew={skew:.1f}'),
        ])
    else:
        # When single-GPU VRAM headroom is ample, prioritize larger GPU-saturating
        # and skew-matched geometries to amortize per-tile launch/setup overhead.
        geom_candidates.append((
            f'{wide_w}x{tall_h}',
            wide_w,
            tall_h,
            'Quadruple tile area (2w x 2h) to amortize per-tile GPU setup when VRAM allows',
        ))
        geom_candidates.append((
            f'{wide_w}x{base_h}',
            wide_w,
            base_h,
            'Double sieve width (2w x h) to boost GPU occupancy and match skewed norms',
        ))
        if skew >= 4.0:
            geom_candidates.append((
                f'{wide_w}x{half_h}',
                wide_w,
                half_h,
                f'Wider iso-area aspect geometry matched to high polynomial skew={skew:.1f}',
            ))
        geom_candidates.extend([
            (f'{base_w}x{tall_h}', base_w, tall_h, 'Double sieve height for balanced low-skew polynomials'),
            (f'{half_w}x{base_h}', half_w, base_h, 'Halve sieve width to improve cache locality and reduce VRAM footprint'),
            (f'{half_w}x{half_h}', half_w, half_h, 'Shrink tile dimensions to fit tight single-GPU VRAM budgets'),
        ])

    base_area = base_w * base_h
    for label, gw, gh, rationale in geom_candidates:
        p = dict(base)
        p['width'] = gw
        p['height'] = gh
        if vram_budget is not None and (gw * gh) > base_area:
            est = estimate_resources(p)
            # Keep candidates within 1.5x budget during generation; strict enforcement runs after.
            if est['vram_estimate_bytes'] > int(vram_budget * 1.5):
                continue
        add_candidate('geometry', label, p, rationale)

    # ------------------------------------------------------------------
    # Axis 4: Cofactor / ECM profiles (fast / balanced / deep)
    # ------------------------------------------------------------------
    for preset_name in ('fast', 'balanced', 'deep'):
        preset = COFACTOR_PRESETS[preset_name]
        p = dict(base)
        for key, val in preset.items():
            p[key] = int(val)
        add_candidate(
            'cofactor',
            preset_name,
            p,
            f'Cofactor preset {preset_name!r} (curves={preset["curves"]}, ecm_b1={preset["ecm_b1"]}, ecm_b2={preset["ecm_b2"]}, rho={preset["rho"]})',
        )

    # ------------------------------------------------------------------
    # Deterministic selection within max_trials guaranteeing axis coverage
    # ------------------------------------------------------------------
    selected: list[dict[str, Any]] = [baseline_entry]
    remaining_slots = max_trials - 1
    active_axes = [name for name in ('lim_lpb_mfb', 'q_range', 'geometry', 'cofactor') if axis_pools[name]]

    # First pass: guarantee the top priority candidate from each active axis,
    # then deterministically shuffle remaining pool candidates with seed.
    leftovers: list[dict[str, Any]] = []
    for axis_name in active_axes:
        pool = list(axis_pools[axis_name])
        if remaining_slots > 0 and pool:
            selected.append(pool[0])
            remaining_slots -= 1
            tail = pool[1:]
            rng.shuffle(tail)
            leftovers.extend(tail)
        else:
            rng.shuffle(pool)
            leftovers.extend(pool)

    # Second pass: deterministically fill remaining slots across all leftover candidates.
    if remaining_slots > 0 and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[:remaining_slots])

    search_space = {
        'seed': int(seed),
        'max_trials': int(max_trials),
        'active_axes': active_axes,
        'generated_total': 1 + sum(len(v) for v in axis_pools.values()),
        'scheduled_total': len(selected),
        'axes': {
            axis_name: [entry['trial_id'] for entry in pool]
            for axis_name, pool in axis_pools.items()
        },
    }
    return selected, search_space


def estimate_e2e_cost(
    params: dict[str, Any],
    pilot_metrics: dict[str, Any],
    *,
    poly_quality: dict[str, Any] | None = None,
    calibration: CostModelCalibration | None = None,
    threads: int = 16,
    polyselect_seconds: float = 0.0,
    min_tiles_for_extrapolation: int = DEFAULT_MIN_TILES_FOR_EXTRAPOLATION,
    min_relations_for_extrapolation: int = DEFAULT_MIN_RELATIONS_FOR_EXTRAPOLATION,
) -> dict[str, Any]:
    """Estimate full-pipeline non-overlapping stage durations and total E2E time.

    Uses actual post-filter matrix dimensions and filter timing whenever Msieve
    ``-nc1`` completes without requesting additional relations; otherwise uses
    the c130-calibrated pilot-yield extrapolation model.
    """
    cal = calibration or CostModelCalibration()
    t = max(1, int(threads))
    filt = pilot_metrics.get('filter_result')
    has_actual_matrix = (
        isinstance(filt, dict)
        and not bool(filt.get('needs_more_relations', False))
        and filt.get('matrix_rows') is not None
        and filt.get('matrix_nnz') is not None
        and int(filt['matrix_rows']) > 0
        and int(filt['matrix_nnz']) > 0
    )

    dup_rate = min(0.95, max(0.0, float(pilot_metrics.get('duplicate_rate', 0.0) or 0.0)))
    unique_rate = float(pilot_metrics.get('unique_per_sieve_second', 0.0) or 0.0)

    # Full-collection cross-special-q duplicate model (calibrated to c130
    # arch-through3: B/q_min=240 -> 47.8% cumulative dup; prevents short-window
    # low-q_min pilots from underestimating full-run duplicate accumulation).
    q_min_val = int(params.get('q_min', 0) or 0)
    b_val = max(2, int(params.get('B', 2) or 2))
    if not has_actual_matrix and q_min_val > 0:
        cross_q_dup = min(0.55, max(0.0, 0.14 + 0.062 * math.log1p(float(b_val) / float(q_min_val))))
        effective_dup_rate = max(dup_rate, cross_q_dup)
        effective_unique_rate = unique_rate * (1.0 - effective_dup_rate) / max(0.05, 1.0 - dup_rate)
    else:
        effective_dup_rate = dup_rate
        effective_unique_rate = unique_rate

    if has_actual_matrix:
        assert isinstance(filt, dict)
        estimation_mode = 'actual_post_filter_matrix'
        target_unique = int(
            filt.get('distinct_relations')
            or pilot_metrics.get('unique_relations')
            or estimate_target_unique_relations(params, calibration=cal)
        )
        est_raw = int(
            filt.get('raw_reports')
            or max(target_unique, math.ceil(target_unique / max(0.05, 1.0 - effective_dup_rate)))
        )
        est_rows = int(filt['matrix_rows'])
        est_cols = int(filt.get('matrix_cols') or est_rows)
        est_nnz = int(filt['matrix_nnz'])
        filter_sec = float(filt.get('filter_seconds', 0.0) or 0.0)
    else:
        estimation_mode = 'pilot_yield_extrapolated_cost_model'
        target_unique = estimate_target_unique_relations(params, calibration=cal)
        est_raw = int(math.ceil(float(target_unique) / max(0.05, 1.0 - effective_dup_rate)))
        est_rows = max(64, int(round(target_unique * cal.matrix_rows_per_unique_rel)))
        est_cols = est_rows + max(64, int(round(est_rows * 0.0002)))
        est_nnz = max(est_rows, int(round(est_rows * cal.matrix_avg_row_weight)))
        filter_sec = float(target_unique) * cal.effective_filter_seconds_per_unique(t)

    # FB setup: prefer measured pilot setup time when available.
    pilot_setup = pilot_metrics.get('setup_seconds')
    if pilot_setup is not None and float(pilot_setup) > 0.0:
        fb_setup_sec = float(pilot_setup)
    else:
        fb_entries = 2.15 * _prime_pi_approx(float(max(2, int(params['B']))))
        fb_setup_sec = fb_entries * cal.fb_setup_us_per_fb_prime * 1e-6

    collection_sec: float | None = (
        float(target_unique) / effective_unique_rate if effective_unique_rate > 0.0 else None
    )
    import_dedup_sec = float(est_raw) * cal.import_dedup_us_per_raw_rel * 1e-6

    eff_la_ops = cal.effective_la_ops_per_sec(t)
    la_info = estimate_la_cost(est_rows, est_cols, est_nnz, la_ops_per_sec=eff_la_ops)
    la_sec = float(la_info['estimated_la_seconds'] or 0.0)
    sqrt_sec = float(est_rows) * cal.sqrt_us_per_matrix_row * 1e-6

    poly_sec = max(0.0, float(polyselect_seconds))
    total_sec: float | None = (
        poly_sec + fb_setup_sec + collection_sec + import_dedup_sec + filter_sec + la_sec + sqrt_sec
        if collection_sec is not None
        else None
    )

    guard = evaluate_extrapolation_guard(
        int(pilot_metrics.get('tile_count', 0) or 0),
        int(pilot_metrics.get('unique_relations', 0) or 0),
        unique_rate,
        min_tiles=min_tiles_for_extrapolation,
        min_relations=min_relations_for_extrapolation,
        target_relations=target_unique,
    )

    return {
        'polyselect_seconds': poly_sec,
        'fb_setup_seconds': fb_setup_sec,
        'collection_seconds': collection_sec,
        'import_dedup_seconds': import_dedup_sec,
        'filter_seconds': filter_sec,
        'la_seconds': la_sec,
        'sqrt_seconds': sqrt_sec,
        'total_estimated_seconds': total_sec,
        'target_unique_relations': int(target_unique),
        'est_raw_relations': int(est_raw),
        'est_matrix_rows': int(est_rows),
        'est_matrix_cols': int(est_cols),
        'est_matrix_nnz': int(est_nnz),
        'effective_la_ops_per_sec': eff_la_ops,
        'threads': t,
        'estimation_mode': estimation_mode,
        'extrapolation_allowed': bool(guard['extrapolation_allowed']),
        'extrapolation_warning': guard['extrapolation_warning'],
        'poly_quality_murphy_E': (poly_quality or {}).get('murphy_E_common'),
    }


def is_candidate_eligible(candidate: dict[str, Any]) -> bool:
    """Return True iff certificates are valid, resource budget passed, and E2E cost is finite."""
    pilot = candidate.get('pilot_metrics') or {}
    if not bool(pilot.get('certificates_all_valid', False)):
        return False
    if int(pilot.get('certificates_invalid', 0) or 0) > 0:
        return False
    res_check = candidate.get('resource_check') or {}
    if not bool(res_check.get('passed', False)):
        return False
    total = (candidate.get('cost_model') or {}).get('total_estimated_seconds')
    return total is not None and math.isfinite(float(total)) and float(total) > 0.0


def select_best_candidate(
    candidates: list[dict[str, Any]],
    *,
    hysteresis_margin: float = DEFAULT_HYSTERESIS_MARGIN,
) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """Select the lowest estimated E2E cost eligible candidate with baseline hysteresis.

    Only candidates with valid certificates and passing single-GPU resource budgets
    are eligible. An alternative must beat ``static_baseline`` by at least
    ``hysteresis_margin`` (default 2%) to avoid chasing pilot measurement noise.
    """
    if not candidates:
        raise ValueError('candidates list must be non-empty')

    baseline = next((c for c in candidates if c.get('is_static_baseline')), candidates[0])
    eligible = [c for c in candidates if is_candidate_eligible(c)]

    if not eligible:
        selected = baseline
        reason = 'no_eligible_candidate_fallback_to_baseline'
    else:
        best = min(eligible, key=lambda c: float(c['cost_model']['total_estimated_seconds']))
        if is_candidate_eligible(baseline) and best['trial_id'] != baseline['trial_id']:
            base_total = float(baseline['cost_model']['total_estimated_seconds'])
            best_total = float(best['cost_model']['total_estimated_seconds'])
            improvement = (base_total - best_total) / base_total
            if improvement < float(hysteresis_margin):
                selected = baseline
                reason = 'retained_static_baseline_within_hysteresis'
            else:
                selected = best
                reason = 'lowest_estimated_e2e_cost_within_budget'
        elif best['trial_id'] == baseline['trial_id']:
            selected = baseline
            reason = 'static_baseline_optimal'
        else:
            selected = best
            reason = 'baseline_ineligible_selected_best_feasible'

    base_pilot = baseline.get('pilot_metrics') or {}
    sel_pilot = selected.get('pilot_metrics') or {}
    base_cost = baseline.get('cost_model') or {}
    sel_cost = selected.get('cost_model') or {}
    base_total = base_cost.get('total_estimated_seconds')
    sel_total = sel_cost.get('total_estimated_seconds')

    speedup_ratio = (
        float(base_total) / float(sel_total)
        if (base_total is not None and sel_total is not None and float(sel_total) > 0.0)
        else None
    )
    e2e_delta = (
        float(sel_total) - float(base_total)
        if (base_total is not None and sel_total is not None)
        else None
    )
    base_u = float(base_pilot.get('unique_per_sieve_second', 0.0) or 0.0)
    sel_u = float(sel_pilot.get('unique_per_sieve_second', 0.0) or 0.0)
    base_dup = float(base_pilot.get('duplicate_rate', 0.0) or 0.0)
    sel_dup = float(sel_pilot.get('duplicate_rate', 0.0) or 0.0)

    comparison = {
        'baseline_trial_id': baseline['trial_id'],
        'selected_trial_id': selected['trial_id'],
        'selection_reason': reason,
        'hysteresis_margin': float(hysteresis_margin),
        'baseline_unique_per_sieve_second': base_u,
        'selected_unique_per_sieve_second': sel_u,
        'delta_unique_per_sieve_second': sel_u - base_u,
        'baseline_duplicate_rate': base_dup,
        'selected_duplicate_rate': sel_dup,
        'delta_duplicate_rate': sel_dup - base_dup,
        'baseline_total_estimated_seconds': base_total,
        'selected_total_estimated_seconds': sel_total,
        'delta_total_estimated_seconds': e2e_delta,
        'estimated_speedup_ratio': speedup_ratio,
        'selected_resource_margins': (selected.get('resource_check') or {}).get('margins'),
        'eligible_count': len(eligible),
        'total_candidates': len(candidates),
    }
    return selected, reason, comparison


def _run_pilot_sample(
    binary: Path,
    poly_file: Path,
    directory: Path,
    job: dict[str, Any],
    tiles: int,
    env: dict[str, str],
    *,
    cpu: bool = False,
) -> dict[str, Any]:
    """Execute one pilot sieve sample (delegating to ``tools.tune.run_sample`` on GPU path)."""
    if not cpu:
        return run_sample(binary, poly_file, directory, job, tiles, env)

    if directory.exists():
        raise ValueError(f'pilot directory already exists: {directory}; use a new --work-dir')
    directory.mkdir(parents=True)
    logfile = directory / 'sieve.log'
    cmd = tune_command(binary, job['n'], poly_file, directory, job, tiles) + ['--cpu']
    started = time.perf_counter()
    with logfile.open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            rc = proc.wait()
        except BaseException:
            proc.terminate()
            proc.wait()
            raise
        rss = peak_rss(proc)
        if rc != 0:
            raise subprocess.CalledProcessError(rc, cmd)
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
        peak_rss_bytes=rss,
    )
    stats['unique_per_sieve_second'] = stats['unique_relations'] / sieve_seconds if sieve_seconds > 0 else 0.0
    stats['unique_per_process_second'] = stats['unique_relations'] / process_seconds if process_seconds > 0 else 0.0
    stats['full_smooth_per_sieve_second'] = stats['full_smooth_relations'] / sieve_seconds if sieve_seconds > 0 else 0.0
    return stats


def _run_candidate_q_bands(
    binary: Path,
    poly_file: Path,
    trial_dir: Path,
    job: dict[str, Any],
    q_bands: list[tuple[int, int]],
    total_tiles: int,
    env: dict[str, str],
    *,
    cpu: bool = False,
) -> tuple[dict[str, Any], list[Path], list[dict[str, Any]]]:
    """Run one repeat across a candidate's q-bands and aggregate deduplicated yield."""
    if len(q_bands) <= 1:
        q_min, q_max = q_bands[0] if q_bands else (0, 0)
        band_job = dict(job)
        if q_min or q_max:
            band_job.update(q=0, q_min=q_min, q_max=q_max)
        stats = _run_pilot_sample(binary, poly_file, trial_dir, band_job, total_tiles, env, cpu=cpu)
        breakdown = [{
            'q_min': q_min,
            'q_max': q_max,
            'label': f'{q_min}:{q_max}',
            'tile_count': int(stats.get('tile_count', total_tiles)),
            'raw_reports': int(stats.get('raw_reports', 0)),
            'unique_relations': int(stats.get('unique_relations', 0)),
            'duplicate_rate': float(stats.get('duplicate_rate', 0.0)),
            'sieve_seconds': float(stats.get('sieve_seconds', 0.0)),
            'unique_per_sieve_second': float(stats.get('unique_per_sieve_second', 0.0)),
        }]
        return stats, [trial_dir], breakdown

    per_band_tiles = max(1, total_tiles // len(q_bands))
    band_dirs: list[Path] = []
    breakdown: list[dict[str, Any]] = []
    proc_sec = 0.0
    setup_sec = 0.0
    backend_sec = 0.0
    sieve_sec = 0.0
    rss_values: list[int] = []
    sum_raw = 0
    sum_unique_local = 0
    sum_tiles = 0

    for idx, (q_min, q_max) in enumerate(q_bands):
        band_job = dict(job, q=0, q_min=q_min, q_max=q_max)
        bdir = trial_dir / f'qband-{idx}-{q_min}-{q_max}'
        bstats = _run_pilot_sample(binary, poly_file, bdir, band_job, per_band_tiles, env, cpu=cpu)
        band_dirs.append(bdir)
        proc_sec += float(bstats.get('process_seconds', 0.0))
        setup_sec = max(setup_sec, float(bstats.get('setup_seconds', 0.0)))
        backend_sec += float(bstats.get('backend_seconds', 0.0))
        sieve_sec += float(bstats.get('sieve_seconds', 0.0))
        sum_raw += int(bstats.get('raw_reports', 0))
        sum_unique_local += int(bstats.get('unique_relations', 0))
        sum_tiles += int(bstats.get('tile_count', per_band_tiles))
        if bstats.get('peak_rss_bytes'):
            rss_values.append(int(bstats['peak_rss_bytes']))
        breakdown.append({
            'q_min': q_min,
            'q_max': q_max,
            'label': f'{q_min}:{q_max}',
            'tile_count': int(bstats.get('tile_count', per_band_tiles)),
            'raw_reports': int(bstats.get('raw_reports', 0)),
            'unique_relations': int(bstats.get('unique_relations', 0)),
            'duplicate_rate': float(bstats.get('duplicate_rate', 0.0)),
            'sieve_seconds': float(bstats.get('sieve_seconds', 0.0)),
            'unique_per_sieve_second': float(bstats.get('unique_per_sieve_second', 0.0)),
        })

    # Recompute exact cross-band deduplication when real tile shards exist on disk;
    # fall back cleanly to summed pilot stats when run_sample is mocked in unit tests.
    has_shards = any(any(d.glob('tile-*.rels')) for d in band_dirs if d.is_dir())
    if has_shards:
        combined = relation_stats(band_dirs, int(job['B']))
    else:
        dups = max(0, sum_raw - sum_unique_local)
        combined = {
            'tile_count': sum_tiles,
            'raw_reports': sum_raw,
            'unique_relations': sum_unique_local,
            'duplicate_relations': dups,
            'duplicate_rate': dups / float(sum_raw) if sum_raw > 0 else 0.0,
            'full_smooth_relations': 0,
        }

    combined.update(
        process_seconds=proc_sec,
        setup_seconds=setup_sec,
        backend_seconds=backend_sec,
        sieve_seconds=sieve_sec,
        directory=str(trial_dir),
        peak_rss_bytes=max(rss_values) if rss_values else None,
        unique_per_sieve_second=combined['unique_relations'] / sieve_sec if sieve_sec > 0 else 0.0,
        unique_per_process_second=combined['unique_relations'] / proc_sec if proc_sec > 0 else 0.0,
    )
    return combined, band_dirs, breakdown


def _obtain_polynomial(
    args: argparse.Namespace,
    work_dir: Path,
    n_int: int,
    settings: dict[str, Any],
) -> tuple[Path, float]:
    """Return ``(poly_path, polyselect_seconds)`` from ``--poly-file`` or native selection."""
    if getattr(args, 'poly_file', None) is not None:
        poly_path = Path(args.poly_file).resolve()
        if not poly_path.is_file():
            raise FileNotFoundError(f'polynomial file not found: {poly_path}')
        return poly_path, 0.0

    started = time.perf_counter()
    poly_dir = work_dir / 'polyselect'
    poly_dir.mkdir(parents=True, exist_ok=True)
    msieve_bin = getattr(args, 'msieve_binary', None)
    select_msieve = getattr(_polyselect_mod, 'select_msieve', None)
    if msieve_bin is not None and callable(select_msieve):
        poly_path = Path(
            select_msieve(
                n_int,
                poly_dir,
                settings,
                Path(args.binary).resolve(),
                Path(msieve_bin).resolve(),
                threads=int(getattr(args, 'threads', 1)),
                seconds=int(getattr(args, 'poly_seconds', 60)),
                rng_seed=int(getattr(args, 'seed', 42)),
            )
        ).resolve()
        return poly_path, time.perf_counter() - started

    poly_out = poly_dir / 'generated.poly'
    cmd = [str(args.binary), str(n_int), '--write-poly', str(poly_out), '--plan']
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    if not poly_out.is_file():
        raise RuntimeError(f'native planner did not write polynomial file: {poly_out}')
    return poly_out.resolve(), time.perf_counter() - started


def load_plan_cli_flags(
    plan_path: Path | str,
    *,
    expected_n: int | str | None = None,
    poly_file: Path | str | None = None,
) -> tuple[dict[str, Any], list[str]]:
    """Load and validate a saved ``plan.json`` and return ``(plan, selected_cli_flags)``.

    Verifies schema version, optional ``N`` match, optional polynomial SHA-256
    integrity, Msieve ``lpb < 48`` caps, and flag whitelist before returning flags
    for ``tools/gnfs.py`` or ``gnfs_native``.
    """
    path = Path(plan_path).resolve()
    plan = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(plan, dict) or plan.get('schema_version') != PLAN_SCHEMA_VERSION:
        raise ValueError(
            f'unsupported plan schema_version in {path}: expected {PLAN_SCHEMA_VERSION}'
        )
    for req in ('n', 'poly_sha256', 'selected_trial_id', 'selected_params', 'selected_cli_flags'):
        if req not in plan:
            raise ValueError(f'plan {path} missing required field {req!r}')

    if expected_n is not None and str(int(expected_n)) != str(plan['n']):
        raise ValueError(
            f'plan N mismatch: plan has N={plan["n"]}, expected N={int(expected_n)}'
        )

    if poly_file is not None:
        actual_sha = _sha256_file(Path(poly_file).resolve())
        if actual_sha != plan['poly_sha256']:
            raise ValueError(
                f'plan polynomial SHA-256 mismatch: plan expects {plan["poly_sha256"]}, '
                f'got {actual_sha} for {poly_file}'
            )

    params = plan['selected_params']
    if not isinstance(params, dict):
        raise ValueError(f'plan {path} has invalid selected_params')
    eff0 = effective_lpb(params, 0)
    eff1 = effective_lpb(params, 1)
    if eff0 >= MSIEVE_MAX_LPB_EXCLUSIVE or eff1 >= MSIEVE_MAX_LPB_EXCLUSIVE:
        raise ValueError(
            f'plan selected_params violate Msieve lpb < {MSIEVE_MAX_LPB_EXCLUSIVE} '
            f'(lpb0={eff0}, lpb1={eff1})'
        )

    raw_flags = plan['selected_cli_flags']
    if not isinstance(raw_flags, list) or len(raw_flags) % 2 != 0:
        raise ValueError(f'plan {path} has malformed selected_cli_flags')
    validated: list[str] = []
    for i in range(0, len(raw_flags), 2):
        flag = str(raw_flags[i])
        val = str(raw_flags[i + 1])
        if flag not in ALLOWED_PLAN_CLI_FLAGS:
            raise ValueError(f'disallowed CLI flag in plan {path}: {flag!r}')
        if not val.isascii() or not val.isdigit():
            raise ValueError(f'non-integer value for {flag} in plan {path}: {val!r}')
        validated.extend([flag, val])

    return plan, validated


def render_plan_markdown(plan: dict[str, Any]) -> str:
    """Render a crisp Markdown comparison table and decision summary for ``plan.md``."""
    lines: list[str] = []
    lines.append('# GNFS-gpu Empirical Parameter Optimization Plan')
    lines.append('')
    lines.append(
        '> **Completion Status Disclaimer**: Pilot trials evaluate bounded tile regions '
        f'(`completion_status = {plan.get("completion_status", "pilot_only_estimated")}`). '
        'Estimated E2E times are cost-model projections and MUST NOT be conflated with '
        'completed full factorization.'
    )
    lines.append('')
    lines.append(f'- **N**: `{plan["digits"]}d` (`{plan["bits"]}` bits)')
    if plan.get('holdout_label'):
        lines.append(f'- **Holdout label**: `{plan["holdout_label"]}`')
    lines.append(f'- **Seed**: `{plan["seed"]}`')
    lines.append(f'- **Budget profile**: `{plan["budget_profile"]}`')
    lines.append(f'- **Polynomial**: `{plan["poly_file"]}` (`sha256={plan["poly_sha256"][:16]}...`)')

    pq = plan.get('poly_quality') or {}
    if pq:
        alpha_s = f'{pq["alpha_alg"]:.3f}' if pq.get('alpha_alg') is not None else '-'
        skew_s = f'{pq["skew"]:.3g}' if pq.get('skew') is not None else '-'
        me_s = f'{pq["murphy_E_common"]:.4e}' if pq.get('murphy_E_common') is not None else '-'
        lines.append(
            f'- **Polynomial quality**: `alpha_alg={alpha_s}`, `skew={skew_s}`, `murphy_E_common={me_s}`'
        )

    bvs = plan.get('baseline_vs_selected') or {}
    lines.append(f'- **Selected trial**: `{plan["selected_trial_id"]}` (`{bvs.get("selection_reason", "-")}`)')
    if bvs.get('estimated_speedup_ratio') is not None:
        lines.append(
            f'- **Baseline vs Selected**: est. speedup `{bvs["estimated_speedup_ratio"]:.3f}x`, '
            f'delta E2E `{bvs["delta_total_estimated_seconds"]:+.1f}s`, '
            f'delta unique/s `{bvs["delta_unique_per_sieve_second"]:+.2f}`, '
            f'delta dup `{100.0 * bvs["delta_duplicate_rate"]:+.2f}%`'
        )
    lines.append('')

    lines.append('## Candidate Comparison')
    lines.append('')
    lines.append(
        '| Trial | Axis | Key Params | Uniq/s | Dup % | Certs (ok/bad) '
        '| Filter (excess / RxC / nnz) | Est E2E (s) | VRAM / RAM / Disk | Budget | Status |'
    )
    lines.append('|---|---|---|---:|---:|---|---|---:|---|---|---|')

    for cand in plan.get('candidates') or []:
        tid = cand['trial_id']
        marker = ' *' if tid == plan.get('selected_trial_id') else ''
        axis = cand.get('axis', '-')
        p = cand.get('params') or {}
        lpb_s = f'lpb={p.get("lpb0", 0)}/{p.get("lpb1", 0)}' if (p.get('lpb0') or p.get('lpb1')) else f'lp={p.get("lp", "-")}'
        key_p = f'B={p.get("B", "-")} {lpb_s} {p.get("width", "-")}x{p.get("height", "-")} q={p.get("q_min", 0)}'
        pilot = cand.get('pilot_metrics') or {}
        u_rate = float(pilot.get('unique_per_sieve_second', 0.0) or 0.0)
        dup_pct = 100.0 * float(pilot.get('duplicate_rate', 0.0) or 0.0)
        c_chk = int(pilot.get('certificates_checked', 0) or 0)
        c_bad = int(pilot.get('certificates_invalid', 0) or 0)
        cert_s = f'{max(0, c_chk - c_bad)}/{c_bad}'

        filt = pilot.get('filter_result')
        if isinstance(filt, dict):
            ex = filt.get('post_filter_excess')
            mr, mc, mn = filt.get('matrix_rows'), filt.get('matrix_cols'), filt.get('matrix_nnz')
            mat = f'{mr}x{mc}/{mn}' if (mr is not None and mn is not None) else '-'
            filt_s = f'{ex if ex is not None else "-"} / {mat}'
        else:
            filt_s = '-'

        cm = cand.get('cost_model') or {}
        tot = cm.get('total_estimated_seconds')
        tot_s = f'{tot:.1f}' if tot is not None else 'N/A'

        vram_mib = float(pilot.get('vram_estimate_bytes', 0) or 0) / (1024 ** 2)
        ram_mib = float(pilot.get('peak_rss_bytes', 0) or 0) / (1024 ** 2)
        disk_gib = float(pilot.get('disk_estimate_bytes', 0) or 0) / (1024 ** 3)
        res_s = f'{vram_mib:.0f}M / {ram_mib:.0f}M / {disk_gib:.2f}G'

        rc = cand.get('resource_check') or {}
        budget_s = 'PASS' if rc.get('passed') else 'FAIL'
        status_s = cand.get('completion_status', 'pilot_only_estimated')

        lines.append(
            f'| `{tid}`{marker} | {axis} | {key_p} | {u_rate:.2f} | {dup_pct:.1f}% '
            f'| {cert_s} | {filt_s} | {tot_s} | {res_s} | {budget_s} | `{status_s}` |'
        )
    lines.append('')

    lines.append('## Selected CLI Flags')
    lines.append('')
    lines.append('```text')
    lines.append(' '.join(plan.get('selected_cli_flags') or []))
    lines.append('```')
    lines.append('')

    violations_any = [
        (c['trial_id'], (c.get('resource_check') or {}).get('violations') or [])
        for c in (plan.get('candidates') or [])
        if (c.get('resource_check') or {}).get('violations')
    ]
    if violations_any:
        lines.append('## Budget Violations')
        lines.append('')
        for tid, vlist in violations_any:
            for msg in vlist:
                lines.append(f'- `{tid}`: {msg}')
        lines.append('')

    warnings_any = [
        (c['trial_id'], (c.get('cost_model') or {}).get('extrapolation_warning'))
        for c in (plan.get('candidates') or [])
        if (c.get('cost_model') or {}).get('extrapolation_warning')
    ]
    if warnings_any:
        lines.append('## Extrapolation Guard Warnings')
        lines.append('')
        for tid, msg in warnings_any:
            lines.append(f'- `{tid}`: {msg}')
        lines.append('')

    return '\n'.join(lines)


def run_planner(
    args: argparse.Namespace,
    *,
    static_baseline_override: dict[str, Any] | None = None,
    calibration: CostModelCalibration | None = None,
) -> dict[str, Any]:
    """Execute empirical pilot-driven parameter optimization and emit ``plan.json`` + ``plan.md``."""
    if int(args.pilot_tiles) < 1 or int(args.repeat) < 1 or int(args.max_trials) < 1 or int(args.threads) < 1:
        raise ValueError('pilot-tiles, repeat, max-trials, and threads must be positive')
    if float(getattr(args, 'hysteresis_pct', 2.0)) < 0.0:
        raise ValueError('hysteresis-pct must be nonnegative')

    n_str = str(args.n).strip()
    if not n_str.isdigit() or int(n_str) < 4:
        raise ValueError(f'N must be a decimal integer >= 4; got {args.n!r}')
    n_int = int(n_str)

    binary = Path(args.binary).resolve()
    work_dir = Path(args.work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    plan_md_path = (
        Path(args.plan_md).resolve() if getattr(args, 'plan_md', None) else (work_dir / 'plan.md')
    )

    budget_limits = load_budget_profile(
        getattr(args, 'budget_file', DEFAULT_BUDGET_FILE),
        getattr(args, 'budget_profile', DEFAULT_BUDGET_PROFILE),
        vram_budget_mib=getattr(args, 'vram_budget_mib', None),
        ram_budget_mib=getattr(args, 'ram_budget_mib', None),
        disk_budget_gib=getattr(args, 'disk_budget_gib', None),
    )

    if static_baseline_override is not None:
        static_baseline = normalize_params(static_baseline_override, digits=len(n_str))
    else:
        static_baseline = query_static_baseline(binary, n_str)

    poly_path, polyselect_seconds = _obtain_polynomial(args, work_dir, n_int, static_baseline)
    poly_info = read_poly_file(poly_path)
    if int(poly_info['n']) != n_int:
        raise ValueError(f'polynomial N={poly_info["n"]} does not match --n {n_int}')
    poly_sha = _sha256_file(poly_path)

    poly_quality = evaluate_polynomial_quality(poly_info, static_baseline, poly_file=poly_path)
    cal = calibration or CostModelCalibration()

    scheduled, search_space = generate_candidates(
        static_baseline,
        poly_quality,
        budget_limits=budget_limits,
        max_trials=int(args.max_trials),
        seed=int(args.seed),
    )

    want_filter = bool(getattr(args, 'filter', False))
    msieve_exec = (
        resolve_msieve_executable(getattr(args, 'msieve_binary', None))
        if want_filter
        else None
    )

    base_env = os.environ.copy()
    base_env.pop('GNFS_PROFILE', None)
    base_env.setdefault('GNFS_NVRTC_CACHE', str(work_dir / 'nvrtc-cache'))
    use_cpu = bool(getattr(args, 'cpu', False))

    # Optional 1-tile warmup (never counted in candidate measurements).
    if not bool(getattr(args, 'skip_warmup', False)) and not use_cpu:
        warm_job = dict(static_baseline)
        warm_job.update(
            n=n_int,
            degree=poly_info['degree'],
            y0=poly_info['y0'],
            y1=poly_info['y1'],
            coefficients=list(poly_info['coefficients']),
        )
        _run_pilot_sample(binary, poly_path, work_dir / 'warm-pilot', warm_job, 1, base_env, cpu=False)

    evaluated: list[dict[str, Any]] = []
    max_cert_checks = int(getattr(args, 'max_cert_checks', DEFAULT_MAX_CERT_CHECKS))
    min_tiles_extrap = int(getattr(args, 'min_tiles_for_extrapolation', DEFAULT_MIN_TILES_FOR_EXTRAPOLATION))
    min_rels_extrap = int(getattr(args, 'min_relations_for_extrapolation', DEFAULT_MIN_RELATIONS_FOR_EXTRAPOLATION))

    for cand in scheduled:
        trial_id = cand['trial_id']
        params = dict(cand['params'])
        q_bands = [(int(b[0]), int(b[1])) for b in cand['q_bands']]

        trial_job = dict(params)
        trial_job.update(
            n=n_int,
            degree=poly_info['degree'],
            y0=poly_info['y0'],
            y1=poly_info['y1'],
            coefficients=list(poly_info['coefficients']),
        )

        runs: list[dict[str, Any]] = []
        first_dirs: list[Path] = []
        first_breakdown: list[dict[str, Any]] = []
        for rep in range(int(args.repeat)):
            tdir = work_dir / f'{trial_id}-r{rep}'
            stats, band_dirs, breakdown = _run_candidate_q_bands(
                binary,
                poly_path,
                tdir,
                trial_job,
                q_bands,
                int(args.pilot_tiles),
                base_env,
                cpu=use_cpu,
            )
            runs.append(stats)
            if rep == 0:
                first_dirs = band_dirs
                first_breakdown = breakdown

        agg_sieve_sec = float(statistics.median(float(r.get('sieve_seconds', 0.0)) for r in runs))
        agg_proc_sec = float(statistics.median(float(r.get('process_seconds', 0.0)) for r in runs))
        agg_setup_sec = float(statistics.median(float(r.get('setup_seconds', 0.0)) for r in runs))
        agg_u_sieve = float(statistics.median(float(r.get('unique_per_sieve_second', 0.0)) for r in runs))
        agg_u_proc = float(statistics.median(float(r.get('unique_per_process_second', 0.0)) for r in runs))

        pilot_rss_vals = [int(r['peak_rss_bytes']) for r in runs if r.get('peak_rss_bytes')]
        observed_pilot_rss = max(pilot_rss_vals) if pilot_rss_vals else None

        certs = verify_relation_certificates(
            first_dirs,
            trial_job,
            lpb0=int(trial_job['lpb0']),
            lpb1=int(trial_job['lpb1']),
            max_checks=max_cert_checks if max_cert_checks > 0 else None,
            lp=int(trial_job['lp']),
        )

        filter_result: dict[str, Any] | None = None
        if want_filter:
            assert msieve_exec is not None
            filter_result = run_msieve_filter(
                first_dirs,
                work_dir / f'filter-{trial_id}',
                trial_job,
                msieve_exec,
                threads=int(args.threads),
                poly_file=poly_path,
                la_ops_per_sec=cal.effective_la_ops_per_sec(int(args.threads)),
            )
            if filter_result.get('peak_rss_bytes'):
                f_rss = int(filter_result['peak_rss_bytes'])
                observed_pilot_rss = max(observed_pilot_rss or 0, f_rss)

        pilot_metrics: dict[str, Any] = {
            'tile_count': int(runs[0].get('tile_count', int(args.pilot_tiles))),
            'raw_reports': int(runs[0].get('raw_reports', 0)),
            'unique_relations': int(runs[0].get('unique_relations', 0)),
            'duplicate_rate': float(runs[0].get('duplicate_rate', 0.0)),
            'sieve_seconds': agg_sieve_sec,
            'process_seconds': agg_proc_sec,
            'setup_seconds': agg_setup_sec,
            'unique_per_sieve_second': agg_u_sieve,
            'unique_per_process_second': agg_u_proc,
            'q_band_breakdown': first_breakdown,
            'certificates_all_valid': bool(certs['certificates_all_valid']),
            'certificates_checked': int(certs['certificates_checked']),
            'certificates_invalid': int(certs['certificates_invalid']),
            'certificate_errors': list(certs.get('certificate_errors') or []),
            'filter_result': filter_result,
        }

        cost_model = estimate_e2e_cost(
            params,
            pilot_metrics,
            poly_quality=poly_quality,
            calibration=cal,
            threads=int(args.threads),
            polyselect_seconds=polyselect_seconds,
            min_tiles_for_extrapolation=min_tiles_extrap,
            min_relations_for_extrapolation=min_rels_extrap,
        )

        resources = estimate_resources(
            params,
            target_unique_relations=cost_model['target_unique_relations'],
            est_raw_relations=cost_model['est_raw_relations'],
            est_matrix_rows=cost_model['est_matrix_rows'],
            est_matrix_nnz=cost_model['est_matrix_nnz'],
            observed_peak_rss_bytes=observed_pilot_rss,
            calibration=cal,
        )
        resource_check = check_resource_budget(
            params,
            resources,
            budget_limits,
            est_raw_relations=cost_model['est_raw_relations'],
            target_unique_relations=cost_model['target_unique_relations'],
        )

        pilot_metrics['peak_rss_bytes'] = int(
            observed_pilot_rss if observed_pilot_rss is not None else resources['host_ram_estimate_bytes']
        )
        pilot_metrics['host_ram_estimate_bytes'] = int(resources['host_ram_estimate_bytes'])
        pilot_metrics['vram_estimate_bytes'] = int(resources['vram_estimate_bytes'])
        pilot_metrics['disk_estimate_bytes'] = int(resources['disk_estimate_bytes'])

        evaluated.append({
            'trial_id': trial_id,
            'is_static_baseline': bool(cand['is_static_baseline']),
            'axis': cand['axis'],
            'rationale': cand['rationale'],
            'params': params,
            'cli_flags': list(cand['cli_flags']),
            'pilot_metrics': pilot_metrics,
            'resource_estimates': resources,
            'resource_check': resource_check,
            'cost_model': cost_model,
            'completion_status': 'pilot_only_estimated',
        })

    hysteresis_margin = float(getattr(args, 'hysteresis_pct', 2.0)) / 100.0
    selected, _, comparison = select_best_candidate(
        evaluated,
        hysteresis_margin=hysteresis_margin,
    )

    plan: dict[str, Any] = {
        'schema_version': PLAN_SCHEMA_VERSION,
        'seed': int(args.seed),
        'n': n_str,
        'digits': len(n_str),
        'bits': n_int.bit_length(),
        'holdout_label': getattr(args, 'holdout_label', None),
        'poly_file': str(poly_path),
        'poly_sha256': poly_sha,
        'poly_quality': poly_quality,
        'budget_profile': budget_limits['budget_profile'],
        'budget_limits': budget_limits,
        'calibration': cal.to_dict(),
        'static_baseline': static_baseline,
        'search_space': search_space,
        'candidates': evaluated,
        'selected_trial_id': selected['trial_id'],
        'selected_params': dict(selected['params']),
        'selected_cli_flags': list(selected['cli_flags']),
        'baseline_vs_selected': comparison,
        'completion_status': 'pilot_only_estimated',
    }

    atomic_json(work_dir / 'plan.json', plan)
    plan_md_path.write_text(render_plan_markdown(plan), encoding='utf-8')
    return plan


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True, help='path to gnfs_native binary')
    p.add_argument('--n', required=True, help='target decimal integer N >= 4')
    p.add_argument('--poly-file', type=Path, help='CADO-format polynomial file (optional)')
    p.add_argument('--msieve-binary', type=Path, help='path to native Msieve binary (for --filter or polyselect)')
    p.add_argument('--poly-seconds', type=int, default=60, help='polyselect time budget when --poly-file is omitted')
    p.add_argument('--work-dir', type=Path, required=True, help='output working directory for plan.json and plan.md')
    p.add_argument('--budget-file', type=Path, default=DEFAULT_BUDGET_FILE, help='versioned M1/M2 budget JSON file')
    p.add_argument('--budget-profile', default=DEFAULT_BUDGET_PROFILE, help='budget profile name inside --budget-file')
    p.add_argument('--vram-budget-mib', type=float, default=None, help='override VRAM budget in MiB')
    p.add_argument('--ram-budget-mib', type=float, default=None, help='override host RAM budget in MiB')
    p.add_argument('--disk-budget-gib', type=float, default=None, help='override disk budget in GiB')
    p.add_argument('--pilot-tiles', type=int, default=64, help='pilot tile count per candidate repeat')
    p.add_argument('--repeat', type=int, default=2, help='pilot repeats per candidate (median timing)')
    p.add_argument('--max-trials', type=int, default=10, help='maximum total candidates including static_baseline')
    p.add_argument('--seed', type=int, default=42, help='deterministic RNG seed for candidate ordering/sampling')
    p.add_argument('--filter', action='store_true', help='run native Msieve -nc1 filtering on pilot relations')
    p.add_argument('--threads', type=int, default=16, help='CPU thread count for filter/LA cost calibration')
    p.add_argument('--hysteresis-pct', type=float, default=2.0, help='minimum E2E improvement %% over baseline to switch')
    p.add_argument('--max-cert-checks', type=int, default=DEFAULT_MAX_CERT_CHECKS, help='max certificates verified per trial')
    p.add_argument('--min-tiles-for-extrapolation', type=int, default=DEFAULT_MIN_TILES_FOR_EXTRAPOLATION)
    p.add_argument('--min-relations-for-extrapolation', type=int, default=DEFAULT_MIN_RELATIONS_FOR_EXTRAPOLATION)
    p.add_argument('--holdout-label', default=None, help='optional holdout benchmark label recorded in plan.json')
    p.add_argument('--plan-md', type=Path, default=None, help='output path for plan.md (default: <work-dir>/plan.md)')
    p.add_argument('--skip-warmup', action='store_true', help='skip 1-tile GPU warmup before pilot runs')
    p.add_argument('--cpu', action='store_true', help='run pilot sieving with --cpu')
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_planner(args)
    print(f'plan: {Path(args.work_dir).resolve() / "plan.json"}', flush=True)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f'error: {error}', file=sys.stderr)
        sys.exit(2)
