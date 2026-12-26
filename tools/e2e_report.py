"""Unified non-overlapping E2E stage aggregator, checkpoint overhead & gate evaluator.

Ingests optional JSON artifacts from polyselect, timing_study / bench, finish/msieve
filtering, postprocess_compare, checkpoint overhead, WDDM report, and the versioned
M1/M2 budget manifest (`docs/budgets/m1-m2-budget.json`) and emits `e2e_baseline.json`
and `e2e_baseline.csv`.

Strict accounting invariant:
  - Top-level sequential stages (`polyselect`, `fb`, `collection_active`, `import`,
    `dedup`, `filter`, `la`, `sqrt`) partition active E2E wall time without overlap.
  - Intra-collection GPU kernel work shares (`setup`, `sieve`, `resieve`, `cofactor`,
    `certificate`) and async host threads (`verify_seconds`, `commit_seconds`,
    `queue_wait_seconds`, `host_other_seconds`) overlap across streams/threads and are
    NEVER summed into E2E wall time.

Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


SCHEMA_VERSION = 1

TOP_LEVEL_STAGES = (
    'polyselect',
    'fb',
    'collection_active',
    'import',
    'dedup',
    'filter',
    'la',
    'sqrt',
)

GPU_KERNEL_STAGES = (
    'setup',
    'sieve',
    'resieve',
    'cofactor',
    'certificate',
)

ASYNC_HOST_METRICS = (
    'verify_seconds',
    'commit_seconds',
    'queue_wait_seconds',
    'host_other_seconds',
)

DEFAULT_BUDGET_PROFILE = 'M1_single_gpu_e2e_24gib'

DEFAULT_GATES = {
    'issue_25_gpu_idle_pct': 10.0,
    'issue_34_la_e2e_pct': 20.0,
    'issue_37_collection_e2e_pct': 70.0,
}

DEFAULT_PROFILE_BUDGETS = {
    'description': 'Default M1 single-GPU 24 GiB fallback budget',
    'verified_on_hardware': True,
    'basis': 'default_fallback',
    'vram_reserved_budget_bytes': 20 * 1024 ** 3,
    'host_ram_budget_bytes': 24 * 1024 ** 3,
    'disk_budget_bytes': 64 * 1024 ** 3,
    'wddm_dispatch_p99_ms': 250.0,
    'wddm_dispatch_max_ms': 1000.0,
    'measurement_overhead_max_pct': 5.0,
    'checkpoint_overhead_max_pct': 2.0,
    'max_lost_work_units': 1,
}


def _num(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    return None


def _stat_median(stats: Mapping[str, Any], key: str) -> Optional[float]:
    entry = stats.get(key)
    if isinstance(entry, Mapping):
        return _num(entry.get('median'))
    return _num(entry)


def _stat_max(stats: Mapping[str, Any], key: str) -> Optional[float]:
    entry = stats.get(key)
    if isinstance(entry, Mapping):
        return _num(entry.get('max'))
    return _num(entry)


def _select_bench_stats_and_runs(
    timing_study: Optional[Mapping[str, Any]],
    bench: Optional[Mapping[str, Any]],
) -> tuple[Mapping[str, Any], list[Mapping[str, Any]], str]:
    """Select the primary collection metric stats (prefer warm-on/warm-off from study, else bench)."""
    if timing_study:
        groups = timing_study.get('groups')
        runs = [r for r in (timing_study.get('runs') or []) if isinstance(r, Mapping)]
        if isinstance(groups, Mapping):
            for preferred in ('warm-on', 'warm-off', 'cold-on', 'cold-off'):
                g = groups.get(preferred)
                if isinstance(g, Mapping) and g:
                    cache, timing = preferred.split('-', 1)
                    matching_runs = [
                        r for r in runs
                        if r.get('cache_state') == cache and r.get('timing') == timing
                    ]
                    return g, (matching_runs or runs), f'timing_study:{preferred}'
        return {}, runs, 'timing_study'
    if bench:
        stats = bench.get('stats') if isinstance(bench.get('stats'), Mapping) else {}
        runs = [r for r in (bench.get('runs') or []) if isinstance(r, Mapping)]
        return stats, runs, 'bench'
    return {}, [], 'none'


def _metric_from_stats_or_runs(
    stats: Mapping[str, Any],
    runs: Sequence[Mapping[str, Any]],
    key: str,
    *,
    agg: str = 'median',
) -> Optional[float]:
    if stats:
        val = _stat_max(stats, key) if agg == 'max' else _stat_median(stats, key)
        if val is not None:
            return val
    vals = [_num(r.get(key)) for r in runs]
    nums = [v for v in vals if v is not None]
    if not nums:
        return None
    if agg == 'max':
        return max(nums)
    nums.sort()
    mid = len(nums) // 2
    if len(nums) % 2 == 1:
        return nums[mid]
    return 0.5 * (nums[mid - 1] + nums[mid])


def _first_non_null_field(runs: Sequence[Mapping[str, Any]], key: str) -> Any:
    for r in runs:
        if r.get(key) is not None:
            return r.get(key)
    return None


def _sum_phase_seconds(phases: Any, name: str) -> Optional[float]:
    if not isinstance(phases, Mapping):
        return None
    recs = phases.get(name)
    if not isinstance(recs, list) or not recs:
        return None
    total = 0.0
    found = False
    for r in recs:
        if isinstance(r, Mapping):
            sec = _num(r.get('seconds'))
            if sec is not None:
                total += sec
                found = True
    return total if found else None


def _max_phase_rss(phases: Any, name: str) -> Optional[int]:
    if not isinstance(phases, Mapping):
        return None
    recs = phases.get(name)
    if not isinstance(recs, list) or not recs:
        return None
    peaks = [
        _int(r.get('peak_rss_bytes'))
        for r in recs
        if isinstance(r, Mapping)
    ]
    valid = [p for p in peaks if p is not None and p > 0]
    return max(valid) if valid else None


def _extract_filtering_source(
    filtering: Optional[Mapping[str, Any]],
    comparison: Optional[Mapping[str, Any]],
) -> Optional[Mapping[str, Any]]:
    if filtering:
        return filtering
    if comparison and isinstance(comparison.get('msieve'), Mapping):
        return comparison['msieve']
    return None


def _load_budget_profile(
    budget: Optional[Mapping[str, Any]],
    profile_name: Optional[str],
) -> tuple[str, dict[str, Any], dict[str, float]]:
    gates = dict(DEFAULT_GATES)
    if not budget:
        name = profile_name or DEFAULT_BUDGET_PROFILE
        return name, dict(DEFAULT_PROFILE_BUDGETS), gates
    if isinstance(budget.get('stage_share_gates'), Mapping):
        for k, v in budget['stage_share_gates'].items():
            nv = _num(v)
            if nv is not None:
                gates[k] = nv
    profiles = budget.get('profiles')
    if isinstance(profiles, Mapping) and profiles:
        chosen = profile_name or (
            DEFAULT_BUDGET_PROFILE if DEFAULT_BUDGET_PROFILE in profiles else next(iter(profiles))
        )
        if chosen not in profiles:
            raise ValueError(
                f'unknown budget profile {chosen!r}; available: {sorted(profiles.keys())}'
            )
        merged = dict(DEFAULT_PROFILE_BUDGETS)
        merged.update(profiles[chosen])
        return chosen, merged, gates
    merged = dict(DEFAULT_PROFILE_BUDGETS)
    merged.update(budget)
    return profile_name or DEFAULT_BUDGET_PROFILE, merged, gates


def _evaluate_measurement_overhead(
    timing_study: Optional[Mapping[str, Any]],
    bench: Optional[Mapping[str, Any]],
    threshold_pct: float,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        'threshold_pct': threshold_pct,
        'status': 'not_measured',
        'cold': None,
        'warm': None,
        'nvrtc_cold_compile_seconds': None,
        'nvrtc_warm_compile_seconds': None,
        'identical_relations_and_certificates': None,
        'complete_timing_samples': None,
        'max_observed_overhead_pct': None,
    }
    if timing_study:
        overhead = timing_study.get('overhead')
        observed_pcts: list[float] = []
        if isinstance(overhead, Mapping):
            for cache in ('cold', 'warm'):
                cell = overhead.get(cache)
                if isinstance(cell, Mapping):
                    proc_frac = _num(cell.get('process_wall_seconds'))
                    wall_frac = _num(cell.get('wall_seconds'))
                    proc_pct = (proc_frac * 100.0) if proc_frac is not None else None
                    wall_pct = (wall_frac * 100.0) if wall_frac is not None else None
                    out[cache] = {
                        'process_wall_fraction': proc_frac,
                        'process_wall_pct': proc_pct,
                        'wall_fraction': wall_frac,
                        'wall_pct': wall_pct,
                    }
                    for p in (proc_pct, wall_pct):
                        if p is not None:
                            observed_pcts.append(p)
        groups = timing_study.get('groups')
        if isinstance(groups, Mapping):
            for cache, key in (('cold', 'nvrtc_cold_compile_seconds'), ('warm', 'nvrtc_warm_compile_seconds')):
                for mode in ('off', 'on'):
                    g = groups.get(f'{cache}-{mode}')
                    if isinstance(g, Mapping):
                        val = _stat_median(g, 'nvrtc_compile_seconds')
                        if val is not None:
                            out[key] = val
                            break
        ident = timing_study.get('identical_relations_and_certificates')
        comp = timing_study.get('complete_timing_samples')
        out['identical_relations_and_certificates'] = ident
        out['complete_timing_samples'] = comp
        if observed_pcts:
            max_pct = max(observed_pcts)
            out['max_observed_overhead_pct'] = max_pct
            passed = (
                max_pct <= threshold_pct
                and (ident is not False)
                and (comp is not False)
            )
            out['status'] = 'pass' if passed else 'fail'
    elif bench:
        stats = bench.get('stats') if isinstance(bench.get('stats'), Mapping) else {}
        runs = [r for r in (bench.get('runs') or []) if isinstance(r, Mapping)]
        compile_sec = _metric_from_stats_or_runs(stats, runs, 'nvrtc_compile_seconds')
        cache_state = (bench.get('manifest') or {}).get('cache_state')
        if compile_sec is not None:
            if cache_state == 'cold':
                out['nvrtc_cold_compile_seconds'] = compile_sec
            elif cache_state == 'warm':
                out['nvrtc_warm_compile_seconds'] = compile_sec
    return out


def _evaluate_checkpoint_overhead(
    checkpoint_overhead: Optional[Mapping[str, Any]],
    threshold_pct: float,
    max_lost_work_budget: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        'threshold_pct': threshold_pct,
        'max_lost_work_units_budget': max_lost_work_budget,
        'uninterrupted_wall_seconds': None,
        'interrupted_resumed_wall_seconds': None,
        'resume_wall_delta_seconds': None,
        'checkpoint_write_seconds': None,
        'checkpoint_bytes_written': None,
        'checkpoint_overhead_pct': None,
        'lost_work_units': None,
        'peak_disk_bytes': None,
        'status': 'not_measured',
    }
    if not checkpoint_overhead:
        return out
    unint = _num(checkpoint_overhead.get('uninterrupted_wall_seconds'))
    resumed = _num(checkpoint_overhead.get('interrupted_resumed_wall_seconds'))
    delta = _num(checkpoint_overhead.get('resume_wall_delta_seconds'))
    if delta is None and unint is not None and resumed is not None:
        delta = resumed - unint
    write_sec = _num(checkpoint_overhead.get('checkpoint_write_seconds'))
    written_b = _int(checkpoint_overhead.get('checkpoint_bytes_written'))
    ovh_pct = _num(checkpoint_overhead.get('checkpoint_overhead_pct'))
    if ovh_pct is None and write_sec is not None and unint is not None and unint > 0.0:
        ovh_pct = 100.0 * write_sec / unint
    lost = _int(checkpoint_overhead.get('lost_work_units'))
    if lost is None:
        lost = _int(checkpoint_overhead.get('max_lost_work_tiles'))
    peak_disk = _int(checkpoint_overhead.get('peak_disk_bytes'))

    out.update({
        'uninterrupted_wall_seconds': unint,
        'interrupted_resumed_wall_seconds': resumed,
        'resume_wall_delta_seconds': delta,
        'checkpoint_write_seconds': write_sec,
        'checkpoint_bytes_written': written_b,
        'checkpoint_overhead_pct': ovh_pct,
        'lost_work_units': lost,
        'peak_disk_bytes': peak_disk,
    })
    if ovh_pct is not None or lost is not None:
        ovh_ok = (ovh_pct is None) or (ovh_pct <= threshold_pct)
        lost_ok = (lost is None) or (lost <= max_lost_work_budget)
        out['status'] = 'pass' if (ovh_ok and lost_ok) else 'fail'
    return out


def _extract_wddm_dispatch_metrics(
    wddm_report: Optional[Mapping[str, Any]],
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    worst_p99: Optional[float] = None
    worst_max: Optional[float] = None
    source = None
    if wddm_report and isinstance(wddm_report.get('groups'), Mapping):
        for grp in wddm_report['groups'].values():
            if not isinstance(grp, Mapping):
                continue
            kernels = grp.get('kernels')
            if not isinstance(kernels, Mapping):
                continue
            for k in kernels.values():
                if not isinstance(k, Mapping):
                    continue
                p99 = _num(k.get('worst_run_p99_upper_ms'))
                mx = _num(k.get('max_ms'))
                if p99 is not None:
                    worst_p99 = p99 if worst_p99 is None else max(worst_p99, p99)
                if mx is not None:
                    worst_max = mx if worst_max is None else max(worst_max, mx)
        if worst_p99 is not None or worst_max is not None:
            source = 'wddm_report'
    if source is None:
        for r in runs:
            for k in (r.get('kernel_times') or []):
                if not isinstance(k, Mapping):
                    continue
                p99 = _num(k.get('p99_upper_ms'))
                mx = _num(k.get('max_ms'))
                if p99 is not None:
                    worst_p99 = p99 if worst_p99 is None else max(worst_p99, p99)
                if mx is not None:
                    worst_max = mx if worst_max is None else max(worst_max, mx)
        if worst_p99 is not None or worst_max is not None:
            source = 'kernel_times'
    return {
        'source': source,
        'worst_p99_upper_ms': worst_p99,
        'worst_max_ms': worst_max,
    }


def build_e2e_report(
    *,
    budget: Optional[Mapping[str, Any]] = None,
    profile: Optional[str] = None,
    polyselect: Optional[Mapping[str, Any]] = None,
    timing_study: Optional[Mapping[str, Any]] = None,
    bench: Optional[Mapping[str, Any]] = None,
    filtering: Optional[Mapping[str, Any]] = None,
    comparison: Optional[Mapping[str, Any]] = None,
    checkpoint_overhead: Optional[Mapping[str, Any]] = None,
    wddm_report: Optional[Mapping[str, Any]] = None,
    gpu_idle_pct: Optional[float] = None,
    total_active_wall_seconds: Optional[float] = None,
) -> dict[str, Any]:
    """Build the unified non-overlapping E2E baseline and automated gate verdict report."""
    profile_name, profile_budgets, gate_thresholds = _load_budget_profile(budget, profile)
    stats, runs, coll_source = _select_bench_stats_and_runs(timing_study, bench)
    filt = _extract_filtering_source(filtering, comparison)

    # --- 1. Non-overlapping Top-Level Sequential Stages ---
    top_stages: dict[str, Optional[float]] = {name: None for name in TOP_LEVEL_STAGES}

    if polyselect:
        top_stages['polyselect'] = _num(polyselect.get('wall_seconds'))

    # Factor-base setup time (prefer filtering when present for full E2E, else bench/study).
    fb_sec: Optional[float] = None
    if filt:
        pt = filt.get('phase_timings') if isinstance(filt.get('phase_timings'), Mapping) else {}
        fb_sec = _num(filt.get('fb_setup_seconds'))
        if fb_sec is None:
            fb_sec = _num(pt.get('fb_setup_seconds'))
    if fb_sec is None:
        fb_sec = _metric_from_stats_or_runs(stats, runs, 'fb_setup_seconds')
    if fb_sec is None:
        fb_sec = _metric_from_stats_or_runs(stats, runs, 'fb_seconds')
    top_stages['fb'] = fb_sec

    # Collection active time (strictly excluding fb_setup_seconds so no overlap occurs).
    coll_active: Optional[float] = None
    if filt:
        pt = filt.get('phase_timings') if isinstance(filt.get('phase_timings'), Mapping) else {}
        coll_active = _num(filt.get('collection_sieve_seconds'))
        if coll_active is None:
            coll_active = _num(pt.get('collection_sieve_seconds'))
        if coll_active is None:
            raw_coll = _num(filt.get('collection_seconds'))
            if raw_coll is not None and raw_coll > 0.0:
                coll_active = max(0.0, raw_coll - (fb_sec or 0.0))
    if coll_active is None:
        # Native `wall_seconds` starts AFTER factorbase() completes -> already non-overlapping with `fb`.
        coll_active = _metric_from_stats_or_runs(stats, runs, 'wall_seconds')
    top_stages['collection_active'] = coll_active

    # Postprocessing sequential stages (import, dedup, filter, la, sqrt).
    if filt:
        pt = filt.get('phase_timings') if isinstance(filt.get('phase_timings'), Mapping) else {}
        scan_sec = _num(filt.get('shard_scan_seconds'))
        if scan_sec is None:
            scan_sec = _num(pt.get('shard_scan_seconds'))
        imp_sec = _num(filt.get('import_seconds'))
        if imp_sec is None:
            imp_sec = _num(pt.get('import_seconds'))
        if scan_sec is not None or imp_sec is not None:
            top_stages['import'] = (scan_sec or 0.0) + (imp_sec or 0.0)

        dedup_sec = _num(filt.get('dedup_seconds'))
        if dedup_sec is None:
            dedup_sec = _num(pt.get('dedup_seconds'))
        top_stages['dedup'] = dedup_sec

        phases = filt.get('phases')
        for stage_name in ('filter', 'la', 'sqrt'):
            val = _sum_phase_seconds(phases, stage_name)
            if val is None:
                val = _num(pt.get(f'{stage_name}_seconds'))
            top_stages[stage_name] = val

    present_stage_vals = [v for v in top_stages.values() if v is not None]
    e2e_stage_sum = sum(present_stage_vals)
    if total_active_wall_seconds is None:
        effective_total_wall = e2e_stage_sum
        unaccounted_seconds = 0.0
        overlap_free = True
    else:
        effective_total_wall = float(total_active_wall_seconds)
        unaccounted_seconds = effective_total_wall - e2e_stage_sum
        # Allow tiny floating-point rounding tolerance (1e-6s); negative beyond epsilon flags overlap.
        overlap_free = unaccounted_seconds >= -1e-6

    e2e_stage_shares: dict[str, Optional[float]] = {
        name: ((val / e2e_stage_sum) if (val is not None and e2e_stage_sum > 0.0) else None)
        for name, val in top_stages.items()
    }

    # --- 2. Overlapping Intra-Collection Views (NEVER added into E2E wall time) ---
    gpu_stage_ms: dict[str, Optional[float]] = {}
    gpu_stage_shares: dict[str, Optional[float]] = {}
    for gstage in GPU_KERNEL_STAGES:
        gpu_stage_ms[gstage] = _metric_from_stats_or_runs(stats, runs, f'gpu_stage_{gstage}_ms')
        gpu_stage_shares[gstage] = _metric_from_stats_or_runs(
            stats, runs, f'gpu_stage_{gstage}_work_share'
        )
    gpu_estimated_sum_ms = _metric_from_stats_or_runs(stats, runs, 'gpu_estimated_sum_ms')

    async_host_views: dict[str, Optional[float]] = {
        k: _metric_from_stats_or_runs(stats, runs, k) for k in ASYNC_HOST_METRICS
    }
    async_host_views['async_writer_seconds'] = _metric_from_stats_or_runs(
        stats, runs, 'async_writer_seconds'
    )
    async_host_views['backend_seconds'] = _metric_from_stats_or_runs(
        stats, runs, 'backend_seconds'
    )

    overlapping_intra_collection = {
        'overlaps_with_wall': True,
        'added_to_e2e_wall': False,
        'note': (
            'Concurrent CUDA stream kernel times and async host thread times overlap '
            'with collection_active and are strictly excluded from e2e_stage_sum_seconds.'
        ),
        'gpu_estimated_sum_ms': gpu_estimated_sum_ms,
        'gpu_kernel_stage_ms': gpu_stage_ms,
        'gpu_kernel_work_shares': gpu_stage_shares,
        'async_host_threads': async_host_views,
    }

    # --- 3. Measurement Overhead & Checkpoint Overhead ---
    meas_overhead = _evaluate_measurement_overhead(
        timing_study,
        bench,
        threshold_pct=float(profile_budgets['measurement_overhead_max_pct']),
    )
    ckpt_overhead = _evaluate_checkpoint_overhead(
        checkpoint_overhead,
        threshold_pct=float(profile_budgets['checkpoint_overhead_max_pct']),
        max_lost_work_budget=int(profile_budgets['max_lost_work_units']),
    )

    # --- 4. Complete Resource Summary ---
    vram_requested_peak = _int(_metric_from_stats_or_runs(stats, runs, 'gpu_memory_requested_peak', agg='max'))
    vram_live_bucket_peak = _int(_metric_from_stats_or_runs(stats, runs, 'gpu_memory_live_bucket_peak', agg='max'))
    vram_reserved_peak = _int(_metric_from_stats_or_runs(stats, runs, 'gpu_memory_reserved_peak', agg='max'))
    h2d_bytes = _int(_metric_from_stats_or_runs(stats, runs, 'gpu_memory_h2d_bytes', agg='max'))
    d2h_bytes = _int(_metric_from_stats_or_runs(stats, runs, 'gpu_memory_d2h_bytes', agg='max'))

    proc_vram_peak = _int(_metric_from_stats_or_runs(stats, runs, 'process_vram_peak_bytes', agg='max'))
    proc_vram_samples = _int(_metric_from_stats_or_runs(stats, runs, 'process_vram_samples', agg='max'))
    proc_vram_method = _first_non_null_field(runs, 'process_vram_method')
    proc_vram_is_upper = _first_non_null_field(runs, 'process_vram_is_lifetime_upper_bound')
    if proc_vram_peak is None and bench:
        b_stats = bench.get('stats') if isinstance(bench.get('stats'), Mapping) else {}
        b_runs = [r for r in (bench.get('runs') or []) if isinstance(r, Mapping)]
        proc_vram_peak = _int(_metric_from_stats_or_runs(b_stats, b_runs, 'process_vram_peak_bytes', agg='max'))
        if proc_vram_peak is not None:
            proc_vram_samples = _int(_metric_from_stats_or_runs(b_stats, b_runs, 'process_vram_samples', agg='max'))
            proc_vram_method = _first_non_null_field(b_runs, 'process_vram_method')
            proc_vram_is_upper = _first_non_null_field(b_runs, 'process_vram_is_lifetime_upper_bound')
    if proc_vram_peak is None and wddm_report:
        sampled_map = wddm_report.get('sampled_process_dedicated_usage_bytes')
        if isinstance(sampled_map, Mapping):
            maxes = [
                _int(v.get('max'))
                for v in sampled_map.values()
                if isinstance(v, Mapping)
            ]
            valid_maxes = [m for m in maxes if m is not None]
            if valid_maxes:
                proc_vram_peak = max(valid_maxes)
                proc_vram_method = 'pdh_sampled'
                proc_vram_is_upper = False

    # Per-stage Host RSS
    filt_rss = (filt.get('stage_rss_bytes') if (filt and isinstance(filt.get('stage_rss_bytes'), Mapping)) else {})
    import_rss_entry = filt_rss.get('import')
    import_rss_peak = (
        _int(import_rss_entry.get('peak_bytes'))
        if isinstance(import_rss_entry, Mapping)
        else _int(import_rss_entry)
    )
    fb_rss_peak = _int(_metric_from_stats_or_runs(stats, runs, 'stage_rss_fb_peak_bytes', agg='max'))
    if fb_rss_peak is None:
        fb_rss_peak = _int(filt_rss.get('fb'))
    coll_rss_candidates = [
        _int(_metric_from_stats_or_runs(stats, runs, 'stage_rss_collection_peak_bytes', agg='max')),
        _int(_metric_from_stats_or_runs(stats, runs, 'peak_rss_bytes', agg='max')),
        _int(filt_rss.get('collection')),
        _int(filt.get('collection_peak_rss_bytes')) if filt else None,
    ]
    coll_rss_valid = [v for v in coll_rss_candidates if v is not None and v > 0]

    phases_map = filt.get('phases') if filt else None
    host_rss_bytes: dict[str, Optional[int]] = {
        'polyselect': _int(polyselect.get('peak_rss_bytes')) if polyselect else None,
        'fb': fb_rss_peak,
        'collection': max(coll_rss_valid) if coll_rss_valid else None,
        'import': import_rss_peak,
        'dedup': _int(filt_rss.get('dedup')) or (_int(filt.get('controller_peak_rss_bytes')) if filt else None),
        'filter': _int(filt_rss.get('filter')) or _max_phase_rss(phases_map, 'filter'),
        'la': _int(filt_rss.get('la')) or _max_phase_rss(phases_map, 'la'),
        'sqrt': _int(filt_rss.get('sqrt')) or _max_phase_rss(phases_map, 'sqrt'),
    }
    rss_non_null = [v for v in host_rss_bytes.values() if v is not None and v > 0]
    overall_peak_rss = max(rss_non_null) if rss_non_null else None

    # Per-stage Disk
    filt_disk = (filt.get('stage_disk_bytes') if (filt and isinstance(filt.get('stage_disk_bytes'), Mapping)) else {})
    poly_disk = _int(polyselect.get('disk_bytes')) if polyselect else None
    rel_disk = _int(filt_disk.get('relation_dir_bytes'))
    if rel_disk is None:
        rel_disk = _int(_metric_from_stats_or_runs(stats, runs, 'shard_bytes', agg='max'))
    imp_disk = _int(filt_disk.get('imports_dir_bytes'))
    imp_sql_disk = _int(filt_disk.get('imports_sqlite_bytes'))
    msieve_disk = _int(filt_disk.get('msieve_dir_bytes'))
    work_disk = _int(filt_disk.get('work_dir_bytes'))

    disk_peak_candidates = [
        _int(filt_disk.get('peak_disk_bytes')),
        ckpt_overhead.get('peak_disk_bytes'),
    ]
    observed_sum_disk = sum(v for v in (poly_disk, rel_disk, work_disk) if v is not None)
    if observed_sum_disk > 0:
        disk_peak_candidates.append(observed_sum_disk)
    disk_peak_valid = [v for v in disk_peak_candidates if isinstance(v, int) and v > 0]
    peak_disk_bytes = max(disk_peak_valid) if disk_peak_valid else None

    staged_queues = {
        'mode': _first_non_null_field(runs, 'staged_dataflow_mode'),
        'gpu_q_p95_ms': _metric_from_stats_or_runs(stats, runs, 'staged_dataflow_gpu_q_p95_ms', agg='max'),
        'verify_q_p95_ms': _metric_from_stats_or_runs(stats, runs, 'staged_dataflow_verify_q_p95_ms', agg='max'),
        'store_q_p95_ms': _metric_from_stats_or_runs(stats, runs, 'staged_dataflow_store_q_p95_ms', agg='max'),
        'blocked_pushes': _int(_metric_from_stats_or_runs(stats, runs, 'staged_dataflow_blocked_pushes', agg='max')),
    }

    resources = {
        'vram_requested_peak_bytes': vram_requested_peak,
        'vram_live_bucket_peak_bytes': vram_live_bucket_peak,
        'vram_reserved_peak_bytes': vram_reserved_peak,
        'process_vram_peak_bytes': proc_vram_peak,
        'process_vram_samples': proc_vram_samples,
        'process_vram_method': proc_vram_method,
        'process_vram_is_lifetime_upper_bound': (
            bool(proc_vram_is_upper) if proc_vram_is_upper is not None else False
        ),
        'h2d_bytes': h2d_bytes,
        'd2h_bytes': d2h_bytes,
        'host_rss_bytes': host_rss_bytes,
        'overall_host_rss_peak_bytes': overall_peak_rss,
        'disk_bytes': {
            'polyselect': poly_disk,
            'relation_dir_bytes': rel_disk,
            'imports_dir_bytes': imp_disk,
            'imports_sqlite_bytes': imp_sql_disk,
            'msieve_dir_bytes': msieve_disk,
            'work_dir_bytes': work_disk,
            'peak_disk_bytes': peak_disk_bytes,
        },
        'peak_disk_bytes': peak_disk_bytes,
        'queue_wait_seconds': async_host_views['queue_wait_seconds'],
        'staged_dataflow_queues': staged_queues,
        'checkpoint_overhead_pct': ckpt_overhead['checkpoint_overhead_pct'],
    }

    # --- 5. Automated Gate Verdicts ---
    # 5a. Issue #25: GPU idle wait share >= 10%
    i25_thresh = float(gate_thresholds['issue_25_gpu_idle_pct'])
    obs_gpu_idle_pct = _num(gpu_idle_pct)
    if obs_gpu_idle_pct is None:
        obs_gpu_idle_pct = _metric_from_stats_or_runs(stats, runs, 'gpu_idle_pct')
    if obs_gpu_idle_pct is None:
        gate_25 = {
            'status': 'insufficient_data',
            'threshold_pct': i25_thresh,
            'observed_gpu_idle_pct': None,
            'reason': 'No GPU timeline idle share provided (use Nsight / --gpu-idle-pct).',
        }
    elif obs_gpu_idle_pct >= i25_thresh:
        gate_25 = {
            'status': 'triggered',
            'threshold_pct': i25_thresh,
            'observed_gpu_idle_pct': obs_gpu_idle_pct,
            'reason': f'Observed GPU idle share {obs_gpu_idle_pct:.2f}% >= {i25_thresh:.1f}% threshold.',
        }
    else:
        gate_25 = {
            'status': 'deferred',
            'threshold_pct': i25_thresh,
            'observed_gpu_idle_pct': obs_gpu_idle_pct,
            'reason': f'Observed GPU idle share {obs_gpu_idle_pct:.2f}% < {i25_thresh:.1f}% threshold.',
        }

    # 5b. Issue #34: Single-GPU GF(2) LA gate (ARCH-11)
    i34_thresh_pct = float(gate_thresholds['issue_34_la_e2e_pct'])
    i34_thresh_frac = i34_thresh_pct / 100.0
    la_share = e2e_stage_shares['la']
    la_pct = (la_share * 100.0) if la_share is not None else None

    product_verified: Optional[bool] = None
    if comparison and isinstance(comparison.get('msieve'), Mapping):
        pv = comparison['msieve'].get('product_verified')
        if isinstance(pv, bool):
            product_verified = pv
    if product_verified is None and filt and isinstance(filt.get('product_verified'), bool):
        product_verified = filt['product_verified']

    syndrome_zero: Optional[bool] = None
    if comparison and isinstance(comparison.get('same_matrix'), Mapping):
        mdeps = comparison['same_matrix'].get('msieve_dependencies')
        if isinstance(mdeps, Mapping) and isinstance(mdeps.get('syndrome_zero'), bool):
            syndrome_zero = mdeps['syndrome_zero']
    if syndrome_zero is None and filt and isinstance(filt.get('syndrome_zero'), bool):
        syndrome_zero = filt['syndrome_zero']

    msieve_correctness_known = (product_verified is not None) or (syndrome_zero is not None)
    if syndrome_zero is not None and product_verified is not None:
        msieve_correctness_ok: Optional[bool] = bool(syndrome_zero and product_verified)
    elif syndrome_zero is not None:
        msieve_correctness_ok = bool(syndrome_zero)
    elif product_verified is not None:
        msieve_correctness_ok = bool(product_verified)
    else:
        msieve_correctness_ok = None

    host_ram_budget = _int(profile_budgets.get('host_ram_budget_bytes'))
    la_rss_bytes = host_rss_bytes['la']
    la_ram_headroom_bytes = (
        (host_ram_budget - la_rss_bytes)
        if (host_ram_budget is not None and la_rss_bytes is not None)
        else None
    )
    la_ram_exceeds_budget = (la_ram_headroom_bytes is not None and la_ram_headroom_bytes < 0)

    wddm_dispatch = _extract_wddm_dispatch_metrics(wddm_report, runs)
    wddm_p99_budget = float(profile_budgets['wddm_dispatch_p99_ms'])
    wddm_max_budget = float(profile_budgets['wddm_dispatch_max_ms'])
    wddm_spmv_chunking_check = {
        'spmv_chunking_required_under_wddm': True,
        'wddm_dispatch_p99_budget_ms': wddm_p99_budget,
        'wddm_dispatch_max_budget_ms': wddm_max_budget,
        'observed_p99_upper_ms': wddm_dispatch['worst_p99_upper_ms'],
        'observed_max_ms': wddm_dispatch['worst_max_ms'],
        'observed_dispatch_within_budget': (
            (wddm_dispatch['worst_p99_upper_ms'] is None or wddm_dispatch['worst_p99_upper_ms'] <= wddm_p99_budget)
            and (wddm_dispatch['worst_max_ms'] is None or wddm_dispatch['worst_max_ms'] <= wddm_max_budget)
        ) if wddm_dispatch['source'] is not None else None,
        'note': (
            'Any future GPU GF(2) SpMV kernel must chunk row-blocks so every dispatch stays '
            f'within WDDM #46 bounds (p99 <= {wddm_p99_budget:g} ms, max <= {wddm_max_budget:g} ms).'
        ),
    }

    i34_reasons: list[str] = []
    if la_share is None and not msieve_correctness_known:
        i34_verdict = 'insufficient_data'
        i34_reasons.append('missing_la_timing_and_correctness_inputs')
    else:
        adopt_needed = False
        if la_share is not None and la_share >= i34_thresh_frac:
            adopt_needed = True
            i34_reasons.append(f'la_e2e_share_ge_{i34_thresh_pct:g}pct')
        if msieve_correctness_ok is False:
            adopt_needed = True
            if syndrome_zero is False:
                i34_reasons.append('msieve_syndrome_nonzero')
            if product_verified is False:
                i34_reasons.append('msieve_product_not_verified')
        if la_ram_exceeds_budget:
            adopt_needed = True
            i34_reasons.append('la_host_rss_exceeds_budget')
        if adopt_needed:
            i34_verdict = 'adopt_gpu_la_needed'
        else:
            i34_verdict = 'defer_cpu_sufficient'
            if la_share is not None:
                i34_reasons.append(f'la_e2e_share_below_{i34_thresh_pct:g}pct')
            if msieve_correctness_ok is True:
                i34_reasons.append('msieve_correctness_verified')
            if not la_ram_exceeds_budget:
                i34_reasons.append('la_host_ram_within_budget')

    gate_34 = {
        'verdict': i34_verdict,
        'threshold_pct': i34_thresh_pct,
        'la_e2e_share': la_share,
        'la_e2e_pct': la_pct,
        'syndrome_zero': syndrome_zero,
        'product_verified': product_verified,
        'msieve_correctness_ok': msieve_correctness_ok,
        'la_host_rss_bytes': la_rss_bytes,
        'host_ram_budget_bytes': host_ram_budget,
        'la_ram_headroom_bytes': la_ram_headroom_bytes,
        'wddm_spmv_chunking': wddm_spmv_chunking_check,
        'reasons': i34_reasons,
    }

    # 5c. Issue #36: VRAM peak vs M1/M2 budget
    vram_budget = _int(profile_budgets.get('vram_reserved_budget_bytes'))
    vram_observed_for_gate = vram_reserved_peak if vram_reserved_peak is not None else proc_vram_peak
    if vram_observed_for_gate is None or vram_budget is None:
        gate_36 = {
            'status': 'insufficient_data',
            'vram_reserved_peak_bytes': vram_reserved_peak,
            'process_vram_peak_bytes': proc_vram_peak,
            'vram_budget_bytes': vram_budget,
            'utilization_pct': None,
        }
    else:
        util_pct = (100.0 * vram_observed_for_gate / vram_budget) if vram_budget > 0 else None
        gate_36 = {
            'status': 'exceeded_ooc_required' if vram_observed_for_gate > vram_budget else 'within_budget',
            'vram_reserved_peak_bytes': vram_reserved_peak,
            'process_vram_peak_bytes': proc_vram_peak,
            'vram_budget_bytes': vram_budget,
            'utilization_pct': util_pct,
        }

    # 5d. Issue #37: Multi-GPU Gate A (>70% collection share) & Gate B (LA capacity)
    i37_thresh_pct = float(gate_thresholds['issue_37_collection_e2e_pct'])
    i37_thresh_frac = i37_thresh_pct / 100.0
    coll_share = e2e_stage_shares['collection_active']
    fb_share = e2e_stage_shares['fb']
    coll_plus_fb_share = (
        ((coll_share or 0.0) + (fb_share or 0.0))
        if (coll_share is not None or fb_share is not None)
        else None
    )
    if coll_share is None:
        gate_37_a_status = 'insufficient_data'
    elif coll_share > i37_thresh_frac:
        gate_37_a_status = 'triggered'
    else:
        gate_37_a_status = 'deferred'

    gate_37_b_triggered = (
        i34_verdict == 'adopt_gpu_la_needed'
        and (gate_36['status'] == 'exceeded_ooc_required' or la_ram_exceeds_budget)
    )
    gate_37 = {
        'gate_a_collection': {
            'status': gate_37_a_status,
            'threshold_pct': i37_thresh_pct,
            'collection_e2e_share': coll_share,
            'collection_e2e_pct': (coll_share * 100.0) if coll_share is not None else None,
            'collection_plus_fb_share': coll_plus_fb_share,
        },
        'gate_b_la_capacity': {
            'status': 'evaluate_single_node_alternatives_first' if gate_37_b_triggered else 'not_triggered',
            'multi_gpu_allowed': False,
        },
    }

    # --- 6. M1 / M2 Budget Compliance Check ---
    budget_checks: dict[str, dict[str, Any]] = {}

    def _check_le(name: str, observed: Optional[float], limit: Optional[float], unit: str) -> None:
        if observed is None or limit is None:
            budget_checks[name] = {
                'status': 'not_measured',
                'observed': observed,
                'limit': limit,
                'unit': unit,
            }
        else:
            budget_checks[name] = {
                'status': 'pass' if observed <= limit else 'fail',
                'observed': observed,
                'limit': limit,
                'unit': unit,
            }

    _check_le('vram_reserved_bytes', vram_reserved_peak, vram_budget, 'bytes')
    _check_le('host_ram_peak_bytes', overall_peak_rss, host_ram_budget, 'bytes')
    _check_le('disk_peak_bytes', peak_disk_bytes, _int(profile_budgets.get('disk_budget_bytes')), 'bytes')
    _check_le(
        'measurement_overhead_pct',
        meas_overhead['max_observed_overhead_pct'],
        _num(profile_budgets.get('measurement_overhead_max_pct')),
        'pct',
    )
    _check_le(
        'checkpoint_overhead_pct',
        ckpt_overhead['checkpoint_overhead_pct'],
        _num(profile_budgets.get('checkpoint_overhead_max_pct')),
        'pct',
    )
    _check_le(
        'lost_work_units',
        ckpt_overhead['lost_work_units'],
        _int(profile_budgets.get('max_lost_work_units')),
        'units',
    )
    _check_le('wddm_dispatch_p99_ms', wddm_dispatch['worst_p99_upper_ms'], wddm_p99_budget, 'ms')
    _check_le('wddm_dispatch_max_ms', wddm_dispatch['worst_max_ms'], wddm_max_budget, 'ms')

    failed_checks = [k for k, v in budget_checks.items() if v['status'] == 'fail']
    measured_checks = [k for k, v in budget_checks.items() if v['status'] != 'not_measured']
    budget_compliance = {
        'profile': profile_name,
        'verified_on_hardware': bool(profile_budgets.get('verified_on_hardware', False)),
        'basis': profile_budgets.get('basis'),
        'partial_benchmark_only': bool(profile_budgets.get('partial_benchmark_only', False)),
        'compliant': (len(failed_checks) == 0 and len(measured_checks) > 0),
        'all_checked_passed': (len(failed_checks) == 0),
        'measured_count': len(measured_checks),
        'failed_checks': failed_checks,
        'checks': budget_checks,
    }

    return {
        'schema_version': SCHEMA_VERSION,
        'generated_utc': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'budget_profile': profile_name,
        'collection_metrics_source': coll_source,
        'top_level_wall_partition': {
            'stages_seconds': top_stages,
            'stage_shares': e2e_stage_shares,
            'e2e_stage_sum_seconds': e2e_stage_sum,
            'total_active_wall_seconds': effective_total_wall,
            'unaccounted_seconds': unaccounted_seconds,
            'overlap_free': overlap_free,
        },
        'overlapping_intra_collection': overlapping_intra_collection,
        'measurement_overhead': meas_overhead,
        'checkpoint_overhead': ckpt_overhead,
        'resources': resources,
        'gates': {
            'issue_25': gate_25,
            'issue_34': gate_34,
            'issue_36': gate_36,
            'issue_37': gate_37,
        },
        'budget_compliance': budget_compliance,
    }


def write_csv_report(report: Mapping[str, Any], path: Path) -> None:
    """Write flat CSV summary of non-overlapping stages, overlapping views, resources, and gates."""
    rows: list[dict[str, Any]] = []

    def add(section: str, metric: str, value: Any, unit: str, overlap_free: Any, notes: str = '') -> None:
        rows.append({
            'section': section,
            'metric': metric,
            'value': '' if value is None else value,
            'unit': unit,
            'overlap_free': overlap_free,
            'notes': notes,
        })

    part = report['top_level_wall_partition']
    for name in TOP_LEVEL_STAGES:
        add('top_level_wall', f'{name}_seconds', part['stages_seconds'].get(name), 'seconds', True)
        add('top_level_share', f'{name}_share', part['stage_shares'].get(name), 'fraction', True)
    add('top_level_wall', 'e2e_stage_sum_seconds', part['e2e_stage_sum_seconds'], 'seconds', part['overlap_free'])
    add('top_level_wall', 'total_active_wall_seconds', part['total_active_wall_seconds'], 'seconds', part['overlap_free'])
    add('top_level_wall', 'unaccounted_seconds', part['unaccounted_seconds'], 'seconds', part['overlap_free'])

    ov = report['overlapping_intra_collection']
    for name in GPU_KERNEL_STAGES:
        add('overlapping_gpu_kernel', f'gpu_stage_{name}_ms', ov['gpu_kernel_stage_ms'].get(name),
            'ms', False, 'Concurrent stream GPU work; NOT added to E2E wall')
        add('overlapping_gpu_kernel', f'gpu_stage_{name}_work_share', ov['gpu_kernel_work_shares'].get(name),
            'fraction', False, 'Share of GPU event sum; NOT E2E wall share')
    for k, v in ov['async_host_threads'].items():
        add('overlapping_async_host', k, v, 'seconds', False, 'Async host thread; overlaps with GPU')

    mo = report['measurement_overhead']
    add('measurement_overhead', 'status', mo['status'], 'status', True)
    add('measurement_overhead', 'max_observed_overhead_pct', mo['max_observed_overhead_pct'], 'pct', True)
    add('measurement_overhead', 'nvrtc_cold_compile_seconds', mo['nvrtc_cold_compile_seconds'], 'seconds', True)
    add('measurement_overhead', 'nvrtc_warm_compile_seconds', mo['nvrtc_warm_compile_seconds'], 'seconds', True)

    co = report['checkpoint_overhead']
    add('checkpoint_overhead', 'status', co['status'], 'status', True)
    add('checkpoint_overhead', 'checkpoint_overhead_pct', co['checkpoint_overhead_pct'], 'pct', True)
    add('checkpoint_overhead', 'checkpoint_write_seconds', co['checkpoint_write_seconds'], 'seconds', True)
    add('checkpoint_overhead', 'checkpoint_bytes_written', co['checkpoint_bytes_written'], 'bytes', True)
    add('checkpoint_overhead', 'resume_wall_delta_seconds', co['resume_wall_delta_seconds'], 'seconds', True)

    res = report['resources']
    for key in ('vram_requested_peak_bytes', 'vram_live_bucket_peak_bytes', 'vram_reserved_peak_bytes',
                'process_vram_peak_bytes', 'h2d_bytes', 'd2h_bytes',
                'overall_host_rss_peak_bytes', 'peak_disk_bytes'):
        note = ''
        if key == 'process_vram_peak_bytes':
            note = f"method={res.get('process_vram_method')} lifetime_upper_bound={res.get('process_vram_is_lifetime_upper_bound')}"
        add('resources', key, res.get(key), 'bytes', True, note)
    for stage_name, val in res['host_rss_bytes'].items():
        add('host_rss_by_stage', f'{stage_name}_rss_bytes', val, 'bytes', True)
    for disk_k, disk_v in res['disk_bytes'].items():
        add('disk_by_stage', disk_k, disk_v, 'bytes', True)

    gates = report['gates']
    add('gates', 'issue_25_status', gates['issue_25']['status'], 'status', True)
    add('gates', 'issue_34_verdict', gates['issue_34']['verdict'], 'verdict', True,
        ','.join(gates['issue_34']['reasons']))
    add('gates', 'issue_34_la_e2e_pct', gates['issue_34']['la_e2e_pct'], 'pct', True)
    add('gates', 'issue_36_status', gates['issue_36']['status'], 'status', True)
    add('gates', 'issue_37_gate_a_status', gates['issue_37']['gate_a_collection']['status'], 'status', True)
    add('gates', 'issue_37_gate_b_status', gates['issue_37']['gate_b_la_capacity']['status'], 'status', True)

    bc = report['budget_compliance']
    add('budget_compliance', 'profile', bc['profile'], 'name', True,
        f"verified_on_hardware={bc['verified_on_hardware']} basis={bc['basis']}")
    add('budget_compliance', 'compliant', bc['compliant'], 'bool', True,
        ','.join(bc['failed_checks']))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=('section', 'metric', 'value', 'unit', 'overlap_free', 'notes'))
        writer.writeheader()
        writer.writerows(rows)


def _load_optional_json(path: Optional[Path]) -> Optional[dict[str, Any]]:
    if path is None:
        return None
    return json.loads(path.read_text(encoding='utf-8'))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--budget', type=Path, help='Path to docs/budgets/m1-m2-budget.json')
    parser.add_argument('--profile', default=None, help='Budget profile name (default: M1_single_gpu_e2e_24gib)')
    parser.add_argument('--polyselect', type=Path, help='Path to polyselect selection.json')
    parser.add_argument('--timing-study', type=Path, help='Path to timing_study study.json')
    parser.add_argument('--bench', type=Path, help='Path to bench bench.json')
    parser.add_argument('--filtering', type=Path, help='Path to finish/msieve filtering.json')
    parser.add_argument('--comparison', type=Path, help='Path to postprocess_compare comparison.json')
    parser.add_argument('--checkpoint-overhead', type=Path, help='Path to checkpoint overhead JSON')
    parser.add_argument('--wddm-report', type=Path, help='Path to wddm_report report.json')
    parser.add_argument('--gpu-idle-pct', type=float, default=None, help='Observed GPU idle wait pct for #25 gate')
    parser.add_argument('--total-active-wall-seconds', type=float, default=None,
                        help='Optional authoritative total active wall time to verify against stage sum')
    parser.add_argument('--out-json', type=Path, help='Output path for e2e_baseline.json')
    parser.add_argument('--out-csv', type=Path, help='Output path for e2e_baseline.csv')
    args = parser.parse_args(argv)

    report = build_e2e_report(
        budget=_load_optional_json(args.budget),
        profile=args.profile,
        polyselect=_load_optional_json(args.polyselect),
        timing_study=_load_optional_json(args.timing_study),
        bench=_load_optional_json(args.bench),
        filtering=_load_optional_json(args.filtering),
        comparison=_load_optional_json(args.comparison),
        checkpoint_overhead=_load_optional_json(args.checkpoint_overhead),
        wddm_report=_load_optional_json(args.wddm_report),
        gpu_idle_pct=args.gpu_idle_pct,
        total_active_wall_seconds=args.total_active_wall_seconds,
    )

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    if args.out_csv is not None:
        write_csv_report(report, args.out_csv)
    if args.out_json is None and args.out_csv is None:
        print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
