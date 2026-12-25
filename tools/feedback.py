"""Structured filtering-to-collection feedback contract and controller (Issue #28).

Architecture & CADO-NFS Reuse Findings
--------------------------------------
We evaluated reusing CADO-NFS filtering (`purge`/`merge`/`replay`) as the
production feedback engine versus building native feedback around Msieve + the
exact SQLite relation store:

1. CADO-NFS requires Docker in this workspace (`tools/finish.py`), violating the
   Single-GPU First / Docker-free production requirement (#32).
2. CADO's `cado-nfs.py` couples collection to its own workunit database rather
   than our long-lived GPU collector, atomic tile shards, and exact SQLite
   dedup store (`imports.sqlite3` / `msieve.sqlite3`, #33, #38, #41).
3. Msieve `-nc1` runs natively without Docker, emits deterministic singleton,
   clique, purge-excess, target-excess, cycle, and requested-additional metrics,
   and integrates cleanly with exact `(a, b)` deduplication.

Conclusion: CADO-NFS filtering is retained strictly as an optional reference
backend for cross-validation. Production feedback runs natively on Msieve + the
exact relation store, while both backends emit the same versioned
`FilteringSnapshot` schema.

Safety Invariant
----------------
Verified relations are NEVER dropped based on approximate metrics
(`drop_relations_allowed = False` is enforced by both `FeedbackPolicy` and
`CollectionPlan`). Feedback adjusts only the next collection round size.
Legacy heuristic-dedup shards (`raw-v1` / `dedup=geometric`) are explicitly
tagged as `dedup_mode="heuristic_legacy"` so they are never conflated with
exact-dedup shards (`raw-v2` / `dedup=exact`).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Iterable


FEEDBACK_SCHEMA_VERSION = 1
DEDUP_MODE_EXACT = 'exact'
DEDUP_MODE_HEURISTIC_LEGACY = 'heuristic_legacy'
VALID_DEDUP_MODES = (DEDUP_MODE_EXACT, DEDUP_MODE_HEURISTIC_LEGACY)
VALID_POLICY_MODES = ('adaptive', 'legacy')

_TIMESTAMP_PREFIX_RE = re.compile(r'^\[[^\]\r\n]+\] ', re.M)
_SHARD_DEDUP_RE = re.compile(r'\bdedup=([A-Za-z0-9_.-]+)')
_SINGLETON_PAIR_RE = re.compile(
    r'begin with (\d+) relations and (\d+) unique ideals\s*\n'
    r'(?:[^\n]*\n)*?'
    r'reduce to (\d+) relations and (\d+) ideals in \d+ passes',
    re.I,
)
_REDUCE_IDEALS_RE = re.compile(
    r'reduce to (\d+) relations and (\d+) ideals in \d+ passes', re.I
)
_AFTER_SINGLETON_RE = re.compile(
    r'after singleton removal:\s*(\d+)\s+relations,\s*(\d+)\s+ideals', re.I
)
_AFTER_CLIQUE_RE = re.compile(
    r'after clique removal:\s*(\d+)\s+relations,\s*(\d+)\s+ideals', re.I
)
_CLIQUE_REMOVAL_RE = re.compile(
    r'removing (\d+) relations and (\d+) ideals in (\d+) cliques', re.I
)
_REMOVED_SINGLETONS_RE = re.compile(
    r'(?:removed\s+(\d+)\s+singletons|(\d+)\s+singletons\s+removed)', re.I
)
_REMOVED_CLIQUES_RE = re.compile(
    r'(?:removed\s+(\d+)\s+cliques|(\d+)\s+cliques\s+removed)', re.I
)
_TARGET_EXCESS_RE = re.compile(r'target excess is (\d+)', re.I)
_FREE_RELS_RE = re.compile(r'added (\d+) free relations', re.I)
_MSIEVE_DUP_RE = re.compile(r'found (\d+) duplicates and (\d+) unique relations', re.I)
_WANT_MORE_RE = re.compile(r'filtering wants (\d+) more relations', re.I)
_NEED_MORE_RE = re.compile(
    r'need(?:s)?\s+(?:at\s+least\s+)?(\d+)\s+more(?:\s+relations)?', re.I
)
_MATRIX_RE = re.compile(r'matrix is (\d+) x (\d+).*?with weight (\d+)', re.I)
_CYCLES_RE = re.compile(r'found (\d+) cycles,\s*need (\d+)', re.I)
_CYCLE_WEIGHT_RE = re.compile(r'weight of (\d+) cycles is about (\d+)', re.I)


def _atomic_replace(source: Path, target: Path, timeout: float = 5.0) -> None:
    """Atomically replace target with source; tolerate transient Windows locks."""
    deadline, delay = time.monotonic() + timeout, 0.01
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


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via unique same-dir temp file + fsync + os.replace."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f'.{path.name}.', suffix='.tmp', dir=path.parent)
    tmp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as out:
            out.write(json.dumps(payload, indent=2) + '\n')
            out.flush()
            os.fsync(out.fileno())
        _atomic_replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def parse_shard_dedup_header(header_line: str) -> str | None:
    """Classify explicit `dedup=...` metadata in a shard header, or None if absent."""
    match = _SHARD_DEDUP_RE.search(header_line)
    if not match:
        return None
    token = match.group(1).strip().lower()
    if token in ('geometric', 'heuristic', 'heuristic_legacy', 'lossy'):
        return DEDUP_MODE_HEURISTIC_LEGACY
    if token in ('exact', 'sqlite', 'full'):
        return DEDUP_MODE_EXACT
    return DEDUP_MODE_HEURISTIC_LEGACY


def detect_dedup_mode(
    manifest: str | None = None,
    relation_dir: Path | str | None = None,
    shard_headers: Iterable[str] | None = None,
    max_samples: int = 64,
) -> str:
    """Identify whether a relation collection is exact or contains legacy heuristic shards.

    Any explicit `dedup=geometric` / heuristic shard header immediately flags
    `heuristic_legacy`. Explicit `dedup=exact` shard headers with no heuristic
    shards classify as `exact`. When shards carry no `dedup=` tag, the manifest
    suffix (`raw-v2` = exact, `raw-v1` = legacy heuristic) decides.
    """
    saw_exact_header = False

    def inspect_header(line: str) -> str | None:
        nonlocal saw_exact_header
        mode = parse_shard_dedup_header(line)
        if mode == DEDUP_MODE_HEURISTIC_LEGACY:
            return DEDUP_MODE_HEURISTIC_LEGACY
        if mode == DEDUP_MODE_EXACT:
            saw_exact_header = True
        return None

    if shard_headers is not None:
        for header in shard_headers:
            if inspect_header(header) == DEDUP_MODE_HEURISTIC_LEGACY:
                return DEDUP_MODE_HEURISTIC_LEGACY

    if relation_dir is not None:
        directory = Path(relation_dir)
        if directory.is_dir():
            sampled = 0
            try:
                with os.scandir(directory) as entries:
                    for entry in entries:
                        name = entry.name
                        if not (name.startswith('tile-') and name.endswith('.rels')) or entry.is_dir():
                            continue
                        try:
                            with open(entry.path, 'r', encoding='ascii', errors='replace') as source:
                                first_line = source.readline()
                        except OSError:
                            continue
                        if inspect_header(first_line) == DEDUP_MODE_HEURISTIC_LEGACY:
                            return DEDUP_MODE_HEURISTIC_LEGACY
                        sampled += 1
                        if sampled >= max_samples:
                            break
            except OSError:
                pass

    if manifest:
        stripped = manifest.strip()
        if stripped.endswith(' raw-v2'):
            return DEDUP_MODE_EXACT
        if stripped.endswith(' raw-v1'):
            if saw_exact_header:
                return DEDUP_MODE_EXACT
            return DEDUP_MODE_HEURISTIC_LEGACY

    if saw_exact_header:
        return DEDUP_MODE_EXACT
    return DEDUP_MODE_EXACT


def parse_msieve_filter_log(log_text: str) -> dict[str, Any]:
    """Parse Msieve `-nc1` (and optional `-nc2`) log metrics into structured fields."""
    text = _TIMESTAMP_PREFIX_RE.sub('', log_text)
    result: dict[str, Any] = {}

    free_matches = _FREE_RELS_RE.findall(text)
    if free_matches:
        result['free_relations'] = int(free_matches[-1])

    dup_matches = _MSIEVE_DUP_RE.findall(text)
    if dup_matches:
        dups, unique_inc = dup_matches[-1]
        result['msieve_duplicates'] = int(dups)
        result['unique_relations_including_free'] = int(unique_inc)

    target_matches = _TARGET_EXCESS_RE.findall(text)
    if target_matches:
        result['target_excess'] = int(target_matches[-1])

    singleton_pairs = _SINGLETON_PAIR_RE.findall(text)
    if singleton_pairs:
        removed_total = sum(max(0, int(begin_r) - int(end_r)) for begin_r, _, end_r, _ in singleton_pairs)
        result['singletons'] = removed_total
        last_rels, last_ideals = int(singleton_pairs[-1][2]), int(singleton_pairs[-1][3])
        result['purge_relations'] = last_rels
        result['purge_ideals'] = last_ideals
        result['purge_excess'] = last_rels - last_ideals
    else:
        reduce_matches = _REDUCE_IDEALS_RE.findall(text)
        if reduce_matches:
            last_rels, last_ideals = int(reduce_matches[-1][0]), int(reduce_matches[-1][1])
            result['purge_relations'] = last_rels
            result['purge_ideals'] = last_ideals
            result['purge_excess'] = last_rels - last_ideals

    after_singleton = _AFTER_SINGLETON_RE.findall(text)
    if after_singleton:
        rels, ideals = int(after_singleton[-1][0]), int(after_singleton[-1][1])
        result['purge_relations'] = rels
        result['purge_ideals'] = ideals
        result['purge_excess'] = rels - ideals

    if 'singletons' not in result:
        explicit_singletons = _REMOVED_SINGLETONS_RE.findall(text)
        if explicit_singletons:
            result['singletons'] = sum(int(a or b) for a, b in explicit_singletons)

    clique_matches = _CLIQUE_REMOVAL_RE.findall(text)
    if clique_matches:
        result['cliques'] = sum(int(c) for _, _, c in clique_matches)
    else:
        explicit_cliques = _REMOVED_CLIQUES_RE.findall(text)
        if explicit_cliques:
            result['cliques'] = sum(int(a or b) for a, b in explicit_cliques)

    after_clique = _AFTER_CLIQUE_RE.findall(text)
    if after_clique:
        rels, ideals = int(after_clique[-1][0]), int(after_clique[-1][1])
        result['purge_relations'] = rels
        result['purge_ideals'] = ideals
        result['purge_excess'] = rels - ideals

    want_matches = _WANT_MORE_RE.findall(text)
    if want_matches:
        result['recommended_more'] = int(want_matches[-1])
    else:
        need_matches = _NEED_MORE_RE.findall(text)
        if need_matches:
            result['recommended_more'] = int(need_matches[-1])
    result['needs_more_relations'] = bool(result.get('recommended_more'))

    cycle_matches = _CYCLES_RE.findall(text)
    if cycle_matches:
        result['cycles_found'] = int(cycle_matches[-1][0])
        result['cycles_needed'] = int(cycle_matches[-1][1])

    weight_matches = _CYCLE_WEIGHT_RE.findall(text)
    if weight_matches:
        result['estimated_matrix_nnz'] = int(weight_matches[-1][1])

    matrix_matches = _MATRIX_RE.findall(text)
    if matrix_matches:
        rows, cols, nnz = map(int, matrix_matches[-1])
        result['matrix_rows'] = rows
        result['matrix_cols'] = cols
        result['matrix_nnz'] = nnz

    return result


@dataclass
class FilteringSnapshot:
    """Versioned snapshot of measured relation-collection & filtering state."""

    round_index: int
    backend: str
    dedup_mode: str
    raw_reports: int
    distinct_relations: int
    duplicate_relations: int
    duplicate_rate: float | None = None
    free_relations: int | None = None
    singletons: int | None = None
    cliques: int | None = None
    purge_relations: int | None = None
    purge_ideals: int | None = None
    purge_excess: int | None = None
    target_excess: int | None = None
    matrix_rows: int | None = None
    matrix_cols: int | None = None
    matrix_nnz: int | None = None
    msieve_recommended_more: int | None = None
    tiles_collected: int = 0
    distinct_per_tile: float | None = None
    collection_seconds: float = 0.0
    filter_seconds: float = 0.0
    needs_more: bool = False
    schema_version: int = FEEDBACK_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != FEEDBACK_SCHEMA_VERSION:
            raise ValueError(f'unsupported FilteringSnapshot schema_version: {self.schema_version}')
        if self.dedup_mode not in VALID_DEDUP_MODES:
            raise ValueError(f'invalid dedup_mode: {self.dedup_mode!r}')
        if self.duplicate_rate is None:
            self.duplicate_rate = (
                float(self.duplicate_relations) / float(self.raw_reports)
                if self.raw_reports > 0 else 0.0
            )
        else:
            self.duplicate_rate = float(self.duplicate_rate)
        if self.distinct_per_tile is None:
            self.distinct_per_tile = (
                float(self.distinct_relations) / float(self.tiles_collected)
                if self.tiles_collected > 0 else 0.0
            )
        else:
            self.distinct_per_tile = float(self.distinct_per_tile)

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'round_index': self.round_index,
            'backend': self.backend,
            'dedup_mode': self.dedup_mode,
            'raw_reports': self.raw_reports,
            'distinct_relations': self.distinct_relations,
            'duplicate_relations': self.duplicate_relations,
            'duplicate_rate': self.duplicate_rate,
            'free_relations': self.free_relations,
            'singletons': self.singletons,
            'cliques': self.cliques,
            'purge_relations': self.purge_relations,
            'purge_ideals': self.purge_ideals,
            'purge_excess': self.purge_excess,
            'target_excess': self.target_excess,
            'matrix_rows': self.matrix_rows,
            'matrix_cols': self.matrix_cols,
            'matrix_nnz': self.matrix_nnz,
            'msieve_recommended_more': self.msieve_recommended_more,
            'tiles_collected': self.tiles_collected,
            'distinct_per_tile': self.distinct_per_tile,
            'collection_seconds': self.collection_seconds,
            'filter_seconds': self.filter_seconds,
            'needs_more': self.needs_more,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FilteringSnapshot:
        version = data.get('schema_version', FEEDBACK_SCHEMA_VERSION)
        if version != FEEDBACK_SCHEMA_VERSION:
            raise ValueError(f'unsupported FilteringSnapshot schema_version: {version}')
        return cls(
            schema_version=version,
            round_index=int(data['round_index']),
            backend=str(data['backend']),
            dedup_mode=str(data['dedup_mode']),
            raw_reports=int(data['raw_reports']),
            distinct_relations=int(data['distinct_relations']),
            duplicate_relations=int(data['duplicate_relations']),
            duplicate_rate=data.get('duplicate_rate'),
            free_relations=data.get('free_relations'),
            singletons=data.get('singletons'),
            cliques=data.get('cliques'),
            purge_relations=data.get('purge_relations'),
            purge_ideals=data.get('purge_ideals'),
            purge_excess=data.get('purge_excess'),
            target_excess=data.get('target_excess'),
            matrix_rows=data.get('matrix_rows'),
            matrix_cols=data.get('matrix_cols'),
            matrix_nnz=data.get('matrix_nnz'),
            msieve_recommended_more=data.get('msieve_recommended_more'),
            tiles_collected=int(data.get('tiles_collected', 0)),
            distinct_per_tile=data.get('distinct_per_tile'),
            collection_seconds=float(data.get('collection_seconds', 0.0)),
            filter_seconds=float(data.get('filter_seconds', 0.0)),
            needs_more=bool(data.get('needs_more', False)),
        )


@dataclass
class FeedbackPolicy:
    """Collection-sizing feedback policy; dropping verified relations is forbidden."""

    mode: str = 'adaptive'
    safety_margin: float = 1.15
    min_unique_yield_floor: float = 0.15
    min_batch_relations: int = 10_000
    max_overshoot_ratio: float = 1.5
    early_max_scale: int = 4
    max_tile_scale: int = 100
    drop_relations_allowed: bool = False

    def __post_init__(self) -> None:
        if self.mode not in VALID_POLICY_MODES:
            raise ValueError(f'invalid feedback policy mode: {self.mode!r}')
        if self.drop_relations_allowed is not False:
            raise ValueError(
                'drop_relations_allowed must be False; unsafe relation dropping is prohibited'
            )
        if self.safety_margin < 1.0:
            raise ValueError('safety_margin must be >= 1.0')
        if not 0.0 < self.min_unique_yield_floor <= 1.0:
            raise ValueError('min_unique_yield_floor must be in (0, 1]')
        if self.min_batch_relations < 1:
            raise ValueError('min_batch_relations must be >= 1')
        if self.max_overshoot_ratio <= 0.0:
            raise ValueError('max_overshoot_ratio must be > 0')

    def to_dict(self) -> dict[str, Any]:
        return {
            'mode': self.mode,
            'safety_margin': self.safety_margin,
            'min_unique_yield_floor': self.min_unique_yield_floor,
            'min_batch_relations': self.min_batch_relations,
            'max_overshoot_ratio': self.max_overshoot_ratio,
            'early_max_scale': self.early_max_scale,
            'max_tile_scale': self.max_tile_scale,
            'drop_relations_allowed': False,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeedbackPolicy:
        return cls(
            mode=str(data.get('mode', 'adaptive')),
            safety_margin=float(data.get('safety_margin', 1.15)),
            min_unique_yield_floor=float(data.get('min_unique_yield_floor', 0.15)),
            min_batch_relations=int(data.get('min_batch_relations', 10_000)),
            max_overshoot_ratio=float(data.get('max_overshoot_ratio', 1.5)),
            early_max_scale=int(data.get('early_max_scale', 4)),
            max_tile_scale=int(data.get('max_tile_scale', 100)),
            drop_relations_allowed=bool(data.get('drop_relations_allowed', False)),
        )


@dataclass
class CollectionPlan:
    """Decision output prescribing only additional collection volume (never dropping)."""

    round_index: int
    policy_mode: str
    additional_raw_relations: int
    next_raw_target: int
    estimated_additional_distinct: int
    effective_duplicate_rate: float
    effective_unique_yield: float
    strategy: str
    additional_tiles: int | None = None
    excess_slope: float | None = None
    clamped_min: bool = False
    clamped_max: bool = False
    drop_relations_allowed: bool = False
    schema_version: int = FEEDBACK_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.drop_relations_allowed is not False:
            raise ValueError(
                'drop_relations_allowed must be False; unsafe relation dropping is prohibited'
            )
        if self.additional_raw_relations < 0:
            raise ValueError('additional_raw_relations must be nonnegative')

    def to_dict(self) -> dict[str, Any]:
        return {
            'schema_version': self.schema_version,
            'round_index': self.round_index,
            'policy_mode': self.policy_mode,
            'additional_raw_relations': self.additional_raw_relations,
            'next_raw_target': self.next_raw_target,
            'estimated_additional_distinct': self.estimated_additional_distinct,
            'additional_tiles': self.additional_tiles,
            'effective_duplicate_rate': self.effective_duplicate_rate,
            'effective_unique_yield': self.effective_unique_yield,
            'excess_slope': self.excess_slope,
            'strategy': self.strategy,
            'clamped_min': self.clamped_min,
            'clamped_max': self.clamped_max,
            'drop_relations_allowed': False,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CollectionPlan:
        return cls(
            schema_version=int(data.get('schema_version', FEEDBACK_SCHEMA_VERSION)),
            round_index=int(data['round_index']),
            policy_mode=str(data['policy_mode']),
            additional_raw_relations=int(data['additional_raw_relations']),
            next_raw_target=int(data['next_raw_target']),
            estimated_additional_distinct=int(data['estimated_additional_distinct']),
            additional_tiles=data.get('additional_tiles'),
            effective_duplicate_rate=float(data['effective_duplicate_rate']),
            effective_unique_yield=float(data['effective_unique_yield']),
            excess_slope=data.get('excess_slope'),
            strategy=str(data['strategy']),
            clamped_min=bool(data.get('clamped_min', False)),
            clamped_max=bool(data.get('clamped_max', False)),
            drop_relations_allowed=bool(data.get('drop_relations_allowed', False)),
        )


def _recent_pair(history: list[FilteringSnapshot]) -> tuple[FilteringSnapshot, FilteringSnapshot] | None:
    if len(history) < 2:
        return None
    prev, latest = history[-2], history[-1]
    if not prev.needs_more:
        return None
    if latest.raw_reports <= prev.raw_reports:
        return None
    return prev, latest


def compute_next_collection_plan(
    history: list[FilteringSnapshot],
    current_raw_target: int,
    min_batch_relations: int = 10_000,
    max_overshoot_ratio: float = 1.5,
    *,
    policy: FeedbackPolicy | None = None,
    default_tiles: int | None = None,
) -> CollectionPlan:
    """Compute additional raw relations (and optional tile count) for the next round.

    Never drops verified relations (`drop_relations_allowed=False`).
    Accounts for rising duplicate rates via recent-round marginal duplicate rate,
    excess-deficit / Msieve recommendation, and linear excess-slope extrapolation
    when two consecutive insufficient-relation snapshots establish a positive
    `delta_excess / delta_distinct` trend.
    """
    if policy is None:
        policy = FeedbackPolicy(
            min_batch_relations=max(1, int(min_batch_relations)),
            max_overshoot_ratio=float(max_overshoot_ratio),
        )
    if policy.drop_relations_allowed is not False:
        raise ValueError(
            'drop_relations_allowed must be False; unsafe relation dropping is prohibited'
        )

    min_extra = max(1, int(min_batch_relations))
    if not history:
        add_raw = max(min_extra, int(current_raw_target))
        return CollectionPlan(
            round_index=1,
            policy_mode=policy.mode,
            additional_raw_relations=add_raw,
            next_raw_target=add_raw,
            estimated_additional_distinct=add_raw,
            additional_tiles=default_tiles,
            effective_duplicate_rate=0.0,
            effective_unique_yield=1.0,
            strategy='no_history_fallback',
            drop_relations_allowed=False,
        )

    latest = history[-1]
    pair = _recent_pair(history)
    if not latest.needs_more:
        return CollectionPlan(
            round_index=latest.round_index,
            policy_mode=policy.mode,
            additional_raw_relations=0,
            next_raw_target=max(int(current_raw_target), latest.raw_reports),
            estimated_additional_distinct=0,
            additional_tiles=0 if default_tiles is not None else None,
            effective_duplicate_rate=float(latest.duplicate_rate or 0.0),
            effective_unique_yield=max(
                policy.min_unique_yield_floor, 1.0 - float(latest.duplicate_rate or 0.0)
            ),
            strategy='sufficient',
            drop_relations_allowed=False,
        )

    # Effective duplicate rate: prefer recent-round marginal duplicate rate when
    # two consecutive insufficient-relation rounds exist (dup rate rises with q).
    if pair is not None:
        prev, cur = pair
        delta_raw = cur.raw_reports - prev.raw_reports
        delta_distinct = cur.distinct_relations - prev.distinct_relations
        if delta_raw > 0 and 0 <= delta_distinct <= delta_raw:
            eff_dup_rate = (delta_raw - delta_distinct) / float(delta_raw)
        else:
            eff_dup_rate = float(cur.duplicate_rate or 0.0)
    else:
        eff_dup_rate = float(latest.duplicate_rate or 0.0)
    eff_dup_rate = max(0.0, min(0.999, eff_dup_rate))
    unique_yield = max(policy.min_unique_yield_floor, 1.0 - eff_dup_rate)

    # Estimate raw relations per tile (marginal preferred over cumulative).
    raw_per_tile: float | None = None
    has_tile_delta = False
    if pair is not None:
        prev, cur = pair
        delta_tiles = cur.tiles_collected - prev.tiles_collected
        delta_raw = cur.raw_reports - prev.raw_reports
        if delta_tiles > 0 and delta_raw > 0:
            raw_per_tile = delta_raw / float(delta_tiles)
            has_tile_delta = True
    if raw_per_tile is None and latest.tiles_collected > 0 and latest.raw_reports > 0:
        raw_per_tile = latest.raw_reports / float(latest.tiles_collected)

    if policy.mode == 'legacy':
        est_tiles = default_tiles
        if raw_per_tile is not None and default_tiles is not None and default_tiles > 0:
            add_raw = max(1, math.ceil(default_tiles * raw_per_tile))
        else:
            add_raw = min_extra
        est_distinct = max(0, math.floor(add_raw * unique_yield))
        return CollectionPlan(
            round_index=latest.round_index + 1,
            policy_mode='legacy',
            additional_raw_relations=add_raw,
            next_raw_target=max(int(current_raw_target), latest.raw_reports) + add_raw,
            estimated_additional_distinct=est_distinct,
            additional_tiles=est_tiles,
            effective_duplicate_rate=eff_dup_rate,
            effective_unique_yield=unique_yield,
            strategy='legacy_fixed_step',
            drop_relations_allowed=False,
        )

    # Adaptive mode: combine Msieve recommendation, purge excess deficit, and
    # linear excess-slope extrapolation across consecutive snapshots.
    rec_more = (
        int(latest.msieve_recommended_more)
        if (latest.msieve_recommended_more is not None and latest.msieve_recommended_more > 0)
        else 0
    )
    goal_excess = (
        int(latest.target_excess)
        if (latest.target_excess is not None and latest.target_excess > 0)
        else 0
    )
    excess_deficit = 0
    if latest.purge_excess is not None:
        if latest.purge_excess < 0:
            excess_deficit = -int(latest.purge_excess) + goal_excess
        elif goal_excess > 0 and latest.purge_excess < goal_excess:
            excess_deficit = goal_excess - int(latest.purge_excess)

    excess_slope: float | None = None
    slope_needed_distinct: int | None = None
    if pair is not None:
        prev, cur = pair
        if (
            prev.purge_excess is not None
            and cur.purge_excess is not None
            and (cur.purge_excess < goal_excess or cur.purge_excess < 0)
        ):
            delta_distinct = cur.distinct_relations - prev.distinct_relations
            delta_excess = cur.purge_excess - prev.purge_excess
            if delta_distinct > 0 and delta_excess > 0:
                excess_slope = delta_excess / float(delta_distinct)
                gap = max(0, goal_excess - cur.purge_excess)
                if gap > 0:
                    slope_needed_distinct = math.ceil(gap / excess_slope)

    if slope_needed_distinct is not None and slope_needed_distinct > 0:
        needed_distinct = slope_needed_distinct
        strategy = 'excess_slope_extrapolation'
    elif rec_more > 0 or excess_deficit > 0:
        needed_distinct = max(rec_more, -latest.purge_excess if (latest.purge_excess is not None and latest.purge_excess < 0) else 0, excess_deficit)
        strategy = 'msieve_recommended_more' if rec_more >= excess_deficit and rec_more > 0 else 'purge_excess_deficit'
    else:
        needed_distinct = 0
        strategy = 'fallback_min_batch'

    if needed_distinct > 0:
        raw_unclamped = math.ceil((needed_distinct * policy.safety_margin) / unique_yield)
    else:
        raw_unclamped = min_extra

    base_raw = max(1, int(current_raw_target), latest.raw_reports)
    max_overshoot_raw = max(min_extra, math.ceil(base_raw * float(max_overshoot_ratio)))

    clamped_min = raw_unclamped < min_extra
    clamped_max = raw_unclamped > max_overshoot_raw
    add_raw = max(min_extra, min(raw_unclamped, max_overshoot_raw))

    est_tiles: int | None = None
    if raw_per_tile is not None and raw_per_tile > 0.0:
        est_tiles = max(1, math.ceil(add_raw / raw_per_tile))
        if default_tiles is not None and default_tiles > 0:
            cap_scale = policy.max_tile_scale if has_tile_delta else policy.early_max_scale
            est_tiles = max(default_tiles, min(est_tiles, default_tiles * cap_scale))
    elif default_tiles is not None:
        est_tiles = default_tiles

    return CollectionPlan(
        round_index=latest.round_index + 1,
        policy_mode='adaptive',
        additional_raw_relations=add_raw,
        next_raw_target=max(int(current_raw_target), latest.raw_reports) + add_raw,
        estimated_additional_distinct=needed_distinct,
        additional_tiles=est_tiles,
        effective_duplicate_rate=eff_dup_rate,
        effective_unique_yield=unique_yield,
        excess_slope=excess_slope,
        strategy=strategy,
        clamped_min=clamped_min,
        clamped_max=clamped_max,
        drop_relations_allowed=False,
    )


def build_snapshot_from_summary(
    summary: dict[str, Any],
    *,
    round_index: int,
    backend: str,
    dedup_mode: str,
    total_raw_fallback: int = 0,
    tiles_collected: int = 0,
    collection_seconds: float = 0.0,
    filter_seconds: float = 0.0,
    needs_more: bool = False,
) -> FilteringSnapshot:
    """Build a `FilteringSnapshot` from Msieve or CADO `filtering.json` metrics."""
    if backend == 'msieve':
        distinct = summary.get('distinct_relations')
        raw = summary.get('raw_reports')
        if raw is None:
            raw = total_raw_fallback
        if distinct is None:
            distinct = raw
        raw = max(int(raw), int(distinct))
        distinct = int(distinct)
        dups = summary.get('duplicate_relations')
        if dups is None:
            dups = max(0, raw - distinct)
        else:
            dups = max(0, int(dups))
        purge_rels = summary.get('purge_relations')
        purge_ideals = summary.get('purge_ideals')
        purge_excess = summary.get('purge_excess')
        recommended_more = summary.get('recommended_more')
        if recommended_more is None:
            recommended_more = summary.get('requested_additional')
    else:
        raw = summary.get('cado_raw_reports')
        if raw is None:
            raw = total_raw_fallback
        distinct = summary.get('unique_relations')
        if distinct is None:
            distinct = raw
        raw = max(int(raw), int(distinct))
        distinct = int(distinct)
        dups = max(0, raw - distinct)
        purge_rels = summary.get('purged_relations')
        purge_ideals = summary.get('purged_ideals')
        purge_excess = summary.get('excess') if (purge_rels is not None or 'excess' in summary) else None
        recommended_more = None

    matrix = summary.get('matrix') if isinstance(summary.get('matrix'), dict) else {}
    matrix_rows = summary.get('matrix_rows', matrix.get('rows'))
    matrix_cols = summary.get('matrix_cols', matrix.get('cols'))
    matrix_nnz = summary.get('matrix_nnz', matrix.get('nnz'))

    return FilteringSnapshot(
        round_index=int(round_index),
        backend=backend,
        dedup_mode=dedup_mode,
        raw_reports=raw,
        distinct_relations=distinct,
        duplicate_relations=dups,
        free_relations=summary.get('free_relations'),
        singletons=summary.get('singletons'),
        cliques=summary.get('cliques'),
        purge_relations=purge_rels,
        purge_ideals=purge_ideals,
        purge_excess=purge_excess,
        target_excess=summary.get('target_excess'),
        matrix_rows=matrix_rows,
        matrix_cols=matrix_cols,
        matrix_nnz=matrix_nnz,
        msieve_recommended_more=recommended_more,
        tiles_collected=int(tiles_collected),
        collection_seconds=float(collection_seconds),
        filter_seconds=float(filter_seconds),
        needs_more=bool(needs_more),
    )


class FeedbackStore:
    """Atomic JSON ledger for filtering snapshots and collection decisions."""

    FILENAME = 'filtering_feedback.json'

    def __init__(
        self,
        work_dir: Path | str,
        manifest: str | None = None,
        policy: FeedbackPolicy | None = None,
    ) -> None:
        self.work_dir = Path(work_dir)
        self.path = self.work_dir / self.FILENAME
        self.manifest = manifest
        self.policy = policy if policy is not None else FeedbackPolicy()
        self.snapshots: list[FilteringSnapshot] = []
        self.decisions: list[CollectionPlan] = []
        self.load()

    def load(self) -> None:
        if not self.path.is_file():
            return
        data = json.loads(self.path.read_text(encoding='utf-8'))
        if not isinstance(data, dict):
            raise ValueError(f'corrupt feedback ledger: {self.path}')
        version = data.get('schema_version')
        if version != FEEDBACK_SCHEMA_VERSION:
            raise ValueError(f'unsupported feedback ledger schema_version: {version}')
        stored_manifest = data.get('manifest')
        if self.manifest is not None and stored_manifest is not None and stored_manifest != self.manifest:
            raise ValueError('filtering feedback ledger belongs to a different job')
        if self.manifest is None:
            self.manifest = stored_manifest
        if isinstance(data.get('policy'), dict):
            # Validate persisted policy invariant (drop_relations_allowed == False),
            # while letting the caller's explicitly configured policy take precedence
            # on resume if mode was toggled (e.g. adaptive <-> legacy).
            FeedbackPolicy.from_dict(data['policy'])
        self.snapshots = [FilteringSnapshot.from_dict(item) for item in data.get('snapshots', [])]
        self.decisions = [CollectionPlan.from_dict(item) for item in data.get('decisions', [])]

    def save(self) -> None:
        payload = {
            'schema_version': FEEDBACK_SCHEMA_VERSION,
            'manifest': self.manifest,
            'policy': self.policy.to_dict(),
            'snapshots': [s.to_dict() for s in self.snapshots],
            'decisions': [d.to_dict() for d in self.decisions],
        }
        atomic_write_json(self.path, payload)

    def next_round_index(self) -> int:
        return len(self.snapshots) + 1

    def record_snapshot(self, snapshot: FilteringSnapshot) -> None:
        self.snapshots.append(snapshot)
        self.save()

    def record_decision(self, plan: CollectionPlan) -> None:
        self.decisions.append(plan)
        self.save()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            'schema_version': FEEDBACK_SCHEMA_VERSION,
            'policy': self.policy.to_dict(),
            'snapshots': [s.to_dict() for s in self.snapshots],
            'decisions': [d.to_dict() for d in self.decisions],
        }
