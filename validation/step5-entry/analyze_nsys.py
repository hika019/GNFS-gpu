"""Summarize an Nsight Systems SQLite export of gnfs_native (#54).

Usage: py -I analyze_nsys.py REPORT.sqlite [--depth 6] [--skip 20] [--whole] > summary.json

Standard library only. The steady window starts when the (skip+1)-th tile thread
issues its first CUDA call and ends when the last tile thread does, so the
pipeline is full and the per-stream memory pool is warm. One host thread runs one
tile (std::async), so tile threads are ordered by their first CUDA call.
All numbers come from the CUDA trace (software-instrumented on WDDM) and include
profiler overhead; achieved occupancy, stalls and DRAM throughput are NOT here.
"""
import argparse
import bisect
import collections
import json
import re
import sqlite3
import statistics
import sys

SUBMIT = {'cuLaunchKernel', 'cuMemsetD8Async', 'cuMemcpyHtoDAsync_v2'}
SYNC = {'cuMemcpyDtoHAsync_v2', 'cuStreamSynchronize', 'cuCtxSynchronize'}
ALLOC = {'cuMemAlloc_v2', 'cuMemFree_v2'}
# Stage boundaries follow current_kernel_stage() in src/gpu.cpp (first kernel of each stage).
STAGE_START = [('bits_list', 'resieve'), ('cof_quick', 'cofactor'), ('wide_cofactor', 'cofactor'),
               ('cof_prune_hits', 'certificate'), ('hit_sizes', 'certificate')]
# RTX 4090 / sm_89 per-SM limits for a static occupancy bound.
SMS, WARPS_SM, BLOCKS_SM, REGS_SM, SMEM_SM = 128, 48, 24, 65536, 100 * 1024


def union(intervals):
    total, merged = 0, []
    for s, e in sorted(intervals):
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    for s, e in merged:
        total += e - s
    return total, merged


def clip(intervals, lo, hi):
    return [(max(s, lo), min(e, hi)) for s, e in intervals if e > lo and s < hi]


def static_occupancy(block, regs, smem):
    """Max resident warps per SM from launch limits (theoretical, not achieved)."""
    warps = -(-block // 32)
    by_warps = WARPS_SM // warps
    reg_per_warp = -(-max(regs, 1) * 32 // 256) * 256
    by_regs = (REGS_SM // reg_per_warp) // warps if reg_per_warp else BLOCKS_SM
    by_smem = SMEM_SM // (smem + 1024) if smem else BLOCKS_SM  # 1 KiB reserved per block
    blocks = max(0, min(BLOCKS_SM, by_warps, by_regs, by_smem))
    return blocks, blocks * warps


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('sqlite')
    ap.add_argument('--depth', type=int, default=6)
    ap.add_argument('--skip', type=int, default=20)
    ap.add_argument('--whole', action='store_true', help='window = first to last CUDA call of all tile threads')
    args = ap.parse_args(argv)
    c = sqlite3.connect(args.sqlite)
    names = dict(c.execute('select id,value from StringIds'))
    api = collections.defaultdict(list)  # tid -> [(start,end,name,corr)]
    for s, e, tid, n, corr in c.execute('select start,end,globalTid,nameId,correlationId from CUPTI_ACTIVITY_KIND_RUNTIME'):
        api[tid].append((s, e, names[n], corr))
    for v in api.values():
        v.sort()
    tiles = sorted((v[0][0], tid) for tid, v in api.items() if any(x[2] == 'cuLaunchKernel' for x in v))
    tile_tids = [t for _, t in tiles]
    corr_tid = {x[3]: tid for tid in tile_tids for x in api[tid]}
    corr_api_end = {x[3]: x[1] for tid in tile_tids for x in api[tid]}

    kern = []
    for row in c.execute('select start,end,streamId,correlationId,shortName,gridX*gridY*gridZ,blockX*blockY*blockZ,'
                         'registersPerThread,staticSharedMemory+dynamicSharedMemory,localMemoryPerThread from CUPTI_ACTIVITY_KIND_KERNEL'):
        kern.append(dict(zip(('s', 'e', 'stream', 'corr', 'name', 'grid', 'block', 'regs', 'smem', 'local'), row)))
        kern[-1]['name'] = names[kern[-1]['name']]
    copies = [dict(zip(('s', 'e', 'stream', 'corr', 'bytes', 'kind'), r)) for r in
              c.execute('select start,end,streamId,correlationId,bytes,copyKind from CUPTI_ACTIVITY_KIND_MEMCPY')]
    sets = [dict(zip(('s', 'e', 'stream', 'corr', 'bytes'), r)) for r in
            c.execute('select start,end,streamId,correlationId,bytes from CUPTI_ACTIVITY_KIND_MEMSET')]
    stderr = [names.get(r[2], '') for r in c.execute('select * from ProcessStreams')]
    native = {}
    for text in stderr:
        m = re.search(r'time backend_seconds=\S+ host_seconds=(\S+) wall_seconds=(\S+).*verify_seconds=(\S+) commit_seconds=(\S+) queue_wait_seconds=(\S+)', text)
        if m:
            native = dict(zip(('host_seconds', 'wall_seconds', 'verify_seconds', 'commit_seconds', 'queue_wait_seconds'), map(float, m.groups())))

    # Stage label per kernel from its tile thread's launch order.
    stage_of = {}
    kbycorr = {k['corr']: k for k in kern}
    for tid in tile_tids:
        stage = 'setup'
        launches = [x for x in api[tid] if x[2] == 'cuLaunchKernel']
        for x in launches:
            k = kbycorr.get(x[3])
            if not k:
                continue
            if stage == 'setup' and k['name'] != 'make_entries':
                stage = 'sieve'
            for marker, nxt in STAGE_START:
                if k['name'] == marker and ['setup', 'sieve', 'resieve', 'cofactor', 'certificate'].index(nxt) > \
                        ['setup', 'sieve', 'resieve', 'cofactor', 'certificate'].index(stage):
                    stage = nxt
            stage_of[x[3]] = stage

    skip = min(args.skip, max(len(tiles) - 2, 0))
    lo, hi = tiles[skip][0], tiles[-1][0]
    if args.whole or hi <= lo:
        skip, lo, hi = 0, tiles[0][0], max(api[tid][-1][1] for tid in tile_tids)
    span = hi - lo
    ops = [(k['s'], k['e']) for k in kern] + [(m['s'], m['e']) for m in copies] + [(m['s'], m['e']) for m in sets]
    busy, merged = union(clip(ops, lo, hi))
    kbusy, _ = union(clip([(k['s'], k['e']) for k in kern], lo, hi))
    gaps = []
    prev = lo
    for s, e in merged:
        if s > prev:
            gaps.append((prev, s))
        prev = max(prev, e)
    if hi > prev:
        gaps.append((prev, hi))
    bins = [(0, 10e3), (10e3, 50e3), (50e3, 200e3), (200e3, 1e6), (1e6, 1e18)]
    gap_hist = {f'{int(a/1e3)}-{"inf" if b > 1e15 else int(b/1e3)}us': {'count': 0, 'ms': 0.0} for a, b in bins}
    for s, e in gaps:
        for (a, b), key in zip(bins, gap_hist):
            if a <= e - s < b:
                gap_hist[key]['count'] += 1
                gap_hist[key]['ms'] += (e - s) / 1e6

    # Kernel concurrency and a static fill bound (resident warps / GPU warp slots).
    edges = []
    for k in kern:
        s, e = max(k['s'], lo), min(k['e'], hi)
        if e <= s:
            continue
        blocks_sm, warps_sm = static_occupancy(k['block'], k['regs'], k['smem'])
        warps_blk = -(-k['block'] // 32)
        fill = min(k['grid'] * warps_blk, SMS * warps_sm) / (SMS * WARPS_SM) if warps_sm else 0
        edges += [(s, 1, fill), (e, -1, -fill)]
    edges.sort()
    conc_time = collections.Counter()
    fill_area, active, fill, last = 0.0, 0, 0.0, lo
    for t, d, f in edges:
        conc_time[active] += t - last
        fill_area += min(fill, 1.0) * (t - last)
        last, active, fill = t, active + d, fill + f
    conc_time[active] += hi - last
    busy_k = sum(v for a, v in conc_time.items() if a > 0)

    # Per-thread API state lookup.
    alive = {tid: (api[tid][0][0], api[tid][-1][1]) for tid in tile_tids}
    starts = {tid: [x[0] for x in api[tid]] for tid in tile_tids}

    def state(tid, t):
        a, b = alive[tid]
        if not a <= t < b:
            return None
        i = bisect.bisect_right(starts[tid], t) - 1
        if i >= 0:
            s, e, n, _ = api[tid][i]
            if t < e:
                return 'submit' if n in SUBMIT else 'sync' if n in SYNC else 'alloc' if n in ALLOC else 'other_api'
        return 'host_code'

    def attribute(intervals, step=2000):
        excl = collections.Counter()
        thread_states = collections.Counter()
        alive_sum, samples, notfull = 0, 0, 0
        for s, e in intervals:
            t = s + step / 2
            while t < e:
                st = [x for x in (state(tid, t) for tid in tile_tids) if x]
                samples += 1
                alive_sum += len(st)
                if len(st) < args.depth:
                    notfull += 1
                for x in st:
                    thread_states[x] += 1
                for x in ('submit', 'alloc', 'sync', 'host_code', 'other_api'):
                    if x in st:
                        excl[x] += 1
                        break
                else:
                    excl['no_tile_thread'] += 1
                t += step
        n = max(samples, 1)
        tot = max(sum(thread_states.values()), 1)
        return {'samples': samples, 'mean_alive_tile_threads': alive_sum / n,
                'fraction_pipeline_below_depth': notfull / n,
                'exclusive_first_match': {k: v / n for k, v in excl.items()},
                'thread_time_share': {k: v / tot for k, v in thread_states.items()}}

    # Per-tile critical chain: own stream executing / queued / neither (host-side round trips).
    stream_ops = collections.defaultdict(list)
    for x in kern + copies + sets:
        tid = corr_tid.get(x['corr'])
        if tid is not None:
            stream_ops[tid].append((corr_api_end[x['corr']], x['s'], x['e']))
    per_tile = []
    for tid in tile_tids[skip:]:
        a, b = alive[tid]
        execu, _ = union([(s, e) for _, s, e in stream_ops[tid]])
        work, _ = union([(min(q, s), e) for q, s, e in stream_ops[tid]])
        per_tile.append({'life_ms': (b - a) / 1e6, 'exec_ms': execu / 1e6, 'queued_ms': (work - execu) / 1e6,
                         'host_gap_ms': (b - a - work) / 1e6})
    tile_tot = {k: sum(p[k] for p in per_tile) for k in ('life_ms', 'exec_ms', 'queued_ms', 'host_gap_ms')}

    by_kernel = {}
    for k in kern:
        d = by_kernel.setdefault(k['name'], {'launches': 0, 'gpu_ms': 0.0, 'dur': [], 'grid': [], 'cfg': set(), 'stages': collections.Counter()})
        d['launches'] += 1
        d['gpu_ms'] += (k['e'] - k['s']) / 1e6
        d['dur'].append((k['e'] - k['s']) / 1e3)
        d['grid'].append(k['grid'])
        d['cfg'].add((k['block'], k['regs'], k['smem'], k['local']))
        d['stages'][stage_of.get(k['corr'], 'untracked')] += (k['e'] - k['s']) / 1e6
    total_kernel_ms = sum(d['gpu_ms'] for d in by_kernel.values()) or 1
    kernels = []
    for name, d in sorted(by_kernel.items(), key=lambda kv: -kv[1]['gpu_ms']):
        block, regs, smem, local = max(d['cfg'])
        blocks_sm, warps_sm = static_occupancy(block, regs, smem)
        kernels.append({'kernel': name, 'launches': d['launches'], 'gpu_ms': round(d['gpu_ms'], 3),
                        'share': round(d['gpu_ms'] / total_kernel_ms, 4),
                        'median_us': round(statistics.median(d['dur']), 2), 'max_us': round(max(d['dur']), 2),
                        'median_grid_blocks': statistics.median(d['grid']), 'block_threads': block,
                        'registers_per_thread': regs, 'shared_bytes': smem, 'local_bytes_per_thread': local,
                        'theoretical_occupancy': round(warps_sm / WARPS_SM, 3),
                        'median_wave_fill': round(min(1.0, statistics.median(d['grid']) / (SMS * blocks_sm)), 3) if blocks_sm else 0,
                        'stage_ms': {s: round(v, 3) for s, v in d['stages'].items()}})
    stage_ms = collections.Counter()
    for k in kern:
        stage_ms[stage_of.get(k['corr'], 'untracked')] += (k['e'] - k['s']) / 1e6

    api_tot = collections.defaultdict(lambda: [0, 0.0])
    for tid in tile_tids:
        for s, e, n, _ in api[tid]:
            api_tot[n][0] += 1
            api_tot[n][1] += (e - s) / 1e6
    win_tiles = len(tiles) - skip
    xfer = collections.defaultdict(lambda: [0, 0, 0.0])
    for m in copies:
        key = {1: 'h2d', 2: 'd2h'}.get(m['kind'], str(m['kind']))
        xfer[key][0] += 1
        xfer[key][1] += m['bytes']
        xfer[key][2] += (m['e'] - m['s']) / 1e6
    out = {
        'report': args.sqlite, 'depth': args.depth, 'tile_threads': len(tiles), 'skipped_tiles': skip,
        'native_log': native,
        'window_ms': span / 1e6,
        'window_tiles_submitted': win_tiles,
        'gpu_busy_fraction': busy / span, 'gpu_idle_fraction': 1 - busy / span,
        'kernel_busy_fraction': kbusy / span,
        'gpu_busy_ms_per_tile': busy / 1e6 / win_tiles,
        'idle_gaps': {'count': len(gaps), 'total_ms': sum(e - s for s, e in gaps) / 1e6,
                      'median_us': statistics.median([(e - s) / 1e3 for s, e in gaps]) if gaps else 0,
                      'histogram': gap_hist},
        'idle_attribution': attribute(gaps),
        'window_attribution': attribute([(lo, hi)], step=20000),
        'concurrent_kernels_time_share': {str(k): v / span for k, v in sorted(conc_time.items())},
        'mean_concurrent_kernels_when_busy': sum(k * v for k, v in conc_time.items()) / busy_k if busy_k else 0,
        'static_warp_fill_upper_bound_time_avg': fill_area / span,
        'per_tile_chain': {'tiles': len(per_tile), **{k: v / len(per_tile) for k, v in tile_tot.items()},
                           'host_gap_share_of_life': tile_tot['host_gap_ms'] / tile_tot['life_ms'],
                           'queued_share_of_life': tile_tot['queued_ms'] / tile_tot['life_ms'],
                           'exec_share_of_life': tile_tot['exec_ms'] / tile_tot['life_ms']},
        'api_per_tile': {n: {'calls': v[0] / len(tiles), 'ms': v[1] / len(tiles)} for n, v in sorted(api_tot.items(), key=lambda kv: -kv[1][1])},
        'transfers_total': {k: {'count': v[0], 'bytes': v[1], 'gpu_ms': v[2]} for k, v in xfer.items()},
        'stage_kernel_ms_all_tiles': {k: round(v, 3) for k, v in stage_ms.items()},
        'kernels': kernels,
    }
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == '__main__':
    main()
