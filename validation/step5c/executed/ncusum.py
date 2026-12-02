"""Summarize ncu2.sh CSVs: per kernel launch (ID order = tile, side 0/1) -> JSON + table. Usage: py -I ncusum.py OUT.json CSV..."""
import csv, json, sys, collections
out = {}
for f in sys.argv[2:]:
    rows = list(csv.reader(open(f, encoding='utf-8', errors='replace')))
    hdr = None; launches = collections.OrderedDict()
    for r in rows:
        if r and r[0] == 'ID': hdr = r; continue
        if hdr and len(r) == len(hdr):
            d = dict(zip(hdr, r)); k = d['ID']
            launches.setdefault(k, {'kernel': d['Kernel Name'], 'grid': d['Grid Size'], 'block': d['Block Size']})[d['Metric Name']] = float(d['Metric Value'].replace(',', ''))
    name = f.replace(chr(92), '/').split('/')[-1][:-4]
    out[name] = list(launches.values())
    print('==', name, len(launches), 'launches')
    for i, l in enumerate(launches.values()):
        g = lambda m: l.get(m, float('nan'))
        print(' side%d dur=%.1fus dramR=%.0fB dramW=%.0fB lts=%.0fB occ=%.1f%% regs=%d inst=%.0f | longsb=%.1f shortsb=%.1f lgthr=%.1f wait=%.1f math=%.1f branch=%.1f noinst=%.1f sel=%.1f notsel=%.1f' % (
            i % 2, g('gpu__time_duration.sum') / 1000 if g('gpu__time_duration.sum') < 1e6 else g('gpu__time_duration.sum') / 1000, g('dram__bytes_read.sum'), g('dram__bytes_write.sum'), g('lts__t_bytes.sum'),
            g('sm__warps_active.avg.pct_of_peak_sustained_active'), g('launch__registers_per_thread'), g('smsp__inst_executed.sum'),
            g('smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct'), g('smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct'), g('smsp__warp_issue_stalled_lg_throttle_per_warp_active.pct'),
            g('smsp__warp_issue_stalled_wait_per_warp_active.pct'), g('smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct'), g('smsp__warp_issue_stalled_branch_resolving_per_warp_active.pct'),
            g('smsp__warp_issue_stalled_no_instruction_per_warp_active.pct'), g('smsp__warp_issue_stalled_selected_per_warp_active.pct'), g('smsp__warp_issue_stalled_not_selected_per_warp_active.pct')))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
