import json, re, csv, statistics, datetime, sys
from pathlib import Path
sys.path.insert(0, '.')
from tools import timing_study
base = Path('out/step5-entry')
smi = []
for row in csv.DictReader(open(base/'inflight-gpu.csv', encoding='utf-8'), skipinitialspace=True):
    try:
        t = datetime.datetime.strptime(row['timestamp'], '%Y/%m/%d %H:%M:%S.%f')
        smi.append((t, float(row['power.draw [W]'].split()[0]), float(row['utilization.gpu [%]'].split()[0]), float(row['clocks.current.sm [MHz]'].split()[0]), row['clocks_event_reasons.active']))
    except (ValueError, KeyError):
        pass
def stamp(line):
    m = re.match(r'\[(\S+ \S+)\+09:00\]', line)
    return datetime.datetime.fromisoformat(m.group(1)) if m else None
rows = []
for d in sorted((base/'inflight').iterdir()):
    r = json.load(open(d/'bench.json'))['runs'][0]
    log = (d/'run-1'/'stderr.log').read_text(encoding='utf-8').splitlines()
    t0 = stamp(next(l for l in log if 'nvrtc cache' in l)); t1 = stamp(next(l for l in log if 'time backend_seconds' in l))
    s = [x for x in smi if t0 <= x[0] <= t1]
    tiles = {int(m.group(1)): stamp(l) for l in log for m in [re.search(r' tile=(\d+) ', l)] if m}
    rows.append(dict(name=d.name, depth=int(d.name.split('-i')[1]), wall=r['wall_seconds'], process_wall=r['process_wall_seconds'],
                     ms_per_tile_99_1759=(tiles[1759]-tiles[99]).total_seconds()*1000/1660,
                     unique=r['unique_relations'], unique_sha=r['unique_sha256'], cert=timing_study.certificates(d/'run-1'/'rels'),
                     queue_wait=r['queue_wait_seconds'], verify=r['verify_seconds'], commit=r['commit_seconds'],
                     power_mean_w=statistics.mean(x[1] for x in s), util_mean=statistics.mean(x[2] for x in s),
                     sm_clock_median=statistics.median(x[3] for x in s), samples=len(s),
                     reasons=sorted({x[4] for x in s})))
groups = {}
for depth in (6, 12):
    g = [r for r in rows if r['depth'] == depth]
    groups[depth] = {k: {'median': statistics.median(r[k] for r in g), 'min': min(r[k] for r in g), 'max': max(r[k] for r in g)}
                     for k in ('wall', 'process_wall', 'ms_per_tile_99_1759', 'power_mean_w', 'util_mean', 'sm_clock_median', 'queue_wait')}
out = {'runs': rows, 'groups': groups, 'certificates_identical': len({r['cert'] for r in rows}) == 1,
       'native_wall_ratio_12_over_6': groups[12]['wall']['median']/groups[6]['wall']['median']}
json.dump(out, sys.stdout, indent=1)
