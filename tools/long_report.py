"""Summarize persistent-pool validation without summing repeated regions."""
import argparse
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics
from tools import bench

def span(values):
    return dict(n=len(values),min=min(values),median=statistics.median(values),max=max(values)) if values else None

def report(root):
    status=json.loads((root/'status.json').read_text())
    memory=[]
    pdh=[]
    if (root/'process-vram.csv').exists():
        with (root/'process-vram.csv').open(encoding='utf-8-sig') as f:
            pdh=list(csv.DictReader(f))
    for phase in status['phases']:
        if phase['kind']!='memory':continue
        folder=root/f"memory-{phase['streams']}"
        samples=[{k:bench.number(v) for k,v in bench.PAIR.findall(line)}
                 for line in (folder/'stdout.log').read_text().splitlines() if line.startswith('stress_sample ')]
        log=(folder/'stderr.log').read_text(errors='replace')
        pools=[];streams=set();peaks=[]
        for line in log.splitlines():
            if 'gpu_pool ' in line:pools.append({k:bench.number(v) for k,v in bench.PAIR.findall(line)})
            if 'gpu_pool_group ' in line:streams.add(dict(bench.PAIR.findall(line))['stream'])
            if 'gpu_memory ' in line:peaks.append({k:bench.number(v) for k,v in bench.PAIR.findall(line)})
        end_pool=next((p for p in reversed(pools) if 'budget' in p),{})
        budget=next((p['budget_bytes'] for p in pools if 'budget_bytes' in p),None)
        groups={}
        for shape in (0,1):
            for fallback in (0,1):
                subset=[s for s in samples if s['shape']==shape and s['fallback']==fallback]
                third=max(1,len(subset)//3)
                groups[f'shape-{shape}/fallback-{fallback}']=dict(batches=len(subset),
                    batch_seconds=span([s['batch_seconds'] for s in subset[1:]]),
                    reserved_first_third=span([s['reserved'] for s in subset[:third]]),
                    reserved_last_third=span([s['reserved'] for s in subset[-third:]]),
                    reports_per_repeated_region=sorted({s['reports'] for s in subset}))
        reference={}
        for f in folder.glob('reference-*.txt'):
            rows=f.read_text().splitlines()
            reference[f.stem]=dict(raw=len(rows),unique=len(set(rows)),sha256=hashlib.sha256(f.read_bytes()).hexdigest())
        accounting=[p for p in pools if 'current_reserved' in p]
        checks=dict(completed=phase.get('exit_code')==0,duration_at_least_30_minutes=bool(samples) and samples[-1]['elapsed_seconds']>=1800,
            all_four_patterns=all(v['batches']>0 for v in groups.values()),
            certificates_match=bool(samples) and all(s['certificates_match']==1 for s in samples),
            cross_stream_certificates_match=phase.get('cross_stream_certificates_match',False),
            actual_allocation_within_budget=bool(samples) and budget is not None and max(s['reserved_peak'] for s in samples)<=budget,
            accounting_consistent=bool(accounting) and all(p['current_reserved']==p['current_live_rounded']+p['free_cached'] and p['current_requested']<=p['current_live_rounded'] for p in accounting),
            drained_cache_within_watermark=bool(accounting) and all(p['free_cached']<=p['cache_limit'] for p in accounting))
        values=[int(row['dedicated_usage_bytes']) for row in pdh if row['kind']==f"memory-{phase['streams']}"]
        memory.append(dict(streams=phase['streams'],cuda_streams_observed=len(streams),start_utc=phase['start_utc'],end_utc=phase.get('end_utc'),
            wall_seconds=phase.get('wall_seconds'),batches=len(samples),patterns=groups,reference=reference,
            requested_peak=max((p.get('requested_peak',0) for p in peaks),default=0),
            live_rounded_peak=max((p.get('live_bucket_peak',0) for p in peaks),default=0),
            reserved_peak=max((s['reserved_peak'] for s in samples),default=0),budget_bytes=budget,
            final_pool=end_pool,pdh_dedicated_usage_bytes=span(values),checks=checks,passed=all(checks.values())))
    return dict(status=status,memory=memory,memory_passed=len(memory)==4 and all(m['passed'] for m in memory),
        note='Same fixed regions repeated; report counts are not accumulated as new factorization progress. Peak counters occur at different times; differences of peaks are not instantaneous fragmentation. PDH is sampled, not a guaranteed lifetime maximum.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();result=report(a.run_dir);a.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(memory_passed=result['memory_passed'],phases=[dict(streams=x['streams'],batches=x['batches'],passed=x['passed']) for x in result['memory']])))

if __name__=='__main__':main()
