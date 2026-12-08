"""Summarize completed/live bounded WDDM trials without treating GPU util as occupancy."""
import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
import statistics


def distribution(values):
    values=sorted(values)
    if not values:
        return None
    return dict(n=len(values),min=values[0],median=statistics.median(values),
                mean=statistics.mean(values),p95=values[math.ceil(.95*len(values))-1],max=values[-1])


def read_records(path):
    records=[]
    with path.open(encoding='utf-8') as source:
        for line in source:
            if not line.endswith('\n'):
                break  # the live writer may be appending its final record
            records.append(json.loads(line))
    return records


def power_by_phase(path,phases,offset_hours):
    tz=dt.timezone(dt.timedelta(hours=offset_hours))
    result={}
    with path.open(encoding='utf-8') as source:
        rows=list(csv.DictReader(source))
    for phase in phases:
        start=dt.datetime.fromisoformat(phase['start_utc'])
        end=dt.datetime.fromisoformat(phase['end_utc']) if phase.get('end_utc') else dt.datetime.now(dt.timezone.utc)
        selected=[]
        for raw in rows:
            row={k.strip().split(' [')[0]:v.strip() if v else '' for k,v in raw.items() if k}
            try:
                stamp=dt.datetime.strptime(row['timestamp'],'%Y/%m/%d %H:%M:%S.%f').replace(tzinfo=tz)
            except (ValueError,KeyError):
                continue
            if start<=stamp<=end:
                selected.append(row)
        metrics={}
        for field in ('power.draw','utilization.gpu','utilization.memory','clocks.current.sm',
                      'clocks.current.memory','temperature.gpu','memory.used'):
            values=[]
            for row in selected:
                try:
                    values.append(float(row[field].split()[0]))
                except (ValueError,KeyError,IndexError):
                    pass
            metrics[field]=distribution(values)
        result[phase['name']]=metrics
    return result


def summarize(status,records):
    groups={}
    for kind in sorted({r['kind'] for r in records}):
        for phase in sorted({r['phase'] for r in records if r['kind']==kind}):
            subset=[r for r in records if r['kind']==kind and r['phase']==phase]
            kernels={}
            for row in subset:
                for k in row.get('kernel_times',[]):
                    name=k['stage']+'/'+k['kernel']
                    s=kernels.setdefault(name,dict(launches=0,samples=0,dropped=0,sample_ms=0,max_ms=0,worst_run_p99_upper_ms=0,samples_over_250_ms_lower_bound=0))
                    for key in ('launches','samples','dropped','sample_ms'):
                        s[key]+=k[key]
                    s['max_ms']=max(s['max_ms'],k['max_ms'])
                    # A run maximum proves at least one such sample. Summing
                    # maxima cannot reconstruct an exact pooled percentile.
                    s['samples_over_250_ms_lower_bound']+=int(k['max_ms']>250)
                    s['worst_run_p99_upper_ms']=max(s['worst_run_p99_upper_ms'],k['p99_upper_ms'])
            groups[phase+'/'+kind]=dict(runs=len(subset),
                native_wall_seconds=distribution([r['wall_seconds'] for r in subset if r.get('wall_seconds') is not None]),
                process_wall_seconds=distribution([(dt.datetime.fromisoformat(r['end_utc'])-dt.datetime.fromisoformat(r['start_utc'])).total_seconds() for r in subset if r.get('start_utc') and r.get('end_utc')]),
                peak_process_working_set_bytes=max((r.get('peak_rss_bytes') or 0) for r in subset),
                kernels=kernels)
    mixed=next((p for p in status['phases'] if p['name']=='mixed'),None)
    duration=0
    if mixed and mixed.get('end_utc'):
        duration=(dt.datetime.fromisoformat(mixed['end_utc'])-dt.datetime.fromisoformat(mixed['start_utc'])).total_seconds()
    mixed_records=[r for r in records if r['phase']=='mixed']
    checks=dict(mixed_at_least_30_minutes=duration>=1800,
        both_workloads_completed={r['kind'] for r in mixed_records}>={'s3','wide128'},
        all_native_exits_zero=bool(records) and all(r['exit_code']==0 for r in records),
        all_certificates_match=bool(records) and all(r.get('certificate_matches',False) and r.get('expected_certificate_present',False) for r in records),
        no_missing_samples=bool(records) and all(r.get('complete_samples',False) and r.get('gpu_timing_samples',0)>0 and (r.get('gpu_timing_extra_syncs')==0 or (r.get('gpu_dispatch_profile')=='bounded' and isinstance(r.get('gpu_timing_extra_syncs'), int))) for r in records),
        dispatch_budget_met=bool(records) and all(r.get('kernel_times') and all(k.get('samples',0)>0 and k.get('p99_upper_ms',float('inf'))<=250 and k.get('max_ms',float('inf'))<=1000 for k in r['kernel_times']) for r in records),
        finished=bool(status.get('end_utc')),no_failure=not status['failed'],
        within_deadline=not status['deadline_reached'])
    return dict(groups=groups,mixed_seconds=duration,checks=checks,application_stress_passed=all(checks.values()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--gpu-utc-offset-hours',type=float,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    status=json.loads((args.run_dir/'status.json').read_text())
    records=read_records(args.run_dir/'runs.jsonl')
    result=summarize(status,records)
    result['status']=status
    result['power']=power_by_phase(args.run_dir/'gpu.csv',status['phases'],args.gpu_utc_offset_hours)
    result['gpu_timestamp_utc_offset_hours']=args.gpu_utc_offset_hours
    memory=args.run_dir/'process-vram.csv'
    if memory.exists():
        with memory.open(encoding='utf-8-sig') as source:
            samples=list(csv.DictReader(source))
        result['sampled_process_dedicated_usage_bytes']={kind:distribution([int(r['dedicated_usage_bytes']) for r in samples if r['kind']==kind])
            for kind in sorted({r['kind'] for r in samples})}
        result['process_memory_note']='PDH Dedicated Usage observed samples; not an exact lifetime/resident-VRAM upper bound; short-lived processes may be missed.'
    event_path=args.run_dir/'driver-events.json'
    if event_path.exists():
        events=json.loads(event_path.read_text(encoding='utf-8-sig'))
        result['driver_events']=events
        result['no_driver_events_in_queried_window']=bool(events['available'] and not events['events'] and not events['truncated'])
    result['tdr_settings_changed']=False
    args.out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
