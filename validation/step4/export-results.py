from pathlib import Path
import csv,hashlib,json,shutil,sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from tools.timing_study import certificates
data=root/'out/step4';dest=root/'validation/step4';dest.mkdir(parents=True,exist_ok=True)
study=json.loads((data/'s3-sampled-final/study.json').read_text())
first=json.loads((data/'s3-sampled-final/round-1-cold-off/bench.json').read_text())
keep=('process_wall_seconds','wall_seconds','nvrtc_compile_seconds','fb_seconds','peak_rss_bytes',
      'verify_seconds','commit_seconds','queue_wait_seconds','host_other_seconds','gpu_event_sum_ms',
      'gpu_estimated_sum_ms','gpu_sample_max_ms','gpu_timing_samples','gpu_timing_dropped',
      'gpu_memory_requested_peak','gpu_memory_reserved_peak','gpu_memory_h2d_bytes','gpu_memory_d2h_bytes',
      'unique_relations_per_second')
result=dict(source_commit=first['manifest']['git_commit'],manifest=first['manifest'],
    note='GPU utilization was nonzero before runs; no idle-machine or speedup claim. Work sums overlap across streams.',
    source_sha256={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in
      ['src/driver.hpp','src/kernel_timing.hpp','src/gpu.cpp','src/main.cpp','tools/bench.py','tools/timing_study.py']},
    sampled_study={k:study[k] for k in ['sample_every','overhead','identical_relations_and_certificates',
                                      'complete_timing_samples','overhead_target_met']})
result['sampled_study']['groups']={g:{k:v for k,v in stats.items() if k in keep or k.startswith('gpu_stage_')}
                                 for g,stats in study['groups'].items()}
result['sampled_study']['identity']={k:study['runs'][0][k] for k in ['tiles','raw_relations','unique_relations',
                                                              'unique_sha256','certificate_sha256']}
result['sampled_study']['all_run_manifests_clean']=all(not json.loads(p.read_text())['manifest']['git_dirty']
    for p in (data/'s3-sampled-final').glob('*/bench.json'))
rows=[]
for case in ('s3-full-distribution','wide128-full'):
    d=json.loads((data/case/'bench.json').read_text());runs=d['runs']
    result[case]=dict(manifest=d['manifest'],stats={k:v for k,v in d['stats'].items() if k in keep or k.startswith('gpu_stage_')},
        identical_relations=len({r['unique_sha256'] for r in runs})==1,
        complete_samples=all(r['gpu_timing_pending']==0 and r['gpu_timing_dropped']==0 for r in runs),
        raw_relations=runs[0]['raw_relations'],unique_relations=runs[0]['unique_relations'])
    certs=[certificates(data/case/f'run-{i}/rels') for i in range(1,4)]
    result[case]['identical_certificates']=len(set(certs))==1
    result[case]['certificate_sha256']=certs[0]
    longest=max(k['max_ms'] for r in runs for k in r['kernel_times'])
    result[case]['dispatch_observation']=dict(observed_max_ms=longest,
        largest_per_kernel_p99_upper_ms=max(k['p99_upper_ms'] for r in runs for k in r['kernel_times']),
        provisional_250ms_exceeded=longest>250, thirty_minute_test_performed=False)
    for r in runs:
        rows.extend(dict(case=case,run=r['run'],**k) for k in r['kernel_times'])
    if case=='s3-full-distribution':
        result[case]['identity_matches_sampled_study']=all(r['unique_sha256']==study['runs'][0]['unique_sha256'] for r in runs) and all(c==study['runs'][0]['certificate_sha256'] for c in certs)
        assert result[case]['identity_matches_sampled_study']
        result[case]['native_wall_overhead_vs_sampled_off']=d['stats']['wall_seconds']['median']/study['groups']['warm-off']['wall_seconds']['median']-1
    else:
        expected=json.loads((data/'wide128.json').read_text())['expected_relation']
        result[case]['expected_certificate_in_every_run']=all(expected in (data/case/f'run-{i}/rels/tile-0.rels').read_text() for i in range(1,4))
        assert result[case]['expected_certificate_in_every_run']
        assert all(r['progress_cpu_cofactor_sides']==0 for r in runs)
    shutil.copyfile(data/case/'run-1/stderr.log',dest/(case+'.log'))
(dest/'results.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
with (dest/'kernel-distributions.csv').open('w',newline='',encoding='utf-8') as output:
    writer=csv.DictWriter(output,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
shutil.copyfile(data/'s3-sampled-final/study.csv',dest/'sampled-runs.csv')
for name in ['wide128.json','wide128.poly','make-wide-fixture.py']:
    shutil.copyfile(data/name,dest/name)
print('exported',len(rows),'kernel distributions; full-mode overhead',result['s3-full-distribution']['native_wall_overhead_vs_sampled_off'])
