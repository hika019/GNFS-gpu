"""Fresh-polynomial, fresh-directory old/new factorization comparison.

This controller refuses to start while the preceding stress trial is active.
No stored polynomial, seed polynomial or known factor is accepted as input.
"""
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tools import bench,polyselect

def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--n',required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--after-stress-dir',type=Path,required=True)
    p.add_argument('--old-cli',type=Path,required=True)
    p.add_argument('--new-cli',type=Path,required=True)
    p.add_argument('--old-native',type=Path,required=True)
    p.add_argument('--new-native',type=Path,required=True)
    p.add_argument('--old-source',type=Path,required=True)
    p.add_argument('--new-source',type=Path,required=True)
    p.add_argument('--poly-seconds',type=int,default=300)
    p.add_argument('--threads',type=int,default=20)
    p.add_argument('--resume-prepared',action='store_true',help='resume this task\'s freshly selected polynomial before either factorization started')
    args=p.parse_args()
    stress=json.loads((args.after_stress_dir/'status.json').read_text(encoding='utf-8-sig'))
    if not stress.get('end_utc') or (stress.get('failed') and not stress.get('interrupted_by_user')):
        p.error('stress must have completed or been explicitly stopped by the user before factorization begins')
    n=int(args.n)
    if n<4 or args.poly_seconds<1 or args.threads<1:p.error('positive N, duration and threads required')
    root=args.out.resolve();root.mkdir(parents=True,exist_ok=args.resume_prepared)
    prepared=None
    if args.resume_prepared:
        prepared=json.loads((root/'status.json').read_text(encoding='utf-8-sig'))
        if prepared.get('runs') or prepared['n']!=str(n):
            p.error('prepared resume requires matching N and no factorization runs')
        common=root/'fresh-selected.poly'
        selection=json.loads((root/'selection/selection.json').read_text())
        if selection['seed_sha256'] is not None or selection['size_log_reused'] or hashlib.sha256(common.read_bytes()).hexdigest()!=prepared['polynomial_sha256']:
            p.error('prepared fresh polynomial provenance mismatch')
    pairs=[('old',args.old_cli.resolve(),args.old_native.resolve(),args.old_source.resolve()),
           ('new',args.new_cli.resolve(),args.new_native.resolve(),args.new_source.resolve())]
    env={k:v for k,v in os.environ.items() if not k.startswith(('GNFS_', 'RUNFILES_')) and k not in ('JAVA_RUNFILES', 'PYTHON_RUNFILES')}
    env.update(PYTHONUTF8='1',GNFS_GPU_DEVICE='0',CUDA_CACHE_DISABLE='1')
    state=dict(start_utc=utc(),n=str(n),polynomial_policy='fresh selection, no seed, no reused size log; identical newly generated pair for both versions',
        stress_directory=str(args.after_stress_dir.resolve()),runs=[],complete=False,failed=False,
        forbidden_polynomial_used=False,threads=args.threads)
    def save():
        (root/'status.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
    def probe(command,folder):
        r=subprocess.run(command,capture_output=True,text=True,env=env)
        (folder/'plan.stdout').write_text(r.stdout,encoding='utf-8');(folder/'plan.stderr').write_text(r.stderr,encoding='utf-8')
        if r.returncode:raise RuntimeError(f'polynomial validation failed: {command[0]}')
    save();active=None;sampler=None;trace=None
    try:
        options=['--B','6000000','--lp','268435456','--k','2','--width','8192','--height','4096',
                 '--q-min','25000','--q-max','268435456','--q-tiles','1','--power','6000000',
                 '--rho','131072','--curves','4','--ecm-b1','100','--ecm-b2','0','--gpu-inflight','6']
        settings=json.loads(subprocess.check_output([str(pairs[1][2]),str(n),*options,'--settings'],text=True,env=env))
        state.update(sieve_options=options,settings=settings,polynomial_start_utc=utc());save()
        before=time.monotonic()
        # The selection directory is new. No existing RSA polynomial is read,
        # seeded or cached, and no comparison factor has been computed yet.
        if prepared:
            if prepared['settings']!=settings:raise RuntimeError('prepared settings mismatch')
            state.update({key:prepared[key] for key in ('polynomial_seconds','polynomial_start_utc','polynomial_end_utc','polynomial','polynomial_sha256')})
            state['preparation_errors']=[prepared.get('error')]
        else:
            selected=polyselect.select(n,root/'selection',settings,pairs[1][2],image='cado-nfs-local',
                                       threads=args.threads,seconds=args.poly_seconds,seed=None,reuse_size_log=None)
            common=root/'fresh-selected.poly';shutil.copyfile(selected,common)
            state.update(polynomial_seconds=time.monotonic()-before,polynomial_end_utc=utc(),
                         polynomial=str(common),polynomial_sha256=hashlib.sha256(common.read_bytes()).hexdigest())
        selection=json.loads((root/'selection/selection.json').read_text())
        if selection['seed_sha256'] is not None or selection['size_log_reused']:
            raise RuntimeError('fresh polynomial policy violated')
        save();print(json.dumps(dict(utc=utc(),stage='fresh-polynomial-selected',seconds=state['polynomial_seconds'],sha256=state['polynomial_sha256'])),flush=True)
        for name,cli,native,source in pairs:
            folder=root/name;folder.mkdir(exist_ok=args.resume_prepared)
            probe([str(native),str(n),'--poly-file',str(common),*options,'--plan'],folder)
        trace=(root/'gpu.csv').open('wb')
        sampler=subprocess.Popen([r'C:\Windows\System32\nvidia-smi.exe','-i','0',
            '--query-gpu=timestamp,power.draw,power.limit,utilization.gpu,utilization.memory,temperature.gpu,memory.used,pstate',
            '--format=csv','-l','1'],stdout=trace,stderr=subprocess.STDOUT,creationflags=0x08000000)
        for name,cli,native,source in pairs:
            folder=root/name;relations=folder/'relations';work=folder/'work'
            if relations.exists() or work.exists():raise RuntimeError('comparison directories must start empty')
            run_env=dict(env,GNFS_NVRTC_CACHE=str(folder/'cold-cache'),BUILD_WORKING_DIRECTORY=str(source))
            command=[str(cli),str(n),'--poly-file',str(common),'--relation-dir',str(relations),'--work-dir',str(work),
                     '--threads',str(args.threads),'--tiles','10000','--log-every','1000',*options]
            record=dict(name=name,start_utc=utc(),command=command,source_commit=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
                        cli_sha256=hashlib.sha256(cli.read_bytes()).hexdigest(),native_sha256=hashlib.sha256(native.read_bytes()).hexdigest())
            state['runs'].append(record);save();began=time.monotonic();last=0
            with (folder/'stdout.log').open('wb') as out,(folder/'stderr.log').open('wb') as err:
                active=subprocess.Popen(command,stdout=out,stderr=err,cwd=source,env=run_env,creationflags=0x08000000)
                state['active_pid']=active.pid;save()
                while active.poll() is None:
                    if shutil.disk_usage(root).free<10*1024**3:raise RuntimeError('less than 10 GiB free disk')
                    elapsed=time.monotonic()-began
                    if elapsed-last>=60:
                        text=(folder/'stderr.log').read_text(errors='replace')
                        lines=text.splitlines();tail=lines[-1] if lines else ''
                        print(json.dumps(dict(utc=utc(),run=name,elapsed_seconds=round(elapsed),last_log=tail)),flush=True);last=elapsed
                    state['active_elapsed_seconds']=elapsed;save();time.sleep(1)
                record.update(exit_code=active.returncode,wall_seconds=time.monotonic()-began,end_utc=utc(),
                              launcher_peak_rss_bytes=bench.peak_rss(active))
                active=None;state.pop('active_pid',None)
            path=work/'factors.json'
            if record['exit_code'] or not path.is_file():
                record['factors_verified']=False;state['failed']=True;save()
                raise RuntimeError(f'{name} did not finish factorization: exit {record["exit_code"]}')
            result=json.loads(path.read_text());factors=list(map(int,result['factors']))
            if int(result['n'])!=n or not factors or not all(1<x<n for x in factors) or math.prod(factors)!=n:
                raise RuntimeError(f'{name}: independent factor product check failed')
            record.update(factors=list(map(str,sorted(factors))),factors_verified=True,
                          verified_utc=utc(),
                          total_with_shared_selection_seconds=record['wall_seconds']+state['polynomial_seconds'])
            print(json.dumps(dict(utc=utc(),completed=name,wall_seconds=record['wall_seconds'],factors_verified=True)),flush=True);save()
        state['factors_match']=state['runs'][0]['factors']==state['runs'][1]['factors']
        if not state['factors_match']:raise RuntimeError('factor sets differ')
        state['complete']=True
    except BaseException as error:
        state['failed']=True;state['error']=f'{type(error).__name__}: {error}'
        print(json.dumps(dict(utc=utc(),error=state['error'])),flush=True)
    finally:
        if active is not None and active.poll() is None:
            subprocess.run([r'C:\Windows\System32\taskkill.exe','/PID',str(active.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=0x08000000)
            active.wait(timeout=15)
        if sampler is not None:
            sampler.terminate();sampler.wait(timeout=15)
        if trace is not None:trace.close()
        state['end_utc']=utc();state.pop('active_pid',None);save()
    return 0 if state['complete'] else 1

if __name__=='__main__':
    raise SystemExit(main())
