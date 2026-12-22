"""Run authorized memory/WDDM trials with an absolute deadline and owned children."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from tools import bench

def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--memory-binary',type=Path,required=True)
    p.add_argument('--native-binary',type=Path,required=True)
    p.add_argument('--poly',type=Path,required=True)
    p.add_argument('--deadline-utc',required=True)
    p.add_argument('--memory-seconds',type=int,default=1800)
    p.add_argument('--mixed-seconds',type=int,default=1860)
    args=p.parse_args()
    deadline=dt.datetime.fromisoformat(args.deadline_utc).timestamp()
    if deadline<=time.time() or min(args.memory_seconds,args.mixed_seconds)<1:
        p.error('future deadline and positive durations required')
    root=args.out.resolve();root.mkdir(parents=True,exist_ok=False)
    repo=Path(__file__).resolve().parents[1]
    env={k:v for k,v in os.environ.items() if not k.startswith('GNFS_')}
    env.update(PYTHONUTF8='1',GNFS_NVRTC_CACHE=str(root/'cache'),GNFS_GPU_DEVICE='0',
               PATH=r'C:\Windows\System32'+os.pathsep+env.get('PATH',''))
    binaries={k:v.resolve() for k,v in [('memory',args.memory_binary),('native',args.native_binary)]}
    status=dict(start_utc=utc(),deadline_utc=args.deadline_utc,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        source_dirty=bool(subprocess.check_output(['git','status','--porcelain'],text=True).strip()),
        binary_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in binaries.items()},
        phases=[],active_pids={},failed=False)
    for path in ['tests/memory_stress.cpp','tools/long_validation.py','BUILD.bazel']:
        shutil.copyfile(repo/path,root/('executed-'+Path(path).name))
    children=[]
    def save():
        (root/'status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf-8')
    def stop(proc):
        if proc.poll() is None:
            subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=0x08000000)
            proc.wait(timeout=15)
    def check_deadline():
        if time.time()>=deadline:raise TimeoutError('absolute validation deadline reached')
        if shutil.disk_usage(root).free<10*1024**3:raise RuntimeError('less than 10 GiB free disk')
    save()
    trace=(root/'gpu.csv').open('wb')
    sampler=subprocess.Popen([r'C:\Windows\System32\nvidia-smi.exe','-i','0',
        '--query-gpu=timestamp,power.draw,power.limit,utilization.gpu,utilization.memory,clocks.current.sm,clocks.current.memory,temperature.gpu,memory.used,pstate',
        '--format=csv','-l','1'],stdout=trace,stderr=subprocess.STDOUT,env=env,creationflags=0x08000000)
    children.append(sampler)
    pdh_log=(root/'pdh.log').open('wb')
    pdh=subprocess.Popen([r'C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe','-NoProfile','-ExecutionPolicy','Bypass','-File',str(repo/'tools/wddm_memory.ps1'),
        '-RunDirectory',str(root),'-DeadlineUtc',args.deadline_utc],stdout=pdh_log,stderr=subprocess.STDOUT,env=env,creationflags=0x08000000)
    children.append(pdh)
    references={}
    try:
        for streams in (1,2,4,6):
            check_deadline();folder=root/f'memory-{streams}';folder.mkdir()
            command=[str(binaries['memory']),str(folder),str(args.memory_seconds),str(streams),str(args.poly.resolve())]
            phase=dict(kind='memory',streams=streams,start_utc=utc(),command=command)
            status['phases'].append(phase);status['active_pids']={};save()
            with (folder/'stdout.log').open('wb') as out,(folder/'stderr.log').open('wb') as err:
                began=time.monotonic();proc=subprocess.Popen(command,stdout=out,stderr=err,env=env,creationflags=0x08000000);children.append(proc)
                status['active_pids']={f'memory-{streams}':proc.pid};save();last=0
                while proc.poll() is None:
                    check_deadline()
                    elapsed=time.monotonic()-began
                    if elapsed>args.memory_seconds+120:raise TimeoutError('memory phase exceeded duration plus 120-second drain allowance')
                    status['phase_elapsed_seconds']=elapsed
                    if elapsed-last>=60:
                        lines=(folder/'stdout.log').read_text(errors='replace').splitlines()
                        sample=next((x for x in reversed(lines) if x.startswith('stress_sample ')),None)
                        print(json.dumps(dict(utc=utc(),phase=f'memory-{streams}',elapsed_seconds=round(elapsed),sample=sample)),flush=True);last=elapsed
                    save();time.sleep(.5)
                phase.update(exit_code=proc.returncode,end_utc=utc(),wall_seconds=time.monotonic()-began)
            status['active_pids']={};save()
            if proc.returncode:raise RuntimeError(f'memory-{streams} failed with {proc.returncode}')
            samples=[dict(bench.PAIR.findall(x)) for x in (folder/'stdout.log').read_text().splitlines() if x.startswith('stress_sample ')]
            if not samples or float(samples[-1]['elapsed_seconds'])<args.memory_seconds:raise RuntimeError('incomplete memory duration')
            phase['samples']=len(samples)
            phase['reference_sha256']={f.stem:hashlib.sha256(f.read_bytes()).hexdigest() for f in folder.glob('reference-*.txt')}
            if not references:references=phase['reference_sha256']
            phase['cross_stream_certificates_match']=phase['reference_sha256']==references
            if not phase['cross_stream_certificates_match']:raise RuntimeError('cross-stream certificate mismatch')
            print(json.dumps(dict(utc=utc(),completed=f'memory-{streams}',wall_seconds=phase['wall_seconds'],samples=len(samples),certificates_match=True)),flush=True);save()
        check_deadline()
        wide=root/'wide128.poly';primes=[0x8000000b,0x80000407,0x800007d1,0x4000e58bb]
        import math
        wide.write_text(f'n: 10763\nY0: {math.prod(primes)-4}\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
        folder=root/'wddm';command=[sys.executable,'-X','utf8','-m','tools.wddm_stress','--binary',str(binaries['native']),
            '--poly',str(args.poly.resolve()),'--wide-poly',str(wide),'--cache',str(root/'cache'),'--out',str(folder),
            '--deadline-utc',args.deadline_utc,'--dispatch-profile','bounded','--solo-seconds','60','--mixed-seconds',str(args.mixed_seconds)]
        phase=dict(kind='wddm',start_utc=utc(),command=command);status['phases'].append(phase);save()
        with (root/'wddm-controller.log').open('wb') as log:
            proc=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT,cwd=repo,env=env,creationflags=0x08000000);children.append(proc);last=0
            while proc.poll() is None:
                check_deadline()
                try:
                    nested=json.loads((folder/'status.json').read_text());status['active_pids']=nested.get('active_pids',{})
                    if time.monotonic()-last>=60:
                        print(json.dumps(dict(utc=utc(),phase='wddm',completed_runs=nested['completed_runs'],active=nested.get('active_pids'),failed=nested['failed'])),flush=True);last=time.monotonic()
                except (FileNotFoundError,json.JSONDecodeError):pass
                save();time.sleep(.5)
            phase.update(exit_code=proc.returncode,end_utc=utc())
        if proc.returncode:raise RuntimeError(f'WDDM trial failed with {proc.returncode}')
        print(json.dumps(dict(utc=utc(),completed='wddm')),flush=True)
    except BaseException as error:
        status['failed']=True;status['error']=f'{type(error).__name__}: {error}'
        print(json.dumps(dict(utc=utc(),error=status['error'])),flush=True)
    finally:
        # Capture native children owned by wddm_stress before stopping the helper.
        try:
            nested=json.loads((root/'wddm/status.json').read_text())
            for owned in nested.get('active_pids',{}).values():
                # Only child PIDs reported by our own runner are eligible.
                subprocess.run(['taskkill','/PID',str(owned),'/T','/F'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=0x08000000)
        except (FileNotFoundError,json.JSONDecodeError):pass
        status['active_pids']={};status['end_utc']=utc();save()
        try:pdh.wait(timeout=4)
        except subprocess.TimeoutExpired:pass
        for proc in reversed(children):stop(proc)
        trace.close();pdh_log.close();save()
    return int(status['failed'])

if __name__=='__main__':
    raise SystemExit(main())
