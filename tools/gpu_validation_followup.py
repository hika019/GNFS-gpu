"""After bounded stress, test interrupted-shard recovery and GPU pipeline depth.

All native processes have an absolute deadline. No driver reset is induced.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from tools import bench
from tools.timing_study import certificates
from tools.wddm_stress import gpu_index


def load_status(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stress-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--deadline-utc',required=True)
    args=p.parse_args(argv)
    deadline=dt.datetime.fromisoformat(args.deadline_utc).timestamp()
    try:
        device=gpu_index()
    except ValueError as error:
        p.error(str(error))
    stress=args.stress_dir.resolve();output=args.out.resolve()
    output.mkdir(parents=True,exist_ok=False)
    result=dict(deadline_utc=args.deadline_utc,runs=[],recovery={},complete=False,sampled_gpu=device)
    status={}
    while time.time()<deadline:
        status=load_status(stress/'status.json')
        if status.get('end_utc'):
            break
        time.sleep(1)
    if not status.get('end_utc') or status.get('failed') or status.get('deadline_reached'):
        result['skipped']='stress did not complete successfully before deadline'
        (output/'result.json').write_text(json.dumps(result,indent=2))
        return 2
    command=status['workloads']['s3']
    env=dict(os.environ,GNFS_KERNEL_TIMING='0',GNFS_GEOMETRIC_DEDUP='0',CUDA_CACHE_DISABLE='1')
    env.pop('GNFS_PROFILE',None);env.pop('GNFS_NVRTC',None)
    cache=Path(status['manifest']['argv'][0]).parent/'s3-sampled-final/warm-cache'
    env['GNFS_NVRTC_CACHE']=str(cache)
    reference=next(json.loads(x) for x in (stress/'runs.jsonl').read_text().splitlines()
                   if json.loads(x)['kind']=='s3' and json.loads(x)['exit_code']==0)
    result['reference_certificate_sha256']=reference['certificate_sha256']
    active=None;trace=None;sampler=None
    def save():
        (output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    def run(argv,folder):
        nonlocal active
        if deadline-time.time()<10:
            raise TimeoutError('GPU deadline reached before next run')
        folder.mkdir(parents=True,exist_ok=True)
        start=time.monotonic()
        with (folder/'stdout.txt').open('wb') as out,(folder/'stderr.log').open('wb') as err:
            active=subprocess.Popen(argv,stdout=out,stderr=err,env=env)
            try:
                rc=active.wait(timeout=min(180,deadline-time.time()))
            except BaseException:
                active.kill();active.wait(timeout=15);raise
            peak=bench.peak_rss(active)
            active=None
        metrics=bench.parse_log((folder/'stderr.log').read_text(errors='replace'))
        metrics.update(exit_code=rc,process_wall_seconds=time.monotonic()-start,peak_rss_bytes=peak)
        if rc:
            raise RuntimeError(f'native exit {rc}: {folder}')
        metrics['certificate_sha256']=certificates(folder/'rels')
        if metrics['certificate_sha256']!=reference['certificate_sha256']:
            raise RuntimeError('certificate mismatch against uninterrupted stress reference')
        return metrics
    try:
        trace=(output/'gpu.csv').open('wb')
        sampler=subprocess.Popen(['nvidia-smi','-i',device,
          '--query-gpu=timestamp,power.draw,utilization.gpu,utilization.memory,clocks.current.sm,clocks.current.memory,temperature.gpu,memory.used,pstate',
          '--format=csv','-l','1'],stdout=trace,stderr=subprocess.STDOUT)
        recovery=output/'recovery';recovery.mkdir()
        rels=recovery/'rels'
        argv=command+['--relation-dir',str(rels)]
        if deadline-time.time()<90:
            raise TimeoutError('insufficient GPU budget for recovery trial')
        with (recovery/'interrupted.log').open('wb') as log:
            active=subprocess.Popen(argv,stdout=log,stderr=subprocess.STDOUT,env=env)
            while active.poll() is None and time.time()<deadline:
                if len(list(rels.glob('tile-*.rels')))>=5:
                    active.kill();active.wait(timeout=15);break
                time.sleep(.01)
            if active.poll() is None:
                active.kill();active.wait(timeout=15)
            result['recovery']['interrupted_exit_code']=active.returncode
            active=None
        committed={f.name:(hashlib.sha256(f.read_bytes()).hexdigest(),f.stat().st_mtime_ns)
                   for f in rels.glob('tile-*.rels')}
        result['recovery']['committed_before_resume']=len(committed)
        if not 0<len(committed)<1760:
            raise RuntimeError('interruption fixture did not stop inside the search region')
        resumed=run(argv,recovery)
        result['recovery']['resume']=resumed
        result['recovery']['committed_shards_unchanged']=all(
            (hashlib.sha256((rels/name).read_bytes()).hexdigest(),(rels/name).stat().st_mtime_ns)==old
            for name,old in committed.items())
        if not result['recovery']['committed_shards_unchanged']:
            raise RuntimeError('resume rewrote a committed shard')
        save()
        for round_id in range(1,4):
            for depth in ((1,3,6) if round_id%2 else (6,3,1)):
                folder=output/f'round-{round_id}-inflight-{depth}'
                began=dt.datetime.now(dt.timezone.utc).isoformat()
                metrics=run(command+['--gpu-inflight',str(depth),'--relation-dir',str(folder/'rels')],folder)
                metrics.update(round=round_id,depth=depth,start_utc=began,
                               end_utc=dt.datetime.now(dt.timezone.utc).isoformat())
                result['runs'].append(metrics);save()
        result['groups']={str(depth):bench.summarize([r for r in result['runs'] if r['depth']==depth])
                          for depth in (1,3,6)}
        result['complete']=True
    except BaseException as error:
        result['error']=f'{type(error).__name__}: {error}'
    finally:
        if active is not None and active.poll() is None:
            active.kill();active.wait(timeout=15)
        if sampler is not None:
            sampler.terminate();sampler.wait(timeout=15)
        if trace is not None:
            trace.close()
        result['end_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
        save()
    return 0 if result['complete'] else 1


if __name__=='__main__':
    raise SystemExit(main())
