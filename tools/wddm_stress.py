"""Bounded Windows GPU stress: power traces, concurrent workloads and certificates.

Runs a long S3 batch and a known 128-bit residual, separately then concurrently.
An absolute UTC deadline bounds ALL launches and kills only this runner's children.
Does not change TDR settings or stop other applications.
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

N = '114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541'


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def gpu_index():
    """nvidia-smi index for the ordinal gnfs_native reads from GNFS_GPU_DEVICE (default 0)."""
    value = os.environ.get('GNFS_GPU_DEVICE', '0')
    if not (value.isascii() and value.isdigit()):
        raise ValueError('GNFS_GPU_DEVICE must be a nonnegative integer')
    return str(int(value))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--poly', type=Path, required=True)
    parser.add_argument('--wide-poly', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--deadline-utc', required=True)
    parser.add_argument('--dispatch-profile', choices=('auto','bounded','throughput'), default='auto')
    parser.add_argument('--solo-seconds', type=int, default=60)
    parser.add_argument('--mixed-seconds', type=int, default=1860)
    args = parser.parse_args(argv)
    deadline = dt.datetime.fromisoformat(args.deadline_utc).timestamp()
    if deadline <= time.time() or args.solo_seconds < 1 or args.mixed_seconds < 1:
        parser.error('future UTC deadline and positive durations required')
    try:
        device = gpu_index()
    except ValueError as error:
        parser.error(str(error))
    binary, poly, wide_poly = args.binary.resolve(), args.poly.resolve(), args.wide_poly.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, GNFS_KERNEL_TIMING='1', GNFS_KERNEL_SAMPLE_EVERY='1',
               GNFS_NVRTC_CACHE=str(args.cache.resolve()), CUDA_CACHE_DISABLE='1')
    env.pop('GNFS_PROFILE', None)
    env.pop('GNFS_NVRTC', None)
    common = [str(binary)]
    workloads = {
        's3': common + [N, '--poly-file', str(poly), '--B', '6000000', '--lp', '268435456',
                       '--k', '2', '--width', '8192', '--height', '4096', '--q-min', '1000000',
                       '--q-max', '1003000', '--q-tiles', '8', '--tiles', '1760', '--log-every', '100'],
        'wide128': common + ['10763', '--poly-file', str(wide_poly), '--B', '100', '--width', '8',
                            '--height', '1', '--tiles', '1', '--all', '--rho', '1048576',
                            '--curves', '8', '--ecm-b1', '2000', '--lpb0', '39', '--lpb1', '39', '--k', '4']}
    for command in workloads.values():
        command += ['--gpu-dispatch-profile', args.dispatch_profile]
    result = dict(start_utc=utc(), deadline_utc=args.deadline_utc, workloads=workloads,
                  manifest=bench.manifest(Path.cwd(), [str(binary)], 'bounded-wddm-stress'),
                  binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                  expected_relation='2,1:8000000b,80000407,800007d1,4000e58bb:25',
                  phases=[], completed_runs=0, failed=False, deadline_reached=False, sampled_gpu=device)
    identities, active, serial = {}, {}, 0
    sampler = None
    trace = (output/'gpu.csv').open('wb')
    try:
        sampler = subprocess.Popen(['nvidia-smi', '-i', device,
            '--query-gpu=timestamp,power.draw,power.limit,utilization.gpu,utilization.memory,clocks.current.sm,clocks.current.memory,temperature.gpu,memory.used,pstate',
            '--format=csv', '-l', '1'], stdout=trace, stderr=subprocess.STDOUT)
        with (output/'runs.jsonl').open('w', encoding='utf-8') as records:
            for name, enabled, seconds in [('s3-solo',('s3',),args.solo_seconds),
                    ('wide-solo',('wide128',),args.solo_seconds), ('mixed',('s3','wide128'),args.mixed_seconds)]:
                phase = dict(name=name, start_utc=utc(), requested_seconds=seconds)
                result['phases'].append(phase)
                stop_launches = min(time.monotonic()+seconds, time.monotonic()+deadline-time.time())
                while True:
                    now = time.monotonic()
                    if time.time() >= deadline:
                        result['deadline_reached'] = True
                        break
                    if now < stop_launches and not result['failed']:
                        for kind in enabled:
                            if kind in active:
                                continue
                            serial += 1
                            folder = output/f'{serial:06d}-{kind}'
                            folder.mkdir()
                            log = (folder/'stderr.log').open('wb')
                            stdout = (folder/'stdout.txt').open('wb')
                            command = workloads[kind]+['--relation-dir',str(folder/'rels')]
                            proc = subprocess.Popen(command,stdout=stdout,stderr=log,env=env)
                            active[kind] = (proc,folder,log,stdout,time.monotonic(),utc())
                    for kind, state in list(active.items()):
                        proc,folder,log,stdout,began,stamp = state
                        if proc.poll() is None:
                            continue
                        peak = bench.peak_rss(proc)
                        log.close();stdout.close()
                        record = dict(kind=kind, phase=name, start_utc=stamp, end_utc=utc(),
                                      process_wall_seconds=time.monotonic()-began, exit_code=proc.returncode,
                                      peak_rss_bytes=peak, folder=str(folder.relative_to(output)))
                        record.update(bench.parse_log((folder/'stderr.log').read_text(errors='replace')))
                        if proc.returncode==0:
                            record['certificate_sha256']=certificates(folder/'rels')
                            identity=record['certificate_sha256']
                            record['certificate_matches']=identities.setdefault(kind,identity)==identity
                            record['expected_certificate_present'] = kind!='wide128' or result['expected_relation'] in (folder/'rels/tile-0.rels').read_text()
                            record['complete_samples']=record.get('gpu_timing_pending')==0 and record.get('gpu_timing_dropped')==0
                            if not all(record[k] for k in ('certificate_matches','expected_certificate_present','complete_samples')):
                                result['failed']=True
                        else:
                            result['failed']=True
                        records.write(json.dumps(record)+'\n');records.flush()
                        result['completed_runs']+=1
                        del active[kind]
                    result['active_pids']={k:v[0].pid for k,v in active.items()}
                    (output/'status.json').write_text(json.dumps(result,indent=2)+'\n')
                    if (time.monotonic()>=stop_launches or result['failed']) and not active:
                        break
                    time.sleep(.1)
                phase['end_utc']=utc()
                if result['deadline_reached'] or result['failed']:
                    break
    except BaseException as error:
        result['failed'] = True  # an aborted session must never read as a clean finish
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        for proc,folder,log,stdout,_,_ in active.values():
            if proc.poll() is None:
                proc.kill();proc.wait(timeout=15)
            log.close();stdout.close()
        if sampler is not None:
            sampler.terminate();sampler.wait(timeout=15)
            result['sampler_exit_code']=sampler.returncode
        trace.close()
        result['end_utc']=utc()
        result['active_pids']={}
        (output/'status.json').write_text(json.dumps(result,indent=2)+'\n')
    return 1 if result['failed'] or result['deadline_reached'] else 0


if __name__=='__main__':
    raise SystemExit(main())
