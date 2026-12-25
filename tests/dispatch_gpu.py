"""Watchdog profile (#46): bounded geometry, checkpointed 128-bit cofactoring, FK chunking, telemetry and resume."""
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from python.runfiles import runfiles

binary = Path(sys.argv[1])
if not binary.is_file():
    binary = Path(runfiles.Create().Rlocation(sys.argv[1]))
binary = binary.resolve()
with tempfile.TemporaryDirectory(prefix='gnfs-dispatch-') as tmp:
    root = Path(tmp)
    env = {k:v for k,v in os.environ.items() if not k.startswith('GNFS_')}
    env.update(GNFS_NVRTC_CACHE=str(root/'cache'), GNFS_KERNEL_TIMING='1', GNFS_DISPATCH_MAX_POINTS='1048576')
    poly = root/'wide.poly'
    primes = [0x8000000b,0x80000407,0x800007d1,0x4000e58bb]
    poly.write_text(f'n: 10763\nY0: {math.prod(primes)-4}\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
    expected = '2,1:8000000b,80000407,800007d1,4000e58bb:25'
    def run(name, profile, options, polynomial=poly, B='100', resume=False, extra_env=None, check_budget=False):
        folder = root/name
        run_env = dict(env)
        if extra_env:
            run_env.update(extra_env)
        command = [str(binary),'10763','--poly-file',str(polynomial),'--B',str(B),
                   '--sieve-only','--relation-dir',str(folder),'--gpu-dispatch-profile',profile] + options
        r = subprocess.run(command,env=run_env,capture_output=True,text=True,timeout=180)
        assert r.returncode == 0, (command,r.stderr)
        kernels = [{k:v for k,v in re.findall(r'(\w+)=(\S+)',line)}
                   for line in r.stderr.splitlines() if 'kernel_time ' in line]
        assert kernels and all(float(k['max_ms']) <= 1000.0 for k in kernels), r.stderr
        if check_budget or profile == 'bounded':
            assert all(float(k['p99_upper_ms']) <= 250.0 and float(k['max_ms']) <= 1000.0 for k in kernels), (name, kernels, r.stderr)
        timing = re.search(r'kernel_timing (.*)',r.stderr)[1]
        assert 'sample_every=1 ' in timing and 'pending=0 ' in timing, timing
        assert all(k['dropped']=='0' for k in kernels), kernels
        rows = [x for f in sorted(folder.glob('tile-*.rels')) for x in f.read_text().splitlines() if not x.startswith('#')]
        if resume:
            before = {f.name:(f.read_bytes(),f.stat().st_mtime_ns) for f in folder.glob('tile-*.rels')}
            again = subprocess.run(command,env=run_env,capture_output=True,text=True,timeout=60)
            assert again.returncode==0,again.stderr
            assert before=={f.name:(f.read_bytes(),f.stat().st_mtime_ns) for f in folder.glob('tile-*.rels')}
        print(json.dumps(dict(name=name,profile=profile,kernels=kernels,
                             nvrtc_cache=re.search(r'nvrtc cache=(\S+)',r.stderr)[1],
                             wall_seconds=float(re.search(r'\bwall_seconds=([\d.]+)',r.stderr)[1]),
                             cpu_cofactor_sides=sum(map(int,re.findall(r'cpu_cofactor_sides=(\d+)',r.stderr))))),flush=True)
        return rows,r.stderr,kernels

    options = ['--width','8','--height','1','--tiles','1','--all','--rho','1048576',
               '--curves','8','--ecm-b1','2000','--lpb0','39','--lpb1','39','--k','4']

    # (a) wide-throughput vs wide-bounded (gpu-bounded default): checkpointed cof_wide_split <= 250ms p99, <= 1000ms max, resume intact.
    reference, _, _ = run('wide-throughput','throughput',options)
    bounded, log, bounded_kernels = run('wide-bounded','bounded',options,resume=True,check_budget=True)
    assert expected in bounded and bounded==reference
    assert 'cofactor=gpu-bounded ' in log, log
    wide_kernels = [k for k in bounded_kernels if k['kernel'].startswith('cof_wide_split')]
    assert wide_kernels and sum(int(k['launches']) for k in wide_kernels) >= 2, (bounded_kernels, log)
    assert any(k['kernel'].endswith('_sliced') for k in wide_kernels), (bounded_kernels, log)
    assert all(float(k['p99_upper_ms']) <= 250.0 and float(k['max_ms']) <= 1000.0 for k in bounded_kernels), bounded_kernels

    # (b) wide-bounded-cpu-optout: GNFS_DISPATCH_COF_MAX_CHUNKS=0 skips GPU cof_wide_split and hands off to CPU cleanly.
    optout, optout_log, optout_kernels = run(
        'wide-bounded-cpu-optout', 'bounded', options,
        extra_env={'GNFS_DISPATCH_COF_MAX_CHUNKS': '0'},
        check_budget=True,
    )
    assert expected in optout and optout==reference
    assert all(not k['kernel'].startswith('cof_wide_split') for k in optout_kernels), optout_log
    assert sum(map(int, re.findall(r'cpu_cofactor_sides=(\d+)', optout_log))) >= 1, optout_log

    # (c) wide-auto: watchdog=1 auto-selects profile=bounded with p99_upper_ms <= 250.0.
    auto_rows, auto_log, auto_kernels = run('wide-auto','auto',options)
    assert expected in auto_rows and auto_rows==reference
    if 'watchdog=1 ' in auto_log:
        assert 'profile=bounded ' in auto_log, auto_log
        assert all(float(k['p99_upper_ms']) <= 250.0 and float(k['max_ms']) <= 1000.0 for k in auto_kernels), auto_kernels

    # (d) geometry-throughput vs geometry-bounded (>1M points splitting with --exact-audit + resume).
    small = root/'small.poly'
    small.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
    geometry = ['--width','2048','--height','1025','--tiles','1','--lp','300','--exact-audit']
    geo_ref, _, _ = run('geometry-throughput','throughput',geometry,small)
    geo_bounded, _, geo_kernels = run('geometry-bounded','bounded',geometry,small,resume=True,check_budget=True)
    assert geo_bounded==geo_ref
    assert all(float(k['p99_upper_ms']) <= 250.0 and float(k['max_ms']) <= 1000.0 for k in geo_kernels), geo_kernels

    # (e) High-density FK test: GNFS_DISPATCH_FK_MAX_TASKS=1024 chunks FK/bucket_walk with bit-identical relations and p99 <= 250ms.
    fk_options = ['--width','4096','--height','4','--tiles','1','--lp','200000']
    fk_ref, _, fk_ref_kernels = run('fk-throughput','throughput',fk_options,small,B='200000')
    fk_bounded, fk_log, fk_kernels = run(
        'fk-bounded','bounded',fk_options,small,B='200000',
        extra_env={'GNFS_DISPATCH_FK_MAX_TASKS': '1024'},
        check_budget=True,
    )
    assert len(fk_ref) > 0 and fk_bounded==fk_ref
    assert all(float(k['p99_upper_ms']) <= 250.0 and float(k['max_ms']) <= 1000.0 for k in fk_kernels), fk_kernels
    fk_kernel_names = {'bucket_walk','bucket_walk_count','bucket_walk_emit','bucket_walk_fk','bucket_walk_fk_coarse','bucket_walk_fk_count','bucket_walk_fk_emit','walk_fk','walk_fk_fast','walk_fk_rare','fk_scatter'}
    fk_ref_launches = sum(int(k['launches']) for k in fk_ref_kernels if k['kernel'] in fk_kernel_names)
    fk_bounded_launches = sum(int(k['launches']) for k in fk_kernels if k['kernel'] in fk_kernel_names)
    assert fk_ref_launches >= 1 and fk_bounded_launches > fk_ref_launches, (fk_ref_kernels, fk_kernels, fk_log)

    # (f) Issue #90: default bounded mode without GNFS_KERNEL_TIMING uses guarded timing (no per-launch overhead) and preserves certificates.
    guarded_env = {k: v for k, v in env.items() if k != 'GNFS_KERNEL_TIMING'}
    guarded_dir = root/'wide-bounded-guarded'
    guarded_cmd = [str(binary),'10763','--poly-file',str(poly),'--B','100','--sieve-only',
                   '--relation-dir',str(guarded_dir),'--gpu-dispatch-profile','bounded'] + options
    gr = subprocess.run(guarded_cmd, env=guarded_env, capture_output=True, text=True, timeout=180)
    assert gr.returncode == 0, (guarded_cmd, gr.stderr)
    assert 'profile=bounded ' in gr.stderr and 'timing=guarded ' in gr.stderr, gr.stderr
    assert 'kernel_timing ' not in gr.stderr, gr.stderr
    guarded_rows = [x for f in sorted(guarded_dir.glob('tile-*.rels')) for x in f.read_text().splitlines() if not x.startswith('#')]
    assert expected in guarded_rows and guarded_rows == reference

    # (g) Issue #25: bounded device-control max_jobs cap hands unlaunched work safely to CPU with zero drops.
    cap_rows, cap_log, cap_kernels = run(
        'wide-bounded-dev-cap', 'bounded', options,
        extra_env={'GNFS_DISPATCH_COF_MAX_JOBS': '2', 'GNFS_DISPATCH_WIDE_COF_MAX_JOBS': '1'},
        check_budget=True,
    )
    assert expected in cap_rows and cap_rows == reference, (cap_rows, reference)
    assert all(float(k['p99_upper_ms']) <= 250.0 and float(k['max_ms']) <= 1000.0 for k in cap_kernels), cap_kernels

    print('bounded/throughput certificates, checkpointed 128-bit GPU slices, CPU opt-out, >1M-point splitting, FK chunking, device-control bounded cap handoff, auto watchdog selection and resume agree')
