"""Watchdog profile: bounded geometry, wide CPU fallback, telemetry and resume."""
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
    def run(name, profile, options, polynomial=poly, resume=False):
        folder = root/name
        command = [str(binary),'10763','--poly-file',str(polynomial),'--B','100',
                   '--sieve-only','--relation-dir',str(folder),'--gpu-dispatch-profile',profile] + options
        r = subprocess.run(command,env=env,capture_output=True,text=True,timeout=180)
        assert r.returncode == 0, (command,r.stderr)
        kernels = [{k:v for k,v in re.findall(r'(\w+)=(\S+)',line)}
                   for line in r.stderr.splitlines() if 'kernel_time ' in line]
        assert kernels and all(float(k['max_ms']) <= 1000 for k in kernels), r.stderr
        timing = re.search(r'kernel_timing (.*)',r.stderr)[1]
        assert 'sample_every=1 ' in timing and 'pending=0 ' in timing, timing
        assert all(k['dropped']=='0' for k in kernels), kernels
        rows = [x for f in sorted(folder.glob('tile-*.rels')) for x in f.read_text().splitlines() if not x.startswith('#')]
        if resume:
            before = {f.name:(f.read_bytes(),f.stat().st_mtime_ns) for f in folder.glob('tile-*.rels')}
            again = subprocess.run(command,env=env,capture_output=True,text=True,timeout=60)
            assert again.returncode==0,again.stderr
            assert before=={f.name:(f.read_bytes(),f.stat().st_mtime_ns) for f in folder.glob('tile-*.rels')}
        print(json.dumps(dict(name=name,profile=profile,kernels=kernels,
                             nvrtc_cache=re.search(r'nvrtc cache=(\S+)',r.stderr)[1],
                             wall_seconds=float(re.search(r'\bwall_seconds=([\d.]+)',r.stderr)[1]),
                             cpu_cofactor_sides=sum(map(int,re.findall(r'cpu_cofactor_sides=(\d+)',r.stderr))))),flush=True)
        return rows,r.stderr
    options = ['--width','8','--height','1','--tiles','1','--all','--rho','1048576',
               '--curves','8','--ecm-b1','2000','--lpb0','39','--lpb1','39','--k','4']
    reference,_ = run('wide-throughput','throughput',options)
    bounded,log = run('wide-bounded','bounded',options,resume=True)
    assert expected in bounded and bounded==reference
    assert 'kernel=cof_wide_split' not in log and 'kernel=cof_coop ' not in log
    assert re.search(r'cpu_cofactor_sides=[1-9]',log),log
    _,auto = run('wide-auto','auto',options)
    if 'watchdog=1 ' in auto:
        assert 'profile=bounded ' in auto and 'kernel=cof_pending_cpu ' in auto
    small = root/'small.poly'
    small.write_text('n: 10763\nY0: -13\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
    geometry = ['--width','2048','--height','1025','--tiles','1','--lp','300','--exact-audit']
    reference,_ = run('geometry-throughput','throughput',geometry,small)
    bounded,_ = run('geometry-bounded','bounded',geometry,small,resume=True)
    assert bounded==reference
    print('bounded/throughput certificates, 128-bit fallback, >1M-point splitting, auto watchdog selection and resume agree')
