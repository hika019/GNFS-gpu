"""Native tile regression: uint64 factors and a >64-bit four-prime residual."""
import argparse
import io
import json
import math
import re
from pathlib import Path
import subprocess
import tempfile
from python.runfiles import runfiles
from tools.finish import read_job, checked_shard, prepare

p=argparse.ArgumentParser()
p.add_argument('cpu')
p.add_argument('gpu')
a=p.parse_args()
def binary(value):
    path=Path(value)
    return str(path.resolve() if path.exists() else Path(runfiles.Create().Rlocation(value)).resolve())
def prime(n):
    if n<2:return False
    for p in (2,3,5,7,11,13,17,19,23,29,31,37):
        if n%p==0:return n==p
    d=n-1;s=0
    while d%2==0:d//=2;s+=1
    for base in (2,325,9375,28178,450775,9780504,1795265022):
        if base%n==0:continue
        x=pow(base,d,n)
        if x in (1,n-1):continue
        for _ in range(s-1):
            x=x*x%n
            if x==n-1:break
        else:return False
    return True
def next_prime(n):
    while not prime(n):n+=1
    return n
for digits in (100,129,200):
    settings=subprocess.run([binary(a.cpu),str(10**(digits-1)+3),'--settings'],capture_output=True,text=True,check=True)
    values=json.loads(settings.stdout)
    assert (values['mfb0'],values['mfb1'])==(128,128)
    assert values['k']==(2 if digits<=150 else 4)
for flag in ('--q','--q-min','--q-max'):
    result=subprocess.run([binary(a.cpu),'10763','--settings',flag,str(1<<63)],capture_output=True,text=True)
    assert result.returncode and 'special-q must be <= INT64_MAX' in result.stderr
settings=subprocess.run([binary(a.cpu),str(10**200+3),'--settings','--lpb0','35','--lpb1','36',
                         '--mfb0','99','--mfb1','108','--k','3'],capture_output=True,text=True,check=True)
assert json.loads(settings.stdout)['lp']==1<<36
with tempfile.TemporaryDirectory(prefix='native-wide-') as temp:
    root=Path(temp);n=10763
    small=[next_prime((1<<31)+offset) for offset in (1,1000,2000)]
    residue=(-9*pow(math.prod(small),-1,n))%n
    q=(1<<34)+((residue-(1<<34))%n)
    while not prime(q):q+=n
    expected=sorted([*small,q]);cofactor=math.prod(expected)
    assert cofactor.bit_length()==128 and max(expected).bit_length()>32
    poly=root/'test.poly'
    poly.write_text(f'n: {n}\nY0: {cofactor-4}\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
    common=[str(n),'--gpu-dispatch-profile','throughput','--poly-file',str(poly),'--B','100','--width','8','--height','1',
            '--tiles','1','--all','--sieve-only','--rho',str(1<<20),'--curves','8','--ecm-b1','2000']
    target='2,1:'+','.join(f'{p:x}' for p in expected)+':25'
    for name,path,cpu in (('cpu',a.cpu,True),('gpu',a.gpu,False)):
        directory=root/name
        cmd=[binary(path),*common,'--relation-dir',str(directory),
             '--lpb0','39','--lpb1','39','--k','4']
        if cpu:cmd+=['--cpu']
        result=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
        print(result.stderr);assert result.returncode==0,result.stderr
        if not cpu:
            assert re.search(r'cpu_cofactor_sides=0\b',result.stderr), result.stderr
        shard=directory/'tile-0.rels';before=shard.read_bytes(),shard.stat().st_mtime_ns
        rows=[s for s in shard.read_text().splitlines() if not s.startswith('#')]
        assert target in rows,(target,rows)
        for line in rows:
            ab,*sides=line.split(':');x,y=map(int,ab.split(','));assert math.gcd(x,y)==1 and y>0
            norms=(2*x+(cofactor-4)*y,-5*y**3+3*x*y*y-x*x*y+5*x**3)
            for text,norm in zip(sides,norms):
                factors=[int(t,16) for t in text.split(',') if t]
                assert all(prime(p) for p in factors) and math.prod(factors)==abs(norm)
        resumed=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
        assert resumed.returncode==0,resumed.stderr
        assert before==(shard.read_bytes(),shard.stat().st_mtime_ns)
        print(f'{name}: {cofactor.bit_length()}-bit cofactor -> uint64 prime certificates + exact norms + resume OK')
    directory=root/'old-bounds'
    result=subprocess.run([binary(a.gpu),*common,'--relation-dir',str(directory),'--lp',str(1<<31),
                           '--k','2','--mfb0','62','--mfb1','62'],capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    assert target not in (directory/'tile-0.rels').read_text().splitlines()
    print('Same native tile: old 31-bit/62-bit bounds miss the known relation; new bounds recover it.')
    # A 36-bit prime fits side 1's limit but must be rejected on side 0. This
    # checks the device's per-side policy, not just the host's wide fallback.
    narrow=root/'asymmetric.poly'
    narrow.write_text('n: 10763\nY0: 34359865765\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
    directory=root/'asymmetric'
    result=subprocess.run([binary(a.gpu),'10763','--poly-file',str(narrow),'--B','100',
                           '--width','8','--height','1','--tiles','1','--all','--sieve-only',
                           '--relation-dir',str(directory),'--lpb0','31','--lpb1','39',
                           '--mfb0','62','--mfb1','78','--k','2','--rho','1000'],
                          capture_output=True,text=True,timeout=30)
    assert result.returncode==0,result.stderr
    assert not any(s.startswith('2,1:') for s in (directory/'tile-0.rels').read_text().splitlines())
    print('GPU side-specific LP rejection and narrower large-input settings OK')
    # Above32-bit q AND root, including a prime near the signed64 boundary.
    # f(-2)=37*q, f(-3)=37*q-19 is divisible by N; skew puts (-2,1)
    # in the first lattice row. Its certificates must retain the full q.
    for start in ((1<<33),(1<<36),(1<<63)-10000000):
        residue=19*pow(37,-1,n)%n
        special=start+(residue-start)%n
        while not prime(special) or special%3!=2:special+=n
        assert (1<<32)<special<(1<<63)
        poly64=root/f'q{special}.poly'
        poly64.write_text(f'n: {n}\nY0: 3\nY1: 1\nc0: {37*special+8}\nc1: 0\nc2: 0\nc3: 1\nskew: {1<<63}\n')
        found=[]
        for name,path,cpu in (('cpu',a.cpu,True),('gpu',a.gpu,False)):
            directory=root/f'q{special}-{name}'
            cmd=[binary(path),str(n),'--poly-file',str(poly64),'--B','100','--width','1','--height','1',
                 '--tiles','1','--all','--sieve-only','--relation-dir',str(directory),
                 '--lpb0','39','--lpb1','63','--rho','1000']
            cmd+=['--q',str(special)] if start==(1<<33) else ['--q-min',str(special),'--q-max',str(special)]
            if cpu:cmd+=['--cpu']
            result=subprocess.run(cmd,capture_output=True,text=True,timeout=60)
            assert result.returncode==0,result.stderr
            rows=set()
            for shard in directory.glob('tile-*.rels'):
                rows.update(s for s in shard.read_text().splitlines() if not s.startswith('#'))
            assert f'-2,1::25,{special:x}' in rows,(special,name,rows,result.stderr)
            assert any(f'root={special-2} ' in s.read_text() for s in directory.glob('tile-*.rels'))
            assert str(special) in (directory/'manifest.txt').read_text()
            job=read_job(directory,poly64)
            for shard in directory.glob('tile-*.rels'):
                assert checked_shard(shard,job,io.BytesIO(),set(),True)['q']==special
            if not cpu:
                work=root/f'q{special}-imports';work.mkdir()
                reports,qnext=prepare(directory,work,job,threads=1,verify_relations=True)
                assert reports==1 and qnext==special+1
            before={s.name:s.read_bytes() for s in directory.glob('tile-*.rels')}
            resumed=subprocess.run(cmd,capture_output=True,text=True,timeout=30)
            assert resumed.returncode==0,resumed.stderr
            assert before=={s.name:s.read_bytes() for s in directory.glob('tile-*.rels')}
            found.append(rows)
        assert found[0]==found[1]
    print('64-bit special-q/root -> exact CPU/GPU certificates -> resume OK (through63 bits)')
