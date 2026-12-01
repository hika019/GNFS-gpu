"""CADO polynomial pair, exact raw certificates, resumable shard and sparse GPU path."""
import argparse, subprocess, tempfile, math, re
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('binary');p.add_argument('--cpu',action='store_true');args=p.parse_args()
binary=Path(args.binary)
if not binary.is_file():
    from python.runfiles import runfiles
    binary=Path(runfiles.Create().Rlocation(args.binary))
binary=binary.resolve()
def run(n,*opts,rc=0):
    cmd=[str(binary),str(n),*(['--cpu'] if args.cpu else ['--audit']),*map(str,opts)]
    r=subprocess.run(cmd,text=True,capture_output=True,timeout=180);print(r.stderr,end='');print(r.stdout,end='');assert r.returncode==rc,(cmd,r.returncode);return r

def factor(n,r):
    tag,a,b=r.stdout.strip().split();assert tag=='factor' and 1<int(a)<n and int(a)*int(b)==n

def isprime(n):
    return n>=2 and all(n%i for i in range(2,math.isqrt(n)+1))
with tempfile.TemporaryDirectory() as temp:
    temp=Path(temp)
    cases=[(10763,-13,2,[-5,3,-1,5]),(1014077,-25,2,[-3,5,-1,-5,3])]
    for n,y0,y1,c in cases:
        poly=temp/f'{n}.poly';poly.write_text(f'n: {n}\nY0: {y0}\nY1: {y1}\nskew: 1\n'+''.join(f'c{i}: {x}\n' for i,x in enumerate(c)))
        base=['--poly-file',poly,'--B',100,'--lp',300,'--width',256,'--height',32,'--tiles',32]
        factor(n,run(n,*base))
        out=temp/f'{n}.rels';opts=['--poly-file',poly,'--B',100,'--lp',300,'--width',64,'--height',16,'--sieve-only','--relation-dir',out,'--all']
        run(n,*opts,'--tiles',2)
        saved=(out/'tile-0.rels').read_bytes();time=(out/'tile-0.rels').stat().st_mtime_ns
        run(n,*opts,'--tiles',3)
        assert saved==(out/'tile-0.rels').read_bytes() and time==(out/'tile-0.rels').stat().st_mtime_ns
        count=0
        for shard in out.glob('tile-*.rels'):
            for line in shard.read_text().splitlines():
                if line.startswith('#'):continue
                ab,rf,af=line.split(':');a,b=map(int,ab.split(','));assert b>0 and math.gcd(a,b)==1
                for v,norm in [(rf,y1*a+y0*b),(af,sum(x*a**i*b**(len(c)-1-i) for i,x in enumerate(c)))]:
                    ps=[int(x,16) for x in v.split(',') if x];assert all(isprime(x) for x in ps);assert math.prod(ps)==abs(norm),(line,norm)
                count+=1
        assert count>0
        print(f'nonmonic degree {len(c)-1}: {count} exact raw relations + resume OK')
        run(n,*opts,'--tiles',3,'--height',17,rc=2)
    # Exercise sparse congruence path: step > 8*w and >= w*h/2, h>=64.
    # Force a >32-bit rational prime while preserving the common root modulo N.
    # The GPU audit also checks the unstaged certificate kernel's uint64 output.
    large_prime = 34359865769
    assert isprime(large_prime)
    wide_poly = temp / 'wide-prime.poly'
    wide_poly.write_text(f'n: 10763\nY0: {large_prime-4}\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
    wide_rels = temp / 'wide-prime'
    run(10763, '--poly-file', wide_poly, '--B', 100, '--lp', 1 << 40, '--rho', 1000,
        '--width', 8, '--height', 2, '--tiles', 1, '--all', '--sieve-only', '--relation-dir', wide_rels)
    line = next(s for s in (wide_rels / 'tile-0.rels').read_text().splitlines() if s.startswith('2,1:'))
    assert line == f'2,1:{large_prime:x}:25', line
    print('uint64 large-prime certificate survives CPU/GPU verification and raw export')
    # GPU mode uses --audit to compare the sparse kernel with the exhaustive CPU rows.
    out=temp/'sparse';r=run(100160063,'--B',10000,'--lp',20000,'--width',32,'--height',128,'--tiles',2,'--all','--sieve-only','--relation-dir',out)
    assert len(list(out.glob('tile-*.rels')))==2
    # Independent exact reference (trial division by every prime <= B, unbounded cofactor split)
    # on special-q tiles whose lattice has b<0 points: recall must stay >= 99%, and any
    # backend relation outside the exact set aborts the run.
    r=run(1000000016000000063,'--B',3000,'--lp',60000,'--width',512,'--height',256,'--q-min',3001,'--q-max',3200,'--tiles',3,'--sieve-only','--relation-dir',temp/'exact','--exact-audit')
    m=re.search(r'exact_audit total exact=(\d+) backend=(\d+) both=(\d+)',r.stderr);assert m and int(m[1])>100 and int(m[3])>=0.99*int(m[1]),m and m.group(0)
    print('exact audit:',m.group(0))
    # Cross the parallel factor-base segment boundary. The rational polynomial
    # is linear and monic, so it has exactly one root per prime power <= B.
    B=300000
    composite=bytearray(B+1)
    for prime in range(2,math.isqrt(B)+1):
        if not composite[prime]:
            composite[prime*prime:B+1:prime]=b'\1'*((B-prime*prime)//prime+1)
    expected=0
    for prime in range(2,B+1):
        if not composite[prime]:
            power=prime
            while power<=B:
                expected+=1
                power*=prime
    r=run(100160063,'--B',B,'--lp',600000,'--width',8,'--height',8,'--tiles',1,
          '--all','--sieve-only','--relation-dir',temp/'parallel-fb')
    assert int(re.search(r'factor base: rational=(\d+)',r.stderr)[1])==expected
    print('parallel factor base: independent prime-power root count OK')
    # Duplicate suppression: special-q below B, so many relations are found by several
    # special-q.  The suppressed output must hold every distinct relation exactly once.
    def keys(directory):
        out=[]
        for f in sorted(directory.glob('tile-*.rels')):
            out+=[line.split(':',1)[0] for line in f.read_text().splitlines() if line and not line.startswith('#')]
        return out
    dup=['--B',3000,'--lp',60000,'--width',256,'--height',128,'--q-min',1000,'--q-max',1400,'--tiles',24,'--sieve-only']
    import os
    env=dict(os.environ,GNFS_KEEP_DUPLICATES='1')
    cmd=[str(binary),'1000000016000000063',*(['--cpu'] if args.cpu else []),*map(str,dup)]
    kept=subprocess.run(cmd+['--relation-dir',str(temp/'dup-keep')],text=True,capture_output=True,timeout=180,env=env);assert kept.returncode==0,kept.stderr
    r=run(1000000016000000063,*dup,'--relation-dir',temp/'dup-on')
    a,b=keys(temp/'dup-keep'),keys(temp/'dup-on');skipped=int(re.search(r'duplicates_skipped=(\d+)',r.stderr)[1])
    assert len(a)>len(set(a)) and len(b)==len(set(b)) and set(a)==set(b) and skipped==len(a)-len(b),(len(a),len(set(a)),len(b),skipped)
    print(f'duplicate suppression: {len(a)} raw -> {len(b)} unique, {skipped} skipped, no loss')
print('advanced integration tests OK')
