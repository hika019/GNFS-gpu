"""CADO polynomial pair, exact raw certificates, resumable shard and sparse GPU path."""
import argparse, subprocess, tempfile, math, re, os, random, hashlib
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('binary');p.add_argument('--cpu',action='store_true');args=p.parse_args()
binary=Path(args.binary)
if not binary.is_file():
    from python.runfiles import runfiles
    binary=Path(runfiles.Create().Rlocation(args.binary))
binary=binary.resolve()
def factor(n,r):
    tag,a,b=r.stdout.strip().split();assert tag=='factor' and 1<int(a)<n and int(a)*int(b)==n

def isprime(n):
    return n>=2 and all(n%i for i in range(2,math.isqrt(n)+1))
with tempfile.TemporaryDirectory() as temp:
    temp=Path(temp)
    nvrtc_cache=str(temp/'nvrtc-cache')
    def run(n,*opts,rc=0,env=None):
        cmd=[str(binary),str(n),*(['--cpu'] if args.cpu else ['--audit']),*map(str,opts)]
        run_env=dict(os.environ if env is None else env)
        if not args.cpu:
            run_env.setdefault('GNFS_NVRTC_CACHE',nvrtc_cache)
        r=subprocess.run(cmd,text=True,capture_output=True,timeout=180,env=run_env);print(r.stderr,end='');print(r.stdout,end='');assert r.returncode==rc,(cmd,r.returncode);return r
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
    # Recorded from 43ec2b6's original concatenation + stable_sort, with only
    # FNV-1a logging added (uint32 little-endian p,mod,r,projective, in order).
    assert re.search(r'fb_hash0=(\w+) fb_hash1=(\w+)',r.stderr).groups()==('252b82342eacb3a5','9ebc3def2db5a266')
    print('parallel factor base: independent prime-power root count + original ordered hashes OK')
    # Raw export is exact by default: every verified relation is written, whichever special-q
    # finds it; downstream filters dedup by canonical (a,b). Special-q below B, so many
    # relations come from several special-q.
    env=dict(os.environ);env.pop('GNFS_GEOMETRIC_DEDUP',None);geo=dict(env,GNFS_GEOMETRIC_DEDUP='1')
    def shards(directory):
        # tile header without the tile index -> sorted relation lines; footer counts
        out,footer={},0
        for f in sorted(directory.glob('tile-*.rels')):
            lines=f.read_text().splitlines();head=lines[0].split(' ',4)[4];assert head not in out
            out[head]=sorted(l for l in lines if l and not l.startswith('#'));footer+=int(re.match(r'# Total (\d+) reports',lines[-1])[1])
        return out,footer
    def keys(directory):
        out=[]
        for f in sorted(directory.glob('tile-*.rels')):
            for line in f.read_text().splitlines():
                if line and not line.startswith('#'):a,b=map(int,line.split(':',1)[0].split(','));assert b>0,line;out.append((a,b))
        return out
    def manifest(directory):return (directory/'manifest.txt').read_text().strip()
    N=1000000016000000063
    dup=['--B',3000,'--lp',60000,'--width',256,'--height',128,'--tiles',0,'--sieve-only']
    full=dup+['--q-min',1000,'--q-max',1400]
    r=run(N,*full,'--relation-dir',temp/'dup-full',env=env);assert 'duplicates_skipped=0 dedup=exact' in r.stderr
    tiles,footer=shards(temp/'dup-full');a=keys(temp/'dup-full');S=set(a)
    assert len(a)==footer==sum(map(len,tiles.values())) and len(a)>len(S)>0 and manifest(temp/'dup-full').endswith(' raw-v2'),(len(a),footer,len(S))
    # Stop after 7 tiles, then resume: the same tiles with the same relations.
    run(N,*full,'--relation-dir',temp/'dup-part','--tiles',7,env=env);assert len(shards(temp/'dup-part')[0])==7
    run(N,*full,'--relation-dir',temp/'dup-part',env=env);assert shards(temp/'dup-part')[0]==tiles
    # Order independence: the upper special-q half first, then the lower half, separate directories.
    run(N,*dup,'--q-min',1200,'--q-max',1400,'--relation-dir',temp/'dup-hi',env=env)
    run(N,*dup,'--q-min',1000,'--q-max',1199,'--relation-dir',temp/'dup-lo',env=env)
    hi,lo=shards(temp/'dup-hi')[0],shards(temp/'dup-lo')[0];assert not hi.keys()&lo.keys() and hi|lo==tiles,(len(hi),len(lo),len(tiles))
    assert set(keys(temp/'dup-hi'))|set(keys(temp/'dup-lo'))==S and Counter(keys(temp/'dup-hi'))+Counter(keys(temp/'dup-lo'))==Counter(a)
    print(f'exact raw export: {len(tiles)} tiles, {len(a)} raw, {len(S)} distinct; resume and reversed q order identical')
    # Execute disjoint q ranges in a fixed shuffled order. Tile coordinates,
    # candidate seeds and cofactor budgets stay the same; only execution order changes.
    ranges=[(lo,lo+49) for lo in range(1000,1400,50)]+[(1400,1400)]
    random.Random(41).shuffle(ranges)
    shuffled,raw_count={},Counter()
    for lo,hi in ranges:
        directory=temp/f'dup-shuffle-{lo}'
        run(N,*dup,'--q-min',lo,'--q-max',hi,'--relation-dir',directory,env=env)
        part,_=shards(directory)
        assert not shuffled.keys()&part.keys()
        shuffled.update(part);raw_count.update(keys(directory))
    assert shuffled==tiles and raw_count==Counter(a) and set(raw_count)==S
    # Fail publishing a tile after verification, with earlier tiles already committed.
    # No completion marker may hide the uncommitted survivors on the retry.
    retry=temp/'dup-retry'
    run(N,*full,'--relation-dir',retry,'--tiles',3,env=env)
    committed={f.name:f.read_bytes() for f in retry.glob('tile-*.rels')}
    obstruction=retry/'tile-3.rels.tmp';obstruction.mkdir()
    failed=run(N,*full,'--relation-dir',retry,env=env,rc=2)
    assert 'cannot create relation shard' in failed.stderr
    assert not (retry/'tile-3.rels').exists()
    assert {f.name:f.read_bytes() for f in retry.glob('tile-*.rels')}==committed
    obstruction.rmdir()
    run(N,*full,'--relation-dir',retry,env=env)
    assert shards(retry)[0]==tiles and Counter(keys(retry))==Counter(a)
    assert all((retry/name).read_bytes()==data for name,data in committed.items())
    print('fixed-seed shuffled q ranges and failed publication -> retry: canonical union and raw multiplicity identical')
    if args.cpu:
        # A real finite-budget owner failure, not a mocked verifier: only the
        # Brent/ECM budget differs from the reference above, so a relation the
        # reference found at p passed p's sieve gate. With the same low budget
        # at every q, p can miss it while a later q succeeds with its own seed.
        weak=temp/'dup-weak'
        run(N,*full,'--rho',16,'--curves',0,'--relation-dir',weak,env=env)
        limited=shards(weak)[0]
        assert limited.keys()==tiles.keys()
        for header in tiles:
            assert set(limited[header])<=set(tiles[header])
        owner_misses=set()
        ordered=sorted(tiles,key=lambda head:int(re.search(r'q=(\d+)',head)[1]))
        for p in ordered:
            missing={line.split(':')[0] for line in set(tiles[p])-set(limited[p])}
            for q in ordered:
                if int(re.search(r'q=(\d+)',q)[1])<=int(re.search(r'q=(\d+)',p)[1]):continue
                owner_misses.update(missing&{line.split(':')[0] for line in limited[q]})
        assert owner_misses, 'fixture must exercise a finite-budget owner failure'
        run(N,*full,'--rho',16,'--curves',0,'--relation-dir',temp/'dup-weak-geo',env=geo)
        kept={f'{a},{b}' for a,b in keys(temp/'dup-weak-geo')}
        assert owner_misses-kept, 'geometric heuristic must lose an owner-failure witness'
        print(f'finite Brent budget: {len(owner_misses)} owner-miss witnesses survive exact export; heuristic loses {len(owner_misses-kept)}')
    # Diagnostic geometric heuristic (lossy): a subset of the exact set, no repeated key.
    r=run(N,*full,'--relation-dir',temp/'dup-geo',env=geo);h=keys(temp/'dup-geo');H=set(h)
    skipped=int(re.search(r'duplicates_skipped=(\d+) dedup=geometric',r.stderr)[1])
    assert len(h)==len(H) and H<=S and skipped==len(a)-len(h) and manifest(temp/'dup-geo').endswith(' raw-v1'),(len(h),len(H),skipped)
    print(f'geometric heuristic: {len(a)} raw -> {len(h)} kept, {skipped} skipped, lost {len(S-H)} of {len(S)} distinct')
    # raw-v2 never receives heuristic shards; exact shards may extend a raw-v1 directory.
    run(N,*full,'--relation-dir',temp/'dup-full',env=geo,rc=2)
    r=run(N,*full,'--relation-dir',temp/'dup-geo',env=env);assert 'warning: raw-v1 relation directory' in r.stderr and manifest(temp/'dup-geo').endswith(' raw-v1')
    # Issue #9: side-specific lpb1 is respected by the geometric dedup heuristic, so q > 2^lpb1
    # is no longer falsely dropped when lpb0 > lpb1; mfb1 product bound remains an unmodeled loss.
    for extra,expect_loss in ((['--lpb0',16,'--lpb1',10],False),(['--lp',60000,'--mfb1',10],True)):
        cfg=['--B',1000,*extra,'--width',128,'--height',64,'--q-min',1000,'--q-max',1300,'--tiles',0,'--sieve-only']
        d=temp/('loss-'+'-'.join(map(str,extra)));run(N,*cfg,'--relation-dir',d/'exact',env=env);run(N,*cfg,'--relation-dir',d/'geo',env=geo)
        gk=keys(d/'geo');E,G=set(keys(d/'exact')),set(gk);assert len(gk)==len(G),(len(gk),len(G))
        if expect_loss:
            assert G<E,(len(G),len(E))
            print(f'heuristic loss with {" ".join(map(str,extra))}: exact {len(E)} distinct, heuristic {len(G)}, exact recovers {len(E-G)}')
        else:
            assert G==E,(len(G),len(E))
            print(f'heuristic lpb1 check with {" ".join(map(str,extra))}: exact {len(E)} distinct == heuristic {len(G)}')
    if args.cpu:
        # Snapshots from the original dense 64-bit CPU oracle (98fad00).
        # Cover vertical and horizontal chunk boundaries, translated special-q,
        # and a non-word-aligned exact-audit bitset; keep certificate order too.
        fixtures = [
            ('band-tail', 1024, 513, [], 'b4714c0f0fc645eafb0711422512ed829bdebce29d867229bbdac3d448a4cc2f'),
            ('row-split', 262145, 1, ['--all'], 'f341082b0cab3318002e2ea0523fdc59bc652a880dbecbd545f2e8c934ababc6'),
            ('exact-tail', 65, 3, ['--all', '--exact-audit'], 'f3fb861f29dac4932ecf658bac89225e2e126df51c81e55978e44dc08e296466'),
            ('special-q', 1024, 257, ['--q-min', '3001', '--q-max', '3100'], '1f9f6b9a58c68acf4354dc36b9878e6ec08cd39d47912477c7099e7db18f6823'),
        ]
        for name, width, height, extra, expected in fixtures:
            folder=temp/('reference-'+name)
            result=run(1000000016000000063, '--B', 3000, '--lp', 60000, '--width', width,
                '--height', height, '--tiles', 1, '--sieve-only', '--relation-dir', folder, *extra,
                env=dict(os.environ, GNFS_GEOMETRIC_DEDUP='0'))
            shard=(folder/'tile-0.rels').read_text()
            records='\n'.join(s for s in shard.splitlines() if not s.startswith('# Total '))
            assert hashlib.sha256(records.encode()).hexdigest()==expected, name
            if name=='exact-tail':
                assert 'exact_audit total exact=79 backend=79 both=79 missed_by_sieve=0 missed_by_cofactor=0' in result.stderr
        print('bounded CPU reference: original dense oracle certificates match all boundary fixtures')
print('advanced integration tests OK')
