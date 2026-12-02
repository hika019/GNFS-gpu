import math,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from tools.finish import prime32
def next_prime(n):
    while not prime32(n): n+=1
    return n
n=10763
small=[next_prime((1<<31)+offset) for offset in (1,1000,2000)]
residue=(-9*pow(math.prod(small),-1,n))%n
q=(1<<34)+((residue-(1<<34))%n)
while not prime32(q):q+=n
factors=sorted([*small,q]);cofactor=math.prod(factors)
assert cofactor.bit_length()==128
root=Path(__file__).resolve().parent
(root/'wide128.poly').write_text(f'n: {n}\nY0: {cofactor-4}\nY1: 2\nc0: -5\nc1: 3\nc2: -1\nc3: 5\n')
(root/'wide128.json').write_text(json.dumps(dict(n=n,cofactor=str(cofactor),factors=factors,
    expected_relation='2,1:'+','.join(f'{p:x}' for p in factors)+':25',
    source='tests/native_wide.py deterministic 128-bit residual fixture'),indent=2)+'\n')
