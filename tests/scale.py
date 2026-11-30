"""Acceptance of large inputs is not a claim of successful factorization."""
import argparse, subprocess, tempfile, random, re
from pathlib import Path
p=argparse.ArgumentParser(); p.add_argument('binary');p.add_argument('--gpu',action='store_true'); a=p.parse_args()
binary=Path(a.binary)
if not binary.is_file():
 from python.runfiles import runfiles
 binary=Path(runfiles.Create().Rlocation(a.binary))
def run(n,*opts):
 cmd=[str(binary.resolve()),str(n),*(['--native','--audit'] if a.gpu else ['--cpu']),*opts];r=subprocess.run(cmd,text=True,capture_output=True,timeout=180);print(r.stderr,end='');print(r.stdout,end='');return r
rsa129=114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541
rng=random.Random(28)
for n in [rsa129,*[(1<<(b-1))|rng.getrandbits(b-1)|1 for b in (512,1024,2048,4096)]]:
 r=run(n,'--plan'); assert r.returncode==0
 line=r.stdout.strip(); assert f'N_bits={n.bit_length()}' in line and int(re.search(r'limbs=(\d+)',line)[1])>=2
 # Exercise actual large norm evaluation and resieve, not just input parsing.
 r=run(n,'--B','40','--lp','100','--width','64','--height','8','--tiles','1','--all')
 assert r.returncode in (0,1) and 'tile=0' in r.stderr
 if r.returncode==0:
  _,x,y=r.stdout.split(); assert int(x)*int(y)==n and 1<int(x)<n
with tempfile.TemporaryDirectory() as d:
 f=Path(d)/'test.journal'; opts=['--B','40','--lp','100','--q','11','--width','32','--height','16','--checkpoint',str(f)]
 r=run(8051,*opts,'--tiles','1');assert r.returncode==1 and f.is_file()
 with f.open('ab') as w:w.write(b'1 incomplete crash record')
 r=run(8051,*opts,'--tiles','12');assert r.returncode==0 and 'resume next tile=1' in r.stderr
 _,x,y=r.stdout.split();assert int(x)*int(y)==8051
 r=run(8051,*opts,'--tiles','12','--degree','5');assert r.returncode==2
print('5 large input plan + one-tile tests and checkpoint resume OK')
