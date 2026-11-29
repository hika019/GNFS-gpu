#!/usr/bin/env python3
import argparse, subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('binary');p.add_argument('--cpu',action='store_true');a=p.parse_args()
cases=[(8051,40,100,0,128,16),(10403,40,100,0,128,16),(8051,40,100,11,128,16),(1022117,70,200,0,128,16),(100160063,100,300,0,256,32)]
for n,B,L,q,w,h in cases:
    cmd=[str(Path(a.binary).resolve()),str(n),'--B',str(B),'--lp',str(L),'--q',str(q),'--width',str(w),'--height',str(h),'--tiles','12','--audit']+(['--cpu'] if a.cpu else [])
    r=subprocess.run(cmd,text=True,capture_output=True,timeout=180)
    print(r.stderr,end=''); print(r.stdout,end='')
    assert r.returncode==0,(cmd,r.returncode)
    tag,x,y=r.stdout.strip().split(); x,y=int(x),int(y)
    assert tag=='factor' and 1<x<n and 1<y<n and x*y==n
print(f'{len(cases)} end-to-end tests OK')
