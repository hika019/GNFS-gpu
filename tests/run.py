#!/usr/bin/env python3
import argparse, subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('binary');p.add_argument('--cpu',action='store_true');a=p.parse_args()
# Native invocation accepts an ordinary path. Bazel passes a runfiles logical
# path, which must be resolved through the manifest on Windows.
binary=Path(a.binary)
if not binary.is_file():
    from python.runfiles import runfiles
    rf=runfiles.Create()
    resolved=rf.Rlocation(a.binary) if rf else None
    if not resolved or not Path(resolved).is_file():
        raise FileNotFoundError(f"Cannot resolve test binary: {a.binary}")
    binary=Path(resolved)
cases=[(8051,40,100,0,128,16),(10403,40,100,0,128,16),(8051,40,100,11,128,16),(1022117,70,200,0,128,16),(100160063,100,300,0,256,32)]
cases=[(*c,3) for c in cases]+[(8051,100,300,0,256,32,5),(10403,100,300,0,256,32,5)]
for n,B,L,q,w,h,d in cases:
    cmd=[str(binary.resolve()),str(n),'--B',str(B),'--lp',str(L),'--q',str(q),'--width',str(w),'--height',str(h),'--tiles','32','--degree',str(d),'--audit']+(['--cpu'] if a.cpu else [])
    r=subprocess.run(cmd,text=True,capture_output=True,timeout=180)
    print(r.stderr,end=''); print(r.stdout,end='')
    assert r.returncode==0,(cmd,r.returncode)
    tag,x,y=r.stdout.strip().split(); x,y=int(x),int(y)
    assert tag=='factor' and 1<x<n and 1<y<n and x*y==n
print(f'{len(cases)} end-to-end tests OK')
