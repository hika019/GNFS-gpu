"""Run one bounded Cognition special-q interval inside the combined image."""
import argparse
import json
import os
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--q0', required=True)
p.add_argument('--q1', required=True)
p.add_argument('--output', required=True)
p.add_argument('--threads', required=True)
p.add_argument('--cpu', action='store_true')
a = p.parse_args()
job = json.loads(Path('/work/profile.json').read_text())
fb = Path('/work/roots1.gz')
if not fb.exists():
    tmp = fb.with_name('roots1.partial.gz')
    subprocess.run(['/cado/build/buildkitsandbox/sieve/makefb', '-poly', '/work/job.poly',
                    '-side', '1', '-lim', str(job['lim1']), '-maxbits', str(job['I']),
                    '-t', a.threads, '-out', str(tmp)], check=True)
    os.replace(tmp, fb)
os.environ.setdefault('GLAS_GPU_SLOTS', '1')
command = ['/usr/local/bin/cognition-glas', '-poly', '/work/job.poly', '-fb1', str(fb),
           '-q0', a.q0, '-q1', a.q1, '-I', str(job['I']), '-t', a.threads, '-out', a.output]
if not a.cpu:
    command += ['-gpu']
for key in ('lim0', 'lim1', 'lpb0', 'lpb1', 'mfb0', 'mfb1', 'ncurves0', 'ncurves1'):
    command += ['-' + key, str(job[key])]
subprocess.run(command, check=True)
