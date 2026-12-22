"""Check all reference proofs with Lean 4.19.0. No third-party Python dependencies."""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
lean = os.environ.get('GNFS_LEAN', 'lean')
env = os.environ.copy()
env['LEAN_PATH'] = str(root) + (os.pathsep + env['LEAN_PATH'] if env.get('LEAN_PATH') else '')
commands = [
    [lean, '--version'],
    [lean, '-o', 'GNFS.olean', 'GNFS.lean'],
    [lean, '-o', 'Postprocess.olean', 'Postprocess.lean'],
    [lean, '-o', 'Mem02.olean', 'Mem02.lean'],
    [lean, 'Pipeline.lean'],
]
for command in commands:
    print('$ ' + ' '.join(command), flush=True)
    result = subprocess.run(command, cwd=root, env=env, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout, end='', flush=True)
    if result.returncode or 'sorryAx' in result.stdout or "declaration uses 'sorry'" in result.stdout:
        sys.exit(result.returncode or 1)
print('PASS: all four Lean files checked; no sorryAx dependency.')
