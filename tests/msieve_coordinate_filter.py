"""Real NFS parser regression for the first relation rejected in RSA129 run 8."""
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from python.runfiles import runfiles

def locate(value):
    path = Path(value)
    return path if path.is_file() else Path(runfiles.Create().Rlocation(value))

binary, poly = map(locate, sys.argv[1:])
values = dict(line.split(': ', 1) for line in poly.read_text().splitlines())
row = '-4355436619,2705:2,2,2,2,2,2,2,3,d,1f,2bd,3b9,293ef,3215f,c3b69b:3,3,5,5,7,7,b,25,6d,97,ae5,1d23,7861,d1bd,3220f,8a385,ff92b,10b182f'
a, b = -4355436619, 2705
for side, coefficients in enumerate(([int(values['Y0']), int(values['Y1'])], [int(values[f'c{i}']) for i in range(6)])):
    degree = len(coefficients)-1
    norm = sum(c*a**i*b**(degree-i) for i,c in enumerate(coefficients))
    assert abs(norm) == math.prod(int(p,16) for p in row.split(':')[side+1].split(','))
with tempfile.TemporaryDirectory() as name:
    folder = Path(name)
    (folder/'job.fb').write_text(f'N {values["n"]}\nR0 {values["Y0"]}\nR1 {values["Y1"]}\n'+''.join(f'A{i} {values[f"c{i}"]}\n' for i in range(6)), encoding='ascii')
    (folder/'job.dat').write_text(f'N {values["n"]}\n{row}\n', encoding='ascii')
    result = subprocess.run([str(binary.resolve()), '-nc1','-z','-s','job.dat','-nf','job.fb','-l','job.log','-t','1','-v', values['n']], cwd=folder, capture_output=True,text=True,timeout=120)
    text = result.stdout+result.stderr
    assert result.returncode == 0, text
    assert not re.search(r'error|skipped \d+ relations',text,re.I), text
    free = int(re.search(r'added (\d+) free relations',text)[1])
    match = re.search(r'found (\d+) duplicates and (\d+) unique relations',text)
    if match:
        assert int(match[1]) == 0 and int(match[2]) == free+1, text
    else:
        # With one input relation, Msieve skips its second duplicate pass.
        assert 'found 0 hash collisions in 1 relations' in text, text
    assert re.search(rf'begin with {free+1} relations and', text), text
    assert 'filtering wants' in text, text
    print('RSA129 relation with |a| > 2^32 accepted; factor products independently checked')
