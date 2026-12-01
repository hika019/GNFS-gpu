"""Progress batching must preserve every relation and resume without a mismatch."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from python.runfiles import runfiles

p = argparse.ArgumentParser()
p.add_argument('binary')
args = p.parse_args()
binary = Path(args.binary)
if not binary.is_file():
    binary = Path(runfiles.Create().Rlocation(args.binary))
binary = binary.resolve()


def run(directory, tiles, frequency=None):
    cmd = [str(binary), '100160063', '--cpu', '--B', '100', '--lp', '300',
           '--width', '64', '--height', '16', '--all', '--sieve-only',
           '--relation-dir', str(directory), '--tiles', str(tiles)]
    if frequency is not None:
        cmd += ['--log-every', str(frequency)]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    for line in result.stderr.splitlines():
        match = re.match(r'^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d{3}[+-]\d{2}:\d{2})\] ', line)
        assert match, line
        stamp = datetime.fromisoformat(match[1])
        assert stamp.utcoffset() == stamp.astimezone().utcoffset(), line
    return result


def reports(directory):
    digest, count = hashlib.sha256(), 0
    for path in sorted(directory.glob('tile-*.rels'), key=lambda p: int(p.stem[5:])):
        for line in path.read_text().splitlines():
            if not line.startswith('#'):
                digest.update((line + '\n').encode())
                count += 1
    return digest.hexdigest(), count


with tempfile.TemporaryDirectory() as temp:
    temp = Path(temp)
    reference = None
    for name, frequency, expected in [('one', 1, 13), ('ten', None, 2), ('off', 0, 0)]:
        directory = temp / name
        result = run(directory, 13, frequency)
        lines = re.findall(r'^\[[^\]\n]+\] (tile=.*)$', result.stderr, re.M)
        assert len(lines) == expected, result.stderr
        assert int(re.search(r'progress_lines=(\d+)', result.stderr)[1]) == expected
        assert float(re.search(r'progress_log_seconds=([\d.e+-]+)', result.stderr)[1]) >= 0
        content = reports(directory)
        if reference is None:
            reference = content
        assert content == reference and content[1] > 0
        assert int(re.search(r'sieve-only: new relations=(\d+)', result.stderr)[1]) == content[1]
        if lines:
            assert sum(int(re.search(r' verified=(\d+)', line)[1]) for line in lines) == content[1]
            assert sum(int(re.search(r' points=(\d+)', line)[1]) for line in lines) == 13 * 64 * 16
        if name == 'ten':
            assert 'tile=9 first_tile=0 batch_tiles=10 ' in lines[0]
            assert 'tile=12 first_tile=10 batch_tiles=3 ' in lines[1]
    # Changing verbosity must not alter the job fingerprint or rewrite old tiles.
    old = {path.name: (path.read_bytes(), path.stat().st_mtime_ns)
           for path in (temp / 'ten').glob('tile-*.rels')}
    resumed = run(temp / 'ten', 14, 1)
    lines = re.findall(r'^\[[^\]\n]+\] (tile=.*)$', resumed.stderr, re.M)
    assert len(lines) == 1 and 'tile=13 first_tile=13 batch_tiles=1 ' in lines[0]
    for name, saved in old.items():
        path = temp / 'ten' / name
        assert (path.read_bytes(), path.stat().st_mtime_ns) == saved
    # A count target stops at a completed tile, can resume, and respects tile limits.
    directory = temp / 'count-target'
    cmd = [str(binary), '100160063', '--cpu', '--B', '100', '--lp', '300',
           '--width', '64', '--height', '16', '--all', '--sieve-only',
           '--relation-dir', str(directory), '--tiles', '50', '--relations-target', '1']
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert len(list(directory.glob('tile-*.rels'))) == 1
    first = (directory / 'tile-0.rels').read_bytes()
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert len(list(directory.glob('tile-*.rels'))) == 2
    settings = subprocess.run([str(binary), '100160063', '--cpu', '--settings'],
                              text=True, capture_output=True, timeout=60)
    assert settings.returncode == 0, settings.stderr
    assert json.loads(settings.stdout)['width'] > 0
    assert first == (directory / 'tile-0.rels').read_bytes()
    cmd[cmd.index('--tiles') + 1] = '2'
    result = subprocess.run(cmd, text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert len(list(directory.glob('tile-*.rels'))) == 2
print('progress 1/10/off: identical reports, full counters, final partial batch and resume OK')
