"""Public CLI: CPU collection, collect-more, exact import and native Msieve."""
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from python.runfiles import runfiles


def main():
    executable = Path(runfiles.Create().Rlocation(sys.argv[1])).resolve()
    n = 1000000016000000063
    with tempfile.TemporaryDirectory(prefix='msieve-e2e-') as temp:
        root = Path(temp)
        # Hide Docker while retaining the interpreter needed by the POSIX
        # Bazel launcher's /usr/bin/env python3 shebang. Binaries are runfiles.
        runtime_path = root / 'runtime-path'
        runtime_path.mkdir()
        if os.name != 'nt':
            (runtime_path / 'python3').symlink_to(Path(sys.executable).resolve())
        env = dict(os.environ, PATH=str(runtime_path))
        assert shutil.which('docker', path=env['PATH']) is None
        rels, work = root / 'rels', root / 'rels.work'
        poly = root / 'job.poly'
        settings = ['--B', '3000', '--lp', '60000', '--width', '256', '--height', '128',
                    '--q-min', '1000', '--q-max', '1400']
        planned = subprocess.run([str(executable), str(n), '--cpu', '--plan', '--write-poly', str(poly),
                                  *settings], text=True, capture_output=True, timeout=60, env=env)
        assert planned.returncode == 0, planned.stderr
        command = [str(executable), str(n), '--cpu', '--relation-dir', str(rels),
                   '--poly-file', str(poly), *settings, '--tiles', '3', '--max-tiles', '43',
                   '--threads', '2']
        started = time.monotonic()
        result = subprocess.run(command, text=True, capture_output=True, timeout=180, env=env)
        print(result.stdout, result.stderr)
        assert result.returncode == 0, result.returncode
        record = json.loads((work / 'factors.json').read_text())
        factors = list(map(int, record['factors']))
        assert all(1 < f < n for f in factors) and math.prod(factors) == n
        assert record['backend'] == 'msieve' and record['product_verified']
        summary = json.loads((work / 'filtering.json').read_text())
        assert summary['backend'] == 'msieve' and summary['product_verified']
        assert summary['needs_more_rounds'] >= 1, summary
        assert summary['raw_reports'] == summary['distinct_relations'] + summary['duplicate_relations']
        assert summary['raw_reports'] == record['imported_raw_reports']
        keys, raw = set(), 0
        for shard in rels.glob('tile-*.rels'):
            for line in shard.read_text().splitlines():
                if not line.startswith('#'):
                    raw += 1
                    keys.add(tuple(map(int, line.split(':', 1)[0].split(','))))
        assert raw == summary['raw_reports'] and len(keys) == summary['distinct_relations']
        for phase in ('filter', 'la', 'sqrt'):
            assert summary['phases'][phase] and all(r['exit_code'] == 0 for r in summary['phases'][phase])
        # Resume completes from committed filter/LA state with no recollection.
        common = [str(executable), str(n), '--relation-dir', str(rels), '--threads', '2']
        for mode in ('--prepare-only', '--filter-only'):
            resumed = subprocess.run(common + [mode], text=True, capture_output=True, timeout=60, env=env)
            print(resumed.stdout, resumed.stderr)
            assert resumed.returncode == 0, resumed.returncode
        resumed_summary = json.loads((work / 'filtering.json').read_text())
        assert len(resumed_summary['phases']['filter']) == len(summary['phases']['filter'])
        assert len(resumed_summary['phases']['la']) == len(summary['phases']['la'])
        print(json.dumps(summary, indent=2))
        print(f'Msieve public CPU E2E including resume: {time.monotonic()-started:.3f}s')


if __name__ == '__main__':
    main()
