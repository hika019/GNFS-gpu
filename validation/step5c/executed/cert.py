"""Certificate hash of a relation directory (all tile shards, '# Total' footers excluded) and its unique (a,b) set hash.
Usage: py -I cert.py DIR..."""
import hashlib, sys
from pathlib import Path
for d in map(Path, sys.argv[1:]):
    h = hashlib.sha256(); pairs = set()
    for shard in sorted(d.glob('tile-*.rels'), key=lambda p: int(p.stem[5:])):
        h.update(shard.name.encode() + b'\n')
        for line in shard.open('rb'):
            if line.startswith(b'# '):
                continue
            h.update(line); a, b = line.split(b':')[0].split(b','); pairs.add((int(a), int(b)))
    uh = hashlib.sha256()
    for a, b in sorted(pairs, key=lambda x: (x[0], x[1])): uh.update(f'{a},{b}\n'.encode())
    print(d.name, 'unique', len(pairs), 'cert', h.hexdigest()[:16], 'uniq', uh.hexdigest()[:16])
