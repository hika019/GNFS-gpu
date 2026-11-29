#!/usr/bin/env python3
"""Compare GNFS-GPU relation shards with CADO-NFS las output on the same polynomial.

Relations are matched per special-q by (a,b) with b>0.  Every CADO relation that
GNFS-GPU did not report is classified using the tile basis written in each shard
header:
  outside_region  -- its lattice coordinates (i,j) fall outside the GNFS-GPU tile
  inside_region   -- a genuine loss of the GNFS-GPU sieve or cofactorization;
                     the line reports the largest prime and large-prime count
                     per side (from CADO's own factorization) to show the reason.

Usage: cado_compare.py --poly f.poly --ours relation_dir --cado las.out [--B lim] [--lp bound] [--k 2]
"""
import argparse, glob, math, os, re, sys
from collections import defaultdict

def poly(path):
    c, y = {}, {}
    for line in open(path):
        line = line.split('#')[0]
        if ':' not in line: continue
        k, v = (x.strip() for x in line.split(':', 1))
        if re.fullmatch(r'c\d+', k): c[int(k[1:])] = int(v)
        elif k in ('Y0', 'Y1'): y[k] = int(v)
    return [c[i] for i in range(max(c) + 1)], y['Y0'], y['Y1']

def norm(f, a, b):
    d = len(f) - 1
    return sum(x * a**i * b**(d - i) for i, x in enumerate(f))

def parse_rel(line):
    ab, *sides = line.strip().split(':')
    a, b = map(int, ab.split(','))
    if b < 0: a, b = -a, -b
    return (a, b), [[int(x, 16) for x in s.split(',') if x] for s in sides]

def main():
    p = argparse.ArgumentParser(); p.add_argument('--poly', required=True); p.add_argument('--ours', required=True)
    p.add_argument('--cado', required=True); p.add_argument('--B', type=int, default=0); p.add_argument('--lp', type=int, default=0)
    p.add_argument('--k', type=int, default=2); p.add_argument('--show', type=int, default=5)
    a = p.parse_args(); f, y0, y1 = poly(a.poly)
    tiles, ours = {}, defaultdict(set)
    for path in glob.glob(os.path.join(a.ours, 'tile-*.rels')):
        tile = None
        for line in open(path):
            if line.startswith('# GNFS-GPU tile'):
                kv = dict(x.split('=') for x in line.split()[4:])
                tile = (int(kv['q']), int(kv['root']))
                tiles.setdefault(tile, []).append({k: int(v) for k, v in kv.items()})
            elif line[0] != '#' and tile:
                ours[tile].add(parse_rel(line)[0])
    cado, sq = defaultdict(dict), set()
    for line in open(a.cado):
        m = re.match(r'# Sieving side-1 q=(\d+); rho=(\d+);', line)
        if m: sq.add((int(m[1]), int(m[2]))); continue
        if line[0] in '-0123456789':
            ab, fs = parse_rel(line)
            key = [t for t in sq if (ab[0] - t[1] * ab[1]) % t[0] == 0]
            if key: cado[key[0]][ab] = fs
    common = sorted(set(tiles) & set(cado))
    if not common: sys.exit('no special-q in common: check q range / root normalization')
    tot = defaultdict(int)
    print(f'{"q":>9} {"root":>9} {"cado":>5} {"ours":>5} {"both":>5} {"cado_only_in":>12} {"cado_only_out":>13} {"ours_only":>9}')
    examples = []
    for key in common:
        O, C = ours[key], cado[key]; both = O & set(C); inside = outside = 0
        for ab in set(C) - O:
            hit = False
            for t in tiles[key]:
                det = t['a0'] * t['b1'] - t['a1'] * t['b0']
                for s in (1, -1):
                    A, B = s * ab[0], s * ab[1]
                    i, ri = divmod(A * t['b1'] - t['a1'] * B, det); j, rj = divmod(t['a0'] * B - t['b0'] * A, det)
                    if not ri and not rj and t['lo'] <= i < t['lo'] + t['w'] and t['j0'] <= j < t['j0'] + t['h']: hit = True
            if hit:
                inside += 1
                if len(examples) < a.show: examples.append((key, ab, C[ab]))
            else: outside += 1
        print(f'{key[0]:>9} {key[1]:>9} {len(C):>5} {len(O):>5} {len(both):>5} {inside:>12} {outside:>13} {len(O - set(C)):>9}')
        for k, v in (('cado', len(C)), ('ours', len(O)), ('both', len(both)), ('in', inside), ('out', outside), ('ours_only', len(O - set(C)))): tot[k] += v
    print(f'TOTAL special_q={len(common)} cado={tot["cado"]} ours={tot["ours"]} both={tot["both"]} '
          f'cado_only_inside_our_region={tot["in"]} cado_only_outside_our_region={tot["out"]} ours_only={tot["ours_only"]} '
          f'ratio_ours_over_cado={tot["ours"] / max(1, tot["cado"]):.3f}')
    for key, ab, fs in examples:
        desc = []
        for s, ps in enumerate(fs):
            large = [x for x in ps if a.B and x > a.B and x != key[0]]
            desc.append(f'side{s}: max_prime={max(ps) if ps else 1} large={len(large)}' + (f' over_lp={sum(x > a.lp for x in large)}' if a.lp else ''))
        print(f'  missed inside region q={key[0]} (a,b)={ab}: ' + '; '.join(desc))

if __name__ == '__main__': main()
