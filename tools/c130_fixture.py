"""Generate the reproducible c130 comparison input (probable-prime factors).

Only the input is generated here. Polynomial selection is a separate measured
operation. This does not provide a primality proof for the 65-digit factors.
"""
import argparse
import hashlib
import json
from pathlib import Path

SEED = 'GNFS-gpu/ARCH-PLAN/step2/20261201'


def probable_prime(n):
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    for a in range(2, 66):
        x = pow(a, d, n)
        if x in (1, n-1):
            continue
        for _ in range(s-1):
            x = x*x % n
            if x == n-1:
                break
        else:
            return False
    return True


def factor(label):
    n = 4 * 10**64 + int.from_bytes(hashlib.sha256((SEED+label).encode()).digest(), 'big') % (5 * 10**64)
    n |= 1
    while not probable_prime(n):
        n += 2
    return n


def generate():
    p, q = factor('/p'), factor('/q')
    assert p != q and len(str(p*q)) == 130
    return dict(seed=SEED, p=str(p), q=str(q), n=str(p*q),
                primality='probable primes: Miller-Rabin bases 2..65; no primality proof')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new JSON file')
    args = parser.parse_args()
    with args.out.open('x', encoding='utf-8') as output:
        output.write(json.dumps(generate(), indent=2) + '\n')
