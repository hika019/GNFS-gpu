"""Real Msieve -nc1 regression tests for wide coordinates, 128-bit dedup, and lpb > 32 (#33).

Verifies:
  1. Original RSA129 relation with |a| > 2^32.
  2. Distinct relations colliding in Msieve's old 37/27-bit key (a1 vs a1 + 2^37,
     b1 vs b1 + 2^27), b >= 2^32, prime factor in (2^32, 2^39), plus one
     intentional exact duplicate -> 0 false drops and exactly 1 duplicate dropped.
  3. b >= 2^63 with negative a (unsigned coprimality path in gnfs/relation.c).
"""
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


def verify_relation_norm(row, r_coeffs, a_coeffs):
    ab, rat_hex, alg_hex = row.split(':')
    a, b = map(int, ab.split(','))
    assert b > 0 and math.gcd(abs(a), b) == 1, row
    for side_hex, coeffs in ((rat_hex, r_coeffs), (alg_hex, a_coeffs)):
        deg = len(coeffs) - 1
        norm = sum(c * (a ** i) * (b ** (deg - i)) for i, c in enumerate(coeffs))
        primes = [int(p, 16) for p in side_hex.split(',')] if side_hex else []
        assert abs(norm) == math.prod(primes), (row, norm, primes)


def run_msieve_nc1(binary, folder, n):
    result = subprocess.run(
        [str(binary.resolve()), '-nc1', '-z', '-s', 'job.dat', '-nf', 'job.fb',
         '-l', 'job.log', '-t', '1', '-v', str(n)],
        cwd=folder, capture_output=True, text=True, timeout=120,
    )
    text = result.stdout + result.stderr
    assert result.returncode == 0, text
    assert not re.search(r'error|skipped \d+ relations', text, re.I), text
    return text


def test_rsa129_wide_a(binary, poly):
    values = dict(line.split(': ', 1) for line in poly.read_text().splitlines())
    row = (
        '-4355436619,2705:'
        '2,2,2,2,2,2,2,3,d,1f,2bd,3b9,293ef,3215f,c3b69b:'
        '3,3,5,5,7,7,b,25,6d,97,ae5,1d23,7861,d1bd,3220f,8a385,ff92b,10b182f'
    )
    verify_relation_norm(
        row,
        [int(values['Y0']), int(values['Y1'])],
        [int(values[f'c{i}']) for i in range(6)],
    )
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        (folder / 'job.fb').write_text(
            f'N {values["n"]}\nR0 {values["Y0"]}\nR1 {values["Y1"]}\n' +
            ''.join(f'A{i} {values[f"c{i}"]}\n' for i in range(6)),
            encoding='ascii',
        )
        (folder / 'job.dat').write_text(f'N {values["n"]}\n{row}\n', encoding='ascii')
        text = run_msieve_nc1(binary, folder, values['n'])
        free = int(re.search(r'added (\d+) free relations', text)[1])
        match = re.search(r'found (\d+) duplicates and (\d+) unique relations', text)
        if match:
            assert int(match[1]) == 0 and int(match[2]) == free + 1, text
        else:
            # With one input relation, Msieve skips its second duplicate pass.
            assert 'found 0 hash collisions in 1 relations' in text, text
        assert re.search(rf'begin with {free + 1} relations and', text), text
        assert 'filtering wants' in text, text
    print('PASS: RSA129 relation with |a| > 2^32 accepted; factor products checked')


def test_128bit_dedup_wide_b_and_large_primes(binary):
    # N = 1000000016000000063 = 1000000007 * 1000000009
    # g(a, b) = a - 1000000*b, f(a, b) = a^3 + 16000*a*b^2 + 63*b^3
    n = 1000000016000000063
    r_coeffs = [-1000000, 1]
    a_coeffs = [63, 16000, 0, 1]
    assert sum(c * (1000000 ** i) for i, c in enumerate(a_coeffs)) == n
    distinct_rows = [
        # (a) low-37-bit a collision pair: a1 = 4 vs a1 + 2^37 = 137438953476
        '4,1:2,2,3,a7,1f3:7,23c9',
        '137438953476,1:2,2,3e5,20ddc9d:3,741b,16e1321,617df13,acbfee81435',
        # (a) low-27-bit b collision pair: b1 = 5 vs b1 + 2^27 = 134217733
        '1,5:4c4b3f:2,2,7,7,821',
        '1,134217733:3,b,1cf3,5afd,5c09:2,2,1d,1f,29,fb,da8eb,42e8dcc15ab',
        # (b) b >= 2^32 AND (c) prime factor 0x28cb32d97 (34-bit, lpb 33-39)
        '1,4294967335:3,7,13,3d7,28cb32d97:2,89,265,1619,329ef,6d8799,d260f7e7',
    ]
    # Verify exact norms & preconditions independently before invoking Msieve.
    assert int(distinct_rows[1].split(',')[0]) - int(distinct_rows[0].split(',')[0]) == (1 << 37)
    assert int(distinct_rows[3].split(',')[1].split(':')[0]) - int(distinct_rows[2].split(',')[1].split(':')[0]) == (1 << 27)
    assert int(distinct_rows[4].split(',')[1].split(':')[0]) >= (1 << 32)
    lp_primes = [
        int(p, 16)
        for side in distinct_rows[4].split(':')[1:]
        for p in side.split(',') if p
    ]
    assert any((1 << 32) < p < (1 << 39) for p in lp_primes), lp_primes
    for row in distinct_rows:
        verify_relation_norm(row, r_coeffs, a_coeffs)

    # (d) Add exactly one intentional duplicate so Pass 2 always executes.
    all_rows = distinct_rows + [distinct_rows[0]]
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        (folder / 'job.fb').write_text(
            f'N {n}\nR0 -1000000\nR1 1\nA0 63\nA1 16000\nA2 0\nA3 1\n',
            encoding='ascii',
        )
        (folder / 'job.dat').write_text(
            f'N {n}\n' + '\n'.join(all_rows) + '\n',
            encoding='ascii',
        )
        text = run_msieve_nc1(binary, folder, n)
        free = int(re.search(r'added (\d+) free relations', text)[1])
        match = re.search(r'found (\d+) duplicates and (\d+) unique relations', text)
        assert match is not None, f'Pass 2 dedup output missing:\n{text}'
        dups, unique = int(match[1]), int(match[2])
        assert dups == 1, f'expected exactly 1 duplicate (0 false drops), got {dups}:\n{text}'
        assert unique == len(distinct_rows) + free, (
            f'expected {len(distinct_rows) + free} unique relations, got {unique}:\n{text}'
        )
    print(
        f'PASS: 128-bit dedup kept all {len(distinct_rows)} distinct wide/lpb>32 relations '
        f'and dropped exactly 1 duplicate'
    )


def test_b_ge_2_63_unsigned_coprimality(binary):
    # N = 8051 = 83 * 97, g(a, b) = a + b, f(a, b) = (a + b)*(a^2 + b^2) = a^3 + a^2*b + a*b^2 + b^3.
    # Squarefree polynomial with nonzero discriminant satisfying f(-1) = 0 (mod N).
    # Exercises unsigned |a| % b coprimality in gnfs/relation.c when b >= 2^63 and a < 0.
    n = 8051
    row = '-9223372036854775534,9223372036854776081:223:25,c1,125,209,223,241,3a1,b11,2518cd,26730d8724a9'
    row2 = '-9223372036854775298,9223372036854776317:3fb:3d,1fd,3fb,a2475,e7151,42ba991,7136ce19af91'
    for r in (row, row2):
        a, b = map(int, r.split(':', 1)[0].split(','))
        assert a < 0 and b >= (1 << 63) and math.gcd(abs(a), b) == 1
        verify_relation_norm(r, [1, 1], [1, 1, 1, 1])

    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        (folder / 'job.fb').write_text(
            f'N {n}\nR0 1\nR1 1\nA0 1\nA1 1\nA2 1\nA3 1\n',
            encoding='ascii',
        )
        (folder / 'job.dat').write_text(
            f'N {n}\n{row}\n{row2}\n{row}\n',
            encoding='ascii',
        )
        text = run_msieve_nc1(binary, folder, n)
        free = int(re.search(r'added (\d+) free relations', text)[1])
        match = re.search(r'found (\d+) duplicates and (\d+) unique relations', text)
        assert match is not None, text
        dups, unique = int(match[1]), int(match[2])
        assert dups == 1 and unique == 2 + free, (dups, unique, free, text)
    print('PASS: b >= 2^63 with negative a accepted and deduplicated exactly')


def main():
    binary, poly = map(locate, sys.argv[1:])
    test_rsa129_wide_a(binary, poly)
    test_128bit_dedup_wide_b_and_large_primes(binary)
    test_b_ge_2_63_unsigned_coprimality(binary)


if __name__ == '__main__':
    main()
