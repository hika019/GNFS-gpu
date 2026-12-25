"""Fused side gates must preserve exact relations: bucket spill, row segments,
rare (non-FK) entries and both overflow fallbacks. The resieve (side-0 bucket
capture, inline slots, bounded queue and its count+emit fallback) must too."""
import argparse
import os
import re
from pathlib import Path
import subprocess
import tempfile
from python.runfiles import runfiles

p = argparse.ArgumentParser()
p.add_argument('binary')
a = p.parse_args()
binary = Path(a.binary)
if not binary.is_file():
    binary = Path(runfiles.Create().Rlocation(a.binary))
binary = binary.resolve()

with tempfile.TemporaryDirectory(prefix='gnfs-fused-') as temp:
    root = Path(temp)
    env = dict(os.environ, GNFS_NVRTC_CACHE=str(root / 'cache'), GNFS_PROFILE='1')
    pairs = [(10763, -13, 2, [-5, 3, -1, 5]),
             (1014077, -25, 2, [-3, 5, -1, -5, 3]),
             (10763, -13, 2, [0, -pow(13 * pow(2, -1, 10763) % 10763, 2, 10763), 0, 1])]
    used = 0
    rare = 0
    spill0 = 0
    queue_boundary = 0
    inplace_queued = 0
    filter_reduced = False
    for case, (n, y0, y1, c) in enumerate(pairs):
        poly = root / f'{case}.poly'
        poly.write_text(f'n: {n}\nY0: {y0}\nY1: {y1}\nskew: 1\n' +
                        ''.join(f'c{i}: {v}\n' for i, v in enumerate(c)))
        # Width 63 with 16-column segments leaves a final 15-column segment; a
        # one-slot bucket sends almost every sparse hit to a large spill pool, and
        # GNFS_FK_MIN=64 moves prime powers without an FK basis to the rare list.
        variants = [('legacy', {'GNFS_FUSED_SIEVE': '0'}),
                    ('fused', {'GNFS_FUSED_SIEVE': '1'}),
                    ('bitmap-audit', {'GNFS_FUSED_SIEVE': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
                    ('bucket-spill', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_BUCKET_CAP': '1', 'GNFS_FUSED_SPILL_CAP': '100000'}),
                    ('segments', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_SEGMENT_BITS': '4'}),
                    ('segments-spill', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_SEGMENT_BITS': '3', 'GNFS_FUSED_BUCKET_CAP': '1', 'GNFS_FUSED_SPILL_CAP': '100000'}),
                    ('rare', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FK_MIN': '64'}),
                    ('rare-segments-spill', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FK_MIN': '64', 'GNFS_FUSED_SEGMENT_BITS': '4', 'GNFS_FUSED_BUCKET_CAP': '1', 'GNFS_FUSED_SPILL_CAP': '100000'}),
                    ('bucket-overflow', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_BUCKET_CAP': '1', 'GNFS_FUSED_SPILL_CAP': '1', 'GNFS_FUSED_LOCAL_RESCUE': '0'}),
                    ('local-rescue', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_BUCKET_CAP': '1', 'GNFS_FUSED_SPILL_CAP': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
                    ('local-rescue-band', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_ROW_BAND': '4', 'GNFS_FUSED_BUCKET_CAP': '1', 'GNFS_FUSED_SPILL_CAP': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
                    ('row-band-5', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_ROW_BAND': '5', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
                    ('row-band-4', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_ROW_BAND': '4', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
                    ('packed', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_PACKED_BUCKET': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
                    ('packed-band-4', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_PACKED_BUCKET': '1', 'GNFS_FUSED_ROW_BAND': '4', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
                    ('score16', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_SCORE16': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
                    ('score16-packed', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_SCORE16': '1', 'GNFS_FUSED_PACKED_BUCKET': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
                    ('list-overflow', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_LIST_CAP': '1'}),
                    # Resieve: walk instead of the side-0 capture, count+scan+emit, one inline
                    # slot (almost every hit queued), and captured primes of spilled records.
                    ('resieve-walk', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_BUCKETS': '0'}),
                    ('resieve-count', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_SLOTS': '0'}),
                    ('resieve-queue', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_SLOTS': '1'}),
                    ('resieve-spill', {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_BUCKET_CAP': '1', 'GNFS_FUSED_SPILL_CAP': '100000'}),
                    # 2/4 inline slots: in-place CSR with queued pairs (or its fit fallback);
                    # 64-bit offsets forced, and the 32-bit capacity check in the one-pass and
                    # the count pass; bounded candidate chunks; trial division and (a,b) congruence
                    # instead of the lattice-row congruence for the dense primes.
                    ('resieve-slots2', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_SLOTS': '2'}),
                    ('resieve-slots4', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_SLOTS': '4'}),
                    ('csr-wide', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_WIDE_CSR': '1'}),
                    ('hit-cap', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_HIT_CAP': '1'}),
                    ('hit-cap-count', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_HIT_CAP': '1', 'GNFS_RESIEVE_SLOTS': '0'}),
                    ('chunks', {'GNFS_FUSED_SIEVE': '1', 'GNFS_CANDIDATE_CHUNK': '8'}),
                    ('chunks-legacy', {'GNFS_FUSED_SIEVE': '0', 'GNFS_CANDIDATE_CHUNK': '8'}),
                    ('dense-trial', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_COORD': '0'}),
                    ('dense-ab', {'GNFS_FUSED_SIEVE': '1', 'GNFS_RESIEVE_COORD': '1'})]
        expected = None
        peak = 0
        for name, flags in variants:
            directory = root / f'{case}-{name}'
            cmd = [str(binary), str(n), '--poly-file', str(poly), '--B', '100', '--lp', '300',
                   '--width', '63', '--height', '15', '--tiles', '3', '--audit',
                   '--sieve-only', '--relation-dir', str(directory)]
            result = subprocess.run(cmd, env=dict(env, **flags), capture_output=True, text=True, timeout=120)
            assert result.returncode == 0, result.stderr
            rows = [[line for line in shard.read_text().splitlines() if not line.startswith('#')]
                    for shard in sorted(directory.glob('tile-*.rels'), key=lambda x: int(x.stem[5:]))]
            assert any(rows), result.stderr
            if expected is None:
                expected = rows
            assert rows == expected, (case, name)
            counts = {k: int(v) for k, v in re.findall(r'profile count=(\w+) total=(\d+)', result.stderr)}
            if flags.get('GNFS_SIEVE_BITMAP_AUDIT') == '1':
                assert result.stderr.count('sieve_bitmap_audit width=63 height=15 matched_words=30 points=945') == 3, (name, result.stderr)
            if name == 'row-band-5':
                assert counts.get('fused_row_bands') == 9, counts
            if name == 'row-band-4':
                assert counts.get('fused_row_bands') == 12, counts
            if name in ('packed', 'packed-band-4', 'score16-packed'):
                assert counts.get('fused_packed_tiles') == 3, (name, counts)
            if name in ('score16', 'score16-packed'):
                assert counts.get('fused_score16_tiles') == 3, (name, counts)
            if name.startswith('local-rescue'):
                assert counts.get('fused_local_rescues', 0) > 0 and 'fused_bucket_fallback' not in counts, (name, counts)
            assert 'resieve_fallback' not in counts or name.startswith(('queue-cap', 'resieve-queue', 'resieve-slots', 'hit-cap')), (name, counts)
            inplace_queued += counts.get('resieve_inplace_queued', 0)
            before = counts.get('resieve_hits_before_filter', 0)
            after = counts.get('resieve_hits_after_filter', 0)
            assert after <= before, counts
            filter_reduced |= after < before
            if name == 'csr-wide':
                assert counts['resieve_csr_wide0'] + counts['resieve_csr_wide1'] > 0 and counts.get('resieve_csr_wide1') == counts.get('fused_tiles'), counts
            if name == 'hit-cap':
                assert counts.get('resieve_fallback_hcap', 0) > 0, counts
            if name == 'hit-cap-count':
                assert counts.get('resieve_wide_fallback', 0) > 0, counts
            if name.startswith('chunks'):
                assert counts.get('candidate_chunk_splits', 0) > 0, counts
                audits = re.findall(r'audit_reference chunks=(\d+) points_peak=(\d+) point_limit=(\d+)', result.stderr)
                assert len(audits) == 3 and all(int(n) > 1 and 0 < int(peak) <= int(limit) == 8
                                               for n, peak, limit in audits), result.stderr
            if name == 'resieve-queue':
                assert counts['resieve_queued0'] + counts['resieve_queued1'] > 0, counts
                peak = max(counts['resieve_queue_peak0'], counts['resieve_queue_peak1'])
                # The largest per-tile queue fits a queue of exactly that many pairs;
                # one pair less sends that side to count+scan+emit.
                if peak > 1:
                    variants += [('queue-cap-exact', dict(flags, GNFS_RESIEVE_QUEUE_CAP=str(peak))),
                                 ('queue-cap-short', dict(flags, GNFS_RESIEVE_QUEUE_CAP=str(peak - 1)))]
            if name == 'queue-cap-exact':
                assert 'resieve_fallback_queue' not in counts, counts
            if name == 'queue-cap-short':
                assert counts.get('resieve_fallback_queue', 0) > 0, counts
                queue_boundary += 1
            if name == 'resieve-spill':
                spill0 += counts['fused_spilled0']
            if name not in ('legacy', 'bucket-overflow', 'list-overflow', 'chunks', 'chunks-legacy'):
                assert counts.get('fused_tiles') == 3 and 'fused_bucket_fallback' not in counts, (name, counts)
            if name == 'fused':
                used += 1
            elif 'spill' in name:
                assert counts['fused_spilled0'] + counts['fused_spilled1'] > 0, (name, counts)
            if name.startswith('rare'):
                rare += counts['fused_rare0'] + counts['fused_rare1']
            elif name == 'bucket-overflow':
                assert 'count=fused_bucket_fallback total=' in result.stderr, result.stderr
            elif name == 'list-overflow':
                assert 'count=fused_list_fallback total=' in result.stderr, result.stderr
        print(f'degree {len(c)-1}: fused, spill, segments, rare entries and both overflows match legacy per tile')
    assert used == len(pairs)
    assert rare > 0, 'no rare (non-FK) entry was exercised'
    assert spill0 > 0, 'no spilled side-0 record was captured for the resieve'
    assert queue_boundary > 0, 'the resieve queue boundary was not exercised'
    assert inplace_queued > 0, 'no queued pair was placed into an in-place CSR'
    # Preserve the root modulo N while spanning FP32/FP64 coefficient limits.
    # Zero reports are valid here; --audit compares the entire candidate set
    # and residuals against independent integer CPU scoring/norm evaluation.
    for exponent in (100, 1200):
        poly = root / f'large-{exponent}.poly'
        c = [-5 + 10763 * (1 << exponent), 3, -1, 5]
        poly.write_text('n: 10763\nY0: -13\nY1: 2\nskew: 1\n' +
                        ''.join(f'c{i}: {v}\n' for i, v in enumerate(c)))
        reference = None
        for mode in ('0', '1'):
            directory = root / f'large-{exponent}-{mode}'
            cmd = [str(binary), '10763', '--poly-file', str(poly), '--B', '100', '--lp', '300',
                   '--width', '63', '--height', '15', '--tiles', '1', '--audit',
                   '--sieve-only', '--relation-dir', str(directory)]
            result = subprocess.run(cmd, env=dict(env, GNFS_FUSED_SIEVE=mode),
                                    capture_output=True, text=True, timeout=120)
            assert result.returncode == 0, result.stderr
            rows = [line for line in (directory / 'tile-0.rels').read_text().splitlines()
                    if not line.startswith('#')]
            if reference is None:
                reference = rows
            assert rows == reference, exponent
            if mode == '1':
                assert 'count=fused_tiles total=1' in result.stderr, result.stderr
        print(f'{exponent}-bit coefficient scale: exact CPU audit matches')
    # --all keeps the reference path; 16K rows (64 KiB of scores) use two segments.
    blocks = 0
    for label, width, extra in [('all', 63, ['--all']), ('wide', 16384, []), ('default-small', 63, [])]:
        reference = None
        for mode in ('0', '1', 'chunk', 'blocks'):
            if mode in ('chunk', 'blocks') and label == 'default-small':
                continue
            directory = root / f'{label}-{mode}'
            cmd = [str(binary), '10763', '--poly-file', str(root / '0.poly'),
                   '--B', '100', '--lp', '300', '--width', str(width), '--height', '2',
                   '--tiles', '1', '--audit', '--sieve-only', '--relation-dir', str(directory), *extra]
            flags = dict(env, GNFS_FUSED_SIEVE='0' if mode == '0' else '1')
            if label == 'wide' and mode == '1':
                flags['GNFS_SIEVE_BITMAP_AUDIT'] = '1'
            if label == 'default-small' and mode == '1':
                flags.pop('GNFS_FUSED_SIEVE', None)
            if mode == 'chunk':
                flags['GNFS_CANDIDATE_CHUNK'] = '64'
            if mode == 'blocks':
                flags['GNFS_RESIEVE_SLOTS'] = '64'
            result = subprocess.run(cmd, env=flags,
                                    capture_output=True, text=True, timeout=120)
            assert result.returncode == 0, result.stderr
            if label == 'wide' and mode == '1':
                assert 'sieve_bitmap_audit width=16384 height=2 matched_words=1024 points=32768' in result.stderr
            rows = [line for line in (directory / 'tile-0.rels').read_text().splitlines()
                    if not line.startswith('#')]
            assert ('count=fused_tiles' in result.stderr) == (label == 'wide' and mode != '0'), result.stderr
            counts = {k: int(v) for k, v in re.findall(r'profile count=(\w+) total=(\d+)', result.stderr)}
            before = counts.get('resieve_hits_before_filter', 0)
            after = counts.get('resieve_hits_after_filter', 0)
            assert after <= before, counts
            filter_reduced |= after < before
            if mode == 'chunk':
                assert counts.get('candidate_chunk_splits', 0) + counts.get('candidate_chunk_presplits', 0) > 0, counts
                audits = re.findall(r'audit_reference chunks=(\d+) points_peak=(\d+) point_limit=(\d+)', result.stderr)
                assert len(audits) == 1 and int(audits[0][0]) > 1 and 0 < int(audits[0][1]) <= 64, result.stderr
            if mode == 'blocks':
                blocks = max(blocks, counts.get('resieve_inplace_blocks', 0))
            if reference is None:
                reference = rows
            assert rows == reference, label
    # Regression for #66: widths above 2^21 must preserve segment-relative columns in
    # both fused scoring (including spill) and side-0 bucket_hits resieving.
    # Width 2^21 + 8192 puts an entire 8192-column segment at x >= 2^21; B=2,200,000
    # supplies thousands of sparse primes >= w so that segment receives multiple hits
    # and overflows GNFS_FUSED_BUCKET_CAP=1 into the spill pool.
    wide21 = (1 << 21) + 8192
    reference = None
    for name, flags in [
        ('legacy', {'GNFS_FUSED_SIEVE': '0'}),
        ('fused', {'GNFS_FUSED_SIEVE': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ('fused-spill', {'GNFS_FUSED_SIEVE': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1',
                         'GNFS_FUSED_BUCKET_CAP': '1', 'GNFS_FUSED_SPILL_CAP': '100000'}),
    ]:
        directory = root / f'wide21-{name}'
        cmd = [str(binary), '1000000016000000063', '--q-min', '1000000', '--q-max', '1000100',
               '--B', '2200000', '--lp', '2200000', '--k', '1', '--width', str(wide21),
               '--height', '1', '--tiles', '1', '--sieve-only', '--relation-dir', str(directory)]
        result = subprocess.run(cmd, env=dict(env, **flags), capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, result.stderr
        rows = [line for line in (directory / 'tile-0.rels').read_text().splitlines()
                if not line.startswith('#')]
        counts = {k: int(v) for k, v in re.findall(r'profile count=(\w+) total=(\d+)', result.stderr)}
        if name != 'legacy':
            assert counts.get('fused_tiles') == 1 and 'fused_bucket_fallback' not in counts, (name, counts)
            assert counts.get('fused_bucket_records1', 0) > 1000, (name, counts)
            assert f'sieve_bitmap_audit width={wide21} height=1 matched_words={wide21 // 32} points={wide21}' in result.stderr, result.stderr
        if name == 'fused-spill':
            assert counts.get('fused_spilled1', 0) > 1000, counts
        if reference is None:
            reference = rows
        assert rows == reference, (name, len(rows), len(reference))
    # Issue #14: row-band localized scoring (256/512), 2-pass packed bucket, local band
    # overflow rescue (CAP=4, SPILL=16), and 16-bit saturated scores across both profiled
    # and 1-sync non-profiled paths with exact bitmap parity against unfused scoring.
    env_fast = {k: v for k, v in env.items() if k != 'GNFS_PROFILE'}
    band_ref = None
    band_variants = [
        ('unfused', env, {'GNFS_FUSED_SIEVE': '0'}),
        ('full-fused', env, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_ROW_BAND': '0', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ('band-256', env, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_ROW_BAND': '256', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ('band-512', env, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_ROW_BAND': '512', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ('band-256-fast', env_fast, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_ROW_BAND': '256', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ('packed-band-512', env, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_PACKED_BUCKET': '1', 'GNFS_FUSED_ROW_BAND': '512', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ('rescue-cap4-spill16', env, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_ROW_BAND': '256', 'GNFS_FUSED_BUCKET_CAP': '4', 'GNFS_FUSED_SPILL_CAP': '16', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ('rescue-cap4-spill16-fast', env_fast, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_ROW_BAND': '256', 'GNFS_FUSED_BUCKET_CAP': '4', 'GNFS_FUSED_SPILL_CAP': '16', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ('score16-band-512', env, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_SCORE16': '1', 'GNFS_FUSED_ROW_BAND': '512', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
    ]
    for name, base_env, flags in band_variants:
        directory = root / f'band-{name}'
        cmd = [str(binary), '1000000016000000063', '--q-min', '10000', '--q-max', '20000',
               '--B', '10000', '--lp', '20000', '--k', '1', '--width', '4096', '--height', '1024',
               '--tiles', '1', '--sieve-only', '--relation-dir', str(directory)]
        result = subprocess.run(cmd, env=dict(base_env, **flags), capture_output=True, text=True, timeout=180)
        assert result.returncode == 0, (name, result.stderr)
        rows = [line for line in (directory / 'tile-0.rels').read_text().splitlines() if not line.startswith('#')]
        if band_ref is None:
            band_ref = rows
        assert rows == band_ref, (name, len(rows), len(band_ref))
        if flags.get('GNFS_SIEVE_BITMAP_AUDIT') == '1':
            assert 'sieve_bitmap_audit width=4096 height=1024 matched_words=131072 points=4194304' in result.stderr, (name, result.stderr)
        if base_env is env and name != 'unfused':
            counts = {k: int(v) for k, v in re.findall(r'profile count=(\w+) total=(\d+)', result.stderr)}
            assert counts.get('fused_tiles') == 1 and 'fused_bucket_fallback' not in counts, (name, counts)
            if name == 'full-fused':
                assert counts.get('fused_row_bands') == 1, counts
            elif name == 'band-256':
                assert counts.get('fused_row_bands') == 4, counts
            elif name in ('band-512', 'packed-band-512', 'score16-band-512'):
                assert counts.get('fused_row_bands') == 2, (name, counts)
            if name == 'packed-band-512':
                assert counts.get('fused_packed_tiles') == 1, counts
            if name == 'rescue-cap4-spill16':
                assert counts.get('fused_local_rescues', 0) > 0 and 'fused_bucket_fallback' not in counts, counts
            if name == 'score16-band-512':
                assert counts.get('fused_score16_tiles') == 1, counts
    print('Issue #14 row-band (256/512) / 2-pass packed / local rescue (cap=4,spill=16) / score16 exact parity OK')

    # Issue #14: 16K width with 16-bit scores (32 KiB shared) and 64 KiB opt-in dynamic shared memory.
    wide16k_ref = None
    max_dyn_shared = 0
    for name, base_env, flags in [
        ('unfused', env, {'GNFS_FUSED_SIEVE': '0'}),
        ('score16', env, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_SCORE16': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ('score16-fast', env_fast, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_SCORE16': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
    ]:
        directory = root / f'wide16k-{name}'
        cmd = [str(binary), '10763', '--poly-file', str(root / '0.poly'), '--B', '100', '--lp', '300',
               '--width', '16384', '--height', '4', '--tiles', '1', '--audit', '--sieve-only', '--relation-dir', str(directory)]
        result = subprocess.run(cmd, env=dict(base_env, **flags), capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, (name, result.stderr)
        m_sh = re.search(r'max_dynamic_shared=(\d+)', result.stderr)
        if m_sh:
            max_dyn_shared = max(max_dyn_shared, int(m_sh.group(1)))
        rows = [line for line in (directory / 'tile-0.rels').read_text().splitlines() if not line.startswith('#')]
        if wide16k_ref is None:
            wide16k_ref = rows
        assert rows == wide16k_ref, (name, len(rows), len(wide16k_ref))
        if flags.get('GNFS_SIEVE_BITMAP_AUDIT') == '1':
            assert 'sieve_bitmap_audit width=16384 height=4 matched_words=2048 points=65536' in result.stderr, (name, result.stderr)
        if name == 'score16':
            counts = {k: int(v) for k, v in re.findall(r'profile count=(\w+) total=(\d+)', result.stderr)}
            assert counts.get('fused_tiles') == 1 and counts.get('fused_score16_tiles') == 1, counts
    if max_dyn_shared >= 65536:
        for name, base_env, flags in [
            ('optin64k-bits14', env, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_SEGMENT_BITS': '14', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
            ('optin64k-flag', env, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_OPTIN_64K': '1', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
            ('optin64k-fast', env_fast, {'GNFS_FUSED_SIEVE': '1', 'GNFS_FUSED_SEGMENT_BITS': '14', 'GNFS_SIEVE_BITMAP_AUDIT': '1'}),
        ]:
            directory = root / f'wide16k-{name}'
            cmd = [str(binary), '10763', '--poly-file', str(root / '0.poly'), '--B', '100', '--lp', '300',
                   '--width', '16384', '--height', '4', '--tiles', '1', '--audit', '--sieve-only', '--relation-dir', str(directory)]
            result = subprocess.run(cmd, env=dict(base_env, **flags), capture_output=True, text=True, timeout=120)
            assert result.returncode == 0, (name, result.stderr)
            rows = [line for line in (directory / 'tile-0.rels').read_text().splitlines() if not line.startswith('#')]
            assert rows == wide16k_ref, (name, len(rows), len(wide16k_ref))
            assert 'sieve_bitmap_audit width=16384 height=4 matched_words=2048 points=65536' in result.stderr, (name, result.stderr)
            if base_env is env:
                counts = {k: int(v) for k, v in re.findall(r'profile count=(\w+) total=(\d+)', result.stderr)}
                assert counts.get('fused_tiles') == 1 and counts.get('fused_optin_64k_tiles') == 1, (name, counts)
        print(f'Issue #14 16K 64 KiB opt-in shared memory (max_dynamic_shared={max_dyn_shared}) exact parity OK')
    else:
        print(f'Issue #14 16K 64 KiB opt-in skipped (GPU max_dynamic_shared={max_dyn_shared} < 65536)')

assert blocks > 1, 'the in-place CSR never used more than one block'
assert filter_reduced, 'no CSR shrank after residual filtering'
print('fused gates / exact norms / odd row widths / 16K segments / 64K opt-in / score16 / row-band / packed / local rescue / wide>2^21 / spill / rare / both overflow fallbacks / resieve queue OK')
