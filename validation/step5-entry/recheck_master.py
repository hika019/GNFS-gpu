#!/usr/bin/env python3
"""Re-evaluate current master (#54 completion & #25 gate check) on fixed S3-8K and S3-16K regions."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools import bench
from tools.timing_study import certificates

N_RSA129 = (
    '1143816257578888676692357799761466120102182967212423625625618429'
    '35706935245733897830597123563958705058989075147599290026879543541'
)

FULL_REGION_GROUPS = {
    's3_8k_full': ('s3_8k_i1', 's3_8k_i6', 's3_8k_i12', 's3_8k_i6_timing16'),
    's3_16k_full': ('s3_16k_i1', 's3_16k_i6'),
}
SUBREGION_GROUPS = ('s3_8k_220_i1_full', 's3_16k_64_i1_full')
REFERENCE_CERTIFICATES = {
    's3_8k_full': 'b7f0b2224c038864244e74cabd9667af11aa9fe8261f12584df53cca0f12931d',
    's3_16k_full': 'f7c29295dd01b90897dec28fe9b86374b7dbb961c06747eda9076261a447b1f3',
}


def gpu_snapshot():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,driver_version,memory.total,memory.used,memory.free,utilization.gpu,power.draw,clocks.current.sm',
             '--format=csv,noheader'],
            text=True, stderr=subprocess.STDOUT, timeout=10,
        ).strip()
        return out.splitlines()
    except Exception as e:
        return [f'unavailable: {e}']


def run_one(binary, poly, cache_dir, args, env_extra, work_root, label):
    run_dir = work_root / label
    rels_dir = run_dir / 'rels'
    run_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GNFS_NVRTC_CACHE=str(cache_dir), CUDA_CACHE_DISABLE='1')
    env.pop('GNFS_PROFILE', None)
    env.pop('GNFS_NVRTC', None)
    env.pop('GNFS_KERNEL_TIMING', None)
    env.pop('GNFS_KERNEL_SAMPLE_EVERY', None)
    env.update(env_extra)
    cmd = [str(binary), N_RSA129, '--poly-file', str(poly), *args, '--relation-dir', str(rels_dir)]
    t0 = time.monotonic()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    out, err = proc.communicate()
    elapsed = time.monotonic() - t0
    stderr = err.decode('utf-8', errors='replace')
    if proc.returncode != 0:
        raise RuntimeError(f'{label} failed (rc={proc.returncode}):\n{stderr[-2000:]}')
    parsed = bench.parse_log(stderr)
    cert_sha = certificates(rels_dir)
    shutil.rmtree(rels_dir, ignore_errors=True)
    rec = dict(
        label=label,
        process_wall_seconds=elapsed,
        certificate_sha256=cert_sha,
        **parsed,
    )
    return rec


def summarize_group(runs):
    def stats(key):
        vals = [r[key] for r in runs if key in r and r[key] is not None]
        if not vals:
            return None
        return dict(n=len(vals), median=statistics.median(vals), min=min(vals), max=max(vals))
    certs = sorted({r['certificate_sha256'] for r in runs})
    return dict(
        runs=len(runs),
        certificate_hashes=certs,
        all_certificates_match=len(certs) == 1,
        wall_seconds=stats('wall_seconds'),
        process_wall_seconds=stats('process_wall_seconds'),
        queue_wait_seconds=stats('queue_wait_seconds'),
        verify_seconds=stats('verify_seconds'),
        commit_seconds=stats('commit_seconds'),
        gpu_memory_reserved_peak=stats('gpu_memory_reserved_peak'),
        gpu_memory_requested_peak=stats('gpu_memory_requested_peak'),
        gpu_memory_h2d_bytes=stats('gpu_memory_h2d_bytes'),
        gpu_memory_d2h_bytes=stats('gpu_memory_d2h_bytes'),
        sieve_new_relations=stats('sieve_new_relations'),
    )


def validate_certificates(all_groups, check_reference=True):
    """Verify intra-group, cross-group (per full region), and reference certificate hashes."""
    checks = {}
    errors = []
    for region, group_names in FULL_REGION_GROUPS.items():
        per_group = {}
        combined = set()
        for name in group_names:
            runs = all_groups.get(name, [])
            hashes = sorted({r['certificate_sha256'] for r in runs})
            per_group[name] = hashes
            combined.update(hashes)
            if len(hashes) != 1:
                errors.append(f'{region}/{name}: expected 1 unique hash across runs, got {hashes}')
        combined_list = sorted(combined)
        cross_match = len(combined_list) == 1
        if not cross_match:
            errors.append(f'{region}: cross-group certificate mismatch across {group_names}: {per_group}')
        ref = REFERENCE_CERTIFICATES.get(region)
        ref_match = (combined_list == [ref]) if (check_reference and ref is not None) else None
        if check_reference and ref is not None and not ref_match:
            errors.append(f'{region}: certificate {combined_list} != reference {ref}')
        checks[region] = dict(
            groups=list(group_names),
            certificate_hashes=combined_list,
            cross_group_match=cross_match,
            reference_sha256=ref,
            reference_match=ref_match,
        )
    for name in SUBREGION_GROUPS:
        runs = all_groups.get(name, [])
        hashes = sorted({r['certificate_sha256'] for r in runs})
        if len(hashes) != 1:
            errors.append(f'subregion/{name}: expected 1 unique hash, got {hashes}')
        checks[name] = dict(groups=[name], certificate_hashes=hashes, all_match=len(hashes) == 1)
    return checks, errors


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=3)
    p.add_argument('--no-reference-check', action='store_true',
                   help='skip checking full-region hashes against the recorded Windows reference')
    args = p.parse_args()

    binary = args.binary.resolve()
    poly = (ROOT / 'polys/rsa129.poly').resolve()
    sha = hashlib.sha256(binary.read_bytes()).hexdigest()
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()

    s3_8k = ['--B', '6000000', '--lp', '268435456', '--k', '2',
             '--width', '8192', '--height', '4096',
             '--q-min', '1000000', '--q-max', '1003000', '--q-tiles', '8', '--tiles', '1760', '--log-every', '200']
    s3_8k_220 = ['--B', '6000000', '--lp', '268435456', '--k', '2',
                 '--width', '8192', '--height', '4096',
                 '--q-min', '1000000', '--q-max', '1003000', '--q-tiles', '8', '--tiles', '220', '--log-every', '200']
    s3_16k = ['--B', '6000000', '--lp', '268435456', '--k', '2',
              '--width', '16384', '--height', '8192',
              '--q-min', '1000000', '--q-max', '1003000', '--q-tiles', '2', '--tiles', '440', '--log-every', '200']
    s3_16k_64 = ['--B', '6000000', '--lp', '268435456', '--k', '2',
                 '--width', '16384', '--height', '8192',
                 '--q-min', '1000000', '--q-max', '1003000', '--q-tiles', '2', '--tiles', '64', '--log-every', '200']

    result = dict(
        timestamp_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        git_commit=commit,
        platform=platform.platform(),
        binary=str(binary),
        binary_sha256=sha,
        gpu_before=gpu_snapshot(),
        runs={},
        summary={},
    )

    with tempfile.TemporaryDirectory(prefix='gnfs-recheck-') as td:
        root = Path(td)
        cache_dir = root / 'cubin-cache'
        cache_dir.mkdir()
        # Warmup CUBIN cache
        run_one(binary, poly, cache_dir, s3_8k_220 + ['--gpu-inflight', '6'], {}, root, 'warmup')

        # Interleaved S3-8K inflight 1 / 6 / 12 (timing off)
        s3_groups = {'s3_8k_i1': [], 's3_8k_i6': [], 's3_8k_i12': []}
        for r in range(args.rounds):
            order = [('s3_8k_i1', '1'), ('s3_8k_i6', '6'), ('s3_8k_i12', '12')]
            if r % 2 == 1:
                order.reverse()
            for key, infl in order:
                rec = run_one(binary, poly, cache_dir, s3_8k + ['--gpu-inflight', infl], {}, root, f'{key}-r{r}')
                s3_groups[key].append(rec)
                print(f'{key}-r{r}: wall={rec.get("wall_seconds"):.4f}s res={rec.get("gpu_memory_reserved_peak")} cert={rec["certificate_sha256"][:12]}', flush=True)

        # S3-8K timing on (1/16, inflight=6) x rounds
        s3_groups['s3_8k_i6_timing16'] = []
        for r in range(args.rounds):
            rec = run_one(binary, poly, cache_dir, s3_8k + ['--gpu-inflight', '6'],
                          {'GNFS_KERNEL_TIMING': '1', 'GNFS_KERNEL_SAMPLE_EVERY': '16'}, root, f's3_8k_i6_t16-r{r}')
            s3_groups['s3_8k_i6_timing16'].append(rec)
            print(f's3_8k_i6_t16-r{r}: wall={rec.get("wall_seconds"):.4f}s pending={rec.get("gpu_timing_pending")} drop={rec.get("gpu_timing_dropped")}', flush=True)

        # S3-8K 220 tiles inflight=1 full timing (non-overlapped kernel breakdown)
        s3_groups['s3_8k_220_i1_full'] = [
            run_one(binary, poly, cache_dir, s3_8k_220 + ['--gpu-inflight', '1'],
                    {'GNFS_KERNEL_TIMING': '1', 'GNFS_KERNEL_SAMPLE_EVERY': '1'}, root, 's3_8k_220_i1_full')
        ]
        print(f's3_8k_220_i1_full: wall={s3_groups["s3_8k_220_i1_full"][0].get("wall_seconds"):.4f}s', flush=True)

        # Interleaved S3-16K inflight 1 / 6 (timing off)
        k16_groups = {'s3_16k_i1': [], 's3_16k_i6': []}
        for r in range(args.rounds):
            order = [('s3_16k_i1', '1'), ('s3_16k_i6', '6')]
            if r % 2 == 1:
                order.reverse()
            for key, infl in order:
                rec = run_one(binary, poly, cache_dir, s3_16k + ['--gpu-inflight', infl], {}, root, f'{key}-r{r}')
                k16_groups[key].append(rec)
                print(f'{key}-r{r}: wall={rec.get("wall_seconds"):.4f}s res={rec.get("gpu_memory_reserved_peak")} cert={rec["certificate_sha256"][:12]}', flush=True)

        # S3-16K 64 tiles inflight=1 full timing
        k16_groups['s3_16k_64_i1_full'] = [
            run_one(binary, poly, cache_dir, s3_16k_64 + ['--gpu-inflight', '1'],
                    {'GNFS_KERNEL_TIMING': '1', 'GNFS_KERNEL_SAMPLE_EVERY': '1'}, root, 's3_16k_64_i1_full')
        ]
        print(f's3_16k_64_i1_full: wall={k16_groups["s3_16k_64_i1_full"][0].get("wall_seconds"):.4f}s', flush=True)

        all_groups = {**s3_groups, **k16_groups}
        result['runs'] = all_groups
        result['summary'] = {k: summarize_group(v) for k, v in all_groups.items()}
        checks, errors = validate_certificates(all_groups, check_reference=not args.no_reference_check)
        result['certificate_checks'] = checks
        result['certificate_errors'] = errors

    result['gpu_after'] = gpu_snapshot()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'Wrote {args.out}', flush=True)
    if errors:
        raise RuntimeError('Certificate verification failed:\n  ' + '\n  '.join(errors))


if __name__ == '__main__':
    main()
