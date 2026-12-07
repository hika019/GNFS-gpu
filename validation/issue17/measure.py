"""Interleaved A/B measurement for Issue #17 (MEM-05 residual & survivor compaction).

Compares master vs issue17 on identical fixed regions (S3-8K, S3-16K, asymmetric 32-bit
and 64-bit large-prime wide-cofactor workloads), asserting bit-for-bit identical ordered
relation certificates and progress counters while measuring D2H bytes, VRAM peaks,
compaction overlap window, host peak RSS, kernel timings, and wall time.
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from tools.bench import execute, manifest, parse_log, relation_stats

N = '114381625757888867669235779976146612010218296721242362562561842935706935245733897830597123563958705058989075147599290026879543541'
POLY = str(REPO / 'polys/rsa129.poly')

WORKLOADS = {
    's3_8k': [
        '--B', '6000000', '--lp', '268435456', '--k', '2',
        '--q-min', '1000000', '--q-max', '1003000',
        '--width', '8192', '--height', '4096', '--q-tiles', '8',
        '--tiles', '1760', '--gpu-inflight', '6', '--log-every', '100',
    ],
    's3_16k': [
        '--B', '6000000', '--lp', '268435456', '--k', '2',
        '--q-min', '1000000', '--q-max', '1003000',
        '--width', '16384', '--height', '8192', '--q-tiles', '2',
        '--tiles', '440', '--gpu-inflight', '6', '--log-every', '100',
    ],
    'wide_asym_32': [
        '--B', '6000000', '--lpb0', '28', '--lpb1', '28', '--k', '3',
        '--mfb0', '56', '--mfb1', '84',
        '--q-min', '1000000', '--q-max', '1003000',
        '--width', '8192', '--height', '4096', '--q-tiles', '4',
        '--tiles', '160', '--gpu-inflight', '6', '--log-every', '40',
    ],
    'wide_asym_64': [
        '--B', '6000000', '--lpb0', '33', '--lpb1', '33', '--k', '3',
        '--mfb0', '64', '--mfb1', '96',
        '--q-min', '1000000', '--q-max', '1003000',
        '--width', '8192', '--height', '4096', '--q-tiles', '2',
        '--tiles', '32', '--gpu-inflight', '6', '--log-every', '16',
    ],
}


def ordered_cert_sha256(rels_dir):
    h = hashlib.sha256()
    for shard in sorted(Path(rels_dir).glob('tile-*.rels'), key=lambda f: int(f.stem[5:])):
        for line in shard.read_text(encoding='ascii').splitlines():
            if not line.startswith('#'):
                h.update((line + '\n').encode('ascii'))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', type=Path, required=True)
    ap.add_argument('--new', type=Path, required=True)
    ap.add_argument('--runfiles', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--json-out', type=Path, required=True)
    ap.add_argument('--rounds', type=int, default=3)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    base_env = {k: v for k, v in os.environ.items() if not k.startswith('GNFS_')}
    base_env.update(
        CUDA_CACHE_DISABLE='1',
        GNFS_NVRTC_CACHE=str(args.out / 'warm-cache'),
        RUNFILES_DIR=str(args.runfiles.resolve()),
        LD_LIBRARY_PATH='/usr/lib/wsl/lib',
    )
    binaries = {'master': args.base.resolve(), 'issue17': args.new.resolve()}
    info = manifest(REPO, sys.argv, 'issue17: side-specific residual compression and survivor compaction A/B')
    info['binary_sha256'] = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in binaries.items()}

    runs = []
    refs = {}

    def run_one(workload, label, round_no, timing=False, sample_every=16, override_tiles=None, override_inflight=None, warmup=False):
        tag = f'{workload}-{label}-r{round_no}' + (f'-t{sample_every}' if timing else '') + ('-warmup' if warmup else '')
        folder = args.out / tag
        folder.mkdir(parents=True, exist_ok=True)
        rels = folder / 'rels'
        extra = list(WORKLOADS[workload])
        if override_tiles is not None:
            idx = extra.index('--tiles')
            extra[idx + 1] = str(override_tiles)
        if override_inflight is not None:
            idx = extra.index('--gpu-inflight')
            extra[idx + 1] = str(override_inflight)
        cmd = [str(binaries[label]), N, '--poly-file', POLY] + extra + ['--relation-dir', str(rels)]
        env = dict(base_env)
        env['GNFS_KERNEL_TIMING'] = '1' if timing else '0'
        if timing:
            env['GNFS_KERNEL_SAMPLE_EVERY'] = str(sample_every)
        code, wall, rss = execute(cmd, folder / 'stdout.log', folder / 'stderr.log', env)
        log = (folder / 'stderr.log').read_text(encoding='utf-8', errors='replace')
        if code != 0:
            raise RuntimeError(f'{tag} failed ({code}):\n{log[-4000:]}')
        rec = dict(
            workload=workload, label=label, round=round_no, timing=timing,
            sample_every=sample_every if timing else 0,
            override_tiles=override_tiles, override_inflight=override_inflight,
            warmup=warmup, exit_code=code, process_wall_seconds=wall,
            peak_rss_bytes=rss,
        )
        rec.update(parse_log(log))
        rec.update(relation_stats(rels))
        rec['ordered_certificates_sha256'] = ordered_cert_sha256(rels)
        if not warmup:
            key = (workload, override_tiles)
            ref = refs.setdefault(key, {
                'ordered_certificates_sha256': rec['ordered_certificates_sha256'],
                'unique_sha256': rec['unique_sha256'],
                'progress_residual_candidates': rec.get('progress_residual_candidates'),
                'progress_gpu_cofactor_sides': rec.get('progress_gpu_cofactor_sides'),
                'progress_gpu_rejected_sides': rec.get('progress_gpu_rejected_sides'),
            })
            for field, expected in ref.items():
                if rec.get(field) != expected:
                    raise AssertionError(f'Mismatch on {tag} field {field}: got {rec.get(field)} != {expected}')
        runs.append(rec)
        print(json.dumps({
            'tag': tag,
            'wall': round(rec.get('wall_seconds', 0), 3),
            'd2h_mb': round(rec.get('gpu_memory_d2h_bytes', 0) / 1e6, 2),
            'req_mb': round(rec.get('gpu_memory_requested_peak', 0) / 1e6, 1),
            'res_mb': round(rec.get('gpu_memory_reserved_peak', 0) / 1e6, 1),
            'rss_mb': round((rec.get('peak_rss_bytes') or 0) / 1e6, 1),
            'cert': rec['ordered_certificates_sha256'][:12],
        }), flush=True)
        return rec

    # Warm up CUBIN cache for both binaries.
    for label in ('master', 'issue17'):
        run_one('s3_8k', label, 0, override_tiles=16, warmup=True)

    # Interleaved A/B (n=rounds) with kernel timing off.
    for workload in ('s3_8k', 's3_16k', 'wide_asym_32', 'wide_asym_64'):
        for r in range(1, args.rounds + 1):
            order = ('master', 'issue17') if r % 2 == 1 else ('issue17', 'master')
            for label in order:
                run_one(workload, label, r, timing=False)

    # Kernel timing comparison (sample_every=16 full runs + inflight=1 exact 64-tile S3-16K).
    for workload in ('s3_8k', 's3_16k'):
        for label in ('master', 'issue17'):
            run_one(workload, label, 1, timing=True, sample_every=16)
    for label in ('master', 'issue17'):
        run_one('s3_16k', label, 1, timing=True, sample_every=1, override_tiles=64, override_inflight=1)

    # Summarize interleaved A/B metrics.
    metrics = (
        'wall_seconds', 'process_wall_seconds', 'backend_seconds', 'host_seconds',
        'verify_seconds', 'commit_seconds', 'queue_wait_seconds',
        'gpu_memory_requested_peak', 'gpu_memory_live_bucket_peak', 'gpu_memory_reserved_peak',
        'gpu_memory_h2d_bytes', 'gpu_memory_d2h_bytes', 'gpu_memory_allocs', 'gpu_memory_cache_hits',
        'peak_rss_bytes', 'unique_relations', 'raw_relations',
        'cofactor_compaction_filtered_candidates', 'cofactor_compaction_kept_candidates',
        'cofactor_compaction_res_uncompressed_bytes', 'cofactor_compaction_res_compressed_bytes',
        'cofactor_compaction_pre_bytes_peak', 'cofactor_compaction_post_bytes_peak',
        'cofactor_compaction_overlap_bytes_peak', 'cofactor_compaction_overlap_ns_total',
        'cofactor_compaction_overlap_ns_max',
    )
    summary = {}
    for workload in WORKLOADS:
        summary[workload] = {}
        for label in ('master', 'issue17'):
            subset = [r for r in runs if not r['warmup'] and not r['timing'] and r['workload'] == workload and r['label'] == label]
            s = {'n': len(subset), 'ordered_certificates_sha256': subset[0]['ordered_certificates_sha256']}
            for m in metrics:
                vals = [r[m] for r in subset if isinstance(r.get(m), (int, float))]
                if len(vals) == len(subset) and vals:
                    s[m] = {'median': statistics.median(vals), 'min': min(vals), 'max': max(vals)}
            summary[workload][label] = s

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps({'manifest': info, 'summary': summary, 'runs': runs}, indent=1) + '\n')
    print('DONE ->', args.json_out, flush=True)


if __name__ == '__main__':
    main()
