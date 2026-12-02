"""Collect the #54 step-5 entry evidence from out/step5-entry into this directory.

Run from the repository root: py -I validation/step5-entry/export_results.py
Reads local outputs (not committed) and writes small JSON/CSV summaries here.
"""
import csv
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'out' / 'step5-entry'
DST = Path(__file__).resolve().parent
TRACES = {  # name -> (description, depth)
    'seg-i6-0000': ('S3 tiles 0-99, inflight 6 (default)', 6),
    'seg-i6-0800': ('S3 tiles 800-899, inflight 6 (default)', 6),
    'seg-i6-1600': ('S3 tiles 1600-1699, inflight 6 (default)', 6),
    'seg-i12-0800': ('S3 tiles 800-899, inflight 12', 12),
    'seg-i1-0800': ('S3 tiles 800-899, inflight 1', 1),
    'seg-i6-0000.whole': ('S3 tiles 0-99, inflight 6, whole window incl. startup/drain', 6),
    'wide128': ('known 128-bit cofactor fixture, 1 tile', 1),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def main():
    summaries, rows = {}, []
    for name, (desc, depth) in TRACES.items():
        d = json.loads((SRC / 'nsys' / f'{name}.summary.json').read_text(encoding='utf-8'))
        stage = d['stage_kernel_ms_all_tiles']
        total = sum(stage.values()) or 1
        p, ia = d['per_tile_chain'], d['idle_attribution']
        tiles = max(d['window_tiles_submitted'], 1)
        rows.append({
            'trace': name, 'description': desc, 'inflight': depth, 'native_wall_s': d['native_log'].get('wall_seconds'),
            'window_ms': round(d['window_ms'], 3), 'window_tiles': d['window_tiles_submitted'],
            'window_ms_per_tile': round(d['window_ms'] / tiles, 4),
            'gpu_busy_ms_per_tile': round(d['gpu_busy_ms_per_tile'], 4),
            'gpu_busy_fraction': round(d['gpu_busy_fraction'], 4), 'gpu_idle_fraction': round(d['gpu_idle_fraction'], 4),
            'idle_gaps': d['idle_gaps']['count'], 'idle_gaps_per_tile': round(d['idle_gaps']['count'] / tiles, 2),
            'idle_gap_median_us': round(d['idle_gaps']['median_us'], 2),
            'idle_with_submit_api': round(ia['exclusive_first_match'].get('submit', 0), 4),
            'idle_all_threads_in_sync': round(ia['exclusive_first_match'].get('sync', 0), 4),
            'idle_pipeline_below_depth': round(ia['fraction_pipeline_below_depth'], 4),
            'mean_concurrent_kernels_when_busy': round(d['mean_concurrent_kernels_when_busy'], 3),
            'time_share_exactly_one_kernel': round(d['concurrent_kernels_time_share'].get('1', 0), 4),
            'static_warp_fill_upper_bound': round(d['static_warp_fill_upper_bound_time_avg'], 4),
            'tile_life_ms': round(p['life_ms'], 3), 'tile_exec_share': round(p['exec_share_of_life'], 4),
            'tile_queued_share': round(p['queued_share_of_life'], 4), 'tile_host_gap_share': round(p['host_gap_share_of_life'], 4),
            **{f'kernel_share_{k}': round(v / total, 4) for k, v in sorted(stage.items())},
        })
        d['kernels'] = d['kernels'][:15]
        summaries[name] = d
    (DST / 'nsys-summary.json').write_text(json.dumps(summaries, indent=1) + '\n', encoding='utf-8')
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with (DST / 'nsys-traces.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for name, out in (('seg-i6-0800', 'kernels-s3-tiles800.csv'), ('wide128', 'kernels-wide128.csv')):
        ks = json.loads((SRC / 'nsys' / f'{name}.summary.json').read_text(encoding='utf-8'))['kernels']
        with (DST / out).open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=[k for k in ks[0] if k != 'stage_ms'] + ['stage_ms'])
            w.writeheader()
            w.writerows({**k, 'stage_ms': json.dumps(k['stage_ms'], sort_keys=True)} for k in ks)

    inflight = json.loads((SRC / 'inflight-summary.json').read_text(encoding='utf-8'))
    (DST / 'inflight.json').write_text(json.dumps(inflight, indent=1) + '\n', encoding='utf-8')
    bench = json.loads((SRC / 'bench-s3-i6-off' / 'bench.json').read_text(encoding='utf-8'))
    keep = ('run', 'exit_code', 'wall_seconds', 'process_wall_seconds', 'verify_seconds', 'commit_seconds',
            'queue_wait_seconds', 'host_seconds', 'raw_relations', 'unique_relations', 'unique_sha256',
            'unique_relations_per_second', 'gpu_memory_reserved_peak', 'gpu_memory_h2d_bytes', 'gpu_memory_d2h_bytes', 'nvrtc_cache')
    import sys
    sys.path.insert(0, str(ROOT))
    from tools import timing_study
    baseline = {'label': bench['manifest']['label'], 'runs': [
        {**{k: r.get(k) for k in keep},
         'certificate_sha256': timing_study.certificates(SRC / 'bench-s3-i6-off' / f'run-{r["run"]}' / 'rels')}
        for r in bench['runs']],
        'stats': {k: v for k, v in bench['stats'].items() if k in keep}}
    (DST / 'baseline-s3-inflight6.json').write_text(json.dumps(baseline, indent=1) + '\n', encoding='utf-8')

    with (DST / 'gpu-time.csv').open('w', newline='', encoding='utf-8') as f:
        f.write('label,start_utc,end_utc,elapsed_seconds,exit_code\n')
        f.write((SRC / 'gpu-time.log').read_text(encoding='utf-8'))

    executed = DST / 'executed'
    executed.mkdir(exist_ok=True)
    for name in ('gpurun.sh', 's3seg.sh', 's3win.sh', 'inflight.sh', 'inflight_summary.py'):
        shutil.copyfile(SRC / name, executed / name)
    (DST / 'ncu-permission.txt').write_text(
        '# ncu --launch-count 1 --section SpeedOfLight on the 128-bit fixture'
        ' (its exit 1 is the fixture run without --relation-dir)\n'
        + '\n'.join(l for l in (SRC / 'ncu' / 'probe.log').read_text(encoding='utf-8').splitlines()
                    if l.startswith('==ERROR==')) + '\n'
        + '# nsys profile --gpu-metrics-devices=0 (refused before launch)\n'
        'Illegal --gpu-metrics-devices argument: 0.\n'
        'Insufficient privilege, see https://developer.nvidia.com/ERR_NVGPUCTRPERM.\n', encoding='utf-8')

    binary = SRC / 'gnfs_native.exe'
    manifest = {
        'git_commit_of_binary_source': run(['git', '-C', str(ROOT), 'rev-parse', 'origin/master']),
        'binary_sha256': sha(binary),
        'binary_note': 'same SHA-256 as validation/step4 (native source 0baf3f5); built by bazel build //:gnfs_native',
        'inputs': {'polys/rsa129.poly': sha(ROOT / 'polys/rsa129.poly'),
                   'validation/step4/wide128.poly': sha(ROOT / 'validation/step4/wide128.poly')},
        'nvrtc_cache': 'warm CUBIN cache copied from out/step4/s3-sampled-final/warm-cache (hit in every run); CUDA_CACHE_DISABLE=1',
        'env': {'GNFS_KERNEL_TIMING': '0 (event timing off)', 'GNFS_PROFILE': 'unset'},
        'os': platform.platform(), 'gpu': run(['nvidia-smi', '--query-gpu=name,driver_version,vbios_version,power.limit,driver_model.current', '--format=csv,noheader']),
        'nsys': run([r'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe', '--version']),
        'ncu': 'Nsight Compute 2026.3.1 (ERR_NVGPUCTRPERM, see ncu-permission.txt)',
        'nsys_options': '-t cuda -s none --cpuctxsw=none --cuda-event-trace=false (CPU sampling/context switches need admin; not used)',
        'reports': {str(p.relative_to(ROOT)).replace('\\', '/'): {'bytes': p.stat().st_size, 'sha256': sha(p)}
                    for p in sorted((SRC / 'nsys').glob('*.nsys-rep'))},
        's3_reference': {'tiles': 1760, 'raw_relations': 64177, 'unique_relations': 64153,
                         'unique_sha256': '6e739e248aa71cb673b98db914c94c9d1b614bc25289d1fb4dd1c278984c9400',
                         'certificate_sha256': 'b7f0b2224c038864244e74cabd9667af11aa9fe8261f12584df53cca0f12931d'},
        'wide128_expected_relation': '2,1:8000000b,80000407,800007d1,4000e58bb:25',
    }
    (DST / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n', encoding='utf-8')
    files = sorted(p for p in DST.rglob('*') if p.is_file() and p.name != 'sha256.json' and '__pycache__' not in p.parts)
    (DST / 'sha256.json').write_text(json.dumps({str(p.relative_to(DST)).replace('\\', '/'): sha(p) for p in files}, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
