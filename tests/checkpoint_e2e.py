"""End-to-end crash, corruption, and budget-change resume test for Issue #38.

Exercises a real deterministic gnfs_cpu (and optionally gnfs_native with --gpu)
sieve-only job across 6 tiles:
  1. Pre-flight RAM/disk/VRAM check (pass + early failure on impossible budget).
  2. Baseline clean run (6 tiles) -> canonical sorted relations SHA-256 & count.
  3. Mid-run stop (tiles 0..2), orphan .tmp injection + tile-2 shard truncation
     -> audit_and_recover_relation_dir verifies valid tiles 0..1 untouched
     (identical SHA-256 and st_mtime_ns), tile 2 quarantined, orphan .tmp
     cleaned, lost work bounded to <= 1 tile.
  4. Resume under DIFFERENT memory/batch budgets -> verifies final canonical
     relations SHA-256 is 100% identical to baseline!
  5. Measures and prints checkpoint_overhead_pct, max_lost_work_tiles,
     peak_disk_bytes, and peak_rss_bytes.
"""
import argparse
import json
from pathlib import Path
import struct
import sys
import tempfile
import time

try:
    from python.runfiles import runfiles
except ImportError:
    runfiles = None

from tools import checkpoint as cp


def _resolve_binary(arg: str) -> Path:
    path = Path(arg)
    if path.is_file():
        return path.resolve()
    if runfiles is not None:
        resolved = runfiles.Create().Rlocation(arg)
        if resolved:
            return Path(resolved).resolve()
    raise FileNotFoundError(f'cannot resolve binary path: {arg}')


def _run_collector(
    binary: Path,
    *,
    n_decimal: str,
    poly_file: Path,
    relation_dir: Path,
    tiles: int,
    batch: int,
    host_mem_mib: int,
    gpu_mem_mib: int,
    use_gpu: bool,
) -> dict:
    cmd = [
        str(binary),
        n_decimal,
        '--poly-file', str(poly_file),
        '--B', '100',
        '--lp', '300',
        '--width', '64',
        '--height', '16',
        '--all',
        '--sieve-only',
        '--relation-dir', str(relation_dir),
        '--tiles', str(tiles),
        '--batch', str(batch),
        '--host-memory-budget-mib', str(host_mem_mib),
        '--gpu-memory-budget-mib', str(gpu_mem_mib),
        '--log-every', '1',
    ]
    if not use_gpu:
        cmd.insert(2, '--cpu')
    res = cp.run_with_resource_metrics(cmd, timeout=120)
    assert res['returncode'] == 0, f'collector failed (rc={res["returncode"]}):\n{res["stderr"]}'
    return res


def _verify_la_checkpoint_cycle(la_dir: Path) -> dict:
    """Exercise Krylov/Msieve LA checkpoint write -> validate -> corrupt -> reject -> restore."""
    la_dir.mkdir(parents=True, exist_ok=True)
    rows, dense, cols = 64, 16, 80
    mat_path = la_dir / 'job.dat.mat'
    mat_path.write_bytes(struct.pack('<3I', rows, dense, cols) + (b'\x55' * 128))
    chk_path = la_dir / 'job.dat.chk'
    chk_payload = (
        struct.pack('<4I', cols, 24, 10, 64)
        + (b'\x33' * (7 * 64 * 8 + 64 * 4))
        + struct.pack('<I', 64)
        + (b'\x44' * (5 * cols * 8))
    )
    chk_path.write_bytes(chk_payload)

    cp.write_la_checkpoint_manifest(
        la_dir,
        stage='msieve_lanczos',
        matrix_path=mat_path,
        iteration=10,
        total_iterations=64,
        block_width=64,
        random_seed=17,
        vector_files=['job.dat.chk'],
        max_lost_iterations=5,
    )
    ok_res = cp.validate_la_checkpoint(
        la_dir,
        expected_stage='msieve_lanczos',
        expected_matrix_path=mat_path,
        expected_random_seed=17,
        min_iteration=1,
    )
    assert ok_res.valid and ok_res.safe_action == 'resume', ok_res.reasons

    # Inject bit-flip into job.dat.chk -> MUST reject cleanly
    flipped = bytearray(chk_payload)
    flipped[100] ^= 0x01
    chk_path.write_bytes(bytes(flipped))
    bad_res = cp.validate_la_checkpoint(
        la_dir,
        expected_stage='msieve_lanczos',
        expected_matrix_path=mat_path,
        expected_random_seed=17,
    )
    assert (not bad_res.valid) and bad_res.safe_action == 'restart_from_last_valid_checkpoint'

    # Restore valid checkpoint -> passes again
    chk_path.write_bytes(chk_payload)
    restored = cp.validate_la_checkpoint(
        la_dir,
        expected_stage='msieve_lanczos',
        expected_matrix_path=mat_path,
        expected_random_seed=17,
    )
    assert restored.valid, restored.reasons
    return restored.to_dict()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('binary', help='gnfs_cpu (or gnfs_native when --gpu is passed)')
    parser.add_argument('gpu_binary', nargs='?', default=None, help='optional gnfs_native binary')
    parser.add_argument('--gpu', action='store_true', help='run collector on GPU instead of --cpu')
    args = parser.parse_args(argv)

    use_gpu = bool(args.gpu)
    target_arg = args.gpu_binary if (use_gpu and args.gpu_binary) else args.binary
    binary = _resolve_binary(target_arg)

    n_decimal = '100160063'
    total_tiles = 6
    seed = 17
    e2e_started = time.perf_counter()

    with tempfile.TemporaryDirectory(prefix='gnfs-checkpoint-e2e-') as tmp:
        root = Path(tmp)
        poly_file = root / 'job.poly'
        baseline_rels = root / 'baseline_rels'
        resume_rels = root / 'resume_rels'
        work_dir = root / 'work'
        work_dir.mkdir()

        # 0. Pre-flight resource check (valid pass + impossible-budget early reject)
        pf_ok = cp.preflight_resource_check(
            work_dir,
            vram_budget_bytes=(16 * 1024 * 1024 if use_gpu else 0),
            host_ram_budget_bytes=4 * 1024 * 1024,
            disk_budget_bytes=4 * 1024 * 1024,
        )
        pf_ok.raise_if_failed()

        pf_fail = cp.preflight_resource_check(
            work_dir,
            disk_budget_bytes=10**18,  # 1 exabyte: must fail preflight early
        )
        assert not pf_fail.ok, 'expected impossible disk budget to fail preflight'

        # Generate deterministic polynomial once for both baseline & crash/resume runs
        plan_cmd = [
            str(binary), n_decimal, '--cpu', '--plan', '--write-poly', str(poly_file),
            '--B', '100', '--lp', '300', '--width', '64', '--height', '16', '--all',
        ]
        if use_gpu:
            plan_cmd.remove('--cpu')
        plan_res = cp.run_with_resource_metrics(plan_cmd, timeout=60)
        assert plan_res['returncode'] == 0, plan_res['stderr']
        poly_sha256 = cp.file_sha256(poly_file)

        # 1. Baseline clean run (6 tiles)
        base_run = _run_collector(
            binary,
            n_decimal=n_decimal,
            poly_file=poly_file,
            relation_dir=baseline_rels,
            tiles=total_tiles,
            batch=4096,
            host_mem_mib=256,
            gpu_mem_mib=1024,
            use_gpu=use_gpu,
        )
        baseline_digest = cp.canonical_relations_digest(baseline_rels)
        assert baseline_digest['tiles'] == total_tiles, baseline_digest
        assert baseline_digest['raw_count'] > 0, baseline_digest

        # 2. Simulated interrupted run: collect tiles 0..2 under Budget A
        planner = cp.CheckpointIntervalPlanner(
            max_lost_work_seconds=30.0,
            max_io_bytes_per_second=64 * 1024 * 1024,
            max_overhead_fraction=0.02,
        )
        peak_disk_bytes = 0
        peak_rss_bytes = base_run['peak_rss_bytes'] or 0

        phase1 = _run_collector(
            binary,
            n_decimal=n_decimal,
            poly_file=poly_file,
            relation_dir=resume_rels,
            tiles=3,
            batch=4096,
            host_mem_mib=256,
            gpu_mem_mib=1024,
            use_gpu=use_gpu,
        )
        if phase1['peak_rss_bytes']:
            peak_rss_bytes = max(peak_rss_bytes, phase1['peak_rss_bytes'])

        settings_fp = (resume_rels / 'manifest.txt').read_text(encoding='utf-8').strip()
        manifest_store = cp.JobManifestStore(work_dir / 'job_manifest.json')
        manifest_store.create_or_load(
            job_id='checkpoint-e2e-6tiles',
            n_decimal=n_decimal,
            poly_sha256=poly_sha256,
            settings_fingerprint=settings_fp,
            deterministic_seed=seed,
            vram_budget_bytes=1024 * 1024 * 1024,
            host_ram_budget_bytes=256 * 1024 * 1024,
            disk_budget_bytes=64 * 1024 * 1024,
            checkpoint_interval_seconds=30.0,
            checkpoint_io_budget_bytes_per_min=64 * 1024 * 1024,
            max_lost_work_units=1,
        )
        planner.record_checkpoint_write(
            manifest_store.last_write_seconds,
            manifest_store.last_write_bytes,
            current_disk_bytes=cp.measure_dir_bytes(resume_rels) + cp.measure_dir_bytes(work_dir),
        )

        # Record durable commits + completion for tiles 0, 1, 2
        expected_checksums: dict[str, str] = {}
        for idx in range(3):
            shard = resume_rels / f'tile-{idx}.rels'
            assert shard.is_file(), f'missing expected shard {shard}'
            sha = cp.file_sha256(shard)
            expected_checksums[shard.name] = sha
            rel_count = sum(
                1 for ln in shard.read_text(encoding='ascii').splitlines()
                if ln and not ln.startswith('#')
            )
            manifest_store.register_work(idx, total_subregions=1)
            manifest_store.record_durable_commit(
                idx,
                relations_committed=rel_count,
                relations_sha256=sha,
                processed_subregions=1,
                artifact_name=shard.name,
                artifact_size_bytes=shard.stat().st_size,
            )
            manifest_store.mark_work_completed(idx)
            planner.record_checkpoint_write(
                manifest_store.last_write_seconds,
                manifest_store.last_write_bytes,
                current_disk_bytes=cp.measure_dir_bytes(resume_rels) + cp.measure_dir_bytes(work_dir),
            )

        # Snapshot valid tiles 0 and 1 before injecting crash/corruption
        preserved_before = {
            f'tile-{idx}.rels': (
                (resume_rels / f'tile-{idx}.rels').read_bytes(),
                cp.file_sha256(resume_rels / f'tile-{idx}.rels'),
                (resume_rels / f'tile-{idx}.rels').stat().st_mtime_ns,
            )
            for idx in (0, 1)
        }

        # 3. Inject mid-run kill artifacts + shard corruption on tile 2:
        #    - orphan tile-2.rels.tmp (mid-commit crash)
        #    - truncate tile-2.rels (corrupted shard on disk)
        orphan_tmp = resume_rels / 'tile-2.rels.tmp'
        orphan_tmp.write_text('# GNFS-GPU tile 2 partial tmp\n', encoding='ascii')
        tile2 = resume_rels / 'tile-2.rels'
        tile2_raw = tile2.read_bytes()
        tile2.write_bytes(tile2_raw[:max(1, len(tile2_raw) // 2)])

        peak_disk_bytes = max(
            peak_disk_bytes,
            cp.measure_dir_bytes(resume_rels) + cp.measure_dir_bytes(work_dir),
        )

        # Audit & recover relation dir
        recovery = cp.audit_and_recover_relation_dir(
            resume_rels,
            expected_checksums=expected_checksums,
            quarantine=True,
        )
        assert recovery.valid_tiles == [0, 1], recovery.to_dict()
        assert recovery.corrupted_tiles_recovered == [2], recovery.to_dict()
        assert 'tile-2.rels.tmp' in recovery.tmp_cleaned, recovery.to_dict()
        assert recovery.max_lost_work_tiles <= 1, recovery.to_dict()
        assert not tile2.exists(), 'corrupted tile-2.rels should have been quarantined'
        assert not orphan_tmp.exists(), 'orphan .tmp should have been cleaned'

        # Verify valid tiles 0..1 were NOT touched by recovery
        for name, snap in preserved_before.items():
            p = resume_rels / name
            assert (p.read_bytes(), cp.file_sha256(p), p.stat().st_mtime_ns) == snap, (
                f'valid shard {name} modified during recovery'
            )

        # Mark tile 2 failed/retryable in manifest (#41) and register remaining tiles 3..5
        manifest_store.mark_work_failed(2, reason='corrupted shard quarantined on recovery')
        for idx in range(3, total_tiles):
            manifest_store.register_work(idx, total_subregions=1)
        assert manifest_store.state['completed_watermark'] == 2
        assert manifest_store.pending_or_retryable_work_ids() == [2, 3, 4, 5]

        # 4. Resume under a DIFFERENT memory/batch budget (Budget B)
        resumed_store = cp.JobManifestStore(work_dir / 'job_manifest.json')
        resumed_store.create_or_load(
            job_id='checkpoint-e2e-6tiles',
            n_decimal=n_decimal,
            poly_sha256=poly_sha256,
            settings_fingerprint=settings_fp,
            deterministic_seed=seed,
            vram_budget_bytes=512 * 1024 * 1024,
            host_ram_budget_bytes=128 * 1024 * 1024,
            disk_budget_bytes=64 * 1024 * 1024,
            checkpoint_interval_seconds=45.0,
            checkpoint_io_budget_bytes_per_min=32 * 1024 * 1024,
            max_lost_work_units=1,
        )
        assert resumed_store.state['resume_count'] == 1
        assert len(resumed_store.state['budget_history']) == 1

        phase2 = _run_collector(
            binary,
            n_decimal=n_decimal,
            poly_file=poly_file,
            relation_dir=resume_rels,
            tiles=total_tiles,
            batch=512,
            host_mem_mib=128,
            gpu_mem_mib=512,
            use_gpu=use_gpu,
        )
        if phase2['peak_rss_bytes']:
            peak_rss_bytes = max(peak_rss_bytes, phase2['peak_rss_bytes'])

        # Valid tiles 0..1 MUST remain completely untouched even after resume!
        for name, snap in preserved_before.items():
            p = resume_rels / name
            assert (p.read_bytes(), cp.file_sha256(p), p.stat().st_mtime_ns) == snap, (
                f'valid shard {name} modified during resumed collection'
            )

        # Record durable commits & completion for recovered tile 2 and new tiles 3..5
        for idx in range(2, total_tiles):
            shard = resume_rels / f'tile-{idx}.rels'
            assert shard.is_file(), f'missing resumed shard {shard}'
            sha = cp.file_sha256(shard)
            rel_count = sum(
                1 for ln in shard.read_text(encoding='ascii').splitlines()
                if ln and not ln.startswith('#')
            )
            resumed_store.record_durable_commit(
                idx,
                relations_committed=rel_count,
                relations_sha256=sha,
                processed_subregions=1,
                artifact_name=shard.name,
                artifact_size_bytes=shard.stat().st_size,
            )
            resumed_store.mark_work_completed(idx)
            planner.record_checkpoint_write(
                resumed_store.last_write_seconds,
                resumed_store.last_write_bytes,
                current_disk_bytes=cp.measure_dir_bytes(resume_rels) + cp.measure_dir_bytes(work_dir),
            )

        assert resumed_store.state['completed_watermark'] == total_tiles
        assert resumed_store.pending_or_retryable_work_ids() == []
        ok_art, art_errs = resumed_store.verify_artifacts(resume_rels)
        assert ok_art, art_errs

        # Final canonical relations SHA-256 MUST be 100% identical to baseline!
        resumed_digest = cp.canonical_relations_digest(resume_rels)
        assert resumed_digest['tiles'] == baseline_digest['tiles'], (resumed_digest, baseline_digest)
        assert resumed_digest['raw_count'] == baseline_digest['raw_count'], (
            resumed_digest, baseline_digest
        )
        assert resumed_digest['distinct_count'] == baseline_digest['distinct_count'], (
            resumed_digest, baseline_digest
        )
        assert resumed_digest['canonical_sha256'] == baseline_digest['canonical_sha256'], (
            f'canonical relations mismatch after crash/corruption/budget-change resume: '
            f'resumed={resumed_digest} baseline={baseline_digest}'
        )
        assert resumed_digest['distinct_ab_sha256'] == baseline_digest['distinct_ab_sha256']

        # 5. Exercise LA checkpoint validation & corruption rejection
        la_check = _verify_la_checkpoint_cycle(work_dir / 'la_checkpoint')

        peak_disk_bytes = max(
            peak_disk_bytes,
            cp.measure_dir_bytes(resume_rels) + cp.measure_dir_bytes(work_dir),
        )
        controller_rss = cp.current_process_peak_rss_bytes() or 0
        peak_rss_bytes = max(peak_rss_bytes, controller_rss)

        total_wall_seconds = time.perf_counter() - e2e_started
        compute_wall_seconds = phase1['wall_seconds'] + phase2['wall_seconds']
        ckpt_metrics = planner.metrics(max(total_wall_seconds, compute_wall_seconds))

        summary = {
            'backend': 'GPU' if use_gpu else 'CPU',
            'baseline_canonical_sha256': baseline_digest['canonical_sha256'],
            'resumed_canonical_sha256': resumed_digest['canonical_sha256'],
            'canonical_match': True,
            'relations_count': resumed_digest['raw_count'],
            'distinct_relations_count': resumed_digest['distinct_count'],
            'max_lost_work_tiles': recovery.max_lost_work_tiles,
            'checkpoint_overhead_pct': round(ckpt_metrics['checkpoint_overhead_pct'], 4),
            'checkpoint_write_seconds': round(ckpt_metrics['checkpoint_write_seconds'], 6),
            'checkpoint_bytes_written': ckpt_metrics['checkpoint_bytes_written'],
            'peak_disk_bytes': peak_disk_bytes,
            'peak_rss_bytes': peak_rss_bytes,
            'vram_available_bytes': pf_ok.vram_available_bytes,
            'durable_fsync_mode': resumed_store.state['durable_fsync_mode'],
            'la_checkpoint_verified': la_check['valid'],
            'total_wall_seconds': round(total_wall_seconds, 4),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        print(
            f'checkpoint_e2e OK: canonical_sha256={summary["resumed_canonical_sha256"][:16]} '
            f'checkpoint_overhead_pct={summary["checkpoint_overhead_pct"]}% '
            f'max_lost_work_tiles={summary["max_lost_work_tiles"]} '
            f'peak_disk_bytes={summary["peak_disk_bytes"]} '
            f'peak_rss_bytes={summary["peak_rss_bytes"]}'
        )
    return 0


if __name__ == '__main__':
    sys.exit(main())
