"""Unit tests for Issue #38 checkpointing, preflight checks, manifest durability,
#41 commit-vs-completion separation, LA resume contracts, and shard recovery.
"""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import unittest

from tools import checkpoint as cp


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _make_valid_shard_text(tile_idx: int, relations: list[str], q: int = 1009, root: int = 17) -> str:
    lines = [
        f'# GNFS-GPU tile {tile_idx} q={q} root={root} a0=1 b0=0 a1=0 b1=1 lo=0 j0=0 w=64 h=16',
        *relations,
        f'# Total {len(relations)} reports [0.001s/r, {len(relations)}r/sq]',
    ]
    return '\n'.join(lines) + '\n'


def _write_valid_msieve_files(directory: Path, rows: int = 64, dense: int = 16, cols: int = 80,
                              solved: int = 32, iteration: int = 12, dim: int = 64) -> tuple[Path, Path]:
    mat_path = directory / 'job.dat.mat'
    mat_bytes = struct.pack('<3I', rows, dense, cols) + (b'\x00' * 128)
    mat_path.write_bytes(mat_bytes)

    chk_path = directory / 'job.dat.chk'
    header = struct.pack('<4I', cols, solved, iteration, 64)
    middle = b'\x11' * (7 * 64 * 8 + 64 * 4)
    dim_bytes = struct.pack('<I', dim)
    vectors = b'\x22' * (5 * cols * 8)
    chk_path.write_bytes(header + middle + dim_bytes + vectors)
    return mat_path, chk_path


class PreflightResourceCheckTest(unittest.TestCase):
    def test_passes_when_resources_sufficient(self):
        with tempfile.TemporaryDirectory() as tmp:
            report = cp.preflight_resource_check(
                tmp,
                vram_budget_bytes=4 * 1024**3,
                host_ram_budget_bytes=8 * 1024**3,
                disk_budget_bytes=16 * 1024**3,
                available_vram_bytes=24 * 1024**3,
                available_ram_bytes=32 * 1024**3,
                available_disk_bytes=100 * 1024**3,
            )
            self.assertTrue(report.ok, report.diagnostics)
            self.assertEqual(report.diagnostics, [])
            report.raise_if_failed()
            for key in ('host_ram', 'disk', 'vram'):
                self.assertTrue(report.checks[key]['ok'])

    def test_fails_early_when_disk_ram_or_vram_exceeds_capacity(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Disk exceeded
            disk_rep = cp.preflight_resource_check(
                tmp,
                disk_budget_bytes=200 * 1024**3,
                available_ram_bytes=32 * 1024**3,
                available_disk_bytes=50 * 1024**3,
            )
            self.assertFalse(disk_rep.ok)
            self.assertFalse(disk_rep.checks['disk']['ok'])
            self.assertIn('disk', disk_rep.diagnostics[0])
            with self.assertRaises(cp.ResourcePreflightError):
                disk_rep.raise_if_failed()

            # Host RAM exceeded
            ram_rep = cp.preflight_resource_check(
                tmp,
                host_ram_budget_bytes=64 * 1024**3,
                available_ram_bytes=16 * 1024**3,
                available_disk_bytes=500 * 1024**3,
            )
            self.assertFalse(ram_rep.ok)
            self.assertFalse(ram_rep.checks['host_ram']['ok'])
            with self.assertRaises(cp.ResourcePreflightError):
                ram_rep.raise_if_failed()

            # VRAM exceeded
            vram_rep = cp.preflight_resource_check(
                tmp,
                vram_budget_bytes=24 * 1024**3,
                available_vram_bytes=8 * 1024**3,
                available_ram_bytes=64 * 1024**3,
                available_disk_bytes=500 * 1024**3,
            )
            self.assertFalse(vram_rep.ok)
            self.assertFalse(vram_rep.checks['vram']['ok'])
            with self.assertRaises(cp.ResourcePreflightError):
                vram_rep.raise_if_failed()

    def test_live_host_ram_and_disk_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            ram_tot, ram_avail = cp.detect_host_memory_bytes()
            disk_tot, disk_free = cp.detect_disk_space_bytes(tmp)
            self.assertIsNotNone(ram_tot)
            self.assertGreater(ram_tot, 0)
            self.assertIsNotNone(ram_avail)
            self.assertGreater(ram_avail, 0)
            self.assertIsNotNone(disk_tot)
            self.assertGreater(disk_tot, 0)
            self.assertIsNotNone(disk_free)
            self.assertGreater(disk_free, 0)
            # CPU-only mode (vram_budget_bytes=0) succeeds without GPU.
            report = cp.preflight_resource_check(
                tmp,
                vram_budget_bytes=0,
                host_ram_budget_bytes=1024 * 1024,
                disk_budget_bytes=1024 * 1024,
            )
            self.assertTrue(report.ok, report.diagnostics)
            self.assertEqual(report.checks['vram']['status'], 'not_required')


class JobManifestStoreTest(unittest.TestCase):
    def test_atomic_publish_reload_and_orphan_tmp_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / 'job_manifest.json'
            # Plant an orphan temp file from a simulated prior crash
            orphan = root / '.job_manifest.json.stale123.tmp'
            orphan.write_text('{"partial": ', encoding='utf-8')

            store = cp.JobManifestStore(manifest_path)
            state = store.create_or_load(
                job_id='job-rsa110-001',
                n_decimal='100160063',
                poly_sha256=_sha('poly-v1'),
                settings_fingerprint='GNFS029 100160063 ...',
                deterministic_seed=17,
                vram_budget_bytes=2 * 1024**3,
                host_ram_budget_bytes=4 * 1024**3,
                disk_budget_bytes=8 * 1024**3,
                checkpoint_interval_seconds=30.0,
                checkpoint_io_budget_bytes_per_min=64 * 1024**2,
            )
            self.assertFalse(orphan.exists())
            self.assertEqual(store.orphan_tmps_cleaned, 1)
            self.assertEqual(state['schema_version'], cp.SCHEMA_VERSION)
            self.assertEqual(state['dedup_mode'], cp.DEDUP_MODE_EXACT)
            self.assertTrue(cp.is_valid_sha256_hex(state['manifest_sha256']))

            # Resume under DIFFERENT memory/I/O budgets must succeed cleanly.
            store2 = cp.JobManifestStore(manifest_path)
            resumed = store2.create_or_load(
                job_id='job-rsa110-001',
                n_decimal='100160063',
                poly_sha256=_sha('poly-v1'),
                settings_fingerprint='GNFS029 100160063 ...',
                deterministic_seed=17,
                vram_budget_bytes=1 * 1024**3,
                host_ram_budget_bytes=2 * 1024**3,
                disk_budget_bytes=4 * 1024**3,
                checkpoint_interval_seconds=45.0,
                checkpoint_io_budget_bytes_per_min=32 * 1024**2,
            )
            self.assertEqual(resumed['resume_count'], 1)
            self.assertEqual(len(resumed['budget_history']), 1)
            self.assertEqual(resumed['budgets']['vram_budget_bytes'], 1 * 1024**3)

    def test_rejects_corrupted_manifest_and_identity_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / 'job_manifest.json'
            store = cp.JobManifestStore(manifest_path)
            store.create_or_load(
                job_id='job-1',
                n_decimal='100160063',
                poly_sha256=_sha('poly-a'),
                settings_fingerprint='fp-1',
                deterministic_seed=42,
            )

            # Identity mismatch (different seed) rejected
            with self.assertRaises(cp.ManifestCorruptionError):
                cp.JobManifestStore(manifest_path).create_or_load(
                    job_id='job-1',
                    n_decimal='100160063',
                    poly_sha256=_sha('poly-a'),
                    settings_fingerprint='fp-1',
                    deterministic_seed=99,
                )

            # Bit-flip / tampered field in manifest JSON rejected by manifest_sha256
            raw = json.loads(manifest_path.read_text(encoding='utf-8'))
            raw['deterministic_seed'] = 43
            manifest_path.write_text(json.dumps(raw), encoding='utf-8')
            with self.assertRaises(cp.ManifestCorruptionError):
                cp.JobManifestStore(manifest_path).load()

            # Truncated JSON rejected
            manifest_path.write_text('{"schema_version": 1, "job_id":', encoding='utf-8')
            with self.assertRaises(cp.ManifestCorruptionError):
                cp.JobManifestStore(manifest_path).load()

    def test_artifact_verification_detects_modification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest_path = root / 'job_manifest.json'
            art = root / 'tile-0.rels'
            art.write_text(_make_valid_shard_text(0, ['-1,1:2:3']), encoding='utf-8')

            store = cp.JobManifestStore(manifest_path)
            store.create_or_load(
                job_id='job-art',
                n_decimal='100160063',
                poly_sha256=_sha('poly'),
                settings_fingerprint='fp',
                deterministic_seed=1,
            )
            store.publish_artifact('tile-0.rels', art, stage='collection')
            ok, errs = store.verify_artifacts(root)
            self.assertTrue(ok, errs)

            # Mutate artifact byte of same length -> caught by SHA-256
            data = bytearray(art.read_bytes())
            data[-2] ^= 0x01
            art.write_bytes(bytes(data))
            ok2, errs2 = store.verify_artifacts(root)
            self.assertFalse(ok2)
            self.assertTrue(any('sha256 mismatch' in e for e in errs2), errs2)


class DurableCommitVsWorkCompletionTest(unittest.TestCase):
    def test_issue_41_separation_prevents_silent_completion_of_failed_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest_path = Path(tmp) / 'job_manifest.json'
            store = cp.JobManifestStore(manifest_path)
            store.create_or_load(
                job_id='job-41',
                n_decimal='100160063',
                poly_sha256=_sha('poly'),
                settings_fingerprint='fp',
                deterministic_seed=7,
            )

            # Tile 0: commit and complete cleanly
            store.register_work(0, total_subregions=2)
            store.record_durable_commit(
                0,
                relations_committed=5,
                relations_sha256=_sha('tile-0-part-1'),
                processed_subregions=1,
            )
            # Still partial: watermark must NOT advance, and marking complete MUST fail!
            self.assertEqual(store.state['completed_watermark'], 0)
            self.assertEqual(store.state['work_ledger']['0']['status'], cp.WORK_STATUS_COMMITTED_PARTIAL)
            with self.assertRaises(ValueError):
                store.mark_work_completed(0)

            # Finish subregion 2 of tile 0 -> now eligible for COMPLETED
            store.record_durable_commit(
                0,
                relations_committed=10,
                relations_sha256=_sha('tile-0-full'),
                processed_subregions=2,
            )
            store.mark_work_completed(0)
            self.assertEqual(store.state['completed_watermark'], 1)

            # Tile 1: commits 1 of 2 subregions, then worker is killed / fails!
            store.register_work(1, total_subregions=2)
            store.record_durable_commit(
                1,
                relations_committed=4,
                relations_sha256=_sha('tile-1-part-1'),
                processed_subregions=1,
            )
            store.mark_work_failed(1, reason='SIGKILL during stripe 2')

            # Tile 2 completes out of order
            store.register_work(2, total_subregions=1)
            store.record_durable_commit(
                2,
                relations_committed=8,
                relations_sha256=_sha('tile-2-full'),
                processed_subregions=1,
            )
            store.mark_work_completed(2)

            # Reload from disk and verify invariants:
            reloaded = cp.JobManifestStore(manifest_path)
            reloaded.load()
            rec1 = reloaded.state['work_ledger']['1']
            self.assertEqual(rec1['status'], cp.WORK_STATUS_FAILED_RETRYABLE)
            # Already-committed verified relations are preserved (never silently dropped)
            self.assertEqual(rec1['relations_committed'], 4)
            self.assertEqual(rec1['relations_sha256'], _sha('tile-1-part-1'))
            # Watermark stops at 1 (does NOT skip failed tile 1 even though tile 2 completed!)
            self.assertEqual(reloaded.state['completed_watermark'], 1)
            self.assertEqual(reloaded.pending_or_retryable_work_ids(), [1])
            self.assertEqual(reloaded.completed_work_ids(), [0, 2])

            # Retry tile 1 to completion -> watermark jumps cleanly to 3
            reloaded.record_durable_commit(
                1,
                relations_committed=9,
                relations_sha256=_sha('tile-1-full'),
                processed_subregions=2,
            )
            reloaded.mark_work_completed(1)
            self.assertEqual(reloaded.state['completed_watermark'], 3)
            self.assertEqual(reloaded.pending_or_retryable_work_ids(), [])


class CheckpointIntervalPlannerTest(unittest.TestCase):
    def test_time_budget_vs_tight_io_budget_and_overhead_metrics(self):
        # Fast disk, small checkpoint -> time budget governs
        fast = cp.CheckpointIntervalPlanner(
            max_lost_work_seconds=60.0,
            max_io_bytes_per_second=100 * 1024 * 1024,  # 100 MiB/s
            max_overhead_fraction=0.02,
        )
        p1 = fast.compute_interval_seconds(checkpoint_size_bytes=10 * 1024 * 1024)  # 10 MiB -> 0.1s write -> 5s floor
        self.assertEqual(p1['constrained_by'], 'time_budget')
        self.assertAlmostEqual(p1['interval_seconds'], 60.0)
        self.assertLessEqual(p1['expected_overhead_fraction'], 0.02)
        self.assertFalse(fast.should_checkpoint(59.9, 10 * 1024 * 1024))
        self.assertTrue(fast.should_checkpoint(60.0, 10 * 1024 * 1024))

        # Tight I/O budget -> I/O / overhead cap clamps interval upward
        tight = cp.CheckpointIntervalPlanner(
            max_lost_work_seconds=30.0,
            max_io_bytes_per_second=10 * 1024 * 1024,  # 10 MiB/s
            max_overhead_fraction=0.02,
        )
        # 50 MiB at 10 MiB/s takes 5.0 s -> 2% overhead requires interval >= 250.0 s
        p2 = tight.compute_interval_seconds(checkpoint_size_bytes=50 * 1024 * 1024)
        self.assertEqual(p2['constrained_by'], 'io_or_overhead_budget')
        self.assertAlmostEqual(p2['interval_seconds'], 250.0)
        self.assertAlmostEqual(p2['expected_overhead_fraction'], 0.02)

        # Runtime tracking
        tight.record_checkpoint_write(write_seconds=0.4, bytes_written=4096, current_disk_bytes=10000)
        tight.record_checkpoint_write(write_seconds=0.6, bytes_written=8192, current_disk_bytes=25000)
        m = tight.metrics(total_wall_seconds=100.0)
        self.assertEqual(m['checkpoint_count'], 2)
        self.assertAlmostEqual(m['checkpoint_write_seconds'], 1.0)
        self.assertEqual(m['checkpoint_bytes_written'], 12288)
        self.assertAlmostEqual(m['checkpoint_overhead_pct'], 1.0)
        self.assertEqual(m['peak_disk_bytes'], 25000)


class KrylovMksolCheckpointContractTest(unittest.TestCase):
    def test_valid_krylov_mksol_and_msieve_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp)
            mat_path, chk_path = _write_valid_msieve_files(cdir)
            krylov_vec = cdir / 'krylov_v.bin'
            krylov_vec.write_bytes(b'\xAA' * 4096)

            # 1. Valid Krylov checkpoint
            cp.write_la_checkpoint_manifest(
                cdir,
                stage='krylov',
                matrix_path=mat_path,
                iteration=100,
                total_iterations=1000,
                block_width=64,
                random_seed=123456,
                vector_files=['krylov_v.bin'],
                max_lost_iterations=25,
            )
            res = cp.validate_la_checkpoint(
                cdir,
                expected_stage='krylov',
                expected_matrix_path=mat_path,
                expected_random_seed=123456,
                expected_block_width=64,
                min_iteration=50,
            )
            self.assertTrue(res.valid, res.reasons)
            self.assertEqual(res.safe_action, 'resume')

            # 2. Bit-flipped vector file -> rejected
            orig = krylov_vec.read_bytes()
            flipped = bytearray(orig)
            flipped[1024] ^= 0x80
            krylov_vec.write_bytes(bytes(flipped))
            bad_flip = cp.validate_la_checkpoint(cdir, expected_matrix_path=mat_path)
            self.assertFalse(bad_flip.valid)
            self.assertEqual(bad_flip.safe_action, 'restart_from_last_valid_checkpoint')
            self.assertTrue(any('checksum mismatch' in r for r in bad_flip.reasons), bad_flip.reasons)

            # 3. Truncated vector file -> rejected
            krylov_vec.write_bytes(orig[:2048])
            bad_trunc = cp.validate_la_checkpoint(cdir, expected_matrix_path=mat_path)
            self.assertFalse(bad_trunc.valid)
            self.assertTrue(any('truncated' in r for r in bad_trunc.reasons), bad_trunc.reasons)
            krylov_vec.write_bytes(orig)

            # 4. Changed matrix -> rejected
            mat_orig = mat_path.read_bytes()
            mat_path.write_bytes(mat_orig[:-1] + b'\xff')
            bad_mat = cp.validate_la_checkpoint(cdir, expected_matrix_path=mat_path)
            self.assertFalse(bad_mat.valid)
            self.assertTrue(any('matrix' in r for r in bad_mat.reasons), bad_mat.reasons)
            mat_path.write_bytes(mat_orig)

            # 5. Seed mismatch / non-monotonic iteration -> rejected
            bad_seed = cp.validate_la_checkpoint(
                cdir, expected_matrix_path=mat_path, expected_random_seed=999
            )
            self.assertFalse(bad_seed.valid)
            bad_iter = cp.validate_la_checkpoint(
                cdir, expected_matrix_path=mat_path, min_iteration=101
            )
            self.assertFalse(bad_iter.valid)

            # 6. Valid Msieve -ncr checkpoint with binary VBITS=64 framing check
            cp.write_la_checkpoint_manifest(
                cdir,
                stage='msieve_lanczos',
                matrix_path=mat_path,
                iteration=12,
                total_iterations=64,
                block_width=64,
                random_seed=777,
                vector_files=['job.dat.chk'],
                max_lost_iterations=10,
            )
            ok_msieve = cp.validate_la_checkpoint(
                cdir,
                expected_stage='msieve_lanczos',
                expected_matrix_path=mat_path,
                expected_random_seed=777,
            )
            self.assertTrue(ok_msieve.valid, ok_msieve.reasons)

            # Corrupt job.dat.chk size -> rejected
            chk_path.write_bytes(chk_path.read_bytes()[:-8])
            bad_msieve = cp.validate_la_checkpoint(
                cdir,
                expected_stage='msieve_lanczos',
                expected_matrix_path=mat_path,
            )
            self.assertFalse(bad_msieve.valid)


class ShardAuditAndRecoveryTest(unittest.TestCase):
    def test_recovers_truncation_bitflip_and_tmp_without_touching_valid_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / 'rels'
            rdir.mkdir()

            t0 = rdir / 'tile-0.rels'
            t1 = rdir / 'tile-1.rels'
            t2 = rdir / 'tile-2.rels'
            t3 = rdir / 'tile-3.rels'
            t4 = rdir / 'tile-4.rels'
            t5_tmp = rdir / 'tile-5.rels.tmp'

            t0.write_text(_make_valid_shard_text(0, ['-3,1:2,3:5', '7,2:2:3,b']), encoding='utf-8')
            t1.write_text(_make_valid_shard_text(1, ['11,3:3:2,7']), encoding='utf-8')
            t2.write_text(_make_valid_shard_text(2, ['-5,2:2:3', '13,4:5:7']), encoding='utf-8')
            t3.write_text(_make_valid_shard_text(3, ['17,5:2:b']), encoding='utf-8')
            t4.write_text(_make_valid_shard_text(4, ['19,6:3:d']), encoding='utf-8')
            t5_tmp.write_text('# GNFS-GPU tile 5 partial', encoding='utf-8')

            expected_checksums = {
                p.name: cp.file_sha256(p) for p in (t0, t1, t2, t3, t4)
            }
            saved_t0 = (t0.read_bytes(), t0.stat().st_mtime_ns)
            saved_t1 = (t1.read_bytes(), t1.stat().st_mtime_ns)

            # Inject 3 distinct corruptions:
            # - tile-2: truncated (missing footer)
            t2_raw = t2.read_bytes()
            t2.write_bytes(t2_raw[:len(t2_raw) // 2])
            # - tile-3: syntax-valid bit-flip (17 -> 18) caught by expected_checksums
            t3.write_text(_make_valid_shard_text(3, ['18,5:2:b']), encoding='utf-8')
            # - tile-4: malformed relation syntax caught even without checksums
            t4.write_text(_make_valid_shard_text(4, ['not_a_relation']), encoding='utf-8')

            report = cp.audit_and_recover_relation_dir(
                rdir, expected_checksums=expected_checksums, quarantine=True
            )

            self.assertEqual(report.valid_tiles, [0, 1])
            self.assertEqual(report.corrupted_tiles_recovered, [2, 3, 4])
            self.assertEqual(report.tmp_cleaned, ['tile-5.rels.tmp'])
            # Lost work = corrupted tiles {2, 3, 4} U uncommitted orphan tmp {5} = 4 tiles
            self.assertEqual(report.max_lost_work_tiles, 4)
            self.assertEqual(report.total_valid_relations, 3)

            # Valid shards MUST be 100% untouched (identical bytes and mtime_ns)
            self.assertEqual((t0.read_bytes(), t0.stat().st_mtime_ns), saved_t0)
            self.assertEqual((t1.read_bytes(), t1.stat().st_mtime_ns), saved_t1)

            # Corrupted shards quarantined and removed from active relation dir
            for bad in (t2, t3, t4, t5_tmp):
                self.assertFalse(bad.exists())
            self.assertEqual(len(report.quarantined_paths), 3)
            for qpath in report.quarantined_paths:
                self.assertTrue(Path(qpath).is_file())


if __name__ == '__main__':
    unittest.main()
