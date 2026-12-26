"""Log parser, relation statistics and summary of tools/bench.py."""
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from tools import bench

LOG = '''[2026-12-01 10:00:00.000+09:00] N_bits=60 degree=3 m=1 backend=CUDA
[2026-12-01 10:00:00.010+09:00] factor base: rational=430 algebraic=425 seconds=0.0123 cofactor rho_budget=1959 ecm_curves=4 B1=100
[2026-12-01 10:00:00.500+09:00] tile=9 first_tile=0 batch_tiles=10 q=1031:200 limbs=3 points=327680 residual_candidates=1500 rejected=20 gpu_cofactor_sides=3000 gpu_rejected_sides=40 cpu_cofactor_sides=0 verified=1000 total=1000 backend_seconds=0.5 audit_verify_seconds=0.1 rels_per_sec=2000
[2026-12-01 10:00:00.900+09:00] tile=12 first_tile=10 batch_tiles=3 q=1049:7 limbs=3 points=98304 residual_candidates=500 rejected=5 gpu_cofactor_sides=1000 gpu_rejected_sides=10 cpu_cofactor_sides=2 verified=300 total=1300 backend_seconds=0.2 audit_verify_seconds=0.05 rels_per_sec=1444
[2026-12-01 10:00:01.000+09:00] time backend_seconds=0.7 host_seconds=0.15 wall_seconds=0.9 progress_log_seconds=0.001 progress_lines=2
[2026-12-01 10:00:01.000+09:00] gpu_memory requested_peak=1000 reserved_peak=4096 live_bucket_peak=2048 allocs=7 cache_hits=90 trims=0 h2d_bytes=123 d2h_bytes=456
[2026-12-01 10:00:01.000+09:00] sieve-only: new relations=1300 duplicates_skipped=0 dedup=exact factorization=not_attempted
'''


class BenchTest(unittest.TestCase):
    def test_pool_breakdown_preserves_stream_and_purpose(self):
        result = bench.parse_log('[t] gpu_pool budget=1048576 padding_peak=100\n'
                                '[t] gpu_pool_group stream=0x123 purpose=resident reserved=512\n')
        self.assertEqual(result['gpu_pool_budget'], 1048576)
        self.assertEqual(result['gpu_pool_groups'], [dict(stream='0x123', purpose='resident', reserved=512)])

    def test_entry_sharing_counters_and_64bit_lock_times(self):
        result = bench.parse_log('[t] entry_sharing hits=3 builds=2 bypass=4 lock_wait_ns=9007199254740993 live_bytes=0 peak_bytes=4096 raw_builds=6 generated_roots=5000000 resident_lock_calls=22 resident_wait_ns=100 resident_hold_ns=200\n')
        self.assertEqual(result['entry_sharing_raw_builds'], 6)
        self.assertEqual(result['entry_sharing_generated_roots'], 5000000)
        self.assertEqual(result['entry_sharing_lock_wait_ns'], 9007199254740993)
        self.assertEqual(result['entry_sharing_resident_lock_calls'], 22)
        self.assertEqual(result['entry_sharing_live_bytes'], 0)
        legacy = bench.parse_log('[t] entry_sharing hits=3 builds=2 bypass=4 lock_wait_ns=10 live_bytes=0 peak_bytes=4096\n')
        self.assertEqual(legacy['entry_sharing_hits'], 3)
        self.assertNotIn('entry_sharing_raw_builds', legacy)
        comp = bench.parse_log('[t] cofactor_compaction filtered_candidates=1000 kept_candidates=25 res_uncompressed_bytes=96000 res_compressed_bytes=20000 pre_bytes_peak=40000 post_bytes_peak=1000 overlap_bytes_peak=41000 overlap_ns_total=12345 overlap_ns_max=6789 compacted_tiles=10 uncompacted_tiles=0\n')
        self.assertEqual(comp['cofactor_compaction_filtered_candidates'], 1000)
        self.assertEqual(comp['cofactor_compaction_kept_candidates'], 25)
        self.assertEqual(comp['cofactor_compaction_overlap_bytes_peak'], 41000)
        self.assertEqual(comp['cofactor_compaction_overlap_ns_total'], 12345)

    def test_async_kernel_stage_totals_and_cache(self):
        text = ('[t] nvrtc cache=miss compile_seconds=2 setup_seconds=2.1\n'
                '[t] kernel_timing sample_every=4 streams=6 event_pairs=20 pending=0 extra_syncs=0\n'
                '[t] kernel_time stage=sieve kernel=walk launches=8 samples=2 dropped=0 sample_ms=3 estimated_ms=12 min_ms=1 max_ms=2 p50_upper_ms=1.1 p95_upper_ms=2 p99_upper_ms=2\n'
                '[t] kernel_time stage=cofactor kernel=cof_coop launches=2 samples=1 dropped=0 sample_ms=6 estimated_ms=12 min_ms=6 max_ms=6 p50_upper_ms=6 p95_upper_ms=6 p99_upper_ms=6\n')
        result = bench.parse_log(text)
        self.assertEqual(result['nvrtc_cache'], 'miss')
        self.assertEqual(result['gpu_timing_samples'], 3)
        self.assertEqual(result['gpu_estimated_sum_ms'], 24)
        self.assertEqual(result['gpu_stage_sieve_work_share'], .5)
        self.assertEqual(result['gpu_sample_max_ms'], 6)
        self.assertEqual(result['gpu_timing_extra_syncs'], 0)

    def test_managed_cold_and_warm_caches_keep_child_environment_isolated(self):
        calls = []
        def execute(command, stdout, stderr, env):
            calls.append(dict(env))
            cache = Path(env['GNFS_NVRTC_CACHE'])
            state = 'hit' if cache.exists() else 'miss'
            cache.mkdir(parents=True, exist_ok=True)
            Path(stdout).write_text('')
            Path(stderr).write_text(f'[t] nvrtc cache={state} compile_seconds=0 setup_seconds=0\n')
            return 0, .5, 100
        with tempfile.TemporaryDirectory() as temp, patch.dict(bench.os.environ, {}, clear=True), \
             patch.object(bench, 'execute', side_effect=execute):
            for state in ('cold', 'warm'):
                result = bench.main(['--out', str(Path(temp) / state), '--runs', '2',
                                     '--cache-state', state, '--kernel-timing', 'on', '--sample-every', '4',
                                     '--', sys.executable, '-c', 'pass'])
                self.assertEqual([r['nvrtc_cache'] for r in result['runs']],
                                 ['miss', 'miss'] if state == 'cold' else ['hit', 'hit'])
            self.assertEqual(len(calls), 5)  # cold*2 + warmup + warm*2
            self.assertTrue(all(e['CUDA_CACHE_DISABLE']=='1' and e['GNFS_KERNEL_SAMPLE_EVERY']=='4' for e in calls))
            self.assertNotIn('GNFS_NVRTC_CACHE', bench.os.environ)

    def test_parse_log(self):
        r = bench.parse_log(LOG)
        self.assertEqual((r['fb_rational'], r['fb_algebraic'], r['fb_seconds']), (430, 425, 0.0123))
        self.assertEqual((r['backend_seconds'], r['host_seconds'], r['wall_seconds']), (0.7, 0.15, 0.9))
        self.assertEqual(r['progress_lines'], 2)
        self.assertEqual(r['progress_batch_tiles'], 13)
        self.assertEqual(r['progress_residual_candidates'], 2000)
        self.assertEqual(r['progress_rejected'], 25)
        self.assertEqual(r['progress_gpu_rejected_sides'], 50)
        self.assertEqual(r['progress_cpu_cofactor_sides'], 2)
        self.assertEqual(r['progress_verified'], 1300)
        self.assertEqual(r['gpu_memory_reserved_peak'], 4096)
        self.assertEqual(r['gpu_memory_d2h_bytes'], 456)
        self.assertEqual((r['new_relations'], r['duplicates_skipped'], r['dedup']), (1300, 0, 'exact'))

    def test_parse_cpu_log_without_optional_lines(self):
        r = bench.parse_log('[x] time backend_seconds=1 host_seconds=2 wall_seconds=3 progress_log_seconds=0 progress_lines=0\n')
        self.assertEqual(r, {'backend_seconds': 1.0, 'host_seconds': 2.0, 'wall_seconds': 3.0,
                             'progress_log_seconds': 0.0})

    def test_factor_base_hashes_stay_hex_strings(self):
        r = bench.parse_log('[x] factor base: rational=1 algebraic=2 seconds=0.1 fb_hash0=0123456789012345 fb_hash1=abcdef0123456789\n')
        self.assertEqual((r['fb_hash0'], r['fb_hash1']), ('0123456789012345', 'abcdef0123456789'))

    def test_summary(self):
        runs = [{'run': 1, 'wall': 3.0, 'n': 5, 'dedup': 'exact', 'peak': None},
                {'run': 2, 'wall': 1.0, 'n': 5, 'dedup': 'exact', 'peak': 7},
                {'run': 3, 'wall': 2.0, 'n': 6, 'dedup': 'exact', 'peak': 9}]
        s = bench.summarize(runs)
        self.assertEqual(s['wall'], {'median': 2.0, 'min': 1.0, 'max': 3.0, 'n': 3})
        self.assertEqual(s['n'], {'median': 5, 'min': 5, 'max': 6, 'n': 3})
        self.assertNotIn('run', s)
        self.assertNotIn('dedup', s)
        self.assertNotIn('peak', s)
        self.assertEqual(bench.summarize(runs[:2])['wall']['median'], 2.0)

    def test_relation_stats(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            (d / 'manifest.txt').write_text('GNFS029 x raw-v2\n')
            (d / 'tile-0.rels').write_text('# GNFS-GPU tile 0 q=7 root=1\n2,1:3,3:25\n-3,1:7:2,5\n# Total 2 reports\n')
            (d / 'tile-1.rels').write_text('# GNFS-GPU tile 1 q=11 root=2\n2,1:3,3:25\n-5,-2:3:5\n# Total 2 reports\n')
            r = bench.relation_stats(d)
            keys = sorted({(2, 1), (-3, 1), (5, 2)})
            expected = hashlib.sha256(''.join(f'{a},{b}\n' for a, b in keys).encode()).hexdigest()
            size = sum(p.stat().st_size for p in d.glob('tile-*.rels'))
            self.assertEqual(r, {'tiles': 2, 'raw_relations': 4, 'unique_relations': 3,
                                 'unique_sha256': expected, 'shard_bytes': size})

    def test_runs_command_with_fresh_relation_dirs(self):
        script = ('import sys,pathlib;d=pathlib.Path(sys.argv[1]);d.mkdir();'
                  '(d/"tile-0.rels").write_text("# h\\n1,1:2:3\\n# Total 1 reports\\n");'
                  'sys.stderr.write("[t] time backend_seconds=1 host_seconds=0.5 wall_seconds=2 progress_log_seconds=0 progress_lines=0\\n")')
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / 'b'
            result = bench.main(['--out', str(out), '--runs', '2', '--label', 'test', '--',
                                 sys.executable, '-c', script, '{rels}'])
            self.assertEqual([r['raw_relations'] for r in result['runs']], [1, 1])
            self.assertTrue((out / 'run-1' / 'rels' / 'tile-0.rels').is_file())
            self.assertTrue((out / 'run-2' / 'rels' / 'tile-0.rels').is_file())
            saved = json.loads((out / 'bench.json').read_text())
            self.assertEqual(saved['manifest']['label'], 'test')
            self.assertEqual(saved['stats']['wall_seconds']['median'], 2.0)
            self.assertGreater(saved['stats']['process_wall_seconds']['min'], 0)
            self.assertIn('median', (out / 'bench.csv').read_text())
            with self.assertRaises(SystemExit):
                bench.main(['--out', str(out), '--runs', '1', '--', sys.executable, '-c', 'pass'])

    def test_parse_fb_cache_stage_rss_staged_dataflow_budget_and_async_writer(self):
        text = (
            '[t] factor base: rational=430 algebraic=425 fb_cache=hit fb_setup_seconds=0.015 seconds=0.021 fb_hash0=aa fb_hash1=bb\n'
            '[t] stage_rss stage=fb current_rss_bytes=50000000 peak_rss_bytes=60000000\n'
            '[t] time backend_seconds=1.2 host_seconds=0.4 wall_seconds=1.5 progress_log_seconds=0.002 '
            'progress_lines=1 verify_seconds=0.25 commit_seconds=0.10 queue_wait_seconds=0.03 '
            'host_other_seconds=0.05 async_writer_seconds=0.08 async_writer_queue_peak=4 '
            'out_of_order_completions=7 reorder_queue_peak=3 proactive_splits=2\n'
            '[t] budget_scheduler vram_budget=21474836480 host_budget=25769803776 resident=1048576 '
            'reserve=67108864 predicted_peak=200000000 observed_peak=195000000 pred_err_pct=2.56 '
            'inflight_min=2 inflight_max=6 throttle_waits=5 host_waits=1 proactive_splits=2 '
            'oom_fallbacks=0 reprocessed_tiles=0\n'
            '[t] staged_dataflow mode=staged logical_tiles=20 physical_chunks=22 queue_cap=8 '
            'gpu_svc_ms=1200.50 gpu_q_p95_ms=1.25 verify_svc_ms=250.00 verify_q_p95_ms=3.50 '
            'verify_q_peak=4 store_svc_ms=100.00 store_q_p95_ms=0.75 store_q_peak=2 '
            'blocked_pushes=3 verify_workers=4\n'
            '[t] stage_rss stage=collection current_rss_bytes=90000000 peak_rss_bytes=120000000\n'
        )
        r = bench.parse_log(text)
        self.assertEqual(r['fb_cache'], 'hit')
        self.assertAlmostEqual(r['fb_setup_seconds'], 0.015)
        self.assertEqual(r['stage_rss_fb_current_bytes'], 50000000)
        self.assertEqual(r['stage_rss_fb_peak_bytes'], 60000000)
        self.assertEqual(r['stage_rss_collection_current_bytes'], 90000000)
        self.assertEqual(r['stage_rss_collection_peak_bytes'], 120000000)
        self.assertAlmostEqual(r['async_writer_seconds'], 0.08)
        self.assertEqual(r['async_writer_queue_peak'], 4)
        self.assertEqual(r['out_of_order_completions'], 7)
        self.assertEqual(r['reorder_queue_peak'], 3)
        self.assertEqual(r['proactive_splits'], 2)
        self.assertEqual(r['budget_scheduler_vram_budget'], 21474836480)
        self.assertEqual(r['budget_scheduler_throttle_waits'], 5)
        self.assertEqual(r['budget_scheduler_host_waits'], 1)
        self.assertAlmostEqual(r['budget_scheduler_pred_err_pct'], 2.56)
        self.assertEqual(r['staged_dataflow_mode'], 'staged')
        self.assertAlmostEqual(r['staged_dataflow_gpu_q_p95_ms'], 1.25)
        self.assertAlmostEqual(r['staged_dataflow_verify_q_p95_ms'], 3.50)
        self.assertAlmostEqual(r['staged_dataflow_store_q_p95_ms'], 0.75)
        self.assertEqual(r['staged_dataflow_blocked_pushes'], 3)

    def test_process_vram_parsing_and_aggregation(self):
        with tempfile.TemporaryDirectory() as temp:
            csv_path = Path(temp) / 'process-vram.csv'
            csv_path.write_text(
                'timestamp_utc,kind,pid,dedicated_usage_bytes\n'
                '2026-12-26T00:00:00Z,native,1001,100000000\n'
                '2026-12-26T00:00:01Z,native,9999,999999999\n'
                '2026-12-26T00:00:01Z,native,1001,250000000\n',
                encoding='utf-8',
            )
            samples = bench.parse_wddm_process_vram_csv(csv_path, pid=1001)
            self.assertEqual(samples, [100000000, 250000000])
            agg = bench.aggregate_process_vram_samples(samples, method='pdh_sampled')
            self.assertEqual(agg, {
                'process_vram_peak_bytes': 250000000,
                'process_vram_samples': 2,
                'process_vram_method': 'pdh_sampled',
                'process_vram_is_lifetime_upper_bound': False,
            })

        empty_agg = bench.aggregate_process_vram_samples([], method='pdh_sampled')
        self.assertEqual(empty_agg, {
            'process_vram_peak_bytes': None,
            'process_vram_samples': 0,
            'process_vram_method': 'pdh_sampled',
            'process_vram_is_lifetime_upper_bound': False,
        })

        nvml_out = '1001, 512\n2002, 1024\n1001, 256\n'
        self.assertEqual(bench.parse_nvml_compute_apps(nvml_out, 1001), (512 + 256) * 1024 * 1024)
        self.assertIsNone(bench.parse_nvml_compute_apps(nvml_out, 3003))

    def test_cli_sample_process_vram_records_and_summarizes(self):
        vram_seq = [
            {'process_vram_peak_bytes': 1000, 'process_vram_samples': 2,
             'process_vram_method': 'pdh_sampled', 'process_vram_is_lifetime_upper_bound': False},
            {'process_vram_peak_bytes': 2000, 'process_vram_samples': 3,
             'process_vram_method': 'pdh_sampled', 'process_vram_is_lifetime_upper_bound': False},
        ]
        idx = {'i': 0}

        def fake_exec_vram(command, stdout, stderr, env=None, work_dir=None):
            Path(stdout).write_text('')
            Path(stderr).write_text('[t] time backend_seconds=1 host_seconds=0.2 wall_seconds=1.1 progress_log_seconds=0 progress_lines=0\n')
            info = vram_seq[idx['i']]
            idx['i'] += 1
            return 0, 1.2, 50000, info

        with tempfile.TemporaryDirectory() as temp, \
             patch.object(bench, 'execute_with_vram_sampling', side_effect=fake_exec_vram):
            out = Path(temp) / 'vram-bench'
            res = bench.main(['--out', str(out), '--runs', '2', '--sample-process-vram', '--',
                              sys.executable, '-c', 'pass'])
            self.assertTrue(res['manifest']['sample_process_vram'])
            self.assertEqual([r['process_vram_peak_bytes'] for r in res['runs']], [1000, 2000])
            self.assertFalse(res['runs'][0]['process_vram_is_lifetime_upper_bound'])
            self.assertEqual(res['stats']['process_vram_peak_bytes']['max'], 2000)


if __name__ == '__main__':
    unittest.main()
