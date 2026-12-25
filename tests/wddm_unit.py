"""CPU-only checks for bounded GPU trial control and report interpretation."""
import datetime as dt
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from tools import wddm_stress,wddm_report,gpu_validation_followup


class WddmTest(unittest.TestCase):
    def test_expired_deadline_never_starts_a_child(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(wddm_stress.subprocess,'Popen') as spawn:
            with self.assertRaises(SystemExit):
                wddm_stress.main(['--binary',sys.executable,'--poly',temp,'--wide-poly',temp,
                    '--cache',temp,'--out',str(Path(temp)/'run'),'--deadline-utc','2000-01-01T00:00:00+00:00'])
            spawn.assert_not_called()

    def test_absolute_deadline_stops_only_owned_children(self):
        spawned=[]
        class Child:
            def __init__(self,args,**kwargs):
                self.args=args;self.pid=100+len(spawned);self.returncode=None;self.killed=False;self.terminated=False
                spawned.append(self)
            def poll(self):return self.returncode
            def kill(self):self.killed=True;self.returncode=-9
            def terminate(self):self.terminated=True;self.returncode=0
            def wait(self,timeout=None):return self.returncode
        clock=[time.time()]
        deadline=dt.datetime.fromtimestamp(clock[0]+.3,dt.timezone.utc).isoformat()
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(wddm_stress.subprocess,'Popen',side_effect=Child), \
             patch.object(wddm_stress.bench,'manifest',return_value={}), \
             patch.object(wddm_stress.time,'time',side_effect=lambda:clock[0]), \
             patch.object(wddm_stress.time,'monotonic',side_effect=lambda:clock[0]), \
             patch.object(wddm_stress.time,'sleep',side_effect=lambda seconds:clock.__setitem__(0,clock[0]+seconds)):
            out=Path(temp)/'run'
            result=wddm_stress.main(['--binary',sys.executable,'--poly',temp,'--wide-poly',temp,
                '--cache',temp,'--out',str(out),'--deadline-utc',deadline])
            self.assertEqual(result,1)
            status=json.loads((out/'status.json').read_text())
            self.assertTrue(status['deadline_reached'])
            self.assertEqual(status['active_pids'],{})
        self.assertEqual(len(spawned),2)  # sampler and this runner's single native child
        self.assertTrue(spawned[1].args[1].isdigit())  # Native requires N before options.
        self.assertEqual(spawned[1].args[spawned[1].args.index('--gpu-dispatch-profile')+1], 'auto')
        self.assertTrue(spawned[0].terminated)
        self.assertTrue(spawned[1].killed)

    def run_stress(self,temp,sleep):
        spawned=[]
        class Child:
            def __init__(self,args,**kwargs):
                self.args=args;self.pid=100+len(spawned);self.returncode=None;self.killed=False;self.terminated=False
                spawned.append(self)
            def poll(self):return self.returncode
            def kill(self):self.killed=True;self.returncode=-9
            def terminate(self):self.terminated=True;self.returncode=0
            def wait(self,timeout=None):return self.returncode
        clock=[time.time()]
        deadline=dt.datetime.fromtimestamp(clock[0]+.3,dt.timezone.utc).isoformat()
        with patch.object(wddm_stress.subprocess,'Popen',side_effect=Child), \
             patch.object(wddm_stress.bench,'manifest',return_value={}), \
             patch.object(wddm_stress.time,'time',side_effect=lambda:clock[0]), \
             patch.object(wddm_stress.time,'monotonic',side_effect=lambda:clock[0]), \
             patch.object(wddm_stress.time,'sleep',side_effect=lambda seconds:sleep(clock,seconds)):
            try:
                code=wddm_stress.main(['--binary',sys.executable,'--poly',temp,'--wide-poly',temp,
                    '--cache',temp,'--out',str(Path(temp)/'run'),'--deadline-utc',deadline])
            except BaseException as error:
                code=error
        return code,spawned,json.loads((Path(temp)/'run'/'status.json').read_text())

    def test_sampler_follows_gnfs_gpu_device(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict(wddm_stress.os.environ,GNFS_GPU_DEVICE='1'):
            _,spawned,status=self.run_stress(temp,lambda clock,s:clock.__setitem__(0,clock[0]+s))
        self.assertEqual(spawned[0].args[:3],['nvidia-smi','-i','1'])
        self.assertEqual(status['sampled_gpu'],'1')
        with patch.dict(wddm_stress.os.environ,GNFS_GPU_DEVICE='x'), self.assertRaises(ValueError):
            wddm_stress.gpu_index()

    def test_interrupted_stress_is_marked_failed(self):
        def interrupt(clock,seconds):raise KeyboardInterrupt
        with tempfile.TemporaryDirectory() as temp:
            code,spawned,status=self.run_stress(temp,interrupt)
        self.assertIsInstance(code,KeyboardInterrupt)
        self.assertTrue(status['failed'])
        self.assertTrue(status['error'].startswith('KeyboardInterrupt'))
        self.assertTrue(status['end_utc'])
        self.assertTrue(spawned[0].terminated and spawned[1].killed)

    def test_followup_expiry_does_not_launch_gpu_work(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(gpu_validation_followup.subprocess,'Popen') as spawn:
            self.assertEqual(gpu_validation_followup.main(['--stress-dir',temp,'--out',str(Path(temp)/'next'),
                '--deadline-utc','2000-01-01T00:00:00+00:00']),2)
            spawn.assert_not_called()

    def test_report_requires_finished_30_minutes_and_matching_samples(self):
        phase=dict(name='mixed',start_utc='2026-12-02T00:00:00+00:00',end_utc='2026-12-02T00:31:00+00:00')
        status=dict(phases=[phase],end_utc=phase['end_utc'],failed=False,deadline_reached=False)
        records=[dict(kind=kind,phase='mixed',wall_seconds=1,exit_code=0,
            certificate_matches=True,expected_certificate_present=True,complete_samples=True,
            gpu_timing_samples=5,gpu_timing_extra_syncs=0,
            kernel_times=[dict(stage='sieve',kernel='test',launches=5,samples=5,dropped=0,sample_ms=5,max_ms=1,p99_upper_ms=1)]) for kind in ('s3','wide128')]
        self.assertTrue(wddm_report.summarize(status,records)['application_stress_passed'])
        records[0].update(gpu_dispatch_profile='bounded',gpu_timing_extra_syncs=3)
        self.assertTrue(wddm_report.summarize(status,records)['application_stress_passed'])
        records[0]['gpu_dispatch_profile']='throughput'
        self.assertFalse(wddm_report.summarize(status,records)['checks']['no_missing_samples'])
        records[0]['gpu_timing_extra_syncs']=0
        records[0]['kernel_times'][0]['max_ms']=1001
        self.assertFalse(wddm_report.summarize(status,records)['checks']['dispatch_budget_met'])
        records[0]['kernel_times'][0]['max_ms']=1
        records[0]['kernel_times'][0]['p99_upper_ms']=251
        self.assertFalse(wddm_report.summarize(status,records)['checks']['dispatch_budget_met'])
        records[0]['kernel_times'][0]['p99_upper_ms']=1
        records[0]['certificate_matches']=False
        self.assertFalse(wddm_report.summarize(status,records)['application_stress_passed'])
        records[0]['certificate_matches']=True
        phase['end_utc']='2026-12-02T00:29:00+00:00'
        self.assertFalse(wddm_report.summarize(status,records)['application_stress_passed'])

    def test_report_tolerates_run_without_final_time_record(self):
        phase=dict(name='mixed',start_utc='2026-12-02T00:00:00+00:00',end_utc='2026-12-02T00:31:00+00:00')
        status=dict(phases=[phase],end_utc=phase['end_utc'],failed=True,deadline_reached=False)
        records=[dict(kind='s3',phase='mixed',exit_code=1)]
        report=wddm_report.summarize(status,records)
        self.assertIsNone(report['groups']['mixed/s3']['native_wall_seconds'])
        self.assertFalse(report['checks']['all_native_exits_zero'])
        self.assertFalse(report['application_stress_passed'])

    def test_power_trace_uses_explicit_timestamp_offset(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'gpu.csv'
            path.write_text('timestamp, power.draw [W], utilization.gpu [%]\n'
                            '2026/12/02 09:00:01.000, 100 W, 90 %\n'
                            '2026/12/02 09:00:02.000, 200 W, 100 %\n')
            phases=[dict(name='mixed',start_utc='2026-12-02T00:00:00+00:00',end_utc='2026-12-02T00:00:03+00:00')]
            report=wddm_report.power_by_phase(path,phases,9)
            self.assertEqual(report['mixed']['power.draw']['mean'],150)
            self.assertEqual(report['mixed']['utilization.gpu']['mean'],95)

    def test_report_cof_wide_split_checkpoints_and_driver_events(self):
        phase=dict(name='mixed',start_utc='2026-12-02T00:00:00+00:00',end_utc='2026-12-02T00:31:00+00:00')
        status=dict(phases=[phase],end_utc=phase['end_utc'],failed=False,deadline_reached=False)
        records=[
            dict(kind='s3',phase='mixed',wall_seconds=1.2,exit_code=0,gpu_dispatch_profile='bounded',
                 certificate_matches=True,expected_certificate_present=True,complete_samples=True,
                 gpu_timing_samples=10,gpu_timing_extra_syncs=1,
                 kernel_times=[
                     dict(stage='sieve',kernel='bucket_walk',launches=10,samples=10,dropped=0,
                          sample_ms=120.0,max_ms=18.0,p99_upper_ms=18.0),
                 ]),
            dict(kind='wide128',phase='mixed',wall_seconds=2.5,exit_code=0,gpu_dispatch_profile='bounded',
                 certificate_matches=True,expected_certificate_present=True,complete_samples=True,
                 gpu_timing_samples=12,gpu_timing_extra_syncs=2,
                 kernel_times=[
                     dict(stage='cofactor',kernel='cof_wide_split',launches=12,samples=12,dropped=0,
                          sample_ms=960.0,max_ms=110.0,p99_upper_ms=95.0),
                 ]),
            dict(kind='wide128',phase='mixed',wall_seconds=2.8,exit_code=0,gpu_dispatch_profile='bounded',
                 certificate_matches=True,expected_certificate_present=True,complete_samples=True,
                 gpu_timing_samples=16,gpu_timing_extra_syncs=3,
                 kernel_times=[
                     dict(stage='cofactor',kernel='cof_wide_split',launches=16,samples=16,dropped=0,
                          sample_ms=1440.0,max_ms=145.0,p99_upper_ms=140.0),
                 ]),
        ]
        summary=wddm_report.summarize(status,records)
        self.assertTrue(summary['checks']['dispatch_budget_met'])
        self.assertTrue(summary['application_stress_passed'])
        wide_k=summary['groups']['mixed/wide128']['kernels']['cofactor/cof_wide_split']
        self.assertEqual(wide_k['launches'],28)
        self.assertEqual(wide_k['samples'],28)
        self.assertEqual(wide_k['dropped'],0)
        self.assertEqual(wide_k['max_ms'],145.0)
        self.assertEqual(wide_k['worst_run_p99_upper_ms'],140.0)
        self.assertEqual(wide_k['samples_over_250_ms_lower_bound'],0)

        # Exceeding p99_upper_ms > 250 on any cof_wide_split checkpoint run fails dispatch_budget_met.
        records[2]['kernel_times'][0]['p99_upper_ms']=255.0
        bad_summary=wddm_report.summarize(status,records)
        self.assertFalse(bad_summary['checks']['dispatch_budget_met'])
        self.assertFalse(bad_summary['application_stress_passed'])
        records[2]['kernel_times'][0]['p99_upper_ms']=140.0

        # End-to-end wddm_report.main() driver_events checks: clean passes, non-empty/unavailable/truncated fails.
        with tempfile.TemporaryDirectory() as temp:
            run_dir=Path(temp)/'run'
            run_dir.mkdir()
            (run_dir/'status.json').write_text(json.dumps(status),encoding='utf-8')
            (run_dir/'runs.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf-8')
            (run_dir/'gpu.csv').write_text(
                'timestamp, power.draw [W], utilization.gpu [%]\n'
                '2026/12/02 00:05:00.000, 180 W, 85 %\n',
                encoding='utf-8',
            )
            out_path=Path(temp)/'report.json'
            def run_main_with_events(driver_events_obj):
                (run_dir/'driver-events.json').write_text(json.dumps(driver_events_obj),encoding='utf-8')
                with patch.object(sys,'argv',['wddm_report','--run-dir',str(run_dir),
                                              '--gpu-utc-offset-hours','0','--out',str(out_path)]):
                    wddm_report.main()
                return json.loads(out_path.read_text(encoding='utf-8'))

            clean=run_main_with_events(dict(available=True,events=[],truncated=False))
            self.assertTrue(clean['application_stress_passed'])
            self.assertTrue(clean['no_driver_events_in_queried_window'])

            non_empty=run_main_with_events(dict(available=True,events=[dict(id=4101,provider='Display')],truncated=False))
            self.assertFalse(non_empty['no_driver_events_in_queried_window'])

            unavailable=run_main_with_events(dict(available=False,events=[],truncated=False))
            self.assertFalse(unavailable['no_driver_events_in_queried_window'])

            truncated=run_main_with_events(dict(available=True,events=[],truncated=True))
            self.assertFalse(truncated['no_driver_events_in_queried_window'])


if __name__=='__main__':unittest.main()
