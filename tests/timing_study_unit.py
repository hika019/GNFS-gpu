import tempfile
import unittest
from pathlib import Path
from tools import timing_study


class StudyTest(unittest.TestCase):
    def records(self):
        return [dict(run=i, cache_state=cache, timing=mode, process_wall_seconds=wall,
                     wall_seconds=wall, unique_sha256='same', certificate_sha256='same',
                     raw_relations=20, tiles=2, gpu_timing_pending=0, gpu_timing_dropped=0,
                     gpu_timing_extra_syncs=0, gpu_timing_samples=5)
                for cache in ('cold','warm') for mode in ('off','on')
                for i,wall in enumerate((10,12,14) if mode=='off' else (10.4,12.4,14.4),1)]

    def test_overhead_and_completeness_gates(self):
        records = self.records()
        result = timing_study.summarize(records)
        self.assertAlmostEqual(result['overhead']['warm']['wall_seconds'], 12.4/12-1)
        self.assertTrue(result['overhead_target_met'])
        self.assertTrue(result['identical_relations_and_certificates'])
        records[-1]['certificate_sha256'] = 'different'
        records[-1]['gpu_timing_dropped'] = 1
        result = timing_study.summarize(records)
        self.assertFalse(result['identical_relations_and_certificates'])
        self.assertFalse(result['complete_timing_samples'])
        for r in records:
            if r['timing']=='on':
                r['process_wall_seconds'] *= 2
        self.assertFalse(timing_study.summarize(records)['overhead_target_met'])

    def test_certificate_hash_ignores_only_timing_footer(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            shard = root/'tile-0.rels'
            text = '# GNFS-GPU tile 0 q=7\n2,1:3:5\n# Total 1 reports [1s/r]\n'
            shard.write_text(text)
            expected = timing_study.certificates(root)
            shard.write_text(text.replace('1s/r', '2s/r'))
            self.assertEqual(timing_study.certificates(root), expected)
            shard.write_text(text.replace(':5', ':7'))
            self.assertNotEqual(timing_study.certificates(root), expected)


if __name__ == '__main__':
    unittest.main()
