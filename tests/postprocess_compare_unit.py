"""Independent tiny GF(2) oracle for the cross-backend matrix boundary."""
import random
import struct
import tempfile
import unittest
from pathlib import Path

from tools import la_backend
from tools.postprocess_compare import (
    _summarize_la_runs,
    cado_metrics,
    columns,
    export_matrix,
    verify_dependencies,
)


class MatrixTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def write_matrix(self, rows, dense, values):
        path = self.root / 'job.mat'
        data = [rows, dense, len(values)]
        for indices in values:
            sparse = [r for r in indices if r >= dense]
            data += [len(sparse), *sparse]
            bits = sum(1 << r for r in indices if r < dense)
            data += [(bits >> (32 * i)) & 0xffffffff for i in range((dense + 31) // 32)]
        path.write_bytes(struct.pack('<' + 'I' * len(data), *data))
        return path

    def test_export_preserves_dense_boundary_and_every_matrix_entry(self):
        rng = random.Random(42)
        for dense in (0, 1, 31, 32, 33, 64, 65):
            reference = [sorted(rng.sample(range(70), rng.randrange(70))) for _ in range(81)]
            path = self.write_matrix(70, dense, reference)
            self.assertEqual(list(columns(path)), [(70, dense, 81), *reference])
            dest = self.root / 'cado.bin'
            result = export_matrix(path, dest)
            data = list(struct.unpack('<' + 'I' * (dest.stat().st_size // 4), dest.read_bytes()))
            offset = 0
            for indices in reference:
                self.assertEqual(data[offset], len(indices))
                self.assertEqual(data[offset + 1:offset + 1 + len(indices)], indices)
                offset += 1 + len(indices)
            self.assertEqual(offset, len(data))
            self.assertEqual(result['nnz'], sum(map(len, reference)))
            self.assertEqual(list(struct.unpack('<81I', dest.with_suffix('.rw.bin').read_bytes())),
                             list(map(len, reference)))
            self.assertEqual(list(struct.unpack('<70I', dest.with_suffix('.cw.bin').read_bytes())),
                             [sum(row in col for col in reference) for row in range(70)])

    def test_dependencies_checked_against_original_not_converted_matrix(self):
        # c0+c1+c2=0, c3=0. Three bit-sliced vectors, two independent.
        path = self.write_matrix(3, 1, [[0, 1], [1, 2], [0, 2], []])
        dep = self.root / 'job.dep'
        dep.write_bytes(struct.pack('<4Q', 5, 5, 5, 6))
        result = verify_dependencies(path, dep)
        self.assertEqual((result['rank'], result['nonzero_vectors']), (2, 3))
        for values in ((4, 5, 5, 6), (0, 0, 0, 0)):
            dep.write_bytes(struct.pack('<4Q', *values))
            with self.assertRaises(ValueError):
                verify_dependencies(path, dep)
        dep.write_bytes(bytes(24))
        with self.assertRaisesRegex(ValueError, 'length'):
            verify_dependencies(path, dep)

    def test_reject_malformed_matrix(self):
        path = self.write_matrix(3, 1, [[0, 2]])
        good = path.read_bytes()
        for bad in (good[:-1], good + b'\0', struct.pack('<3I', 3, 4, 1),
                    struct.pack('<6I', 3, 1, 1, 1, 3, 0),
                    struct.pack('<6I', 3, 1, 1, 1, 2, 2)):
            path.write_bytes(bad)
            with self.assertRaises(ValueError):
                list(columns(path))

    def test_cado_phase_timings_and_sparse_matrix_dimensions(self):
        (self.root / 'finish.log').write_text('Total cpu/real time for purge: 2.5/1.2\n'
                                             'Total real time for replay: 0.3\n')
        work = self.root / 'cado'
        work.mkdir()
        (work / 'gnfs.sparse.bin').write_bytes(b'matrix')
        (work / 'gnfs.sparse.rw.bin').write_bytes(struct.pack('<3I', 2, 1, 1))
        (work / 'gnfs.sparse.cw.bin').write_bytes(struct.pack('<2I', 2, 2))
        result = cado_metrics(self.root)
        self.assertEqual(result['phases'], dict(purge=dict(cpu_seconds=2.5, wall_seconds=1.2),
                                               replay=dict(wall_seconds=0.3)))
        self.assertEqual({k:v for k,v in result['matrix'].items() if k != 'sha256'},
                         dict(rows=3, cols=2, nnz=4))

    def test_cado_metrics_parses_dense_matrix_sidecars(self):
        (self.root / 'finish.log').write_text('Total real time for replay: 0.3\n', encoding='utf-8')
        work = self.root / 'cado'
        work.mkdir()
        (work / 'gnfs.sparse.bin').write_bytes(b'sparse')
        (work / 'gnfs.sparse.rw.bin').write_bytes(struct.pack('<3I', 2, 1, 1))
        (work / 'gnfs.sparse.cw.bin').write_bytes(struct.pack('<2I', 2, 2))
        (work / 'gnfs.dense.bin').write_bytes(b'dense-payload')
        (work / 'gnfs.dense.rw.bin').write_bytes(struct.pack('<3I', 1, 2, 0))
        (work / 'gnfs.dense.cw.bin').write_bytes(struct.pack('<2I', 1, 2))
        result = cado_metrics(self.root)
        mat = result['matrix']
        self.assertEqual(mat['nnz'], 4)
        self.assertEqual(mat['total_nnz'], 7)
        self.assertEqual(mat['dense']['rows'], 3)
        self.assertEqual(mat['dense']['cols'], 2)
        self.assertEqual(mat['dense']['nnz'], 3)
        self.assertEqual(mat['dense']['bytes'], len(b'dense-payload'))

    def test_native_gauss_oracle_and_gf2m_roundtrip(self):
        rng = random.Random(123)
        rows, dense, cols = 40, 12, 55
        reference = [sorted(rng.sample(range(rows), rng.randrange(1, 12))) for _ in range(cols)]
        mat = self.write_matrix(rows, dense, reference)
        dep = self.root / 'oracle.dep'
        res = la_backend.NativeGaussOracle(max_cols=256).solve(mat, dep)
        self.assertTrue(res.syndrome_zero)
        self.assertGreaterEqual(res.rank, cols - rows)
        self.assertGreater(res.nonzero_vectors, 0)
        self.assertEqual(res.rows, rows)
        self.assertEqual(res.cols, cols)

        gf2m = self.root / 'mat.gf2m'
        exp = la_backend.export_gnfs_gf2m(mat, gf2m)
        loaded = la_backend.read_gnfs_gf2m(gf2m)
        self.assertEqual((loaded['rows'], loaded['cols'], loaded['nnz']), (rows, cols, exp['nnz']))

    def test_summarize_la_runs_median_min_max(self):
        runs = [
            {'wall_seconds': 2.0, 'peak_rss_bytes': 1000},
            {'wall_seconds': 5.0, 'peak_rss_bytes': 3000},
            {'wall_seconds': 3.0, 'peak_rss_bytes': 2000},
        ]
        summary = _summarize_la_runs(runs)
        self.assertEqual(summary['wall_seconds'], {'median': 3.0, 'min': 2.0, 'max': 5.0, 'n': 3})
        self.assertEqual(summary['peak_rss_bytes'], {'median': 2000, 'min': 1000, 'max': 3000, 'n': 3})


if __name__ == '__main__':
    unittest.main()
