"""Deterministic checks on tiny analytic inputs. No downloads or real data."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from benchmark import distances
from trace_sheet import _solve, draft, read_image, trace


class TestTrace(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((180, 252))
        h = 82. + 7 * np.sin((x - 19) * np.pi / 205)
        self.im = 50. + 16 * np.cos(.4 * (y - h))
        self.p = np.array([[19., 82.], [224., 82.]])
        self.ref = np.c_[x[0, 19:225], h[0, 19:225]]

    def test_solver_dense_equivalence(self):
        rng = np.random.default_rng(1)
        for n in (2, 3, 8, 34):
            d = np.diff(np.eye(n), axis=0)
            dd = np.diff(d, axis=0)
            w = rng.uniform(.05, 1., n - 1)
            b = rng.uniform(-1, 1, n - 1)
            fixed = np.unique([0, n // 2, n - 1])
            mat = d.T @ np.diag(w) @ d + 16 * dd.T @ dd + 1e-6 * np.eye(n)
            rhs = d.T @ (w * b)
            mat[:, fixed] = 0
            mat[fixed, :] = 0
            mat[fixed, fixed] = 1
            rhs[fixed] = 0
            np.testing.assert_allclose(_solve(b, w, fixed), np.linalg.solve(mat, rhs),
                                       atol=1e-9, rtol=1e-9)

    def test_known_bend_and_anchor_pins(self):
        fit = trace(self.im, self.p)
        np.testing.assert_array_equal(fit.xy[fit.anchors], self.p)
        self.assertLess(distances(self.ref, fit.xy).mean(), .5)
        self.assertLess(distances(self.ref, fit.xy).max(), 1.)

    def test_no_contrast(self):
        flat = trace(np.zeros_like(self.im), self.p)
        np.testing.assert_allclose(flat.xy[:, 1], 82.)
        self.assertEqual(flat.review_points()[0]['coherence'], 0.)

    def test_geometric_symmetries(self):
        p = self.ref[[0, 77, 150, 205]] + [[0, 0], [0, -3], [0, 3], [0, 0]]
        a = trace(self.im, p)
        reverse = trace(self.im, p[::-1]).xy[::-1]
        np.testing.assert_allclose(a.xy, reverse, atol=1e-8, rtol=0.)
        expected = a.xy
        im = self.im
        for _ in range(3):
            def ccw(xy):
                return np.c_[xy[:, 1], im.shape[1] - 1 - xy[:, 0]]
            expected, p = ccw(expected), ccw(p)
            im = np.rot90(im)
            np.testing.assert_allclose(trace(im, p).xy, expected, atol=1e-8, rtol=0.)


    def test_oblique_analytic_ribbons(self):
        # Resample a continuous field directly on rotated axes, never a bitmap.
        y, x = np.indices((360, 360)) - 179.5
        center = np.array([179.5, 179.5])
        reference = None
        for angle in range(0, 180, 15):
            a = np.radians(angle)
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            u = x * R[0, 0] + y * R[1, 0]
            v = x * R[0, 1] + y * R[1, 1]
            image = 50. + 16 * np.cos(.4 * (v - 7 * np.sin((u + 99.8) * np.pi / 199.6)))
            p = np.array([[-99.8, 0], [99.8, 0]]) @ R.T + center
            xy = (trace(image, p).xy - center) @ R
            if reference is None:
                reference = xy
            self.assertLess(np.linalg.norm(xy - reference, axis=1).max(), .01)

    def test_review_does_not_change_output(self):
        from review import compare
        fit, cubic, gaps = compare(self.im, self.p, 2.)
        self.assertTrue(gaps[0]['inspect'])
        self.assertGreater(gaps[0]['shift_px'], 2.)
        np.testing.assert_array_equal(trace(self.im, self.p).xy, fit.xy)
        np.testing.assert_allclose(cubic[:, 1], 82.)
        with self.assertRaises(ValueError):
            compare(self.im, self.p, -1.)

    def test_intensity_affine(self):
        a = trace(self.im, self.p).xy
        b = trace(65535 - self.im * 37, self.p).xy
        np.testing.assert_allclose(a, b, atol=1e-8, rtol=0.)

    def test_boundaries_and_short_inputs(self):
        p = [[0., 0.], [1., 0.], [2., 0.]]
        np.testing.assert_array_equal(trace(self.im, p).xy, p)
        result = trace(self.im, [[0, 0], [34, 0]])
        self.assertTrue(result.review_points()[0]['boundary'])
        self.assertGreaterEqual(result.xy.min(), 0.)
        for bad in ([[0, 0]], [[1, 1], [1, 1]], [[-1, 0], [1, 1]],
                    [[0, 0], [np.nan, 1]], [[12, 12], [23, 12], [12, 12]]):
            with self.assertRaises(ValueError):
                trace(self.im, bad)
        for s in (0., np.nan, np.inf):
            with self.assertRaises(ValueError):
                trace(self.im, self.p, s)
        with self.assertRaises(ValueError):
            trace(np.full_like(self.im, np.nan), self.p)

    def test_gap_numbering_and_short_edge_feedback(self):
        from review import compare
        for p in ([[0, 0], [5, 0], [10, 0]], [[0, 0], [1, 0], [2, 0]],
                  [[0, 0], [1, 0], [8, 0]]):
            fit, _, ui = compare(self.im, np.asarray(p), 5.)
            report = fit.review_points()
            self.assertEqual([g['gap'] for g in report], [1, 2])
            for k, (entry, row) in enumerate(zip(report, ui)):
                self.assertEqual(entry['gap'], row['gap'])
                self.assertTrue(entry['boundary'] and row['boundary'] and row['inspect'])
                adjacent = (p[k+1][0] - p[k][0] == 1)
                self.assertEqual(entry['anchors_only'], adjacent)
                self.assertEqual(row['anchors_only'], adjacent)
                self.assertEqual(entry['xy'] is None, adjacent)
                self.assertEqual(entry['spread_px'] is None, adjacent)
                self.assertEqual(row['shift_px'] is None, adjacent)

    def test_short_input_validation_before_return(self):
        with self.assertRaisesRegex(ValueError, 'reversal'):
            trace(self.im, [[5, 1], [6, 1], [5, 1]])
        for nan in (np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, 'nonfinite'):
                trace(np.full_like(self.im, nan), [[0, 0], [1, 0], [2, 0]])
        fit = trace(self.im, [[30., 30.], [30.5, 30.]])
        self.assertFalse(fit.clipped.any())
        self.assertTrue(fit.review_points()[0]['anchors_only'])

    def test_cli_short_gap_output(self):
        with TemporaryDirectory() as td:
            folder = Path(td)
            np.save(folder / 'field.npy', self.im)
            (folder / 'points.json').write_text('[[0,0],[1,0],[2,0]]')
            cmd = [sys.executable, '-B', str(Path(__file__).with_name('trace_sheet.py')),
                   str(folder / 'field.npy'), str(folder / 'points.json'),
                   str(folder / 'out.json'), '--z', '10']
            out = json.loads(subprocess.run(cmd, capture_output=True, check=True).stdout)
            gaps = out['review_in_input_pixels']
            self.assertEqual([g['gap'] for g in gaps], [1, 2])
            self.assertTrue(all(g['anchors_only'] and g['boundary'] for g in gaps))

    def test_distance_to_segments_including_zero_length(self):
        d = distances(np.array([[2., 2.], [9., 0.], [-2., 0.]]),
                      np.array([[0., 0.], [0., 0.], [4., 0.]]))
        np.testing.assert_array_equal(d, [2, 5, 2])

    def test_draft_coordinates_and_no_winding_claim(self):
        result = trace(self.im, self.ref[[0, 77, 205]])
        out = draft(result, 106, (32, 46), (3., 7.), stride=500)
        self.assertEqual(out['vc_pointcollections_json_version'], '1')
        collection = out['collections']['1']
        self.assertIs(collection['winding_is_absolute'], False)
        self.assertIs(collection['metadata']['winding_is_absolute'], False)
        items = collection['points']
        coords = [item['p'] for item in items.values()]
        np.testing.assert_allclose(np.asarray(coords)[:, :2],
                                   self.ref[[0, 77, 205]] * [3., 7.] + [32, 46])
        self.assertTrue(all(item['wind_a'] is None and item['p'][2] == 106
                            for item in items.values()))
        for s in (0, 1.5):
            with self.assertRaises(ValueError):
                draft(result, 0, stride=s)

    def test_protect_reserved_role(self):
        from trace_sheet import write_new
        with TemporaryDirectory() as td:
            target = Path(td) / 'abs_winding.json'
            with self.assertRaisesRegex(ValueError, 'reserved'):
                write_new(target, {})
            self.assertFalse(target.exists())

    def test_cli_does_not_overwrite(self):
        with TemporaryDirectory() as td:
            folder = Path(td)
            np.save(folder / 'field.npy', self.im)
            (folder / 'points.json').write_text(json.dumps(self.p.tolist()))
            np.testing.assert_array_equal(read_image(folder / 'field.npy'), self.im)
            command = [sys.executable, '-B', str(Path(__file__).with_name('trace_sheet.py')),
                       str(folder / 'field.npy'), str(folder / 'points.json'),
                       str(folder / 'points-out.json'), '--z', '19']
            first = subprocess.run(command, capture_output=True, check=True)
            self.assertEqual(len(json.loads(first.stdout)['review_in_input_pixels']), 1)
            initial = (folder / 'points-out.json').read_bytes()
            second = subprocess.run(command, capture_output=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual((folder / 'points-out.json').read_bytes(), initial)


if __name__ == '__main__':
    unittest.main()
