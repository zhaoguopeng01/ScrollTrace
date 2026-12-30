"""Tests use synthetic data and the non-interactive Matplotlib backend."""
import itertools
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from refine import Segment, collection, correct, editor, joined
from trace_sheet import trace


class LocalReview(unittest.TestCase):
    def setUp(self):
        self.field = np.zeros((100, 145))
        self.p = np.array([[4., 45], [38., 45], [75., 45], [110., 45], [140., 45]])
        self.fit = trace(self.field, self.p)

    def change(self, edits):
        return correct(self.fit, edits, self.field.shape)

    def test_round_trip_empty(self):
        parts = self.change([])
        np.testing.assert_array_equal(joined(parts), self.fit.xy)
        d = collection(parts, 3)
        np.testing.assert_array_equal(self.path(d['collections']['1'])[:, :2],
                                      joined(parts, .05))

    @staticmethod
    def path(record):
        points = record['points']
        return np.array([points[k]['p'] for k in sorted(points, key=int)])

    def test_fractional_and_integer_insertion(self):
        old = self.change([])
        edits = [[2, 44.25, 53.5], [2, 61., 44.], [4, 138., 47.]]
        parts = self.change(edits)
        np.testing.assert_array_equal(joined(parts), joined(self.change(edits[::-1])))
        for k in [0, 2]:
            np.testing.assert_array_equal(parts[k].xy, old[k].xy)
            np.testing.assert_array_equal(parts[k].reduce(), old[k].reduce())
        for q in list(self.p) + [e[1:] for e in edits]:
            self.assertEqual(int(np.all(joined(parts, .05) == q, axis=1).sum()), 1)
        np.testing.assert_array_equal(self.fit.xy, joined(old))

    def test_all_subsets_and_ids(self):
        parts = self.change([[2, 57., 54.]])
        for bits in itertools.product((False, True), repeat=4):
            skip = [j+1 for j, v in enumerate(bits) if v]
            if all(bits):
                with self.assertRaises(ValueError):
                    collection(parts, 7, skip=skip)
                continue
            doc = collection(parts, 7, origin=(30,10), pixel_size=(2,3), skip=skip)
            ids = []
            records = list(doc['collections'].values())
            self.assertEqual(len(records), sum(not s and (i == 0 or bits[i-1])
                                                for i, s in enumerate(bits)))
            x = []
            for record in records:
                self.assertFalse(record['winding_is_absolute'])
                self.assertFalse(record['metadata']['winding_is_absolute'])
                self.assertTrue(all(pt['wind_a'] is None for pt in record['points'].values()))
                ids.extend(map(int, record['points']))
                a = self.path(record)
                self.assertTrue(np.all(a[:, 2] == 7))
                x.append((a[:, 0] - 30) / 2)
                self.assertTrue(np.all(np.diff(a[:, 0]) > 0))
            self.assertEqual(ids, list(range(1, len(ids) + 1)))
            for i, skipped in enumerate(bits):
                middle = self.p[i:i+2,0].mean()
                self.assertEqual(sum(s.min() < middle < s.max() for s in x), int(not skipped))

    def test_reject_bad_pins(self):
        for edit in [[0, 5, 5], [1, -1, 45], [1, 15, 125], [1, 4, 45],
                     [1, 35, float('nan')], [True, 22, 45], [1, '23', 45],
                     [1, 44, 45], [1, 2], [1, None, 1]]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                self.change([edit])
        with self.assertRaises(ValueError):
            self.change([[1, 9, 45], [1, 9, 49]])
        for skip in [[5], [0], [True]]:
            with self.assertRaises(ValueError):
                collection(self.change([]), 0., skip=skip)

    def test_projection_near_shared_endpoint(self):
        parts = self.change([[1,14.0001,55.]])
        self.assertIn([14.0001,55.], joined(parts, .05).tolist())

    def test_undo_rejects_invalid_prefix_without_mutating_session(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.backend_bases import KeyEvent
        fit = SimpleNamespace(anchors=np.array([0, 10]),
                              xy=np.c_[np.arange(11), [0,0,0,0,1,2,2,2,2,2,2]])
        edits = [[1,8,1], [1,3,0]]
        def undo():
            fig = plt.gcf()
            key = KeyEvent('key_press_event', fig.canvas, key='u')
            fig.canvas.callbacks.process(key.name, key)
            self.assertEqual(len(edits), 2)
            self.assertTrue(any('Cannot undo' in t.get_text() for t in fig.texts))
            plt.close(fig)
        with patch.object(plt, 'show', undo):
            self.assertFalse(editor(np.zeros((21,21)), fit, edits, []))

    def test_ambiguous_branch(self):
        a = SimpleNamespace(anchors=np.array([0,3]),
                            xy=np.array([[1.,1.],[19.,1.],[19.,11.],[1.,11.]]))
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            correct(a, [[1, 7., 6.]], (30,30))

    def test_error_budget(self):
        rng = np.random.default_rng(12)
        for n in (2, 3, 7, 15, 28, 370, 2001):
            grid = np.cumsum(rng.uniform(.1, 1.2, n))
            pts = np.column_stack([grid, 3*np.sin(.09*grid)])
            pins = np.unique([0, n//2, n-1])
            part = Segment(pts, grid, pins)
            for tol in (.01, .05, .3):
                idx = part.reduce(tol)
                self.assertTrue(set(pins) <= set(idx))
                # Independent check at every knot and halfway between them.
                u = np.union1d(grid, (grid[:-1] + grid[1:]) / 2)
                y = np.interp(u, grid, pts[:,1])
                yp = np.interp(u, grid[idx], pts[idx,1])
                self.assertLessEqual(np.max(np.abs(y - yp)), tol + 1e-10)
        for tol in (-1., 0, np.nan, np.inf):
            with self.assertRaises(ValueError):
                part.reduce(tol)

    def test_cli_replay_without_overwrite(self):
        with TemporaryDirectory() as folder:
            d = Path(folder)
            np.save(d/'image.npy', self.field)
            (d/'anchors.json').write_text(json.dumps(self.p.tolist()))
            (d/'changes.json').write_text('[[3,93.75,51]]')
            target = d/'out.json'
            args = [sys.executable, '-B', str(Path(__file__).with_name('refine.py')),
                    '--image', str(d/'image.npy'), '--anchors', str(d/'anchors.json'),
                    '--edits', str(d/'changes.json'), '--skip', '2',
                    '--z', '120', '--pixel-size', '2', '3', '--origin', '8', '9',
                    '--output', str(target)]
            check = subprocess.run(args, check=True, capture_output=True)
            data = target.read_bytes()
            groups = json.loads(data)['collections']
            self.assertEqual(len(groups), 2)
            self.assertIn([195.5, 162, 120], self.path(groups['2']).tolist())
            self.assertEqual(json.loads(check.stdout)['output_vertices'],
                             sum(len(v['points']) for v in groups.values()))
            self.assertNotEqual(subprocess.run(args, capture_output=True).returncode, 0)
            self.assertEqual(data, target.read_bytes())

    def test_viewer_keys(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.backend_bases import MouseEvent, KeyEvent
        edits, skip = [], []

        def exercise():
            fig = plt.gcf()
            fig.canvas.draw()
            ax = fig.axes[0]
            def key(k):
                event = KeyEvent('key_press_event', fig.canvas, key=k)
                fig.canvas.callbacks.process(event.name, event)
            def click(x, y):
                x, y = ax.transData.transform((x,y))
                event = MouseEvent('button_press_event', fig.canvas, x, y, button=1)
                fig.canvas.callbacks.process(event.name, event)
            key('enter')
            self.assertTrue(plt.fignum_exists(fig.number))
            key('t')
            click(14., 48.)
            self.assertEqual(edits, [])
            key('k')
            self.assertIn('Gap 1/', ax.get_title())
            click(14., 48.)
            self.assertEqual(len(edits), 1)
            key('u')
            self.assertEqual(edits, [])
            key('k')
            key('x')
            key('left')
            key('k')
            self.assertIn('PENDING', ax.get_title())
            key('x')
            key('t')
            key('t')
            click(90., 47.)
            self.assertEqual(edits[0][0], 3)
            key('k')
            key('k')
            key('enter')
            self.assertIn('Final check', ax.get_title())
            self.assertTrue(np.isnan(ax.lines[1].get_xdata()).any())
            key('left')
            key('enter')
            key('enter')
        with patch.object(plt, 'show', exercise):
            self.assertTrue(editor(self.field, self.fit, edits, skip))
        self.assertEqual(skip, [2])
        self.assertEqual(len(edits), 1)

        def cancel():
            fig = plt.gcf()
            key = KeyEvent('key_press_event', fig.canvas, key='u')
            fig.canvas.callbacks.process(key.name, key)
            plt.close(fig)
        with patch.object(plt, 'show', cancel):
            self.assertFalse(editor(self.field, self.fit, edits, skip))
        self.assertEqual(skip, [2])
        self.assertEqual(len(edits), 1)


if __name__ == '__main__':
    unittest.main()
