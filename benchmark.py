"""Score sparse traces against the three published PHerc. Paris. 4 curves."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator

from trace_sheet import draft, read_image, sample_curve, trace

DIGESTS = {
    'manifest.json': '76e7587aeeceff46204ade190203e332d4bfe45021c7e176a7187ceb9b6d34d8',
    'detail_top.webp': 'a5935620243f66e1c9661a0fcf89d7a337fc169297b737bda73b625c65b370e4',
    'detail_middle.webp': 'ffa401ac3d586e47de1c0a5f6c9cec37f0c4a2d16ce876d4f7516742041d9be1',
    'detail_bottom.webp': 'b2d0a04d5865ce7b137791ab0be84be7444fb36f2c12ff8f1c6de3ee5731408f',
}


def load_data(folder):
    for name, digest in DIGESTS.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError('unexpected input file ' + name)
    manifest = json.loads((folder / 'manifest.json').read_bytes())
    for entry in manifest['slices']:
        detail = entry['detail']
        image = read_image(folder / detail['image'])
        ratio = image.shape[1] / detail['side']
        ref = (np.array(entry['surface']) - [detail['x'], detail['y']]) * ratio - .5
        yield (entry['id'], image, ref, manifest['tolerancePx'] * ratio,
               manifest['maxDistPx'] * ratio)


def distances(points, path):
    """Exact distances to the closest finite segment, including its endpoints."""
    if len(path) < 2:
        raise ValueError('path must contain two or more points')
    x, y = path[:-1].T
    u, v = np.diff(path, axis=0).T
    norm = u*u + v*v
    norm[norm == 0] = 1.
    result = np.empty(len(points))
    for start in range(0, len(points), 64):
        query = points[start:start + 64]
        dx = query[:, 0, None] - x
        dy = query[:, 1, None] - y
        f = np.clip((dx*u + dy*v) / norm, 0., 1.)
        result[start:start + len(query)] = np.sqrt(
            ((dx - f*u)**2 + (dy - f*v)**2).min(axis=1))
    return result


def methods(im, anchors):
    knots, s, _ = sample_curve(anchors)
    yield 'line', np.column_stack([np.interp(s, knots, col) for col in anchors.T])
    yield 'pchip', PchipInterpolator(knots, anchors, axis=0)(s)
    yield 'cubic', CubicSpline(knots, anchors, axis=0, bc_type='natural')(s)
    yield 'trace', trace(im, anchors).xy


def placements(ref, repeats):
    for n in (4, 6, 8, 12, 16):
        indices = np.rint(np.linspace(0, len(ref) - 1, n)).astype(int)
        yield 'uniform', 0, indices, ref[indices]
    rng = np.random.default_rng(740)
    for trial in range(repeats):
        indices = np.rint(np.linspace(0, len(ref) - 1, 8)).astype(int)
        indices[1:-1] += rng.integers(-9, 10, len(indices) - 2)
        yield 'irregular', trial, indices, ref[indices]
        yield 'noisy', trial, indices, ref[indices] + rng.normal(0., 1., (8, 2))


def evaluate(folder, repeats=10):
    for plane, im, ref, tol, max_dist in load_data(folder):
        for layout, trial, pins, anchors in placements(ref, repeats):
            held = np.delete(ref, pins, axis=0)
            for name, path in methods(im, anchors):
                e = distances(held, path)
                reverse = distances(path, ref)
                yield dict(plane=plane, layout=layout, trial=trial,
                           anchors=len(pins), method=name, held=len(held),
                           mean=round(float(e.mean()), 5),
                           p95=round(float(np.percentile(e, 95)), 5),
                           worst=round(float(e.max()), 5),
                           reverse_max=round(float(reverse.max()), 5),
                           tol=round(float(tol), 5),
                           outside=int((e > tol).sum()),
                           max_dist=round(float(max_dist), 5),
                           at_or_above_max=int((e >= max_dist).sum()))


def check_export(folder):
    """Round-trip a draft in memory, check anchor order, rotation and reversal."""
    for plane, image, ref, tol, _ in load_data(folder):
        ids = np.rint(np.linspace(0, len(ref) - 1, 8)).astype(int)
        p = ref[ids]
        fit = trace(image, p)
        def rotate(xy):
            return np.c_[xy[:, 1], image.shape[1] - 1 - xy[:, 0]]
        rev = np.max(np.abs(trace(image, p[::-1]).xy[::-1] - fit.xy))
        rot = np.max(np.abs(trace(np.rot90(image), rotate(p)).xy - rotate(fit.xy)))
        if max(rot, rev) > 1e-7:
            raise AssertionError('pose check failed')
        packet = json.loads(json.dumps(draft(fit, 0.), allow_nan=False))
        pts = packet['collections']['1']['points']
        curve = np.asarray([pts[k]['p'][:2] for k in sorted(pts, key=int)])
        np.testing.assert_allclose(distances(p, curve), 0, atol=1e-10)
        e = distances(np.delete(ref, ids, axis=0), curve)
        print(plane, 'reverse/rotate residual', rev, rot, 'draft points', len(pts),
              'mean/p95/max', np.round([e.mean(), np.percentile(e, 95), e.max()], 5),
              'outside', int((e > tol).sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder', type=Path)
    ap.add_argument('csv', type=Path)
    ap.add_argument('--repeats', type=int, default=10)
    ap.add_argument('--timing', action='store_true')
    ap.add_argument('--check-export', action='store_true')
    args = ap.parse_args()
    if not 0 <= args.repeats <= 100:
        ap.error('repeats must be 0 to 100')
    rows = list(evaluate(args.folder, args.repeats))
    with args.csv.open('x', encoding='utf8', newline='') as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for row in rows:
        if row['layout'] == 'uniform' and row['anchors'] == 8:
            print(row)
    if args.check_export:
        check_export(args.folder)
    if args.timing:
        for plane, image, ref, _, _ in load_data(args.folder):
            anchors = ref[np.rint(np.linspace(0, len(ref) - 1, 8)).astype(int)]
            trace(image, anchors)
            times = []
            for _ in range(20):
                start = time.perf_counter()
                trace(image, anchors)
                times.append(1000 * (time.perf_counter() - start))
            print(plane, 'trace ms over 20 warm runs, mean/p50/p95',
                  np.round([np.mean(times), *np.percentile(times, [50, 95])], 2))


if __name__ == '__main__':
    main()
