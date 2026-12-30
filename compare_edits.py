"""Replay one extra reference click in each gap, one intervention at a time."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from benchmark import distances, load_data, placements
from refine import correct, joined, collection
from trace_sheet import trace


def replay(plane, im, ref, tol, layout, trial, ids, anchors):
    fit = trace(im, anchors)
    initial = correct(fit, [], im.shape)
    for g, (a, b) in enumerate(zip(ids, ids[1:])):
        k = int((a + b) // 2)
        pin = ref[k]
        held = ref[np.r_[a+1:k, k+1:b]]
        others = np.delete(ref, np.r_[ids, np.arange(a+1, b)], axis=0)
        refit = trace(im, np.insert(anchors, g+1, pin, axis=0))
        changed = correct(fit, [[g+1, *pin.tolist()]], im.shape)
        packet = json.loads(json.dumps(collection(changed, 0), allow_nan=False))
        pts = packet['collections']['1']['points']
        xy = np.array([pts[i]['p'][:2] for i in sorted(pts, key=int)])
        np.testing.assert_array_equal(xy, joined(changed, .05))
        if not np.any(np.all(xy == pin, axis=1)):
            raise AssertionError('export lost the click')
        drift = []
        for j, part in enumerate(initial):
            if j == g:
                continue
            np.testing.assert_array_equal(part.xy, changed[j].xy)
            np.testing.assert_array_equal(part.xy[part.reduce()], changed[j].xy[changed[j].reduce()])
            u = j + int(j > g)
            p, q = refit.anchors[u:u+2]
            shift = refit.xy[p:q+1] - part.xy
            drift.append(np.linalg.norm(shift, axis=1).max())
        local = changed[g]
        affected = [initial[g].xy, refit.xy[refit.anchors[g]:refit.anchors[g+2]+1],
                    local.xy, local.xy[local.reduce()]]
        errors = [distances(held, curve) for curve in affected]
        elsewhere = distances(others, refit.xy) - distances(others, fit.xy)
        yield dict(plane=plane, layout=layout, trial=trial, anchors=len(ids), gap=g+1,
                   click_index=k, held=len(held),
                   **{key: round(float(e.mean()), 6)
                      for key, e in zip(('before', 'refit', 'local', 'exported'), errors)},
                   **{key: int((e > tol).sum())
                      for key, e in zip(('miss_before', 'miss_refit', 'miss_local',
                                         'miss_exported'), errors)},
                   refit_other_max_shift=round(float(max(drift)), 6),
                   refit_other_mean_change=round(float(elsewhere.mean()), 6),
                   dense=len(local.xy), saved=len(local.reduce()))


def run(folder):
    for plane, im, ref, tol, _ in load_data(folder):
        for layout, trial, ids, anchors in placements(ref, 10):
            if len(ids) == 8 or (layout == 'uniform' and len(ids) == 16):
                yield from replay(plane, im, ref, tol, layout, trial, ids, anchors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = list(run(args.data))
    with args.output.open('x', newline='', encoding='utf8') as dest:
        w = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    for plane in ('top', 'middle', 'bottom'):
        for layout, count in [('uniform', 8), ('uniform', 16), ('irregular', 8), ('noisy', 8)]:
            group = [r for r in rows if r['plane'] == plane and
                     r['layout'] == layout and r['anchors'] == count]
            print(plane, layout, count, len(group),
                  *[round(float(np.mean([r[key] for r in group])), 4)
                    for key in ('before', 'refit', 'local', 'exported')])
