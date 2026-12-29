"""Cross-scroll stress test with two historical mesh estimates, not ground truth.

The external page is treated strictly as text. Only the data array is parsed.
"""
import argparse
import base64
import csv
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from benchmark import distances
from trace_sheet import trace

MODES = ('full', 'mesh')


def read_entries(path):
    if path.stat().st_size > 3_000_000:
        raise ValueError('unexpected file size')
    text = path.read_text(encoding='utf8')
    if text.lstrip().startswith('['):
        rows = json.loads(text)
    else:
        line = next((s for s in text.splitlines() if s.startswith('const db=')), None)
        if not line:
            raise ValueError('missing viewer data array')
        rows = json.loads(line[len('const db='):].rstrip().removesuffix(';'))
    subset = []
    for r in rows:
        cases = []
        for z in r['cuts']:
            lines = [np.asarray(r['variants'][mode]['traces'][str(z)], dtype=float).tolist()
                     for mode in MODES]
            cases.append([int(z), r['xy'][str(z)], *lines])
        subset.append([str(r['sample']), str(r['id']), cases])
    encoded = json.dumps(subset, separators=(',', ':'), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != '3c5c7447588900237c7238f22e960591a80b5eb05aa324c6fe6aafd30389d822':
        raise ValueError('unrecognized input ' + hashlib.sha256(encoded).hexdigest())
    return subset


def reference(segments):
    """Sample a continuous left-to-right path at the 121 pixel centres."""
    pieces = np.sort(np.asarray(segments, dtype=float)[:, :, 0], axis=1)
    pieces = pieces[np.argsort(pieces[:, 0])]
    if not (np.allclose(pieces[:-1, 1], pieces[1:, 0], atol=1e-5)
            and pieces[0, 0] == 0 and pieces[-1, 1] == 121):
        raise ValueError('expected an uninterrupted monotone trace')
    p = np.array(sorted(set(tuple(t) for pair in segments for t in pair)))
    if not np.all(np.diff(p[:, 0]) > 0):
        raise ValueError('an x location has multiple y values')
    x = np.arange(121.)
    return np.c_[x, np.interp(x + .5, p[:, 0], p[:, 1]) - .5]


def evaluate(path):
    for sample, segment, cases in read_entries(path):
        for z, url, *lines in cases:
            if not url.startswith('data:image/png;base64,'):
                raise ValueError('expected an embedded PNG')
            data = base64.b64decode(url.split(',', 1)[1], validate=True)
            with Image.open(io.BytesIO(data)) as image:
                if image.size != (121, 65) or image.mode not in ('LA', 'L'):
                    raise ValueError('unexpected image format')
                if image.mode == 'LA' and image.getchannel('A').getextrema() != (255, 255):
                    raise ValueError('missing CT values')
                field = np.array(image.getchannel('L'))
            for mode, segments in zip(MODES, lines):
                ref = reference(segments)
                pins = ref[[0, -1]]
                result = trace(field, pins)
                line = np.linspace(pins[0], pins[1], len(result.xy))
                for name, curve in [('line', line), ('trace', result.xy)]:
                    e = distances(ref[1:-1], curve)
                    yield dict(scroll=sample, segment=segment, z=z, proxy=mode,
                               method=name, held=len(e), mean=round(float(e.mean()), 5),
                               p95=round(float(np.percentile(e, 95)), 5),
                               worst=round(float(e.max()), 5),
                               reverse_max=round(float(distances(curve, ref).max()), 5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path, help='local copy of the pinned viewer, read as text')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = list(evaluate(args.data))
    with args.output.open('x', encoding='utf8', newline='') as fh:
        writer = csv.DictWriter(fh, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for mode in MODES:
        group = [r for r in rows if r['proxy'] == mode]
        for method in ('line', 'trace'):
            errors = [row['mean'] for row in group if row['method'] == method]
            print(mode, method, round(np.mean(errors), 5), 'mean distance in crop pixels')


if __name__ == '__main__':
    main()
