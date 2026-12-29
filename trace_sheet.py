"""Trace a sheet between ordered CT slice anchors and export a VC3D draft."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter, map_coordinates


@dataclass
class Trace:
    xy: np.ndarray
    anchors: np.ndarray
    disagreement: np.ndarray
    coherence: np.ndarray
    clipped: np.ndarray

    def review_points(self):
        """One record per one-based gap, in the same order as the viewer."""
        result = []
        for k, (lo, hi) in enumerate(zip(self.anchors[:-1], self.anchors[1:]), 1):
            boundary = bool(self.clipped[lo:hi + 1].any())
            if hi - lo < 2:
                result.append(dict(gap=k, anchors_only=True, xy=None,
                                   spread_px=None, coherence=None, boundary=boundary,
                                   priority=None))
                continue
            ids = np.arange(lo + 1, hi)
            score = (self.disagreement[ids] + 2 * (1 - self.coherence[ids])
                     + 100 * self.clipped[ids])
            j = ids[score.argmax()]
            result.append(dict(gap=k, anchors_only=False, xy=self.xy[j].tolist(),
                               spread_px=float(self.disagreement[j]),
                               coherence=float(self.coherence[j]),
                               boundary=boundary, priority=float(score.max())))
        return result


def sample_curve(points, step=1.0):
    """Return chord-length knots, sample positions and anchor indices."""
    if not (0 < step < np.inf):
        raise ValueError('step must be positive and finite')
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    if not np.all(distances > 1e-6):
        raise ValueError('consecutive anchors must differ')
    knots = np.r_[0., distances.cumsum()]
    counts = np.ceil(distances / step)
    if counts.sum() > 50000:
        raise ValueError('split very long traces into shorter pieces')
    indices = np.r_[0, counts.astype(int).cumsum()]
    samples = np.interp(np.arange(indices[-1] + 1), indices, knots)
    return knots, samples, indices


def _solve(rate, weight, pins):
    """Minimize weighted slope errors, bending energy and a small offset prior."""
    n = len(rate) + 1
    # Lower band storage, with exactly zero displacement at each anchor.
    a = np.zeros((3, n), dtype=float)
    a[0] = .001 ** 2
    a[0, :-1] += weight
    a[0, 1:] += weight
    a[1, :-1] -= weight
    bend = 16.
    for i, c in enumerate((1., 4., 1.)):
        a[0, i:i + n - 2] += c * bend
    a[1, :n - 2] -= 2 * bend
    a[1, 1:n - 1] -= 2 * bend
    a[2, :n - 2] += bend
    b = np.zeros(n)
    b[:-1] -= weight * rate
    b[1:] += weight * rate
    fixed = np.zeros(n, dtype=bool)
    fixed[pins] = True
    for k in (1, 2):
        a[k, :n - k] *= ~(fixed[:-k] | fixed[k:])
    a[0, pins] = 1.
    b[pins] = 0.
    return solveh_banded(a, b, lower=True, check_finite=False)


def _follow(products, sigmas, pins, half):
    """Trace the local least-variation direction of an unrolled image strip."""
    structure = [gaussian_filter(v, sigmas) for v in products]
    n = products[0].shape[0]
    row = np.arange(n)
    offset = np.zeros(n)
    clipped = np.zeros(n, dtype=bool)
    for _ in range(4):
        rr, tt, tr = (map_coordinates(a, [row, half + offset], order=1, mode='nearest')
                      for a in structure)
        slope = np.clip(-tr / (rr + .03 * tt + 1e-12), -.8, .8)
        coherence = np.clip((rr - tt) / (rr + tt + 1e-12), 0., 1.)
        w = np.maximum(.05, .5 * (coherence[:-1] + coherence[1:]))
        offset = _solve(.5 * (slope[:-1] + slope[1:]), w, pins)
        clipped |= np.abs(offset) >= half - 2 * sigmas[1]
        offset = np.clip(offset, -half + sigmas[1], half - sigmas[1])
    return offset, coherence, clipped


def trace(image, anchors, scale=1.):
    """Fit a 2D curve. Coordinates are (x,y), pixel centres indexed from zero.

    The scale is the number of input pixels per tracing pixel. Use 1 for the
    demonstration. Anchors must run in order along a single visible sheet.
    """
    im = np.asarray(image)
    p = np.asarray(anchors, dtype=float)
    if im.ndim != 2 or min(im.shape) < 2 or im.dtype.kind not in 'iuf':
        raise ValueError('expected a 2D numeric CT slice')
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('expected at least two finite [x,y] anchors')
    bounds = np.array(im.shape[::-1]) - 1
    if (p < 0).any() or (p > bounds).any():
        raise ValueError('anchors must lie in the image')
    if not (.1 <= scale <= 100.):
        raise ValueError('scale must be between 0.1 and 100')
    knots, samples, pins = sample_curve(p, scale)
    curve = CubicSpline(knots, p, axis=0, bc_type='natural')(samples)
    tangent = np.gradient(curve, axis=0)
    length = np.linalg.norm(tangent, axis=1)
    steps = np.diff(curve, axis=0)
    if min(length) < 1e-6 or np.any((steps[:-1] * steps[1:]).sum(axis=1) <= 0):
        raise ValueError('ambiguous reversal, split the curve or add anchors')
    normal = tangent[:, ::-1] * [-1., 1.] / length[:, None]
    half = 64
    delta = np.arange(-half, half + 1) * scale
    # Only sample the ribbon. No volume-wide gradient arrays.
    pixels = curve[:, None, :] + normal[:, None, :] * delta[None, :, None]
    strip = map_coordinates(im, pixels.transpose(2, 0, 1)[::-1], order=1,
                            output=np.float64, mode='nearest')
    if not np.isfinite(strip).all():
        raise ValueError('nonfinite intensity in the tracing region')
    if len(curve) == len(p):
        edge = (np.minimum(p, bounds - p) < 10 * scale).any(axis=1)
        return Trace(p.copy(), pins, np.zeros(len(p)), np.zeros(len(p)), edge)
    low, high = strip.min(), strip.max()
    if high > low:
        strip = (strip - low) / (high - low)
    dt, dr = np.gradient(gaussian_filter(strip, 1.25))
    products = (dr * dr, dt * dt, dr * dt)
    a, ca, ba = _follow(products, (10., 6.), pins, half)
    b, cb, bb = _follow(products, (14., 10.), pins, half)
    xy = curve + (.5 * scale * (a + b))[:, None] * normal
    edge = (np.minimum(xy, bounds - xy) < 10 * scale).any(axis=1)
    xy = np.clip(xy, 0., bounds)
    xy[pins] = p
    return Trace(xy, pins, scale * abs(a - b), np.minimum(ca, cb), edge | ba | bb)


def read_image(path):
    """Read a 2D array or an existing grayscale image. No network activity."""
    if Path(path).suffix.lower() == '.npy':
        image = np.load(path, allow_pickle=False)
    else:
        from PIL import Image
        with Image.open(path) as fh:
            if getattr(fh, 'n_frames', 1) != 1:
                raise ValueError('supply one plane, not a multi-frame file')
            image = np.asarray(fh)
            if image.ndim == 3:
                if image.shape[2] < 3 or np.max(np.ptp(image[..., :3], axis=2)) > 1:
                    raise ValueError('supply a grayscale slice')
                image = image[..., 0]
    if image.ndim != 2:
        raise ValueError('expected a single 2D plane')
    return image


def draft(result, z, origin=(0., 0.), pixel_size=(1., 1.), stride=8):
    """Emit one unreviewed VC3D v1 point collection, never a winding number."""
    origin = np.asarray(origin, dtype=float)
    scale = np.asarray(pixel_size, dtype=float)
    if (scale.shape != (2,) or origin.shape != (2,) or not np.isfinite(z)
            or not np.isfinite([origin, scale]).all() or min(scale) <= 0
            or type(stride) is not int or stride < 1):
        raise ValueError('check origin, z, positive pixel sizes and integer stride')
    keep = np.union1d(result.anchors, np.arange(0, len(result.xy), stride))
    xy = origin + scale * result.xy[keep]
    pts = {str(i): {'p': [float(x), float(y), float(z)], 'wind_a': None,
                    'creation_time': 0} for i, (x, y) in enumerate(xy, 1)}
    return {'vc_pointcollections_json_version': '1', 'collections': {
        '1': {'name': 'Sheet trace - review before use', 'points': pts,
              'winding_is_absolute': False, 'metadata': {'winding_is_absolute': False},
              'color': [.1, .8, .8]}}}


def write_new(path, payload):
    if Path(path).name.casefold() == 'abs_winding.json':
        raise ValueError('abs_winding.json is reserved for absolute windings')
    text = json.dumps(payload, allow_nan=False, indent=2) + '\n'
    with Path(path).open('x', encoding='utf8') as out:
        out.write(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image', type=Path)
    parser.add_argument('anchors', type=Path, help='JSON array of ordered [x,y] pixels')
    parser.add_argument('output', type=Path, help='new VC3D point-collection JSON')
    parser.add_argument('--z', type=float, required=True, help='z in target volume coordinates')
    parser.add_argument('--origin', nargs=2, type=float, default=[0., 0.], metavar=('X0', 'Y0'))
    parser.add_argument('--pixel-size', nargs=2, type=float, default=[1., 1.], metavar=('DX', 'DY'))
    parser.add_argument('--stride', type=int, default=8)
    parser.add_argument('--scale', type=float, default=1.)
    args = parser.parse_args()
    try:
        points = json.loads(args.anchors.read_text(encoding='utf8'))
        fit = trace(read_image(args.image), points, args.scale)
        payload = draft(fit, args.z, args.origin, args.pixel_size, args.stride)
        write_new(args.output, payload)
        print(json.dumps({'review_in_input_pixels': fit.review_points()}, indent=2))
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
