"""Linked local comparison of a plain spline, a CT-guided draft and any reference.

Use 1–9 to zoom into a gap, 0 to reset, G to toggle reference, T to toggle traces.
No source image or coordinates are written by the viewer.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from benchmark import distances, load_data
from trace_sheet import read_image, sample_curve, trace


def compare(image, p, tolerance, scale=1.):
    if not 0 < tolerance < np.inf:
        raise ValueError('warning distance must be positive and finite')
    fit = trace(image, p, scale)
    knots, samples, pins = sample_curve(p, scale)
    cubic = CubicSpline(knots, p, axis=0, bc_type='natural')(samples)
    delta = np.linalg.norm(fit.xy - cubic, axis=1)
    gaps = []
    for k, (a, b) in enumerate(zip(pins[:-1], pins[1:]), 1):
        part = slice(a, b + 1)
        d = float(delta[part].max())
        spread = float(fit.disagreement[part].max())
        boundary = bool(fit.clipped[part].any())
        anchors_only = bool(b - a < 2)
        gaps.append(dict(gap=k, anchors_only=anchors_only,
                         shift_px=None if anchors_only else round(d, 3),
                         spread_px=None if anchors_only else round(spread, 3),
                         boundary=boundary,
                         inspect=anchors_only or boundary or max(d, spread) > tolerance))
    return fit, cubic, gaps


def draw(image, p, tolerance, scale, title, ref=None, limit=None):
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    fit, cubic, gaps = compare(image, p, tolerance, scale)
    for gap in gaps:
        print(json.dumps(gap))
    print('Inspect every gap. Flags indicate missing interior samples, disagreement or clipping.')
    fig = plt.figure(figsize=(14, 7.5), layout='constrained', facecolor='#f8f8f6')
    grid = GridSpec(2, 2, height_ratios=[1.6, 1], figure=fig)
    left = fig.add_subplot(grid[0, 0])
    right = fig.add_subplot(grid[0, 1], sharex=left, sharey=left)
    low = fig.add_subplot(grid[1, :])
    fig.suptitle(title + '   /   ' + str(len(p)) + ' anchors', fontsize=15, fontweight='bold')
    overlay, guide = [], []
    for ax, curve, kind, color in [
            (left, cubic, 'Natural cubic', '#ffb748'),
            (right, fit.xy, 'CT-guided trace', '#29ecd0')]:
        ax.imshow(image, cmap='gray', origin='upper', interpolation='nearest')
        ax.set_title(kind + ('  ·  white dashes show the reference' if ref is not None else ''),
                     fontsize=10)
        overlay.extend(ax.plot(*curve.T, color=color, linewidth=1.9))
        if ref is not None:
            guide.extend(ax.plot(*ref.T, '--', color='white', linewidth=.95))
        ax.scatter(*p.T, facecolors='#f8f8f6', edgecolors='#192d37', s=28, zorder=6)
        ax.set_xlabel('x (input pixels)')
    left.set_ylabel('y (input pixels)')
    if ref is not None:
        index = np.rint(np.linspace(0, len(ref) - 1, len(p))).astype(int)
        mask = np.ones(len(ref), bool)
        mask[index] = False
        xx = np.interp(np.flatnonzero(mask), index, np.arange(len(p)))
        for path, name, colour in [(cubic, 'Natural cubic', '#b36107'),
                                   (fit.xy, 'CT-guided', '#057a73')]:
            err = distances(ref[mask], path)
            low.plot(xx, err, color=colour, lw=1.6, label=name)
        low.set_ylabel('Held-out distance (px)')
        low.axhline(limit, ls=':', color='#5e398c', label='Demo zero-quality distance')
        low.axhline(tolerance, ls='--', color='#983740', label='Demo full-quality limit')
    else:
        xx = np.interp(np.arange(len(fit.xy)), fit.anchors, np.arange(len(p)))
        low.plot(xx, np.linalg.norm(fit.xy - cubic, axis=1), color='#b36107',
                 label='Displacement from cubic')
        low.plot(xx, fit.disagreement, color='#057a73', label='Two-scale spread')
        low.axhline(tolerance, ls='--', color='#983740', label='Inspection threshold')
        low.set_ylabel('Model differences (px)')
    low.set_xlim(0, len(p) - 1)
    low.set_ylim(bottom=0)
    low.set_xticks(np.arange(len(p) - 1) + .5, np.arange(1, len(p)))
    low.set_xlabel('Gap number   ·   Click a gap to inspect   ·   0 resets   ·   T toggles traces   ·   G toggles reference')
    low.legend(loc='upper center', bbox_to_anchor=(.5, 1.23), ncol=4, frameon=False, fontsize=9)
    low.grid(axis='y', color='#e2e6e7')
    for j in range(1, len(p) - 1):
        low.axvline(j, color='#e2e6e7', lw=.8)
    for ax in (left, right, low):
        ax.tick_params(labelsize=8)
        for spine in ax.spines.values():
            spine.set_color('#bac4c7')

    def zoom(gap):
        if not 0 <= gap < len(p):
            return
        span = slice(None) if gap == 0 else slice(fit.anchors[gap-1], fit.anchors[gap] + 1)
        coords = np.vstack([fit.xy[span], cubic[span]])
        margin = .07 * max(np.ptp(coords, axis=0)) + 5
        minimum, maximum = coords.min(axis=0) - margin, coords.max(axis=0) + margin
        left.set_xlim(minimum[0], maximum[0])
        left.set_ylim(maximum[1], minimum[1])
        fig.canvas.draw_idle()

    def key(event):
        if event.key in tuple('0123456789'):
            zoom(int(event.key))
        elif event.key in ('t', 'g'):
            for line in (overlay if event.key == 't' else guide):
                line.set_visible(not line.get_visible())
            fig.canvas.draw_idle()

    def click(event):
        if event.inaxes is low and event.xdata is not None:
            zoom(min(len(p)-1, int(event.xdata)+1))

    zoom(0)
    fig.canvas.mpl_connect('button_press_event', click)
    fig.canvas.mpl_connect('key_press_event', key)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--demo', type=Path)
    group.add_argument('--image', type=Path)
    ap.add_argument('--plane', choices=('top', 'middle', 'bottom'), default='middle')
    ap.add_argument('--count', type=int, choices=(4, 6, 8, 12, 16), default=8)
    ap.add_argument('--anchors', type=Path)
    ap.add_argument('--warn-px', type=float)
    ap.add_argument('--scale', type=float, default=1.)
    ap.add_argument('--check', action='store_true', help='draw in memory without opening a window')
    args = ap.parse_args()
    if args.check:
        import matplotlib
        matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    if args.demo:
        if args.warn_px is not None or args.anchors is not None or args.scale != 1:
            ap.error('demo uses the fixed manifest thresholds, anchor rule and scale')
        _, image, ref, tol, limit = next(r for r in load_data(args.demo) if r[0] == args.plane)
        p = ref[np.rint(np.linspace(0, len(ref) - 1, args.count)).astype(int)]
        fig = draw(image, p, tol, 1., 'PHerc. Paris. 4   /   ' + args.plane, ref, limit)
    else:
        if args.anchors is None or args.warn_px is None:
            ap.error('--image requires --anchors and --warn-px')
        image = read_image(args.image)
        p = np.array(json.loads(args.anchors.read_bytes()), dtype=float)
        fig = draw(image, p, args.warn_px, args.scale, 'Draft review')
    if args.check:
        fig.canvas.draw()
        plt.close(fig)
    else:
        plt.show()


if __name__ == '__main__':
    main()
