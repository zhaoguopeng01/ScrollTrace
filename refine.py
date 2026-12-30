"""Locally adjust a CT trace between two fixed clicks. All input is local."""
import argparse
from dataclasses import dataclass
import json
import sys
from types import SimpleNamespace
from pathlib import Path

import numpy as np

from trace_sheet import draft, read_image, trace, write_new


@dataclass
class Segment:
    xy: np.ndarray
    # Locations on the original sample grid, including fractional insertions.
    grid: np.ndarray
    pins: np.ndarray

    def reduce(self, tolerance=.05):
        """Keep pins and the original stride-8 grid, subdividing as needed.

        Compare at the same parameter along both polylines. The norm of an
        affine difference is convex on each elementary interval, so testing
        vertices bounds the whole interpolated path in input pixel units.
        """
        if not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError('export tolerance must be positive and finite')
        keep = (self.grid % 8 == 0)
        keep[self.pins] = True
        idx = np.flatnonzero(keep)
        stack = list(zip(idx[:-1], idx[1:]))
        while stack:
            a, b = stack.pop()
            if b <= a + 1:
                continue
            t = ((self.grid[a + 1:b] - self.grid[a]) /
                 (self.grid[b] - self.grid[a]))
            chord = self.xy[a] + t[:, None] * (self.xy[b] - self.xy[a])
            distance = np.linalg.norm(self.xy[a + 1:b] - chord, axis=1)
            j = int(np.argmax(distance))
            if distance[j] > tolerance:
                m = a + j + 1
                keep[m] = True
                stack.extend(((a, m), (m, b)))
        return np.flatnonzero(keep)


def _patch(base, xy, lo):
    """Bind each edit to the nearest finite segment of the unedited gap."""
    if not xy:
        return Segment(base.copy(), lo + np.arange(len(base), dtype=float),
                       np.array([0, len(base) - 1]))
    v = np.diff(base, axis=0)
    vv = np.einsum('ij,ij->i', v, v)
    if np.min(vv) < 1e-16:
        raise ValueError('collapsed segment, check the original anchors')
    pinned = [(0., base[0]), (float(len(v)), base[-1])]
    for q in xy:
        fraction = np.clip(np.einsum('ij,ij->i', q - base[:-1], v) / vv, 0., 1.)
        projected = base[:-1] + fraction[:, None] * v
        distance = np.linalg.norm(projected - q, axis=1)
        j = int(np.argmin(distance))
        pos = float(j + fraction[j])
        if abs(pos - round(pos)) < 1e-7:
            pos = float(round(pos))
        # A near-integer projection and the adjacent segment's shared
        # endpoint can be arbitrarily close. Check distinct branches.
        tied = ((np.abs(distance - distance[j]) < 1e-8) &
                (np.abs(np.arange(len(v)) - j) > 1))
        if np.any(np.abs((np.arange(len(v)) + fraction)[tied] - pos) > 1e-6):
            raise ValueError('ambiguous branch, split the original gap')
        pinned.append((pos, q))
    pinned.sort(key=lambda x: x[0])
    knots = np.array([t for t, _ in pinned])
    if min(np.diff(knots)) < 1e-6:
        raise ValueError('clicks project to an endpoint or one location')
    target = np.stack([q for _, q in pinned])
    grid = np.union1d(np.arange(len(base)), knots)
    pins = np.searchsorted(grid, knots)
    original = np.column_stack([np.interp(grid, np.arange(len(base)), c)
                                for c in base.T])
    delta = target - original[pins]
    j = np.searchsorted(knots[1:], grid)
    u = (grid - knots[j]) / (knots[j + 1] - knots[j])
    weight = (u * u * (3 - 2 * u))[:, None]
    out = original + delta[j] + weight * (delta[j + 1] - delta[j])
    out[pins] = target
    if np.any(np.einsum('ij,ij->i', np.diff(out, axis=0),
                       np.diff(original, axis=0)) <= 0):
        raise ValueError('edit reverses the path, split the original gap')
    return Segment(out, grid + lo, pins)


def correct(fit, edits, shape):
    """Each [gap, x, y] uses the original one-based gap, even after other edits."""
    groups = [[] for _ in fit.anchors[1:]]
    if not isinstance(edits, list) or len(edits) > 512:
        raise ValueError('expected a JSON list of up to 512 local edits')
    bound = np.asarray(shape[::-1]) - 1
    for row in edits:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError('expected [gap, x, y] per edit')
        g, x, y = row
        if type(g) is not int or not 1 <= g <= len(groups):
            raise ValueError('invalid gap number')
        if any(type(c) not in (int, float) for c in (x, y)):
            raise ValueError('coordinates must be numbers')
        q = np.array([x, y], dtype=float)
        if not np.isfinite(q).all() or np.any(q < 0) or np.any(q > bound):
            raise ValueError('click must lie inside the image')
        groups[g - 1].append(q)
    parts = []
    for lo, hi, points in zip(fit.anchors, fit.anchors[1:], groups):
        part = _patch(fit.xy[lo:hi + 1], points, int(lo))
        if (part.xy < 0).any() or (part.xy > bound).any():
            raise ValueError('correction leaves the image, add a closer anchor')
        parts.append(part)
    return parts


def joined(parts, tolerance=None):
    out = []
    for i, part in enumerate(parts):
        points = part.xy if tolerance is None else part.xy[part.reduce(tolerance)]
        out.append(points[1:] if i else points)
    return np.vstack(out)


def collection(parts, z, origin=(0., 0.), pixel_size=(1., 1.), tolerance=.05,
               skip=()):
    """One collection per contiguous run. Point IDs are document-wide."""
    if any(type(g) is not int or not 1 <= g <= len(parts) for g in skip):
        raise ValueError('invalid gap in skip list')
    skipped = set(skip)
    result = {}
    index = 0
    start = 0
    for end in sorted(skipped | {len(parts) + 1}):
        if end - 1 > start:
            xy = joined(parts[start:end - 1], tolerance)
            # All mandatory anchors and corrections have already been retained.
            path = SimpleNamespace(xy=xy, anchors=np.array([0, len(xy)-1]))
            doc = draft(path, z, origin, pixel_size, stride=1)
            c = doc['collections']['1']
            c['name'] = f'Sheet trace, gaps {start+1} to {end-1} - review before use'
            c['points'] = {str(index + int(k)): v for k, v in c['points'].items()}
            index += len(c['points'])
            result[str(len(result) + 1)] = c
        start = end
    if not result:
        raise ValueError('no kept gaps to export')
    return {'vc_pointcollections_json_version': '1', 'collections': result}


def editor(im, fit, edits, skip, start=1, tolerance=.05):
    """The caller owns edits. Only an explicit return accepts changes."""
    import matplotlib.pyplot as plt
    if not 1 <= start < len(fit.anchors):
        raise ValueError('invalid starting gap')
    original_edits = list(edits)
    parts = correct(fit, edits, im.shape)
    if any(not 1 <= g <= len(parts) for g in skip):
        raise ValueError('invalid starting gap to skip')
    verdict = {g: 'skip' for g in skip}
    gap, accepted, visible, overview = start, False, True, False
    fig, ax = plt.subplots(figsize=(12, 7), facecolor='#f3f5f7')
    # Keep navigation and Matplotlib scale shortcuts out of the review keys.
    shortcut = getattr(fig.canvas.manager, 'key_press_handler_id', None)
    if shortcut is not None:
        fig.canvas.mpl_disconnect(shortcut)
    fig.subplots_adjust(bottom=.19, top=.86, left=.08, right=.94)
    ax.imshow(im, cmap='gray', origin='upper', interpolation='nearest')
    under, = ax.plot(*fit.xy.T, '--', color='#ffbe52', lw=1.4, label='Initial')
    over, = ax.plot([], [], color='#33ffe0', lw=1.5, label='Adjusted')
    pins = ax.scatter(*fit.xy[fit.anchors].T, c='white', edgecolors='black', s=38, zorder=6)
    picks = ax.scatter([], [], marker='D', s=38, edgecolors='#142d43', c='#ff7eb6', zorder=7)
    note = fig.text(.5, .048, '', ha='center', fontsize=10, color='#214159')
    controls = fig.text(.5, .105, 'Click to pin   ·   K keep   ·   X skip   ·   ← / → navigate   ·   U undo pin   ·   T overlays   ·   Enter finish   ·   Esc cancel',
             ha='center', fontsize=10)

    shortcuts = controls.get_text()

    def redraw(message='', zoom=False):
        controls.set_text(shortcuts)
        if overview:
            # Start a new line for each retained gap. Adjacent endpoints coincide.
            lines = []
            for i, part in enumerate(parts, 1):
                if verdict[i] == 'keep':
                    lines.extend([part.xy[part.reduce(tolerance)], [[np.nan, np.nan]]])
            under.set_visible(False)
            pins.set_visible(False)
            picks.set_visible(False)
            over.set_visible(True)
            over.set_data(*np.vstack(lines).T)
            ax.set_title('Final check   /   Cyan shows the exported paths. Look for crossings and jumps.',
                         fontsize=11, pad=12)
            controls.set_text('Enter accepts the draft    ·    Left or right returns to gap review    ·    Esc cancels')
            count = sum(v == 'skip' for v in verdict.values())
            unit = 'gap' if count == 1 else 'gaps'
            note.set_text(f'{count} {unit} omitted. A new collection starts after each break.')
            coords = np.vstack([fit.xy] + [p.xy for p in parts])
            pad = max(10., np.ptp(coords, axis=0).max() * .05)
            left, top = coords.min(axis=0) - pad
            right, bottom = coords.max(axis=0) + pad
            ax.set_xlim(left, right)
            ax.set_ylim(bottom, top)
            fig.canvas.draw_idle()
            return
        # Only display the active adjusted gap. A skipped gap has no overlay.
        state = verdict.get(gap, 'pending')
        a, b = fit.anchors[gap - 1:gap + 1]
        under.set_data(*fit.xy[a:b+1].T)
        over.set_data(*parts[gap-1].xy.T)
        pins.set_offsets(fit.xy[[a, b]])
        picks.set_offsets(np.array([q[1:] for q in edits if q[0] == gap]).reshape(-1, 2))
        for artist in (under, over, picks, pins):
            artist.set_visible(visible)
        over.set_visible(visible and state != 'skip')
        picks.set_visible(visible and state != 'skip')
        ax.set_title(f'Gap {gap}/{len(parts)}   ·   {state.upper()}   ·   {len(parts) - len(verdict)} pending'
                     '   /   amber original   ·   cyan adjusted',
                     fontsize=11, pad=12)
        note.set_text(message or 'Check the same physical sheet at both white endpoints.')
        if zoom:
            a, b = fit.anchors[gap - 1:gap + 1]
            xy = np.vstack([fit.xy[a:b+1], parts[gap-1].xy])
            pad = max(12., np.ptp(xy, axis=0).max() * .15)
            left, top = xy.min(axis=0) - pad
            right, bottom = xy.max(axis=0) + pad
            ax.set_xlim(left, right)
            ax.set_ylim(bottom, top)
        fig.canvas.draw_idle()

    def click(event):
        nonlocal parts
        if (overview or not visible or verdict.get(gap) == 'skip'
                or event.inaxes is not ax or event.button != 1 or event.xdata is None
                or event.ydata is None or getattr(fig.canvas.toolbar, 'mode', '')):
            return
        row = [gap, float(event.xdata), float(event.ydata)]
        try:
            parts = correct(fit, edits + [row], im.shape)
        except ValueError as exc:
            redraw(str(exc))
        else:
            edits.append(row)
            verdict.pop(gap, None)
            redraw()

    def key(event):
        nonlocal gap, parts, visible, accepted, overview
        if overview:
            if event.key == 'enter':
                skip[:] = sorted(g for g, v in verdict.items() if v == 'skip')
                accepted = True
                plt.close(fig)
            elif event.key in ('left', 'right'):
                overview = False
                visible = True
                redraw(zoom=True)
            elif event.key == 'escape':
                plt.close(fig)
            return
        if event.key in ('left', 'right'):
            gap = min(len(parts), max(1, gap + (1 if event.key == 'right' else -1)))
            redraw(zoom=True)
        elif event.key == 'u' and edits:
            try:
                candidate = correct(fit, edits[:-1], im.shape)
            except ValueError as exc:
                redraw('Cannot undo this pin. ' + str(exc))
                return
            gap = edits.pop()[0]
            verdict.pop(gap, None)
            parts, visible = candidate, True
            redraw(zoom=True)
        elif event.key == 't':
            visible = not visible
            redraw()
        elif event.key in ('k', 'x'):
            if event.key == 'k' and (not visible or verdict.get(gap) == 'skip'):
                visible = True
                verdict.pop(gap, None)
                redraw('Preview restored. Check the cyan path before pressing K again.', zoom=True)
                return
            verdict[gap] = 'keep' if event.key == 'k' else 'skip'
            pending = [i for i in range(1, len(parts)+1) if i not in verdict]
            if pending:
                gap = next((i for i in pending if i > gap), pending[0])
            redraw('' if pending else 'Enter shows the final overview. Esc cancels.', zoom=True)
        elif event.key == 'enter':
            if len(verdict) < len(parts):
                redraw('Choose K or X in every gap first.')
                return
            if 'keep' not in verdict.values():
                redraw('Keep at least one gap, or cancel with Esc.')
                return
            overview = True
            redraw()
        elif event.key == 'escape':
            plt.close(fig)

    fig.canvas.mpl_connect('button_press_event', click)
    fig.canvas.mpl_connect('key_press_event', key)
    redraw(zoom=True)
    plt.show()
    if not accepted:
        edits[:] = original_edits
    return accepted


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path)
    source.add_argument('--demo', type=Path, help='practice on the tutorial middle plane')
    ap.add_argument('--example', action='store_true', help='seed a simulated click in demo gap 5')
    ap.add_argument('--anchors', type=Path)
    ap.add_argument('--edits', type=Path, help='JSON array of [original gap, x, y]')
    ap.add_argument('--interactive', action='store_true')
    ap.add_argument('--skip', nargs='+', type=int, default=[], help='exclude these original gaps')
    ap.add_argument('--gap', type=int, default=1)
    ap.add_argument('--output', type=Path, help='new VC3D draft, required outside demo mode')
    ap.add_argument('--z', type=float)
    ap.add_argument('--scale', type=float, default=1.)
    ap.add_argument('--origin', type=float, nargs=2, default=[0., 0.])
    ap.add_argument('--pixel-size', type=float, nargs=2, default=[1., 1.])
    ap.add_argument('--tolerance', type=float, default=.05, help='export deviation in input pixels')
    args = ap.parse_args()
    try:
        if not 0 < args.tolerance < np.inf:
            ap.error('tolerance must be positive and finite')
        if args.example and not args.demo:
            ap.error('--example is available only with --demo')
        if args.demo:
            from benchmark import load_data
            if any(x is not None for x in (args.anchors, args.output, args.z, args.edits)):
                ap.error('demo uses tutorial coordinates and cannot export a collection')
            _, im, ref, _, _ = next(s for s in load_data(args.demo) if s[0] == 'middle')
            anchors = ref[np.rint(np.linspace(0, len(ref)-1, 8)).astype(int)]
        else:
            if args.anchors is None or args.output is None or args.z is None:
                ap.error('--image requires --anchors, --output and --z')
            if not args.interactive and args.edits is None:
                ap.error('pass --interactive or --edits, or use --edits with an empty array')
            if args.output.name.casefold() == 'abs_winding.json':
                ap.error('reserved absolute winding filename')
            if args.output.exists() or args.output.is_symlink():
                ap.error('choose an unused output path')
            if not args.output.parent.is_dir():
                ap.error('output directory does not exist')
            if (not np.isfinite([args.z, *args.origin, *args.pixel_size]).all()
                    or min(args.pixel_size) <= 0):
                ap.error('invalid volume coordinates or pixel sizes')
            im = read_image(args.image)
            anchors = json.loads(args.anchors.read_bytes())
        fit = trace(im, anchors, args.scale)
        edits = json.loads(args.edits.read_bytes()) if args.edits else []
        if args.example:
            left, right = np.rint(np.linspace(0, len(ref)-1, 8)).astype(int)[4:6]
            edits = [[5, *ref[(left+right)//2].tolist()]]
            args.gap = 5
        if args.interactive or args.demo:
            if not editor(im, fit, edits, args.skip, args.gap, args.tolerance):
                print('Cancelled. No file written.')
                return
        parts = correct(fit, edits, im.shape)
        packet = collection(parts, 0 if args.demo else args.z, args.origin,
                            args.pixel_size, args.tolerance, args.skip)
        n = sum(len(c['points']) for c in packet['collections'].values())
        if args.demo:
            print('Practice complete. No output file written.')
            return
        print(json.dumps({'edits': edits, 'input_vertices': len(fit.xy),
                          'skip': args.skip, 'output_vertices': n},
                         allow_nan=False), flush=True)
        write_new(args.output, packet)
        print('Draft written. Inspect in a separate project.', file=sys.stderr)
    except (ValueError, TypeError, OSError, OverflowError) as exc:
        ap.error(str(exc))


if __name__ == '__main__':
    main()
