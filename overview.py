"""Render a comparison chart from aggregate scores only."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def build():
    with Path(__file__).with_name('results.csv').open(encoding='utf8') as handle:
        rows = [r for r in csv.DictReader(handle) if r['layout'] == 'uniform']
    metric = {(r['plane'], r['method'], int(r['anchors'])): float(r['mean']) for r in rows}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.hashsalt': 'sheet-comparison'})
    fig = plt.figure(figsize=(12, 5.6), facecolor='#fbfbf9')
    color = '#102c38'
    fig.text(.045, .895, 'Tracing one sheet on PHerc. Paris. 4', fontsize=21, weight='bold', color=color)
    fig.text(.045, .82, 'Mean distance to withheld points in detail-image pixels. Lower is better.',
             fontsize=12, color='#45616a')
    left = fig.add_axes([.17, .24, .3, .44], facecolor='none')
    right = fig.add_axes([.614, .24, .33, .44], facecolor='none')
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.tick_params(colors=color, length=0, pad=8, labelsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.045, .73, 'Eight anchors per plane', fontsize=13, weight='bold', color=color)
    fig.text(.55, .73, 'Changing the anchor count', fontsize=13, weight='bold', color=color)
    names = ['line', 'pchip', 'cubic', 'trace']
    for i, name in enumerate(names):
        for j, plane in enumerate(['middle', 'bottom']):
            y = 3 - i + (.175 if j == 0 else -.175)
            value = metric[(plane, name, 8)]
            paint = ['#147677', '#56b7ad'] if name == 'trace' else ['#425e70', '#a8bac6']
            left.barh(y, value, height=.29, color=paint[j])
            left.text(value + .09, y, f'{value:.2f}', va='center', color=color, size=9)
    left.set_yticks([3, 2, 1, 0], ['Straight line', 'PCHIP', 'Natural cubic', 'CT-guided'])
    left.set_xticks([0, 2, 4, 6])
    left.set_xlim(0, 6.6)
    left.grid(axis='x', color='#dee4e3')
    fig.text(.045, .117, 'Upper bar   Middle plane     /     Lower bar   Bottom plane', size=10, color=color)
    counts = [4, 6, 8, 12, 16]
    for method, paint, label in [('cubic', '#425e70', 'Natural cubic'), ('trace', '#147677', 'CT-guided')]:
        values = [np.mean([metric[(p, method, n)] for p in ('middle', 'bottom')]) for n in counts]
        right.plot(counts, values, marker='o', lw=2.5, color=paint, label=label)
    right.set_xticks(counts)
    right.set_yscale('log')
    right.set_ylim(.85, 21)
    right.set_yticks([1, 2, 4, 8, 16], ['1', '2', '4', '8', '16'])
    right.minorticks_off()
    right.grid(axis='y', color='#dee4e3')
    right.legend(loc='upper right', frameon=False, fontsize=9)
    fig.text(.55, .117, 'Both planes combined    /    Logarithmic distance axis', size=10, color=color)
    fig.text(.045, .042, 'Two evaluation slices from one region. Each curve uses the same anchors. '
             'The development slice is excluded.', color='#45616a', size=9.3)
    with Path('overview.svg').open('xb') as out:
        fig.savefig(out, format='svg', metadata={'Date': None})
    plt.close(fig)


if __name__ == '__main__':
    build()
