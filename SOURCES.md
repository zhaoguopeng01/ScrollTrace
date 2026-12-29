# Data and reproduction

## Public tutorial

The [Vesuvius Challenge tutorial](https://vesuviuschallenge.org/get_started) identifies the three planes as real CT views of one sheet of PHerc. Paris. 4. The [pinned asset directory](https://github.com/ScrollPrize/villa/tree/1ad413dc22b717e515e61c127a7864cf0bd17e91/scrollprize.org/static/get-started/seg) contains the reference curves and display-resolution images. Obtain these four files from the source and keep their names and bytes unchanged.

| File | SHA-256 |
|---|---|
| [manifest.json](https://raw.githubusercontent.com/ScrollPrize/villa/1ad413dc22b717e515e61c127a7864cf0bd17e91/scrollprize.org/static/get-started/seg/manifest.json) | `76e7587aeeceff46204ade190203e332d4bfe45021c7e176a7187ceb9b6d34d8` |
| [detail_top.webp](https://raw.githubusercontent.com/ScrollPrize/villa/1ad413dc22b717e515e61c127a7864cf0bd17e91/scrollprize.org/static/get-started/seg/detail_top.webp) | `a5935620243f66e1c9661a0fcf89d7a337fc169297b737bda73b625c65b370e4` |
| [detail_middle.webp](https://raw.githubusercontent.com/ScrollPrize/villa/1ad413dc22b717e515e61c127a7864cf0bd17e91/scrollprize.org/static/get-started/seg/detail_middle.webp) | `ffa401ac3d586e47de1c0a5f6c9cec37f0c4a2d16ce876d4f7516742041d9be1` |
| [detail_bottom.webp](https://raw.githubusercontent.com/ScrollPrize/villa/1ad413dc22b717e515e61c127a7864cf0bd17e91/scrollprize.org/static/get-started/seg/detail_bottom.webp) | `b2d0a04d5865ce7b137791ab0be84be7444fb36f2c12ff8f1c6de3ee5731408f` |

`benchmark.py` verifies the files before parsing. Neither the web tutorial nor its software is required at runtime. The full comparison consists of five uniform anchor counts, ten seeded irregular placements, ten noisy placements, four methods and three planes. The estimates use the same chord-length parameterization. Reverse maxima measure the largest distance from a predicted path vertex to the reference polyline.

### Coordinate conversion and thresholds

The [asset builder](https://github.com/ScrollPrize/villa/blob/1ad413dc22b717e515e61c127a7864cf0bd17e91/scrollprize.org/scripts/genGetStartedReal.py) intersects a surface mesh with a plane and rounds positions to 0.1 full-view pixel. A square detail of width `side` in the 1,280-pixel overview is shown as a 1,400-pixel crop. Given overview coordinates `(u,v)` and inset origin `(x0,y0)`, the benchmark computes

```text
r = 1400 / side
x = (u - x0) * r - 0.5
y = (v - y0) * r - 0.5
```

The half-pixel shift expresses canvas edge coordinates in a centre-indexed array. Display rounding, resampling and WebP compression limit precision. The reference is a projection of a mesh. It has no certified physical accuracy at a fraction of a pixel.

The tutorial's [tap handler](https://github.com/ScrollPrize/villa/blob/1ad413dc22b717e515e61c127a7864cf0bd17e91/scrollprize.org/src/components/getstarted/SegDemo.js) measures the distance `d` between a click and the nearest **reference vertex** in overview pixels. It clamps `1 − (d − 1.45) / (3.03 − 1.45)` to [0, 1]. Thus `tolerancePx = 1.45` is the last full-quality distance, while `maxDistPx = 3.03` is the first zero-quality distance. The benchmark adopts both distances as descriptive cutoffs and reports counts at `e > 1.45r` and `e ≥ 3.03r`. Its error `e` goes from withheld reference vertices to predicted **segments**. This is a separate geometric test, with no claim to reproduce the tutorial score or detect layer jumps.

| Plane | Manifest z | Inset side | Full-quality limit in detail px | Zero-quality distance in detail px |
|---|---:|---:|---:|---:|
| Top, development | 65407 | 344.1 | 5.89945 | 12.32781 |
| Middle | 65075 | 338.7 | 5.99350 | 12.52436 |
| Bottom | 64608 | 338.6 | 5.99527 | 12.52806 |

### Inspection

On the middle plane with eight anchors, all seven lower-threshold misses are at zero-based reference indices 177–183, in the fifth gap. The direction fields at the two scales agree quite closely there. Their agreement alone does not catch the drift. The viewer also flags displacement from the natural spline. This additional diagnostic was added after inspecting the results. It flags five of seven gaps on the middle plane, including the fifth. It does not change the fitted path. No diagnostic here is calibrated as a probability.

## Cross-scroll stress test

The supplementary data come from [Papyrus Surface Rebuild](https://github.com/nicolatrozzi/papyrus-surface-rebuild/tree/ffa96f01d04068cfac7a62a4b3d32779e6a75f87). See the [evidence notes](https://github.com/nicolatrozzi/papyrus-surface-rebuild/blob/ffa96f01d04068cfac7a62a4b3d32779e6a75f87/evidence/README.md) for selection and registration caveats. Save the [pinned viewer source](https://raw.githubusercontent.com/nicolatrozzi/papyrus-surface-rebuild/ffa96f01d04068cfac7a62a4b3d32779e6a75f87/Compare%20the%20scan.html) as `viewer.txt`. No browser or script execution is needed.

```sh
python3 -B crosscheck.py viewer.txt replay_cross.csv
```

The reader parses the JSON data array as text, checks a digest of the relevant fields and reads only its grayscale crops and two sets of unbroken geometry. The source has three 121 × 65 views per segment. Both `full` (propose and rebuild) and `mesh` (direct mesh) cover each crop edge to edge. Each reference is sampled at the 121 column centres, subtracting 0.5 from canvas y for pixel-centre coordinates. Only the two endpoint values enter the trace. The remaining 119 positions are scored against each output. With two points, the natural cubic reduces to a straight line. The tracer uses exactly the same settings as the main evaluation. No tutorial distance cutoff is transferred between resolutions.

| Scroll and segment | z cuts | Rebuilt, line → guided | Direct mesh, line → guided |
|---|---|---:|---:|
| PHerc1447 · 20251105093211 | 13108, 13118, 13128 | 0.999 → 0.317 | 1.020 → 0.275 |
| PHerc0500P2 · 20250716055236 | 7597, 7607, 7617 | 1.083 → 0.912 | 1.246 → 0.906 |
| PHerc0500P2 · 20250611133823 | 10800, 10810, 10820 | 0.658 → 1.182 | 0.840 → 1.024 |
| Mean across nine crops | | 0.913 → 0.804 | 1.035 → 0.735 |

These are small, contrast-adjusted views of segments selected for geometry defects. Both reference methods come from one study. They need not agree with the real anatomical surface. This comparison tests consistency with those estimates only. Keep these pixel distances separate from the larger tutorial views.

## Attribution and scope of use

- Vesuvius Challenge. *Vesuvius Challenge – CT Scans of Herculaneum Papyri*. [Full author list and dataset citation](https://vesuviuschallenge.org/data#how-to-cite).
- For the historical Scroll 1 context, see the EduceLab-Scrolls dataset from EduceLab / University of Kentucky. [EduceLab-Scrolls, 2023, full citation and authors](https://doi.org/10.48550/arXiv.2304.02084). The tutorial asset manifest does not itself identify a complete acquisition history.
- [Papyrus Surface Rebuild](https://github.com/nicolatrozzi/papyrus-surface-rebuild/tree/ffa96f01d04068cfac7a62a4b3d32779e6a75f87), credited to the source repository and its contributors. Its published cropped views and traces supplied the cross-scroll comparison. The computed summary measurements, aggregation and chart are new.
- The project [data page](https://vesuviuschallenge.org/data#licenses) and the supplementary source identify [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for their respective data, subject to asset-specific rules. Retain these terms for derived data and measurements. The separate [legacy data agreement](https://dl.ash2txt.org/LICENSE.txt) has additional constraints on redistribution and newly revealed text. This project contains no scan files, embedded source images, original tracing arrays or recovered text. No permission to redistribute source data or use them commercially is granted here.
