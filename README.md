# ScrollTrace

A CPU tool for following a visible sheet between sparse, ordered clicks in a CT slice. It proposes a curve, highlights stretches worth checking, and writes a separate [VC3D point collection](https://github.com/ScrollPrize/villa/blob/1ad413dc22b717e515e61c127a7864cf0bd17e91/volume-cartographer/core/src/PointCollections.cpp) for review. A verified collection can serve as a [same-winding constraint](https://vesuviuschallenge.org/open_problems/winding_annotations) for a spiral fit.

**Where it helped.** With eight anchors on each of two evaluation slices of PHerc. Paris. 4, mean distance to held-out reference vertices fell from 3.013 to 1.923 detail pixels relative to a natural cubic spline. **Where it failed.** On the middle slice with 16 anchors, the spline was better, 0.535 versus 1.280 pixels. The two slices show the same region of one scroll. Neither distance nor local direction alone establishes winding identity.

![Distance versus interpolation method and anchor count on the two evaluation slices](overview.svg)

**Correct one gap.** [Pin a correction or break a trace at a crack](LOCAL_EDITS.md). The editor keeps the other reviewed gaps fixed and exports separate point collections on either side of a break. [Simulated clicks on the middle and bottom planes](LOCAL_EDITS.md#reproduce-the-comparison) reduced the mean edited-gap error in 283 of 324 trials. A full refit did better on average with dense anchors.

## Try the comparison

The scripts read local files only. The core needs Python, NumPy and SciPy. Pillow reads the tutorial images. Matplotlib is optional for viewing and charting. The tested versions were Python 3.12.2, NumPy 2.4.1, SciPy 1.17.0, Pillow 11.3.0 and Matplotlib 3.10.1 on macOS arm64.

1. Obtain the four files listed in [Data and reproduction](SOURCES.md) from the public tutorial. Keep them together in a local `data` folder.
2. Run the checks and open the middle plane.

```sh
python3 -B -m unittest -v test_trace.py
python3 -B benchmark.py data replay.csv --timing --check-export
python3 -B review.py --demo data --plane middle --count 8
```

The viewer pairs the natural cubic and CT-guided paths over identical input data. Click **gap 5** below the two panels to see the seven missed vertices. Press **T** to hide the two paths, **G** to hide the white reference, and **0** to reset. Try `--count 16` to inspect the counterexample. Append `--check` for an in-memory render without a display. The viewer writes no images. To regenerate the aggregate chart, run `overview.py` from an empty output directory using its full path.

## Trace a new slice

Use one grayscale image or a numeric 2D `.npy` array. Supply ordered `[x,y]` anchors along a single visible sheet in a JSON array. Pixel centres start at `[0,0]` in the upper left. Positive x goes right and positive y down. For example, three clicks in a sufficiently large crop could look like this.

```json
[[24, 80], [175.5, 58], [298, 90]]
```

```sh
python3 -B review.py --image slice.tif --anchors anchors.json --warn-px 5
python3 -B trace_sheet.py slice.tif anchors.json sheet_scanA_z700_run01.json --z 700 --origin 3200 1900 --pixel-size 2 2 --stride 8
```

- Set `--warn-px` to a displacement that warrants inspection **in your input pixels**. A gap is flagged when the curve moves farther than this from the spline, the two CT scales disagree by more than this, or the fit approaches a boundary. These are inspection cues. They can miss layer jumps or flag a correct trace.
- Both commands number gaps from 1 in anchor order. A gap shorter than or equal to one tracing step has no interior sample. Both reports mark it `anchors_only` and leave unavailable measurements null. Review those gaps directly.
- Add an anchor or split the run at cracks, tight folds, seams, weak contrast or any ambiguous branch. Inspect all gaps. An entire region can agree at both scales while belonging to a neighbouring layer.
- `--scale` is the number of image pixels per tracing step. The default is 1. On an image with twice the sampling density of the same structure, try 2, consistently in both commands. This affects the tracing field. `--pixel-size` only maps output coordinates.
- The example maps local pixel `(x,y)` to volume `(3200 + 2x, 1900 + 2y, 700)`. Specify the location of pixel centre `(0,0)`, including any sampling offset. This supports axis-aligned XY slices. Reorient oblique inputs separately.
- The exporter retains every input anchor and samples every eighth path vertex by default. Use `--stride 1` to retain the full fitted path used by the benchmark. Output is a new version-1 point collection with null winding values. The file is never merged into a store or allowed to overwrite an existing file. The linked VC3D loader clears active collections when loading a valid file. Use a separate project for review and keep existing annotations backed up. Format and coordinate tests passed locally. Import into a running VC3D build remains untested.

### Handing a reviewed collection to spiral fitting

Give each new source a **unique filename stem** within its dataset. The [object-store reader](https://github.com/ScrollPrize/villa/blob/1ad413dc22b717e515e61c127a7864cf0bd17e91/vc_object_store/src/formats/PointCollectionInput.cpp#L61-L76) derives identity from the dataset namespace, file stem and numeric collection ID. It treats `abs_winding.json` specially. The draft explicitly sets `winding_is_absolute` false in both relevant locations and the CLI refuses that reserved filename.

The current [spiral workflow](https://github.com/ScrollPrize/villa/blob/1ad413dc22b717e515e61c127a7864cf0bd17e91/spiral-fitting/README.md#L343-L401) consumes an object store. For a new dataset, use `vc_object_ingest --point-collections` with the existing dataset namespace (`--derive-uuids`), reference volume (`--volume-uuid`) and frame scale (`--scale-factor`, stored coordinates per reference voxel). Use scale factor 1 when the draft already uses reference-volume voxels. Update existing objects through the store API. Neither ingest nor the spiral fit was run here.

[Unattached strips](https://github.com/ScrollPrize/villa/blob/1ad413dc22b717e515e61c127a7864cf0bd17e91/spiral-fitting/losses.py#L1280-L1285) use numeric point order. Consecutive points must differ by less than π radians around the scroll axis in fit coordinates. Check this before use and reduce the stride or split ambiguous arcs. The tracer has no scroll axis and cannot verify that condition.

## How the fit works

A natural cubic through the anchors defines a curved strip. The algorithm samples 64 steps to either side of the spline along its local normals. It follows the direction of smallest intensity change, so a bright neighbouring ridge does not automatically attract the path.

Let `t` measure progress along the strip and `r` the transverse offset. Smoothed gradient products yield a preferred slope `s = −⟨Iₜ Iᵣ⟩ / (⟨Iᵣ²⟩ + 0.03⟨Iₜ²⟩ + ε)`. A banded least-squares solve balances the discrepancy between adjacent offsets and the preferred slope, a curvature penalty and a weak pull toward the spline. The offset is fixed to zero at each anchor. The algorithm samples the direction field again along the updated path for four solves at each of two Gaussian scales, `(10,6)` and `(14,10)` in tracing steps. Their mean gives the final path. Their separation provides one inspection cue.

The method uses no training set or checkpoint. It assumes local sheet continuity between clicks. It does not determine whether the anchors themselves belong to the same winding.

## Results and failure cases

The [three public tutorial planes](https://vesuviuschallenge.org/get_started) each provide 275 rounded surface vertices. The top plane was used for development. The settings above were fixed before scoring the middle and bottom planes. The primary test supplies eight vertices at rounded, equally spaced **indices** including both ends. Each method sees the same anchors. Each withheld vertex is scored by Euclidean distance to its nearest finite segment on the predicted path. All numbers below use pixels of the 1,400 × 1,400 detail image.

| Plane | Method | Mean | 95th percentile | Maximum | Above lower threshold | At or above upper threshold |
|---|---|---:|---:|---:|---:|---:|
| Middle | Straight lines | 4.258 | 16.313 | 19.791 | 49 | 22 |
| Middle | PCHIP | 3.275 | 10.051 | 13.087 | 54 | 4 |
| Middle | Natural cubic | 2.909 | 8.424 | 9.961 | 37 | 0 |
| Middle | CT-guided | **1.779** | **4.899** | **7.427** | **7** | 0 |
| Bottom | Straight lines | 5.705 | 14.966 | 19.021 | 104 | 23 |
| Bottom | PCHIP | 3.769 | 9.425 | 11.061 | 65 | 0 |
| Bottom | Natural cubic | 3.117 | 8.017 | 9.735 | 40 | 0 |
| Bottom | CT-guided | **2.067** | **4.984** | **5.880** | **0** | 0 |

The thresholds come from the tutorial's visual feedback. Their [meaning and coordinate conversion](SOURCES.md) matter. The two evaluation planes contribute 267 withheld vertices each. The guided method and natural cubic both remain below the upper threshold at eight anchors. At four anchors, the guided method reaches or exceeds it five times on the middle plane. At six anchors it does so once on the bottom plane.

**Anchor placement.** Ten seeded trials per evaluation plane shifted each interior anchor index by up to nine positions. The mean was 1.919 for the guided method and 3.298 for cubic. Adding independent one-pixel standard-deviation noise per coordinate to those placements gave 2.046 and 3.399. These are repeated measurements on the same data. See [all 300 rows](results.csv), including the development slice, reverse-direction maxima and every anchor count.

**Other scrolls.** A separate [nine-crop stress test](SOURCES.md#cross-scroll-stress-test) compares endpoint-only interpolation with two published mesh estimates. The guided method improved the mean on five of nine crops for one reference and six of nine for the other. On one PHerc0500P2 segment it increased mean disagreement from 0.658 to 1.182 pixels. See [all crop results](cross_scroll.csv). The estimates share source geometry, and neither supplies verified anatomical labels.

**Export check.** The default stride kept 178 vertices on the middle plane and 179 on the bottom. After an in-memory JSON round trip, connecting them in numeric ID order gave mean distances of 1.770 and 2.066 pixels. The seven misses remained. The export check also reverses anchor order and rotates each image by 90 degrees. After undoing each transform, the largest coordinate change was below 0.000001 pixel.

**Runtime and checks.** On the test machine, median trace times over 20 warm runs with eight anchors were 27.6 ms on the middle plane and 27.8 ms on the bottom plane, excluding loading and plotting. Tests cover the banded solver against a dense reference, rotation and direction reversal, degenerate input, coordinate mapping and overwrite protection. This small experiment measures interpolation. It does not establish a whole-scroll speedup, a reduction in annotation time or newly readable text.

## License

The [MIT License](LICENSE) covers the original software and its accompanying usage documentation. External datasets and data-derived measurements remain subject to their [source terms and attribution](SOURCES.md#attribution-and-scope-of-use). No scan data or original reference curves are included.
