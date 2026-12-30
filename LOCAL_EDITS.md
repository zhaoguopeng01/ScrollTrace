# Repair one gap and leave the others in place

A correction to one stretch can move a neighbouring stretch that you have already checked. The local editor keeps the original fit outside the selected gap. It can also leave a gap out if the sheet disappears into a crack. Each retained run is exported as a separate draft.

## Try a real example

After obtaining the [four tutorial files](SOURCES.md#public-tutorial), run the following command with an interactive Matplotlib backend.

```sh
python3 -B refine.py --demo data --example
```

The middle plane opens at gap 5. The dashed amber line shows the initial fit. The diamond is one extra point taken from the reference at index 176. The cyan line is the local correction. Press **U** to remove that point and try placing your own. The demo does not write files.

![Distances to the fitted paths and displacement of untouched sections after a simulated correction on the middle plane](local_edit.svg)

This is a known failure case. In this gap the number of withheld vertices beyond the tutorial's lower distance threshold fell from seven to zero. A full refit with the same point also removed all seven misses, but it moved vertices in gap 6 by up to 1.494 input pixels. The local edit left those coordinates unchanged.

## Edit your slice

Use the same image, anchor ordering and scale as the initial fit. Start with a new output name and use a separate project for inspection. The [coordinate mapping and VC3D cautions](README.md#trace-a-new-slice) apply here too.

```sh
python3 -B refine.py --image slice.tif --anchors anchors.json --interactive \
  --output sheet_review_01.json --z 700 --origin 3200 1900 --pixel-size 2 2
```

| Control | Effect |
| --- | --- |
| Left or right arrow | Inspect the previous or next original gap. |
| Left click | Pin the adjusted curve to a point on the same sheet. Zoom and pan tools must be inactive. |
| U | Undo the most recent pin and return to that gap. |
| T | Toggle overlays to see the underlying slice. |
| K | Keep this gap. If its overlay was hidden, inspect the restored preview and press K again. |
| X | Omit the gap. No collection spans the break. |
| Enter | After every gap has a decision, check the full export. Look for jumps, intersections and incorrect joins. Press Enter again to accept or an arrow to return. |
| Esc or close | Cancel without writing a draft. |

A gap runs from anchor *g* to anchor *g+1*, numbered from one. Adding a pin keeps the numbering stable. An edit invalidates the previous decision for that gap. The output uses the original ordering, unique point IDs across all collections and null winding values. Source [point ID requirements](https://github.com/ScrollPrize/villa/blob/1ad413dc22b717e515e61c127a7864cf0bd17e91/vc_object_store/src/formats/PointCollectionInput.cpp#L17-L53) apply to the whole file. A new export may assign different numeric IDs to unchanged points. Do not merge by ID.

### Replay decisions without a window

On acceptance the editor prints a JSON object containing the edit list and skipped gaps. Save just the value of `edits` as an array in a local file, for example `[[2, 203.25, 61.5]]` for a point in the second gap of a suitable image. Use the same image, scale and anchors. Pass skipped gap numbers separately. Omit `--skip` to keep all gaps. In this example gap 3 is omitted, so the input needs at least four anchors.

```sh
python3 -B refine.py --image slice.tif --anchors anchors.json --edits edits.json \
  --skip 3 --output sheet_review_02.json --z 700 --origin 3200 1900 --pixel-size 2 2
```

The replay command applies the supplied decisions without an interactive check. Review the resulting geometry before use. Dense anchors, sharp turns or uncertain winding identity may warrant a full retrace.

## What is constrained

Each click projects onto the closest finite segment of the **original** gap. The editor inserts that fractional sample position, sorts the pins, and interpolates the two-component correction between consecutive pins with the cubic weight `u²(3 − 2u)`, where `u` runs from 0 to 1. The endpoint corrections are zero. No image evidence is refit. Ambiguous projections, collapsed intervals, local reversals and out-of-image results are rejected. A smooth displacement can still cross another sheet. Inspect the overview, especially after large moves.

The exporter starts with the original stride-eight sample grid and every anchor and edit. It splits chords wherever the error at a corresponding dense vertex exceeds `--tolerance` (default 0.05 input pixels). Between adjacent dense samples the difference between the two piecewise-linear paths is affine, so its norm is bounded by the larger endpoint norm. This bounds export deviation in input coordinates before mapping to the volume. It provides no bound on error relative to the papyrus. Splitting each gap independently keeps the sampled geometry of every untouched gap unchanged at the same tolerance.

## Reproduce the comparison

```sh
python3 -B -m unittest -v test_trace test_refine
python3 -B compare_edits.py data replay_edits.csv
```

Each row starts from a fresh initial fit. One simulated click uses the reference vertex at the floor of the midpoint of the two anchor **indices**. Neither that vertex nor the endpoints count toward the edited-gap error. We measure the mean distance from the remaining reference vertices in the gap to finite segments in the corresponding path. Each gap trial has equal weight. The full refit inserts the same click among the original anchors and reruns the image-guided solver. Both fits are scored before simplification, with a separate column for the locally edited export.

| Middle and bottom planes | Trials | Initial | Full refit | Local edit | Local export |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eight anchors, all placements | 294 | 1.919 | 1.235 | 1.215 | 1.211 |
| Sixteen anchors, uniform | 30 | 1.175 | **0.405** | 0.437 | 0.432 |
| Combined | 324 | 1.850 | 1.158 | **1.143** | 1.139 |

All values are in detail pixels. The local correction reduced mean gap error relative to the initial fit in 283 of 324 trials and increased it in 41. It beat the full refit in 174 of 324. With sixteen anchors the full refit was better on average. Outside the edited gap the full refit moved at least one original sample by more than 0.5 pixels in 127 trials, up to 3.663 pixels overall. The local editor preserved every other gap exactly, including after simplification. That stability also preserves any earlier errors.

[All 486 rows](edit_results.csv) include 162 on the development plane. The eight-anchor trials reuse the [published placements and source data](SOURCES.md), including noisy initial anchors. The additional click always comes from the clean reference. These are repeated simulations on previously inspected views of a single region. The comparison does not measure a person's accuracy, time saved, winding identity or readability. Interactive event handling was tested with a non-interactive backend. A live VC3D import remains untested.

The [source attribution and data terms](SOURCES.md#attribution-and-scope-of-use) also apply to measurements and the chart here.
