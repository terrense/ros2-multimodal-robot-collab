# Single-frame RGB localization under occlusion

This CPU experiment compares two settings of the same RUA Core estimator on 480
procedurally generated camera frames. It evaluates planar position and rejection
of ambiguous targets. It makes no claims about grasping or physical rollouts.

## Reproduce from a clean checkout

Use the Core revision containing this directory. Record its commit with
`git rev-parse HEAD`. The runner checks the SHA-256 of
`agent_harness/manipulation/plane_rgb.py` after normalizing CRLF to LF.

From the repository root, create a clean environment with CPython 3.11.15.

```sh
python -m venv .venv
```

Activate the environment with `. .venv/bin/activate` on a POSIX shell or
`.\.venv\Scripts\Activate.ps1` in PowerShell. Install these two dependencies
once. A local wheelhouse also works with pip's `--no-index --find-links` options.

```sh
python -m pip install numpy==1.26.4 opencv-python-headless==4.10.0.84
python -I -B tests/benchmarks/plane_rgb/run.py --cases xy-cases.jsonl
```

The evaluation runs offline. Omit `--cases` for a summary without writing
a file. The case writer requires a fresh filename. A standalone copy accepts
`python -I -B run.py --core PATH_TO_CORE` with the same source fingerprint.

Exit status 0 and `"verified": true` mean the source, images, labels, both
prediction streams, all subgroup counts and paired changes matched
`protocol.json`. Other builds may encode PNGs or round floating point values
differently. Exact verification fails on any such mismatch. Reference results
were obtained on Windows x86-64 with the versions above.

## Protocol

- The generator uses NumPy PCG64 with seed 93057413. It creates 60 examples
  per group in the order specified in `protocol.json`, then shuffles once.
  `scenes.py` defines image sizes, pinhole cameras, target geometry, occlusion
  extents, lighting and additive noise. Groups have equal weight by design.
- Ground truth is the projected XY position in metres of the original object's
  center before occlusion. For the ambiguous pair the label is null.
  The optional JSONL contains the shuffled index, group, `xy_m`, predictions,
  errors in millimetres and success flags under both settings.
- The scorer sends only a PNG, camera intrinsics, camera pose and plane height
  to each fresh worker. Fixed color references and estimator settings are
  supplied separately. The scorer keeps all labels and group identifiers.
  This separation assumes trusted code. All data are publicly reproducible.
- Both settings enable circular arc fitting and use the same occluder color.
  The default setting leaves the full-edge correction uncapped. The second
  passes `full_edge_shift_limit_m=0.004`. No other parameter changes.
- A unique target passes when the Euclidean XY error is at most 5 mm.
  Rejection of a unique target counts as a failure. An ambiguous pair passes
  only on rejection. All 480 examples enter the denominator.
- Input hashes cover the exact sorted-key JSON lines with final LF. Label hashes
  cover compact JSON of ordered group and XY pairs. Prediction hashes cover
  LF-joined worker JSON lines with no final LF. The hashes and comparison
  correspond to the same frozen generated set. This public reproduction uses
  a refactored generator and checks its outputs against those original digests.

## Reference results

| Group | Default | 4 mm cap | Gained | Lost |
| --- | ---: | ---: | ---: | ---: |
| Occluded rectangle | 41 | 34 | 6 | 13 |
| Touching strip | 16 | 56 | 40 | 0 |
| Strip separated by 1 or 2 pixels | 20 | 60 | 40 | 0 |
| Disk with less than half visible | 0 | 0 | 0 | 0 |
| Disk with more than half visible | 60 | 60 | 0 | 0 |
| Ellipse | 59 | 59 | 0 | 0 |
| Unoccluded rectangle | 60 | 60 | 0 | 0 |
| Ambiguous pair | 60 | 60 | 0 | 0 |
| **Total out of 480** | **316** | **389** | **86** | **13** |

The 4 mm cap reduces errors on adjacent strips, at the cost of lower accuracy
on genuinely occluded rectangles. Both configurations fail every example
with less than half a disk visible. These group frequencies and synthetic
camera assumptions limit transfer to other scenes.

## Provenance and license

The generator, protocol and scorer were written for RUA Core. The accompanying
MIT license covers this experiment. All images and labels are calculated from
geometric primitives with NumPy and OpenCV. No external dataset or image
assets are needed. NumPy (BSD-3-Clause) and OpenCV (Apache-2.0) are installed
separately and retain their respective licenses.
