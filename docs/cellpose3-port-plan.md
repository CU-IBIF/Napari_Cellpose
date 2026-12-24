# Plan: Cellpose 3 models inside Cellpose 4's environment

Status: **phases 0 (spike), 1 (the copy, PR 72), 2 (routing, PR 73) and 3 (restoration, PR 74) done; phases 4 (V&V)
and 5 (documentation) in review**, on the development branch `dev/cellpose3`; `main` is unchanged until the
work is complete. How to use it: user guide, 7.1 (models) and 6.1 (restoration).

## Why

One Python environment holds one Cellpose version. Cellpose 4 cannot run `cyto3`, `nuclei`,
`cyto2`, `cyto` or Cellpose 3 custom models, and given an unknown name it quietly loads
`cpsam_v2` instead (IBIF napari refuses such names since 0.48.1). The second-environment
runner works, but needs a second install, takes a few seconds to start, and holds a second
copy of PyTorch in GPU memory. Running the Cellpose 3 networks in IBIF napari itself removes
all three, and brings Cellpose 3's image restoration models (denoise, deblur, upsample)
to environments with Cellpose 4.

## Approach (decided 2026-12-24)

Copy Cellpose 3.1.1.3's inference code (BSD-3-Clause) **unchanged** into
`src/ibif_napari/_cellpose3/` and choose Cellpose 3 or 4 per model, not per environment.
An earlier version of this plan rewrote the network and runner (600–800 lines) and reused
Cellpose 4's `dynamics` and `transforms`. A comparison of the 3.1.1.3 and 4.3 sources showed
Cellpose 4 rewrote both: flow following (`steps_interp`; no `interp`, no numba CPU path),
mask seeding (`get_masks_torch`), `normalize_img`, `convert_image`, and dropped
`transforms.reshape`. On the same flows, Cellpose 3's and 4's flows-to-masks gave 7 and 355
objects. Copying Cellpose 3 whole makes "same masks as real Cellpose 3" exact instead of
something to chase. What was copied and every edit: `src/ibif_napari/_cellpose3/VENDORED.md`.

Spike (2026-12-24): the copy runs next to Cellpose 4.3, PyTorch 2.16 and NumPy 2.4 in one
Python 3.11 environment; with the same networks, its 2D, stitched and true 3D masks and its
restoration output are identical to real Cellpose 3.1.1.3.

## Phases

| Phase | Work | Done when |
| --- | --- | --- |
| 0. Spike | Import the copy next to Cellpose 4.3 and compare with real Cellpose 3 | Done 2026-12-24 |
| 1. Package (done, PR 72) | The copy with LICENSE and VENDORED.md; `cellpose>=3.0,<5`; `tests/test_cellpose3_port.py` against a reference made with real Cellpose 3.1.1.3 (`tests/make_cellpose3_reference.py`); CI job `cellpose3-copy` | Masks identical, flows within 1e-5, on CI |
| 2. Routing (done, PR 73) | `_cellpose.engine(name)`: Cellpose 3 for `CELLPOSE3_MODELS` and model files without Cellpose 4's `W2` key, else Cellpose 4; `get_model`, `segment`, `builtin_models`, `check_model`, Model list labels | Both model sets in one list; existing tests pass |
| 3. Restoration step (done, PR 74) | "Cellpose 3 restoration" Processing step (`_processing/cp3_restoration.py`: denoise / deblur / upsample / one-click; trained on cyto3, nuclei or cyto2; diameter; result scaled back to each plane's 1st–99th percentile range unless asked not to), per plane, new `[processed]` layer, the RQ-DL-05 "restored by a neural network" warning, weights via `ensure_restoration_weights()` and `ibif-napari --download-models --restoration` | Runs from Processing and from a protocol |
| 4. V&V (PR 75) | VV-CP3-01 to 05 (`docs/vv/requirements.md`): the built-in Cellpose 3 against real Cellpose 3.1.1.3 in its own environment, with the same IBIF napari code on both sides (`vv/cellpose3_reference.py`): segmentation (`cyto3`, `nuclei`, a model file; 2D, stitch, 3D), automatic diameter, the 8 restoration models, speed; and the effect of denoising on `nuclei` and Cellpose 4's default model | IoU ≥ 0.99 for ≥ 99 % of objects, counts within 1 %, diameter within 1 %, restored images within 1e-4, speed within 10 % |
| 5. Docs and release | User guide (3, 6.1, 7.1, 14 to 16), README, server and cluster guides; the methods text names Cellpose 3 and cites it | The documentation matches the app; no text says Cellpose 3's models need a second environment |

## Risks

- A future PyTorch or NumPy breaks the frozen code: the phase 1 tests catch it in CI; the
  smallest fix goes into VENDORED.md.
- MKL-DNN on CPU is kept as in Cellpose 3; PyTorch already warns that `torch.utils.mkldnn`
  uses deprecated APIs. If a release removes them, turn it off (one edit in VENDORED.md).
- Restored images are in normalised units (1st–99th percentile → 0–1): never measured;
  the raw layer is kept.
- Weights stay CC-BY-NC and are downloaded from cellpose.org, never bundled.
