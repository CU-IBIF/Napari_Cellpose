# Plan: Cellpose 3 models inside Cellpose 4's environment (future release)

Status: **roadmap; not started.** Until then, both versions work together through a second
environment: **Segmentation → Cellpose → Environments…** (0.48.3; user guide, 7.1).

## Why

One Python environment holds one Cellpose version. Cellpose 4 cannot run `cyto3`, `nuclei`,
`cyto2`, `cyto` or Cellpose 3 custom models, and given an unknown name it quietly loads
`cpsam_v2` instead (IBIF napari refuses such names since 0.48.1). The second-environment
runner works, but needs a second install, takes a few seconds to start, and holds a second
copy of PyTorch in GPU memory. Running the Cellpose 3 networks in IBIF napari itself removes
all three.

## What is needed

Cellpose 3.1 is BSD-3-Clause, so the code can be vendored with its licence notice into
`src/ibif_napari/_cellpose3/` (estimated 600–800 lines):

1. **Network**: `resnet_torch.CPnet` (the residual U-Net with style vector), which
   Cellpose 4 no longer ships. Loads the existing weight files (`cyto3`, `nucleitorch_0`,
   `cyto2torch_0`, `cytotorch_0`, Cellpose 3 custom models) unchanged.
2. **Size model**: `SizeModel` and the `size_*.npy` files, for automatic diameter.
3. **Running the network**: `core.run_net` / `run_3D` (tiling, augmentation, the 3D
   orthogonal-plane averaging) and the eval glue (channel handling, normalisation,
   rescaling to diameter 30, `anisotropy`, `stitch_threshold`).
4. **Flows to masks**: reuse Cellpose 4's `dynamics` (`compute_masks`), which is unchanged
   in substance; check `flow_threshold`, `cellprob_threshold` and `niter` behave the same.
5. **Integration**: `get_model` routes Cellpose 3 names (`CELLPOSE3_MODELS` and models
   recognised as Cellpose 3 by their weights) to the port; the Model list shows both sets;
   servers and clusters get it the same way. The second-environment runner stays for
   other versions and as a fallback.

## Acceptance (V&V)

- A V&V check segments the V&V images with real Cellpose 3.1 (in a Cellpose 3 environment,
  through the environment runner) and with the port, for `cyto3` and `nuclei`, in 2D and 3D:
  per-object IoU ≥ 0.99 for ≥ 99 % of objects, and identical object counts within 1 %.
- Flows and cell probability match within float tolerance on a fixed tile (unit test with a
  small saved reference, so CI needs no Cellpose 3).
- Automatic diameter matches Cellpose 3's within 1 %.
- Speed within 10 % of Cellpose 3 on GPU and CPU.

## Risks

- Cellpose 4's `dynamics` may drift from Cellpose 3's in later releases: pin the tested
  range, or vendor `dynamics` too if a difference appears in V&V.
- Upstream fixes to Cellpose 3 are not picked up automatically; the port is frozen at 3.1.
