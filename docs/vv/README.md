# Verification & validation (V&V) of IBIF napari

This suite shows, with evidence, that IBIF napari does what it is meant to do. It generates
synthetic microscopy images whose true content is known exactly, runs the plugin's own code
on them (the same functions the panels call), compares the results with the truth using
standard metrics, and writes a report that explains why the tool can be trusted, or where it
cannot.

- **Requirements:** [requirements.md](requirements.md). There are 77, each tied to a feature
  of the tool, with numeric acceptance criteria.
- **Code:** `src/ibif_napari/vv/`, with the command `ibif-napari-vv`.
- **Tests of the suite itself:** `tests/test_vv.py`.
- **Real-data acceptance** of protocols and batches: [protocol-acceptance.md](protocol-acceptance.md)
  (a checklist, `ibif-napari-vv acceptance`, and the sign-off template; signed-off records go in
  [acceptance/](acceptance/)).
- **Automatic runs:** `.github/workflows/vv.yml` runs the suite with real Cellpose on pull
  requests that touch the checked code, and on demand.

## Quick start

```bash
pip install -e ".[vv]"                       # in the IBIF napari environment
ibif-napari-vv all vv                        # generate + run (Cellpose) + report
# open vv/results/report.html
```

Or step by step:

```bash
ibif-napari-vv generate vv/truth             # the synthetic test data (truth)
ibif-napari-vv run vv/truth vv/results       # run the checks (Cellpose, CPU)
ibif-napari-vv run vv/truth vv/results --gpu # ... on the GPU
ibif-napari-vv report vv/results             # report.html + report.md
```

Useful options for `run` and `all`:

| Option | What it does |
|---|---|
| `--quick` (`generate`, `all`) | Smaller scenes. The full suite with Cellpose takes about 35 min on a 4-core CPU (GitHub's runner), much less on a GPU; the quick one is a few times faster. |
| `--backend cellpose` | The default. Uses the plugin's Cellpose segmentation with the panel's defaults. |
| `--backend classic` | The Segmentation section's *Threshold + watershed* tab, with its defaults (`baseline` is the old name). It needs no model weights, so the whole suite runs anywhere in a few minutes; the segmentation requirements then score that tab, and do **not** verify Cellpose. VV-SEG-07 to 09 test the tab on every run, whatever the back-end. |
| `--backend truth` | An oracle that returns the truth. Every segmentation metric must then be perfect: a self-check of the suite. |
| `--model NAME`, `--diameter PX`, `--gpu` | Test another Cellpose model, a fixed diameter, or the GPU. |
| `--only VV-SEG-01 VV-MEAS-03` | Run only some requirements. |
| `--limits limits.json` | Override acceptance limits, e.g. `{"seg3d_f1": 0.9}`. The names are in `LIMITS` in `requirements.py`. |
| `--strict` | Exit with status 1 unless every requirement passed. A requirement that was NOT RUN counts as a failure. |

The checks of the optional tabs need their installs, or they are **NOT RUN**: StarDist
(`pip install -e ".[vv,stardist]"`; VV-SEG-10, VV-SEC-08) and InstanSeg
(`pip install -e ".[vv,instanseg]"`, which keeps PyTorch below 2.16; VV-SEG-14). When Cellpose is
there too, VV-SEG-14 also lists both methods' scores on the same scenes, for information.

VV-SEG-16 (hair cells, Detect + classify tab) downloads the model's weights (420 MB, from the
authors' Dropbox) and ten published images (about 100 MB, from Zenodo, CC BY 4.0) into
`~/.ibif-napari`, once. Without them it is **NOT RUN**; VV-SEG-15 tests the rest of the tab without
either.

VV-SEG-17 (Click to segment) needs `pip install -e ".[vv,clicks]"` and downloads the tab's default model
(156 MB, from Hugging Face) once, into `~/.ibif-napari/click-models`. It clicks as a person would: at the
middle of each true object, then where the outline is most wrong.

On Windows, VV-PROT-02 runs its stand-in Slurm through bash: install Git for Windows (or
MSYS2) and have its `bash` on PATH. WSL's bash is not used.

The first Cellpose run downloads the model weights (about 1 GB for `cpsam`). If they cannot
be downloaded, the segmentation requirements are reported as **NOT RUN** with the reason; the
other requirements still run.

## What is in a results folder

```
results/
  report.html        the report (self-contained: open or share this one file)
  report.md          the same in Markdown (summary table and evidence)
  results.json       every number: criteria, metrics, timings, environment, limits
  tables/*.csv       per-object tables behind each requirement (matching, sizes, intensities…)
  figures/*.png      the figures in the report
  predictions/*.tif  each segmentation that was scored (open it next to the truth in napari)
  files/             the synthetic CZI and LIF files used for the file-reading checks
  workspace/         the workspace saved and reopened by VV-WS-01
```

## The test data (truth)

`ibif-napari-vv generate` writes one folder per scene. Each scene comes from fixed seeds,
so the data are identical on every computer and the truth needs no storage: it can always
be regenerated.

```
truth/<scene>/
  scene.json            all parameters (shape, voxel size, PSF, SNR, seed, …)
  nuclei.tif …          the "acquired" channels (uint16, as from a camera)
  ideal_nuclei.tif …    the same without noise (float)
  nuclei_truth.tif      true nuclei (labels)
  cells_truth.tif       true cells (labels; cell i contains nucleus i)
  truth.csv             per object: shape, analytic size, voxel counts, centroid, the
                        expected intensity statistics of every channel (noisy and noise-free)
```

How a scene is made (`synth.py`):

1. **Objects.** Nuclei are ellipsoids (ellipses in 2D) with random size, elongation and
   orientation, placed without overlap, and measured in µm. Each nucleus sits in a cell body
   about 2× larger. Neighbouring cells share a border, as in a Voronoi tessellation.
2. **Truth labels** are drawn on the pixel grid (anisotropic voxels included).
3. **Phantom channels:** *nuclei* (each nucleus a constant brightness), *cytoplasm* (each
   cell body a constant brightness, dark nucleus) and *membrane* (bright cell borders).
4. **Optics and camera:** a Gaussian PSF in µm (wider in Z), a background offset, and
   Gaussian noise set by the signal-to-noise ratio SNR = mean nuclear signal / noise σ.
   The result is rounded to uint16.
5. **Expected values** in `truth.csv` are computed with plain NumPy (`np.bincount`, sorting),
   independently of the plugin's code (which uses `scipy.ndimage`).

| Scene | Size | Voxel (µm) | Purpose |
|---|---|---|---|
| `nuclei_2d` | 256×256 | 0.5 | 2D nuclei, SNR 12 |
| `nuclei_3d` | 20×112×112 | 1.0×0.5×0.5 | 3D nuclei, anisotropic voxels |
| `cells_2d` | 256×256 | 0.5 | nuclei + cytoplasm + membrane channels |
| `cells_3d` | 20×112×112 | 1.0×0.5×0.5 | 3D cells: secondary objects, measurements, files, workspace |
| `timelapse_3d` | 3 T × 8×48×48 | 1.0×0.5×0.5 | intensities +25% per time point, offset origin |
| `touching_2d` | 256×256 | 0.5 | 50 nuclei packed so that some press into each other (12 contacts) |
| `touching_3d` | 20×112×112 | 1.0×0.5×0.5 | 16 nuclei, 3 contacts, anisotropic voxels |
| `snr_20`, `snr_8`, `snr_4`, `snr_2` | 256×256 | 0.5 | the same nuclei at falling SNR |

## How results are scored

Segmentation uses the standard instance-segmentation metrics (`metrics.py`). Objects are
paired one-to-one by intersection over union (IoU) with the Hungarian algorithm, and a pair
counts as a true positive (TP) at threshold *t* when its IoU ≥ *t*.

- precision = TP / (TP + FP), recall = TP / (TP + FN), **F1** = 2TP / (2TP + FP + FN)
- **AP** = TP / (TP + FP + FN), as used by Cellpose and the Data Science Bowl; **mAP** is its
  mean over IoU 0.50:0.05:0.95
- **mean IoU** and Dice of the matched pairs; **PQ** = SQ × RQ (panoptic quality)
- **splits / merges**: an object covered (≥ 50%) by several objects of the other side
- **count error** = (found − true) / true

Measurements are checked in two ways:

- **Verification:** the tool's numbers equal an independent calculation to round-off
  (relative error ≤ 1e-9).
- **Validation:** they are close to the truth within a stated tolerance. An example: the
  measured mean is within 4 standard errors (σ/√n) of the noise-free mean.

A requirement **passes** when all its criteria pass. **NOT RUN** means a prerequisite was
missing (Cellpose weights, pylibCZIrw…), with the reason. **ERROR** means the check crashed;
the traceback is in the report.

## What the suite found (and was fixed)

The first runs found two real problems. Both are fixed in the same change as the suite
(a third, found later, is listed after them):

1. **Leica LIF time series had no time interval** (VV-IO-02). bioio-lif only reports the
   interval for plate scans, so every ordinary LIF time series opened without seconds on the
   time slider. The reader now takes the interval from the file's T dimension (`_lif.py`).
   A unit test was added in `tests/test_lif.py`.
2. **"Whole cells from these seeds" with a cytoplasm channel could let one cell flood its
   neighbour** (VV-SEC-03), when neighbouring cells were about equally bright and the stain
   left the nucleus dark. Of 9 cells in `cells_3d`, one was swallowed (F1 0.89).
   `_secondary.seeded_cells` now gives the seeds the brightness of the cytoplasm next to
   them and uses a compact watershed on the scaled gradient, like CellProfiler's propagation.
   On 12 freshly seeded scenes that the suite does not use (to avoid tuning to the test
   data), F1 rose from 0.91 to 1.00 and mean IoU from 0.93 to 0.95.
3. **"Whole cells from these seeds" with a membrane channel gave a cell's membrane to its
   neighbour** (VV-SEC-03, found while making the user guide's screenshots; the suite then
   only tested the cytoplasm channel). Inside a cell a membrane stain is as dark as the
   background, so the Otsu foreground kept only the membranes. The watershed was limited to
   that foreground: a seed could not cross the dark inside to reach its own membrane, but
   touching membranes connected it to its neighbours', which it took. On a 34-cell 3D
   tissue scene, 18 cells had their membrane mostly labelled as another cell. Now each dark
   region next to a seed counts as the inside of that cell, and dark regions that touch no
   seed are flooded as the outside. Cells and outside meet on the ridge of the membrane,
   and each cell then keeps the membrane voxel just outside that ridge. VV-SEC-03 now also
   runs the membrane channel with the panel's defaults. On 12 freshly seeded
   `cells_2d`/`cells_3d` scenes, membrane F1 rose from 0.20 to 1.00 and mean IoU from 0.28
   to 0.94. The cytoplasm results did not change. VV-SEC-04 then added checks specific to
   membrane stains: Otsu, Li and Triangle must give the same cells, cells must stop at their
   membrane without a maximum distance, and a cell whose nucleus is missing must stay empty.
   It also reports a sweep of *Threshold ×* as evidence. That sweep shows a limit that is
   not fixed: from about ×1.2 (3D) or ×1.5 (2D) gaps open in the dimmer membranes and one
   cell can take the whole background (61× and 105× its true size). Keep *Threshold ×* near 1
   for membrane stains, or set a maximum distance.

## The Threshold + watershed tab

VV-SEG-07 to VV-SEG-09 cover the classical segmentation tab (`_classic.py`). It runs on the
CPU in well under a second per scene, so these run on every V&V run and in the unit tests,
whatever the segmentation back-end:

- **VV-SEG-07 (verification):** the threshold equals an independent Otsu of the same
  processed image; *Split: none* is exactly SciPy's connected-components labelling; the
  watershed only divides the foreground; a manual threshold with nothing else is exactly
  `image > value`.
- **VV-SEG-08 (validation):** separated nuclei in 2D, at SNR 4, in 3D and in 3D by planes +
  stitching. On the suite's scenes F1 = 1.00 (0.97 by planes) with mean IoU 0.91-0.96.
- **VV-SEG-09 (validation):** touching nuclei. Connected components merge them (F1 0.71 in
  2D, 0.90 in 3D); the distance watershed splits them (F1 0.97 and 1.00).

To avoid tuning to the test data, the defaults were also run on 12 freshly seeded copies of
each scene that the suite does not use. Separated nuclei (2D, 3D, SNR 4): F1 1.00 on every
one. Touching nuclei: watershed F1 mean 0.95 (lowest 0.85) in 2D and 0.98 (lowest 0.90) in 3D,
against 0.78 (lowest 0.63) and 0.75 (lowest 0.54) for connected components. Hence the 0.85
limit: nuclei pressed hard together, with no neck between them, can still merge. The images
are synthetic, with even staining and a dark background; on real tissue, check a few images
by eye, and prefer Cellpose for crowded or irregular cells.

## Sum channels

VV-SEG-11 to VV-SEG-13 cover segmenting the sum of several channels (the Segmentation tabs'
**Sum channels**, `_channels.py`):

- **VV-SEG-11 (verification, needs napari):** the plugin's sum equals an independent 64-bit
  NumPy sum on cells_3d (nuclei + cytoplasm + membrane), on full-scale 8- and 16-bit images
  and on a dask (lazily read) channel; two 16-bit channels at 65535 give 131070 (float32,
  no wrap-round); the summed layer has the first channel's axes, scale and translate, is made
  once and reused; different shapes are refused; one chosen channel is segmented as itself.
- **VV-SEG-12 (validation):** Threshold + watershed on nuclei + cytoplasm of cells_2d and
  cells_3d (the cytoplasm stain is dark over the nucleus) gives whole cells: F1 1.00, mean
  IoU 0.95 (2D) and 0.93 (3D), every nuclear pixel inside a cell. The nuclear channel alone
  gives F1 0 against the cells, as it should. On 12 freshly seeded copies of each scene
  F1 was 0.99 on average (lowest 0.89) in 2D and 1.00 in 3D, with mean IoU at least 0.93
  and 0.87; hence the 0.85 limits.
- **VV-SEG-13 (validation, needs the segmentation back-end):** the chosen back-end
  (Cellpose by default) on the same sum of cells_2d, with no separate nuclear channel. Its
  limits (F1 0.80, mean IoU 0.70, as VV-SEG-04) are a draft until the first Cellpose runs.

## Cellpose 3 built in

VV-CP3-01 to VV-CP3-05 check the copy of Cellpose 3.1.1.3 that runs Cellpose 3's models next to
Cellpose 4 (`docs/cellpose3-port-plan.md`). All but VV-CP3-04 compare it with real Cellpose
3.1.1.3, which needs its own environment, named by `IBIF_VV_CELLPOSE3_PYTHON`:

```
python -m venv cp3
cp3/bin/pip install "cellpose==3.1.1.3"
cp3/bin/pip install -e . --no-deps
IBIF_VV_CELLPOSE3_PYTHON=$PWD/cp3/bin/python ibif-napari-vv all vv-out
```

(On Windows: `cp3\Scripts\python.exe`.) Use the same PyTorch version in both. Without it, or
without the weights from cellpose.org, they are **NOT RUN**. The V&V workflow on GitHub makes
the environment itself. Both sides run the same IBIF napari code
(`vv/cellpose3_reference.py`), so only Cellpose 3's own code differs.

- **VV-CP3-01, 02, 03 (verification):** the same objects, automatic diameter and restored images.
- **VV-CP3-04 (validation):** F1 of the `nuclei` model on noisy nuclei, raw and denoised, over 120 nuclei
  per noise level. On its first run (2026-12-24) it used single scenes of 20 nuclei and failed on one
  (SNR 4: F1 1.000 raw, 0.923 denoised; limit 0.05). Over 120 nuclei denoising lost none, so
  the check now uses those, with the same limit, and still reports the single scenes. What denoising did change
  is the outlines: their mean IoU fell from 0.77 to 0.72 at SNR 4 and from 0.89 to 0.83 at SNR 8. That is
  reported, with no limit, as is the effect on Cellpose 4's default model.
- **VV-CP3-05 (verification):** the time of a 2D run on the CPU: the fastest of 7, median of 11
  rounds, each in a new process, the two taking turns. Until 2026-12-24 the built-in copy was timed once
  inside the V&V process and real Cellpose 3 once in a new one, and it failed twice on a change
  that did not touch Cellpose. The limit is the same.

## Illumination correction, Noise2Void and measured PSFs

These run on every V&V run; neither needs a download. VV-DL-07 needs PyTorch.

- **VV-ILL-01 (validation):** the shading left after correction, on synthetic cells under a known
  field, for sparse cells and for packed ones. Packed cells look partly like shading, so their
  limit is wider (5% against 1%).
- **VV-ILL-02 (verification):** an even image is not changed, the intensity of equal cells
  agrees across the field after correction, and a known decay with depth is found.
- **VV-DL-07 (validation):** Noise2Void against the best Gaussian blur, on images with known
  noise-free truth at two noise levels; also the mean intensity, an image of only noise, and the
  same result in tiles as in one piece. It trains networks, so it takes about 4 minutes on a CPU.

VV-DEC-05 checks a PSF measured from beads the same way: beads at random places under a PSF that
depth has aberrated, averaged and compared with the true PSF, and then used to deconvolve a second
bead image next to the true PSF and the computed one.

VV-DL-03 trains a small deconvolution model twice from one recipe on the CPU and expects identical
weights. That holds for one computer and number of CPU threads: another number, or a GPU, rounds
sums differently. It checks that training is reproducible, not that a model is good: every trained model is
scored next to Richardson–Lucy when it is made.

The scenes are synthetic and the noise is independent from pixel to pixel. Real cameras also have
patterns that Noise2Void keeps, so look at the results on real images as well.

## Adding a requirement

1. Add a `Requirement` to `REQUIREMENTS` in `requirements.py`: a new ID, the feature it
   covers, the method, and criteria that use names in `LIMITS`.
2. Write its check in `checks.py` with `@check("VV-…")`. Call the plugin's own functions,
   record each criterion with `res.check(name, measured, op, limit)`, and add evidence
   sentences, tables and figures.
3. Add a scene to `standard_scenes()` in `synth.py` if it needs new data.
4. Regenerate the document with
   `ibif-napari-vv requirements > docs/vv/requirements.md`. `tests/test_vv.py` checks that
   it is up to date and that every requirement has a check.

## Scope and limitations

- The images are synthetic: uniform staining, ellipsoidal shapes, a Gaussian PSF and
  Gaussian noise. Real samples (texture, irregular and clustered cells, uneven
  illumination) are harder. Treat the segmentation scores as an upper bound, and confirm
  them on a few annotated real images from your own instruments.
- ND2 files cannot be written by open tools, so the ND2 reader is covered by its unit tests,
  not by this suite.
- Interactive steps (painting, the 3D brush, dialogs, remote servers and clusters) are
  covered by the unit tests in `tests/`. This suite calls the same functions the panels
  call.
- Segmentation results depend on the Cellpose version, model and device. The report records
  them; re-run the suite after changing any of them.
