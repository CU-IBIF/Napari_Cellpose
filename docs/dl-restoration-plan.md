# Plan: deep-learning deconvolution and restoration in Processing

Status: **D0 done; D1 done (0.40.0, 2026-12-01)** ; the measured-PSF field in the panel followed in 0.52.0 (`_restoration/beads.py`); **D2 done (0.41.0, 2026-12-07)** (§4, *D2 outcome*); D3 next. Builds on the Processing framework (M4–M7 of
`processing-and-inclusions-plan.md`) and replaces the *Deconvolution (Richardson–Lucy)*
stub that was in `src/ibif_napari/_processing/stubs.py`.

## Decisions (from review, 2026-12-01)

1. **Where**: build it in Napari_Cellpose. Keep the restoration code (PSF, R–L,
   networks, training, model registry) in Qt-free modules with a small public API, so it
   can later be split into a separate package that vtea-python or others can use.
2. **First modalities**: **confocal and spinning-disk confocal**. The first PSF models,
   the first bundled model and the real-data tests target these. Widefield, two-photon
   and light sheet follow.
3. **Paired data**: none exists yet, but the requester **can acquire it**. Supervised
   denoising stays in D5, with an acquisition protocol written in D3 (§2, *Paired data*).
7. **CARE instead of 3D RCAN** (follow-up review, 2026-12-01): denoising uses **CARE
   through CAREamics** (PyTorch, BSD-3), which also gives the self-supervised
   **Noise2Void** and **Noise2Noise**, so denoising no longer waits for paired data.
   3D RCAN is dropped unless CARE falls short in V&V (§6).
4. **Reuse the group's code where the licence allows** (see *Licences* below for what
   was found).
5. **Measurement guard**: **warn**, do not block.
6. **Training**: on the facility GPU server, the cluster, **and locally** when a GPU
   is present.

### Licences of the reference code (checked 2026-12-01)

| Code | Licence | Consequence |
|---|---|---|
| RLN package (`MeatyPlus/RLN-package`) | **MIT** (2022). TensorFlow 1.14 / Keras, single view only, ~1,300 lines (`blocks.py` holds the network: forward projection, division, back projection and the update/merge branches, with channel attention). Last change Dec 2022. | **Port to PyTorch**, keeping the MIT notice and crediting the authors in the code, README and manual. TF 1.14 cannot be installed next to the current PyTorch/Cellpose stack, so running it unchanged is not an option. Their trained weights are TF checkpoints for their microscopes; we train our own. |
| RLN paper code (`MeatyPlus/Richardson-Lucy-Net`) | **No licence file** (all rights reserved). Holds the MATLAB phantom generator and the dual-view code. | Do not copy. Write our own phantom generator in Python from the paper's description. |
| CAREamics (`CAREamics/careamics`) | **BSD-3-Clause**. PyTorch (Lightning), Python ≥ 3.11, torch ≥ 2.6. CARE, Noise2Void (N2V/N2V2), Noise2Noise; reads and writes bioimage.io models. | **Use as a dependency**, in an optional `restoration` extra (the conda environment is already Python 3.11). |
| 3D RCAN (`AiviaCommunity/3D-RCAN`) | **CC BY-NC 4.0** (SVision Technologies). | Not used (Decision 7). If ever needed, re-implement from the paper; do not copy code or weights. |
| Wiener–Butterworth R–L (Guo et al., `eguomin/regDeconProject`) | **NIH research-only end-user licence** (internal research and education, no redistribution). MATLAB. | Not copied. Implemented from the paper in `_restoration/richardson_lucy.py`; their code was read only to confirm the published defaults (α 0.05, n 10, cutoff at 1/FWHM, β the classic back projector's gain there). |

So in practice: **RLN is ported** from the MIT package (with credit), **CARE comes
from CAREamics** as a library, and the Shroff phantom recipe is re-written. The original
TF RLN is run separately once, in an old environment, as a V&V reference (VV-DL-06).

## 1. Background: the Shroff group's approach

Hari Shroff's group (NIBIB, now Janelia) has published a line of work that moves
deconvolution from slow iterative solvers to fast, physics-aware networks. Four papers
matter here:

| Paper | Idea | What it gives us |
|---|---|---|
| Guo et al., *Rapid image deconvolution and multiview fusion for optical microscopy*, Nat Biotechnol 2020 | **Unmatched back projector** (Wiener–Butterworth) for Richardson–Lucy, which converges in 1–2 iterations instead of 20–100. Also **DenseDeconNet (DDN)**, a 3D network trained to reproduce deconvolved output, which is faster still. | A fast classical baseline. A way to make training targets from real data with no ground truth: deconvolve it, then train a network to copy the result. |
| Chen et al., *Three-dimensional residual channel attention networks denoise and sharpen fluorescence microscopy image volumes*, Nat Methods 2021 | **3D RCAN**: supervised restoration from paired volumes (low SNR → high SNR, raw → deconvolved, or raw → expansion microscopy). | Strong denoising when paired acquisitions exist; a heavier model that needs a GPU. |
| Li et al., *Incorporating the image formation process into deep learning improves network performance*, Nat Methods 2022 | **Richardson–Lucy Network (RLN)**: the network mirrors R–L's forward-project / divide / back-project steps, so it has ~16k parameters instead of millions. It can be trained on **synthetic phantoms blurred with a model PSF**, generalises better to unseen structures, and is ~4–6× faster than DDN or RCAN. | The best fit for this tool: small, fast, trainable from the PSF settings the stub already asks for, and it does not need ground truth from the user. |
| Weigert et al., *Content-aware image restoration* (CARE), Nat Methods 2018; Krull et al., *Noise2Void*, CVPR 2019 (not Shroff group) | U-Net trained on low/high SNR pairs (CARE); self-supervised denoising from the noisy images alone (N2V); Noise2Noise from two noisy acquisitions. | The denoising half, through CAREamics. Chen et al. 2021 found 3D RCAN ahead of CARE on their data; CARE is accepted for its licence, maturity and the self-supervised modes, and checked in V&V. |
| Guo et al., *Deep learning-based aberration compensation improves contrast and resolution in fluorescence microscopy* (DeAbe), Nat Commun 2025 | Degrade the sharp shallow planes of a sample with synthetic depth aberrations, train a network to undo them, apply to the deep planes. | Later option for thick tissue where image quality falls with depth. |

The common thread: **build the image formation model (PSF, noise) into either the
network or the training data**, so the network learns deconvolution rather than
learning what the training structures look like. That is what limits hallucination, and
what lets a model be trained from microscope parameters rather than from paired data.

Reference code from the group (PyTorch/TensorFlow): RLN, 3D RCAN, and the
Wiener–Butterworth R–L MATLAB code. Check each repository's licence before reusing code;
re-implementing from the papers is the fallback, as was done for IMART.

## 2. What we would build

Three steps in the Processing library, category *Restoration*, built in this order:

1. **Deconvolution (Richardson–Lucy)**: fills the existing stub. Model PSF
   (**confocal and spinning disk first**: excitation × emission PSF with the pinhole
   size in Airy units, and the spinning disk's pinhole size and spacing; widefield
   Gibson–Lanni and two-photon after) from NA, λ, refractive index and the
   layer's voxel size; classic R–L **or** the Wiener–Butterworth back projector; optional
   TV regularisation; PyTorch on GPU (already a dependency through Cellpose), CPU
   fallback; tiled with overlap for large volumes. This is the baseline every network
   is measured against, and it generates training targets.
2. **Deep-learning deconvolution (RLN)**: runs a trained RLN model. Parameters: model
   (choice from the installed model registry), tile size, overlap, normalisation
   percentiles, GPU on/off. The first bundled model is for **confocal / spinning disk,
   60×/1.4 oil, ~520 nm emission**; a second for a 40×/1.15–1.3 water or silicone
   objective follows if the requester's instruments need it. The step warns, before running, when the image's voxel
   size, NA or wavelength differ from the model card by more than a set tolerance.
3. **Deep-learning denoising (CARE / Noise2Void)**, through CAREamics: **Noise2Void**
   needs only the noisy images themselves (train on the data to be denoised);
   **Noise2Noise** needs two quick noisy acquisitions of the same field; **CARE** needs
   low/high SNR pairs. Same step interface as RLN; models in bioimage.io format with our
   model card fields added. Typical order in a pipeline: denoise, then deconvolve (an
   RLN trained on noisy phantoms may make the denoising step unnecessary; V&V decides).

Plus a **training tool** (`ibif-napari-train-restoration`, CLI and a Processing dialog)
that runs **locally when a GPU is detected** (CUDA or Apple MPS; CPU only for the tiny
test models), on the **facility GPU server**, or as a **Slurm job on the cluster**,
through the same *Run on* choice as segmentation and processing:

- **Synthetic mode (default, RLN)**: generate 3D phantoms (dots, lines, shells, blobs,
  as in Li et al.), blur with the model PSF at the user's voxel size, add Poisson +
  Gaussian noise at the measured camera level, train. No user data needed.
- **Deconvolved-target mode (DDN-style)**: the user's own raw stacks as input, our
  Wiener–Butterworth R–L output as target. Use when synthetic phantoms do not look
  enough like the sample.
- **Self-supervised mode (N2V)**: the user's own noisy stacks, no target.
- **Paired mode (CARE / N2N)**: user-supplied aligned low/high quality pairs (CARE), or
  pairs of noisy repeats (N2N).
  *Paired data* protocol (written in D3, acquired by the requester): the same field
  imaged at low and high quality back to back, by (a) low vs high laser power or
  exposure, or (b) a single scan vs line/frame averaging (8–16×). Fixed samples, the
  first target modalities (confocal and spinning disk), several structure types
  (nuclei, membranes, puncta, filaments); 20–50 volumes per condition; registered with
  the existing Registration step before training.
- **Fine-tune**: start from a synthetic RLN and continue on deconvolved targets.

Each training run writes a **model card** with the weights: architecture, PSF
parameters, voxel size, wavelength, noise model, normalisation, training mode and data,
validation scores, software version. Weights are saved as **safetensors** (no pickled
code), so the server can load a named model without running arbitrary code, keeping
RQ-PROC-08's rule.

## 3. Requirements (draft)

| ID | Requirement |
|---|---|
| RQ-DEC-01 | R–L deconvolution with a computed PSF (widefield Gibson–Lanni, confocal, two-photon) using the layer's voxel size; classic and Wiener–Butterworth back projectors; iterations and TV regularisation set by the user. |
| RQ-DEC-02 | GPU through PyTorch when available, CPU otherwise; same result within float32 round-off. Volumes larger than GPU memory are tiled with overlap and blended with no visible seams. |
| RQ-DEC-03 | A measured PSF (bead stack, TIFF) can be loaded instead of a model PSF; it is centred, background-subtracted and normalised. |
| RQ-DL-01 | RLN and CARE / N2V inference as Processing steps, with model, tiling, normalisation and GPU settings; per channel, every T and position. |
| RQ-DL-02 | A model registry (user folder + facility folder) lists installed models with their model card. The step refuses a model whose card is missing or unreadable, and warns on a voxel size / NA / wavelength mismatch. |
| RQ-DL-03 | Training in synthetic, deconvolved-target, self-supervised (N2V), paired (CARE / N2N) and fine-tune modes, locally, on the server or on the cluster; cancellable, with loss curves and a validation preview. |
| RQ-DL-04 | Output layers record the model name, card hash and settings in `metadata["ibif_processing"]`, and the workspace saves them. |
| RQ-DL-05 | **Measurement guard (warn, not block)**: Measurements and Cytometry default to the raw (or R–L) channel, not the network output. Choosing a network-output layer for intensity measurements shows a warning (once per session, and in the run log) and is allowed; the exported table's data dictionary flags those columns as from a restored image. Network output is meant for segmentation and display. |
| RQ-DL-07 | Restoration code (PSF, R–L, networks, training, registry) has no Qt or napari imports and a documented API, so it can become a separate package later. |
| RQ-DL-06 | Server and cluster accept the steps by key and model **name**; models are installed on the server by the facility, not uploaded with the request. |

## 4. Milestones

| # | Milestone | Deliverables | Exit criteria |
|---|---|---|---|
| **D0** | Plan review | This document with the open questions answered | Decisions recorded |
| **D1** ✅ | PSF + R–L baseline (0.40.0) | `_restoration/psf.py` (scalar Gibson–Lanni-type model; widefield, confocal, spinning disk, two-photon; objectives 60×/1.4 oil, 63×/1.4 oil, 20×/0.75 air; measured-PSF preparation); `_restoration/richardson_lucy.py` (classic + Wiener–Butterworth, TV, NumPy / PyTorch, tiling); `_processing/deconvolution.py` (the step); per-channel emission wavelengths from the file; V&V | RQ-DEC-01, 02 pass; RQ-DEC-03 in the API only; VV-DEC-01…04 pass |
| **D2** | RLN inference | `_restoration/` package: RLN module (PyTorch port of the MIT RLN package), tiled inference, normalisation, model registry and cards; Processing step; one bundled synthetic model for a common objective (e.g. 60×/1.4 oil, 520 nm) | RQ-DL-01, 02, 04; VV-DL-01, 02, 04 |
| **D3** (built in 0.52.0: `_processing/rln_training.py`, `ibif-napari-train-restoration`; the paired-data protocol and VV-DL-06 remain) | Training | Phantom generator (Python port of the published recipe), synthetic and deconvolved-target modes, CLI and dialog; local GPU, server and Slurm; paired-data acquisition protocol | RQ-DL-03 (two modes, three places); VV-DL-03, 06 |
| **D4** | Server, cluster, measurement guard | Server registry of models, `/status` lists them; guard in Measurements/Cytometry | RQ-DL-05, 06; VV-DL-05 |
| **D5** (N2V built in 0.52.0 as our own code, `_restoration/n2v.py`: CAREamics needs zarr 3, which vtea-core did not support then) | Denoising: CAREamics (N2V, N2N, CARE) + fine-tune | `restoration` extra; N2V first (no pairs), then N2N and CARE on the requester's paired data; model import/export in bioimage.io format; fine-tuning RLN | RQ-DL-01/03 complete; VV-DL-07 |
| **D6** | Real-data acceptance | Requester's datasets: widefield and confocal, a thick tissue stack | §5.3 met; sign-off |
| *later* | DeAbe-style depth aberration; multiview fusion | — | Separate plan |

D1 is useful on its own and a prerequisite for the rest (targets, baseline, V&V). D2
can start once the PSF code exists.

**D1 outcome (2026-12-01).**

- *Built*: the Deconvolution step (no longer a stub) with objective presets 60×/1.4 oil,
  63×/1.4 oil and 20×/0.75 air (+ Custom), confocal / spinning disk / widefield /
  two-photon PSFs, the sample's refractive index and depth, per-channel emission
  wavelengths read from ND2 / CZI / LIF files (new `Stack.emission`, sent to the server
  too), classic and Wiener–Butterworth Richardson–Lucy, TV regularisation, a background
  offset, automatic tiling and the GPU through PyTorch when one is found.
- *Findings*: (1) on confocal and spinning-disk PSFs Wiener–Butterworth with 2 iterations
  matches classic R–L at about **5** iterations, a 2.5× saving, not the ~10× reported for
  widefield / light-sheet data; classic R–L (20 iterations) is therefore the default and
  Wiener–Butterworth the "fast" option. (2) An unmatched back projector does not keep
  the total intensity (the update is unchanged by scaling the estimate); the result is
  scaled once at the end so its total equals the image's. Per-bead intensities then stay
  within 2 % (VV-DEC-02). (3) A floor on the denominator (0.1 % of the brightest voxel)
  is needed so faint tails do not blow up.
- *Not yet*: choosing a **measured PSF** in the panel. `psf.measured()` prepares one from
  a bead stack, but the step's settings have no file field yet, and a server run would
  need the PSF sent with the request. Planned as a small follow-up with D2.
- *V&V limits* were changed from the drafts below to what the method can meet and what
  matters (the table in `vv/requirements.py` is authoritative): VV-DEC-01 compares with
  closed forms (no independent PSF package is installed in CI); VV-DEC-02 uses the
  narrowing relative to the raw image (deconvolved point beads are limited by the pixel
  size, so "within 15 % of the noise-free limit" is not meaningful at 20×) and the
  per-bead intensity; VV-DEC-03 counts the classic iterations Wiener–Butterworth saves.

**D2 outcome (2026-12-07).**

- *Built*: `_restoration/rln.py` (the RLN network ported from the MIT RLN-package,
  16,002 parameters), synthetic training data and training (`synthetic.py`,
  `training.py`), model files with cards and a registry (`models.py`; `.npz`, no
  pickle), the recipe of the bundled models (`bundled.py`), and the Processing step
  *Deep-learning deconvolution (RLN)* with resampling to the model's voxel size and
  mismatch warnings. Measurements warns when an image measured was made by the step
  (the first part of RQ-DL-05; Cytometry and the data dictionary follow in D4).
- *Bundled models* (synthetic data only, 520 nm, ~25 min each on 4 CPU cores):
  60×/1.4 oil confocal and spinning disk, 20×/0.75 air confocal and spinning disk —
  four instead of the one planned, to cover D1's objectives.
- *Findings*: (1) the network normalises each layer over its whole input, so a tile
  over empty space had its noise stretched into bright spots; tiled prediction now
  gathers each layer's statistics over the whole volume first (several passes, ~20×
  slower in tiles on CPU) and matches whole-volume prediction. (2) Matching the
  output's total to the input's poured the light of pure noise into the few voxels the
  network left; models now have a fixed gain, measured on synthetic scenes and kept in
  the card. (3) Training needs empty and sparse volumes (40 % of the pool) for noise to
  stay dark. (4) The network does not conserve intensity: the restored light was
  0.7–2.1× the truth per volume (worst: 20× spinning disk), against Richardson–Lucy's
  ±2 %. Network output is for segmentation and display; intensities are measured on
  the raw or R–L image.
- *V&V*: VV-DL-01 quality — SSIM on unseen shapes 0.85–0.97 against 0.44–0.72 for R–L,
  PSNR +1.9 to +6.2 dB; VV-DL-02 — removed objects leave < 1 % of their light, noise
  only and empty tiles peak at ≤ 10 % of R–L's; VV-DL-04 — mismatches named, 0.024
  SSIM lost on 25 %-off voxels when resampled. The restored light (0.7–2.1× the truth,
  worst: 20× spinning disk, one sparse volume) is *reported* in VV-DL-01, not a pass /
  fail criterion, by the requester's decision (2026-12-07): network output is not for
  intensity measurement.

## 5. Verification & validation

### 5.1 New V&V requirements (draft limits)

| ID | Kind | Check | Draft acceptance |
|---|---|---|---|
| VV-DEC-01 | verification | Computed PSF vs the closed forms (Airy pattern, high-NA on-axis integral), textbook FWHMs, closed-pinhole confocal = excitation × emission | ≤ 0.2 % of the peak; FWHM within 10 %; ≤ 3 % (**built**) |
| VV-DEC-02 | validation | Bead lattices, 60×/1.4 oil and 20×/0.75 air, confocal and spinning disk, SNR 10 and 30, R–L defaults | Lateral FWHM ≤ 0.70 and axial ≤ 0.85 of raw; median bead intensity within 3 %; intensity spread not larger (**built**; measured 0.44–0.63, 0.45–0.80, 1.9 %) |
| VV-DEC-03 | verification | Classic R–L iterations needed to match Wiener–Butterworth's 2 (60×, SNR 30) | ≥ 4 (**built**; measured 5 confocal, 6 spinning disk) |
| VV-DEC-04 | verification | Tiled vs untiled; PyTorch vs NumPy | R–L ≤ 1e-4, Wiener–Butterworth ≤ 1e-3 of the range; PyTorch ≤ 1e-4 (**built**; measured 6e-7, 1e-4, 5e-7) |
| VV-DL-01 | validation | RLN on held-out synthetic phantoms (structure types not in training) | SSIM and PSNR ≥ the R–L baseline; reported per structure type |
| VV-DL-02 | validation | **Hallucination check**: an empty (noise-only) volume, and a phantom with one structure removed | No structure appears above 3σ of the noise; residual in the removed region ≤ the R–L result's |
| VV-DL-03 | verification | Training is reproducible: same seed, same data → same weights on CPU | Bit-identical on CPU; validation loss within 2 % on GPU |
| VV-DL-04 | validation | Mismatch: model trained at one NA / voxel size, applied to another | The step warns; the degradation is measured and reported in the model card |
| VV-DL-07 | validation | Denoising: N2V and CARE on synthetic confocal noise (Poisson + Gaussian) at SNR 2, 4, 8, and on the requester's paired data | PSNR gain ≥ 6 dB at SNR 4 (synthetic); no structure in noise-only volumes (as VV-DL-02); reported against R–L alone |
| VV-DL-06 | verification | Our PyTorch RLN vs the authors' TensorFlow RLN package, same phantoms, PSF and training schedule (TF run once in a separate old environment) | SSIM ≥ 0.95 between outputs on held-out phantoms |
| VV-DL-05 | validation | Downstream: Cellpose on raw, R–L and RLN output of synthetic dense nuclei / spots | Segmentation F1 with RLN ≥ raw; reported against R–L |

### 5.2 Tests

Unit tests on small arrays (PSF symmetry and normalisation, R–L on a delta, tiling
blend weights, model-card validation, registry), widget tests (step settings, mismatch
warning, measurement guard), server tests (model by name, unknown model refused).
Network tests use a 2-layer RLN on 32³ volumes on CPU so CI stays fast.

### 5.3 Real-data acceptance

Confocal and spinning-disk data first. Bead stacks for FWHM before and after; a fixed sample imaged at low and high
exposure (paired) to score RLN and RCAN against the high-exposure image; Cellpose F1
on hand-annotated planes with and without restoration; a reviewer's side-by-side check
for artefacts (ringing, invented puncta, edge seams).

## 6. Risks

- **Hallucination and loss of quantitation.** The main scientific risk. Mitigated by
  RLN's physics-informed design, the V&V-DL-02 check, the measurement guard (RQ-DL-05)
  and recording the model with every output.
- **PSF mismatch** (spherical aberration with depth, refractive index mismatch). Use
  measured PSFs where possible; the DeAbe approach is the later answer for thick tissue.
- **GPU memory** for 3D volumes: tiling is required from D1.
- **Licences**: settled (Decisions, *Licences*). Keep the RLN package's MIT notice in
  the ported files.
- **CARE vs RCAN quality**: Chen et al. reported RCAN ahead of CARE. If CARE misses
  VV-DL-07 on the requester's data, revisit RCAN (re-implemented) as a later item.
- **Dependency weight**: CAREamics brings Lightning and bioimage.io; it goes in an
  optional extra so the base install does not grow.
- **Spinning-disk PSF**: pinhole crosstalk makes it wider than a point-scanning
  confocal's; check the model against measured bead PSFs early in D1.
- **Model sprawl**: one model per objective × wavelength × modality. The facility
  registry and model cards keep this manageable.

## 7. Open questions

All six review questions are answered (Decisions, top of this file). Still open:

1. Which objectives are on the confocal and spinning disk(s) to be supported first?
   This fixes the PSF parameters of the bundled models.

## References

- Guo M, Li Y, Su Y, et al. *Rapid image deconvolution and multiview fusion for
  optical microscopy.* Nat Biotechnol 2020; 38:1337–1346.
- Weigert M, Schmidt U, Boothe T, et al. *Content-aware image restoration: pushing the
  limits of fluorescence microscopy.* Nat Methods 2018; 15:1090–1097.
- Krull A, Buchholz T-O, Jug F. *Noise2Void – learning denoising from single noisy
  images.* CVPR 2019.
- Lehtinen J, Munkberg J, Hasselgren J, et al. *Noise2Noise: learning image restoration
  without clean data.* ICML 2018.
- Code: RLN package (MIT), github.com/MeatyPlus/RLN-package; CAREamics (BSD-3),
  github.com/CAREamics/careamics.
- Chen J, Sasaki H, Lai H, et al. *Three-dimensional residual channel attention
  networks denoise and sharpen fluorescence microscopy image volumes.* Nat Methods
  2021; 18:678–687.
- Li Y, Su Y, Guo M, et al. *Incorporating the image formation process into deep
  learning improves network performance.* Nat Methods 2022; 19:1427–1437.
- Guo M, Wu Y, Hobson CM, et al. *Deep learning-based aberration compensation
  improves contrast and resolution in fluorescence microscopy.* Nat Commun 2025.
- Richardson WH. *Bayesian-based iterative method of image restoration.* JOSA 1972;
  Lucy LB. *An iterative technique for the rectification of observed distributions.*
  AJ 1974.
- Gibson SF, Lanni F. *Experimental test of an analytical model of aberration in an
  oil-immersion objective lens used in three-dimensional light microscopy.* JOSA A 1991.
