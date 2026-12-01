# Plan: deep-learning deconvolution and restoration in Processing

Status: **draft for review**. Builds on the Processing framework (M4–M7 of
`processing-and-inclusions-plan.md`) and replaces the *Deconvolution (Richardson–Lucy)*
stub in `src/ibif_napari/_processing/stubs.py`.

## 1. Background: the Shroff group's approach

Hari Shroff's group (NIBIB, now Janelia) has published a line of work that moves
deconvolution from slow iterative solvers to fast, physics-aware networks. Four papers
matter here:

| Paper | Idea | What it gives us |
|---|---|---|
| Guo et al., *Rapid image deconvolution and multiview fusion for optical microscopy*, Nat Biotechnol 2020 | **Unmatched back projector** (Wiener–Butterworth) for Richardson–Lucy, which converges in 1–2 iterations instead of 20–100. Also **DenseDeconNet (DDN)**, a 3D network trained to reproduce deconvolved output, which is faster still. | A fast classical baseline. A way to make training targets from real data with no ground truth: deconvolve it, then train a network to copy the result. |
| Chen et al., *Three-dimensional residual channel attention networks denoise and sharpen fluorescence microscopy image volumes*, Nat Methods 2021 | **3D RCAN**: supervised restoration from paired volumes (low SNR → high SNR, raw → deconvolved, or raw → expansion microscopy). | Strong denoising when paired acquisitions exist; a heavier model that needs a GPU. |
| Li et al., *Incorporating the image formation process into deep learning improves network performance*, Nat Methods 2022 | **Richardson–Lucy Network (RLN)**: the network mirrors R–L's forward-project / divide / back-project steps, so it has ~16k parameters instead of millions. It can be trained on **synthetic phantoms blurred with a model PSF**, generalises better to unseen structures, and is ~4–6× faster than DDN or RCAN. | The best fit for this tool: small, fast, trainable from the PSF settings the stub already asks for, and it does not need ground truth from the user. |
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
   (widefield Gibson–Lanni / confocal / two-photon) from NA, λ, refractive index and the
   layer's voxel size; classic R–L **or** the Wiener–Butterworth back projector; optional
   TV regularisation; PyTorch on GPU (already a dependency through Cellpose), CPU
   fallback; tiled with overlap for large volumes. This is the baseline every network
   is measured against, and it generates training targets.
2. **Deep-learning deconvolution (RLN)**: runs a trained RLN model. Parameters: model
   (choice from the installed model registry), tile size, overlap, normalisation
   percentiles, GPU on/off. The step warns, before running, when the image's voxel
   size, NA or wavelength differ from the model card by more than a set tolerance.
3. **Deep-learning denoising (3D RCAN)**: for groups that can acquire paired low/high
   SNR data. Same interface as RLN; different architecture.

Plus a **training tool** (`ibif-napari-train-restoration`, CLI and a Processing dialog)
that runs locally, on the facility server or as a Slurm job:

- **Synthetic mode (default, RLN)**: generate 3D phantoms (dots, lines, shells, blobs,
  as in Li et al.), blur with the model PSF at the user's voxel size, add Poisson +
  Gaussian noise at the measured camera level, train. No user data needed.
- **Deconvolved-target mode (DDN-style)**: the user's own raw stacks as input, our
  Wiener–Butterworth R–L output as target. Use when synthetic phantoms do not look
  enough like the sample.
- **Paired mode (RCAN)**: user-supplied aligned low/high quality pairs.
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
| RQ-DL-01 | RLN and 3D RCAN inference as Processing steps, with model, tiling, normalisation and GPU settings; per channel, every T and position. |
| RQ-DL-02 | A model registry (user folder + facility folder) lists installed models with their model card. The step refuses a model whose card is missing or unreadable, and warns on a voxel size / NA / wavelength mismatch. |
| RQ-DL-03 | Training in synthetic, deconvolved-target, paired and fine-tune modes, locally, on the server or on the cluster; cancellable, with loss curves and a validation preview. |
| RQ-DL-04 | Output layers record the model name, card hash and settings in `metadata["ibif_processing"]`, and the workspace saves them. |
| RQ-DL-05 | **Measurement guard**: Measurements and Cytometry default to the raw (or R–L) channel, not the network output, and say so. Network output is for segmentation and display; intensities from it are flagged as not quantitative. |
| RQ-DL-06 | Server and cluster accept the steps by key and model **name**; models are installed on the server by the facility, not uploaded with the request. |

## 4. Milestones

| # | Milestone | Deliverables | Exit criteria |
|---|---|---|---|
| **D0** | Plan review | This document with the open questions answered | Decisions recorded |
| **D1** | PSF + R–L baseline | `_processing/psf.py` (Gibson–Lanni, confocal, 2P; measured PSF loader); `deconvolution.py` (classic + Wiener–Butterworth, TV, torch GPU/CPU, tiling); stub promoted to available; V&V | RQ-DEC-01…03; VV-DEC-01…04 |
| **D2** | RLN inference | `_restoration/` package: RLN module (PyTorch), tiled inference, normalisation, model registry and cards; Processing step; one bundled synthetic model for a common objective (e.g. 60×/1.4 oil, 520 nm) | RQ-DL-01, 02, 04; VV-DL-01, 02, 04 |
| **D3** | Training | Phantom generator, synthetic and deconvolved-target modes, CLI and dialog, Slurm job template | RQ-DL-03 (two modes); VV-DL-03 |
| **D4** | Server, cluster, measurement guard | Server registry of models, `/status` lists them; guard in Measurements/Cytometry | RQ-DL-05, 06; VV-DL-05 |
| **D5** | 3D RCAN + paired / fine-tune modes | RCAN module, paired training, fine-tuning | RQ-DL-01/03 complete |
| **D6** | Real-data acceptance | Requester's datasets: widefield and confocal, a thick tissue stack | §5.3 met; sign-off |
| *later* | DeAbe-style depth aberration; multiview fusion | — | Separate plan |

D1 is useful on its own and a prerequisite for the rest (targets, baseline, V&V). D2
can start once the PSF code exists.

## 5. Verification & validation

### 5.1 New V&V requirements (draft limits)

| ID | Kind | Check | Draft acceptance |
|---|---|---|---|
| VV-DEC-01 | verification | Computed PSF vs an independent implementation (e.g. `psfmodels` / PSFGenerator) for the same parameters | Normalised RMS difference ≤ 1 % |
| VV-DEC-02 | validation | Sub-resolution beads blurred with a known PSF + noise at SNR 10 and 30, then deconvolved | Lateral and axial FWHM within 15 % of the noise-free R–L limit; flux per bead preserved within 5 % |
| VV-DEC-03 | verification | Wiener–Butterworth (2 iterations) vs classic R–L (converged) on the same phantom | SSIM ≥ 0.95 between them; ≥ 10× fewer iterations |
| VV-DEC-04 | verification | Tiled vs untiled; GPU vs CPU | Max difference ≤ 1e-4 of the dynamic range |
| VV-DL-01 | validation | RLN on held-out synthetic phantoms (structure types not in training) | SSIM and PSNR ≥ the R–L baseline; reported per structure type |
| VV-DL-02 | validation | **Hallucination check**: an empty (noise-only) volume, and a phantom with one structure removed | No structure appears above 3σ of the noise; residual in the removed region ≤ the R–L result's |
| VV-DL-03 | verification | Training is reproducible: same seed, same data → same weights on CPU | Bit-identical on CPU; validation loss within 2 % on GPU |
| VV-DL-04 | validation | Mismatch: model trained at one NA / voxel size, applied to another | The step warns; the degradation is measured and reported in the model card |
| VV-DL-05 | validation | Downstream: Cellpose on raw, R–L and RLN output of synthetic dense nuclei / spots | Segmentation F1 with RLN ≥ raw; reported against R–L |

### 5.2 Tests

Unit tests on small arrays (PSF symmetry and normalisation, R–L on a delta, tiling
blend weights, model-card validation, registry), widget tests (step settings, mismatch
warning, measurement guard), server tests (model by name, unknown model refused).
Network tests use a 2-layer RLN on 32³ volumes on CPU so CI stays fast.

### 5.3 Real-data acceptance

Bead stacks for FWHM before and after; a fixed sample imaged at low and high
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
- **Licences** of the reference implementations: check before reuse.
- **Model sprawl**: one model per objective × wavelength × modality. The facility
  registry and model cards keep this manageable.

## 7. Open questions for review

1. **Which repository first?** The stub and the Processing framework are here
   (Napari_Cellpose). Should vtea-core (`vtea_core.imageprocessing`) get the same
   functions, by depending on a small shared package, or by a separate port later?
2. **Which microscopes and modalities first** (widefield, spinning disk, point-scanning
   confocal, two-photon, light sheet)? This sets the PSF models and the first bundled
   model.
3. **Is paired data available** (low/high exposure, or before/after expansion)? If not,
   RCAN (D5) moves to later.
4. **Reuse or re-implement** the group's RLN / RCAN code, depending on their licences?
5. **Measurement guard**: block measuring network output, or warn only?
6. **Where training runs**: facility GPU server, cluster, or both.

## References

- Guo M, Li Y, Su Y, et al. *Rapid image deconvolution and multiview fusion for
  optical microscopy.* Nat Biotechnol 2020; 38:1337–1346.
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
