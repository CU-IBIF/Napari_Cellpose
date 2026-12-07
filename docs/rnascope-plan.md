# Plan: RNA in situ dots (RNAscope and similar)

IBIF napari finds cells and measures their protein stains well. It cannot yet count
**single RNA molecules seen as dots**, as in RNAscope (ACD/Bio-Techne), BaseScope,
HCR-FISH or smFISH. These assays mark each transcript as a diffraction-limited dot, and the
result a biologist wants is **transcripts per cell**. Sometimes it is also an ACD
semi-quantitative score, an H-score, or co-expression of several probes.

The closest current tool is **Secondary objects → Structures inside each object → Spots**
(inclusions, 0.33–0.34). It counts *objects*. RNA dots need more:
- sub-pixel localization;
- an estimate of how many molecules are in a dense cluster;
- the negative and positive control probes;
- scoring rules;
- brightfield (chromogenic) slides.

This plan adds an **RNA dots** tab to Secondary objects, with headless functions that the
facility server, the cluster and metaatlas pipelines can call.

**Status:** a plan, with the requester's first answers recorded (§0, 2026-11-29). Draft
limits are marked *draft*; as in the earlier plans, the final values are set from the first
V&V runs.

## 0. Questions for the requester, and answers

| # | Question | Answer (2026-11-29) | What it changes |
|---|---|---|---|
| Q1 | Which assays? | **Low-plex and high-plex with washing**: RNAscope Multiplex Fluorescent v2 (up to 4 probes at once) and HiPlex (probes in rounds, the fluorophores cleaved and washed off between rounds) | Fluorescent dots are the scope. HiPlex rounds become a required milestone (R4), with carry-over checks (RQ-RNA-20). Brightfield (chromogenic) moves to an optional, later milestone (R7) |
| Q2 | Microscopes; 2D or 3D? | **Widefield and confocal, 3D** | 3D is in R1, not later. The dot model has widefield and confocal PSFs (§2B), with anisotropic voxels throughout. Deconvolution (the Processing section's stub) becomes useful for widefield stacks, but is not required |
| Q3 | Tissues, probes and control probes | Open | The probe names and the control probes (*dapB*, *PPIB* / *POLR2A* / *UBC*) are configurable until known |
| Q4 | Slides already scored? | **Not yet** | Real-data acceptance builds its own reference (§5.4): manual counts by two annotators on a sample of cells, plus agreement with independent detectors (Big-FISH, RS-FISH) |
| Q5 | Per-cell counts only, or positions inside the cell? | Open | Nuclear / cytoplasmic counts stay in R3 |

## 1. User needs → requirements

| UN | User need | Requirements |
|---|---|---|
| UN-1 | Count each probe's transcripts in every cell. | **RQ-RNA-01** An **RNA dots** tab in Secondary objects shall take one or more probe channels (each named with its gene), the cells to count in (any objects layer: nuclei, cells, cytoplasm), and give per cell and per probe the number of transcripts. **RQ-RNA-02** It shall work on 2D images and on 3D stacks with anisotropic voxels (spacing in µm). |
| UN-2 | Find the dots reliably, including dim ones, without hand-tuning each image. | **RQ-RNA-03** Dots shall be found by a spot filter matched to the dot size: a Laplacian-of-Gaussian or difference-of-Gaussians filter at the PSF's σ, from the objective (NA, emission wavelength, pixel size) or a measured dot size. A local-maximum search then follows, in 2D and 3D. **RQ-RNA-04** The threshold shall be automatic by default: the elbow of the *dot count against threshold* curve, as in Big-FISH. The tab shall show that curve, and the user may move the threshold on it. **RQ-RNA-05** Each dot shall be localized to sub-pixel precision (a Gaussian fit, or the radial symmetry centre) and reported with its intensity, local background, fit width and quality. |
| UN-3 | Dense clusters (many transcripts in one blob) must not count as one. | **RQ-RNA-06** Clusters shall be decomposed: an isolated dot's typical integrated intensity is learnt from the image itself (the median of well-fitted isolated dots), and each cluster counts as its integrated intensity divided by that, rounded. This is Big-FISH's dense-region decomposition and the principle of ACD's own cluster estimate. Optionally, the cluster is filled with that many Gaussians for display. **RQ-RNA-07** Each cell's counts shall be split into *dots* (single molecules) and *in clusters*, with the cluster fraction. |
| UN-4 | Each transcript in the right cell. | **RQ-RNA-08** Dots shall be assigned by position: to the cell (or nucleus, or cytoplasm) whose label holds the dot's localized centre. A dot within an *expansion distance* of a cell, but outside every cell, may be assigned to the nearest one (as in the Expand method), or counted as *unassigned*. Unassigned dots shall be reported, never silently dropped. **RQ-RNA-09** With nuclei and cells both given, each cell's counts shall also be reported as *nuclear* and *cytoplasmic*. |
| UN-5 | Scores and summaries as pathologists and ACD report them. | **RQ-RNA-10** Per cell, the ACD bin from the dots per cell. Bins 0–4 follow ACD's scoring guideline (0: under 1 dot per 10 cells; 1: 1–3; 2: 4–9; 3: 10–15 with under 10 % in clusters; 4: over 15 or over 10 % in clusters). The bin edges shall be editable, since ACD adapts them per target. **RQ-RNA-11** Per image or region, the **H-score**, Σ bin × % cells in bin (0–400), the percentage of positive cells, and the mean and median transcripts per cell, with the number of cells. |
| UN-6 | Know whether the assay worked. | **RQ-RNA-12** A **controls** panel shall show, for a negative control (*dapB*, as a channel or a separate image), its dots per cell, and for a positive control (*PPIB* / *POLR2A* / *UBC*), its dots per cell and the fraction of cells scoring ≥ 2. It shall flag failures against editable limits (default: *dapB* score < 1, *PPIB* score ≥ 2 in most cells). **RQ-RNA-13** The negative control may set the threshold: the lowest threshold at which the negative control gives under *x* dots per cell (default 0.1). |
| UN-7 | Brightfield (chromogenic) slides. | **RQ-RNA-14** For RNAscope 2.5 HD Brown (DAB) and Red (Fast Red), colour deconvolution (Ruifrok & Johnston), with editable stain vectors and stain vectors measured from a region, shall give a hematoxylin channel and a chromogen channel. Nuclei are segmented on the hematoxylin channel (Cellpose or Threshold + watershed); dots are found on the chromogen channel by the same detector, inverted (optical density). |
| UN-8 | Several probes, and co-expression. | **RQ-RNA-15** With several probes, per cell: counts per probe, double-positive calls (count ≥ cut-off per probe), and the fraction of co-expressing cells. Optionally, dot co-localization between channels within a distance, with a chromatic-shift correction measured on multicolour beads or a reference image. |
| UN-9 | Use the counts as any other measurement. | **RQ-RNA-16** The counts shall become measurement columns of the cells: `<gene> dots`, `<gene> dots in clusters`, `<gene> transcripts`, `<gene> transcripts per µm²` (or µm³), `<gene> ACD bin`, and nuclear / cytoplasmic counts. They are then gated, clustered and made into phenotypes in Cytometry like any column (e.g. *HAVCR1 transcripts > 5*). **RQ-RNA-17** The dots shall be a Points layer (one point per dot, or per transcript in decomposed clusters), with properties gene, intensity, cell, cluster size and quality, coloured by gene. Clicking a cell row in Measurements shall highlight its dots. |
| UN-10 | Run large batches somewhere else, and in metaatlas pipelines. | **RQ-RNA-18** The detection, decomposition and assignment shall be headless functions (`ibif_napari.rna`) with explicit parameters, saved in the workspace and exported as JSON. They shall run on this computer, the facility server or a cluster (the RQ-PROC-08 pattern), and as a step of a metaatlas `ibif-napari` pipeline (its object table gains the count columns). |
| UN-11 | HiPlex: many probes in rounds, with washing between them. | **RQ-RNA-19** The images of successive rounds, which share a nuclear channel (DAPI each round), shall be registered to round 1 on that channel, rigid and then affine or non-rigid, in 3D (the Processing section's registration). Tissue may shift or swell between washes. Each round's probes are counted in the round-1 cells. **RQ-RNA-20** After each cleave-and-wash, a **carry-over check**: the previous round's dots shall be looked for in the next round's image, at their registered positions, in the same channels. The fraction still visible is reported per round and channel, with a warning above a limit (draft 5 %), so that leftover signal is not counted as the next probe. **RQ-RNA-21** Round metadata (round, channel, probe, fluorophore) shall be entered once as a table, or imported from a CSV, and saved with the workspace. |

### Non-functional requirements

| ID | Requirement |
|---|---|
| NF-RNA-01 | A 2048 × 2048 field with 4 probes and about 1,000 cells shall be analysed in under 30 s on a 4-core CPU; a 30-plane stack in under 3 min (draft). |
| NF-RNA-02 | Whole-slide brightfield images shall be processed tile by tile, with overlaps, so memory does not grow with the slide. |
| NF-RNA-03 | No new required dependency. Big-FISH (BSD-3) or Spotiflow (BSD-3, PyTorch) are optional back-ends (§2B). |

## 2. Design

### 2A. Where it goes

- **`ibif_napari/rna/`** (new package, headless):

  | Module | What it holds |
  |---|---|
  | `psf.py` | dot size from the optics, or measured from the image |
  | `detect.py` | LoG / DoG filter, local maxima, the automatic threshold (elbow), sub-pixel fit |
  | `clusters.py` | the reference dot, decomposition |
  | `assign.py` | dots to labels: centre in label, expansion, compartments |
  | `score.py` | ACD bins, H-score, controls |
  | `brightfield.py` | colour deconvolution |
  | `coloc.py` | co-localization between channels, chromatic shift |

  Each function takes arrays and `spacing`, and returns tables (pandas) and arrays.
- **`_rna_widget.py`:** the **RNA dots** tab. It sits as a tab next to *Make* in Secondary
  objects, because it needs the cells made there.
- **`_measure.py`:** the count columns are joined to the cells' Measurements table (RQ-RNA-16).
  Cytometry picks them up with no change, because they are ordinary columns.
- **Server and cluster:** a `"rna_dots"` operation in the server's registry (parameters only,
  no code, as for processing pipelines). The facility server and cluster paths reuse
  `_remote.py`.
- **`spots` in Secondary objects** stays as it is: inclusions of any kind. The RNA tab is for
  dots that each mean one molecule.

### 2B. Finding the dots

1. **The dot model.** Widefield and confocal (Q2) differ:
   - **The PSF:** σ in XY and Z comes from Gaussian approximations of the widefield and
     confocal PSFs (Zhang, Zerubia & Olivo-Marin 2007), from the objective (NA), the
     emission wavelength, the immersion's refractive index and, for confocal, the pinhole.
   - **Widefield axial extent:** the axial PSF of widefield is long, with out-of-focus light,
     so a dot spans many Z planes and sits on a hazy background.
   - **Measuring σ:** with the optics unknown, σ is measured from the brightest isolated
     dots, in XY and Z.

   σ is shown in µm and in pixels, per axis.
2. **The filter.** A LoG at σ, the default in 2D and 3D. A DoG is the faster option for large
   stacks.
3. **Candidates.** Local maxima of the filtered image within a radius of about 2σ.
4. **The threshold.** By default, the elbow of the curve of the number of dots against the
   threshold (as in Big-FISH). Other options:
   - a manual value;
   - from the negative control (RQ-RNA-13);
   - per image, or one value for a batch, which keeps images comparable.
5. **Sub-pixel fit.** A Gaussian fit in a small window, in 2D or 3D (anisotropic). Radial
   symmetry is the fast option. Dots whose fit fails or whose width is implausible are
   flagged; they are kept, with a quality value.
6. **Optional back-ends** behind the same interface:
   - **Big-FISH** `detection` (the same method, as a cross-check);
   - **Spotiflow** (deep learning). It is better on low SNR and needs a GPU, and runs on
     the facility server.

   Both are optional extras. The built-in detector needs only SciPy and scikit-image.

### 2C. Clusters and assignment

- **The reference dot:** the median integrated intensity (background-subtracted) of isolated,
  well-fitted dots in the same image and channel. Its spread is shown, and a wide spread
  warns that clusters will be poorly estimated.
- **Clusters:** connected regions above a cluster threshold larger than a single dot. Each
  counts as round(integrated intensity / reference). The decomposed transcripts may be placed
  as Gaussians fitted inside the region, for display and for nuclear / cytoplasmic
  assignment.
- **Assignment:** a dot goes to the label at its sub-pixel centre (nearest voxel). A dot
  outside every label goes to the nearest cell within the expansion distance (default 0,
  i.e. unassigned). Cluster transcripts go with their region's centroid, or, when spread
  over two cells, by the share of the region in each.

### 2D. Scores, controls and outputs

- **ACD bins and H-score** follow ACD's scoring guideline (RQ-RNA-10 / 11). The bin edges are a
  table in the tab, saved in the workspace.
- **The controls panel** shows *dapB* and *PPIB* (or whichever probes are marked as controls)
  as small histograms of dots per cell, with pass / fail against the limits.
- **Outputs:**
  - a Points layer per probe;
  - the counts joined into the cells' Measurements;
  - an image or region summary table (cells, mean / median transcripts, % positive, H-score,
    controls).

  Saved in the workspace and exported as CSV.

### 2E. Brightfield and HiPlex

- **Brightfield:**
  - **Stain vectors:** `skimage.color` stain vectors (H-DAB, H-Fast Red). Measured stain
    vectors replace them when the defaults separate badly.
  - **Optical density:** the chromogen channel in optical density.
  - **Tiles:** with overlap, for whole slides (NF-RNA-02).
- **HiPlex:** rounds are registered with the Processing section's registration (T-mode on a
  "round" axis, rigid then non-rigid). Cells come from round 1, and each round adds its
  probes' columns.

## 3. Milestones and deliverables

| # | Milestone | Deliverables | Exit criteria |
|---|---|---|---|
| **R0** | Plan review | This document, with Q1, Q2 and Q4 answered (2026-11-29); Q3 and Q5 open | Requester signs off on scope and order |
| **R1** | Fluorescent dots, 2D and 3D (0.40.0) | `rna.psf`, `rna.detect` (LoG / DoG, elbow threshold, sub-pixel fit), `rna.assign`; RNA dots tab; Points layer; count columns in Measurements; V&V VV-RNA-01…04 | RQ-RNA-01…05, 08, 16, 17 pass |
| **R2** | Clusters and scores (0.38.x) | `rna.clusters` (reference dot, decomposition), `rna.score` (ACD bins, H-score); image summary table; V&V VV-RNA-05, 06 | RQ-RNA-06, 07, 10, 11 pass |
| **R3** | Controls, compartments, co-expression (0.39.0) | Controls panel and threshold from the negative control; nuclear / cytoplasmic counts; double-positive calls; optional co-localization with chromatic shift; V&V VV-RNA-07, 08 | RQ-RNA-09, 12, 13, 15 pass |
| **R4** | HiPlex rounds with washing (0.40.0) | Round table; 3D round registration on DAPI; counts per round in round-1 cells; carry-over check; V&V VV-RNA-11, 12 | RQ-RNA-19…21 pass |
| **R5** | Remote, batch and metaatlas (0.40.x) | Server `"rna_dots"` op; cluster jobs; `ibif_napari.rna` documented as a metaatlas pipeline step; optional Big-FISH and Spotiflow back-ends; V&V VV-RNA-10 | RQ-RNA-18 and NF-RNA-01 pass; a metaatlas pipeline produces `<gene> transcripts` columns |
| **R6** | Real-data testing and release | The manual reference set (§5.4) on the requester's widefield and confocal stacks; manual chapter with screenshots; `docs/vv/requirements.md` regenerated | §5.4 met; requester signs off |
| **R7** | Brightfield (optional, on request) | `rna.brightfield` (colour deconvolution, stain vectors from a region); tiled whole-slide processing; V&V VV-RNA-09 | RQ-RNA-14 and NF-RNA-02 pass |

R1 can start at once, on synthetic data (§5).

## 4. Out of scope (for now)

- **Imaging-based spatial transcriptomics with decoding** (MERFISH, seqFISH, CosMx, Xenium):
  barcodes across rounds. Processed Xenium output is opened by the separate Xenium plan
  (`docs/xenium-plan.md`); decoding raw rounds is not planned.
- **Training a dot detector:** Spotiflow's pre-trained models are used as they are; fine-tuning
  could reuse the Training workbench later.

## 5. Verification & validation strategy

### 5.1 Synthetic truth (the generator, `vv/synth.py`)

The synthetic cells and nuclei the suite already makes are extended with RNA dots:
- **Molecules:** each cell gets a known number per probe (Poisson, with a mean per cell type),
  placed in the cytoplasm or nucleus with known shares.
- **Rendering:** each molecule is drawn as an anisotropic Gaussian PSF (σ from a set NA and λ)
  at a sub-pixel position with known integrated intensity.
- **Clusters:** a known number of molecules inside a small radius.
- **Background:** autofluorescence (smooth, cell-dependent) and Poisson + Gaussian noise at
  set SNRs.
- **Controls:** a negative-control channel (noise and autofluorescence only) and a
  positive-control channel.
- **Optics:** 3D stacks rendered with widefield PSFs (long axial extent and out-of-focus
  haze) and with confocal PSFs, at the voxel sizes of the requester's microscopes.
- **HiPlex rounds:** the same cells imaged in several rounds, with known 3D drift and mild
  swelling between rounds, and a known fraction of each round's dots left over (carry-over).
- **Brightfield (for R7):** hematoxylin nuclei and DAB or Fast Red dots composed by
  Beer–Lambert with known stain vectors, then RGB noise.

The truth holds every molecule's position, its cell and compartment, and each cell's counts,
ACD bin and the image's H-score.

### 5.2 New V&V requirements (draft limits)

| ID | Kind | Check | Draft acceptance |
|---|---|---|---|
| VV-RNA-01 | validation | Isolated dots, 2D and anisotropic 3D, SNR 3–20: matched to the truth within 1.5 σ | F1 ≥ 0.95 at SNR ≥ 5; ≥ 0.85 at SNR 3 (reported per SNR) |
| VV-RNA-02 | validation | Localization of matched dots | RMS error ≤ 0.2 px in XY at SNR ≥ 5 (≤ 0.5 px in Z) |
| VV-RNA-03 | validation | The automatic (elbow) threshold against the best possible threshold on the same image | F1 within 0.03 of the best |
| VV-RNA-04 | verification | Assignment: a dot whose true centre is inside a label goes to that label; unassigned dots are counted; counts per cell equal the dots assigned | Exact for dots > 0.5 px from a border; 0 lost dots |
| VV-RNA-05 | validation | Cluster decomposition, clusters of 2–20 molecules | Median relative error ≤ 15 %; per-cell transcript count error ≤ 10 % (MAE / mean) |
| VV-RNA-06 | verification | ACD bins and H-score from given counts; bins against the truth counts | Exact from given counts; bin agreement ≥ 95 % from detected counts; H-score error ≤ 10 |
| VV-RNA-07 | validation | Negative-control channel (no molecules): dots per cell at the automatic threshold, and at the threshold from the negative control | ≤ 0.1 dots per cell |
| VV-RNA-08 | validation | Nuclear / cytoplasmic split; co-expression calls; co-localization after a known chromatic shift | Compartment counts within 10 %; double-positive calls ≥ 95 % correct; shift recovered within 0.2 px |
| VV-RNA-09 | validation | Brightfield DAB and Fast Red: dots after colour deconvolution | F1 ≥ 0.90 at the synthetic slide's SNR |
| VV-RNA-10 | verification | The same analysis locally, on the server (in-process) and through the cluster (fake Slurm) | Identical tables |
| VV-RNA-11 | validation | HiPlex: three rounds with known 3D drift and a mild non-rigid swelling; counts in round-1 cells | Registration residual ≤ 0.5 px (XY), ≤ 1 plane (Z); per-cell count error ≤ 10 % |
| VV-RNA-12 | validation | HiPlex carry-over: a known fraction of round-*k* dots left in round *k+1* | Carry-over fraction recovered within 2 percentage points; the warning fires above the limit and not below |

### 5.3 Unit and widget tests (examples)

- **LoG and fitting:** a single Gaussian dot is found at its exact position. Two dots 3σ apart
  are both found.
- **Elbow threshold:** on a synthetic count-against-threshold curve it returns the knee.
- **Decomposition:** a cluster made of *n* reference dots counts as *n*.
- **Scores:** ACD bins and H-score on hand-made tables.
- **The tab:** it builds, runs on a small synthetic image, adds the Points layer and the
  Measurements columns, and saves and restores in the workspace.

### 5.4 Real-data acceptance (R6)

No slides have been scored yet (Q4). So the reference is built as part of R6:
- **A manual reference set:** two annotators count dots in the same sample of cells, at least
  200 cells across widefield and confocal 3D stacks and across probes of low and high
  expression. They use IBIF napari's Points layer to click the dots, and the counts are kept
  with the images.
- **Inter-annotator agreement first:** it sets how well the tool can be expected to do. The
  tool's counts are then compared with each annotator and with their mean, as Bland–Altman
  bias and limits of agreement. Draft acceptance: tool–annotator agreement no worse than
  annotator–annotator.
- **Independent detectors:** Big-FISH and RS-FISH run on the same stacks. Their dot positions
  and per-cell counts are compared with the tool's: matched dots within 1.5 σ, and the
  correlation of counts.
- **ACD bins:** from the manual counts and the tool's counts, compared by weighted κ (draft
  ≥ 0.8). This becomes the comparison with pathologist scores once scored slides exist.
- **Controls:** the *dapB* and *PPIB* slides pass the controls panel.
- **Reproducibility:** the same slide analysed twice by two users with the defaults gives the
  same counts.

### 5.5 Traceability

Each RQ-RNA requirement maps to a VV-RNA check or a unit test, in the traceability table of
`docs/vv/requirements.md`, as for RQ-INC and RQ-PROC.

## 6. Decisions

D-RNA-4 and 5 follow from the answers of 2026-11-29; D-RNA-1 to 3 are proposed:

| # | Decision | Rationale |
|---|---|---|
| D-RNA-1 | A separate **RNA dots** tab, not a fourth *Find* option of Structures inside each object | Dots mean molecules: they need localization, decomposition and scores that inclusions do not |
| D-RNA-2 | The built-in detector first; Big-FISH and Spotiflow are optional back-ends | No new required dependency; Big-FISH gives a cross-check; Spotiflow helps at low SNR on a GPU |
| D-RNA-3 | ACD bin edges editable, with ACD's guideline as the default | ACD adapts the bins per target; reports must still say which edges were used |
| D-RNA-4 | Scope: fluorescent low-plex (Multiplex v2) and HiPlex with washing; 3D widefield and confocal from the start; brightfield optional (R7) | The requester's answers to Q1 and Q2 |
| D-RNA-5 | Without scored slides, the real-data reference is manual counts by two annotators plus independent detectors | The requester's answer to Q4; agreement between annotators bounds what can be expected of the tool |

## References

- Wang F, Flanagan J, Su N, et al. RNAscope: a novel in situ RNA analysis platform for
  formalin-fixed, paraffin-embedded tissues. *J Mol Diagn* 14(1):22–29 (2012).
- Advanced Cell Diagnostics. RNAscope® scoring guidelines (technical note; semi-quantitative
  bins 0–4 and H-score).
- Imbert A, Ouyang W, Safieddine A, et al. FISH-quant v2: a scalable and modular tool for
  smFISH image analysis. *RNA* 28(6):786–795 (2022) (Big-FISH).
- Dominguez Mantes A, Herrera A, Khven I, et al. Spotiflow: accurate and efficient spot
  detection for fluorescence microscopy with deep stereographic flow regression. *bioRxiv*
  (2023).
- Bahry E, Breimann L, Zouinkhi M, et al. RS-FISH: precise, interactive, fast, and scalable
  FISH spot detection. *Nat Methods* 19:1563–1567 (2022).
- Ruifrok AC, Johnston DA. Quantification of histochemical staining by color deconvolution.
  *Anal Quant Cytol Histol* 23(4):291–299 (2001).
- Zhang B, Zerubia J, Olivo-Marin JC. Gaussian approximations of fluorescence microscope
  point-spread function models. *Appl Opt* 46(10):1819–1829 (2007).
- Raj A, van den Bogaard P, Rifkin SA, et al. Imaging individual mRNA molecules using multiple
  singly labeled probes. *Nat Methods* 5:877–879 (2008).
