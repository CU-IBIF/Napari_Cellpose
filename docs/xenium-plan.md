# Plan: processed Xenium data in IBIF napari

10x Genomics Xenium measures hundreds to thousands of genes in place, one transcript at a
time, on a tissue section. The instrument's Xenium Onboard Analysis (XOA), or Xenium Ranger
afterwards, writes an **output bundle**:
- the morphology images;
- cell and nucleus segmentation (as polygons);
- every decoded transcript with its position, gene and quality;
- the cell × gene count matrix;
- a first clustering.

IBIF napari cannot open these bundles yet. This plan adds the following:

1. **Opening** a bundle in napari: images, cells, nuclei and transcripts, at their true
   positions in µm.
2. **Measurements and Cytometry** on Xenium cells, so gating, phenotypes, clustering,
   neighbourhoods, classification and trajectories work on transcript counts as they do on
   protein intensities.
3. **Re-segmentation** with Cellpose (or Threshold + watershed) on the morphology images, and
   the transcripts **re-assigned** to the new cells, giving a new count matrix. This is what
   Xenium Ranger's `import-segmentation` does, but here it is interactive.
4. **Post-Xenium stains:**
   - an H&E or immunofluorescence image of the same section, registered to the Xenium
     coordinates and measured in the Xenium cells;
   - RNAscope-style dots alongside (`docs/rnascope-plan.md`).
5. **Export** to metaatlas and other tools: AnnData (`.h5ad`) or SpatialData with the
   (re-)segmented cells, counts, phenotypes and positions. metaatlas then reads it as a
   `xenium` dataset (MetaAnalysis `docs/plans/xenium.md`).

**Status:** a plan, with the requester's first answers recorded (§0, 2026-11-29). The file
formats below are as documented by 10x for XOA 1.x–3.x. Milestone X0 pins them against the
data the requester actually uses before any code depends on them.

## 0. Questions for the requester, and answers

| # | Question | Answer (2026-11-29) | What it changes |
|---|---|---|---|
| Q1 | Which XOA / Xenium Ranger versions and panels? | **The atlas's quarterly data releases v6 through v22.1** (its web portal, Explorer and Spatial Viewer follow these numbers: v20 in Q4 2025, v21 in Q1 2026, v22.1 in August 2026). **Panels: Xenium v1 and Xenium Prime 5K** (confirmed 2026-11-29) | X0 finds out which XOA / Xenium Ranger versions and file layouts each release's bundles contain, and the reader covers all of them. Each dataset keeps the release it came from (RQ-XEN-18). Both panel families are supported (RQ-XEN-19, 20) |
| Q2 | Is H&E or IF done on the same section after the run? | **Yes** | Post-Xenium registration and measurement is required, and moves before re-segmentation: it is now X4, and re-segmentation X5 |
| Q3 | Section size and transcript count | Open | NF-XEN-01, 02 keep their draft budgets |
| Q4 | Re-segmentation wanted? | Open | Kept, after post-Xenium stains |
| Q5 | Which annotations travel with the cells? | Open | Export keeps every annotation column; the default `cell_type` is chosen at export |

**On Q1 (confirmed).** The version numbers are the atlas's data releases, not 10x's
software versions (XOA and Xenium Ranger are numbered 1.x–3.x). So:
- **Reading:** bundles are read as the atlas distributes them, in whatever XOA versions they
  were made with.
- **Provenance:** the atlas release is recorded beside the software versions.
- **Re-processing:** a run re-processed in a newer release must not silently replace the
  older one.

**The form of the data (answered 2026-11-29):** the atlas distributes the **XOA output** as 10x
documents it in [XOA output at a glance](https://www.10xgenomics.com/support/software/xenium-onboard-analysis/latest/analysis/xoa-output-at-a-glance). So the reader opens the
standard XOA bundle. X0 takes the file list, formats and version notes from that page, which
has not yet been read for this plan, and from bundles of the atlas's releases. Section 2A's
table is therefore provisional until X0.

**The two panel families** differ in ways the reader and the analyses must handle:

| | Xenium v1 panels | Xenium Prime 5K |
|---|---|---|
| Genes | a few hundred (predesigned tissue panels, optionally with add-on genes) | about 5,000 |
| Software and layout | older runs: XOA 1.x (CSV / gzip, nucleus expansion only); later runs may have newer layouts | XOA 3.x (parquet, multiscale `morphology_focus/`, multimodal cell segmentation) |
| Transcripts per section | 10⁷–10⁸ | up to 10⁹ |
| Morphology channels | DAPI | DAPI and the multimodal segmentation stains |

## 1. User needs → requirements

| UN | User need | Requirements |
|---|---|---|
| UN-1 | Open a Xenium run as I open any image. | **RQ-XEN-01** Dropping the bundle folder, or its `experiment.xenium`, on napari shall open it. A chooser lists what is inside (morphology images; cells; nuclei; transcripts; clusters), with sizes, and the user ticks what to load. **RQ-XEN-02** The morphology image shall open multiscale (the OME-TIFF pyramid) with its channels named, for example DAPI, boundary, interior RNA and interior protein for multimodal segmentation. The pixel size comes from `experiment.xenium` (0.2125 µm for current instruments). **RQ-XEN-03** Every layer shall be in µm (layer scale), so images, cells and transcripts overlay exactly, and they overlay other IBIF napari layers of the same section. |
| UN-2 | See cells and nuclei. | **RQ-XEN-04** Cell and nucleus boundaries (polygons) shall open as Labels layers, rasterised at the morphology image's pixel size (tile by tile for large sections). Each label number maps to Xenium's `cell_id`, kept in the layer's metadata and in the Measurements table. **RQ-XEN-05** Optionally, as Shapes (outlines) for small regions, since rasterising is the default for analysis. |
| UN-3 | See transcripts, gene by gene. | **RQ-XEN-06** Transcripts shall open as a Points layer, filtered by a gene picker (search, the panel list, *control probes* and *codewords* shown separately) and by a quality cut-off (`qv ≥ 20` by default, editable). Each gene has its own colour, and properties carry gene, `qv`, cell and *overlaps nucleus*. **RQ-XEN-07** Only the visible region and the chosen genes are read from `transcripts.parquet` (row-group and column filtering), so a section with 10⁸ transcripts stays responsive (NF-XEN-01). |
| UN-4 | Analyse Xenium cells with the tools I already use. | **RQ-XEN-08** **Measurements** for the Xenium cells shall include:<ul><li>`cells.parquet` (area, nucleus area, transcript and control counts);</li><li>chosen genes' counts from `cell_feature_matrix`, as `<gene> counts` columns (all genes on request, or the panel in a cell × gene table kept beside the Measurements);</li><li>the morphology channels' intensities;</li><li>the centroid in µm.</li></ul>**RQ-XEN-09** **Cytometry** shall work on these tables unchanged: gating on `<gene> counts`, phenotypes, clustering (with an option to normalise counts per cell and log1p before clustering, and to choose genes), spatial features, neighbourhoods, classification and trajectories. **RQ-XEN-10** Xenium's own clusters (`analysis/clustering/…/clusters.csv`) and UMAP (`analysis/umap/…/projection.csv`) shall open as a clustering column and as a plot in the Cytometry plot, so they can be compared with IBIF napari's clusters. |
| UN-5 | Better cells than the instrument's. | **RQ-XEN-11** Cells may be re-segmented in the Segmentation section on the morphology image: Cellpose with nuclei and boundary channels, or Threshold + watershed, then Secondary objects (expand, whole cells). **RQ-XEN-12** Transcripts shall then be **re-assigned** to the new labels by position, in 2D or 3D, giving a new cell × gene count matrix and `cells` table. Transcripts outside every cell are counted as unassigned, as Xenium does. The new and the instrument's assignments can be compared cell by cell, with matched cells, split and merged cells, and the change in counts. **RQ-XEN-13** The re-segmentation shall be exportable as Xenium Ranger's `import-segmentation` input (label image or polygons), so the official pipeline can be re-run with it. |
| UN-6 | Stains done after the run. | **RQ-XEN-14** An H&E or IF image of the same section shall be registered to the Xenium morphology image. Three ways: <ol><li>import Xenium Explorer's alignment (the transform matrix it exports);</li><li>landmarks clicked in both images;</li><li>automatic registration on DAPI or hematoxylin, using the Processing section's affine and non-rigid registration.</li></ol>It then opens in µm on top of the Xenium layers. **RQ-XEN-15** Its channels are measured in the Xenium (or re-segmented) cells like any image, so protein and RNA of the same cell sit in one row. |
| UN-7 | Take the results to metaatlas and other tools. | **RQ-XEN-16** **Export** the cells to AnnData (`.h5ad`) or SpatialData (Zarr). The export holds:<ul><li>counts (sparse) with gene names and feature types;</li><li>`obs`: cell id, centroid (µm), area, phenotypes and clusters as categories with a `cell_type` column, and the segmentation source;</li><li>`obsm["spatial"]` (µm);</li><li>`uns`: the panel and versions.</li></ul>metaatlas reads this AnnData as is (its `anndata` adapter). **RQ-XEN-17** The workspace shall save links to the bundle (not copies), the re-segmentation, phenotypes and the registration. Reopening on another computer with the bundle at another path asks for its location. |
| UN-8 | Know where the data came from. | **RQ-XEN-18** Each opened bundle shall record its provenance: the atlas and its release (e.g. v21) when it came from one, the XOA / Xenium Ranger versions, the panel, and a checksum of its key files. The provenance is shown in the chooser, kept in the workspace and written into the export (`uns`). Opening a bundle of the same run from a newer release shall say what differs: files, versions, cell count. |
| UN-9 | Work with both v1 and 5K panels. | **RQ-XEN-19** The reader shall open v1-panel and 5K-panel bundles alike, whatever their layout. It records the panel name, the number of genes and the genes themselves (with add-ons marked). Segmentation is recorded as nucleus expansion or multimodal. **RQ-XEN-20** Where datasets with different panels are used together (Cytometry across datasets, the export to metaatlas), a gene that is **not on a dataset's panel is missing (NA), never 0**. The gene picker marks which panels hold each gene, and clustering across datasets offers *genes shared by all panels* as its gene set. |

### Non-functional requirements

| ID | Requirement |
|---|---|
| NF-XEN-01 | Opening a 1 cm² section shall show the image and cells in under 30 s, for a v1 panel (about 10⁸ transcripts, 5 × 10⁵ cells) and for a 5K panel (up to 10⁹ transcripts). Panning and zooming with one gene of transcripts shown stays interactive (draft). |
| NF-XEN-02 | Rasterising 5 × 10⁵ cell polygons shall take under 2 min and run tile by tile (memory independent of section size). |
| NF-XEN-03 | Reading needs pandas with pyarrow, h5py and the existing TIFF readers; spatialdata-io is optional (decision D-XEN-2). |

## 2. Design

### 2A. The bundle (what is read)

| File (XOA ≥ 2) | Read as | Notes |
|---|---|---|
| `experiment.xenium` (JSON) | run metadata | pixel size, panel, software version, region name |
| `morphology_focus/` OME-TIFF(s) | multiscale Image | channels per the morphology stains; older bundles have `morphology_focus.ome.tif` and `morphology_mip.ome.tif` |
| `cells.parquet` (or `cells.csv.gz`) | cell table | `cell_id`, `x_centroid`, `y_centroid` (µm), counts, `cell_area`, `nucleus_area` |
| `cell_boundaries.parquet`, `nucleus_boundaries.parquet` | polygons → Labels | `cell_id`, `vertex_x`, `vertex_y` (µm) |
| `transcripts.parquet` (or `.csv.gz`) | Points | `transcript_id`, `cell_id`, `overlaps_nucleus`, `feature_name`, `x_location`, `y_location`, `z_location` (µm), `qv`; unassigned transcripts have no cell (`UNASSIGNED` or −1, by version) |
| `cell_feature_matrix.h5` (10x HDF5) or `cell_feature_matrix/` (MEX) | sparse counts | genes, negative-control probes and codewords as feature types |
| `analysis/` | clusters, UMAP, PCA | per-method subfolders |
| `gene_panel.json` | panel | gene names and identifiers |

A reader module `_xenium.py` detects the version and maps each variant to one internal form.
X0 checks it against public 10x datasets of each major version, pinned by checksum.

### 2B. Coordinates

Xenium positions are µm from the image origin. Layers get `scale = (pixel size, pixel size)`
for images and labels, and µm directly for points and shapes, so they overlay. Z
(`z_location`) is kept as a property. A Z axis is offered only for 3D display, because the
morphology focus image is 2D.

### 2C. Cytometry on counts

Counts are integers per cell, unlike intensities. So the following changes are needed:
- **The Cytometry plot** gains a *counts* scaling: raw, per 100 transcripts, or log1p of
  normalised counts.
- **Clustering** gains a *normalise and log1p* preprocessing step and a gene selection. The
  default is the panel minus controls.
- **Gates** on counts use integer-aware histograms.

Nothing else in Cytometry changes, because counts are columns.

### 2D. Re-assignment

Point-in-label lookup: each transcript's (x, y) in µm becomes a pixel of the new label image,
and its label is read there. The new counts are one sparse `groupby(label, gene)`. Done in
chunks of the parquet file, so the whole transcript table is never in memory. The comparison
with the instrument's cells uses the cells' overlap: IoU matching, plus split and merge
detection as in the V&V segmentation metrics.

### 2E. Where it goes

- **`_xenium.py`:** headless reader, re-assignment and export. Used by the napari reader
  (`napari.yaml` contribution) and by metaatlas pipelines.
- **`_xenium_dialog.py`:** the chooser (RQ-XEN-01) and the gene picker.
- **Existing sections:**
  - Segmentation, Secondary objects, Processing (registration) and Cytometry are used as
    they are, with the additions of §2C.
  - Workspace saves links (RQ-XEN-17).

## 3. Milestones and deliverables

| # | Milestone | Deliverables | Exit criteria |
|---|---|---|---|
| **X0** | Formats pinned | A table of the atlas's releases (v6–v22.1) against the XOA / Xenium Ranger versions, file layouts and panels of their bundles; format notes per layout; small fixtures (crops) for each layout and for both panel families (v1, 5K), by checksum; the synthetic bundle writer (§5.1), with v1-sized and 5K-sized panels | Every layout and panel found in the releases opens in a test script |
| **X1** | Open a bundle (0.4x.0) | Reader and chooser; multiscale morphology; boundaries as Labels (tiled rasterisation); transcripts as Points with gene picker and `qv` filter, region-limited reading; V&V VV-XEN-01…03 | RQ-XEN-01…07 pass; NF-XEN-01, 02 measured |
| **X2** | Measurements and Cytometry (0.4x.x) | Cell table and gene counts in Measurements; counts scaling and normalise/log1p clustering in Cytometry; Xenium clusters and UMAP imported; V&V VV-XEN-04, 05 | RQ-XEN-08…10 pass |
| **X3** | Export (0.4x.x) | AnnData and SpatialData export; workspace links; V&V VV-XEN-06 | RQ-XEN-16, 17 pass; metaatlas ingests the export as a `xenium` dataset |
| **X4** | Post-Xenium H&E / IF (required, Q2) | Alignment import, landmarks, automatic registration; measuring the registered stains in Xenium cells; protein and RNA of the same cell in one row, exported to metaatlas; V&V VV-XEN-09 | RQ-XEN-14, 15 pass |
| **X5** | Re-segmentation and re-assignment | Re-assignment from any label layer; comparison with the instrument's cells; `import-segmentation` export; V&V VV-XEN-07, 08 | RQ-XEN-11…13 pass |
| **X6** | Real-data testing and release | Requester's runs; manual chapter; `docs/vv/requirements.md` regenerated | §5.4 met; requester signs off |

## 4. Out of scope

- **Decoding raw cycles:** onboard analysis does that.
- **Re-running XOA:** Xenium Ranger is 10x's licensed tool. IBIF napari exports its inputs
  (RQ-XEN-13) and opens its outputs.
- **Other platforms:** CosMx (NanoString), MERSCOPE (Vizgen) and Visium HD are not covered.
  The same internal form (images, polygons, points, counts) would serve them, as later
  readers.

## 5. Verification & validation strategy

### 5.1 Synthetic bundle

The V&V generator writes a **synthetic Xenium bundle** from its synthetic cells:
- **Morphology:** a morphology image (nuclei, a boundary stain), a pyramid in OME-TIFF.
- **Boundaries:** cell and nucleus polygons, traced from the true labels.
- **Transcripts:** drawn per cell from a known expression profile per cell type, with
  positions inside the cell (a set share in the nucleus), `qv` values (a set share below 20),
  negative-control probes and codewords at a set rate, and some unassigned transcripts
  outside cells.
- **Counts:** the cell × gene matrix consistent with the transcripts.
- **Metadata:** `experiment.xenium` and `gene_panel.json`.

It writes both the XOA ≥ 2 layout and the 1.x layout. metaatlas's S3 tier uses the same writer
when IBIF napari is installed (MetaAnalysis `docs/plans/xenium.md`).

### 5.2 New V&V requirements (draft limits)

| ID | Kind | Check | Draft acceptance |
|---|---|---|---|
| VV-XEN-01 | verification | Every file of a synthetic bundle (every layout) and the release fixtures open; the pixel size, channel names and provenance (release, versions) are read | Exact |
| VV-XEN-02 | verification | Rasterised boundaries against the true labels | Cell IoU ≥ 0.98 (median), every `cell_id` present once |
| VV-XEN-03 | verification | Transcripts drawn at the right place over the image (µm ↔ pixel); `qv` and gene filters | Position error ≤ 0.5 px; filters exact |
| VV-XEN-04 | verification | Counts in Measurements equal the matrix; the matrix equals the transcripts with `qv ≥ 20` and assigned cells (synthetic, and on the public fixtures as XOA defines it) | Exact |
| VV-XEN-05 | validation | Cytometry clustering (normalise + log1p) on synthetic cells against their true types | ARI ≥ 0.9 (draft) |
| VV-XEN-06 | verification | The AnnData export read back (and by metaatlas's adapter): counts, positions, cell types | Exact |
| VV-XEN-07 | verification | Re-assignment to the true labels reproduces the true counts; to a shifted segmentation, the expected changes | Exact; changes as computed independently |
| VV-XEN-08 | validation | Re-segmentation with Cellpose on the synthetic morphology, then re-assignment, against the truth | Cell F1 and per-cell count error reported; count error ≤ 10 % for matched cells (draft) |
| VV-XEN-09 | validation | A post-Xenium image with a known affine (and a mild non-rigid) warp: registration and per-cell intensity | Residual ≤ 1 px; per-cell mean intensity within 5 % of the truth |
| VV-XEN-10 | verification | Mixed panels: a v1-panel and a 5K-panel synthetic bundle used together | A gene absent from a panel is NA in that dataset's cells (never 0); the shared-gene set equals the panels' intersection; 5K counts read in chunks equal the matrix exactly |

### 5.3 Unit and widget tests

- **The version detector:** on each layout.
- **Parquet reading:** reads a region, and returns only the rows inside it.
- **Polygon rasterisation:** holes and touching cells.
- **Sparse counts:** round-trip.
- **The chooser and gene picker:** they build, and load a synthetic bundle.
- **Workspace:** save and reopen with the bundle moved.

### 5.4 Real-data acceptance (X6)

On the requester's runs:
- **Counts:** the cell × gene matrix rebuilt from `transcripts.parquet` equals XOA's matrix for
  the instrument's cells.
- **Overlay:** cells, nuclei and transcripts overlay the morphology image correctly, by eye
  and on 20 random cells.
- **Clusters:** IBIF napari's clusters agree with Xenium's graph-based clusters (ARI reported).
- **Performance:** NF-XEN-01 is met on the largest section.
- **Re-segmentation (if used, Q4):** its effect on counts is reported.

## 6. Decisions (proposed)

| # | Decision | Rationale |
|---|---|---|
| D-XEN-1 | Boundaries become Labels (rasterised), not only Shapes | Measurements, Secondary objects and Cytometry work on Labels |
| D-XEN-2 | A small own reader, with spatialdata-io as an optional alternative | Keeps dependencies light and region-limited reading under our control; spatialdata-io follows format changes quickly and is a useful cross-check |
| D-XEN-3 | Exports are AnnData / SpatialData | What metaatlas, scanpy, Seurat (via conversion) and squidpy read |
| D-XEN-4 | Post-Xenium H&E / IF comes before re-segmentation | The requester stains sections after the run (Q2); re-segmentation is not yet asked for |
| D-XEN-5 | Every bundle records the atlas release it came from | Data arrive as the atlas's quarterly releases (Q1, confirmed); a re-processed run in a newer release must be told apart from the older one |
| D-XEN-6 | v1 and 5K panels are both first-class; a gene not on a panel is NA | Both are in the atlas (confirmed); a 0 for "not measured" would bias every comparison across panels |

## References

- Janesick A, Shelansky R, Gottscho AD, et al. High resolution mapping of the tumor
  microenvironment using integrated single-cell, spatial and in situ analysis. *Nat Commun*
  14:8353 (2023) (Xenium).
- 10x Genomics. Xenium Onboard Analysis and Xenium Ranger documentation: output files, cell
  segmentation, `import-segmentation`.
- Marconato L, Palla G, Yamauchi KA, et al. SpatialData: an open and universal data framework
  for spatial omics. *Nat Methods* 22:58–62 (2025).
- Stringer C, Wang T, Michaelos M, Pachitariu M. Cellpose: a generalist algorithm for cellular
  segmentation. *Nat Methods* 18:100–106 (2021).
