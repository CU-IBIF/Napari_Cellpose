# IBIF napari: ND2/CZI/LIF + 3D Cellpose + filament tracing

**New here? Start with the [user guide](src/ibif_napari/manual/README.md)**: a step-by-step manual
with screenshots, the methods behind each step and references.

[napari](https://napari.org) with eight things built in, plus optional GPU help for
Cellpose from a [facility GPU server](docs/facility-server.md) or a
[GPU cluster](docs/cluster.md):

- **Nikon ND2, Zeiss CZI and Leica LIF files** open directly (drag and drop,
  File > Open, or `ibif-napari file.nd2`). They load lazily, so large time lapses open quickly. Each
  channel becomes its own layer with its name from the file, a colour based on its
  emission wavelength, and the real voxel size in µm. For CZI files, scenes of the same
  size become the "position" slider (scenes of different sizes open as separate layers),
  and tiled (mosaic) acquisitions are stitched. A LIF project with several images opens
  a chooser listing each image and its size. Tick the ones to open, or double-click one.
  Images of the same size can optionally be stacked onto the position slider.
- **One panel with icon buttons** on the right of the window switches between the
  sections, in this order: Configuration, Processing, Segmentation, Secondary objects,
  Measurements, Cytometry, Filament tracing and Save workspace. Hover over a button for
  its name and what it does. It opens on Configuration, and goes back to it when a
  workspace is loaded.
- **Configuration**: labelled sliders for time, stage position and Z. Time is shown in
  s/min and Z in µm. It also has channel on/off switches, a 2D/3D view toggle, a max
  projection over Z, and "Extract current time/position", which copies the current
  volume out as new layers.
- **Processing**: an ordered pipeline of corrections run before segmentation, built
  from a library of steps (stack registration over time or Z; deconvolution with a
  computed PSF, or one measured from beads, for confocal, spinning-disk, widefield and two-photon microscopes, on the
  GPU when there is one; deep-learning deconvolution with a Richardson–Lucy Network and
  bundled models for 60× oil and 20× air confocal and spinning-disk microscopes, and
  training of models for others;
  Cellpose 3's denoising, deblurring and upsampling, to make poor images easier to segment;
  illumination correction with BaSiC; denoising with Noise2Void, trained on the images
  themselves; spectral unmixing of filter channels and lambda stacks, with spectra from
  single-stained controls, marked regions or the image itself), each with its settings. It
  makes new `<channel> [processed]` (or `<dye> [unmixed]`) layers, and is saved with the
  workspace or as JSON.
- **Painting labels in the 3D view** works on any labels layer (napari's own brush in 3D
  only re-paints existing labels). The *3D brush* setting in Configuration picks
  how:
  - **On the image** (the default): the brush paints a ball where the mouse points at
    the signal you see (the brightest point for a max projection, otherwise the front
    of the signal). The ball is round in µm, so it covers fewer planes when Z steps are
    larger than pixels. Rotate the view to paint around an object. Erasing removes the
    label in front.
  - **On a Z plane**: the image shows one Z plane (moved with the *Plane Z* slider) and
    the brush paints a disc on it.
  - **napari default**: napari's own brush.
- **Segmentation** (Cellpose): segments the selected channel, optionally with a nuclear channel.
  You can run true 3D (anisotropy is filled in from the voxel size) or 2D per plane with
  stitching. It runs on the current time point/position or on all of them, and writes a
  labels layer. The Cellpose model is loaded in the background at startup, so the first
  run doesn't wait for it.
  A second tab, **Threshold + watershed**, segments on the CPU with no GPU, model or server:
  optional local contrast (CLAHE), smoothing, an automatic (Otsu, Li, Triangle, Yen, mean),
  local (adaptive) or manual threshold, hole filling, then touching objects split by a
  distance or intensity watershed, or plain connected components. *Preview threshold* shows
  the foreground before running. Use it to test a workflow without a GPU, or for bright,
  separated objects such as nuclei.
  A third tab, **StarDist** (optional install: `pip install "ibif-napari[stardist]"`, whose
  default model `ibif-napari --download-models` then fetches too, or the app in the
  background when it starts; see the user guide, 7.7),
  segments star-convex objects such as nuclei with StarDist's pretrained 2D models, per
  plane and stitched in Z stacks, or in true 3D with a 3D model folder of your own.
  A fourth tab, **InstanSeg** (optional install: `pip install "ibif-napari[instanseg]"`, which
  needs PyTorch below 2.16; see the user guide, 7.8), finds nuclei and whole cells in one run
  from any number of channels, numbering each nucleus like its cell; Z stacks per plane, stitched.
  A fifth tab, **Detect + classify**, finds objects and names their class in one run: its model
  (HCAT, Buswinka et al. 2023; 420 MB, downloaded from its authors at the first run) finds inner
  and outer hair cells of the cochlea. The boxes it gives become ellipses, outlines, or names
  for the objects of another segmentation, and the classes go on to Measurements and Cytometry
  (user guide, 7.9).
  A sixth tab, **Click to segment** (optional install: `pip install "ibif-napari[clicks]"`), outlines the
  object you click on with micro-sam 2's models (Archit et al. 2026), corrects it with more clicks, follows
  it through a Z stack, and adds it to a new labels layer or to another method's result (user guide, 7.10).
- **Secondary objects**: builds on a first segmentation (e.g. Cellpose nuclei).
  *Expand* grows every object by a distance without merging neighbours; *Ring* makes a
  band around each object (gap + width); *Rim* the band just inside its edge; *Whole cells
  from these seeds* grows each nucleus into its cell in one channel or the average of
  several (a seeded watershed for membrane or cytoplasm stains, inside an Otsu / Li /
  Triangle / manual foreground, optionally limited to a maximum distance), with an
  optional cytoplasm layer (cell minus nucleus); *Structures inside each object* finds
  spots (vesicles, puncta, nucleoli), filaments or bright regions (organelles), bright or
  dark, inside each object (the *inclusions*), with all the inclusions inside object 17
  forming object 17 (so nuclei -> cytoplasm -> vesicles link by number, and the
  measurements count the inclusions). Touching inclusions are split by a 2D / 3D
  watershed, and a second layer numbers them one by one with their object as `parent`.
  Spots can also be found by Cellpose, wherever the Cellpose tab runs it, and spots or
  round regions (nucleoli, droplets) by StarDist.
  *Combine with another layer* makes new objects from two labels layers with a logic
  operator: AND (in both), OR (in either), NOT (in the first but not the second, e.g. cells
  NOT nuclei) or XOR (in exactly one), pixel by pixel or keeping or dropping whole objects
  by their overlap (e.g. the whole nuclei that touch a marker). The result keeps the first
  layer's numbers (a secondary object of it), or is numbered 1...N as new primary objects.
  Every new object keeps its seed's label number; distances are in µm using the real
  voxel size, so 3D stacks work too.
- **Measurements**: tick objects layers (e.g. nuclei, cells, cytoplasm) and channels,
  then **Measure**. For every object and time point / position: volume or area (µm³ / µm²),
  equivalent diameter, centroid (µm), and per channel the mean, median, min, max,
  standard deviation and sum (integrated intensity). Objects with the same label number
  (nucleus 17, cell 17, cytoplasm 17) are joined into one row. The table is sortable;
  click a row to go to the object. Save it as CSV or Excel.
- **Cytometry**: gate the measured objects on a scatter plot (linear, log or asinh axes;
  rectangle, polygon and lasso gates) or on the image, gate within gates, and build a
  hierarchy of phenotypes (e.g. *Immune > T cell > CD8 T cell*). The plot opens in a
  separate **Cytometry workbench** window linked to the viewer: click a point to go to
  the object, show any gate or phenotype level on the image, export the typed table.
  It also finds object types by clustering: a UMAP, t-SNE or PCA map, Leiden, Louvain,
  k-means or Gaussian-mixture clusters, a heat map of each cluster's markers, and
  clusters named as phenotypes. You can re-cluster within a phenotype to split it
  further. Spatial features, neighbourhood types, classification with trained models,
  and **trajectories**: lineages and pseudotime through cell types or neighbourhood
  types from a chosen start type, with the markers and neighbourhoods that change along
  each lineage. Built on [vtea-core](https://github.com/winfrees/vtea-python). See
  [docs/cytometry.md](docs/cytometry.md); analyses across many datasets (atlas /
  cohort) are planned in [docs/trajectory-atlas-plan.md](docs/trajectory-atlas-plan.md).
- **Planned:** counting RNA in situ dots (RNAscope and similar), with cluster
  decomposition, ACD scores and controls ([docs/rnascope-plan.md](docs/rnascope-plan.md)),
  and opening processed 10x Xenium runs, with re-segmentation and post-Xenium stains
  ([docs/xenium-plan.md](docs/xenium-plan.md)).
- **Protocol**: the session's **experiment record**, kept as you work: every step with its
  complete settings, the layers it read and made, its duration and where it ran, plus
  manual label edits, renames, removals and failed or cancelled runs, and the software
  versions. It is saved with the workspace and can be exported as JSON or as a draft
  methods paragraph with references. **Make protocol from selected layers…** turns the
  steps that made chosen results into a **protocol** (`*.ibif-protocol.json`), and
  `ibif-napari-run my.ibif-protocol.json data/*.nd2 --out results` runs it on many
  datasets without napari: channels matched by name or emission wavelength, every time
  point and position, labels, tables, a run report and a workspace per dataset, pooled
  tables, and resume after a stop. The **Protocol** tab edits a protocol (steps from the
  library or the record, settings in a form, rules for steps done by hand), tests it on
  this or another file as `[test]` layers compared with yours, and **Run batch…** runs it
  on many datasets with a region per dataset (whole image, drawn, from a layer or from a
  file), here, with its GPU steps on a facility server, or as a batch job on a Slurm
  cluster (one array task per dataset) or a workstation over SSH, with the files uploaded
  or already there; **Batch jobs…** follows, fetches and resubmits it. Gates, phenotypes
  and trained classifiers from **Cytometry** become `cytometry.gate` and
  `cytometry.classify` steps, and the batch's pooled table opens in Cytometry to cluster
  every dataset's objects together
  ([docs/cluster.md](docs/cluster.md#protocol-batches-many-datasets-on-a-cluster-or-workstation),
  [docs/protocols-and-batch-plan.md](docs/protocols-and-batch-plan.md)).
- **Save workspace**: **Save workspace…** keeps everything to come back to or share in
  one `.ibif` folder: all layers with their display settings, the view and the
  measurement tables. Microscope files (ND2 / CZI / LIF) are referenced, not copied, and
  are found again when the workspace is moved together with the data; tick *Include
  copies of the images* to share with someone who does not have them. **Open
  workspace…** (or drag the `.ibif` folder onto napari, or `ibif-napari my.ibif`) restores
  it. **Save selected layers…** writes images and labels as TIFF, shapes and points as CSV.
- **Filament tracing**: traces neurons, microtubules and other filaments in 2D or 3D,
  automatically and/or by clicking along them. It reports Imaris-style statistics (length,
  segments, branch and terminal points, diameter, volume, straightness, branch depth,
  Sholl) and exports them as CSV, with the tracing as SWC. See
  [Filament tracing](#filament-tracing).

Everything else is ordinary napari. Plugins install and run as usual from
**Plugins > Install/Uninstall Plugins**, and this package is itself a normal napari
plugin. You can open the whole panel (**IBIF napari**) or any single section from **Plugins > IBIF napari** in any napari, and
`napari file.nd2` / `.czi` / `.lif` / `.tif` use our readers. If another installed plugin can
also read the format (napari itself reads TIFF), napari asks which to use and can remember the
choice.

**TIFF in any order of dimensions.** ImageJ hyperstacks, OME-TIFF and tifffile TIFFs open
with their channels split into layers, named and coloured, at their voxel size. A plain
multipage TIFF asks for the dimension order, fastest first as in Bio-Formats (`XYCZT`,
`XY-Z-C-T`, even `CXYZT` for pixel-interleaved channels), and the sizes. **Open with plugin >
IBIF napari: Open TIFF, choosing the dimension order** always asks, for files whose metadata
is wrong.

## Install

Use a fresh environment (Python 3.10–3.12 recommended). The install comes from GitHub, so it
needs git; `conda install -y git` provides it (without it, `pip` fails with *Cannot find
command 'git'*, as on most Windows computers):

```bash
conda create -n ibif-napari python=3.11 -y
conda activate ibif-napari
conda install -y git
# NVIDIA GPU (optional, much faster for 3D): install the CUDA build of PyTorch first,
# see https://pytorch.org/get-started/locally/ ; Apple Silicon uses its GPU automatically.
pip install "git+https://github.com/CU-IBIF/Napari_Cellpose"
ibif-napari --download-models     # fetch the Cellpose weights once (add --restoration for the denoising models)
```

Alternatively, `conda env create -f environment.yml` creates the environment with git and IBIF napari in one step.

## Update

```bash
conda activate ibif-napari
pip install --upgrade "git+https://github.com/CU-IBIF/Napari_Cellpose"
```

This also installs any new dependencies, such as file-format readers. An existing environment
keeps its napari 0.7; a new one with Python 3.11 or later gets the newest napari. vtea-core, the
analysis library behind Cytometry, is installed from a fixed commit, and pip does not
replace it when only the commit changes. If the Cytometry section says vtea-core is older
than needed, run the command it shows, which is:

```bash
pip install --force-reinstall --no-deps "vtea-core[graph,umap,opentsne] @ git+https://github.com/winfrees/vtea-python@495025a2756e8adfa8a4332842cd9cace6a971bf#subdirectory=packages/vtea-core"
``` If a file type
reports a missing package (e.g. `No module named 'bioio_czi'`), install the package the
message names, e.g. `pip install bioio-czi bioio-lif`.

## Use

```bash
ibif-napari                      # napari with the panels docked
ibif-napari sample.nd2           # ...and open a file
ibif-napari --model nuclei       # preload a different model (here one of Cellpose 3's)
ibif-napari --no-preload         # start without loading Cellpose
```

Typical 3D workflow:

1. Open the ND2 file. Use Configuration to go to the time point/position you want
   and switch on the channels you need.
2. In **Segmentation**, pick the image (e.g. the membrane/cytoplasm channel) and, if you
   have one, the nuclear channel. Keep the mode on *3D*.
3. Leave diameter on *auto* or enter the typical cell diameter in pixels, then
   **Run Cellpose**. Use *Every time point / position* to segment the whole series.

**Segmenting only part of the image.** Big volumes are slow, especially on CPU. To
segment just the cells you care about:

1. Optionally set **Z planes** (e.g. 10 to 25). You can also change it later.
2. Click **Draw…** next to *Region*. This adds a "region" labels layer over the image in
   paint mode.
3. Paint roughly over the cells (any label colour) on any plane. For a Z stack, the
   shape is copied to every plane of the Z planes range and shown only there, so you
   see exactly the block that will be segmented.
   - Erasing or undoing on one plane applies to all of them.
   - Changing *Z planes* moves the shape to the new planes.
   - Painting on a plane outside the range widens the range to include it.

   **Or paint it in 3D:** switch to the 3D view and paint on the image. The brush paints
   balls on the cells you point at, and the region keeps that 3D shape instead of
   being copied to every plane. The *Z planes* setting then only limits it. With *Drop
   cells mostly outside the painted area* ticked, cells mostly outside the painted 3D
   volume are removed.

   Alternatively pick an existing Labels layer, or a Shapes layer with a rectangle, as
   the region.
4. **Run Cellpose.** Only the bounding box of the region, within those Z planes, is read
   and segmented. With *Drop cells mostly outside the painted area* ticked, objects
   that are mostly outside your painted area are removed, so an irregular painted
   region is fine. The result is a labels layer of just that block, positioned over the
   image.

The Model list has the models of Cellpose 4 and Cellpose 3 together. Cellpose 4 has `cpsam_v2`
(the default) and `cpsam`; its `cpdino` models appear once the separate `dinov3` package
is installed. Cellpose 3's `cyto3`, `nuclei`, `cyto2` and `cyto` run on a copy of Cellpose 3.1.1.3
built into IBIF napari, so they need no second environment. To use your own model, trained with
either version, type its path in the Model box or click **…**. On a facility server, custom models
are placed in the server's `--models-dir` folder and appear in the list by file name.

To use another Cellpose version, install it in a second environment and add it under
**Environments…** in the Cellpose panel. It is then listed under **Run on** as
*<name> (environment)*: choosing it starts that environment's Cellpose on this computer and
lists its models, and **This computer** switches back (user guide, 7.1).

## Filament tracing

The **Filament tracing** section works on the current time point/position, like Cellpose, and
can be limited to a **Region** and **Z planes** in the same way.

Two other filament plugins are installed too and appear under **Plugins**:
**napari-tracing** (click-to-trace with SWC files) and, on Python 3.11 or newer,
**napari-filaments** (2D spline tracing of single filaments). skan's **Skeleton Widget**
is also there. The panel below is the one that knows about voxel sizes, regions and the
dimension sliders.

**Automatic tracing**

1. Choose the image (the channel with the neurons or microtubules).
2. Set **Diameter (µm)** to the range of filament thicknesses to find. Typical ranges
   are 0.3 to 1.5 for dendrites and 0.2 to 0.6 for microtubules.
3. Click **Trace automatically**. Filaments are found with a multi-scale "tubeness"
   filter, which uses the real voxel size so anisotropic Z is handled. The result is
   thresholded, skeletonized and cleaned up, then measured.

   Results:
   - a **filaments** labels layer, coloured by filament;
   - a **filament points** layer: root (yellow), branch points (magenta) and terminal
     points (cyan);
   - a table of filaments in the panel.
4. The status line shows the threshold used. Raise **Threshold** to keep only bright,
   clear filaments, or lower it to find faint ones, then trace again. The slow filtering
   step is reused, so this is quick.

   Other settings:
   - **Prune spurs** trims short side branches caused by noise.
   - **Min length** drops short fragments.

**Click to trace** works on its own or to fix up an automatic trace:

1. Click **Click to trace**. A "trace clicks" points layer is added in add mode.
2. In the 2D view, click along a filament on the plane where it is in focus. Each click
   traces the brightest path from the previous click, also across Z planes.
   - A click near an already traced filament joins it, so you can add missing branches.
   - **New filament** starts the next click somewhere new.
   - **Undo last** removes the last traced piece.
3. The statistics update after each click.

To remove wrong pieces, select the filaments layer and use napari's eraser, then click
**Measure**. Note that **Trace automatically** replaces the filaments layer, including
click traces. Do the automatic trace first, then fix it up.

**Statistics.** **Export…** saves four CSV files plus an SWC file:

- `<name>_filaments.csv`, one row per filament: total length, number of segments, branch
  points and terminal points, length-weighted mean diameter, volume and surface area,
  mean intensity, maximum branch depth, straightness, and the position of the root
  (beginning point).
- `<name>_segments.csv`, one row per segment (between branch/terminal points): type,
  length, straight-line distance, straightness, mean diameter, volume, area, mean
  intensity, branch depth, distance from the root along the filament, elevation angle
  from the XY plane, and start/end positions.
- `<name>_points.csv`: root, branch and terminal points.
- `<name>_sholl.csv`: Sholl intersections every **Sholl step** µm from the root.
- `<name>.swc`: the tracing for neuron-morphology tools such as NeuroMorpho, SNT or
  neuTube.

How the measurements are made:

- Lengths and positions are in µm in the image's coordinates.
- Diameters come from the distance to the edge of the segmented filament. They are
  approximate, especially near the resolution limit.
- The root is the thickest node of each filament, which is usually the soma for a
  neuron.
- Branch depth counts the branch points between the root and a segment.

**Speed.** Filtering a 30 × 512 × 512 stack takes about 30 s on a laptop CPU. Use
**Region** for larger stacks.

## Facility GPU server

A facility GPU workstation can run Cellpose for everyone. Install the same package on it
and start `ibif-napari-server`. Users then choose it under **Run on** in the Cellpose panel
(add it with **Servers…** and the access token the facility gives them). Only the
selected region is sent; Cancel stops the run on the server at once. Users do not need
Cellpose or a GPU on their own computers to use it.

Setup, users, HTTPS, firewall and running it at start-up:
[docs/facility-server.md](docs/facility-server.md).

## GPU clusters

Cellpose can also run as a GPU job on a Slurm cluster, such as an NSF ACCESS system. Add the
cluster with **Clusters…**, install the server there once, then choose it under **Run on**
and click **Connect**. One SSH login (with two-factor if the cluster asks) submits the job,
waits for it in the queue and tunnels to it. **Disconnect** ends the job; it also ends by
itself when unused. For a whole series, **Submit batch job** uploads it and runs it as one
GPU job (napari can be closed); **Batch jobs…** follows it and fetches the labels as a layer
and a TIFF. See [docs/cluster.md](docs/cluster.md).

## Verification & validation

`ibif-napari-vv` checks the tool against synthetic images whose true content is known: it
generates the test data, runs segmentation (Cellpose), secondary objects, measurements, file
reading and workspace saving on them, scores the results with standard metrics (F1, AP, IoU,
PQ…), and writes a report (`report.html`) that explains, requirement by requirement, why the
tool can be trusted:

```bash
ibif-napari-vv all vv          # then open vv/results/report.html
```

The requirements, the test data and how to read the report are described in
[docs/vv/README.md](docs/vv/README.md) and [docs/vv/requirements.md](docs/vv/requirements.md).

## Troubleshooting Cellpose

- **First run downloads the model.** Cellpose 4's weights are about 1.2 GB, downloaded
  from huggingface.co into `~/.cellpose/models` (on Windows
  `C:\Users\<you>\.cellpose\models`). The panel shows the download progress. If the
  connection stalls for 60 s you get an error instead of a hang. If your network blocks
  huggingface.co, download the file (e.g. `cpsam_v2`) on another machine and copy it
  into that folder. Cellpose 3's models (about 25 MB each) come from www.cellpose.org and go
  in the same folder. You can also run `ibif-napari --download-models` once in a terminal.
- **CPU is slow for 3D.** Expect minutes per volume; use *Region* to segment a
  smaller block. CPU use only starts once the status line says "Segmenting…". On CPU
  the model runs in 32-bit floats, which is much faster than Cellpose's 16-bit default
  on most CPUs. An NVIDIA GPU (CUDA build of PyTorch) is roughly 10–50× faster.
- **Cancel is immediate.** Cellpose runs in a separate background process that keeps the
  model loaded. Cancel stops that process at once, which frees the CPU/GPU, and the
  model is reloaded in the background for the next run. If Cellpose crashes or runs
  out of memory, napari keeps running and the panel shows the error.
- **More detail:** start with `ibif-napari` from a terminal. Cellpose's own log
  (model loading, 3D progress) is printed there.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Bump `version` in `pyproject.toml` and `src/ibif_napari/__init__.py` with each change,
so `pip install --upgrade` sees a new version and installs new dependencies.

The tests don't need real ND2 files or Cellpose weights. They feed synthetic arrays
through the reader and replace the model with a stub.
