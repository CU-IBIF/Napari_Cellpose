# IBIF napari user guide

A practical guide to segmenting, measuring and classifying cells and tracing filaments in
3D fluorescence microscopy images with **IBIF napari**. It is written for graduate students
in the biomedical sciences. No programming is needed, and the guide explains the image-analysis
ideas behind each step so you can choose settings sensibly and describe them in a methods
section.

> **About the screenshots.** The pictures in this guide were taken from the real program
> running on a *synthetic* sample: computer-generated cells with a nuclear stain (DAPI),
> a membrane stain and two surface markers (CD3, CD8), and a computer-generated neuron. For
> the screenshots only, a simple classical watershed stood in for the Cellpose model, so the
> nuclei outlines in the pictures are not Cellpose's. Your own images and results will look
> different.

---

## Contents

1. [What IBIF napari does](#1-what-ibif-napari-does)
2. [Key ideas before you start](#2-key-ideas-before-you-start)
3. [Installing and starting](#3-installing-and-starting)
4. [The window](#4-the-window)
5. [Opening your images](#5-opening-your-images)
6. [Configuration: moving through time, positions and Z](#6-configuration-moving-through-time-positions-and-z)
   - [6.1 Processing: correcting the image before segmenting](#61-processing-correcting-the-image-before-segmenting)
7. [Segmentation: Cellpose, or threshold + watershed](#7-segmentation-cellpose-or-threshold--watershed)
   - [7.7 StarDist: star-convex nuclei in 2D and 3D](#77-stardist-star-convex-nuclei-in-2d-and-3d)
   - [7.8 InstanSeg: nuclei and whole cells in one run](#78-instanseg-nuclei-and-whole-cells-in-one-run)
   - [7.9 Detect + classify: objects and their class in one run](#79-detect--classify-objects-and-their-class-in-one-run)
   - [7.10 Click to segment: one object at a time](#710-click-to-segment-one-object-at-a-time)
8. [Secondary objects: cells, cytoplasm, rings, rims and inclusions](#8-secondary-objects-cells-cytoplasm-rings-rims-and-inclusions)
   - [8.1 Combining two segmentations: AND, OR, NOT, XOR](#81-combining-two-segmentations-and-or-not-xor)
9. [Measurements](#9-measurements)
10. [Cytometry: gating, phenotypes and clustering](#10-cytometry-gating-phenotypes-and-clustering)
11. [Filament tracing](#11-filament-tracing)
12. [Saving your work](#12-saving-your-work)
   - [12.1 The experiment record: the Protocol section](#121-the-experiment-record-the-protocol-section)
   - [12.2 Protocols: repeating an analysis on many datasets](#122-protocols-repeating-an-analysis-on-many-datasets)
   - [12.3 Editing and testing a protocol](#123-editing-and-testing-a-protocol)
   - [12.4 Running a batch, with a region per dataset](#124-running-a-batch-with-a-region-per-dataset)
   - [12.5 Batches on a GPU server, a cluster or a workstation](#125-batches-on-a-gpu-server-a-cluster-or-a-workstation)
   - [12.6 Cytometry in a protocol: gates, classifiers and the pooled table](#126-cytometry-in-a-protocol-gates-classifiers-and-the-pooled-table)
13. [Using a GPU server or cluster](#13-using-a-gpu-server-or-cluster)
14. [Good practice and reporting your analysis](#14-good-practice-and-reporting-your-analysis)
15. [Can I trust the numbers? Verification and validation](#15-can-i-trust-the-numbers-verification-and-validation)
16. [Troubleshooting](#16-troubleshooting)
17. [Glossary](#17-glossary)
18. [References](#18-references)

---

## 1. What IBIF napari does

IBIF napari is [napari](https://napari.org), an open-source multi-dimensional image viewer
for Python (Sofroniew et al.), with an analysis panel built in. A typical analysis
looks like this:

```mermaid
flowchart LR
    A[Open ND2 / CZI / LIF] --> B[Configuration<br/>choose time, position, channels]
    B --> P[Processing<br/>registration, corrections]
    P --> C[Segmentation<br/>Cellpose: nuclei or cells]
    B --> C
    C --> D[Secondary objects<br/>whole cells, cytoplasm, rings, inclusions]
    D --> E[Measurements<br/>size, position, intensity]
    E --> F[Cytometry<br/>gates, phenotypes, clusters]
    B --> G[Filament tracing<br/>neurons, microtubules]
    F --> H[Save workspace / export tables]
    G --> H
```

| Section | What it is for | Main method |
|---|---|---|
| Configuration | Move through time points, stage positions and Z; turn channels on and off; 2D/3D view | — |
| Processing | Correct the image before segmenting it: an ordered pipeline of steps | Stack registration (translation, rigid, affine, non-rigid; after IMART); deconvolution (Richardson–Lucy, or Wiener–Butterworth after Guo et al. 2020) with a computed PSF; deep-learning deconvolution (RLN, Li et al. 2022); denoising, deblurring and upsampling with Cellpose 3's networks (Stringer & Pachitariu 2025); illumination correction (BaSiC, Peng et al. 2017); denoising trained on the images themselves (Noise2Void, Krull et al. 2019); spectral unmixing (Poisson / Richardson–Lucy or least squares), with or without single-stained controls |
| Segmentation | Find each nucleus or cell and give it a number | [Cellpose](https://www.cellpose.org), StarDist or InstanSeg deep-learning segmentation, or a classical threshold + watershed (no GPU needed); hair cells and their type in one run (HCAT, Buswinka et al. 2023) |
| Secondary objects | Build whole cells, cytoplasm, rings or rims from the first objects, find inclusions (vesicles, puncta, nucleoli) inside them, and combine two segmentations with AND, OR, NOT or XOR | Distance transforms, seeded watershed; inclusions by intensity + watershed, Cellpose or StarDist; logic operators on labels |
| Measurements | Measure every object: size, position and intensity in every channel | Per-object statistics |
| Cytometry | Classify objects into cell types by gating, clustering or a trained model; describe their surroundings and neighbourhoods; follow lineages | VTEA's methods: gating, UMAP / t-SNE / PCA, Leiden / Louvain / k-means, spatial features, neighbourhoods, deep-learning classification, Slingshot / tradeSeq trajectories |
| Filament tracing | Trace and measure branched filaments (neurons, microtubules) | Multi-scale Hessian "tubeness", skeletonization |
| Save workspace | Save everything to come back to later or share | — |

Everything else is ordinary napari, so the napari documentation applies:
[napari.org/stable/tutorials](https://napari.org/stable/tutorials/index.html).

---

## 2. Key ideas before you start

If you are new to quantitative image analysis, these few ideas will make the rest of the
guide much easier to follow.

**Pixels, voxels and physical size.** A 2D image is a grid of *pixels*; a 3D stack is a grid
of *voxels*. Each has a physical size in micrometres (µm), read from your microscope file.
IBIF napari works in µm wherever it can (volumes, distances, diameters, centroids), so
results from different objectives or zoom settings are comparable.

**Anisotropy.** In most confocal and widefield stacks the Z step (for example 1 µm) is larger
than the XY pixel size (for example 0.2 µm). The voxels are then not cubes but tall boxes,
and the image is *anisotropic*. If this is ignored, objects look squashed in Z and distances
along Z are wrong. IBIF napari reads the voxel size from the file and corrects for it
automatically. You should still check it (see [Opening your images](#5-opening-your-images)).

**Channels.** Each fluorophore is recorded as a separate channel. IBIF napari shows each
channel as its own *layer*, named from the file and coloured from its emission wavelength.

**Segmentation and labels.** *Segmentation* means deciding which pixels belong to which
object. The result is a *labels* image: every pixel holds a number, 0 for background and
1, 2, 3, … for the objects. Object 17 is simply all pixels with value 17.

**Primary and secondary objects.** Nuclei are usually the easiest objects to find because a
DNA stain gives a bright, compact, well-separated signal. These *primary objects* then serve
as *seeds* for harder *secondary objects* such as whole cells, whose edges are less clear.
IBIF napari keeps the **same number** for related objects: nucleus 17, cell 17 and
cytoplasm 17 belong together. This is the same idea as CellProfiler's primary and secondary
objects (Stirling et al. 2021).

**Layers.** napari shows a stack of layers: image layers (your channels), labels layers
(segmentations), shapes and points layers (drawings and clicks). The layer list is on the
left of the window; the selected layer's controls (contrast, colour, opacity, brush size)
are above it.

**Time points and positions.** A file can hold several time points (a time lapse) and several
stage positions (multipoint or tiles). Most sections work on the *current* time point and
position, shown in Configuration, and some can process all of them.

---

## 3. Installing and starting

Use a fresh conda environment (Python 3.10–3.12). IBIF napari is installed from GitHub, which
needs **git**: `conda install -y git` puts it in the environment (Windows and many Macs do not
have it otherwise, and `pip` then fails with *Cannot find command 'git'*).

```bash
conda create -n ibif-napari python=3.11 -y
conda activate ibif-napari
conda install -y git
pip install "git+https://github.com/CU-IBIF/Napari_Cellpose"
ibif-napari --download-models     # fetch the models once (Cellpose about 1.2 GB, Cellpose 3's 100 MB)
```

`--download-models` fetches Cellpose 4's default model and Cellpose 3's models (`cyto3`, `nuclei`,
`cyto2`, `cyto`, about 100 MB), which IBIF napari runs next to Cellpose 4
([section 7.1](#71-what-cellpose-is)). Add `--no-cellpose3` to leave Cellpose 3's out, or
`--restoration` to also fetch the models of the **Cellpose 3 restoration** step in Processing
for cells (`cyto3`) and nuclei (about 210 MB, [section 6.1](#61-processing-correcting-the-image-before-segmenting)).
Any model left out downloads the first time it is used, so fetch what you need beforehand on
a computer that will work offline. All are kept in one folder, `~/.cellpose/models`.

For the optional **StarDist** tab, also run `pip install "ibif-napari[stardist]"` before
`ibif-napari --download-models`, which then fetches StarDist's default model too
([section 7.7](#77-stardist-star-convex-nuclei-in-2d-and-3d)). For the optional **InstanSeg** tab,
`pip install "ibif-napari[instanseg]"` in the same way; it needs PyTorch 2.15 or older
([section 7.8](#78-instanseg-nuclei-and-whole-cells-in-one-run)). For the optional **Click to segment** tab,
`pip install "ibif-napari[clicks]"` ([section 7.10](#710-click-to-segment-one-object-at-a-time)).

**NVIDIA GPU (optional, strongly recommended for 3D).** On Windows and Linux, `pip` installs
a version of PyTorch from PyPI that may not use your GPU. Install the CUDA build of PyTorch
*before* IBIF napari, choosing the command for your system at
[pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/). Check that it
works with:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

which should print `True`. Apple Silicon Macs use their GPU automatically. If you have no
GPU, everything still works on the CPU, only more slowly; for large 3D data your facility may
offer a [GPU server or cluster](#13-using-a-gpu-server-or-cluster).

**Start the program** from the same environment:

```bash
conda activate ibif-napari
ibif-napari                      # the viewer with the analysis panel
ibif-napari my_stack.nd2         # ...and open a file
```

Keep the terminal window open: Cellpose prints its progress and any errors there.

**Updating:**

```bash
pip install --upgrade "git+https://github.com/CU-IBIF/Napari_Cellpose"
ibif-napari --download-models     # models a new version uses; those already there are skipped
```

---

## 4. The window

![The IBIF napari window with a four-channel 3D sample open](images/01_overview.png)

*The IBIF napari window. Left: the layer controls and layer list (one layer per channel).
Centre: the image canvas, with napari's own sliders underneath. Right: the IBIF napari
panel, here on its Configuration section.*

This guide is also in napari itself: **Help > IBIF napari user guide** opens it in a
window, with a search box and a button to open the `.md` file.

The panel on the right has a row of icon buttons, one per section. Hover over a button to see
its name and what it does; click it to switch section. The current section's name is shown
under the buttons.

![The IBIF napari panel and its section buttons](images/03_panel.png)

*The panel. The buttons are, from left to right: Configuration, Processing, Segmentation,
Secondary objects, Measurements, Cytometry, Protocol, Filament tracing and Save workspace.*

Useful napari basics:

- **Zoom** with the mouse wheel; **pan** by dragging. Double-click to zoom in.
- **Contrast**: select an image layer and drag the *contrast limits* slider in the layer
  controls. This changes only the display, never the data or the measurements.
- **Show or hide** a layer with the eye icon in the layer list.
- **Opacity** and **blending** for overlays are in the layer controls.
- Each section of the panel can also be opened on its own from **Plugins > IBIF napari**.

---

## 5. Opening your images

IBIF napari reads **Nikon ND2**, **Zeiss CZI**, **Leica LIF** and **TIFF** files (multipage,
ImageJ hyperstacks, OME-TIFF; see [5.1](#51-tiff-files-in-any-order-of-dimensions)) directly. Drag a file onto
the window, use **File > Open**, or give it on the command line. Files load *lazily*: only
the planes you look at are read, so even large time lapses open quickly.

When a file opens:

- every **channel** becomes its own image layer, named after the file and the channel
  (for example *sample DAPI* for the DAPI channel of `sample.nd2`) and coloured from its
  emission wavelength;
- a **lambda stack** (one image per wavelength band, from a spectral detector) becomes **one**
  layer with a *wavelength* slider, to be separated into its dyes by
  [spectral unmixing](#spectral-unmixing). A file counts as one when it has a wavelength axis, or
  8 or more channels whose wavelengths are evenly spaced;
- the **voxel size** (µm) and **time interval** are read from the file, so sliders show µm
  and seconds, and measurements are in physical units;
- for **CZI** files, scenes of the same size become a "position" slider; tiled (mosaic)
  acquisitions are stitched;
- for **LIF** projects with several images, a chooser lists the images and their sizes. Tick
  the ones to open, or double-click one. Images of the same size can be stacked onto the
  position slider.

![The image chooser for a Leica LIF project](images/02_lif_chooser.png)

*The chooser shown for a LIF project with several images.*

> **Check the metadata.** Before measuring anything, check that the voxel size is right:
> select a layer and look at its *scale* (napari's **Layers > Layer properties**, or hover
> over the image and read the coordinates in µm at the bottom of the window). Files exported
> through other software sometimes lose the calibration. Wrong voxel sizes give wrong
> volumes, distances and diameters, and a wrong Z step also misleads 3D segmentation.

If another installed plugin can also read CZI or LIF files, napari asks which reader to
use; choose **IBIF napari**.

### 5.1 TIFF files in any order of dimensions

A TIFF is a pile of 2D planes. How those planes make up slices (Z), channels (C), time
points (T) and positions (P) is written in the file when it was saved by ImageJ / Fiji (a
*hyperstack*), as OME-TIFF, or by Python's tifffile, and IBIF napari then opens it
straight away: each channel its own layer, with the channel names (e.g. the dye names an
Olympus file carries), colours, display ranges, voxel size and time step.

A plain multipage TIFF does not say how its planes are arranged. IBIF napari then asks:

![Choosing the dimension order of a TIFF](images/15_tiff_dimensions.png)

- **Dimension order** lists the dimensions from the **fastest** changing to the slowest, as
  in ImageJ and Bio-Formats. *XYCZT* means the planes go channel 1, channel 2, … of the first
  slice, then the channels of the next slice, and the time points last; *XYZCT* means all
  slices of channel 1, then all slices of channel 2. Write it any way you like: *XY-Z-C-T*,
  *xyzct*. X and Y need not come first: *CXYZT* is channels interleaved pixel by pixel.
- Give the **sizes**. The one you have not typed is worked out from the others, and the
  dialog checks that the sizes account for every value in the file (green tick).

If the file's own description is wrong (a stack saved with channels and slices mixed up),
open it with **File > Open with plugin > IBIF napari: Open TIFF, choosing the dimension
order**: the dialog is then always shown, starting from what the file says. When napari
asks which reader to use for a TIFF, choose **IBIF napari** (*Open Nikon ND2 / Zeiss CZI /
Leica LIF / TIFF*) and tick *remember* to always use it.

A saved workspace remembers the order a TIFF was opened with and reopens it the same way.
Large TIFFs (over 1 GB) are read plane by plane, like the microscope formats.

---

## 6. Configuration: moving through time, positions and Z

The **Configuration** section (first button) is where you choose what you are looking at.

- **Position** has a labelled slider for each of time, stage position and Z. Time is shown in
  s or min and Z in µm.
- **Channels** has a switch for each channel layer.
- **View**:
  - **2D / 3D** switches between viewing one plane and a 3D rendering of the stack.
  - **Max projection over Z (visible channels)** adds a maximum-intensity projection layer of
    each visible channel: every pixel shows the brightest value along Z. Projections are
    good for overviews and figures, but measure in 3D where you can: a projection merges
    objects that lie above one another.
  - **Extract current time/position as new layers** copies the current 3D volume out as new
    layers, for example to save or share one time point.
  - **3D brush** sets how painting on a labels layer works in the 3D view (see below).

![The 3D view of the sample](images/04_view3d.png)

*The 3D view. Drag to rotate, scroll to zoom. The voxel size is used, so the stack has its
true proportions.*

**Painting labels in 3D.** napari's own brush can only repaint existing labels in the 3D view.
IBIF napari adds a 3D brush, chosen under **3D brush**:

- **On the image (paint a ball)**, the default: the brush paints a ball, round in µm, where
  the mouse points at the visible signal. Rotate the view to paint around an object.
- **On a Z plane**: the image shows a single plane, moved with the **Plane Z** slider, and the
  brush paints a disc on it.
- **napari default (existing labels only)**: napari's own behaviour.

You will use painting to mark regions to segment or trace (sections 7 and 11), and to
correct segmentations by hand.

### 6.1 Processing: correcting the image before segmenting

The **Processing** section (second button) corrects the image before you segment it. You
build a **pipeline**: an ordered list of steps, each taken from the **Library**, which run one
after the other, top to bottom.

1. Tick the **Channels** of one image to process together (they must be the same size). Steps
   that measure something, such as registration, use the **Reference channel** and apply
   what they find to every channel.
2. Choose what to **Process**: every time point and position, or the current position (all of
   its time points).
3. Select a routine in the **Library** and click **Add to pipeline →** (or double-click it).
   Add as many as you need.
4. Order the **Pipeline**: drag a step, or select it and click **Up** / **Down**. Untick a step
   to skip it without removing it; **Remove** deletes it.
5. Select a step in the pipeline to see and change its settings in **Step settings** below.
   Selecting a routine in the library shows what it does and its default settings.
6. Choose where it runs under **Run on**: this computer, a facility server, or a cluster job
   connected in Segmentation (see section 13), then click **Run pipeline** (it becomes
   **Cancel** while it runs). Each channel gets a new
   layer, `<channel> [processed]`; the original layers are not changed, so you can compare
   them. Segment the processed layers as usual. (Spectral unmixing makes one layer per dye
   instead, `<dye> [unmixed]`.)

The library has:

- **Illumination correction (BaSiC)** (Peng et al. 2017): evens out a field that is brighter
  in the middle than at the edges, and optionally the dimming with depth (see below).
- **Denoising (Noise2Void)** (Krull et al. 2019): removes pixel-to-pixel noise with a small
  network trained on your noisy images, with no clean images needed (see below).
- **Stack registration**: corrects movement between time points or Z planes (for example
  drift, breathing or heartbeat in intravital imaging).
- **Deconvolution (Richardson–Lucy)**: undoes the microscope's blur, so objects are sharper
  and touching ones easier to separate (see below).
- **Deep-learning deconvolution (RLN)**: the same aim in one pass of a small neural network
  that learned Richardson–Lucy's steps (Li et al. 2022); less noise, but made for one
  microscope and voxel size (see below).
- **Spectral unmixing**: separates dyes that show up in each other's channels (bleed-through),
  or the dyes in a lambda stack, with or without single-stained controls (see
  [below](#spectral-unmixing)).
- **Cellpose 3 restoration**: denoises, deblurs or upsamples noisy, blurred or coarsely sampled
  images with Cellpose 3's networks (Stringer & Pachitariu 2025), so that cells and nuclei are
  easier to segment (see below).

Few images need every step. When you use several, this order suits their assumptions:
**illumination correction** first (it needs the field where the camera saw it), then
**denoising** (it needs noise that nothing has smoothed), then **registration**, then
**spectral unmixing**, then **deconvolution**. Add one step at a time and look at its result
before adding the next.

![The Processing section with illumination correction and Noise2Void in the pipeline](images/24_processing.png)

**Illumination correction** settings:

- **Flat-field**: estimates the uneven brightness from the images themselves, separately for
  each channel, and divides it out. It needs several images of the field (planes, time points or
  positions): at least 3, and 10 or more is better. Sparse cells need few; where cells are packed,
  as in tissue, they are partly taken for shading, and 30 or more images from different places
  are needed. Put this step **first**, before anything that moves the image.
- **Camera offset**: the camera's reading with no light, often about 100 on sCMOS cameras and 0 on
  confocals. The offset is not shaded, so an image with a large offset is over-corrected at its
  edges if this is left at 0.
- **Dark-field**: also corrects a pattern the camera adds to every image. Leave it off unless you
  see one; it needs images of differing brightness.
- **Smoothness**: BaSiC's own choice at 1. If the field shows cells, use more images first, then
  try 2. Much higher values leave the shading in.
- **Z intensity decay**: fits one exponential to the brightness of the planes of each stack and
  undoes it. It cannot tell light lost with depth from less stain with depth, so it is off by
  default; do not use it when you compare intensities at different depths.
- **Estimate from**: **every position** together (the same optics; the usual choice), or **each
  position on its own**.
- **Field**: estimated from these images, or one found before.

Afterwards, **Illumination results** shows the field: **Show the field** adds it as an image
(1 is the average brightness). It should be smooth, with no cells in it. **Use it in the
pipeline** corrects other images with the same field, which is how to correct a single image:
estimate the field on an image with many planes or positions taken with the same objective and
filters, then reuse it. Channels are matched by name, or by the last word of the name (*day1 GFP*
and *day2 GFP*). A saved pipeline keeps the field.

On a server or cluster, illumination correction runs on this computer before the image is sent,
because the server gets one position at a time. Intensities may be measured on the corrected
image.

**Denoising (Noise2Void)** settings:

- **Network**: **train on these images** (one network per channel), or a network saved before. Use a
  saved one only on images taken with the same settings.
- **Mode**: **2D** works plane by plane; **3D** also uses the planes above and below, which helps
  when they are close together, and takes longer. 3D needs at least 4 planes.
- **Training steps**: 400 is a good start. On a CPU that takes a few minutes per channel; a GPU is
  much faster.
- **Save the network as**: a name, to use the network again. Networks are kept on this computer in
  `~/.ibif-napari/restoration-models`, so this setting cannot be used in a run on a server. On a
  server, each position trains its own network.
- **Use the GPU**: runs on the GPU when PyTorch finds one.

Noise2Void differs from **Cellpose 3 restoration**, which is trained beforehand on cells and nuclei
to help Cellpose find them. Noise2Void learns from your own images, so it suits other structures
too. It removes noise that differs from one pixel to the next. Stripes and camera patterns stay,
and it does not work on images that were already smoothed, resampled, moved or deconvolved, so put
it before those steps. As with the other networks, segment the result and measure the raw image;
Measurements warns if you choose the denoised one.

**Stack registration** settings:

- **Correct along**: **T** registers the time points to each other (each a whole Z stack:
  one 3D shift, and rotation in the XY plane, per time point); **Z** registers the planes of
  each Z stack (one 2D correction per plane), for stacks whose planes slipped while they were
  acquired.
- **Transform**: **Translation** (shifts only: stage drift), **Rigid** (shifts and a rotation),
  **Affine** (also scaling and shear) or **Non-rigid** (rigid first, then a smooth local warp for
  tissue that deforms, as with breathing or heartbeat in intravital imaging; the two-stage
  approach of IMART, Dunn et al. 2014). Shifts are measured by phase correlation to a fraction
  of a pixel (Guizar-Sicairos et al. 2008), rotations from the Fourier spectrum (Reddy &
  Chatterji 1996) and then refined, and the non-rigid warp by optical flow (Lucas & Kanade
  1981).
- **Reference**: what each frame is registered to: the **first frame**, the **mean of the first
  frames** (less noisy), a **chosen frame**, or the **previous frame**, which follows slow
  changes but lets small errors add up (best along Z, where planes far apart look different).
- **Smoothing** blurs the reference channel before measuring (only for measuring: the result
  is not blurred); a little helps with noisy images. **Sub-pixel precision** sets how finely
  shifts are measured. **Maximum shift**: a frame that seems to move further is left as it was
  and reported, which guards against a frame that cannot be registered (for example one
  blurred by fast movement).
- **Warp smoothness**, **Warp window** and **Maximum warp** (non-rigid only): how smooth the local
  warp is, the window it is measured over, and the largest local correction allowed.
- **Edges**: what fills the edge the movement uncovers: zero, the nearest edge value, or NaN
  (empty, which also makes the result 32-bit floating point). **Interpolation**: linear or cubic.

After a run, **Registration results** appears. **Export transforms (CSV)…** saves the shift (in
pixels and µm), rotation and the correlation with the reference before and after, for every
frame. **Apply to** moves another layer of the same size in the same way, for example labels
segmented before registering (they keep their numbers) or a channel that was not ticked; it
applies the rigid / affine part of the registration.

> **Check the result.** Play the processed layer over time (or through Z): structures should
> stay put. The status line gives the correlation with the reference before → after; the CSV
> has it per frame, and a frame marked *registered: False* was left as it was.

**Deconvolution** settings. The blur is described by the *point spread function* (PSF), the
image of a single point. The step computes it for each channel from the microscope and the
voxel size of the image, so check the voxel size is right first (Configuration shows it):

- **Objective**: **60× / 1.4 oil**, **63× / 1.4 oil** (Zeiss and Leica oil, index 1.518) or
  **20× / 0.75 air**; **Custom** uses **Numerical aperture**, **Immersion refractive index** and
  **Magnification** below.
- **Microscope**: **Confocal (point scanning)**, **Spinning disk**, **Widefield** or
  **Two-photon**.
- **Emission wavelength**: 0 takes each channel's wavelength from the file (ND2, CZI and LIF
  files give it); set it when the file does not. **Excitation wavelength**: 0 uses 30 nm below
  the emission (920 nm for two-photon).
- **Pinhole** (confocal): in Airy units, as the acquisition software shows it (usually 1).
  **Disk pinhole** and **Disk pinhole spacing** (spinning disk): 50 µm and 253 µm for a
  Yokogawa CSU-X1; check your disk's specifications. The pinhole is converted to Airy units
  with the objective's magnification, and the light that comes back through neighbouring
  pinholes is included.
- **Sample refractive index** and **Depth below coverslip**: when the sample (water 1.33,
  glycerol 1.47, mountants 1.45–1.52) does not match the immersion oil, the PSF stretches
  along Z and becomes asymmetric with depth. Give the depth of the stack's middle.
- **Measured PSF**: uses an image of beads instead of the computed PSF; the settings above are
  then not used. Image fluorescent beads smaller than the resolution (0.1–0.2 µm) with the same
  objective, pinhole and filters, as a Z stack with fine steps, and open the stack like any image.
  With the step selected in the pipeline, choose it under **Measured PSF** below the settings,
  choose the channel it was taken in (or **Every channel**), and click **Use these beads**. Beads
  that lie apart are centred and averaged; pairs and beads at the edge are left out. The status
  line gives the number of beads and the PSF's width. The PSF is adapted to the voxel size of the
  image, saved with the pipeline, and sent along in a server run. Channels without a measured PSF
  use the computed one. The channel is matched by name, or by the last word of the name.
- **Method**: **Richardson–Lucy** (Richardson 1972; Lucy 1974), the standard, with 20
  iterations by default; or **Wiener–Butterworth (fast)** (Guo et al. 2020), which reaches in 2
  iterations the sharpness Richardson–Lucy reaches in about 5. **Iterations**: 0 uses those
  defaults; more iterations make the result sharper and noisier.
- **Regularization (TV)**: total variation (Dey et al. 2006) keeps noise from being sharpened
  into speckle; try 0.001–0.005 for noisy images.
- **Background**: a camera offset taken off first. **Tile size**: 0 cuts a large volume into
  tiles automatically to fit the memory; tiles overlap, so they leave no seams.
- **Use the GPU**: runs on an NVIDIA GPU (or Apple silicon) when PyTorch, which Cellpose
  installs, finds one; otherwise on the CPU. The status line says which was used.

The step's record (in the processed layer's metadata) lists, per channel, the wavelengths,
pinhole, the PSF's size and width (FWHM), the method and where it ran.

> **Deconvolved intensities.** The total intensity is kept, and in tests on synthetic beads
> each bead's intensity stayed within 2 % of the truth (V&V VV-DEC-02). But the image is
> sharper and noisier, and a wrong PSF (wrong objective, wavelength, voxel size or
> refractive index) makes artefacts such as dark rings. Compare with the original layer
> before measuring, and measure intensities on the original where in doubt.

**Deep-learning deconvolution (RLN)** runs a Richardson–Lucy Network (Li et al. 2022) on
every Z stack: a network of about 16,000 parameters built like Richardson–Lucy (a learned
blur, a division, a learned back projection, at half and at full resolution) that does in
one pass what Richardson–Lucy does in many iterations, with less noise. It needs PyTorch
(Cellpose installs it) and Z stacks; it runs on the GPU when there is one.

A *model* is the network trained for one microscope, objective and voxel size. These come
with IBIF napari, trained on synthetic images (points, spheres, shells and filaments blurred
with the computed PSF at 520 nm emission, with camera noise):

| Model | Objective | Microscope | Voxel Z × Y × X (µm) |
|---|---|---|---|
| RLN 60x oil confocal | 60× / 1.4 oil | Confocal, pinhole 1 AU | 0.25 × 0.08 × 0.08 |
| RLN 60x oil spinning disk | 60× / 1.4 oil | Spinning disk (CSU, 50 µm pinholes) | 0.3 × 0.108 × 0.108 |
| RLN 20x air confocal | 20× / 0.75 air | Confocal, pinhole 1 AU | 0.8 × 0.2 × 0.2 |
| RLN 20x air spinning disk | 20× / 0.75 air | Spinning disk (CSU, 50 µm pinholes) | 1.0 × 0.325 × 0.325 |

Settings:

- **Model**: one of the installed models. Models you train or are given (`.npz` files) go in
  `~/.ibif-napari/restoration-models` (or a folder named in the environment variable
  `IBIF_NAPARI_RESTORATION_MODELS`); they appear in the list the next time it is opened. A
  model file holds only numbers and a description (its *card*: microscope, voxel size,
  training data and test scores), so opening one runs no code.
- **Match the model's voxel size**: when the image's voxel size differs from the model's by
  more than 10 %, the stack is resampled to the model's voxel size, restored and resampled
  back. Turn it off only to see what the model does on the image as it is.
- **Tile size** and **Use the GPU**: as for Deconvolution.

**Train a model for your microscope…** (shown when the step is selected) makes a model for another
objective, voxel size or wavelength:

1. Give it a **Model name**, the **Z step** and **Pixel size** of the images it is for, the emission
   wavelength, and the optics, as for Deconvolution. Choosing an image under **Also learn from**
   fills in the voxel size and wavelength. A PSF you measured from beads for the Deconvolution step
   is used if there is one.
2. **Dimmest** and **Brightest objects** say how many photons the images have at their peaks. The
   defaults cover most confocal images.
3. Choose where to train under **Run on**: this computer, a server, or a connected cluster job. The
   default 2,400 steps take about 25 minutes on four CPU cores and much less on a GPU.
4. Click **Train**. The model is saved in your models folder and chosen in the step.

![The window that trains a deconvolution model for a microscope](images/25_train_model.png)

The training images are synthetic, so no images of yours are needed. **Also learn from** adds pieces
of an image layer, with their Richardson–Lucy deconvolution as the target: the network then learns
what your samples look like, but it learns to copy Richardson–Lucy on them. At the end the model is
scored on synthetic structures it never saw, next to Richardson–Lucy. If it does not do better,
train it longer or use Richardson–Lucy.

**Save recipe…** writes the settings to a file, to train from a terminal or a batch job:
`ibif-napari-train-restoration recipe.json` (`--template` prints a recipe to start from,
`--images stack.tif` adds images of your own, `--out` sets the folder).

The step's record lists, per channel, the model, a fingerprint of its file (sha256), the
voxel sizes, whether the stack was resampled, and any **warnings**: a voxel size or emission
wavelength (more than 40 nm) far from the model's. Warnings also appear in the summary.

> **Network output is an estimate.** The network was trained on synthetic images; on yours it
> may sharpen differently from Richardson–Lucy and, outside what it was trained on (another
> objective, voxel size or wavelength), it may soften or distort structures. In tests it did
> not create objects where there were none, also in empty parts of large images and in
> volumes of noise only (V&V VV-DL-02). Intensities are scaled with a factor measured on
> synthetic images, so totals are only approximately kept (VV-DL-01 reports how closely);
> unlike Richardson–Lucy, the network does not conserve intensity by construction.
> **Measurements** warns when an image measured was made by this step: measure intensities
> on the raw (or Richardson–Lucy) image, and use the network's output for segmentation and
> display.

**Cellpose 3 restoration** runs the image restoration networks of Cellpose 3 (Stringer &
Pachitariu 2025). They were trained to make images easier for Cellpose to segment, not to
recover true intensities. They work plane by plane, on 2D images and on every plane of a Z stack,
on the GPU when there is one, and need Cellpose (3 or 4) installed where the step runs. Settings:

- **Task**: **denoise** removes noise, for dim or fast acquisitions; **deblur** sharpens;
  **upsample** restores detail of small, coarsely sampled cells; **one-click (denoise, deblur,
  upsample)** does all three. The result always has the size of your image: upsampled planes
  are brought back to it.
- **Trained on**: **cells (cyto3)** for cytoplasm or membrane, **nuclei** for nuclear stains, or
  **cells (cyto2)**, the older model for cells. The step treats every ticked channel the same, so
  for a nuclear and a cell channel, run it once for each.
- **Object diameter**: the typical diameter of your cells or nuclei, in pixels. **0** uses the size
  the model was trained on (30 px for cells, 17 px for nuclei); give yours when it is
  clearly different.
- **Keep the image's intensity range** (on by default): the networks work on each plane scaled
  from 0 to 1, and this scales the result back to the plane's own range (1st to 99th percentile).
  Turned off, the result stays in the 0 to 1 units.
- **Use the GPU**: as for Deconvolution.

Each model (about 26 MB) downloads the first time it is used, or beforehand with
`ibif-napari --download-models --restoration` (the models for cells (cyto3) and nuclei).

> **Segment the restored image, measure the raw one.** The result is a network's estimate: it
> can smooth away faint structures or sharpen noise into something that looks real, and each
> plane is scaled on its own, so its intensities are not comparable between planes, images
> or conditions. Compare it with the original before relying on it. **Measurements**
> warns when an image measured was made by this step: choose the raw channel there.
> Restoration is meant for images that segment poorly: Cellpose 4's `cpsam_v2` was
> itself trained to handle noise and blur, so try it on the raw image first, and keep the
> restoration only if it finds your objects better.
>
> In tests on synthetic nuclei (V&V VV-CP3-04), `cpsam_v2` found every nucleus without it, even in
> very noisy images. The `nuclei` model gained a little in very noisy images (signal-to-noise ratio 2) and
> nothing at 4 or 8, where denoising with the model trained on **nuclei** made its outlines less accurate.
> **cells (cyto3)** and **one-click** kept the outlines as good as on the raw image or better, also for
> nuclei, so try those too, and check sizes if you measure them.

#### Spectral unmixing

Dyes emit over a wide range of wavelengths, so each one is also seen in its neighbours' channels.
**Spectral unmixing** works out how much of each dye is in every pixel, from the **mixing matrix**:
how bright each dye is in each channel. It makes one new layer per dye, `<dye> [unmixed]`.

Use it on **filter channels** (tick at least two; there must be at least as many channels as
dyes) or on a **lambda stack** (tick only that layer). Put it after illumination correction and
registration, and before deconvolution or deep-learning restoration, which change intensities in
ways the matrix cannot describe.

Adding the step to the pipeline opens the **Mixing matrix** box. First set the **Camera offset**
in the step's settings, then choose where the spectra come from:

| Get spectra from | What you need | How sure it is |
|---|---|---|
| **A single-stained control** | For every dye, an image of a sample with only that dye, taken with the same laser, filters, gain and offset as your sample; for autofluorescence, an unstained sample | Best |
| **Marked regions** | A labels layer, with one label per dye painted where only that dye is | Good, if the regions are pure |
| **This image (no controls)** | The number of dyes, and for each dye some places where it is the main one | Check the result |

- **With controls**: open the control images, pick one as **Control image**, type the **Dye**'s
  name and click **Add this dye**; repeat for each dye. The brightest pixels are used, without
  saturated ones. **Background** is the darkest tenth of the control; choose *Camera offset
  only* for an unstained control, or when the sample fills the whole image. The control's
  channels are matched to yours by name.
  **Beads** work in the same way, one image per dye, even if only a few are in the field. Use beads
  that carry the dye itself, such as antibody-capture beads stained with your conjugate: beads
  dyed by their maker have their own spectrum. Beads say nothing about the sample's
  autofluorescence, so add an unstained sample as one more dye. If beads of several dyes share
  one image, mark one bead or more of each with labels and use *Marked regions* on that image:
  the matrix stays when you then tick your sample's channels.
- **With marked regions**: add a labels layer in napari, paint label 1 where only the first dye
  is, label 2 for the second, and so on, then click **Measure the regions**. Regions painted on
  one plane are enough; you can add them to dyes from controls.
- **Without controls**: set the **Number of dyes**, counting autofluorescence as one if your
  sample has it, and click **Estimate the spectra**. The program looks for the pixels whose colours
  differ the most from each other, and refines the spectra on many pixels. It cannot separate two
  dyes that are always in the same places, and it finds nothing out about a dye you did not count.

The table shows the matrix, one row per dye, 1 in the dye's brightest channel. Double-click to
rename a dye or change a value; **Add by hand** adds one to type in. Below it, the **condition number**
says how strongly the dyes overlap: 1 is not at all, and above 15 noise is strongly amplified.

> **Check estimated spectra before you measure.** On a public 32-band stack, six of eight dyes found
> without controls matched the images its authors had unmixed with their own spectra, and two did
> not. Rename the dyes, compare each unmixed image with where that dye should be, and tick **Show
> what is unexplained**. For intensities that go into a publication, use controls.

Settings:

- **Method**: *Poisson (Richardson–Lucy)* finds the most likely amounts for photon noise, which are
  never negative. *Least squares* is instant, but noise gives some negative amounts; they are
  kept, so that averages stay right. Poisson had the lower error in every test (V&V VV-UNM-01).
- **Iterations**: the most the Poisson method does; it stops when the amounts no longer change.
- **Camera offset**: the camera's reading with no light, often about 100 on sCMOS cameras and 0 on
  confocals. A wrong offset gives wrong amounts.
- **Show what is unexplained**: also makes `unexplained [unmixed]`, the signal the matrix does not
  account for. It should look like noise. Structures in it mean that a dye or autofluorescence is
  missing from the matrix.

The summary warns when dyes have nearly the same spectrum or overlap strongly, when pixels are
saturated (their amounts are wrong), when part of a channel's signal is not explained, and when a
dye is hardly above the noise: in very dim images the original channels can be more use than the
unmixed ones.

The matrix is saved with the pipeline, so **Export…** and **Import…** carry it to other images
taken with the same settings, and a protocol made from the session repeats it on every file.
Filter channels are matched by name, or by the last words of the name; the bands of a lambda
stack by their order, and their wavelengths must agree within 3 nm. Intensities may be measured
on the unmixed layers: they are in the units of the dye's brightest channel.

Other steps treat a lambda stack as one image: registration, for example, moves every band
the same way and gives one processed lambda stack.

> Lambda stacks from Zeiss were tested on a real file; those from Nikon and Leica only on files
> made for testing. If yours opens as separate channels or with wrong wavelengths, please report it.

The pipeline is saved with the workspace. **Export…** saves it as a JSON file, and
**Import…** opens one, so the same corrections can be applied to other images. A processed
layer records the steps and settings that made it (in its metadata, saved with the
workspace), and its data is saved in the workspace, as it is no longer what the microscope
file holds.

---

## 7. Segmentation: Cellpose, or threshold + watershed

The **Segmentation** section has six tabs:

- **Cellpose**: deep-learning segmentation, on this computer or on a GPU server or cluster
  (sections 7.1 to 7.5). The best choice for most cells and nuclei.
- **Threshold + watershed**: classical segmentation on this computer's CPU, with no GPU, model
  or server needed ([section 7.6](#76-threshold--watershed-segmentation-without-a-gpu)). Use it to
  test a workflow when no GPU can be reached, for bright and fairly separated objects such
  as nuclei or beads, or to compare with Cellpose.
- **StarDist**: deep-learning segmentation of star-convex (roughly round) objects such as
  nuclei, with StarDist's pretrained 2D models per plane or your own 3D model
  ([section 7.7](#77-stardist-star-convex-nuclei-in-2d-and-3d)). An optional install.
- **InstanSeg**: deep-learning segmentation of nuclei and whole cells in one run, from any number
  of channels, for example a multiplexed tissue section
  ([section 7.8](#78-instanseg-nuclei-and-whole-cells-in-one-run)). An optional install.
- **Detect + classify**: finds objects and names their class in one run. Its model finds the inner and
  outer hair cells of the cochlea
  ([section 7.9](#79-detect--classify-objects-and-their-class-in-one-run)).
- **Click to segment**: outlines the object you click on. For a few objects, for objects the other tabs do
  not find, and for repairing their results ([section 7.10](#710-click-to-segment-one-object-at-a-time)). An
  optional install.

All six make a labels layer that the other sections (Secondary objects, Measurements,
Cytometry) use in the same way. The first three can segment one channel, or the sum of several
channels ([Segmenting the sum of several channels](#segmenting-the-sum-of-several-channels));
InstanSeg takes several channels as they are, and Detect + classify the stains its model was trained on.

### 7.1 What Cellpose is

[Cellpose](https://www.cellpose.org) is a deep-learning method for segmenting cells and nuclei
(Stringer et al. 2021). Instead of thresholding brightness, a neural network trained on
many thousands of hand-annotated images predicts, for every pixel, the probability that it
is inside a cell and a *flow* pointing towards the cell's centre. Pixels whose flows lead to
the same centre become one object. This lets Cellpose separate touching cells of irregular
shape, which classical thresholding cannot do well.

The **Model** list has the models of both Cellpose versions:

| Cellpose | Models | Notes |
|---|---|---|
| 4 (installed by default) | `cpsam_v2` (default), `cpsam` | **Cellpose-SAM**, a generalist model built on the Segment Anything image encoder (Pachitariu et al. 2025). Handles most stains, sizes and noise levels without choosing a model. |
| 3 (built into IBIF napari, next to Cellpose 4) | `cyto3`, `nuclei`, `cyto2`, `cyto` | Smaller and faster than Cellpose-SAM, mainly on a CPU. `cyto3` for cells (Stringer & Pachitariu 2025), `nuclei` for nuclear stains. |
| any | your own model file | Trained with Cellpose 3 or 4 on your own annotated images (Pachitariu & Stringer 2022). Type its path in **Model** or click **…**. |

For most data, start with the default model. If it misses or merges objects in your images,
a model fine-tuned on a few of your own annotated images usually fixes it; see the Cellpose
[training documentation](https://cellpose.readthedocs.io/en/latest/train.html).

**Cellpose 3's models next to Cellpose 4.** Cellpose 4 itself cannot run Cellpose 3's models: its
networks are new. IBIF napari therefore includes a copy of Cellpose 3.1.1.3 (from 0.52.0), and
picks Cellpose 3 or 4 for you from the model you choose. There is nothing to install or
switch:

- **Built-in models**: `cyto3`, `nuclei`, `cyto2` and `cyto` are in the **Model** list after Cellpose 4's.
  Cellpose 3's specialised models `cyto2_cp3`, `tissuenet_cp3`, `livecell_cp3`, `yeast_PhC_cp3`, `yeast_BF_cp3`,
  `bact_phase_cp3`, `bact_fluor_cp3` and `deepbacs_cp3` work too: type the name in **Model**.
- **Custom models** (**…** next to **Model**): IBIF napari reads from the file whether it was trained
  with Cellpose 3 or 4, and runs it with that version.
- **Diameter**: with `cyto3`, `nuclei`, `cyto2` and `cyto`, *auto* estimates the diameter from your image. The
  other Cellpose 3 models and custom models use the size they were trained on, so give the
  diameter if your objects differ from it.
- **Everywhere Cellpose runs**: Secondary objects, protocols, batches, and servers and clusters
  that have IBIF napari 0.52.0 or later. **Run on** lists the models of the computer Cellpose
  runs on, so an older server with Cellpose 4 shows only Cellpose 4's.
- **Downloads**: `ibif-napari --download-models` fetches the four listed models
  ([section 3](#3-installing-and-starting)); otherwise each downloads the first time it is
  chosen.

The Cellpose authors note that all their models were trained on data licensed CC-BY-NC
(non-commercial); see the [Cellpose page](https://github.com/MouseLand/cellpose) before commercial use.

Typing the name of a model that cannot run is refused with the reason (Cellpose itself would
quietly use its default model instead). Cellpose 3's image restoration is a step in Processing
([section 6.1](#61-processing-correcting-the-image-before-segmenting)).

**A second environment with another Cellpose version.** You no longer need this for Cellpose 3's
models. It is still useful for a Cellpose version other than those here, for example to repeat an
older analysis exactly. If you already have a Cellpose 3 environment, it keeps working. To add
one:

```bash
conda create -n ibif-napari-cp3 python=3.11 -y
conda activate ibif-napari-cp3
conda install -y git
pip install "git+https://github.com/CU-IBIF/Napari_Cellpose"
pip install "cellpose>=3,<4"      # or the version you need, from 3.0 on
python -c "import torch; print(torch.cuda.is_available())"
```

With an NVIDIA GPU the last line should print `True`. If it prints `False`, run
`pip uninstall -y torch` in that environment and install the CUDA build from
[pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/), as for your usual
environment.

Then, in your usual IBIF napari, add it once under **Segmentation → Cellpose → Environments…**:
give it a name (e.g. *Cellpose 3*), choose the environment's folder (your conda environments are
listed; or **Browse…** to it), and click **Check and add**, which checks that IBIF napari and
Cellpose are installed there and whether its PyTorch can use the GPU. It is then listed under
**Run on** as *Cellpose 3 (environment)*: choosing it starts that environment's Cellpose on this
computer in a few seconds, and the **Model** list changes to its models. Secondary objects and
Processing use whichever is chosen, and **This computer** switches back. It runs only for this
computer (127.0.0.1, with a one-off password) and stops on **Disconnect** (**Connect** starts it
again) or when napari quits. Both environments share the GPU and its memory when both are in use.
When you update IBIF napari, update it in that environment too.

To see which Cellpose an environment has installed, run `pip show cellpose` (the built-in Cellpose 3 is always 3.1.1.3); the Cellpose tab's status line
also gives it when connected to a server.

### 7.2 Running it

![The Segmentation section after segmenting nuclei](images/05_segmentation.png)

*The Segmentation section after segmenting the nuclei (DAPI) in 3D. The result is a new
labels layer, here renamed* nuclei, *with each nucleus in its own colour.*

1. Go to the time point and position you want in **Configuration**.
2. In **Segmentation**, choose the **Image** to segment:
   - to find **nuclei**, choose the nuclear channel (e.g. DAPI) and leave
     **Nuclear channel** empty;
   - to find **whole cells**, choose a cytoplasm or membrane channel and, if you have one,
     the nuclear channel as **Nuclear channel**. Cellpose uses it as a second input,
     which helps it separate neighbouring cells;
   - or tick **Sum channels** and tick several channels, to segment their sum (see
     [below](#segmenting-the-sum-of-several-channels)).
3. Choose the **Mode**:
   - **3D (true 3D flows)** segments the stack as a volume. This is usually the best choice
     for 3D data. The **Anisotropy** (Z step ÷ XY pixel size) is filled in from the file.
   - **2D per plane, stitched** segments each Z plane on its own and joins masks on
     neighbouring planes that overlap by more than the **Stitch threshold** (intersection
     over union). It is faster and uses less memory, and suits thick Z steps where 3D
     flows have little to work with.
4. Leave **Diameter (px)** on *auto* to begin with, or enter the typical object diameter in
   XY pixels. You can measure a few objects with napari's ruler or read their size from the
   coordinates at the bottom of the window.
5. Choose **Run on**: the **Current time point / position**, or **Every time point /
   position**.
6. Tick **Use GPU** if you have one (it is ticked automatically when one is found).
7. Click **Run Cellpose**. The status line shows progress. **Cancel** stops at once.

The result is a labels layer named after the image (for example *sample DAPI cellpose T0*,
or *… cellpose all* for every time point). You
may want to rename it (double-click its name in the layer list), for example to *nuclei*.

#### Segmenting the sum of several channels

Sometimes no single channel shows the whole cell: a cytoplasm stain is dark over the
nucleus, a membrane marker is patchy, or each of several markers stains only part of the
cell. Adding the channels together often gives the best picture of the whole cell to
segment.

1. Next to **Image**, tick **Sum channels**. The drop-down turns into a list of the image
   layers, with the channel chosen so far already ticked.
2. Tick every channel to add, for example *DAPI* and *GFP*.
3. Set the other settings and **Run** as usual.

The first run adds a hidden image layer named after the channels, for example
*DAPI + GFP (sum)*, and segments it. Show it (the eye in the layer list) to see what was
segmented. Later runs with the same channels reuse it. The result is named after it, for
example *DAPI + GFP (sum) cellpose T0*.

- The sum is made pixel by pixel in 32-bit floating point (64-bit for 32-bit integer
  images), so bright pixels add up and never wrap round: two 16-bit channels at 65535 sum
  to 131070. Cellpose, StarDist and Threshold + watershed all normalise the image first,
  so the larger numbers need no other setting.
- It is worked out as it is needed (one plane at a time), so a long time series takes no
  extra memory until it is shown or segmented.
- The channels must have the same size. The first ticked channel sets the axes, the Z range
  and the anisotropy, and the summed layer sits where it does.
- Channels with very different brightness add unevenly: the brightest dominates the sum.
  If one stain swamps the others, adjust it first (for example with **Processing**) or
  leave it out.
- Untick **Sum channels** to go back to one channel; segmenting one channel works exactly
  as before.
- The sum only decides where the objects are: Measurements measure whichever channels you
  choose there.
- The experiment record notes which channels were summed, and the methods text says so.
  A protocol cannot repeat the sum yet: make protocols from runs on single channels.

### 7.3 Settings

| Setting | What it does | When to change it |
|---|---|---|
| **Model** | Which Cellpose model to use | A specialised or custom model fits your data better |
| **Mode** | 3D flows, or 2D per plane with stitching | See above |
| **Diameter (px)** | Expected object diameter in pixels; images are rescaled so objects match the size the model was trained on. *auto* uses the model's default | Objects much smaller or larger than ~30 px, or many missed / split objects |
| **Anisotropy** | Z step ÷ XY pixel size; set from the file | Only if the file's calibration is wrong |
| **Stitch threshold** | 2D mode: overlap needed to join masks on neighbouring planes | Raise if different cells are joined across Z; lower if one cell breaks into pieces |
| **Flow threshold** | Maximum allowed error of the flows of a mask (default 0.4). Higher keeps more, less accurate masks | Raise if objects are missing; lower if odd-shaped false objects appear |
| **Cell probability** | Threshold on the probability of being inside a cell (default 0). Lower gives larger and more masks | Lower for dim objects; raise if masks spill into background |
| **Min size (px)** | Masks with fewer pixels/voxels are removed | Raise to remove debris |
| **Region**, **Z planes** | Segment only part of the image (see below) | Large images, or only some cells matter |
| **Drop cells mostly outside the painted area** | Removes objects that lie mostly outside a painted region | Keep on for irregular painted regions |

The Cellpose documentation explains these settings in more depth:
[cellpose.readthedocs.io/en/latest/settings.html](https://cellpose.readthedocs.io/en/latest/settings.html).

### 7.4 Segmenting only part of the image

3D segmentation of a large volume can take minutes on a CPU. To segment only the cells you
care about:

1. Optionally set **Z planes** (for example 10 to 25).
2. Click **Draw…** next to **Region**. This adds a *region* labels layer in paint mode.
3. Paint roughly over the cells. In 2D, what you paint on one plane is copied to every plane
   of the Z range, so you see exactly the block that will be segmented. In the 3D view, the
   brush paints balls on the cells and the region keeps that 3D shape.
4. **Run Cellpose.** Only the bounding box of the region is read and segmented, and the
   result is placed over the image where it belongs.

![Painting a region to segment](images/06_region.png)

*A painted region (the shaded area). Only this part of the stack is segmented.*

You can also choose an existing labels layer, or a shapes layer with a rectangle, as the
region.

### 7.5 Checking and correcting the result

Always look at the segmentation before measuring it:

- Step through Z and compare the labels with the image. Lower the labels layer's opacity or
  tick *contour* in its layer controls to see the image underneath.
- Look for **merged** objects (two nuclei in one colour), **split** objects (one nucleus in two
  colours), **missed** objects and **false** objects in the background.
- Small fixes can be made by hand on the labels layer with napari's brush, eraser and fill
  tools (the 3D brush works in the 3D view). Pick an unused label number for new objects.
- To add a missed object without painting it, or to outline one again, click on it in the
  **Click to segment** tab ([section 7.10](#710-click-to-segment-one-object-at-a-time)).
- If errors are frequent, change the settings, try another model, or train a custom model.

### 7.6 Threshold + watershed: segmentation without a GPU

![The Threshold + watershed tab](images/16_threshold_watershed.png)

*The Threshold + watershed tab, set up for a 3D nuclear stain.*

This is the classical way of segmenting bright objects on a dark background. It runs in
seconds on any computer. The steps, in the order they are applied:

1. **Local contrast (CLAHE)**, optional. Contrast-limited adaptive histogram equalisation
   (Zuiderveld 1994) evens out bright and dim regions, so that dim objects next to bright
   ones are not lost. **clip** sets its strength (higher = more contrast, and more noise).
2. **Smoothing (px)**: a Gaussian blur, sigma in XY pixels. In a Z stack the blur in Z
   follows the voxel size. It stops noise breaking objects into pieces. Use about a tenth of
   the object diameter.
3. **Threshold**: pixels above it are object (*foreground*), the rest background.
   - **Otsu** (Otsu 1979), **Li** (Li & Tam 1998), **Triangle** (Zack et al. 1977), **Yen**
     (Yen et al. 1995) and **Mean** compute one value for the whole image from its histogram.
     Otsu suits images with roughly as much object as background; Triangle and Li suit
     sparse, small objects. **Threshold ×** scales the value: lower includes more.
   - **Local (adaptive)** compares each pixel with the mean of its neighbourhood (**block**,
     in pixels: 2 to 3 object diameters). Use it when the background is uneven, for example
     vignetting or a gradient across a tile scan. **offset** -0.05 means a pixel must be 5%
     (of the image's range) brighter than its surroundings.
   - **Manual**: a value in the image's own units. **Preview threshold** fills it with the
     automatic value, as a starting point.
4. **Fill holes** fills dark holes inside objects (for example nucleoli). In a stack this
   is done on each plane.
5. **Split touching**: thresholding alone joins objects that touch. A **watershed**
   (Beucher & Meyer 1993) cuts them apart:
   - **Distance (round objects)**, the default: each object's centre (the point farthest
     from the background) is a seed, and touching objects are cut along their narrowest
     part. Best for round nuclei.
   - **Intensity (bright centres)**: the brightest points are the seeds. For objects that are
     brighter in the middle than at their edges.
   - **None (connected components)**: every connected group of foreground pixels is one
     object. Use it for objects that never touch.

   **Diameter (px)** is the typical object diameter. Seeds closer than half of it are merged,
   which stops one elongated object being cut in two. Leave it on *auto* (the median size
   of the objects found) or set it if objects are split wrongly.
6. **Min size (px)** removes objects with fewer pixels (voxels) and **Drop objects touching
   the image border** removes cut-off objects, which would give wrong sizes.

**Mode** (Z stacks): **3D** segments the stack as a volume. **2D per plane, stitched**
segments each plane and links the objects of neighbouring planes that overlap. Use it for
stacks with only a few planes or a large Z step. **Run on**, **Region**, **Z planes** and
**Drop objects mostly outside the painted area** work as in the Cellpose tab
([section 7.4](#74-segmenting-only-part-of-the-image)).

**Tuning.** Click **Preview threshold**. A *foreground* layer shows which pixels are above
the threshold at the current time point / position, and the status line gives the
threshold and the share of foreground. Adjust smoothing and threshold until the foreground
covers the objects and little else, then click **Run**. The result is a labels layer named
*&lt;image&gt; threshold …*. Its settings are saved in the layer's metadata
(`ibif_classic`), so you can report them.

**Limits.** A threshold sees only brightness. It cannot separate objects that touch without a
narrower neck between them, or cells whose stain is uneven, textured or no brighter than the
background (membranes, cytoplasm). For those, use Cellpose or grow cells from nuclei with
Secondary objects. In the V&V suite this tab finds every separated nucleus in 2D and 3D
(F1 1.00), and splits touching nuclei that connected components merge (F1 0.97 against
0.71 in 2D) ([section 15](#15-can-i-trust-the-numbers-verification-and-validation)).

### 7.7 StarDist: star-convex nuclei in 2D and 3D

StarDist (Schmidt et al. 2018; Weigert et al. 2020) describes each object by its distance to
the edge along a set of rays from its centre, a *star-convex* shape. It suits round and
oval objects such as nuclei, and separates touching ones well. It needs TensorFlow, which is
large, so it is an optional install:

```bash
pip install "ibif-napari[stardist]"     # or: pip install stardist tensorflow
ibif-napari --download-models           # Cellpose's model and, with StarDist, 2D_versatile_fluo
```

Without it, the tab says so and its **Run** button is off.

**Getting the models.** With StarDist installed, its default model (2D_versatile_fluo, about
10 MB) is downloaded too: by `ibif-napari --download-models`, and otherwise in the background
when IBIF napari starts, if it is not on the computer yet (the StarDist tab's status line says
so; `ibif-napari --no-preload` turns this off). The other pretrained models download by
themselves the first time you use them (the status line says *Loading StarDist model…*), from
StarDist's model releases on GitHub. They are kept in Keras's model folder, `~/.keras/models/StarDist2D/<model>`
(`StarDist3D` for 3D; on Windows `C:\Users\<you>\.keras\models`, or under `KERAS_HOME` if
that is set), so each is downloaded once. To fetch them in advance, for example before working
offline or on a computer whose network is restricted:

```bash
ibif-napari --download-stardist-models                      # 2D_versatile_fluo (the default)
ibif-napari --download-stardist-models 2D_versatile_he      # one or more by name
ibif-napari --download-stardist-models all                  # every pretrained model
```

Each prints where the model was saved. **If the download is blocked** (a firewall or proxy,
or no internet), download the model by hand on another computer and use it as a model
folder:

1. Download the zip of the model you need:
   - 2D_versatile_fluo: <https://github.com/stardist/stardist-models/releases/download/v0.1/python_2D_versatile_fluo.zip>
   - 2D_versatile_he: <https://github.com/stardist/stardist-models/releases/download/v0.1/python_2D_versatile_he.zip>
   - 2D_paper_dsb2018: <https://github.com/stardist/stardist-models/releases/download/v0.1/python_2D_paper_dsb2018.zip>
   - 3D_demo: <https://github.com/stardist/stardist-models/releases/download/v0.1/python_3D_demo.zip>
2. Unzip it into a folder of its own, for example `Documents/stardist/2D_versatile_fluo`. The
   folder must hold `config.json` and `weights_best.h5` (and usually `thresholds.json`, the
   model's optimised thresholds).
3. In the StarDist tab, click **Browse…** and choose that folder; or type its path under
   **Model**. Secondary objects uses the model chosen here.

A facility can put such folders on a shared drive, or copy a whole `~/.keras/models` folder
from a computer that has downloaded them.

**GPU.** StarDist runs on TensorFlow, which uses an NVIDIA GPU by itself when it can, and the
CPU otherwise. After a model loads, the tab's status line says which (*Model '…' ready on GPU
(…)* or *on CPU*), and so does the result of each run. To use a GPU:

- **Linux** with an NVIDIA GPU: `pip install "tensorflow[and-cuda]"` in the same environment,
  then restart.
- **Windows**: TensorFlow has not supported GPUs on Windows itself since version 2.10, so
  StarDist runs on the CPU there. For a GPU, run IBIF napari under WSL2 (Windows Subsystem for
  Linux) and install as on Linux. Cellpose, which uses PyTorch, does use an NVIDIA GPU on
  Windows ([section 3](#3-installing-and-starting)).
- **Apple Silicon Macs**: TensorFlow uses the CPU; Apple's `tensorflow-metal` plugin may add the
  GPU, but it has not been tested with IBIF napari.

StarDist's 2D models are fast on a CPU for nuclei in a field of view; a GPU matters for large
stacks, many time points, and true 3D.

**3D models.** There is no general pretrained 3D model (3D_demo is trained on synthetic
data). To segment in true 3D, either train a StarDist 3D model on a few annotated stacks of
your own (StarDist's documentation and example notebooks show how; training needs a GPU to be
practical) and choose the model folder it saves (`models/<name>`, with `config.json` and
`weights_best.h5`), or use a 3D StarDist model shared by a colleague or published with a
paper, in the same form. Models in other formats (for example other frameworks in the
BioImage Model Zoo) cannot be used here; a folder without trained weights is refused. StarDist runs on this computer, in
a process of its own, so **Cancel** stops it at once.

- **Model**: a pretrained model, or a model folder (**Browse…**: a folder with `config.json`
  and the trained weights, as StarDist saves after training; 2D or 3D).
  - **2D_versatile_fluo**: fluorescent nuclei. The usual choice.
  - **2D_versatile_he**: nuclei in H&E-stained brightfield images.
  - **2D_paper_dsb2018**: nuclei, the model of the StarDist paper.
  - **3D_demo**: StarDist's only pretrained 3D model, trained on synthetic data. A
    demonstration, not for real images.
- **Z stacks**: **2D model per plane, stitched** segments every plane with a 2D model and gives
  objects on neighbouring planes that overlap by at least the **Stitch threshold** (IoU) one
  number, as Cellpose's 2D mode does. **True 3D (3D model)** needs a 3D model folder, trained
  on images like yours; the voxel size is used, and Z is rescaled when your stack's anisotropy
  differs from the one the model was trained on.
- **Probability** and **Overlap**: the object probability and overlap (non-maximum
  suppression) thresholds; *model's* uses the values optimised when the model was trained.
  Raise Probability if noise is found; raise Overlap to keep more touching objects apart.
- **Scale**: resizes the image first: above 1 for objects smaller than those the model was
  trained on, below 1 for larger ones.
- **Min size**, **Run on**, **Region**, **Z planes** and **Drop objects mostly outside the
  painted area** work as in the other tabs.

There is no general pretrained 3D model: for true 3D, train StarDist on your own stacks (see
the StarDist documentation) or use a 3D model shared for StarDist, and choose its folder. The
V&V suite checks the 2D model on synthetic nuclei, in 2D and per plane in 3D (VV-SEG-10).

### 7.8 InstanSeg: nuclei and whole cells in one run

InstanSeg (Goldsborough et al. 2024) finds nuclei and whole cells together, from any number of
fluorescence channels in any order, so it suits multiplexed images where no single channel
shows every cell. It is an optional install:

```bash
pip install "ibif-napari[instanseg]"    # installs PyTorch 2.15 or older
ibif-napari --download-models           # also InstanSeg's two models (about 35 MB)
```

**PyTorch.** InstanSeg's models are files that PyTorch 2.16 and later can no longer read, so the
install keeps PyTorch below 2.16; Cellpose works with that version too. If you use an NVIDIA GPU,
install the CUDA build of that version (see
[section 3](#3-installing-and-starting), adding `"torch<2.16"`). When PyTorch is too new, the tab
says so and its **Run** button is off.

**Getting the models.** They download in the background when IBIF napari starts, if they are not on
the computer yet (`ibif-napari --no-preload` turns this off), into `~/.ibif-napari/instanseg-models`.
If the download is blocked, download
[fluorescence_nuclei_and_cells.zip](https://github.com/instanseg/instanseg/releases/download/instanseg_models_v0.1.1/fluorescence_nuclei_and_cells.zip)
or [single_channel_nuclei.zip](https://github.com/instanseg/instanseg/releases/download/instanseg_models_v0.1.2/single_channel_nuclei.zip)
on another computer, unzip it, and choose its `instanseg.pt` with **Browse…**. The models are
under the Apache 2.0 licence.

![The InstanSeg tab: two channels ticked, cells and nuclei in one run, with the nuclei found in the nuclear channel alone](images/23_instanseg.png)

- **Channels**: tick every channel that shows the cells (nuclei, cytoplasm, membranes, markers).
  They must have the same size. The first one ticked gives the pixel size and names the result.
- **Model**: **fluorescence_nuclei_and_cells** finds both, from one or more channels;
  **single_channel_nuclei** finds nuclei in one channel, and is the better choice when you only need
  nuclei; or an InstanSeg model file of your own.
- **Find**: **Cells and nuclei** adds two layers, in which nucleus 17 is the nucleus of cell 17, so
  their measurements can be joined (two nuclei in one cell both have its number). **Whole cells**
  and **Nuclei** add one layer.
- **Nuclear channel**: finds the nuclei in this channel alone, with single_channel_nuclei, instead
  of from all the channels together. Choose it for Z stacks: a plane that cuts a cell above or below
  its nucleus shows only cytoplasm, and the combined model tends to take that for a nucleus.
- **Pixel size**: the models were trained at 0.5 µm per pixel and the image is resized to that, so
  a wrong pixel size gives poor results. *image's* uses the size in the file, shown under the box.
  Set it by hand when the file has none.
- **Detection** and **Outline**: the model's thresholds. Raise Detection when noise or debris is
  found, lower it when cells are missed; raise Outline for smaller objects.
- **Stitch threshold**, **Min size**, **Run on**, **Region**, **Z planes** and **Drop objects
  mostly outside the painted area** work as in the other tabs.

**Z stacks.** InstanSeg is 2D: planes are segmented one by one and stitched. That works well for
nuclei. Whole cells are split between planes more often: for cells in 3D, find the nuclei here, then
use **Secondary objects → Whole cells from these seeds** ([section 8](#8-secondary-objects-cells-cytoplasm-rings-rims-and-inclusions)),
which works in 3D, or use Cellpose.

**In protocols and batches.** InstanSeg is a protocol step like the others: copy it from the record or
add it in the editor, with its channels, nuclear channel and settings. It runs on this computer; a
facility server does not run it, and a cluster needs it installed there first
([section 12.5](#125-batches-on-a-gpu-server-a-cluster-or-a-workstation)). Its labels can be the
seeds of any Secondary objects step, but InstanSeg is not one of the methods inside that section.

**Noise.** On very noisy images (signal-to-noise ratio about 2) single_channel_nuclei found nothing in our
tests; fluorescence_nuclei_and_cells with **Find: Nuclei**, Cellpose, or Threshold + watershed, did.

**InstanSeg or Cellpose?** The V&V suite runs both on the same synthetic images (VV-SEG-14). On
GitHub's CPU, with Cellpose's default model (*F1* scores how many objects were found correctly; 1 is
perfect):

| Images | InstanSeg | Cellpose |
|---|---|---|
| Nuclei, 2D | F1 1.00, 0.4 s | F1 1.00, 16 s |
| Nuclei, Z stack | F1 1.00, 0.8 s | F1 1.00, 18 min |
| Nuclei, very noisy (signal-to-noise ratio 2) | F1 0.00 | F1 1.00 |
| Whole cells, 2D | F1 1.00, 0.7 s | F1 1.00, 16 s |
| Whole cells, Z stack | F1 0.70, 2 s | F1 1.00, 18 min |

In the Z stacks Cellpose ran in true 3D and InstanSeg per plane, which is part of the difference in time.
InstanSeg is far faster without a GPU; Cellpose is the safer choice for noisy images and for
whole cells in 3D. These are simple synthetic images: try both on a small region of your own.

### 7.9 Detect + classify: objects and their class in one run

The other tabs find objects, and their type is worked out afterwards in Cytometry. The networks
in this tab do both at once: they look for objects of kinds they were trained on, and give each a
class and a confidence. The model available now finds the **inner and outer hair cells** of the
cochlea: the detector of the Hair Cell Analysis Toolbox (HCAT, Buswinka et al. 2023). It cannot find
other cells. Nothing needs installing: it runs on the PyTorch that Cellpose uses.

**Getting the model.** The first run downloads its weights (420 MB) from the authors' Dropbox into
`~/.ibif-napari/detection-models`, and checks that they are the published ones. To have them
beforehand, run `ibif-napari --download-models --hair-cells`. If the download is blocked, the message
says which file to download in a browser and where to save it.

> **Licence.** The authors published the program under an open licence, but state none for the weights.
> That is why IBIF napari does not include them. Ask the authors before you pass the weights on or use
> them commercially.

![The Detect + classify tab with outer (orange) and inner (blue) hair cells found in a published image](images/25_detect.png)

*Image: Buswinka et al. 2024, [zenodo.org/records/10476880](https://zenodo.org/records/10476880), CC BY 4.0.*

1. Choose the **Bundle stain** (phalloidin or espin) and the **Cell-body stain** (MYO7A). Channels
   whose names say so are chosen for you. With one of the two set to *(none)* it still runs, but finds
   fewer cells.
2. Check the **Pixel size**. The model was trained at 0.289 µm per pixel and the image is resized to that, so
   a wrong pixel size gives poor results.
3. Choose what the boxes become (below), then **Run**.

The result is a labels layer coloured by class: **OHC** (outer) orange, **IHC** (inner) blue. An image
is run in overlapping tiles, about 0.75 s each on a CPU: 20 s for 1024 × 1024 pixels at the model's pixel
size, about 10 minutes for a whole cochlea. An NVIDIA GPU is used when there is one.

**Turn boxes into.** The model gives a *box* around the hair bundle and the top of each cell, not its
outline. Choose what to make of it:

- **Ellipse in each box** (default): right for counting, maps and distances. The size and the intensities
  you measure are the ellipse's, so do not report them as the cell's.
- **Outline inside each box**: what is bright in the box, by a threshold and a watershed. Closer to the cell
  where the cell-body stain fills it evenly. In our tests it was good on such images, ragged where neighbours
  or supporting cells are as bright, and little more than a dot where the top of the cell is dim: look at it on
  the image before measuring.
- **Name existing objects**: gives the classes to the objects of a segmentation you already have (**Objects to
  name**, Cellpose for example). Each object gets the class of the detection it overlaps most, seen from
  above; the others get none (grey). The objects keep their numbers and outlines, in a new layer. Choose this when
  you need real sizes and intensities.

**Other settings.** Lower **Min confidence** to find more cells, and more that are not there. Of two boxes
that overlap by more than **Overlap allowed**, only the surer one is kept. **Also add the boxes** adds
a shapes layer with the boxes, whose features hold the class and the confidence. **Run on**, **Region**, **Z planes**
and **Drop objects mostly outside the painted area** work as in the other tabs.

**Z stacks.** The model was trained on maximum projections, so a stack is run on its projection (of the Z
planes chosen), and each object is a column through those planes. Measure intensities on a projection instead,
or name the objects of a 3D segmentation.

**Using the classes.** Measure the layer ([section 9](#9-measurements)): its table has the columns *Hair cells
class name*, *Hair cells class* (1 outer, 2 inner, 0 none) and *Hair cells confidence*. So has the table of
objects grown from it in Secondary objects. When you open that table in **Cytometry**, the classes are already
there as a classification called *Hair cells*: colour the plot or the image by it, or make phenotypes from it with a
minimum confidence ([section 10.7](#107-classification-learning-cell-types-from-examples)).

**In protocols and batches.** It is a protocol step like the others, on this computer. A Measurements step on its
labels (or on objects grown from them) gets the class columns, and a Cytometry step can use them. A facility server does not
run it.

**How good is it?** We ran it on 82 published images from 15 labs (6,643 cells): it found 89 % of the hair cells, 92 % of
what it found were hair cells, and 98.6 % of those had the right class. It varies: half of the images scored above
F1 0.97, but 7 of 82 below 0.50. Some of these images were probably used to train it, so expect somewhat less on
yours. **Check it on a few of your own images before you rely on it**, and correct the labels by hand where needed. The V&V
suite repeats the test on ten of the images (VV-SEG-16).

### 7.10 Click to segment: one object at a time

Click on an object and a network outlines it; correct the outline with more clicks, then add the
object to a labels layer. Use it when there are only a few objects to measure, when no
other tab finds them, or to repair a segmentation: add what it missed, or outline a bad object again.

The network is Meta's Segment Anything 2, with the models that micro-sam 2 (Archit et al. 2026) trained on
microscopy images. In our tests it gave the same outlines as micro-sam 2.1 itself. It is an optional install, on
Python 3.10 or later:

```bash
pip install "ibif-napari[clicks]"
ibif-napari --download-models        # also this tab's default model (156 MB)
```

Without the second line the first click downloads the model, from Hugging Face into
`~/.ibif-napari/click-models`. The models are under the MIT licence. If you use an NVIDIA GPU, check afterwards that
PyTorch still sees it ([section 3](#3-installing-and-starting)).

![The Click to segment tab: four inner hair cells added, and an outer one separated from its neighbour with a second click](images/26_clicks.png)

*Image: Buswinka et al. 2024, [zenodo.org/records/10476880](https://zenodo.org/records/10476880), CC BY 4.0.*

1. Choose the **Image** (one channel) and press **Start clicking**. Two layers appear: *clicks*, and *object being
   clicked*, which shows the outline.
2. **Click on an object** in the 2D view, near its middle. Dragging still moves the image.
3. **Correct it.** Click on a part that is missing, or hold **Shift** and click on a part that does not belong.
   **Undo click** (Backspace) takes the last click back; **Clear clicks** (Escape) starts over.
4. In a Z stack, press **Follow through Z** to find the object on the planes above and below. Then look at those
   planes: a click on any of them corrects the object and follows it again. Without this step only the planes you
   clicked on are outlined.
5. Press **Add object** (Enter), and click on the next one.

The keys work while the *clicks* layer is selected, which it is after each object you add. **Stop
clicking** removes the two extra layers.

- **Model**: *small and fast* is the one to use without a GPU. The *large* one is more accurate on average,
  according to its authors.
- **Add objects to**: a new layer, or an existing labels layer with the same pixel size, such as a Cellpose
  result. Each object gets the next free number. To replace a bad object, first remove it with napari's fill
  tool and label 0. Ctrl+Z on the labels layer undoes an added object.
- **Where it meets another**: whether pixels that already belong to an object stay with it.
- **Look at (px)**: the network sees a square around the click, 768 pixels wide unless you change it. The
  size also tells it what counts as an object: with 256 it may pick the top of a cell, with 768 the whole
  cell. Enlarge it when the tab says that the object runs out of the area looked at.

**Touching cells.** One click can take in a neighbour of the same brightness. In the picture, a click on
an outer hair cell first outlined all three cells of its column; one Shift-click on the next cell separated it. For
other columns it took two.

**How long it takes.** On a 4-core CPU, with the small model: 1 to 2 s for the first click in a part of
the image, then less than 0.1 s per click, and 1 to 2 s per plane to follow an object through Z. The large model took
about 7 s for a first click. A GPU should be much faster; we have not timed it.

**How good is it?** On the V&V suite's synthetic images (VV-SEG-17), with the small model (*IoU* is the overlap with the
true object; 1 is perfect):

| Objects | One click | After up to two corrections |
|---|---|---|
| Nuclei, 2D | mean IoU 0.86 | 0.94 |
| Whole cells, 2D | 0.96 | 0.97 |
| Nuclei, followed through Z | 0.82 | not tested |

**Record and protocols.** The experiment record notes the image, the model and how many objects were added, and
the methods text says so. Clicking is work by hand, so a protocol cannot repeat it: a protocol made from a
segmentation you added objects to uses the segmentation without them, and says so.

---

## 8. Secondary objects: cells, cytoplasm, rings, rims and inclusions

The **Secondary objects** section makes new objects from a first segmentation, usually
nuclei. **Every new object keeps the number of the object it came from**, so measurements of
nucleus 17, cell 17 and cytoplasm 17 can be joined. All distances are in µm, using the real
voxel size, so 3D stacks are handled correctly.

![Whole cells grown from the nuclei](images/07_secondary.png)

*Whole cells (outlines) grown from the segmented nuclei (filled) in the membrane channel, with
the default Otsu foreground and a 3 µm maximum distance.*

Choose the **Objects** to start from (for example *nuclei*) and what to **Make**:

| Method | Result | Typical use |
|---|---|---|
| **Expand (dilate)** | Each object grown by a **Distance**. Where two objects meet, each pixel goes to the nearer one, so neighbours never merge. | An approximate cell around each nucleus when there is no cell stain |
| **Ring around each object** | A band starting a **Gap** from the edge, of a given **Width** | Perinuclear signal, for example nuclear-to-cytoplasmic translocation |
| **Rim inside each object** | The band just inside the edge, of a given **Width** | Nuclear envelope or membrane-associated signal |
| **Whole cells from these seeds** | Each seed grown into its cell in a cell-stain channel, or cells found by the Segmentation tab's Cellpose or StarDist model and matched to their seeds | Whole cells from a membrane or cytoplasm stain |
| **Structures inside each object** | Spots, filaments or bright regions found in a channel, inside each object. All the pieces inside object 17 together are object 17 | Vesicles in the cytoplasm, nucleoli in nuclei, mitochondria, cytoskeleton |
| **Combine with another layer (AND, OR, NOT, XOR)** | The objects combined with a second labels layer by a logic operator (section 8.1) | Cells NOT nuclei, nuclei AND a marker, the union of two segmentations |

**Whole cells from these seeds** is the most powerful option. Its settings:

- **Cell channels**: the channel(s) that show the whole cells. If you tick several, each is
  scaled to 0–1 and they are averaged, so a dim and a bright stain count equally.
- **Channel shows**:
  - **Membranes (bright cell borders)**: a seeded watershed on the image. Each cell grows
    from its nucleus until it meets a bright border. In a membrane stain the inside of a
    cell is often as dark as the background, so a dark area counts as cell when it touches
    a nucleus. Dark areas that touch no nucleus (the background, or a lumen) are outside
    the cells; the cells and the outside meet on the membrane, and each cell keeps its own
    membrane. The result therefore depends little on the threshold.
  - **Cytoplasm (bright cell interior)**: a compact watershed on the image gradient, which
    stops where the brightness changes (the cell edge). The nucleus, often dark in a
    cytoplasm stain, is first filled in with the surrounding brightness.
  - **Distance only (ignore intensity)**: every foreground pixel goes to the nearest seed.
- **Foreground**: which pixels count as cell, from an automatic threshold of the channel:
  **Otsu** (Otsu 1979), **Li** (minimum cross-entropy; Li & Tam 1998), **Triangle**
  (Zack et al. 1977), a **Manual** value, or **None (whole image)**. **Threshold ×**
  multiplies the automatic threshold; lower values give larger cells.
- **Max distance**: the furthest a cell may reach from its seed, which stops cells running
  into empty space.
- **Smoothing**: a Gaussian blur (µm) before thresholding, which reduces noise.
- **Also add cytoplasm (cell minus seed)**: also makes a cytoplasm layer.
- **Cells by**: **Intensity + watershed** (the default) grows the cells as described above.
  **Cellpose** or **StarDist** instead runs the model chosen in **Segmentation → Cellpose** or
  **Segmentation → StarDist** on the cell channel(s), with **all** that tab's settings
  (diameter, thresholds, Z stack mode, minimum size; the anisotropy comes from the seeds' voxel
  size), and for Cellpose on the computer that tab runs on. So any model you can load there,
  pretrained (for example `cyto3` or `cpsam`) or trained on your own cells, makes the
  secondary objects; choose and check the model in the Segmentation tab first. Each cell the
  model finds goes to the seed it covers most and takes that seed's number; a cell over no
  seed is dropped, and when a seed's cell was split in two only the part covering more of it
  is kept. **Seed covered** is the share of a seed a cell must cover to count (*any pixel*
  by default). Seed pixels that the model left out of its cell are added to it, so cytoplasm
  is always cell minus seed. The status line says how many seeds got no cell. The
  channel, threshold, smoothing and distance settings above do not apply. Cellpose enlarges
  the whole channel to its diameter: if that would need more memory than half of what is
  free, the run stops and says what to change (a larger diameter, or per plane in a Z stack).

Click **Make objects**. The new layers are named after the seeds, for example *nuclei cells*
and *nuclei cytoplasm*.

> **Check the result.** Look at the cells layer as outlines (*contour* in its layer
> controls) over the cell channel. If a cell's membrane has a gap, the dark background
> outside is joined to the dark inside of that cell, and the cell runs out into the
> background. Increasing **Smoothing** or lowering **Threshold ×** closes small gaps, and a
> **Max distance** of about the distance from the nucleus edge to the membrane limits the
> damage.

### Structures inside each object

**Structures inside each object** finds vesicles, puncta, nucleoli, filaments or membranous
organelles inside the objects you choose. We call these structures **inclusions**. **All the
inclusions inside an object together form one object with that object's number**: the twelve
vesicles inside cytoplasm 17 are one object, numbered 17. They therefore join nucleus 17,
cell 17 and cytoplasm 17 in the Measurements table, and its `inclusions` column still says
how many there were.

This builds a hierarchy. For example, to find vesicles in the cytosol only:

1. Segment the **nuclei** (section 7).
2. Make **Whole cells from these seeds** from the nuclei, with **Also add cytoplasm**
   ticked. This gives *nuclei cells* and *nuclei cytoplasm* (cell minus nucleus).
3. Choose *nuclei cytoplasm* as **Objects**, make **Structures inside each object** in the
   vesicle channel, and you get *nuclei cytoplasm spots*: the vesicles of each cell,
   numbered like the cell.
4. For nucleoli, choose *nuclei* as **Objects** instead.

Its settings:

- **Channels**: the channel(s) that show the structures (several are scaled to 0–1 and
  averaged).
- **Find**:
  - **Spots (vesicles, puncta, nucleoli)**: small blobs. The local background (the channel
    blurred over **Size**) is subtracted first, so dim and bright parts of a cell are treated
    alike. Set **Size** to about the diameter of the largest spot.
  - **Filaments (thin lines)**: a ridge filter (Sato et al. 1998) that responds to lines
    about **Size** wide. With Z steps at least twice the pixel size it works plane by plane.
  - **Regions (organelles, any brighter area)**: the smoothed intensity is thresholded as it
    is, for structures larger than spots, such as membranous organelles.
- **Method** (Spots and Regions). Cellpose and StarDist use the model chosen in the
  Segmentation section (**Segmentation → Cellpose** or **Segmentation → StarDist**; the lines
  **Cellpose** and **StarDist** say which), so any model you can load there, pretrained or
  your own, finds the structures:
  - **Intensity + watershed** (the default): the background subtraction, threshold and
    watershed described here, on this computer's CPU.
  - **StarDist** (Spots and Regions; needs the optional install, section 7.7): StarDist finds
    round structures such as nucleoli, lipid droplets or larger vesicles. As for Cellpose, it
    is shown only the objects (cut out with a margin of the **Object diameter**, the rest set to
    background), and each structure goes to the object that holds most of it. The model is the
    one chosen in **Segmentation → StarDist** (pretrained, or a folder of a model trained on
    your structures, which gives the best results); set **StarDist probability** and **StarDist scale** (above 1 for
    structures smaller than the model's training objects: 2D_versatile_fluo was trained on
    nuclei; in the V&V suite, spots about 9 pixels across were found best at a scale of 2).
    **StarDist in 3D**: per plane and stitched, or true 3D with a 3D model.
  - **Cellpose** (Spots and Regions): Cellpose finds the spots or regions, with the model and on the computer set in
    **Segmentation → Cellpose** (this computer, a facility server or a cluster; the line
    **Cellpose** says which). **Spot diameter** is the typical spot diameter;
    **Probability threshold** lower finds more (dimmer) spots. Cellpose is shown only the
    objects: each is cut out with a margin of about a spot's width, everything farther away
    is replaced by flat background, and when the objects are scattered the pieces are packed
    side by side into one smaller image. Each spot goes to the object that holds most of it
    and is cut to that object; one with more than **Outside the object** of its area outside
    is dropped. **Cellpose in 3D** (Z stacks): **2D per plane, stitched** (the default) or
    **True 3D**. Cellpose enlarges the image until objects are about 30 pixels across, so
    spots a few pixels wide make it work on an image many times larger than for nuclei; true
    3D also stretches Z by the anisotropy and runs along all three axes, which for spots can
    take a hundred times longer than per plane. **Cellpose scaling**: **Enlarge to the spot
    diameter** (the default) enlarges the image by 30 ÷ (spot diameter in pixels), for example
    6× for 1 µm spots at 0.2 µm pixels; **No rescaling (faster)** runs Cellpose at the image's
    own size, as the Segmentation tab does with an automatic diameter, which is many times
    faster but may miss spots much smaller than 30 pixels: compare the two on a few cells.
    The status line says how many million voxels Cellpose will work on before it starts. When
    that would need more memory than half of what is free (Cellpose keeps its flows for the
    whole enlarged image), the objects are given to Cellpose in groups that each fit, and the
    status line says *part 1 of n*; the spots are the same. If one object alone does not fit,
    the run stops and says so: choose per plane, No rescaling or a larger spot diameter. On a
    server with more memory, set the environment variable `IBIF_CELLPOSE_MEMORY_GB` to the
    GiB one Cellpose call may use. The threshold, smoothing and split settings
    do not apply. The option is greyed out, with the reason in its tooltip, when Cellpose
    cannot run (not installed here and no server chosen, or a cluster not connected).
    **Make objects** becomes **Cancel** while Cellpose runs. Cellpose's built-in models
    are trained on cells and nuclei; check the result on your spots.
- **Darker than their surroundings**: look for dark structures instead, for example
  nucleoli, which are holes in a DNA (DAPI or Hoechst) stain.
- **Foreground**: the threshold (Otsu, Li, Triangle or Manual; **None** is not allowed here).
  It is computed from the pixels inside all the objects together. **Threshold ×** multiplies
  it: lower finds more.
- **Threshold each object on its own**: one threshold per object, better when cells differ
  in brightness. An automatic threshold always splits an object in two, though, so an object
  with no structures still gets some. Use it only when every object has structures, or
  check the result.
- **Smallest inclusion**: inclusions smaller than this area or volume are dropped (noise).
- **Split touching** (Spots and Regions): how inclusions that touch are told apart.
  - **Watershed (distance)** (the default): a seeded watershed of the distance to the
    inclusion's edge (as in Segmentation → Threshold + watershed) cuts touching round
    inclusions along their neck, in 2D and in 3D (using the real voxel size).
  - **Watershed (intensity)**: one inclusion per bright centre, for spots that are
    brightest in the middle.
  - **None (each connected piece)**: touching inclusions count as one (the behaviour before
    version 0.33).
- **Inclusion diameter**: the typical diameter of an inclusion. Seeds closer than half of
  it are one inclusion; raise it if single inclusions are cut in two. **auto** uses the
  median size of the connected pieces.
- **Smoothing**: a Gaussian blur before thresholding. For small spots keep it well below
  their size (for example 0.1 µm for spots 1 µm across): a blur as large as the spots joins
  neighbouring spots before they can be split.

Two layers are made, named after the objects and what was found:

- *nuclei cytoplasm spots*: every inclusion has the number of the object it is in, as
  described above. Its `inclusions` column in the Measurements counts the inclusions of each
  object, after splitting touching ones.
- *nuclei cytoplasm spots inclusions*: every inclusion has its own number (1, 2, 3…). Its
  Measurements table has one row per inclusion, with a `parent` column: the number of the
  object it is in. It is not joined into **All objects**, whose rows are matched by number.

Rename them in the layer list if you like (for example *vesicles*): the panels' lists and the
links between the layers follow the new names, so the counts and the `parent` column stay
right. (Before version 0.38.4 a renamed layer stayed under its old name in the Measurements
list and could not be measured; update, or measure before renaming.)

> **Check the result.** Show the structures over their channel. If noise is found, raise
> **Threshold ×**, **Smoothing** or **Smallest inclusion**; if structures are missed, lower
> **Threshold ×** or try another threshold (Triangle often suits a few small bright spots).
> If touching spots are still counted as one, lower **Smoothing** or **Inclusion diameter**;
> if single spots are cut in two, raise **Inclusion diameter**.

*Background.* The watershed transform (Vincent & Soille 1991) treats the image as a landscape
and floods it from the seeds; cells meet where the floods meet. Growing cells from nuclei in
this way follows CellProfiler's *IdentifySecondaryObjects* (Jones et al. 2005; Stirling et al.
2021). The compact watershed (Neubert & Protzel 2014) adds a small penalty for distance from
the seed, so noise cannot let one cell flood its neighbour.

### 8.1 Combining two segmentations: AND, OR, NOT, XOR

**Combine with another layer (AND, OR, NOT, XOR)** makes new objects from two labels layers
on the same grid (same size, pixel size and position): the **Objects** (the *first* layer)
and the **Second layer**. Choose the **Operation**:

| Operation | Pixels | Whole objects |
|---|---|---|
| **AND: where both are** | The pixels in both layers | The first layer's objects that overlap the second layer |
| **OR: where either is** | The pixels in either layer | All the first layer's objects, plus the second layer's objects that overlap none of them |
| **NOT: first without the second** | The first layer's pixels that are not in the second (first minus second) | The first layer's objects that do not overlap the second layer |
| **XOR: where only one is** | The pixels in exactly one of the layers | The objects of either layer that overlap nothing in the other |

**Apply to** chooses the column. **Pixels** combines the layers pixel by pixel, so objects can
be cut: *cells NOT nuclei* is the cytoplasm, and *nuclei AND a thresholded marker* is the
marker-positive part of each nucleus. **Whole objects (keep or drop each)** keeps every object
as it is, or drops it, by whether it overlaps the other layer: *nuclei AND marker* (whole
objects) gives the marker-positive nuclei, *nuclei NOT marker* the negative ones. **Overlap
needed** sets how much of an object must lie in the other layer for it to count (as a share of
the object's own size; **any pixel** by default).

To swap the two layers (for example *nuclei NOT cells* instead of *cells NOT nuclei*), choose
the other layer as **Objects**.

**Numbering.** Where the first layer is, the result takes the first layer's object, so it keeps
its number and is a **secondary object** of the first layer (cell 17 NOT nucleus 17 is still
17, and joins them in the Measurements). Pixels that come only from the second layer (OR and
XOR) are numbered by **Numbering**:

- **Same numbers in both (related layers)**: they keep the second layer's numbers. Right when
  both layers number the same objects, such as nuclei and the cells grown from them (nucleus
  17 OR cell 17 is 17).
- **First layer's; new ones for the second's**: the second layer's objects are numbered after
  the first layer's largest number, so unrelated objects (for example from two different
  segmentations) never merge.
- **New: each piece 1…N (new primary objects)**: every connected piece of the result gets its
  own number. The result is a new **primary object**, linked to neither layer by number; use it
  as **Objects** for further secondary objects. An object that the operation cuts in two
  becomes two objects.
- **Automatic** (the default) chooses **Same numbers** when most of the pixels the two layers
  share carry the same number in both, and **First layer's; new ones** otherwise. The status
  line says which was used.

The new layer is named after the operation, for example *nuclei cells NOT nuclei* or
*nuclei AND marker (whole objects)*, and records the operation and its settings in its
metadata. In a time lapse or with several positions, each time point / position is combined
on its own.

---

## 9. Measurements

The **Measurements** section measures every object.

![The Measurements section with the joined table](images/08_measurements.png)

*The Measurements table. Nuclei, cells and cytoplasm with the same number are joined into one
row. Click a column header to sort; click a row to go to that object.*

1. Tick the **Objects** layers to measure (for example nuclei, cells and cytoplasm) and the
   **Channels**.
2. Click **Measure**. Every time point and position of the labels layers is measured. With
   **Summarise the inclusions inside each object** ticked (the default), every objects layer
   also gets summary columns of the inclusions inside its objects (count, size, the fraction
   they cover, intensities; see the table below), from each layer of inclusions numbered one
   by one (*… inclusions*, made by Secondary objects → Structures inside each object) on the
   same pixel grid, ticked or not. An inclusion counts for the object that holds most of it, so
   vesicles found in the cytoplasm are summarised in the cells (and nuclei, cytoplasm…) too, and
   the summaries join the **All objects** table and Cytometry like any other measurement. Tables
   are named after the layers when they are measured: after renaming a layer, measure again to
   have its new name in the tables, and in Cytometry choose the new table with **Use these
   objects**.
3. **Show** chooses the table: one per objects layer, plus **All objects (one row per
   label)**, which joins objects with the same number into one row. Its columns are
   prefixed with the layer name, for example `nuclei: DAPI mean`.
4. **Save table…** writes the shown table as CSV or Excel; **Save all tables…** saves them
   all to a folder.

For each object (and time point / position) the table has:

| Column | Meaning |
|---|---|
| `T`, `P`, `label` | Time point, position and object number |
| `voxels` | Number of pixels (2D) or voxels (3D) |
| `volume (µm³)` / `area (µm²)` | Voxel count × voxel volume (pixel area in 2D) |
| `equivalent diameter (µm)` | Diameter of the sphere (3D) or disc (2D) with the same volume or area |
| `centroid Z / Y / X (µm)` | Centre of the object, in the image's coordinates |
| `<channel> mean`, `median`, `min`, `max`, `std` | Intensity statistics of the object's voxels in each channel |
| `<channel> sum` | Integrated intensity (sum over the object's voxels) |
| `parent` | Layers of inclusions numbered one by one (*… inclusions*) only: the number of the object each inclusion is in |
| `inclusions` | Layers from **Structures inside each object** only: the number of separate inclusions (e.g. vesicles) that make up the object. Called `pieces` before version 0.33; older workspaces are renamed when they open |
| `<inclusions> count` | With **Summarise the inclusions inside each object**: how many inclusions of the layer `<inclusions>` (e.g. *vesicles*) lie in the object; 0 when none |
| `<inclusions> mean / median / sd / total area (µm²)` (volume in 3D) | The size of those inclusions: average, median, spread (needs two or more) and total |
| `<inclusions> area fraction` (volume in 3D) | The share of the object they cover: their total size divided by the object's |
| `<inclusions> <channel> mean`, `<inclusions> <channel> total` | Per channel: the average of their mean intensities, and their integrated intensity (the sum of their sums) |

**Interpreting intensities.** Intensity measurements are only as good as the acquisition
(Waters 2009):

- **Mean** intensity reflects concentration; **sum** (integrated) intensity reflects total
  amount, and scales with object size.
- Values are raw camera or detector counts and include the **background** (camera offset
  and out-of-focus light). Subtract a background measured in an empty region, or compare
  only images acquired identically.
- **Saturated** pixels (at the detector's maximum, e.g. 4095 or 65535) make measurements
  wrong. Check the `max` column.
- Compare intensities only between images taken with the **same** microscope settings
  (laser power, gain, exposure, objective).
- In 3D, objects deep in tissue look dimmer because of scattering and absorption.

---

## 10. Cytometry: gating, phenotypes and clustering

The **Cytometry** section turns measured objects into cell types, in the same way as flow
cytometry but on the image. You can gate objects on a scatter plot or on the image, build a
**hierarchy of phenotypes** (for example *T cell > CD8 T cell*), find types by clustering, and
show every type back on the image. The analysis is done by
[vtea-core](https://github.com/winfrees/vtea-python), the Python library of VTEA
(Volumetric Tissue Exploration and Analysis; Winfree et al. 2017), whose integrated
cytometry, with machine-learning classification and neighbourhood analysis of large imaging
datasets, is described in Winfree et al. 2023. More detail is in
[docs/cytometry.md](https://github.com/CU-IBIF/Napari_Cellpose/blob/main/docs/cytometry.md).

### 10.1 Choosing the objects

1. Measure the objects first ([section 9](#9-measurements)), including the marker channels.
2. Open **Cytometry**. The objects you measured are already chosen: **Objects** is the
   measurement table (the joined *All objects* table when you measured several layers) and
   **Segmented in** the labels layer (segmentation) they are in. The panel says how many objects
   there are and which size and intensity measurements they have, and warns when the table's
   objects are not in that layer. To analyse another table, choose it and click
   **Use these objects**. Measuring the objects in use again updates them; gates, phenotypes
   and clusterings are kept. Classes that came with the objects (Segmentation → Detect + classify) are
   there from the start, as a classification.
3. Click **Open Cytometry workbench**. The workbench is a separate window, so the plot can be
   large next to the image.

### 10.2 Gating

![The Cytometry workbench, Gating tab](images/09_workbench_gating.png)

*The Gating tab: CD3 against CD8 mean intensity for every cell, coloured by phenotype, with
the gates and the phenotype hierarchy on the right.*

- **Show** chooses which objects are plotted: all of them, a gate, an image gate or a
  phenotype. A new gate is drawn **within** the shown objects, which is how subgates are
  made (for example *CD8+* within *CD3+*).
- **X** and **Y** can be any measurement, on a **linear**, **log10** or **asinh** scale. asinh
  (inverse hyperbolic sine) of x/150 behaves like a logarithm for bright objects but keeps
  zero and negative values. It is the usual transform for mass and imaging cytometry
  (Bendall et al. 2011).
- **Colour** the points by population, by phenotype or by any measurement.
- **Rectangle gate**, **Polygon gate** and **Lasso gate**: draw on the plot, then name the
  gate. For a polygon, click its corners and click the first corner again to close it.
- **Gate on image…** lets you paint a region on the image instead (for example a tumour
  region). A labels layer, *Cytometry image gate*, is added and selected for painting with the
  same brush as the segmentation region (brush size and eraser in the layer controls; in the
  3D view the brush paints balls). Paint over the objects, click **Make image gate** and name
  it. An object is inside when its centre is on a painted pixel; a region painted in 2D counts
  on every Z plane. Delete the layer to cancel.
- Objects in an image gate are **ringed** on the plot in the gate's colour. Select a gate and
  click **Colour…** to change its colour; **Points > Ring objects in image gates** turns the
  rings off.
- Click a point to go to that object in the viewer.
- **Points** (on the plot's toolbar, or right-click the plot) sets the **size**, **style**
  (dot, square, diamond, triangle, plus, cross, pixel) and **opacity** of the points. Small,
  semi-transparent points show where dense populations overlap; large ones suit a few hundred
  objects. **Size > Custom size…** sets a diameter in pt; **Size by a measurement…** makes
  each point's size follow a measurement such as volume.
- As soon as a gate is drawn (on the plot or the image) its objects are coloured on their
  segmented pixels in the image, in a layer named after them (e.g. *cells selection*).
  Selecting a gate in the **Gates** list shows that gate instead. **Ctrl-click** (or
  Shift-click) to select **several gates**: each is shown in its own colour, and objects in
  more than one of them in white; the status line gives the counts. **Delete** removes every
  selected gate; **Make phenotype…** and **Rename…** work on one.
- **Double-click a gate** (or select it and click **Plot as drawn**) to go back to the plot it
  was drawn on: the same X and Y measurements and scales, and the objects it was drawn within
  (its parent gate, or the phenotype it was limited to). Useful for checking or adjusting a
  gating strategy step by step.
- **Gallery…** (also: right-click a gate or phenotype) shows thumbnails of the cells in a gate
  or phenotype, so you can see what a gate actually selected. Choose up to three image layers
  under **Channels**, each in its own colour; every thumbnail uses the layer's contrast from
  the viewer, so they can be compared. Each cell is outlined in the gate's colour (tick
  **Outline** off, or pick another colour; **Fill** tints the cell). With *Follow the lists*
  ticked, the gallery shows whichever gate or phenotype you select. **Show** sets how many
  (the first ones, or a **Random** sample), **Size** and **Around** the thumbnail size and how
  much of the image around each cell. Hover a thumbnail to enlarge it; click it to go to the
  cell in the viewer. To collect training examples, select thumbnails (Ctrl- or Shift-click),
  type or choose a class under **Label as** and click **Selected** (or **All shown**); they
  join the training set of the Training workbench (section 10.7).

The workbench opens as large as fits on your screen, with a 4:3 plot and the gate and
phenotype lists beside it at about half the plot's width. Drag the divider between them to
change that; the plot keeps its 4:3 shape.

Set gates using controls: draw the *negative* gate on cells or regions known to lack the
marker, and use fluorescence-minus-one or secondary-only controls to decide where
*positive* starts. Guidelines from flow cytometry apply (Maecker et al. 2012).

### 10.3 Phenotypes

A **phenotype** is a named kind of object (a cell type), defined by a **rule** over the
object table. A rule can use anything in the table: plot gates, image gates, cluster
numbers and every measurement, and combine them freely.

Select a gate and click **Make phenotype…** to turn it into a phenotype, choosing the
phenotype it belongs **within**. Or click **Add…** and write a rule, for example:

- `` `gate: CD3+` AND NOT `gate: CD4+` ``: a plot gate and not another
- `` `image gate: tumour` AND `gate: CD8+` ``: CD8+ cells inside a region drawn on the image
- `` `Clustering 1 cluster` == 2 & `cells: sample Alexa647 mean` < 100 ``: cluster 2, but dim
  for Alexa 647
- `` `Clustering 1 cluster` in [3, 7] ``: clusters 3 and 7 together
- `` 50 <= `cells: sample CD8 mean` <= 150 ``: a range

How to write a rule:

- **Columns.** Write a column's name in `` `backticks` `` or in quotes when it has spaces or
  symbols (`'cells: sample CD8 mean'` works too). You do not have to type the full name: a gate
  can be given by its own name (`'CD3+'` for `` `gate: CD3+` ``), and a measurement by its
  heat-map label (`'Cell Alexa647 mean'`) or by words that only one column contains
  (`'CD4 mean'`). When several columns fit, as `'Alexa647'` does for its mean, median, cells and
  nuclei columns, the dialog lists them so you can pick. The rule is stored with the exact
  names.
- **Conditions**: `==`, `!=`, `<`, `<=`, `>`, `>=`, `in [3, 7]`, and ranges `50 <= x <= 150`. A gate
  on its own means "in the gate".
- **Combining**: `AND`, `OR`, `NOT`, `XOR` (or `&`, `|`, `~`, `^`), with brackets.
- **Insert a column…** lists what a rule can use, grouped into gates, image gates, clusters
  and measurements; the buttons below it insert the operators.
- **Check** shows, as you type, how many objects the rule selects (and how many of them are in
  the parent), the rule as it will be stored, or what is wrong. **OK** works once the rule
  can be read.

Phenotypes at the same level are **exclusive**: an object goes to the first phenotype (from
the top) whose rule it matches, so the order you add them in matters. A phenotype with an
empty rule is "the rest of its parent" (for example *Other T*). The tree shows each
phenotype's number of objects and its percentage of the parent, and notes objects that a
rule matched but an earlier sibling had already claimed.

Selecting a phenotype in the workbench's list shows its objects on the image, as selecting a
gate does; **Ctrl-click** (or Shift-click) selects several, each in its own colour (objects in
more than one in white).

**Show phenotypes on image** (in the panel; **Show on image** in the workbench) colours every
object by its phenotype; **Level** chooses the level of the hierarchy. **Export…** writes every
object with its gates, phenotype and phenotype path, as CSV or Excel.

![Phenotypes shown on the image](images/10_phenotypes_image.png)

*Every cell coloured by its phenotype: CD8 T cells, other T cells and non-T cells.*

### 10.4 Clustering: finding cell types without gates

When there are many markers, or you do not know in advance which types are present,
*clustering* groups objects with similar measurements. The workbench's **Clustering** tab
does this:

![The Clustering tab](images/11_workbench_clustering.png)

*The Clustering tab after a Leiden clustering of CD3 and CD8 mean intensities, with a UMAP map.
The heat map shows each cluster's average of each marker, and the table lists the markers that
distinguish them. The three clusters match the gated populations: CD3⁻CD8⁻ (non-T), CD3⁺
(other T) and CD3⁺CD8⁺ (CD8 T). Type a name under* Phenotype *and click* Make phenotypes
*to use them.*

- **Objects**: all, a gate or a phenotype. Clustering within a phenotype splits it further,
  so you can work from coarse to fine.
- **Features**: the measurements to cluster on. **Intensities** ticks the mean intensity of
  every channel. Choose markers that distinguish cell types; leave out size and position
  unless they matter.
- **asinh(x/150) first** compresses bright intensities; **Scaling** puts all features on
  one scale (z-score, robust median/IQR, min–max, or none), so that a bright marker does
  not dominate a dim one.
- **Map**: a 2D picture of the data for looking at it. **PCA** (principal component analysis)
  is linear and fast; **UMAP** (McInnes et al. 2018) and **t-SNE** (van der Maaten & Hinton
  2008) preserve local neighbourhoods and separate groups well. Distances and cluster
  sizes on UMAP and t-SNE maps are not meaningful; use them for looking, not measuring.
- **Clustering**:
  - **Leiden** (Traag et al. 2019) and **Louvain** (Blondel et al. 2008) find communities in
    a graph that joins each object to its nearest **Neighbours**, as PhenoGraph does
    (Levine et al. 2015). They choose the number of clusters themselves; higher
    **Resolution** gives more, smaller clusters.
  - **k-means** (Lloyd 1982) and **Gaussian mixture** make **k** clusters.
  - **k-means, best k** tries 2…k and keeps the best by the Bayesian information criterion
    (BIC; Schwarz 1978).
- **Seed**: the same seed gives the same result, which makes a run reproducible.
- **Reproducible map (slower)**, for UMAP. Ticked, the same seed gives exactly the same map,
  but UMAP then runs on a single core. Unticked (the default), it uses every core, several
  times faster (on 50,000 objects and 4 cores, 10 s instead of 46 s), and the layout of the
  map varies a little from run to run. The clusters do not depend on it. Tick it for a
  figure you need to reproduce exactly.

Click **Run**. The status line gives the time the run took. The results show a heat map (the z-score of each feature's mean in each
cluster) and a table of each cluster's size and markers (for example *CD3 mean+ CD8
mean+*). Type a **phenotype name** next to clusters and click **Make phenotypes**; clusters
given the same name are merged. **Plot the map** puts the map on the Gating tab, where you
can gate on it, and **Show clusters on image** colours the objects by cluster.

Long feature names are shortened on the heat map and in the markers so that they fit: the
text every name shares (usually the file name) is dropped, the objects' layer and the
statistic are abbreviated, and a long dye name keeps its first and last words, for example
*cells: Sample_01 Alexa Fluor 647 mean* becomes *Cell Alexa 647 mean* and *nuclei: volume (µm³)*
becomes *Nuc vol*. Hover over a label (or a marker cell) to see the full name.

> Clustering always produces clusters, even in data with no real structure. Check that
> clusters make biological sense: look at them on the image, compare their markers with known
> cell types, and check that they are stable with a different **Seed** or **Resolution**.

**Speed.** Leiden and Louvain search each object's neighbours once, on every core, and UMAP
reuses that search. Leiden runs on igraph's fast implementation (about 1 s for 50,000
objects). It maximises modularity at least as well as the older leidenalg route, which on a
small table of very uniform populations can split one population into two clusters: lower
**Resolution**, or give both clusters the same phenotype name. t-SNE uses openTSNE, which uses
every core (Poličar et al. 2024); Leiden and Louvain run on igraph (Csardi & Nepusz 2006).
UMAP is compiled in the background when the workbench opens, so the first map
does not wait for it.

Everything (gates, phenotypes, clustering results and their maps, and how the workbench plot was set up: axes, scales, colours and point style) is saved with the workspace. If a clustering result is deleted, a gate drawn on its map selects nothing (the Gates list says *missing column*) until a clustering of the same name is run again. Phenotypes are
saved as rules, so the same tree can be applied to the next sample.

---

### 10.5 Spatial features: what is around each object

Once objects have identities (phenotypes, or clusters), the workbench's **Spatial** tab
describes each object by its surroundings. Choose the **Classes** (phenotypes, at the deepest
level or a chosen one, or a clustering's clusters), tick the classes to measure **Towards**,
and what to measure:

- **Distance to the nearest (centres)**: to the nearest *other* object of each class, from
  centre to centre.
- **Distance to the nearest (mask to mask)**: the exact distance between the segmented
  masks, in µm and in 3D. Touching objects are one voxel apart. Slower than centres on large
  images.
- **Objects within the radius**: how many objects of each class are within the **Radius**,
  and what fraction of all the neighbours they are.
- **Contacts**: how many objects of each class touch the object.

Click **Run**. The results are new columns of the object table, for example
*Spatial 1 distance to Tumour (µm)*. Plot them on the Gating tab, gate on them, use them in
phenotype rules (`` `Spatial 1 contacts Tumour` > 0 AND `gate: CD8+` ``: CD8+ cells touching
tumour cells) or cluster on them. **Colour the plot by it** colours the Gating tab's points by
the selected feature.

### 10.6 Neighbourhoods

The **Neighbourhoods** tab finds kinds of tissue neighbourhood: places with the same mix of
cell types (Schürch et al. 2020; in kidney tissue, Winfree et al. 2023). Each object's neighbourhood is itself and the objects within
a **Radius** (or its **k** nearest). Its composition (the fraction of each class) is measured,
and k-means sorts the neighbourhoods into **Types**. Each object gets its neighbourhood's
type and composition as columns (*Neighbourhoods 1 neighbourhood*, *Neighbourhoods 1 fraction
T*), to gate, colour by and use in rules.

**Show** draws one of three heat maps:

- **Composition of each type**: the mean fraction of each class in each type.
- **Cell types in each type**: log2 of observed over expected objects; red means the class is
  enriched in that type.
- **Neighbours of each class**: whether class B is among class A's neighbours more often than
  chance. The neighbourhoods are kept and the classes shuffled among the objects
  (**Permutations** times); the z-score says how far the real count is from the shuffled
  ones (above about 2: more than chance; below about −2: avoided).

**Colour the plot by type** and **Show types on image** show where the types are.

Neighbourhoods **overlap**: one is drawn around every object, so an object is in its own and
in every neighbour's. Besides the type of its own neighbourhood, each object gets how many it
is a member of (*memberships*) and their most common type (*member neighbourhood*).
**Windows around** and **Counting** restrict which objects get a neighbourhood and which are
counted in one (for example, neighbourhoods only around tubule cells, counting every cell
around them).

### 10.6.1 Spatial levels: neighbourhoods as objects

A neighbourhood is an object too. It has members, a place, and measurements of its own,
such as its composition. So it can be gated, clustered, classified and built on again, to any
depth: cells → their neighbourhoods → neighbourhoods of those neighbourhoods, and so on.

![The workbench at a spatial level, with the hierarchy map](images/17_workbench_levels.png)

- **Make a level from this** (Neighbourhoods tab) turns the shown result's windows into the
  objects of a new **spatial level**. They come with their composition (*fraction <class>*),
  their size (*n objects*) and the type of the object each is around (*neighbourhood type*).
  Every tab now works on them. At the new level, *Neighbourhood types (from the level below)*
  are classes, so a neighbourhood analysis there finds kinds of neighbourhood of
  neighbourhoods, and **Make a level from this** builds the next level up.
- **Make regions…** merges contiguous objects of the same type into one **region**, a
  functional unit such as a tubule or a glomerulus. Regions don't overlap. Objects are joined
  where their masks touch (above the segmentation: windows whose centre objects touch, regions
  whose members touch), or within a distance you give. For windows, **Member closeness**
  (0–1) joins two only when their members sit close to each other's, so two tubules side by
  side stay apart. **Smallest region** drops fragments.

  Use windows to see *change*, such as an infiltrate's front and the tissue behind it. Use
  regions to count and measure *units*.
- **Level** (top of the workbench) chooses the level every tab works on. Each level keeps its
  own gates, phenotypes, clusterings, classifications and plot settings, and all of them are
  saved with the workspace.
- **The hierarchy map** (**Map**, shown once there is a spatial level) is the whole hierarchy
  as a tree:
  - Each level shows its kind (● segmentation, ◆ windows, ▣ regions), its number of objects,
    a bar of its type mix and how it was built. Click a level to work on it.
  - The **Selection** column follows the objects shown on the plot through the hierarchy: at
    every other level, how many objects are related to them (their members below, the objects
    containing them above). Double-click a count to go there with those objects shown.
  - Right-click a level to rename it, export its table, delete it with what is built on it,
    or make it again.
  - A level whose parent changed after it was built (other phenotypes, a re-run neighbourhood
    analysis) is marked **out of date** in red, with the reason. Nothing is rebuilt until you
    choose **Make again from its parent**.
- **Follow selection to** takes the shown objects to another level as a *selection*. You can
  show it, gate within it, make it a phenotype, or delete it from the gate list.
- **Columns from levels…** brings another level's measurements onto these objects. From a
  level built on them, it takes each object's own window's value, or the mean (the most common
  type) over the windows or regions containing it. From the level below, it takes the mean
  over the members.
- **On the image**, a level is shown through the segmented objects: each object takes the
  value of its own window, or of its region. Surface distances and contacts (Spatial tab) need
  masks, so they are measured on the segmented objects only.

### 10.7 Classification: learning cell types from examples

The **Classification** tab learns cell types from objects you have already typed, and
predicts them for every object, in this image or the next one. In kidney tissue, a deep
learning classifier outperformed classical machine learning and shape-based ones
(Winfree et al. 2023).

1. Make phenotypes for some objects (by gating, clustering or rules): these are the
   examples.
2. Click **Train a model…** to open the **Training workbench**.
   - **Training set**: choose **From** *Phenotypes* and click **Add labels**: every object
     with a phenotype becomes an example of it. Add more by gate (all its objects as the
     **Active class**), or tick **Label by clicking** and pick objects in the viewer (the
     objects layer's colour picker) or click points on the Gating plot. **Import…** reads
     a CSV of `label` (and `T` / `P`) and `class`.
   - Examples can also come from the **Gallery** (section 10.2): select the cells of a gate
     there and **Label as** a class.
   - **Examples** shows each labelled object's thumbnail with its outline in its class's
     colour. Check them: a wrong example teaches the model a wrong type. Select and
     **Remove label** or **Move to active class**.
   - **Settings**: tick the **Features** (the mean intensity of each channel by default).
     Keep **Validation** *By time point / position* when you have several images: the
     model is then checked on images it never saw. Click **Train**.
   - **Results**: the curves show the training and held-out loss falling and the balanced
     accuracy rising; training stops when the held-out loss stops improving. The
     confusion matrix shows which types it confuses (rows: the true type, columns: the
     predicted one). Under **Examples**, *Wrong on held-out objects* shows the mistakes.
   - Name the model, add notes, and **Save to library**.
3. Choose the **Model** and click **Classify**. Each object gets a predicted class, a
   **confidence** (0–1) and a probability for each class, as table columns. Low
   confidence marks objects that look like no class it knows, or like two.
4. **Make phenotypes** from the classes (type new names to rename or merge them; set
   **Confidence ≥** to keep only sure objects), **Colour the plot by class**, or **Show
   classes on image**.

**Start from** (in the Training workbench) fine-tunes a saved model on a few new
examples, e.g. for a new microscope, instead of training from scratch; examples of a new
class add it to the model. Models are saved in your model library
(`.ibif-napari/models` in your home folder); a facility can share models by putting
them in a common folder and using **Browse…**.

**A model is for the kind of object it was trained on.** At a spatial level (10.6.1), the
**Model** list greys out the models that do not fit it, and says why. For example, a model
trained on cells is not offered for neighbourhood windows, and an image-crop model such as
NephNet3D (a 3D convolutional network that types kidney cells from their nuclear stain;
Woloshuk et al. 2021) is only offered for the segmented objects. To classify windows or
regions, train a model at that level, with that level's phenotypes as labels.

### 10.8 Trajectories: lineages through cell types and neighbourhoods

Once objects have types, the **Trajectory** tab asks how the types connect. For example,
it can show which states lie between healthy proximal tubule cells and injured ones, where
the lineages branch, and which markers change along each branch (Asghari et al. 2025,
figures 5 and 6). It works on one dataset (the objects in use).

1. Choose the **Objects**: all of them, a gate, or a phenotype. Choose only the cells
   whose states you are following, e.g. *Phenotype: PT*.
2. Choose the **Classes**: phenotypes, a clustering's clusters, a classification's
   classes, or a neighbourhood analysis's **types**. Classed by neighbourhood types, the
   lineages follow how one kind of neighbourhood turns into another, and the
   neighbourhoods' composition is ticked as the features.
3. Tick the **Features** (the mean intensities by default). Then choose the **Space** the
   lineages are found in: **PCA of the features** (10 components by default), or the map
   (UMAP, t-SNE) of a clustering run.
4. Choose the **Start**: the class where pseudotime is 0. Pseudotime has no direction of
   its own, so choose the start from biology, such as the healthy type or a candidate
   transitional state. Optionally tick **Ends**: classes that must be the ends of lineages.
5. Optionally, **Also follow** a second set of classes along pseudotime, e.g. the
   neighbourhood types along a cell-type trajectory, or the cell types along a
   neighbourhood trajectory.
6. Click **Run**. The classes are joined into a tree (each class to its nearest, starting
   from the start). There is one lineage, *t1*, *t2*, …, from the start to each end of the
   tree. Each lineage gets a smooth curve through its objects (Slingshot; Street et al.
   2018). Each object's **pseudotime** is how far along the curve it is. Then each feature
   gets a smooth curve along each lineage (a GAM with **Knots** knots), and tradeSeq's
   tests (Van den Berge et al. 2020) ask what changes.

**Show** draws:

- **Lineages on the map**: the objects coloured by class, the tree (dashed) and the
  lineage curves (arrows from start to end).
- **Pseudotime on the map**: the objects coloured by pseudotime.
- **A feature along pseudotime**: the fitted curve of one feature (in standard deviations)
  along each lineage, with its 95% band, over the mean in bins of pseudotime (points).
  This is the marker's "pseudotime spectrum".
- **Features along a lineage**: every feature along one lineage, as a heat map.
- **Which features change**: the tradeSeq tests, as −log10 of the q-value
  (Benjamini & Hochberg 1995; 2 means q = 0.01, higher is stronger). One row per test, overall
  and per lineage or pair of lineages:
  - **association**: the feature changes along the lineage;
  - **start vs end**: it differs between the lineage's start and end;
  - **different ends**: the lineages end at different values;
  - **different patterns**: the lineages differ anywhere along the way.

  With thousands of objects small changes are significant, so look at the curves too.
- **Classes along pseudotime** and **Also followed**: the share of each class along each
  lineage.

Each object gets *Trajectory 1 pseudotime*, *Trajectory 1 lineage* (its main lineage) and
*Trajectory 1 pseudotime t1*, … as columns of the table. Plot them, gate on them (e.g. late
pseudotime on t2), use them in rules, and export them. **Colour the plot by pseudotime**
shows the map on the Gating tab. **Show pseudotime on image** colours the objects from dark
(early) to yellow (late).

**Distance** sets how far apart two classes are when the tree is built:

- **Slingshot** (the default) scales the distance between class means by how spread out
  the classes are. On simulated data it found the right tree at least as often as
  Euclidean.
- **Euclidean** uses the distance between the class means.

Either way, a class should cover each branch point. If the first classes of two branches
are joined to each other instead of to the trunk, cluster again (or merge classes there).

**Knots** (6, as tradeSeq): more knots follow short-lived changes. With too few, a narrow
bump can bend the curve's ends and show up in *start vs end* or *different ends*.

**Engine**: vtea-core's ports of slingshot and tradeSeq, or, when R with the Bioconductor
packages slingshot and tradeSeq is installed, the R packages themselves.

Running from two different starts, or on each condition separately, is a good check that
the lineages are real. Trajectories over many datasets together (an atlas or a cohort) are
planned; see
[docs/trajectory-atlas-plan.md](https://github.com/CU-IBIF/Napari_Cellpose/blob/main/docs/trajectory-atlas-plan.md).

## 11. Filament tracing

The **Filament tracing** section traces neurons, microtubules, vessels and other branched
filaments in 2D or 3D, and measures them. It works on the current time point and position,
and can be limited to a **Region** and **Z planes** as in Segmentation.

![Filament tracing of a synthetic neuron](images/13_filaments.png)

*An automatic trace of a synthetic neuron. Each filament has its own colour; root (yellow),
branch (magenta) and terminal (cyan) points are marked, and the statistics are in the table.*

### 11.1 Automatic tracing

1. Choose the **Image** (the channel with the filaments).
2. Set **Diameter (µm)** to the range of filament thicknesses, for example 0.3–1.5 µm for
   dendrites or 0.2–0.6 µm for microtubules.
3. Click **Trace automatically**. Results:
   - a **filaments** labels layer, coloured by filament;
   - a **filament points** layer: the root (yellow), branch points (magenta) and terminal
     points (cyan);
   - a table of filaments.
4. The status line shows the **Threshold** used. Raise it to keep only bright, clear
   filaments; lower it to find faint ones; then trace again (the slow filtering is reused).
   **Prune spurs** trims short side branches caused by noise; **Min length** drops short
   fragments.

![The trace in 3D](images/14_filaments_3d.png)

*The same trace in the 3D view.*

*How it works.* The image is filtered at several scales matching the diameter range with a
*tubeness* filter (Sato et al. 1998). It uses the eigenvalues of the Hessian matrix (the
second derivatives of the image), which are large and negative across a bright tube and
small along it, and it corrects for anisotropic voxels. The response is thresholded (Otsu
by default), *skeletonized* to one-voxel-wide centre lines (Lee et al. 1994), and analysed as
a graph of branches and junctions with [skan](https://skeleton-analysis.org) (Nunez-Iglesias
et al. 2018).

### 11.2 Click to trace

1. Click **Click to trace**. A *trace clicks* points layer is added.
2. In the 2D view, click along a filament on the plane where it is in focus. Each click
   traces the brightest path from the previous click, also across Z planes (a minimum-cost
   path through the filament response; Dijkstra 1959).
3. A click near an existing filament joins it. **New filament** starts somewhere new;
   **Undo last** removes the last piece.

Do the automatic trace first and then fix it up by clicking, because **Trace automatically**
replaces the filaments layer. To remove a wrong piece, erase it on the filaments layer and
click **Measure**.

### 11.3 Statistics and export

**Export…** saves:

- `<name>_filaments.csv`: per filament, total length, number of segments, branch and terminal
  points, mean diameter, volume, surface area, mean intensity, maximum branch depth,
  straightness and the root position;
- `<name>_segments.csv`: per segment (between branch or terminal points), type, length,
  straightness, diameter, intensity, branch depth, distance from the root and angle;
- `<name>_points.csv`: root, branch and terminal points;
- `<name>_sholl.csv`: Sholl analysis, the number of intersections with spheres every
  **Sholl step** µm from the root (Sholl 1953);
- `<name>.swc`: the tracing in the SWC format (Cannon et al. 1998), for neuron-morphology
  tools such as [SNT](https://imagej.net/plugins/snt/), neuTube or NeuroMorpho.org.

Notes: a cell body is a blob rather than a tube, so the filter responds weakly to it and
each dendrite leaving the soma may be reported as its own filament (as in the example above).
Join them with **Click to trace** if you need one tree per neuron. Lengths are in µm;
diameters come from the distance to the edge of the segmented
filament and are approximate near the resolution limit (filaments thinner than about
0.2–0.3 µm all look about as wide as the microscope's point spread function); the root is the
thickest point of each filament, usually the soma.

Two other filament plugins are installed and appear under **Plugins**:
**napari-tracing** (click-to-trace with SWC files) and, on Python 3.11 or newer,
**napari-filaments** (2D spline tracing).

---

## 12. Saving your work

![The Save workspace section](images/12_workspace.png)

- **Save workspace…** saves everything in one `.ibif` folder: all layers with their display
  settings, the view, the measurement tables, the cytometry gates, phenotypes and
  clusters, and the Processing pipeline. Processed layers (`[processed]`) are saved as copies,
  with the steps and settings that made them. Microscope files are *referenced*, not copied, and are found again if you move
  the workspace together with the data. Tick **Include copies of the images** to share the
  workspace with someone who does not have the original files.
- **Open workspace…** restores it. You can also drag the `.ibif` folder onto the window or
  run `ibif-napari my_analysis.ibif`.
- **Save selected layers…** writes the layers selected in the layer list as files: images and
  labels as TIFF (readable by Fiji/ImageJ), shapes and points as CSV.

Save a workspace for every analysis you report. It records exactly which segmentation and
gates produced your numbers.

**Every result records how it was made.** Since version 0.43, each labels layer made by
Segmentation or Secondary objects, and each Measurements table, keeps the step that made it
and **all** its settings (including the defaults you did not change), the layers it was made
from, the IBIF napari version and, for Cellpose, StarDist and InstanSeg, where they ran. It is in the
layer's metadata under `ibif_step`, and is saved with the workspace (for tables, in
`workspace.json`). Use it to fill in your methods section, or to check later how a layer
was made. Layers made with earlier versions have no such record.

### 12.1 The experiment record: the Protocol section

Since version 0.44, IBIF napari keeps an **experiment record** of the whole session, like a
lab notebook that writes itself. Every action that makes, changes or removes a layer or a
table adds an entry, in order:

- opening a file (with its size and modification date), Processing runs, *Extract current
  time / position* and projections;
- every Segmentation and Secondary objects run, with **all** its settings, the layers it
  read and the layers it made, how long it took and where it ran (for Cellpose, also the
  sha256 fingerprint of the model file);
- Measurements; Cytometry objects, gates, phenotypes (with their rules), clusterings and
  levels; filament tracing and painted regions;
- painting or erasing labels by hand (one entry per editing session, with the number of
  strokes and a fingerprint of the labels afterwards);
- renaming and removing layers; saving and opening the workspace;
- runs that **failed** or were **cancelled**, with the error.

Nothing is ever rewritten or deleted: trial runs you removed stay in the record, marked by
the removal that follows them. Each layer carries an id (`ibif_output` in its metadata) that
does not change when you rename it, so the record always knows which layer was which. When
the session starts, the record notes the versions of Python, IBIF napari, napari, Cellpose,
StarDist, InstanSeg and the other packages that can change the results.

The **Protocol** section (the clipboard button) has two tabs: **Record** and **Protocol**
(the editor, §12.3). The Record tab shows the record as a table: number, time,
step, the layers it was made from, the layers it made, and whether it finished. Click an
entry to see everything recorded about it. Above the table, choose **Steps that made
results** to hide trial runs and bookkeeping, or **Failed and cancelled**, and type in the
search box to find a layer, step or setting.

![The Record tab: the session's steps, and everything recorded about the chosen one](images/18_protocol_record.png)

- **Export record…** saves the whole record as JSON, to keep with your data or attach to
  a paper's supplementary material.
- **Export methods…** writes a methods paragraph (Markdown or text) from the steps that made
  your results: the software versions, each step with its settings, the layer names as they
  are now, and the references to cite. **Copy methods text** puts it on the clipboard.
  Read it and edit it: it is a draft, not a finished methods section.

The record is saved with the workspace (`record.json`) and comes back when the workspace is
opened, continuing where it left off. Opening a workspace into a session that has its own
layers (without replacing them) appends the workspace's record. A workspace saved before
0.44 has no record; opening it notes that.

### 12.2 Protocols: repeating an analysis on many datasets

Once an analysis works on one dataset, a **protocol** repeats it on the others. A protocol
is the series of steps that made your results, with all their settings, saved as a small
text file (`*.ibif-protocol.json`).

**Making a protocol.** In the layer list, select the results you want (for example the
cells and the nuclei you measured), then click **Make protocol from selected layers…** in
the Protocol section and save the file. IBIF napari follows the experiment record back from
those layers to the file they came from and keeps only the steps that led to them, in the
order you did them. Trial runs, failed and cancelled runs, and layers you removed are left
out. With **with their measurements** ticked, the selected layers' Measurements tables are
repeated too, and with **and their Cytometry** their gates, phenotypes and classifiers
(§12.6). The message under the button lists the steps and anything a batch does
differently:

- **Hand edits** to labels are not repeated: a batch uses the automatic result, and its
  report says so.
- A segmentation run on a **painted region** becomes a **region per dataset**: in a batch
  each dataset is segmented in the region chosen for it in the batch dialog, and in the whole
  image if none is chosen (§12.4).
- A step run on **one time point or position** (after *Extract current time / position*)
  runs on every time point and position. The protocol's `scope` can restrict this, for
  example `"scope": {"T": [0, 9]}` for the first ten time points.

**Channels.** The protocol names the channels it needs (its *inputs*) by the names they had
in your file and their emission wavelengths. Each dataset's channels are matched **by name**,
then **by emission wavelength** (within 15 nm, so *Hoechst* at 461 nm stands in for *DAPI* at
455 nm), and **by position in the file** only if the protocol says `"allow_position": true`.
A dataset whose channels do not match is reported and not run.

**Running a batch.** Batches run from the **Run batch…** dialog (§12.4) or from a terminal,
in the environment IBIF napari is installed in. From a terminal napari is not opened:

```
ibif-napari-run my.ibif-protocol.json data/*.nd2 --out results
```

Give files, or folders (with `--pattern '*.czi'` to choose files in them). Every dataset is
checked first (`--check` only checks, and says how each channel was matched). Datasets that
fail the check are skipped and listed, unless `--stop-on-fail` is given. Then the datasets run
one after the other, each step over every time point and position, on this computer (Cellpose,
StarDist and InstanSeg on its GPU if it has one). Each dataset gets its own folder:

| File | What it holds |
|---|---|
| `<layer>.tif` | each result layer (labels), readable by Fiji |
| `<table>.csv` | each Measurements table, with `T` / `P` columns for time and position |
| `report.md`, `report.json` | how each channel was matched, each step with its settings, timing and object count, warnings, software versions |
| `record.json` | the dataset's experiment record |
| `<dataset>.ibif` | a workspace: open it in IBIF napari to see the image with the results and the record |

`results/pooled/<table>.csv` joins each table over all datasets with a `dataset` column, ready
for statistics, and `results/batch.json` lists what happened to each dataset.

**Stopping and resuming.** A batch run again with the same protocol skips the datasets that
finished, and continues a dataset that was stopped part-way after its last finished step
(results so far are kept in its `.checkpoint` folder until it finishes). Change the protocol
and everything runs again. `--no-resume` redoes everything; `--no-workspace` writes no
workspaces. `--regions FOLDER` gives datasets a region from files named like them (§12.4).

**Checking a protocol.** A protocol file is plain JSON that you can read, keep with your data,
put in version control or share. Nothing in it is run as code: when it is opened, every step
and setting is checked against IBIF napari's steps, and a protocol with an unknown step or
setting, a value out of range, or a step using something that is not made before it is
refused, with the step named.

### 12.3 Editing and testing a protocol

The **Protocol** tab of the Protocol section is the protocol editor. Start it from
**Edit as a protocol** in the Record tab (the selected layers' steps, as *Make protocol*
finds them), **Open…** a protocol file, or **New** for an empty one.

- **Dataset inputs**: the channels the protocol needs, with the channel name and emission
  wavelength they are matched by (and tolerance and position). Edit them in the table;
  **Add input** / **Remove input** (an input still used by a step cannot be removed). Tick
  *else by position in the file* to allow matching by position, and *Only time points* to
  restrict the protocol to a range.
- **Steps**: the protocol's steps in order. Choose a step of the library in the list under
  them and click **Add** (it goes after the selected step, its inputs wired to the latest
  suitable results, which you can change). **Remove**, **Up** and **Down** refuse a change that
  would leave a step using something not made before it. Untick a step to turn it off without
  removing it. A ✓ marks the steps whose results are written out.
- **Copy from the record**: copies the step chosen in the Record tab into the protocol,
  with the steps it needs (a step already in the protocol with the same settings and inputs
  is reused, not doubled).
- **The selected step's form**: the result's name, its inputs, every setting (made from the
  step's list of settings, as in Processing; *automatic* tick boxes for settings that can be
  left to the step), **Keep** (write its result out), and for segmentation steps the
  **Region** rule and *Drop objects mostly outside a painted region*. Steps that can use a
  GPU (Cellpose, StarDist, InstanSeg, some Processing steps) have **Send to the GPU (a server, or the
  cluster's GPU)**, ticked for Cellpose when it is added; they are marked *[GPU]* in the
  list (§12.5).

![The protocol editor: a protocol made from the session, with its Cytometry gate step chosen](images/19_protocol_editor.png)

**Steps done by hand.** Hand edits and painted regions cannot be repeated automatically. Each
such step has a rule, shown in the step list as *[manual: …]*:

| Done by hand | Rules (the first is the default) |
|---|---|
| Labels painted or erased | **Skip** (use the automatic result, with a warning) or **Stop for review** |
| A painted region | **The region chosen for each dataset** (whole image if none), **Always the whole image**, or **Stop for review when a dataset has no region** |
| A drawn gate | **Apply** (with a warning) or **Stop for review** |

*Stop for review* marks the dataset **needs review** in the batch and its report.

**Check** says whether the protocol is ready (every step and setting valid, every input
wired); **Save…** saves it (only a valid protocol is saved).

**Testing.** **Test on this dataset** runs the protocol on the file this session's image came
from, exactly as a batch would, and brings the results in as layers marked **[test]**: nothing
of yours is overwritten. Each [test] layer and table is compared with the session's layer or
table of the same name: object counts, the mean IoU of each test object with its best match
(1.000 and *identical* when they are the same), and the largest difference in each table
column. Change a setting and test again to see what it does. Choose a **Region** layer to test
with a region. **Test on another file…** runs it on another file and brings in its image too.

### 12.4 Running a batch, with a region per dataset

**Run batch…** in the Protocol tab opens the batch dialog. Its **Run on** is *This computer*
unless you choose a server, a cluster or a workstation (§12.5). **Add files…**
or **Add folder…**: each dataset is checked against the protocol at once (the *Check* column
says why one fails; hover for the channel matches).

**Regions.** Each dataset has a **Region**, the **Whole image** by default. It restricts the
protocol's segmentation steps exactly as a region does in the Segmentation tabs: the step runs
on the region's bounding box, objects mostly outside a painted region are dropped (if the
step's *Drop objects…* is on), and the objects are placed back at their position in the whole
image. Select one or more rows, then:

- **Draw…**: the (first selected) dataset opens in the viewer with a region layer in paint
  mode. Paint the region, then click **Use this region**.
- **From a layer**: a painted region (Labels) or a Shapes layer already in the viewer,
  mapped onto each dataset through the voxel size.
- **From a file…**: a region TIFF (a mask the size of the image, non-zero inside) or a
  shapes CSV as napari saves it (its rectangle, in µm when the image has a voxel size). Choose
  a folder instead (cancel the file dialog) to match files to datasets by name:
  `embryo3.tif`, `embryo3 region.tif` or `embryo3.csv` for *embryo3*.
- **Whole image**: back to the default.

One region can serve several datasets only if they have the same size and voxel size; the
others are listed and keep theirs. Each row shows a thumbnail of the image with its region.

Choose a folder for the results and click **Run**. The batch runs in the background (the
button becomes **Cancel**; it stops after the current step), with the log below. Results are
as from the terminal (§12.2), and also `regions/<dataset>.tif`, each dataset's region; each
report gives the region's source and fingerprint, and what each segmentation step did with it.
Running the batch again resumes it; a dataset given another region runs again.

From a terminal, `ibif-napari-run my.ibif-protocol.json data/ --out results --regions
regions/` takes each dataset's region from `regions/` (named as above); datasets without
one are segmented whole.

### 12.5 Batches on a GPU server, a cluster or a workstation

![Run batch…: four embryos checked, one with a drawn region, to run as a job on a Slurm cluster](images/20_protocol_batch.png)

**Run on** in the batch dialog lists, after *This computer*:

- **This computer, GPU steps on the server …**, for each facility server you have added
  (**Servers…** in Segmentation; see §13). The steps marked *Send to the GPU* run on the
  server, everything else here; only each step's input is sent. A server runs Cellpose and
  Processing: StarDist, InstanSeg and Detect + classify steps run on this computer even when marked. The report and the record
  say where each step ran. From a terminal: `ibif-napari-run my.ibif-protocol.json data
  --server "<saved server>"`.
- **<cluster> (Slurm cluster): a batch job**, for each cluster you have added (**Clusters…**,
  §13). The whole batch is one Slurm *array job*, one task per dataset, at most *Protocol
  tasks at once* running together (a setting of the cluster), on the cluster's GPUs.
- **<computer> (workstation over SSH): a batch job**: a lab computer you log in to with SSH.
  The datasets run one after the other there, in the background.

For a cluster or a workstation, choose where the data is:

- **Upload the files from this computer** (the default): the datasets, their regions and the
  protocol are copied to a `pbatch-<id>` folder in your work folder there.
- **Files already on the cluster**: type their paths there (files or folders, separated by
  `;`) and a pattern, then **Check on the cluster**. The check runs on the cluster, so the
  table shows each dataset's channels as the cluster sees them.

Regions are given as for a batch here (*Draw…* needs the file on this computer). Click
**Submit batch job**. You can close napari: the job runs without it.

![Batch jobs: a protocol batch running on the cluster, two of its four datasets finished](images/21_protocol_batch_jobs.png)

**Batch jobs…** (in the batch dialog, or in Segmentation) lists protocol batches beside
Cellpose batches. **Refresh** shows how many datasets have finished and what each is doing.
**Fetch results** downloads each dataset's outputs, report and workspace (a fetched
workspace opens the images from this computer's copies), the regions and the pooled tables,
to the *Fetch results to* folder (by default `~/ibif-napari-results/<protocol> <id>`).
**Resubmit** runs the batch again: finished datasets are skipped and stopped ones resume.
**Cancel job** stops it; **Remove** forgets it (and deletes its folder on the cluster).

The results are the same wherever the batch ran: the V&V checks VV-PROT-02 compare the same
protocol run here, from a terminal, with a server and on a (simulated) Slurm cluster (§15).
**Install / update on cluster** installs what a batch needs there, without napari. It does not
install StarDist or InstanSeg: for a protocol with one of those steps, add it there first
([docs/cluster.md](https://github.com/CU-IBIF/Napari_Cellpose/blob/main/docs/cluster.md#protocol-batches-many-datasets-on-a-cluster-or-workstation)). More in
[docs/cluster.md](https://github.com/CU-IBIF/Napari_Cellpose/blob/main/docs/cluster.md#protocol-batches-many-datasets-on-a-cluster-or-workstation).

### 12.6 Cytometry in a protocol: gates, classifiers and the pooled table

What you did in **Cytometry** (§10) on a measured table can be repeated by a protocol.
**Make protocol from selected layers…** with *and their Cytometry* ticked adds, after the
table's Measurements step:

- a **Cytometry: gates and phenotypes** step: your gates (each within the population it was
  drawn in), image gates and phenotypes, in the order you made them. It adds the same columns
  as the workbench's *Export…*: `gate: <name>`, `image gate: <name>`, `phenotype`, its path and
  its levels, and `in phenotype: <name>`, and writes a table of counts (objects and % of all
  for each gate and phenotype);
- a **Cytometry: classify with a trained model** step for each classifier you applied
  (§10, Classification): the same model on the same population, adding `<name> class`,
  `<name> confidence`, a probability per class and `<name> class name`. Phenotypes made from
  its classes follow in another gates and phenotypes step.

Columns are renamed from your layer names to the protocol's inputs, so a gate drawn on
`embryo1 DAPI mean` uses `DAPI mean` in every dataset (also inside `asinh(…)` or `log10(…)`).
The protocol names the classifier's folder and its fingerprint: a moved model is found again
in the model library by its name and fingerprint, and another version is refused. A cluster
batch uploads the model with the datasets.

**Gates are fixed limits.** A gate drawn on one dataset is applied with exactly the same
vertices to every dataset. That is right only if the datasets were acquired and measured the
same way (same microscope settings, same staining). The step's *Done by hand* rule says what
a batch does (§12.3):

- **Apply the drawn gate (with a warning)**, the default: every report notes it;
- **Stop for review**: each dataset stops at that step, marked *needs review* in the batch,
  so you can gate it yourself in Cytometry.

*Gates drawn on the image* (image gates) are polygons on one image; choose **all** to let
every object through them in a batch, as they rarely fit another embryo.

**Clustering is not repeated per dataset**: clusters found in each dataset separately would
not match from one to the next. Instead, every batch writes a **pooled table** of the last
Cytometry step, `results/pooled/<table> cytometry.csv`, with a `dataset` column. In Cytometry,
**Open a batch's pooled table…** opens it: all datasets' objects together, to cluster, gate or
classify once, with phenotypes that apply to every dataset. They are not shown on an image
(they come from many files); the workbench's *Export…* writes them with their `dataset`.

![A batch's pooled table in Cytometry: 49 nuclei of four embryos, gated together](images/22_pooled_cytometry.png)

The V&V check VV-PROT-09 runs a gate, a phenotype and a classifier trained on one dataset in a
batch and in the workbench on each dataset: the columns are identical (§15).

---

## 13. Using a GPU server or cluster

3D Cellpose is much faster on an NVIDIA GPU (roughly 10–50× faster than a CPU). If your
computer has none, the facility may provide one:

- **Facility GPU server**: under **Run on** in Segmentation, choose the server (add it with
  **Servers…** and the access token the facility gives you). Only the selected region is
  sent. See [docs/facility-server.md](https://github.com/CU-IBIF/Napari_Cellpose/blob/main/docs/facility-server.md).
- **GPU cluster (Slurm, e.g. NSF ACCESS)**: add the cluster with **Clusters…**, then choose
  it under **Run on** and click **Connect**. **Submit batch job** runs a whole series as one
  job, and you can close napari while it runs. See [docs/cluster.md](https://github.com/CU-IBIF/Napari_Cellpose/blob/main/docs/cluster.md).
- **Protocol batches** run on the same servers, clusters and workstations (§12.5).
- **Processing on a server or cluster**: the Processing section's **Run on** lists the same
  servers and clusters (a cluster once Segmentation has connected to it). The image is sent
  one position at a time; the server checks the pipeline against its own list of steps and
  sends back the processed layers. The server must be version 0.37 or later; an older one,
  or an image larger than the server accepts, is reported before anything is sent.

---

## 14. Good practice and reporting your analysis

Quantitative imaging is easy to get subtly wrong. A few habits make results trustworthy
and reproducible (Senft et al. 2023; Aaron & Chew 2021; Schmied et al. 2024):

**Before acquiring**

- Plan the analysis before imaging, including how many cells, fields and animals or
  patients you need. The biological replicate (animal, patient, culture) is the unit of
  statistics, not the cell.
- Acquire all conditions with identical settings, avoid saturation, and use Nyquist
  sampling where you can (pixel size about half the resolution).
- Include controls that define "positive": unstained, secondary-only or
  fluorescence-minus-one samples.

**During analysis**

- Check the voxel size and channel order of every file.
- Look at the segmentation on several fields and Z planes before measuring. Count the errors
  on a few fields if you can, and report them.
- Use the **same settings** for all conditions, and decide them on a subset before looking at
  the results. If possible, analyse blind to condition.
- Keep raw data unchanged. Display settings (contrast, colours) do not change measurements,
  but processing does: the Processing section makes new layers and keeps the originals. Check
  a registration by playing the processed layer, and measure intensities on the layer you
  intend to report (interpolation smooths noise a little). After illumination correction, look at
  the field: it should be smooth, with no cells in it. Treat all conditions the same way, with
  the same field where the optics are the same.
- Segment denoised images, but measure the raw or illumination-corrected ones. Compare the
  denoised image with the raw one: a structure you cannot find in the raw image is not evidence.
- Save a workspace and the exported tables for each analysis.

**What to report in your methods section**

- Software and version: *IBIF napari* (version shown by `pip show ibif-napari`), napari,
  Cellpose and the model name (e.g. `cpsam_v2`), with citations. For Cellpose 3's models
  (`cyto3`, `nuclei`…) run next to Cellpose 4, say Cellpose 3.1.1.3, not the version
  `pip show cellpose` gives. The Cellpose authors ask you to cite
  Pachitariu et al. 2025 for `cpsam` and `cpsam_v2`, Stringer et al. 2021 for Cellpose 3's models, and also
  Stringer & Pachitariu 2025 for `cyto3` and the restoration step.
- Processing: each step in order with its settings; for registration, the axis, transform,
  reference, and the correlation with the reference before and after (from the exported
  transforms). Say which layers were processed and which were measured. For Cellpose 3
  restoration: the task, what the model was trained on and the diameter. For illumination
  correction: how many images the field was estimated from, the camera offset, and whether the
  Z decay was corrected. For Noise2Void: 2D or 3D, the training steps, and whether each image
  trained its own network or a saved one was used. For deconvolution: the method and
  iterations, and the PSF: computed (from which optics) or measured (bead size, and how many
  beads were averaged). For a deconvolution model you trained: its recipe (**Save recipe…**) and
  its score next to Richardson–Lucy.
- Segmentation settings: mode (3D or 2D stitched), diameter, flow and cell-probability
  thresholds, minimum size, and any manual corrections. The labels layer's `ibif_step`
  record (section 12) lists them all, and **Export methods…** in the Protocol section
  (section 12.1) drafts a methods paragraph from them.
- Batches: the protocol file and each dataset's run report (section 12.2), which together say
  exactly what was done to every dataset.
- Secondary objects: method, channel, threshold method and factor, distances. For
  inclusions: what was found (spots, filaments, regions), the method (intensity +
  watershed, or Cellpose and its model), the split of touching inclusions and the inclusion
  diameter, smoothing and smallest inclusion.
- Measurements: which statistics, background subtraction, and units.
- Cytometry: transforms, gate positions and how they were chosen; for clustering, the
  features, scaling, map, method, its parameters and the seed.
- Filament tracing: diameter range, threshold, pruning and minimum length.

*Example.* "Nuclei were segmented in 3D from the DAPI channel with Cellpose 4
(`cpsam_v2`; Pachitariu et al. 2025) in IBIF napari 0.19.2 (napari 0.7), with automatic
diameter and default flow (0.4) and cell-probability (0) thresholds. Cells were grown from the
nuclei by a seeded watershed of the membrane channel within an Otsu foreground, at most
3 µm from each nucleus. Mean intensities of CD3 and CD8 were measured
per cell; CD3⁺ and CD8⁺ gates were set from secondary-only controls on asinh-transformed
intensities."

---

## 15. Can I trust the numbers? Verification and validation

IBIF napari includes a verification and validation (V&V) suite. It generates synthetic images
whose true content is known exactly, runs the same code the panels use, compares the results
with the truth, and writes a report. Segmentation is scored with standard metrics such as F1
and average precision at an intersection-over-union threshold (Caicedo et al. 2019) and
panoptic quality (Kirillov et al. 2019); volumes, centroids and intensities are compared
with their true values.

```bash
ibif-napari-vv all vv          # then open vv/results/report.html
```

The requirements and how to read the report are described in [docs/vv/README.md](https://github.com/CU-IBIF/Napari_Cellpose/blob/main/docs/vv/README.md)
and [docs/vv/requirements.md](https://github.com/CU-IBIF/Napari_Cellpose/blob/main/docs/vv/requirements.md). Synthetic tests show that the software
measures correctly; they cannot show that Cellpose segments *your* images well. Check that
on your own data, as described in [section 7.5](#75-checking-and-correcting-the-result).

The suite also covers Secondary objects (VV-SEC: expand, rings, whole cells, inclusions split
by the watershed and linked to their object, spots found by Cellpose) and Processing
(VV-PROC: the pipeline, and stack registration on moving samples with a known movement:
shifts, rotations, scaling, smooth warps, several channels, a drifting time-lapse, and the
same result on a server). Illumination correction is checked on scenes with a known shading
(VV-ILL-01 and 02): sparse cells come out even to within 1%, while in packed cells 3 to 4% of
the shading is left from 30 images, because cells everywhere look like shading. Noise2Void
(VV-DL-07) is compared with the best Gaussian blur on images whose noise-free truth is known.
Training a deconvolution model twice from one recipe gives the same model on a CPU with the same
number of threads (VV-DL-03); another number of threads, or a GPU, changes it by rounding. A PSF measured from beads (VV-DEC-05) is compared with the true one, also where a wrong
refractive index makes the computed PSF wrong. None of this replaces a check on your own images.

The built-in Cellpose 3 is compared with real Cellpose 3.1.1.3, installed in its own
environment: the same objects, automatic diameter, restored images and speed (VV-CP3-01 to 03 and
05), and VV-CP3-04 measures whether denoising helps or harms the segmentation of noisy nuclei.

The Threshold + watershed tab needs no model, so its requirements (VV-SEG-07 to 09) run on
every V&V run, as do the checks of **Sum channels** (VV-SEG-11: the sum is exact and never
overflows; VV-SEG-12: whole cells are found in nuclei + cytoplasm). VV-SEG-13 runs Cellpose
on the same sum. You can also score the whole suite's segmentation requirements with it, for
example on a computer without Cellpose:

```bash
ibif-napari-vv all vv --backend classic
```

Protocols and batches (VV-PROT-01 to 09) are checked the same way on synthetic datasets. To
check a protocol on **your** data, save the workspace of the session you built it in, run the
batch, and compare the two:

```bash
ibif-napari-vv acceptance session.ibif results --built-on embryo1 --cytometry export.csv
```

`results/acceptance/acceptance.md` says whether the batch's results on *embryo1* match your
session's (labels identical for CPU steps, a mean IoU of at least 0.99 for Cellpose and
StarDist; tables equal; Cytometry gate, phenotype and class columns identical; `export.csv`
is the Cytometry workbench's *Export…*), and `sample.csv` lists random objects of the other
datasets to check by eye. The whole procedure, with a sign-off form, is in
[docs/vv/protocol-acceptance.md](https://github.com/CU-IBIF/Napari_Cellpose/blob/main/docs/vv/protocol-acceptance.md).

---

## 16. Troubleshooting

| Problem | What to do |
|---|---|
| `pip install "git+https://…"` fails with *Cannot find command 'git'* (or *git is not recognized*) | git is not installed. In the environment, run `conda install -y git`, then the `pip install` again ([section 3](#3-installing-and-starting)). |
| `resolution-too-deep` during `pip install` | Update to the latest version, which constrains its dependencies. Use a fresh environment. |
| Cellpose does not use the GPU | Check `python -c "import torch; print(torch.cuda.is_available())"`. If it prints `False`, install the CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/), then make sure **Use GPU** is ticked. |
| The first run is slow or seems stuck | The first run downloads the model weights (about 1.2 GB) into `~/.cellpose/models`. The panel shows the progress. If your network blocks huggingface.co, run `ibif-napari --download-models` elsewhere and copy the folder. |
| 3D segmentation is very slow | Use a **Region** and **Z planes**, the 2D stitched mode, a GPU, or the facility server or cluster. |
| No GPU, Cellpose not installed, or the server cannot be reached | Use the **Threshold + watershed** tab of Segmentation ([section 7.6](#76-threshold--watershed-segmentation-without-a-gpu)), which runs on any CPU. |
| Threshold + watershed: objects merged / split / missing | Merged: check **Split touching** is *Distance*, set **Diameter**. Split: raise **Diameter** or **Smoothing**. Dim objects missing: lower **Threshold ×**, or tick **Local contrast**; uneven background: **Local (adaptive)**. |
| Objects look squashed or stretched in 3D | The voxel size is wrong or missing; check the layer's scale. |
| Many merged or split objects | Set **Diameter**; adjust **Flow threshold** and **Cell probability**; try another model; train a custom model. |
| Cells leak into each other in Secondary objects | Use **Max distance**, raise **Threshold ×**, increase **Smoothing**, or switch between *Membranes* and *Cytoplasm*. |
| Whole cells look like rings, or a membrane gets the wrong cell's colour | Update to version 0.19.2 or later, which counts the dark inside of each cell as cell. |
| A cell from a membrane stain spreads into the background | Its membrane has a gap. Increase **Smoothing** or lower **Threshold ×**, and set a **Max distance** ([section 8](#8-secondary-objects-cells-cytoplasm-rings-rims-and-inclusions)). |
| Touching inclusions counted as one | Choose **Split touching: Watershed**, lower **Inclusion diameter**, and keep **Smoothing** well below the spot size (about 0.1 µm for spots 1 µm across). |
| Single inclusions cut in two | Raise **Inclusion diameter**, or use **Watershed (intensity)** for spots brightest in the middle. |
| Spots by **Cellpose** take very long | Try **Cellpose scaling: No rescaling** (check it still finds your spots), keep **Cellpose in 3D** on *2D per plane, stitched*, use a GPU or the facility server, or process the current time point first. The status line gives the size Cellpose works on: small spots are enlarged until they are about 30 pixels across. |
| Spots by **Cellpose** fail with *MemoryError: Unable to allocate … GiB* | Fixed in 0.50.0: update. Cellpose enlarges the whole image for small spots (true 3D also stretches Z), so the objects are now given to it in groups that fit. If it says one object alone is too big, choose **Cellpose in 3D: 2D per plane, stitched** or **Cellpose scaling: No rescaling**, or a larger **Spot diameter**. |
| The **StarDist** tab or Method is greyed out | StarDist is not installed: `pip install "ibif-napari[stardist]"`, then restart. |
| StarDist fails on Windows with *WinError 1314: A required privilege is not held by the client* | Fixed in 0.38.3: update IBIF napari. (StarDist's downloader links the model folder, which Windows allows only with administrator rights or Developer Mode; the model is used from its unpacked folder instead.) With an older version, choose the folder `…\.keras\models\StarDist2D\2D_versatile_fluo\2D_versatile_fluo_extracted` with **Browse…**. |
| Saving a workspace on another drive than the data fails on Windows (*path is on mount 'C:', start on mount 'D:'*) | Fixed in 0.39.1: update. With an older version, save the workspace on the same drive as the microscope files, or tick **Include copies of the images**. |
| *'cyto3' is a Cellpose 3 model; this computer has Cellpose 4* | From 0.52.0 Cellpose 3's models run next to Cellpose 4: update IBIF napari. If it is up to date, the package *numba* is missing: `pip install numba`, then restart ([section 7.1](#71-what-cellpose-is)). |
| *'cpsam_v2' is a Cellpose 4 model; this computer has Cellpose 3* | Install Cellpose 4: `pip install --upgrade "cellpose>=4,<5"`. Cellpose 3's models stay available. |
| *'…' is a Cellpose 3 model that IBIF napari's built-in Cellpose 3 does not include* | `tissuenet`, `livecell` and `cyto2_omni` need an environment with an older Cellpose ([section 7.1](#71-what-cellpose-is)). |
| `cyto3` or `nuclei` is not in the **Model** list of a server, cluster or environment | The list is that computer's. Update IBIF napari there to 0.52.0 or later. |
| A Cellpose 3 model or a restoration model cannot be downloaded (no internet, proxy, firewall) | They come from www.cellpose.org. Run `ibif-napari --download-models --restoration` on a computer with internet access, then copy its `.cellpose/models` folder (in your home folder) to the same place on the other one. |
| **Cellpose 3 restoration** says it needs Cellpose with PyTorch and numba | Install what is missing where the step runs: `pip install "cellpose>=4,<5" numba`. |
| Processing on a server says it *does not have the step(s) cp3_restoration: update it* | The server is older than 0.52.0: update it, or run the pipeline on this computer. |
| Measurements warns that an image was restored by a network | Intensities of a network's output are estimates. Choose the raw channel for measuring, and use the restored one for segmentation ([section 6.1](#61-processing-correcting-the-image-before-segmenting)). |
| Under an environment, **Model** still lists Cellpose 4's models | Fixed in 0.48.5: update IBIF napari in both environments, then choose the environment under **Run on** again. |
| An environment says *runs on the CPU* (or **Check and add** says *CPU only*) | That environment's PyTorch was installed from PyPI without GPU support. In it, run `pip uninstall -y torch`, then install the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/); check with `python -c "import torch; print(torch.cuda.is_available())"`. Then **Disconnect** and **Connect** it. |
| Cellpose 3 on a Z stack fails with *The truth value of an array with more than one element is ambiguous* | Fixed in 0.48.5 (automatic diameter for Cellpose 3 on Z stacks): update IBIF napari in the Cellpose 3 environment. Until then, set **Diameter (px)**. |
| On the facility server, a job that starts just after someone cancels theirs fails (*'NoneType' object has no attribute 'is_alive'*, or *stopped unexpectedly*) | Fixed in 0.48.6: update IBIF napari on the server. A Cancel could stop the next job's Cellpose as well as the cancelled one. Until then, send the job again. |
| An environment does not start (*stopped while starting*) | The message ends with what its server printed. Check that IBIF napari is up to date in that environment too (`pip install --upgrade …` there), and that its Cellpose imports (`python -c "import cellpose"` in it). |
| A renamed layer is missing from Measurements (or cannot be measured) | Fixed in 0.38.4: update. With an older version, measure before renaming, or reopen the section. |
| StarDist says *ready on CPU* although the computer has a GPU | On Windows TensorFlow cannot use the GPU (use WSL2); on Linux install `tensorflow[and-cuda]` ([section 7.7](#77-stardist-star-convex-nuclei-in-2d-and-3d)). |
| StarDist fails while *Loading StarDist model* (no internet, proxy, firewall) | Run `ibif-napari --download-stardist-models` where the internet can be reached, or download the model's zip by hand, unzip it and choose the folder with **Browse…** ([section 7.7](#77-stardist-star-convex-nuclei-in-2d-and-3d)). |
| The **InstanSeg** tab is off: *InstanSeg cannot run with PyTorch 2.16* | Something installed a newer PyTorch. Run `pip install "torch<2.16"` (with an NVIDIA GPU, that version's CUDA build), then restart ([section 7.8](#78-instanseg-nuclei-and-whole-cells-in-one-run)). |
| **Detect + classify** finds nothing, or few cells | Check **Pixel size**, and that the bundle and the cell-body stain are not swapped; then lower **Min confidence**. It only finds hair cells, seen from above ([section 7.9](#79-detect--classify-objects-and-their-class-in-one-run)). |
| **Click to segment** outlines too much, or only a part | Shift-click on what does not belong, click on what is missing, or change **Look at (px)**: smaller for smaller structures, larger for larger ones ([section 7.10](#710-click-to-segment-one-object-at-a-time)). |
| **Click to segment** ignores clicks | Select the *clicks* layer in the layer list, and use the 2D view. |
| InstanSeg finds nothing, or objects far too large or small | Check **Pixel size** in the InstanSeg tab: the image is resized by it. |
| StarDist refuses the model ("a 2D model", "a 3D model") | Per plane needs a 2D model; True 3D needs a 3D model folder. There is no general pretrained 3D model. |
| **Cellpose** is greyed out under Method (spots) | Its tooltip says why: Cellpose is not installed here and no server is chosen in Segmentation → Cellpose, or the cluster there is not connected. |
| A registered layer still moves | Try **Rigid** or **Non-rigid**, a little **Smoothing**, or **Mean of the first frames** as reference; along Z use **Previous frame**. Frames marked *registered: False* in the transforms moved more than **Maximum shift**. |
| Illumination correction *needs at least 3 images of the field* | Shading cannot be told from the sample in one image. Tick **every position** under **Estimate from**, process all time points, or estimate the field on another image taken with the same optics and click **Use it in the pipeline** ([section 6.1](#61-processing-correcting-the-image-before-segmenting)). |
| The illumination field shows cells, or the corrected image has dark patches | Too few images, or cells packed in the same place in all of them. Estimate from more positions (30 or more for tissue), then try **Smoothness** 2, or reuse a field from a sparser sample. |
| The corners are too bright after illumination correction | The **Camera offset** is probably left at 0. Enter the camera's reading with no light (about 100 on many sCMOS cameras). |
| Noise2Void leaves the noise, stripes or a pattern | It removes only noise that differs from one pixel to the next. Put it before registration and deconvolution, use the raw file rather than a resampled or JPEG-compressed copy, and try more **Training steps**. Stripes and fixed camera patterns stay. |
| Noise2Void is slow | It trains a network for each channel. Use a GPU or the facility server, choose **2D**, or train once, **Save the network as** a name, and choose that network for the other images taken with the same settings. |
| *'Save the network as' works on this computer only*, or a saved network is refused on a server or cluster | Saved Noise2Void networks stay on this computer. Run on **this computer**, or choose **train on these images** and leave the name empty. |
| **Use these beads**: *no beads stand out of the background* | Choose the layer with the beads, raise the exposure (without saturating them), or average several frames. |
| **Use these beads**: *none of the beads found is isolated* | The beads are too dense or too near the edges of the image. Dilute them until they lie several µm apart, and image a larger field or deeper stack. |
| Deconvolution with a measured PSF leaves halos or rings | The beads were not imaged like the sample: use the same objective, immersion, pinhole and filters, and mount the beads in the same medium at a similar depth. Beads larger than about 0.2 µm make the PSF too wide. |
| A channel was deconvolved with the computed PSF although one was measured | The channel names do not match. Choose **Every channel**, or the channel's own name, before **Use these beads**. |
| A trained deconvolution model does not do better than Richardson–Lucy | Train it longer (4,000 steps or more), check the voxel size and optics, and set **Dimmest** and **Brightest objects** closer to your images. If it still does not, use Richardson–Lucy. |
| Training says the images are too small, or needs Z stacks | **Also learn from** needs a Z stack of at least 8 planes of 32 × 32 px. Leave it empty to train on synthetic images alone. |
| Training on a server: *cannot train models: update it* | The server needs version 0.52 or later. Train on this computer, or save the recipe and run `ibif-napari-train-restoration` where there is a GPU. |
| Processing on a server reports it cannot run pipelines, or the image is too large | Update the server to 0.37 or later; for size, process fewer channels or the **Current position**, or run on this computer. |
| A CZI or LIF file reports a missing package | `pip install bioio-czi bioio-lif` |
| Something else | Start `ibif-napari` from a terminal and read the messages there; report problems at [github.com/CU-IBIF/Napari_Cellpose/issues](https://github.com/CU-IBIF/Napari_Cellpose/issues). |

---

## 17. Glossary

| Term | Meaning |
|---|---|
| **Anisotropy** | Ratio of Z step to XY pixel size; voxels are not cubes |
| **asinh transform** | Inverse hyperbolic sine; log-like for large values, linear near zero |
| **Centroid** | Centre of mass of an object |
| **Channel** | Image of one fluorophore |
| **Dark-field** | What the camera records with no light: an offset, sometimes with a fixed pattern |
| **Deconvolution** | Undoing the microscope's blur with the point spread function |
| **Denoising** | Removing the random pixel-to-pixel noise of an image, keeping its structure |
| **Flat-field** | How evenly the field is lit and detected; dividing by it corrects shading |
| **Gate** | A region on a scatter plot (or image) that selects objects |
| **Inclusion** | A structure inside an object (vesicle, punctum, nucleolus), found by Secondary objects; linked to its object by number |
| **Labels image** | Image whose values are object numbers (0 = background) |
| **Layer** | One item in napari's layer list: image, labels, shapes, points |
| **Maximum-intensity projection** | 2D image with the brightest value along Z at each pixel |
| **Neighbourhood** | An object and the objects around it (within a radius or its nearest k); its mix of cell types defines its type |
| **Phenotype** | A named cell type defined by gates or rules, arranged in a hierarchy |
| **Pipeline** | An ordered list of Processing steps, run one after the other |
| **Point spread function (PSF)** | The blurred image the microscope makes of a single point; computed from the optics or measured on beads |
| **Pseudotime** | Position along an inferred lineage, from its start (Trajectories) |
| **Primary / secondary objects** | Objects found directly (e.g. nuclei) / built from them (e.g. cells) |
| **Recipe (training)** | The settings that define a trained deconvolution model: optics, voxel size, light level, steps and seed |
| **Registration** | Aligning frames (time points or Z planes) so the same structure is in the same place; rigid moves and turns, affine also scales, non-rigid warps locally |
| **Seeded watershed** | Region growing from seeds over an image "landscape"; regions meet at ridges |
| **Segmentation** | Assigning every pixel to an object or background |
| **Skeleton** | One-voxel-wide centre line of a shape |
| **Sholl analysis** | Counting branch crossings at increasing distances from the cell body |
| **Voxel** | 3D pixel, with a size in µm |

---

## 18. References

**Software**

- napari: Sofroniew N, Lambert T, Bokota G, et al. napari: a multi-dimensional image viewer for
  Python. Zenodo. [doi:10.5281/zenodo.3555620](https://doi.org/10.5281/zenodo.3555620)
- scikit-image: van der Walt S, Schönberger JL, Nunez-Iglesias J, et al. scikit-image: image
  processing in Python. *PeerJ* 2:e453 (2014). [doi:10.7717/peerj.453](https://doi.org/10.7717/peerj.453)
- skan: Nunez-Iglesias J, Blanch AJ, Looker O, Dixon MW, Tilley L. A new Python library to
  analyse skeleton images confirms malaria parasite remodelling of the red blood cell
  membrane skeleton. *PeerJ* 6:e4312 (2018). [doi:10.7717/peerj.4312](https://doi.org/10.7717/peerj.4312)
- VTEA: Winfree S, Khan S, Micanovic R, et al. Quantitative three-dimensional tissue cytometry
  to study kidney tissue and resident immune cells. *J Am Soc Nephrol* 28:2108–2118 (2017).
  [doi:10.1681/ASN.2016091027](https://doi.org/10.1681/ASN.2016091027);
  vtea-core: [github.com/winfrees/vtea-python](https://github.com/winfrees/vtea-python)
- VTEA integrated cytometry: Winfree S, et al. Integrated cytometry with machine learning
  applied to high-content imaging of human kidney tissue for in situ cell classification and
  neighborhood analysis. *Lab Invest* 103:100104 (2023).
  [doi:10.1016/j.labinv.2023.100104](https://doi.org/10.1016/j.labinv.2023.100104)
  (PMID [36867975](https://pubmed.ncbi.nlm.nih.gov/36867975/))
- igraph: Csardi G, Nepusz T. The igraph software package for complex network research.
  *InterJournal Complex Systems* 1695 (2006). [igraph.org](https://igraph.org)
- openTSNE: Poličar PG, Stražar M, Zupan B. openTSNE: a modular Python library for t-SNE
  dimensionality reduction and embedding. *J Stat Softw* 109(3):1–30 (2024).
  [doi:10.18637/jss.v109.i03](https://doi.org/10.18637/jss.v109.i03)
- CellProfiler: Stirling DR, Swain-Bowden MJ, Lucas AM, Carpenter AE, Cimini BA, Goodman A.
  CellProfiler 4: improvements in speed, utility and usability. *BMC Bioinformatics* 22:433
  (2021). [doi:10.1186/s12859-021-04344-9](https://doi.org/10.1186/s12859-021-04344-9)

**Processing**

- Dunn KW, Lorenz KS, Salama P, Delp EJ. IMART software for correction of motion artifacts in
  images collected in intravital microscopy. *IntraVital* 3:e28210 (2014).
  [doi:10.4161/intv.28210](https://doi.org/10.4161/intv.28210)
- Guizar-Sicairos M, Thurman ST, Fienup JR. Efficient subpixel image registration algorithms.
  *Opt Lett* 33:156–158 (2008). [doi:10.1364/OL.33.000156](https://doi.org/10.1364/OL.33.000156)
- Reddy BS, Chatterji BN. An FFT-based technique for translation, rotation, and
  scale-invariant image registration. *IEEE Trans Image Process* 5:1266–1271 (1996).
  [doi:10.1109/83.506761](https://doi.org/10.1109/83.506761)
- Lucas BD, Kanade T. An iterative image registration technique with an application to stereo
  vision. *Proc. 7th International Joint Conference on Artificial Intelligence*, 674–679 (1981).
- Peng T, Thorn K, Schroeder T, et al. A BaSiC tool for background and shading correction of
  optical microscopy images. *Nat Commun* 8:14836 (2017).
  [doi:10.1038/ncomms14836](https://doi.org/10.1038/ncomms14836)
- Kumar A, McNally KE, Zhang Y, et al. Multispectral live-cell imaging with uncompromised
  spatiotemporal resolution. *Nat Photonics* 19:1146–1156 (2025).
  [doi:10.1038/s41566-025-01745-7](https://doi.org/10.1038/s41566-025-01745-7)
- Shepp LA, Vardi Y. Maximum likelihood reconstruction for emission tomography. *IEEE Trans Med
  Imaging* 1:113–122 (1982). [doi:10.1109/TMI.1982.4307558](https://doi.org/10.1109/TMI.1982.4307558)
- Lee DD, Seung HS. Learning the parts of objects by non-negative matrix factorization. *Nature*
  401:788–791 (1999). [doi:10.1038/44565](https://doi.org/10.1038/44565)
- Araújo MCU, Saldanha TCB, Galvão RKH, et al. The successive projections algorithm for variable
  selection in spectroscopic multicomponent analysis. *Chemom Intell Lab Syst* 57:65–73 (2001).
  [doi:10.1016/S0169-7439(01)00119-8](https://doi.org/10.1016/S0169-7439(01)00119-8)
- Krull A, Buchholz T-O, Jug F. Noise2Void – learning denoising from single noisy images.
  *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2129–2137 (2019).
  [doi:10.1109/CVPR.2019.00223](https://doi.org/10.1109/CVPR.2019.00223). The network masks pixels as
  Noise2Void2 does: Höck E, Buchholz T-O, Brachmann A, Jug F, Freytag A. N2V2 – fixing Noise2Void
  checkerboard artifacts with modified sampling strategies and a tweaked network architecture.
  *ECCV 2022 Workshops*. [arXiv:2211.08512](https://arxiv.org/abs/2211.08512)
- Richardson WH. Bayesian-based iterative method of image restoration. *J Opt Soc Am*
  62:55–59 (1972). [doi:10.1364/JOSA.62.000055](https://doi.org/10.1364/JOSA.62.000055)
- Lucy LB. An iterative technique for the rectification of observed distributions. *Astron J*
  79:745–754 (1974). [doi:10.1086/111605](https://doi.org/10.1086/111605)
- Guo M, Li Y, Su Y, et al. Rapid image deconvolution and multiview fusion for optical
  microscopy. *Nat Biotechnol* 38:1337–1346 (2020).
  [doi:10.1038/s41587-020-0560-x](https://doi.org/10.1038/s41587-020-0560-x)
- Gibson SF, Lanni F. Experimental test of an analytical model of aberration in an
  oil-immersion objective lens used in three-dimensional light microscopy. *J Opt Soc Am A*
  8:1601–1613 (1991). [doi:10.1364/JOSAA.8.001601](https://doi.org/10.1364/JOSAA.8.001601)
- Li Y, Su Y, Guo M, et al. Incorporating the image formation process into deep learning
  improves network performance. *Nat Methods* 19:1427–1437 (2022).
  [doi:10.1038/s41592-022-01652-7](https://doi.org/10.1038/s41592-022-01652-7). The network is
  ported from the authors' RLN-package (MIT licence).
- Dey N, Blanc-Feraud L, Zimmer C, et al. Richardson–Lucy algorithm with total variation
  regularization for 3D confocal microscope deconvolution. *Microsc Res Tech* 69:260–266
  (2006). [doi:10.1002/jemt.20294](https://doi.org/10.1002/jemt.20294)

**Segmentation**

- Schmidt U, Weigert M, Broaddus C, Myers G. Cell detection with star-convex polygons. In:
  *Medical Image Computing and Computer Assisted Intervention – MICCAI 2018*, LNCS 11071:265–273
  (2018). [doi:10.1007/978-3-030-00934-2_30](https://doi.org/10.1007/978-3-030-00934-2_30)
- Weigert M, Schmidt U, Haase R, Sugawara K, Myers G. Star-convex polyhedra for 3D object
  detection and segmentation in microscopy. *Proc. IEEE Winter Conference on Applications of
  Computer Vision (WACV)*, 3655–3662 (2020).
  [doi:10.1109/WACV45572.2020.9093435](https://doi.org/10.1109/WACV45572.2020.9093435)
- Goldsborough T, et al. A novel channel invariant architecture for the segmentation of cells and
  nuclei in multiplexed images using InstanSeg. *bioRxiv* 2024.09.04.611150 (2024).
  [doi:10.1101/2024.09.04.611150](https://doi.org/10.1101/2024.09.04.611150)
- Buswinka CJ, Osgood RT, Simikyan RG, Rosenberg DB, Indzhykulian AA. The hair cell analysis toolbox is a
  precise and fully automated pipeline for whole cochlea hair cell quantification. *PLoS Biol* 21:e3002041
  (2023).
- Ravi N, et al. SAM 2: segment anything in images and videos. *arXiv* 2408.00714 (2024).
  [doi:10.48550/arXiv.2408.00714](https://doi.org/10.48550/arXiv.2408.00714)
- Archit A, et al. Segment Anything for Microscopy 2. *bioRxiv* 2026.11.12.766082 (2026).
  [doi:10.64898/2026.11.12.766082](https://doi.org/10.64898/2026.11.12.766082)
- Stringer C, Wang T, Michaelos M, Pachitariu M. Cellpose: a generalist algorithm for cellular
  segmentation. *Nat Methods* 18:100–106 (2021). [doi:10.1038/s41592-020-01018-x](https://doi.org/10.1038/s41592-020-01018-x)
- Pachitariu M, Stringer C. Cellpose 2.0: how to train your own model. *Nat Methods*
  19:1634–1641 (2022). [doi:10.1038/s41592-022-01663-4](https://doi.org/10.1038/s41592-022-01663-4)
- Stringer C, Pachitariu M. Cellpose3: one-click image restoration for improved cellular
  segmentation. *Nat Methods* 22:592–599 (2025). [doi:10.1038/s41592-025-02595-5](https://doi.org/10.1038/s41592-025-02595-5)
- Pachitariu M, Rariden M, Stringer C. Cellpose-SAM: superhuman generalization for cellular
  segmentation. *bioRxiv* (2025). [doi:10.1101/2025.04.28.651001](https://doi.org/10.1101/2025.04.28.651001)
- Vincent L, Soille P. Watersheds in digital spaces: an efficient algorithm based on
  immersion simulations. *IEEE Trans Pattern Anal Mach Intell* 13:583–598 (1991).
  [doi:10.1109/34.87344](https://doi.org/10.1109/34.87344)
- Neubert P, Protzel P. Compact watershed and preemptive SLIC. *Proc. 22nd International
  Conference on Pattern Recognition* (2014). [doi:10.1109/ICPR.2014.181](https://doi.org/10.1109/ICPR.2014.181)
- Jones TR, Carpenter A, Golland P. Voronoi-based segmentation of cells on image manifolds.
  *Computer Vision for Biomedical Image Applications*, LNCS 3765:535–543 (2005).
  [doi:10.1007/11569541_54](https://doi.org/10.1007/11569541_54)
- Otsu N. A threshold selection method from gray-level histograms. *IEEE Trans Syst Man
  Cybern* 9:62–66 (1979). [doi:10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
- Li CH, Tam PKS. An iterative algorithm for minimum cross entropy thresholding. *Pattern
  Recognit Lett* 19:771–776 (1998). [doi:10.1016/S0167-8655(98)00057-9](https://doi.org/10.1016/S0167-8655(98)00057-9)
- Zack GW, Rogers WE, Latt SA. Automatic measurement of sister chromatid exchange frequency.
  *J Histochem Cytochem* 25:741–753 (1977). [doi:10.1177/25.7.70454](https://doi.org/10.1177/25.7.70454)
- Yen JC, Chang FJ, Chang S. A new criterion for automatic multilevel thresholding. *IEEE
  Trans Image Process* 4:370–378 (1995). [doi:10.1109/83.366472](https://doi.org/10.1109/83.366472)
- Zuiderveld K. Contrast limited adaptive histogram equalization. In: Heckbert PS (ed.),
  *Graphics Gems IV*, Academic Press, 474–485 (1994).
- Beucher S, Meyer F. The morphological approach to segmentation: the watershed
  transformation. In: Dougherty ER (ed.), *Mathematical Morphology in Image Processing*,
  Marcel Dekker, 433–481 (1993).

**Cytometry and clustering**

- Bendall SC, Simonds EF, Qiu P, et al. Single-cell mass cytometry of differential immune and
  drug responses across a human hematopoietic continuum. *Science* 332:687–696 (2011).
  [doi:10.1126/science.1198704](https://doi.org/10.1126/science.1198704)
- Maecker HT, McCoy JP, Nussenblatt R. Standardizing immunophenotyping for the Human
  Immunology Project. *Nat Rev Immunol* 12:191–200 (2012). [doi:10.1038/nri3158](https://doi.org/10.1038/nri3158)
- McInnes L, Healy J, Melville J. UMAP: Uniform Manifold Approximation and Projection for
  dimension reduction. *arXiv* 1802.03426 (2018). [arxiv.org/abs/1802.03426](https://arxiv.org/abs/1802.03426)
- van der Maaten L, Hinton G. Visualizing data using t-SNE. *J Mach Learn Res* 9:2579–2605
  (2008). [jmlr.org/papers/v9/vandermaaten08a.html](https://www.jmlr.org/papers/v9/vandermaaten08a.html)
- Traag VA, Waltman L, van Eck NJ. From Louvain to Leiden: guaranteeing well-connected
  communities. *Sci Rep* 9:5233 (2019). [doi:10.1038/s41598-019-41695-z](https://doi.org/10.1038/s41598-019-41695-z)
- Blondel VD, Guillaume JL, Lambiotte R, Lefebvre E. Fast unfolding of communities in large
  networks. *J Stat Mech* P10008 (2008). [doi:10.1088/1742-5468/2008/10/P10008](https://doi.org/10.1088/1742-5468/2008/10/P10008)
- Schürch CM, Bhate SS, Barlow GL, et al. Coordinated cellular neighborhoods orchestrate
  antitumoral immunity at the colorectal cancer invasive front. *Cell* 182:1341–1359 (2020).
  [doi:10.1016/j.cell.2020.07.005](https://doi.org/10.1016/j.cell.2020.07.005)
- Street K, Risso D, Fletcher RB, et al. Slingshot: cell lineage and pseudotime inference for
  single-cell transcriptomics. *BMC Genomics* 19:477 (2018).
  [doi:10.1186/s12864-018-4772-0](https://doi.org/10.1186/s12864-018-4772-0)
- Van den Berge K, Roux de Bézieux H, Street K, et al. Trajectory-based differential
  expression analysis for single-cell sequencing data. *Nat Commun* 11:1201 (2020).
  [doi:10.1038/s41467-020-14766-3](https://doi.org/10.1038/s41467-020-14766-3)
- Asghari M, Sabo AR, Barwinska D, et al. Integration of spatial protein imaging and
  transcriptomics in the human kidney tracks the regenerative potential of proximal tubules.
  *Sci Adv* 11:eadv8918 (2025). [doi:10.1126/sciadv.adv8918](https://doi.org/10.1126/sciadv.adv8918)
- Levine JH, Simonds EF, Bendall SC, et al. Data-driven phenotypic dissection of AML reveals
  progenitor-like cells that correlate with prognosis. *Cell* 162:184–197 (2015).
  [doi:10.1016/j.cell.2015.05.047](https://doi.org/10.1016/j.cell.2015.05.047)
- Woloshuk A, Khochare S, Almulhim AF, et al. In situ classification of cell types in human
  kidney tissue using 3D nuclear staining. *Cytometry A* 99:707–721 (2021).
  [doi:10.1002/cyto.a.24274](https://doi.org/10.1002/cyto.a.24274)
- Benjamini Y, Hochberg Y. Controlling the false discovery rate: a practical and powerful
  approach to multiple testing. *J R Stat Soc B* 57:289–300 (1995).
  [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
- Lloyd SP. Least squares quantization in PCM. *IEEE Trans Inf Theory* 28:129–137 (1982).
  [doi:10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489)
- Schwarz G. Estimating the dimension of a model. *Ann Stat* 6:461–464 (1978).
  [doi:10.1214/aos/1176344136](https://doi.org/10.1214/aos/1176344136)

**Filament tracing**

- Sato Y, Nakajima S, Shiraga N, et al. Three-dimensional multi-scale line filter for
  segmentation and visualization of curvilinear structures in medical images. *Med Image
  Anal* 2:143–168 (1998). [doi:10.1016/S1361-8415(98)80009-1](https://doi.org/10.1016/S1361-8415(98)80009-1)
- Lee TC, Kashyap RL, Chu CN. Building skeleton models via 3-D medial surface/axis thinning
  algorithms. *CVGIP: Graph Models Image Process* 56:462–478 (1994).
  [doi:10.1006/cgip.1994.1042](https://doi.org/10.1006/cgip.1994.1042)
- Dijkstra EW. A note on two problems in connexion with graphs. *Numer Math* 1:269–271 (1959).
  [doi:10.1007/BF01386390](https://doi.org/10.1007/BF01386390)
- Sholl DA. Dendritic organization in the neurons of the visual and motor cortices of the
  cat. *J Anat* 87:387–406 (1953). [PMC1244622](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC1244622/)
- Cannon RC, Turner DA, Pyapali GK, Wheal HV. An on-line archive of reconstructed hippocampal
  neurons. *J Neurosci Methods* 84:49–54 (1998). [doi:10.1016/S0165-0270(98)00091-0](https://doi.org/10.1016/S0165-0270(98)00091-0)

**Evaluation and good practice**

- Caicedo JC, Goodman A, Karhohs KW, et al. Nucleus segmentation across imaging experiments:
  the 2018 Data Science Bowl. *Nat Methods* 16:1247–1253 (2019).
  [doi:10.1038/s41592-019-0612-7](https://doi.org/10.1038/s41592-019-0612-7)
- Kirillov A, He K, Girshick R, Rother C, Dollár P. Panoptic segmentation. *Proc. IEEE/CVF
  CVPR* 9404–9413 (2019). [doi:10.1109/CVPR.2019.00963](https://doi.org/10.1109/CVPR.2019.00963)
- Waters JC. Accuracy and precision in quantitative fluorescence microscopy. *J Cell Biol*
  185:1135–1148 (2009). [doi:10.1083/jcb.200903097](https://doi.org/10.1083/jcb.200903097)
- Aaron J, Chew TL. A guide to accurate reporting in digital image processing — can anyone
  reproduce your quantitative analysis? *J Cell Sci* 134:jcs254151 (2021).
  [doi:10.1242/jcs.254151](https://doi.org/10.1242/jcs.254151)
- Senft RA, Diaz-Rohrer B, Colarusso P, et al. A biologist's guide to planning and performing
  quantitative bioimaging experiments. *PLoS Biol* 21:e3002167 (2023).
  [doi:10.1371/journal.pbio.3002167](https://doi.org/10.1371/journal.pbio.3002167)
- Schmied C, Nelson MS, Avilov S, et al. Community-developed checklists for publishing images
  and image analyses. *Nat Methods* 21:170–181 (2024).
  [doi:10.1038/s41592-023-01987-9](https://doi.org/10.1038/s41592-023-01987-9)
