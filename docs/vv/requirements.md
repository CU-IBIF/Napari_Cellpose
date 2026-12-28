# IBIF napari: V&V requirements

Generated from `src/ibif_napari/vv/requirements.py` (`ibif-napari-vv requirements > docs/vv/requirements.md`). Do not edit by hand.

*Verification* compares the tool with an independent calculation of the same thing; *validation* compares it with the synthetic truth, within a tolerance.

| ID | Area | Requirement | Feature | Kind |
|---|---|---|---|---|
| VV-H-01 | Harness | Metrics are correct | V&V suite (metrics) | verification |
| VV-IO-01 | File reading | Zeiss CZI files open with the right data and metadata | Drag-and-drop reader (.czi) | verification |
| VV-IO-02 | File reading | Leica LIF files open the chosen image correctly | Drag-and-drop reader (.lif) with image chooser | verification |
| VV-SEG-01 | Segmentation | 2D nuclei are found and outlined | Segmentation section (2D image) | validation |
| VV-SEG-02 | Segmentation | 3D nuclei are found in true 3D mode | Segmentation section, mode 3D | validation |
| VV-SEG-03 | Segmentation | 3D nuclei by 2D planes + stitching | Segmentation section, mode 2D per plane + stitch | validation |
| VV-SEG-04 | Segmentation | Whole cells with a nuclear channel | Segmentation section, nuclear channel | validation |
| VV-SEG-05 | Segmentation | Robust to image noise | Segmentation section | validation |
| VV-SEG-06 | Segmentation | Segmenting a painted region | Segmentation section: Region, Draw…, Drop cells mostly outside the painted area | validation |
| VV-SEG-07 | Segmentation | Threshold + watershed does each step as specified | Segmentation section, Threshold + watershed tab | verification |
| VV-SEG-08 | Segmentation | Threshold + watershed finds nuclei in 2D and 3D | Segmentation section, Threshold + watershed tab (3D, and 2D per plane + stitch) | validation |
| VV-SEG-10 | Segmentation | StarDist finds nuclei in 2D and per plane in 3D | Segmentation section, StarDist tab (2D_versatile_fluo; Z stacks: 2D model per plane, stitched) | validation |
| VV-SEG-14 | Segmentation | InstanSeg finds nuclei and whole cells in one run | Segmentation section, InstanSeg tab | validation |
| VV-SEG-15 | Segmentation | Detect + classify turns a network's boxes into objects with a class | Segmentation section, Detect + classify tab; Measurements; Cytometry | validation |
| VV-SEG-16 | Segmentation | Inner and outer hair cells are found and told apart | Segmentation section, Detect + classify tab (Hair cells (HCAT), the tab's defaults) | validation |
| VV-SEG-17 | Segmentation | A click outlines the object clicked on | Segmentation section, Click to segment tab | validation |
| VV-SEG-09 | Segmentation | Touching nuclei are split by the watershed | Segmentation section, Threshold + watershed tab: Split touching objects | validation |
| VV-SEG-11 | Segmentation | Sum channels adds the channels exactly, without overflow | Segmentation section, all tabs: Image, Sum channels | verification |
| VV-SEG-12 | Segmentation | Whole cells are found in the sum of a nuclear and a cytoplasm channel | Segmentation section, Threshold + watershed tab: Image, Sum channels | validation |
| VV-SEG-13 | Segmentation | Cellpose finds whole cells in the sum of a nuclear and a cytoplasm channel | Segmentation section, Cellpose tab: Image, Sum channels (Nuclear channel: none) | validation |
| VV-CP3-01 | Cellpose 3 built in | Cellpose 3's models find the same objects as in real Cellpose 3 | Segmentation section, Cellpose tab: Model (cyto3, nuclei, a model file) | verification |
| VV-CP3-02 | Cellpose 3 built in | The automatic diameter equals real Cellpose 3's | Segmentation section, Cellpose tab: Diameter automatic | verification |
| VV-CP3-03 | Cellpose 3 built in | Restored images equal real Cellpose 3's | Processing section: Cellpose 3 restoration | verification |
| VV-CP3-04 | Cellpose 3 built in | Denoising a noisy image does not cost objects | Processing section: Cellpose 3 restoration, then Segmentation | validation |
| VV-CP3-05 | Cellpose 3 built in | Cellpose 3's models run as fast as in real Cellpose 3 | Segmentation section, Cellpose tab: Model (nuclei) | verification |
| VV-SEC-01 | Secondary objects | Expand grows objects by the set distance | Secondary objects section: Expand | verification |
| VV-SEC-02 | Secondary objects | Rings and rims have the set gap and width | Secondary objects section: Ring, Rim | verification |
| VV-SEC-03 | Secondary objects | Whole cells grown from nuclei match the true cells | Secondary objects section: Whole cells from these seeds (Cytoplasm, Membranes), Also add cytoplasm | validation |
| VV-SEC-04 | Secondary objects | Whole cells from a membrane stain stay within their membranes | Secondary objects section: Whole cells from these seeds, Channel shows: Membranes | validation |
| VV-SEC-05 | Secondary objects | Touching inclusions are split by the watershed | Secondary objects section: Structures inside each object, Find: Spots, Split touching: Watershed (distance); the '<objects> spots inclusions' layer | validation |
| VV-SEC-06 | Secondary objects | Every inclusion is linked to the one object it is in | Secondary objects section: Structures inside each object (both layers); Measurements section: parent and inclusions columns | verification |
| VV-SEC-07 | Secondary objects | Spots found by Cellpose | Secondary objects section: Structures inside each object, Find: Spots, Method: Cellpose | validation |
| VV-SEC-09 | Secondary objects | Cellpose spots stay within the memory free | Secondary objects section: Structures inside each object, Method: Cellpose, Cellpose in 3D: True 3D, Cellpose scaling: Enlarge to the spot diameter | verification |
| VV-SEC-10 | Secondary objects | Whole cells by the Segmentation tab's model take their seeds' numbers | Secondary objects section: Whole cells from these seeds, Cells by: Cellpose / StarDist (the model of Segmentation → Cellpose / StarDist) | verification |
| VV-PROC-01 | Processing | The pipeline runs its steps in order on a copy | Processing section: Pipeline, Run pipeline | verification |
| VV-PROC-02 | Processing | Stack registration recovers known shifts | Processing section: Stack registration, Correct along T / Z, Transform: Translation | validation |
| VV-PROC-03 | Processing | Stack registration recovers known rotations | Processing section: Stack registration, Transform: Rigid (translation + rotation) | validation |
| VV-PROC-04 | Processing | Registration moves every channel alike and leaves still frames alone | Processing section: Stack registration (Reference channel); Registration results: Apply to | verification |
| VV-PROC-05 | Processing | Affine and non-rigid registration undo deformation | Processing section: Stack registration, Transform: Affine / Non-rigid (after rigid) | validation |
| VV-PROC-06 | Processing | Registration takes the drift out of segmented cell tracks | Processing section: Stack registration + Segmentation (Threshold + watershed) + Measurements | validation |
| VV-PROC-07 | Processing | Registration keeps intensities | Processing section: Stack registration, Interpolation: Linear | verification |
| VV-PROC-08 | Processing | A pipeline gives the same result on a server | Processing section: Run on (a server or a connected cluster) | verification |
| VV-ILL-01 | Processing | Illumination correction recovers the shading | Processing section: Illumination correction (Flat-field, Estimate from) | validation |
| VV-ILL-02 | Processing | Illumination correction keeps intensities comparable | Processing section: Illumination correction (Camera offset, Z intensity decay) | validation |
| VV-UNM-01 | Processing | Spectral unmixing finds the amount of each dye | Processing section: Spectral unmixing (Method, Camera offset) | validation |
| VV-UNM-02 | Processing | Single-stained controls give the dyes' spectra | Processing section: Mixing matrix (A single-stained control) | validation |
| VV-UNM-03 | Processing | Spectra are found without controls | Processing section: Mixing matrix (This image, no controls) | validation |
| VV-DEC-01 | Processing | The computed PSF is the diffraction model | Processing section: Deconvolution (objective, microscope, wavelengths, pinhole) | verification |
| VV-DEC-02 | Processing | Deconvolution sharpens beads and keeps their intensities | Processing section: Deconvolution (Richardson–Lucy) | validation |
| VV-DEC-03 | Processing | Wiener–Butterworth needs fewer iterations | Processing section: Deconvolution, Method: Wiener–Butterworth (fast) | verification |
| VV-DEC-04 | Processing | Tiles and the GPU give the same deconvolution | Processing section: Deconvolution, Tile size, Use the GPU | verification |
| VV-DEC-05 | Processing | A PSF measured from beads is the microscope's | Processing section: Deconvolution: Measured PSF (Use these beads) | validation |
| VV-DL-01 | Processing | The bundled networks restore structures they never saw | Processing section: Deep-learning deconvolution (RLN) | validation |
| VV-DL-02 | Processing | The networks do not invent objects | Processing section: Deep-learning deconvolution (RLN) | validation |
| VV-DL-03 | Processing | Training a deconvolution model is reproducible | Processing section: Deep-learning deconvolution (RLN): Train a model for your microscope | verification |
| VV-DL-04 | Processing | A model used outside its training is reported | Processing section: Deep-learning deconvolution (RLN): Match the model's voxel size; the step's summary and records | verification |
| VV-DL-07 | Processing | Noise2Void removes noise and invents nothing | Processing section: Denoising (Noise2Void): Network: train on these images, 2D | validation |
| VV-SEC-08 | Secondary objects | Spots found by StarDist | Secondary objects section: Structures inside each object, Method: StarDist | validation |
| VV-MEAS-01 | Measurements | Object size in µm² / µm³ | Measurements section: area / volume, equivalent diameter | verification |
| VV-MEAS-02 | Measurements | Object centroids in µm | Measurements section: centroid Z/Y/X (µm), click a row to go to the object | verification |
| VV-MEAS-03 | Measurements | Intensity statistics per object | Measurements section: <channel> mean / median / min / max / std / sum | validation |
| VV-MEAS-04 | Measurements | Time series and joined tables | Measurements section: T column, All objects (one row per label) | validation |
| VV-MEAS-05 | Measurements | Measurements on segmented nuclei are accurate | Segmentation section + Measurements section | validation |
| VV-MEAS-06 | Measurements | Inclusions summarised in the objects around them | Measurements section: Summarise the inclusions inside each object (<inclusions> count, mean / median / sd / total area or volume, fraction, <channel> mean / total) | verification |
| VV-WS-01 | Saving | A saved workspace reopens exactly | Save workspace section: Save workspace / Open workspace | verification |
| VV-PROT-06 | Saving | The experiment record is complete | Protocol section: the experiment record; Save workspace / Open workspace | verification |
| VV-PROT-01 | Protocols | A session made into a protocol and replayed gives the same results | Protocol section: Make protocol from selected layers; ibif-napari-run | verification |
| VV-PROT-02 | Protocols | A protocol gives the same results wherever it runs | Protocol editor (Test here); ibif-napari-run (--server); Run batch… (Run on: a server, a Slurm cluster, a workstation); Batch jobs | verification |
| VV-PROT-03 | Protocols | Protocols reopen exactly and wrong ones are refused | Protocol files (*.ibif-protocol.json); ibif-napari-run | verification |
| VV-PROT-04 | Protocols | Dataset channels are matched to the protocol's inputs | ibif-napari-run (preflight, --check) | verification |
| VV-PROT-05 | Protocols | A stopped batch resumes with the same results | ibif-napari-run (resume) | verification |
| VV-PROT-07 | Protocols | A batch equals running each dataset by hand, and pools their tables | ibif-napari-run (results per dataset, pooled tables) | verification |
| VV-PROT-08 | Protocols | A region per dataset restricts a batch exactly as the Segmentation tab does | Run batch… (Region column), ibif-napari-run --regions | verification |
| VV-PROT-09 | Protocols | Gates and trained classifiers give the same classes in a batch as interactively | Protocol editor (Cytometry steps), Make protocol from session (and their Cytometry), Cytometry: Open a batch's pooled table… | verification |
| VV-SPA-01 | Spatial hierarchy | Neighbourhoods are drawn around every object and overlap | Cytometry workbench, Neighbourhoods tab: Run, Make a level from this (memberships column) | verification |
| VV-SPA-02 | Spatial hierarchy | Neighbourhood types and regions recover known tissue structure | Neighbourhoods tab at two levels (cells, then their windows), Make regions… | validation |
| VV-SPA-03 | Spatial hierarchy | Moving between levels is exact | Cytometry workbench: Follow selection to, Show on image (at a level), Columns from levels…, Save workspace / Open workspace | verification |

## VV-H-01: Metrics are correct

**Requirement.** The V&V metrics shall score a perfect segmentation as perfect and known defects exactly as defined.

**Feature.** V&V suite (metrics)

**Method.** Test: a renumbered truth, and the truth with one object removed, one false object added, two objects merged and one split.

**Acceptance criteria.**

- perfect: F1 = AP = mean IoU = 1, no splits or merges
- defects: recall, precision, AP and split/merge counts equal their hand-computed values

*scenes: `nuclei_2d`*

## VV-IO-01: Zeiss CZI files open with the right data and metadata

**Requirement.** Opening a CZI file shall give one layer per channel with the file's pixel values, channel names and voxel size (µm), and Z/Y/X axes.

**Feature.** Drag-and-drop reader (.czi)

**Method.** Test: write a synthetic 2-channel Z stack as CZI, open it with the plugin's reader and compare with what was written.

**Acceptance criteria.**

- pixel values identical
- channel names identical
- voxel size identical (to 1e-6 µm)

*scenes: `cells_3d`; needs: czi*

## VV-IO-02: Leica LIF files open the chosen image correctly

**Requirement.** Opening a LIF file with several images shall offer them in a chooser and give the chosen image's pixel values, channel names, voxel size and time interval.

**Feature.** Drag-and-drop reader (.lif) with image chooser

**Method.** Test: write a synthetic LIF with two images (one a time series), choose each, compare with what was written.

**Acceptance criteria.**

- both images listed
- pixel values identical
- channel names identical
- voxel size and time interval identical (to 1e-6)

*scenes: `timelapse_3d`; needs: lif*

## VV-SEG-01: 2D nuclei are found and outlined

**Requirement.** Cellpose segmentation of a 2D nuclear image shall find the nuclei and outline them accurately.

**Feature.** Segmentation section (2D image)

**Method.** Test on the nuclei_2d scene (SNR 12).

**Acceptance criteria.**

- F1 at IoU 0.5 >= 0.9
- mean IoU of matched nuclei >= 0.75
- |count error| <= 10%

*scenes: `nuclei_2d`; needs: segmentation*

## VV-SEG-02: 3D nuclei are found in true 3D mode

**Requirement.** Cellpose in true 3D mode, with the anisotropy taken from the voxel size, shall find and outline nuclei in an anisotropic Z stack.

**Feature.** Segmentation section, mode 3D

**Method.** Test on the nuclei_3d scene (Z step 1 µm, pixels 0.5 µm).

**Acceptance criteria.**

- F1 at IoU 0.5 >= 0.85
- mean IoU of matched nuclei >= 0.65

*scenes: `nuclei_3d`; needs: segmentation*

## VV-SEG-03: 3D nuclei by 2D planes + stitching

**Requirement.** Segmenting each plane and stitching the planes shall give whole 3D nuclei.

**Feature.** Segmentation section, mode 2D per plane + stitch

**Method.** Test on the nuclei_3d scene.

**Acceptance criteria.**

- F1 at IoU 0.5 >= 0.8

*scenes: `nuclei_3d`; needs: segmentation*

## VV-SEG-04: Whole cells with a nuclear channel

**Requirement.** Cellpose with a cell (cytoplasm) channel and a nuclear channel shall find and outline whole cells.

**Feature.** Segmentation section, nuclear channel

**Method.** Test on the cells_2d scene.

**Acceptance criteria.**

- F1 at IoU 0.5 >= 0.8
- mean IoU of matched cells >= 0.7

*scenes: `cells_2d`; needs: segmentation*

## VV-SEG-05: Robust to image noise

**Requirement.** Segmentation quality shall hold up as the signal-to-noise ratio (SNR) falls to levels seen in live-cell imaging.

**Feature.** Segmentation section

**Method.** Test on the same nuclei at SNR 20, 8, 4 and 2 (SNR 2 is reported only).

**Acceptance criteria.**

- F1 at IoU 0.5 >= 0.9 at SNR 20 and 8
- F1 at IoU 0.5 >= 0.7 at SNR 4

*scenes: `snr_20`, `snr_8`, `snr_4`, `snr_2`; needs: segmentation*

## VV-SEG-06: Segmenting a painted region

**Requirement.** Segmenting only a painted region shall read only the region's bounding box, place the result correctly over the image, keep only objects mostly inside the painted area, and find them as well as a whole-image run does.

**Feature.** Segmentation section: Region, Draw…, Drop cells mostly outside the painted area

**Method.** Test: paint a disc over part of nuclei_2d, run the panel's region steps (region_crop, painted_mask, segment, keep_inside) and compare with the true nuclei mostly inside the disc, cut to the region's bounding box (what the run sees).

**Acceptance criteria.**

- the image read is the region's bounding box
- no object mostly outside the painted area
- F1 at IoU 0.5 within 0.05 of the whole-image F1 (or better)

*scenes: `nuclei_2d`; needs: segmentation*

## VV-SEG-07: Threshold + watershed does each step as specified

**Requirement.** The Threshold + watershed tab shall threshold at the value the chosen method gives, label connected components exactly, and split objects only within the foreground, numbering them 1..n.

**Feature.** Segmentation section, Threshold + watershed tab

**Method.** Test on nuclei_2d and nuclei_3d against an independent calculation with SciPy / scikit-image: the Otsu threshold of the same normalised, smoothed image; connected components of the same foreground; a manual threshold with no smoothing or clean-up against the plain image > value.

**Acceptance criteria.**

- threshold = Otsu of the processed image (relative error <= 1e-09)
- Split: none gives exactly the connected components of the foreground
- the watershed objects cover exactly the foreground, and each lies within one component
- objects numbered 1..n, none smaller than the minimum size
- manual threshold: objects = connected components of image > value, exactly

*scenes: `nuclei_2d`, `nuclei_3d`*

## VV-SEG-08: Threshold + watershed finds nuclei in 2D and 3D

**Requirement.** With its defaults, the Threshold + watershed tab shall find and outline separated nuclei in 2D and in anisotropic 3D stacks, also at low signal-to-noise. (It needs no GPU or model, so it is checked on every run, whichever segmentation back-end is chosen.)

**Feature.** Segmentation section, Threshold + watershed tab (3D, and 2D per plane + stitch)

**Method.** Test on nuclei_2d (SNR 12), snr_4 and nuclei_3d (Z step 1 µm, pixels 0.5 µm), with the tab's defaults: smoothing 1 px, Otsu, fill holes, distance watershed, min size 15.

**Acceptance criteria.**

- 2D: F1 at IoU 0.5 >= 0.9, mean IoU >= 0.8
- SNR 4: F1 at IoU 0.5 >= 0.85
- 3D: F1 at IoU 0.5 >= 0.85, mean IoU >= 0.75
- 3D by 2D planes + stitching: F1 at IoU 0.5 >= 0.85

*scenes: `nuclei_2d`, `snr_4`, `nuclei_3d`*

## VV-SEG-10: StarDist finds nuclei in 2D and per plane in 3D

**Requirement.** The StarDist tab shall segment nuclei with StarDist's pretrained fluorescence model in 2D, and in a Z stack plane by plane with the planes stitched.

**Feature.** Segmentation section, StarDist tab (2D_versatile_fluo; Z stacks: 2D model per plane, stitched)

**Method.** Test on nuclei_2d and nuclei_3d with real StarDist on the CPU and the tab's defaults (the model's own probability and overlap thresholds, scale 1, stitch threshold 0.3).

**Acceptance criteria.**

- 2D: F1 at IoU 0.5 >= 0.9 and mean IoU >= 0.8
- 3D per plane, stitched: F1 at IoU 0.5 >= 0.9

*scenes: `nuclei_2d`, `nuclei_3d`; needs: stardist*

## VV-SEG-14: InstanSeg finds nuclei and whole cells in one run

**Requirement.** The InstanSeg tab shall segment nuclei in 2D and, plane by plane with the planes stitched, in a Z stack; and whole cells with their nuclei from several channels in one run, each nucleus with the number of its cell.

**Feature.** Segmentation section, InstanSeg tab

**Method.** Test with real InstanSeg on the CPU and the tab's defaults: single_channel_nuclei on nuclei_2d and nuclei_3d; fluorescence_nuclei_and_cells (Cells and nuclei) on the nuclear and cytoplasm channels of cells_2d, and of cells_3d with the nuclear channel chosen. Whole cells in the Z stack are reported without a limit: the model is 2D and splits some of them between planes. Where Cellpose runs too, its results on the same scenes, and both methods' on the noise scenes, are listed side by side, without a limit.

**Acceptance criteria.**

- nuclei, 2D: F1 at IoU 0.5 >= 0.9 and mean IoU >= 0.8
- nuclei, 3D per plane, stitched: F1 at IoU 0.5 >= 0.9
- whole cells, 2D: F1 at IoU 0.5 >= 0.85 and mean IoU >= 0.8
- their nuclei, 2D: F1 at IoU 0.5 >= 0.85
- their nuclei, 3D, with the nuclear channel: F1 at IoU 0.5 >= 0.7
- every nucleus has the number of the cell it lies in

*scenes: `nuclei_2d`, `nuclei_3d`, `cells_2d`, `cells_3d`, `snr_20`, `snr_8`, `snr_4`, `snr_2`; needs: instanseg*

## VV-SEG-15: Detect + classify turns a network's boxes into objects with a class

**Requirement.** The Detect + classify tab shall run a detector over the whole image in overlapping tiles at the detector's pixel size, count an object seen in two tiles once, make one object per box (or name the objects of another segmentation), and carry each object's class to Measurements and Cytometry.

**Feature.** Segmentation section, Detect + classify tab; Measurements; Cytometry

**Method.** Test on a drawn scene of four rows of cells at half the detector's pixel size, with a stand-in network that finds every whole bright area of a tile. It tests everything but the trained network (VV-SEG-16).

**Acceptance criteria.**

- every cell is found once, with its class
- every side of every box is within 2.0 px of the truth
- every ellipse's area is within 0.05 (relative) of its round cell's
- Name existing objects: every object keeps its number and pixels, and gets its class
- in a Z stack, the objects of the projection are on every plane
- Cytometry counts the objects of each class that were drawn

*needs: torch*

## VV-SEG-16: Inner and outer hair cells are found and told apart

**Requirement.** The Detect + classify tab's hair cell model shall find the hair cells of the cochlea in fluorescence images of their hair bundles and cell bodies, and tell inner from outer ones.

**Feature.** Segmentation section, Detect + classify tab (Hair cells (HCAT), the tab's defaults)

**Method.** Test with the published weights on the CPU, on 10 published images with boxes drawn by experts (zenodo.org/records/10476880, CC BY 4.0): the first image under 30 MB of each lab whose description names both stains and the pixel size, large ones cropped where they have the most cells. Some of these images were probably used to train the model, so new images may score lower.

**Acceptance criteria.**

- all images together: F1 (boxes, IoU 0.3) >= 0.85
- all images together: mean share of inner and of outer hair cells given their class >= 0.9

*needs: hair_cells*

## VV-SEG-17: A click outlines the object clicked on

**Requirement.** The Click to segment tab shall outline the object that is clicked on, improve the outline with further clicks on and beside the object, and follow it through a Z stack.

**Feature.** Segmentation section, Click to segment tab

**Method.** Test with the tab's default micro-sam 2 model on the CPU. Every nucleus of nuclei_2d and every cell of cells_2d (cytoplasm channel) is clicked once at its deepest point, then up to twice more where the outline is most wrong, on or off the object as a person would. The six largest nuclei of nuclei_3d are clicked once on their largest plane and followed.

**Acceptance criteria.**

- nuclei, 2D: mean IoU after one click >= 0.8
- whole cells, 2D: mean IoU after one click >= 0.7
- 2D, both: mean IoU after up to two corrections >= 0.8
- nuclei, 3D: mean IoU, followed from one click >= 0.7
- every outline holds the click it was made from

*scenes: `nuclei_2d`, `cells_2d`, `nuclei_3d`; needs: clicks*

## VV-SEG-09: Touching nuclei are split by the watershed

**Requirement.** Nuclei that touch shall be separated by the watershed rather than merged as one connected component.

**Feature.** Segmentation section, Threshold + watershed tab: Split touching objects

**Method.** Test on touching_2d and touching_3d (nuclei packed so that some press into each other), with the distance watershed (default) and with connected components only.

**Acceptance criteria.**

- with the watershed: F1 at IoU 0.5 >= 0.85 in 2D and 3D
- the watershed's F1 is at least 0.05 higher than connected components alone
- the watershed merges fewer nuclei than connected components

*scenes: `touching_2d`, `touching_3d`*

## VV-SEG-11: Sum channels adds the channels exactly, without overflow

**Requirement.** With Sum channels, the Segmentation tabs shall segment the pixel-by-pixel sum of the ticked channels, made in a type wide enough that no sum overflows or wraps round, placed over the first channel, made once and reused; channels of different shapes shall be refused, and one chosen channel shall be segmented as itself, as before.

**Feature.** Segmentation section, all tabs: Image, Sum channels

**Method.** Test: the nuclei, cytoplasm and membrane channels of cells_3d (uint16), full-scale 8- and 16-bit pairs and a dask (lazily read) channel, summed by the plugin and by an independent 64-bit NumPy sum; the summed layer made in a napari viewer model.

**Acceptance criteria.**

- sum identical to the independent 64-bit sum (cells_3d, full-scale 8- and 16-bit, dask)
- two full-scale 16-bit channels sum to 131070 (no overflow); type float32
- the summed layer has the first channel's axes, scale and translate, and is made once
- different shapes refused; one channel gives that layer itself

*scenes: `cells_3d`; needs: napari*

## VV-SEG-12: Whole cells are found in the sum of a nuclear and a cytoplasm channel

**Requirement.** Segmenting the sum of a nuclear and a cytoplasm (cell body) channel shall give whole cells, nucleus included, as one object each.

**Feature.** Segmentation section, Threshold + watershed tab: Image, Sum channels

**Method.** Test on cells_2d and cells_3d (cytoplasm stain is dark over the nucleus) with the tab's defaults, on nuclei + cytoplasm; the nuclear channel alone is reported for comparison.

**Acceptance criteria.**

- F1 at IoU 0.5 against the true cells >= 0.85 in 2D and 3D
- mean IoU of matched cells >= 0.85 in 2D and 3D
- share of true nuclear pixels inside a found cell >= 0.95

*scenes: `cells_2d`, `cells_3d`*

## VV-SEG-13: Cellpose finds whole cells in the sum of a nuclear and a cytoplasm channel

**Requirement.** Cellpose on the sum of a nuclear and a cytoplasm channel, with no separate nuclear channel, shall find and outline whole cells.

**Feature.** Segmentation section, Cellpose tab: Image, Sum channels (Nuclear channel: none)

**Method.** Test on cells_2d with the chosen segmentation back-end, on nuclei + cytoplasm summed as the panel sums them.

**Acceptance criteria.**

- F1 at IoU 0.5 >= 0.8
- mean IoU of matched cells >= 0.7

*scenes: `cells_2d`; needs: segmentation*

## VV-CP3-01: Cellpose 3's models find the same objects as in real Cellpose 3

**Requirement.** Next to Cellpose 4, cyto3, nuclei and a Cellpose 3 model file shall give the objects that Cellpose 3.1.1.3 gives, in 2D, per plane with stitching, and in true 3D.

**Feature.** Segmentation section, Cellpose tab: Model (cyto3, nuclei, a model file)

**Method.** Test: the same scenes and settings here and in an environment with Cellpose 3.1.1.3 (nuclei_2d, cells_2d with the nuclear channel, nuclei_3d), object by object.

**Acceptance criteria.**

- each case: objects found, and >= 99% of them the same at IoU >= 0.99
- each case: object counts within 1%

*scenes: `nuclei_2d`, `cells_2d`, `nuclei_3d`; needs: cellpose3_copy, cellpose3_reference*

## VV-CP3-02: The automatic diameter equals real Cellpose 3's

**Requirement.** The diameter estimated by the size models of cyto3 and nuclei shall be that of Cellpose 3.1.1.3.

**Feature.** Segmentation section, Cellpose tab: Diameter automatic

**Method.** Test on nuclei_2d, against an environment with Cellpose 3.1.1.3.

**Acceptance criteria.**

- each model: relative difference <= 1%

*scenes: `nuclei_2d`; needs: cellpose3_copy, cellpose3_reference*

## VV-CP3-03: Restored images equal real Cellpose 3's

**Requirement.** Cellpose 3's denoise, deblur, upsample and one-click models shall give the images that Cellpose 3.1.1.3 gives.

**Feature.** Processing section: Cellpose 3 restoration

**Method.** Test on snr_4 with the models for cells and for nuclei, against an environment with Cellpose 3.1.1.3.

**Acceptance criteria.**

- each model: largest difference <= 0.0001 (the networks' 0-1 units)

*scenes: `snr_4`; needs: cellpose3_copy, cellpose3_reference*

## VV-CP3-04: Denoising a noisy image does not cost objects

**Requirement.** Segmenting an image denoised by the Cellpose 3 restoration step shall find the nuclei of a noisy image about as well as, or better than, segmenting the raw image with the same Cellpose 3 model. The effect on the outlines, of the other restoration models and on Cellpose 4's default model is reported.

**Feature.** Processing section: Cellpose 3 restoration, then Segmentation

**Method.** Test on 6 scenes (120 nuclei) at each of SNR 2, 4 and 8: the Processing step (denoise, nuclei), then the nuclei model on the raw and the restored images, against the truth; and Cellpose 4's default model on snr_2 and snr_4.

**Acceptance criteria.**

- nuclei model, each SNR, over its 120 nuclei: F1 at IoU 0.5 lost <= 0.05
- reported, not a criterion: the mean IoU of the outlines, and F1 on single scenes of 20 nuclei

*scenes: `snr_2`, `snr_4`; needs: cellpose3_copy, cellpose*

## VV-CP3-05: Cellpose 3's models run as fast as in real Cellpose 3

**Requirement.** Segmentation with the built-in Cellpose 3 shall not take longer than with Cellpose 3.1.1.3.

**Feature.** Segmentation section, Cellpose tab: Model (nuclei)

**Method.** Test on nuclei_2d on the CPU: the fastest of 7 runs here and in an environment with Cellpose 3.1.1.3, the median of 11 rounds, the two taking turns in new processes.

**Acceptance criteria.**

- time / real Cellpose 3's time <= 1.1

*scenes: `nuclei_2d`; needs: cellpose3_copy, cellpose3_reference*

## VV-SEC-01: Expand grows objects by the set distance

**Requirement.** Expand shall grow each object by the set distance in µm (anisotropic voxels included), keep its number, and give contested pixels to the nearer object.

**Feature.** Secondary objects section: Expand

**Method.** Test on the truth nuclei of cells_3d, against an independent distance calculation.

**Acceptance criteria.**

- every expanded pixel is within the distance of its own object
- every pixel within the distance of an object is assigned (to the nearest object)
- every object keeps its number and all of its pixels

*scenes: `cells_3d`*

## VV-SEC-02: Rings and rims have the set gap and width

**Requirement.** Ring shall make a band from the gap to gap + width outside each object, and Rim a band of the width inside it, in µm.

**Feature.** Secondary objects section: Ring, Rim

**Method.** Test on the truth nuclei of cells_3d.

**Acceptance criteria.**

- ring pixels lie between gap and gap + width from their own object
- rim pixels lie inside their object, closer than the width to its edge
- numbers kept

*scenes: `cells_3d`*

## VV-SEC-03: Whole cells grown from nuclei match the true cells

**Requirement.** Whole cells grown from nuclei in a cell channel shall match the true cells, each with its nucleus's number; the cytoplasm shall be the cell minus its nucleus.

**Feature.** Secondary objects section: Whole cells from these seeds (Cytoplasm, Membranes), Also add cytoplasm

**Method.** Test with the truth nuclei as seeds on cells_2d and cells_3d: the cytoplasm channel as Cytoplasm and the membrane channel as Membranes, with the panel's defaults (Otsu threshold x 1.0, no maximum distance). In the membrane channel the inside of each cell is as dark as the background.

**Acceptance criteria.**

- mean IoU with the true cells >= 0.8
- F1 at IoU 0.5 >= 0.9
- every cell has its seed's number, and no true cell's membrane is mostly another seed's number
- cytoplasm = cell minus nucleus, exactly

*scenes: `cells_2d`, `cells_3d`*

## VV-SEC-04: Whole cells from a membrane stain stay within their membranes

**Requirement.** Whole cells grown from nuclei in a membrane channel shall not depend on which automatic threshold is chosen, shall stop at their membrane without a maximum distance, and shall leave a cell that has no nucleus (or an enclosed lumen) empty rather than give it to a neighbour.

**Feature.** Secondary objects section: Whole cells from these seeds, Channel shows: Membranes

**Method.** Test with the truth nuclei as seeds on the membrane channel of cells_2d and cells_3d (the inside of each cell is as dark as the background), with smoothing 0.5 µm and no maximum distance: (1) Otsu, Li and Triangle; (2) the default Otsu, measuring how much of each grown cell lies outside its true cell and membrane; (3) each nucleus left out of the seeds in turn. A sweep of Threshold x from 0.3 to 1.5 is reported as evidence (not a criterion), to show the range where the method holds.

**Acceptance criteria.**

- Otsu, Li and Triangle give the same cells: mean IoU with Otsu's cells >= 0.95
- with each of them, mean IoU with the true cells >= 0.8
- share of grown voxels outside their true cell and its membrane <= 0.1
- no grown cell larger than 1.5 x its true cell
- a cell left without its nucleus: at most 0.05 of its inside taken by other cells

*scenes: `cells_2d`, `cells_3d`*

## VV-SEC-05: Touching inclusions are split by the watershed

**Requirement.** Structures inside each object shall tell touching inclusions apart with a seeded watershed (on by default), in 2D and in 3D stacks with anisotropic voxels, and number them one by one.

**Feature.** Secondary objects section: Structures inside each object, Find: Spots, Split touching: Watershed (distance); the '<objects> spots inclusions' layer

**Method.** Test on synthetic cells holding 1-3 spots (radius 0.4-0.5 µm) and, in about half of them, a pair of spots pressed together (4 scenes in 2D at 0.1 µm pixels, 4 in 3D at 0.3 x 0.1 x 0.1 µm, SNR 8), with Otsu, Size 1.5 µm and Smoothing 0.1 µm. The same is run without a split and with the intensity watershed (shown, not a criterion).

**Acceptance criteria.**

- mean F1 at IoU 0.5 >= 0.95, and >= 0.9 in every scene, in 2D and 3D
- inclusions counted exactly in a mean share >= 0.85 of the cells
- F1 at least 0.05 higher than without a split (mean of the scenes)

## VV-SEC-06: Every inclusion is linked to the one object it is in

**Requirement.** Each inclusion numbered one by one shall lie inside a single object; the layer numbered by object shall hold the same pixels with the object's number; the measurements shall give each inclusion the number of its object ('parent') and each object the number of its inclusions ('inclusions').

**Feature.** Secondary objects section: Structures inside each object (both layers); Measurements section: parent and inclusions columns

**Method.** Test on the VV-SEC-05 scenes, with every split method, against an independent count.

**Acceptance criteria.**

- inclusions spanning more than one object: 0
- pixels where the two layers disagree: 0
- inclusions whose 'parent' differs from the object they are in: 0
- objects whose 'inclusions' differs from the independent count: 0

## VV-SEC-07: Spots found by Cellpose

**Requirement.** Structures inside each object shall find spots with Cellpose (the default built-in model, where Segmentation → Cellpose runs) and give each spot to the object it lies in.

**Feature.** Secondary objects section: Structures inside each object, Find: Spots, Method: Cellpose

**Method.** Test on the VV-SEC-05 scenes (4 in 2D, 1 in 3D; SNR 8) with real Cellpose on the CPU, the panel's settings (spot diameter 0.9 µm, probability threshold 0, at most 50 % outside the object, Cellpose shown only the objects, 3D per plane and stitched, enlarged to the spot diameter). Intensity + watershed, and Cellpose without rescaling, on the same scenes are shown for comparison.

**Acceptance criteria.**

- mean F1 at IoU 0.5 >= 0.8 in 2D and in 3D
- every spot kept lies in a single object

*needs: cellpose*

## VV-SEC-09: Cellpose spots stay within the memory free

**Requirement.** When Cellpose, enlarging the image for small spots, would need more memory than it may use, Structures inside each object shall show it the objects in groups that each fit, with the same spots as in one go, numbered one by one; and where one object alone does not fit it shall say what to change instead of running out of memory.

**Feature.** Secondary objects section: Structures inside each object, Method: Cellpose, Cellpose in 3D: True 3D, Cellpose scaling: Enlarge to the spot diameter

**Method.** Test on the VV-SEC-05 3D scenes with Cellpose's settings for spots of 0.5 µm in true 3D (enlarged 2x, Z stretched 3x), a memory budget of a quarter of what one call would need, and a stand-in for Cellpose (the spots above half the brightness) run as the step runs it. The reported case (351 planes of 2992 x 2992) is estimated as a check of the memory model.

**Acceptance criteria.**

- the reported case is estimated above 35 GiB (the array Cellpose failed to allocate)
- every Cellpose call within the budget, and more than one call
- spots found in groups identical, voxel for voxel, to those found in one go
- inclusions numbered 1...n without gaps or repeats
- a budget below one object: refused with the settings to change

## VV-SEC-10: Whole cells by the Segmentation tab's model take their seeds' numbers

**Requirement.** Whole cells from these seeds by Cellpose or StarDist shall run the model and settings of the Segmentation tab as they are, give each cell the model finds the number of the seed it covers most, drop cells over no seed, keep one cell per seed, and keep each seed inside its cell; and where Cellpose would need more memory than it may use, it shall say what to change instead.

**Feature.** Secondary objects section: Whole cells from these seeds, Cells by: Cellpose / StarDist (the model of Segmentation → Cellpose / StarDist)

**Method.** Test on cells_2d and cells_3d with the truth nuclei as seeds and a stand-in model run as the step runs it: it returns the true cells renumbered at random, with the first cell split in two, half the seed pixels of the second left out of its cell and one extra cell over no seed; with the settings of a custom Cellpose model and of a StarDist model folder.

**Acceptance criteria.**

- the model and every Segmentation tab setting reach the model as they are; the anisotropy is the seeds' voxel size
- every true cell but the split one found with its seed's number, voxel for voxel
- the split cell: the part covering more of its seed kept, the other part dropped
- the extra cell over no seed: dropped; every seed inside its cell
- cytoplasm = cell minus seed, exactly
- Cellpose needing more than the memory budget: refused, naming the Diameter to change

*scenes: `cells_2d`, `cells_3d`*

## VV-PROC-01: The pipeline runs its steps in order on a copy

**Requirement.** The Processing pipeline shall run its enabled steps in order, each on the result of the one before, skip disabled steps, leave the input unchanged and record every step with its settings.

**Feature.** Processing section: Pipeline, Run pipeline

**Method.** Test: two registration steps (along T, then along Z) on a moving 3D time-lapse, run as a pipeline and one after the other by hand; the same with the second step disabled.

**Acceptance criteria.**

- pipeline result equals the steps run by hand (largest difference) == 0
- with the second step disabled, the result equals the first step alone
- input changed: 0 voxels
- steps recorded, in order, with their settings

## VV-PROC-02: Stack registration recovers known shifts

**Requirement.** Stack registration (Translation) shall undo the drift of a time-lapse (2D and 3D) and of the planes of a Z stack to a fraction of a pixel.

**Feature.** Processing section: Stack registration, Correct along T / Z, Transform: Translation

**Method.** Test on synthetic moving samples with a known movement (shifts up to 15 px, 1.5 planes in Z; 4 scenes of 8 frames each in 2D at SNR 8 and SNR 4, 2 of 4 Z stacks in 3D, 2 Z stacks whose planes drift). The residual is the RMS distance between what each registered frame and the reference read at each pixel, from the scene's truth.

**Acceptance criteria.**

- 2D, SNR 8: mean residual <= 0.1 px
- 2D, SNR 4 (smoothing 0.5 µm): mean residual <= 0.25 px
- 3D: mean residual <= 0.15 px
- along Z: mean residual between neighbouring planes <= 0.25 px

## VV-PROC-03: Stack registration recovers known rotations

**Requirement.** Stack registration (Rigid) shall undo rotations of up to 10° in the YX plane, with shifts.

**Feature.** Processing section: Stack registration, Transform: Rigid (translation + rotation)

**Method.** Test on synthetic moving samples rotated by up to ±10° (2D, 3 scenes of 6 frames) and ±6° (3D, 1 scene of 4 frames), SNR 8.

**Acceptance criteria.**

- largest rotation error <= 0.2°
- mean residual <= 0.3 px

## VV-PROC-04: Registration moves every channel alike and leaves still frames alone

**Requirement.** The transform measured on the reference channel shall be applied unchanged to every channel; frames that did not move shall not be moved; labels moved by a registration shall keep their numbers.

**Feature.** Processing section: Stack registration (Reference channel); Registration results: Apply to

**Method.** Test: a two-channel time-lapse (the second channel a different image); a series of identical frames; a labels layer moved with the records of a registration.

**Acceptance criteria.**

- second channel vs the same transforms applied by hand: largest difference == 0
- identical frames: largest shift found <= 0.02 px
- labels moved: new label numbers == 0, and each label's size within 10 %

## VV-PROC-05: Affine and non-rigid registration undo deformation

**Requirement.** Stack registration shall undo a change of scale (Affine) and a smooth local warp of the tissue on top of drift (Non-rigid, rigid first then a smooth warp, as in IMART).

**Feature.** Processing section: Stack registration, Transform: Affine / Non-rigid (after rigid)

**Method.** Test on synthetic moving samples: magnified by up to ±4 % with rotations up to 4° and shifts (3 scenes of 5 frames); warped by a smooth breathing-like field of up to 3 px on top of shifts (3 scenes of 5 frames, and one 3D scene of 3 frames). SNR 8, default settings.

**Acceptance criteria.**

- affine: mean residual <= 0.25 px
- non-rigid: mean residual <= 0.5 px (2D and 3D)
- non-rigid residual / rigid-only residual <= 0.4

## VV-PROC-06: Registration takes the drift out of segmented cell tracks

**Requirement.** Segmenting a drifting time-lapse after Stack registration shall give cell positions that stay put, as the cells do.

**Feature.** Processing section: Stack registration + Segmentation (Threshold + watershed) + Measurements

**Method.** Test: a synthetic nuclei scene whose field drifts (random walk, up to 6 µm), 8 time points; nuclei segmented in each frame with Threshold + watershed, matched frame to frame, before and after registration.

**Acceptance criteria.**

- share of the track jitter (RMS centroid movement) removed >= 0.8
- the first frame's nuclei are found again in the other frames as often after registration as before (within 5 %)

## VV-PROC-07: Registration keeps intensities

**Requirement.** Stack registration (linear interpolation) shall not change the intensities it moves.

**Feature.** Processing section: Stack registration, Interpolation: Linear

**Method.** Test: the VV-PROC-02 2D scenes (SNR 8); mean intensity inside the field, away from the edges uncovered by the movement, of each registered frame vs the reference frame.

**Acceptance criteria.**

- largest relative difference <= 0.01

## VV-PROC-08: A pipeline gives the same result on a server

**Requirement.** A Processing pipeline run on ibif-napari-server (a facility server, or a cluster job, which runs the same server) shall give the same images and records as on this computer.

**Feature.** Processing section: Run on (a server or a connected cluster)

**Method.** Test: an ibif-napari-server started here (HTTP on localhost); a two-channel time-lapse with two positions (sent one position at a time) registered locally and on the server.

**Acceptance criteria.**

- largest difference between the images == 0
- records identical
- positions sent separately and put back in place

## VV-ILL-01: Illumination correction recovers the shading

**Requirement.** Illumination correction shall find the uneven brightness of the field from the images themselves, for sparse and for packed cells.

**Feature.** Processing section: Illumination correction (Flat-field, Estimate from)

**Method.** Test: 10 and 30 synthetic fields of sparse and of packed cells (512 × 512 px, three seeds) under one off-centre shading pattern (about 15 % RMS), with noise and a camera offset; RMS difference between the field found and the true one.

**Acceptance criteria.**

- sparse cells: shading left <= 1.0%
- packed cells: shading left <= 5.0%

## VV-ILL-02: Illumination correction keeps intensities comparable

**Requirement.** Illumination correction shall leave evenly lit images as they are, make cells of the same brightness read the same wherever they lie, and undo a known loss of light with depth.

**Feature.** Processing section: Illumination correction (Camera offset, Z intensity decay)

**Method.** Test: 20 evenly lit fields; 20 shaded fields, each cell's mean over 7 × 7 px relative to the truth; a 20-plane stack dimmed by exp(-0.05 z).

**Acceptance criteria.**

- evenly lit images: RMS change <= 1.0%
- spread of the cells' brightness / truth <= 3.0%
- decay found within 0.005 per µm

## VV-UNM-01: Spectral unmixing finds the amount of each dye

**Requirement.** Spectral unmixing with the right mixing matrix shall find the amount of each dye, leave little of a dye in another's image, and its Poisson method shall do no worse than least squares.

**Feature.** Processing section: Spectral unmixing (Method, Camera offset)

**Method.** Test: synthetic cells with four dyes that overlap, in 4 filter channels and in a lambda stack of 32 bands, 1000 and 100 photons in a dye's brightest channel, with photon noise and a camera offset (three seeds); RMS error of the amounts, worst dye, and what is read where only other dyes are.

**Acceptance criteria.**

- 1000 photons: error of the amounts <= 8%, bleed-through left <= 1.0%
- 100 photons: error of the amounts <= 22%, bleed-through left <= 3.0%
- Poisson error <= least-squares error

## VV-UNM-02: Single-stained controls give the dyes' spectra

**Requirement.** The spectrum of a dye measured in a control with only that dye shall be its true spectrum, so that unmixing with it is as good as with the true one.

**Feature.** Processing section: Mixing matrix (A single-stained control)

**Method.** Test: one synthetic control per dye (four dyes, 4 filter channels and 32 bands); the spectra compared with the true ones, and the error of the amounts with either.

**Acceptance criteria.**

- largest error of a spectrum <= 0.01 (1 is the brightest channel)
- error added to the amounts <= 0.5%

## VV-UNM-03: Spectra are found without controls

**Requirement.** When every dye has places of its own, the spectra estimated from the mixed image alone shall be close to the true ones.

**Feature.** Processing section: Mixing matrix (This image, no controls)

**Method.** Test: the images of VV-UNM-01, with the number of dyes given; the angle between each estimated and true spectrum, and the error of the amounts when unmixed with them.

**Acceptance criteria.**

- 1000 photons: angle <= 4°, error of the amounts <= 12%
- 100 photons: angle <= 10°, error of the amounts <= 30%

## VV-DEC-01: The computed PSF is the diffraction model

**Requirement.** The PSF model shall reproduce the closed forms of scalar diffraction (the Airy pattern in focus, the on-axis intensity through focus at high NA), and the textbook widths of widefield and confocal PSFs; a confocal PSF with a closed pinhole shall be the product of the excitation and emission PSFs.

**Feature.** Processing section: Deconvolution (objective, microscope, wavelengths, pinhole)

**Method.** Test: the field of `_restoration.psf` against [2 J1(v)/v]² (NA 0.5, in focus) and against the closed-form integral of the on-axis field (NA 1.4 oil, ±1.5 µm), both without apodisation; lateral FWHM at 520 nm, NA 1.4 vs 0.51 λ/NA (widefield) and 0.37 λ/NA (confocal, closed pinhole, equal wavelengths); closed-pinhole confocal vs excitation × emission.

**Acceptance criteria.**

- largest difference from the closed forms <= 0.002 of the peak
- FWHM within 10% of the textbook values
- closed pinhole: within 3 % of the peak of excitation × emission

## VV-DEC-02: Deconvolution sharpens beads and keeps their intensities

**Requirement.** Deconvolution (Richardson–Lucy, default settings) shall make sub-resolution beads narrower, laterally and axially, and keep each bead's total intensity, for the confocal and spinning-disk microscopes and the 60×/1.4 oil and 20×/0.75 air objectives.

**Feature.** Processing section: Deconvolution (Richardson–Lucy)

**Method.** Test: lattices of 108 point beads of random brightness (500–2000) spaced 6 lateral and 4 axial FWHM apart, blurred with the model PSF (sample index 1.45), with Poisson noise at a peak SNR of 10 and 30; 60× at 0.065 / 0.2 µm voxels, 20× at 0.2 / 0.8 µm. Widths are the median FWHM through each bead; intensity the sum around each bead over its true value.

**Acceptance criteria.**

- lateral FWHM after / before <= 0.7 in every case
- axial FWHM after / before <= 0.85 in every case
- |median bead intensity / truth - 1| <= 0.03 in every case
- spread (CV) of bead intensity / truth no larger after than before

## VV-DEC-03: Wiener–Butterworth needs fewer iterations

**Requirement.** Deconvolution with the Wiener–Butterworth back projector (Guo et al. 2020) shall reach in 2 iterations the sharpness that classic Richardson–Lucy reaches in several.

**Feature.** Processing section: Deconvolution, Method: Wiener–Butterworth (fast)

**Method.** Test: the VV-DEC-02 60× scenes at SNR 30 (confocal and spinning disk); the number of classic iterations whose lateral bead FWHM is no larger than Wiener–Butterworth's with 2.

**Acceptance criteria.**

- classic iterations needed >= 4 in each case

## VV-DEC-04: Tiles and the GPU give the same deconvolution

**Requirement.** A volume deconvolved in tiles shall equal the volume deconvolved whole, and the PyTorch (GPU) code shall give the NumPy (CPU) result.

**Feature.** Processing section: Deconvolution, Tile size, Use the GPU

**Method.** Test: a 60× confocal bead scene (SNR 30) deconvolved whole and in 40-pixel tiles (both methods), and with NumPy and PyTorch (the best device PyTorch finds, or its CPU).

**Acceptance criteria.**

- tiled vs whole, Richardson–Lucy: largest difference <= 0.0001 of the range
- tiled vs whole, Wiener–Butterworth: largest difference <= 0.001 of the range
- PyTorch vs NumPy: largest difference <= 0.0001 of the brightest voxel (when PyTorch is installed)

## VV-DEC-05: A PSF measured from beads is the microscope's

**Requirement.** Averaging the beads of an image shall give the PSF they were imaged with, and deconvolving with it shall sharpen as the true PSF does, also when the computed PSF would be wrong.

**Feature.** Processing section: Deconvolution: Measured PSF (Use these beads)

**Method.** Test: 16 beads at random sub-voxel places, blurred with a widefield PSF (NA 1.4) aberrated by 10 µm of depth, with noise; correlation and FWHM of the averaged PSF vs the true one; a second bead image on other voxels, deconvolved with the measured, the true and the unaberrated computed PSF.

**Acceptance criteria.**

- correlation with the true PSF >= 0.99
- FWHM within 10%
- FWHM after deconvolution within 10% of that with the true PSF

## VV-DL-01: The bundled networks restore structures they never saw

**Requirement.** Each bundled deep-learning deconvolution model (RLN, trained on synthetic points, spheres, shells and filaments) shall restore objects of a shape it was not trained on at least as well as Richardson–Lucy, and better than the raw image.

**Feature.** Processing section: Deep-learning deconvolution (RLN)

**Method.** Test: per bundled model, 4 new synthetic volumes (32 × 96 × 96) of textured ellipsoids (never in training) and 4 of the training structures with a new seed, at the model's microscope and voxel size, with Poisson and read noise; PSNR and SSIM against the target (the object at half the PSF's width) after a least-squares gain and offset, for the raw image, Richardson–Lucy (20 iterations) and the model; and the model's total light over the objects' (without background).

**Acceptance criteria.**

- model SSIM - Richardson–Lucy SSIM >= 0.0 on the unseen shapes, every model
- model PSNR - Richardson–Lucy PSNR >= 0.0 dB on the unseen shapes, every model
- model SSIM > raw SSIM on both sets, every model
- reported, not a criterion: the restored light over the objects' true light per volume (network output is not for intensity measurement)

*needs: torch, rln_models*

## VV-DL-02: The networks do not invent objects

**Requirement.** A bundled model shall not put light where the sample has none: an object removed from the scene shall vanish from the output, and pure noise shall not become brighter spots than Richardson–Lucy makes of it.

**Feature.** Processing section: Deep-learning deconvolution (RLN)

**Method.** Test: per bundled model, a synthetic scene restored with and without one of its objects (same noise elsewhere): the output's light in the removed object's place over that with the object, for 6 objects; and volumes of background and noise only, restored by the model and by Richardson–Lucy (20 iterations): the brightest voxel; and a volume with objects in one third only, restored in 96-pixel tiles (each tile is normalised by the network on its own): the brightest voxel in the empty part over that on the objects, against Richardson–Lucy's.

**Acceptance criteria.**

- light left where an object was removed <= 15% of the light with it (median)
- brightest voxel on pure noise, model over Richardson–Lucy <= 1.0
- empty-tile peak over object peak, model over Richardson–Lucy <= 1.0

*needs: torch, rln_models*

## VV-DL-03: Training a deconvolution model is reproducible

**Requirement.** Training from the same recipe and seed on a CPU, with the same number of threads, shall give the same weights, a different seed shall not, and training shall lower the loss.

**Feature.** Processing section: Deep-learning deconvolution (RLN): Train a model for your microscope

**Method.** Test: a 40×/1.15 water recipe trained for 60 steps, twice with one seed and once with another, on the CPU; the loss of the last steps vs the first.

**Acceptance criteria.**

- same seed: largest difference between the weights == 0
- another seed: weights differ
- last loss < first loss

*needs: torch*

## VV-DL-04: A model used outside its training is reported

**Requirement.** The deep-learning deconvolution step shall warn when the image's voxel size or emission wavelength is far from the model's, and resampling to the model's voxel size shall keep the result close to that on the model's own voxels; how much the result degrades is measured.

**Feature.** Processing section: Deep-learning deconvolution (RLN): Match the model's voxel size; the step's summary and records

**Method.** Test: the 60× oil confocal model on synthetic volumes at its voxel size, at voxels 25 % larger in Z and Y-X (resampled, and not) and at an emission 80 nm longer; SSIM against the target in each case, and the step's summary.

**Acceptance criteria.**

- voxel size and emission mismatches named in the summary
- SSIM lost with resampling <= 0.05

*needs: torch, rln_models*

## VV-DL-07: Noise2Void removes noise and invents nothing

**Requirement.** Noise2Void denoising, trained on the noisy images alone, shall bring them closer to the truth than a blur can, keep the objects' brightness, and leave images of noise alone empty.

**Feature.** Processing section: Denoising (Noise2Void): Network: train on these images, 2D

**Method.** Test: 12 synthetic images (256 × 256 px, cells and fibres, Poisson and Gaussian noise) at SNR 4 and 8, the default settings; PSNR against the truth, compared with the best of six Gaussian blurs; mean of the bright pixels vs the truth; the trained network on 4 images with background and noise only; tiled vs whole.

**Acceptance criteria.**

- PSNR gain at SNR 4 >= 6.0 dB
- PSNR minus the best Gaussian's >= 1.0 dB
- mean of the bright pixels within 2% of the raw image's
- noise only: spread left <= 25% of the noise
- tiled = whole within 1e-3 of the SD

*needs: torch*

## VV-SEC-08: Spots found by StarDist

**Requirement.** Structures inside each object shall find spots with StarDist and give each to the object it lies in.

**Feature.** Secondary objects section: Structures inside each object, Method: StarDist

**Method.** Test on the VV-SEC-05 scenes (4 in 2D, 1 in 3D per plane; SNR 8) with real StarDist (2D_versatile_fluo) on the CPU, shown only the objects as the panel does; scales 1 and 2 (the spots are smaller than the nuclei the model was trained on). Reported per scale.

**Acceptance criteria.**

- mean F1 at IoU 0.5 at the better scale >= 0.7 in 2D and in 3D
- every spot kept lies in a single object

*needs: stardist*

## VV-MEAS-01: Object size in µm² / µm³

**Requirement.** The measured area or volume shall equal the voxel count times the voxel size, and agree with the true shape's analytic size.

**Feature.** Measurements section: area / volume, equivalent diameter

**Method.** Test on the truth nuclei and cells of nuclei_2d and cells_3d.

**Acceptance criteria.**

- size = voxel count x voxel size (relative error <= 1e-09)
- median relative difference from the analytic ellipse / ellipsoid size <= 10%

*scenes: `nuclei_2d`, `cells_3d`*

## VV-MEAS-02: Object centroids in µm

**Requirement.** Measured centroids shall be in µm in the image's coordinates (including its offset).

**Feature.** Measurements section: centroid Z/Y/X (µm), click a row to go to the object

**Method.** Test on timelapse_3d (offset origin) through napari layers, against the analytic centres and an independent centre-of-mass calculation.

**Acceptance criteria.**

- equal to the independent centre of mass (relative error <= 1e-09)
- within 0.5 voxel diagonal of the true centre

*scenes: `timelapse_3d`; needs: napari*

## VV-MEAS-03: Intensity statistics per object

**Requirement.** Mean, median, min, max, standard deviation and sum of each channel shall be exact for each object, and the mean shall estimate the true (noise-free) mean.

**Feature.** Measurements section: <channel> mean / median / min / max / std / sum

**Method.** Test on cells_3d (3 channels) against independent statistics, and against the noise-free image.

**Acceptance criteria.**

- all six statistics equal the independent values (relative error <= 1e-09)
- mean within 4.0 standard errors of the noise-free mean for every object

*scenes: `cells_3d`*

## VV-MEAS-04: Time series and joined tables

**Requirement.** Measuring a time series shall give one row per object and time point, and the joined table shall put nucleus, cell and cytoplasm of the same number on one row.

**Feature.** Measurements section: T column, All objects (one row per label)

**Method.** Test on timelapse_3d (3 time points, intensity rising 25% per step).

**Acceptance criteria.**

- one row per object and time point
- intensity ratio to time 0 within 2% of the true ratio
- joined table: one row per (T, label) with all three objects

*scenes: `timelapse_3d`; needs: napari*

## VV-MEAS-05: Measurements on segmented nuclei are accurate

**Requirement.** Measurements of segmented nuclei shall be close to those of the true nuclei.

**Feature.** Segmentation section + Measurements section

**Method.** Test: segment nuclei_3d, match to the truth, compare volume and mean intensity of the matched nuclei.

**Acceptance criteria.**

- median relative volume error <= 15%
- median relative mean-intensity error <= 10%

*scenes: `nuclei_3d`; needs: segmentation*

## VV-MEAS-06: Inclusions summarised in the objects around them

**Requirement.** For objects holding inclusions, the measurements shall give the number of inclusions, their mean, median, sd and total size, the fraction of the object they cover, and per channel their mean and total intensity.

**Feature.** Measurements section: Summarise the inclusions inside each object (<inclusions> count, mean / median / sd / total area or volume, fraction, <channel> mean / total)

**Method.** Test on the VV-SEC-05 scenes (2D and 3D) with their true spots as the inclusions, against a calculation of the same values straight from the arrays.

**Acceptance criteria.**

- largest relative difference over every object and summary column <= 1e-09
- objects with a wrong count: 0

## VV-WS-01: A saved workspace reopens exactly

**Requirement.** Saving the workspace and opening it again shall restore every image and labels layer bit for bit, with its voxel size, offset and the measurement tables.

**Feature.** Save workspace section: Save workspace / Open workspace

**Method.** Test on cells_3d.

**Acceptance criteria.**

- arrays identical
- scale and translate identical
- measurement tables identical

*scenes: `cells_3d`; needs: napari*

## VV-PROT-06: The experiment record is complete

**Requirement.** Every action that makes, changes or removes a layer or a table shall add one entry to the experiment record, with every setting needed to repeat it and its inputs linked to the layers they were, and the record shall reopen unchanged from a saved workspace.

**Feature.** Protocol section: the experiment record; Save workspace / Open workspace

**Method.** Test on cells_3d: threshold + watershed, expand, NOT, Measurements, a manual edit, a rename, a removal and a failed run, done as the panels do them; each step is then run again from its entry alone.

**Acceptance criteria.**

- one entry per action, in order, each finished or failed as it was
- every step's entry holds all its settings and links each input to a layer by id
- each step run again from its entry gives its layer bit for bit
- the record reopens from the workspace with the same entries

*scenes: `cells_3d`; needs: napari*

## VV-PROT-01: A session made into a protocol and replayed gives the same results

**Requirement.** A protocol made from the experiment record of an interactive session shall, run by ibif-napari-run on the same file, give the same layers and tables.

**Feature.** Protocol section: Make protocol from selected layers; ibif-napari-run

**Method.** Test on timelapse_3d: registration, threshold + watershed, a trial expansion removed again, expand, NOT, Measurements and a rename, done as the sections do them; the protocol is made from the record and replayed on the file.

**Acceptance criteria.**

- the protocol has the steps that made the results, in order (the trial left out)
- the replay finished
- labels identical (CPU steps)
- measurement table equal

*scenes: `timelapse_3d`; needs: napari*

## VV-PROT-02: A protocol gives the same results wherever it runs

**Requirement.** A protocol run on the same datasets by the editor, from the command line, with its GPU steps on a facility server, and as a Slurm array job (files and regions uploaded, results fetched back) shall give the same layers and tables: exactly for CPU steps, and within GPU round-off for GPU steps.

**Feature.** Protocol editor (Test here); ibif-napari-run (--server); Run batch… (Run on: a server, a Slurm cluster, a workstation); Batch jobs

**Method.** Three copies of cells_3d, one with a drawn region; Cellpose (marked for the GPU) played by a stand-in with its interface, an in-process facility server, and a stand-in Slurm reached through a local shell.

**Acceptance criteria.**

- the command line finished
- the server ran the GPU step and only it
- one Slurm array task per dataset
- the region was uploaded with the batch
- the cluster batch finished and was fetched
- command line: labels and tables identical to the editor's
- server: labels and tables identical to the editor's
- Slurm array: labels and tables identical to the editor's
- the region applied everywhere

*scenes: `cells_3d`*

## VV-PROT-03: Protocols reopen exactly and wrong ones are refused

**Requirement.** A saved protocol shall reopen identical; an unknown step, unknown setting, out-of-range value, input that is not an earlier step or a dataset input, extra field or newer format version shall be refused, naming the step.

**Feature.** Protocol files (*.ibif-protocol.json); ibif-napari-run

**Method.** A protocol of four steps is saved and reopened, then eight kinds of wrong protocol are loaded.

**Acceptance criteria.**

- JSON round trip exact
- every wrong protocol refused
- every refusal names the step (or the format)

## VV-PROT-04: Dataset channels are matched to the protocol's inputs

**Requirement.** A protocol's inputs shall be matched to each dataset's channels by name, then emission wavelength (± 15 nm), then position if allowed; a dataset that does not match shall be reported and not run.

**Feature.** ibif-napari-run (preflight, --check)

**Method.** Five copies of cells_3d: as is, channels reordered, renamed with emissions, a channel missing, renamed without emissions.

**Acceptance criteria.**

- every match or mismatch as expected
- the matched datasets ran
- nothing ran on a mismatched dataset

*scenes: `cells_3d`*

## VV-PROT-05: A stopped batch resumes with the same results

**Requirement.** A dataset stopped part-way shall resume after its last finished step and give the same results as a run never stopped; a finished dataset shall be skipped.

**Feature.** ibif-napari-run (resume)

**Method.** A run on cells_3d is stopped as its third step starts, then run again, and compared with a clean run.

**Acceptance criteria.**

- the run was stopped part-way
- same outputs as an uninterrupted run
- no step run twice to completion
- a finished dataset is skipped

*scenes: `cells_3d`*

## VV-PROT-07: A batch equals running each dataset by hand, and pools their tables

**Requirement.** Each dataset of a batch shall get the same results as its steps run one by one, and the pooled table shall be the datasets' tables joined with a dataset column.

**Feature.** ibif-napari-run (results per dataset, pooled tables)

**Method.** Five datasets made from cells_3d (shifted, each with its own noise), against the steps called directly.

**Acceptance criteria.**

- every dataset finished
- each dataset equals its steps run by hand
- the pooled table equals the datasets' tables joined

*scenes: `cells_3d`*

## VV-PROT-08: A region per dataset restricts a batch exactly as the Segmentation tab does

**Requirement.** A batch with a drawn region, a region from a layer and a region file shall each give what interactive segmentation gives with the same region (bounding-box crop, objects mostly outside a painted area dropped); Whole image shall equal no region. Exact for CPU steps.

**Feature.** Run batch… (Region column), ibif-napari-run --regions

**Method.** Four copies of cells_3d tiled 2 x 2: a painted disc, a Shapes rectangle in µm, a region TIFF, and the whole image, against the Segmentation tab's own region code on the same region layers.

**Acceptance criteria.**

- every dataset finished
- a drawn region equals the tab's
- a region from a layer equals the tab's
- a region file equals the tab's
- whole image equals no region
- regions stored with the batch, source and fingerprint reported

*scenes: `cells_3d`*

## VV-PROT-09: Gates and trained classifiers give the same classes in a batch as interactively

**Requirement.** A protocol's cytometry.gate and cytometry.classify steps shall give each dataset the gate, phenotype and class columns that the Cytometry workbench and Classification tab give on that dataset's table (drawn gates as fixed limits), and the pooled table shall hold every dataset's classified objects.

**Feature.** Protocol editor (Cytometry steps), Make protocol from session (and their Cytometry), Cytometry: Open a batch's pooled table…

**Method.** Three copies of cells_3d tiled 3 x 3: a gate, a phenotype and a classifier trained on the first dataset, batch against the workbench code on each dataset's own table.

**Acceptance criteria.**

- every dataset finished
- gate and phenotype columns equal the workbench's
- classes equal the Classification tab's on the gated objects
- the pooled table holds every dataset's classified objects

*scenes: `cells_3d`*

## VV-SPA-01: Neighbourhoods are drawn around every object and overlap

**Requirement.** A neighbourhood shall be drawn around every object: the object and every object within the radius (or its k nearest, exactly k even when distances tie), so neighbourhoods overlap and an object is in as many as there are objects within the radius of it.

**Feature.** Cytometry workbench, Neighbourhoods tab: Run, Make a level from this (memberships column)

**Method.** Test on a synthetic tissue of 1,152 square cells on a 10 µm lattice (many tied distances), against a brute-force distance calculation.

**Acceptance criteria.**

- every window's members are exactly the cells within the radius of its own cell
- each cell's memberships = the cells within the radius of it
- k nearest: every window has k + 1 members, its own cell included, despite ties
- windows overlap: the median cell is in more than one

*needs: napari*

## VV-SPA-02: Neighbourhood types and regions recover known tissue structure

**Requirement.** Neighbourhood types of the cells, and of windows built on them, shall recover a known arrangement of tissue compartments, and regions of the windows of one type shall be the compartments themselves, one region each.

**Feature.** Neighbourhoods tab at two levels (cells, then their windows), Make regions…

**Method.** Synthetic tissue: 8 vertical bands 60 µm wide, alternating tubule (80% epithelial cells) and interstitium (60% stromal, 25% immune), cell classes drawn at random. Types: radius 15 µm, 2 types, k-means; regions of the windows' tubule type, joined where their cells touch, member closeness 0.5, at least 10 windows.

**Acceptance criteria.**

- adjusted Rand index of the cells' types with the bands >= 0.65
- adjusted Rand index of the windows' types (level 1) with the bands >= 0.7
- one region per tubule band, and no other region
- each region: share of its cells in its band >= 0.9
- each band: share of its cells in its region >= 0.85

*needs: napari*

## VV-SPA-03: Moving between levels is exact

**Requirement.** Following a selection to another level, showing a level on the image, bringing columns from another level and saving the workspace shall give exactly what the levels' memberships say.

**Feature.** Cytometry workbench: Follow selection to, Show on image (at a level), Columns from levels…, Save workspace / Open workspace

**Method.** On the levels of VV-SPA-02, against products of the membership matrices computed here.

**Acceptance criteria.**

- members of the regions (down two levels) = the cells their windows contain
- windows containing the epithelial cells (up) = those with an epithelial member
- on the image, every cell's pixels carry the value of its own window
- a column brought down = the mean over the windows containing each cell
- levels, their tables and memberships reopen identical from a saved workspace

*needs: napari*
