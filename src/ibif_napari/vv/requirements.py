"""The requirements the V&V suite checks, with their acceptance criteria.

Each requirement comes from a feature of IBIF napari (the panel or function it covers).
`kind` says what a pass shows:

* verification: the software does exactly what it is specified to do (results are
  compared with an independent calculation of the same thing, usually to round-off);
* validation: the results are good enough for the scientific use (compared with the
  synthetic truth, within a tolerance chosen for typical microscopy work).

Thresholds live in `LIMITS` so they can be reviewed in one place and overridden for a
run (``ibif-napari-vv run --limits my_limits.json``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# Acceptance limits (name -> value). Names are referred to by the requirements below.
LIMITS = {
    # Segmentation (Cellpose, plugin defaults)
    "seg2d_f1": 0.90, "seg2d_iou": 0.75, "seg2d_count": 0.10,
    "seg3d_f1": 0.85, "seg3d_iou": 0.65,
    "stitch_f1": 0.80,
    "cells_f1": 0.80, "cells_iou": 0.70,
    "snr_high_f1": 0.90,  # SNR >= 8
    "snr_low_f1": 0.70,  # SNR 4
    "region_f1_drop": 0.05,
    # Segmentation (Threshold + watershed tab, its defaults)
    "classic2d_f1": 0.90, "classic2d_iou": 0.80,
    "classic3d_f1": 0.85, "classic3d_iou": 0.75,
    "classic_snr4_f1": 0.85,
    "touch_f1": 0.85,  # touching nuclei, with the watershed (12 fresh 2D scenes: mean 0.95, lowest 0.85)
    "touch_gain": 0.05,  # F1 gained over connected components alone
    # Sum channels (nuclei + cytoplasm of cells_2d / cells_3d), Threshold + watershed. Suite
    # scenes: F1 1.00; mean IoU 0.95 (2D) and 0.93 (3D), quick 0.97 and 0.89. 12 fresh seeds
    # each: F1 mean 0.99 (lowest 0.89) in 2D and 1.00 in 3D; mean IoU lowest 0.93 and 0.87
    "sum_f1": 0.85, "sum_iou": 0.85,
    "sum_nuclei_inside": 0.95,  # share of true nuclear pixels inside a found cell
    "sum_cp_f1": 0.80, "sum_cp_iou": 0.70,  # Cellpose on the sum: a draft, as cells_f1 / cells_iou
    # Cellpose 3 built into IBIF napari, against real Cellpose 3.1.1.3 (docs/cellpose3-port-plan.md)
    "cp3_iou": 0.99, "cp3_share": 0.99,  # share of objects matched at that IoU
    "cp3_count": 0.01, "cp3_diameter": 0.01,  # relative differences
    "cp3_restore": 1e-4,  # largest difference, in the networks' 0-1 units
    "cp3_restore_f1_drop": 0.05,  # F1 lost by restoring first, at most (over 120 nuclei)
    "cp3_time": 1.10,  # time / real Cellpose 3's
    # Secondary objects
    "seeded_iou": 0.80, "seeded_f1": 0.90,
    "membrane_agree": 0.95,  # mean IoU between the cells of different automatic thresholds
    "unseeded_taken": 0.05,  # share of a cell without a seed that other cells may take
    "membrane_spill": 0.10,  # share of grown voxels outside their true cell and its membrane
    "membrane_size_ratio": 1.5,  # largest grown cell / its true cell
    # Inclusions (synthetic spots, some touching; 4 scenes each in 2D and 3D, smoothing
    # 0.1 µm; seeds 0-5 measure F1 0.98-1.0 and 89-100 % of cells counted exactly)
    "incl_f1": 0.95,  # mean F1 at IoU 0.5 of the inclusions numbered one by one
    "incl_f1_low": 0.90,  # lowest scene
    "incl_count": 0.85,  # mean share of cells whose inclusions are counted exactly (seeds 0-3: 3D 0.92)
    "incl_gain": 0.05,  # mean F1 gained over no split (connected pieces)
    # Spots found by Cellpose (default built-in model, CPU): a draft, to be set from the
    # first runs as the other limits were
    "cp_spot_f1": 0.80,  # mean F1 at IoU 0.5, 2D and 3D
    # StarDist (2D_versatile_fluo, CPU). First run: nuclei_2d F1 1.00, mean IoU 0.90;
    # nuclei_3d per plane F1 1.00; spots F1 1.00 (2D) and 0.78 (3D) at the better scale (2)
    "sd2d_f1": 0.90, "sd2d_iou": 0.80,  # nuclei_2d
    "sd3d_f1": 0.90,  # nuclei_3d, per plane and stitched
    "sd_spot_f1": 0.70,  # inclusion scenes (3D: one scene, 0.78)
    # InstanSeg (its two built-in models, CPU). First run: nuclei_2d F1 1.00, mean IoU 0.92;
    # nuclei_3d per plane F1 1.00; cells_2d F1 1.00 (cells, 0.96) and 1.00 (nuclei, 0.93), and
    # over 3 seeds the cells' lowest F1 is 0.97; cells_3d nuclei F1 0.82-1.00 (3 seeds)
    "is2d_f1": 0.90, "is2d_iou": 0.80,  # nuclei_2d
    "is3d_f1": 0.90,  # nuclei_3d, per plane and stitched
    "is_cells_f1": 0.85, "is_cells_iou": 0.80,  # cells_2d
    "is_nuclei_3d_f1": 0.70,  # cells_3d: nuclei found with the nuclear channel chosen
    # Detect + classify. The drawn scene has one right answer (a stand-in network that sees it all);
    # the published images: 10 of them, one per lab, F1 0.90 and classes 0.94 in the first run
    # (0.90 and 0.98 on the 82 images of the trial). Drafts, below the first run's values.
    "det_box_px": 2.0,  # drawn scene: largest error of a box's side, in the image's pixels
    "det_area_rel": 0.05,  # drawn scene: largest error of an ellipse's area, against the round cell
    "hc_f1": 0.85, "hc_class": 0.90,  # published images, together: F1 at IoU 0.3, balanced class accuracy
    # Click to segment, small model. The first run measured mean IoU 0.86 (nuclei) and 0.96 (cells) with
    # one click, 0.94 and 0.97 corrected, 0.82 followed through Z. Drafts, below those values.
    "click_nuclei_iou": 0.80, "click_cells_iou": 0.70, "click_corrected_iou": 0.80,  # nuclei_2d, cells_2d
    "click_follow_iou": 0.70,  # nuclei_3d, the six largest nuclei
    # Stack registration (synthetic moving samples; residual = RMS distance, in pixels,
    # between what a registered frame and the reference read at each pixel). Seeds 0-3
    # measure 0.03 (SNR 8), 0.09 (SNR 4), 0.05 (3D), 0.06 (rigid); along Z 0.14 per plane.
    "reg_rms_snr8": 0.10, "reg_rms_snr4": 0.25, "reg_rms_3d": 0.15,
    "reg_z_step": 0.25,  # along Z: mean residual between neighbouring registered planes
    "reg_angle_deg": 0.2, "reg_rms_rigid": 0.30,
    "reg_identity_px": 0.02,  # a frame that did not move: largest shift found
    "reg_intensity_rel": 0.01,  # mean intensity of the field, registered vs reference
    "reg_jitter_cut": 0.80,  # share of the drift in cell tracks that registration removes
    # Affine (zoom up to 4 %, rotation, shift) and non-rigid (smooth warp up to 3 px on top
    # of drift); seeds 0-2 measure affine 0.11 px (rigid 0.96), non-rigid 0.33 px (rigid 1.3)
    "reg_rms_affine": 0.25, "reg_rms_nonrigid": 0.50,
    "reg_nonrigid_share": 0.40,  # non-rigid residual / rigid-only residual
    # Illumination correction (synthetic cells under one 15 % shading pattern). Packed cells
    # are taken for shading in part: seeds 0-2 leave 4.4 % (10 images), 3.1 % (30), 2.0 % (80).
    "ill_sparse": 0.01, "ill_dense": 0.05, "ill_even": 0.01, "ill_cells": 0.03, "ill_decay": 0.005,
    # Spectral unmixing (four overlapping dyes, 4 filter channels and 32 bands; the filter
    # channels are the worse case). Seeds 0-2 measure: error 4.6 % (1000 photons), 14.5 % (100);
    # bleed-through 0.4 %, 1.2 %; spectra from controls within 0.0014; without controls 2.2 and
    # 6.4 degrees off, error 6.6 % and 20.9 %.
    "unm_error_1000": 0.08, "unm_error_100": 0.22, "unm_bleed_1000": 0.01, "unm_bleed_100": 0.03,
    "unm_control": 0.01, "unm_control_added": 0.005,
    "unm_angle_1000": 4, "unm_angle_100": 10, "unm_blind_1000": 0.12, "unm_blind_100": 0.30,
    # Deconvolution (synthetic bead lattices, 60x/1.4 oil and 20x/0.75 air, confocal and spinning
    # disk, SNR 10 and 30; seed 0 measures lateral 0.44-0.63, axial 0.45-0.80 of the raw FWHM,
    # median bead intensity within 2 %; Wiener-Butterworth's 2 iterations match ~5 of classic)
    "dec_psf_closed": 2e-3,  # largest difference from the closed forms, relative to the peak
    "dec_psf_textbook": 0.10,  # FWHM vs the textbook formulas (relative)
    "dec_lateral": 0.70, "dec_axial": 0.85,  # deconvolved / raw FWHM of the beads
    "dec_flux": 0.03,  # |median bead intensity / true - 1|
    "dec_wb_iterations": 4,  # classic iterations needed to match Wiener-Butterworth's 2
    "dec_tile_rl": 1e-4, "dec_tile_wb": 1e-3,  # tiled vs whole, relative to the range
    "dec_beads_ncc": 0.99, "dec_beads_width": 0.10,  # PSF from beads vs the true one
    "dec_backend": 1e-4,  # PyTorch vs NumPy, relative to the brightest voxel
    # Noise2Void (synthetic cells and fibres): dB over the raw image, over the best Gaussian blur
    # of six, and the spread left in images of noise alone, relative to the noise
    "n2v_gain": 6.0, "n2v_vs_blur": 1.0, "n2v_ghost": 0.25, "n2v_mean": 0.02,
    "dl_ssim_vs_rl": 0.0,  # bundled RLN SSIM minus Richardson-Lucy's, on unseen structures (at least)
    "dl_psnr_vs_rl": 0.0,  # bundled RLN PSNR minus Richardson-Lucy's, dB (at least)
    "dl_ghost": 0.15,  # light left where an object was removed, relative to where it was
    "dl_noise_peaks": 1.0,  # RLN's brightest voxel on noise / in empty tiles relative to Richardson-Lucy's
    "dl_resample": 0.05,  # SSIM lost on 25 %-off voxels with resampling (at most)
    # Measurements
    "exact_rel": 1e-9,
    "analytic_size_rel": 0.10,  # median |voxel size - ellipsoid size| / ellipsoid size
    "centroid_voxels": 0.5,  # centroid error, in voxel diagonals
    "noise_se": 4.0,  # measured mean within this many standard errors of the noise-free mean
    "drift_rel": 0.02,
    "e2e_size_rel": 0.15, "e2e_mean_rel": 0.10,
    # Spatial hierarchy (synthetic tubule bands; seed 0 measures 0.74, 0.81, 0.94, 0.90)
    "spa_cells_ari": 0.65,  # neighbourhood types of the cells vs the true bands
    "spa_windows_ari": 0.70,  # types of the windows (level 1) vs the true bands
    "spa_region_purity": 0.90,  # share of a region's cells in its band (each region)
    "spa_region_recall": 0.85,  # share of a band's cells in its region (each band)
}


@dataclass
class Requirement:
    id: str
    area: str
    title: str
    statement: str  # "The tool shall ..."
    feature: str  # which part of IBIF napari it covers
    method: str  # how it is checked
    criteria: list  # human-readable acceptance criteria (may use {limit} names)
    kind: str = "validation"
    needs: list = field(default_factory=list)  # e.g. ["segmentation"], ["pylibCZIrw"]
    scenes: list = field(default_factory=list)

    def criteria_text(self, limits=None):
        limits = {**LIMITS, **(limits or {})}
        return [c.format(**limits) for c in self.criteria]


REQUIREMENTS = [
    # ---- the suite itself ------------------------------------------------------------------
    Requirement(
        "VV-H-01", "Harness", "Metrics are correct",
        "The V&V metrics shall score a perfect segmentation as perfect and known defects "
        "exactly as defined.",
        "V&V suite (metrics)", "Test: a renumbered truth, and the truth with one object "
        "removed, one false object added, two objects merged and one split.",
        ["perfect: F1 = AP = mean IoU = 1, no splits or merges",
         "defects: recall, precision, AP and split/merge counts equal their hand-computed values"],
        kind="verification", scenes=["nuclei_2d"]),
    # ---- reading files ---------------------------------------------------------------------
    Requirement(
        "VV-IO-01", "File reading", "Zeiss CZI files open with the right data and metadata",
        "Opening a CZI file shall give one layer per channel with the file's pixel values, "
        "channel names and voxel size (µm), and Z/Y/X axes.",
        "Drag-and-drop reader (.czi)", "Test: write a synthetic 2-channel Z stack as CZI, "
        "open it with the plugin's reader and compare with what was written.",
        ["pixel values identical", "channel names identical", "voxel size identical (to 1e-6 µm)"],
        kind="verification", needs=["czi"], scenes=["cells_3d"]),
    Requirement(
        "VV-IO-02", "File reading", "Leica LIF files open the chosen image correctly",
        "Opening a LIF file with several images shall offer them in a chooser and give the "
        "chosen image's pixel values, channel names, voxel size and time interval.",
        "Drag-and-drop reader (.lif) with image chooser", "Test: write a synthetic LIF "
        "with two images (one a time series), choose each, compare with what was written.",
        ["both images listed", "pixel values identical", "channel names identical",
         "voxel size and time interval identical (to 1e-6)"],
        kind="verification", needs=["lif"], scenes=["timelapse_3d"]),
    # ---- segmentation ---------------------------------------------------------------------
    Requirement(
        "VV-SEG-01", "Segmentation", "2D nuclei are found and outlined",
        "Cellpose segmentation of a 2D nuclear image shall find the nuclei and outline them "
        "accurately.",
        "Segmentation section (2D image)", "Test on the nuclei_2d scene (SNR 12).",
        ["F1 at IoU 0.5 >= {seg2d_f1}", "mean IoU of matched nuclei >= {seg2d_iou}",
         "|count error| <= {seg2d_count:.0%}"],
        needs=["segmentation"], scenes=["nuclei_2d"]),
    Requirement(
        "VV-SEG-02", "Segmentation", "3D nuclei are found in true 3D mode",
        "Cellpose in true 3D mode, with the anisotropy taken from the voxel size, shall find "
        "and outline nuclei in an anisotropic Z stack.",
        "Segmentation section, mode 3D", "Test on the nuclei_3d scene (Z step 1 µm, pixels 0.5 µm).",
        ["F1 at IoU 0.5 >= {seg3d_f1}", "mean IoU of matched nuclei >= {seg3d_iou}"],
        needs=["segmentation"], scenes=["nuclei_3d"]),
    Requirement(
        "VV-SEG-03", "Segmentation", "3D nuclei by 2D planes + stitching",
        "Segmenting each plane and stitching the planes shall give whole 3D nuclei.",
        "Segmentation section, mode 2D per plane + stitch", "Test on the nuclei_3d scene.",
        ["F1 at IoU 0.5 >= {stitch_f1}"],
        needs=["segmentation"], scenes=["nuclei_3d"]),
    Requirement(
        "VV-SEG-04", "Segmentation", "Whole cells with a nuclear channel",
        "Cellpose with a cell (cytoplasm) channel and a nuclear channel shall find and "
        "outline whole cells.",
        "Segmentation section, nuclear channel", "Test on the cells_2d scene.",
        ["F1 at IoU 0.5 >= {cells_f1}", "mean IoU of matched cells >= {cells_iou}"],
        needs=["segmentation"], scenes=["cells_2d"]),
    Requirement(
        "VV-SEG-05", "Segmentation", "Robust to image noise",
        "Segmentation quality shall hold up as the signal-to-noise ratio (SNR) falls to "
        "levels seen in live-cell imaging.",
        "Segmentation section", "Test on the same nuclei at SNR 20, 8, 4 and 2 (SNR 2 is "
        "reported only).",
        ["F1 at IoU 0.5 >= {snr_high_f1} at SNR 20 and 8", "F1 at IoU 0.5 >= {snr_low_f1} at SNR 4"],
        needs=["segmentation"], scenes=["snr_20", "snr_8", "snr_4", "snr_2"]),
    Requirement(
        "VV-SEG-06", "Segmentation", "Segmenting a painted region",
        "Segmenting only a painted region shall read only the region's bounding box, place "
        "the result correctly over the image, keep only objects mostly inside the painted "
        "area, and find them as well as a whole-image run does.",
        "Segmentation section: Region, Draw…, Drop cells mostly outside the painted area",
        "Test: paint a disc over part of nuclei_2d, run the panel's region steps "
        "(region_crop, painted_mask, segment, keep_inside) and compare with the true "
        "nuclei mostly inside the disc, cut to the region's bounding box (what the run sees).",
        ["the image read is the region's bounding box", "no object mostly outside the painted area",
         "F1 at IoU 0.5 within {region_f1_drop} of the whole-image F1 (or better)"],
        needs=["segmentation"], scenes=["nuclei_2d"]),
    Requirement(
        "VV-SEG-07", "Segmentation", "Threshold + watershed does each step as specified",
        "The Threshold + watershed tab shall threshold at the value the chosen method gives, "
        "label connected components exactly, and split objects only within the foreground, "
        "numbering them 1..n.",
        "Segmentation section, Threshold + watershed tab",
        "Test on nuclei_2d and nuclei_3d against an independent calculation with SciPy / "
        "scikit-image: the Otsu threshold of the same normalised, smoothed image; connected "
        "components of the same foreground; a manual threshold with no smoothing or clean-up "
        "against the plain image > value.",
        ["threshold = Otsu of the processed image (relative error <= {exact_rel:g})",
         "Split: none gives exactly the connected components of the foreground",
         "the watershed objects cover exactly the foreground, and each lies within one component",
         "objects numbered 1..n, none smaller than the minimum size",
         "manual threshold: objects = connected components of image > value, exactly"],
        kind="verification", scenes=["nuclei_2d", "nuclei_3d"]),
    Requirement(
        "VV-SEG-08", "Segmentation", "Threshold + watershed finds nuclei in 2D and 3D",
        "With its defaults, the Threshold + watershed tab shall find and outline separated "
        "nuclei in 2D and in anisotropic 3D stacks, also at low signal-to-noise. (It needs no "
        "GPU or model, so it is checked on every run, whichever segmentation back-end is chosen.)",
        "Segmentation section, Threshold + watershed tab (3D, and 2D per plane + stitch)",
        "Test on nuclei_2d (SNR 12), snr_4 and nuclei_3d (Z step 1 µm, pixels 0.5 µm), with the "
        "tab's defaults: smoothing 1 px, Otsu, fill holes, distance watershed, min size 15.",
        ["2D: F1 at IoU 0.5 >= {classic2d_f1}, mean IoU >= {classic2d_iou}",
         "SNR 4: F1 at IoU 0.5 >= {classic_snr4_f1}",
         "3D: F1 at IoU 0.5 >= {classic3d_f1}, mean IoU >= {classic3d_iou}",
         "3D by 2D planes + stitching: F1 at IoU 0.5 >= {classic3d_f1}"],
        scenes=["nuclei_2d", "snr_4", "nuclei_3d"]),
    Requirement(
        "VV-SEG-10", "Segmentation", "StarDist finds nuclei in 2D and per plane in 3D",
        "The StarDist tab shall segment nuclei with StarDist's pretrained fluorescence model in 2D, "
        "and in a Z stack plane by plane with the planes stitched.",
        "Segmentation section, StarDist tab (2D_versatile_fluo; Z stacks: 2D model per plane, stitched)",
        "Test on nuclei_2d and nuclei_3d with real StarDist on the CPU and the tab's defaults "
        "(the model's own probability and overlap thresholds, scale 1, stitch threshold 0.3).",
        ["2D: F1 at IoU 0.5 >= {sd2d_f1} and mean IoU >= {sd2d_iou}",
         "3D per plane, stitched: F1 at IoU 0.5 >= {sd3d_f1}"],
        needs=["stardist"], scenes=["nuclei_2d", "nuclei_3d"]),
    Requirement(
        "VV-SEG-14", "Segmentation", "InstanSeg finds nuclei and whole cells in one run",
        "The InstanSeg tab shall segment nuclei in 2D and, plane by plane with the planes stitched, in "
        "a Z stack; and whole cells with their nuclei from several channels in one run, each nucleus "
        "with the number of its cell.",
        "Segmentation section, InstanSeg tab",
        "Test with real InstanSeg on the CPU and the tab's defaults: single_channel_nuclei on nuclei_2d "
        "and nuclei_3d; fluorescence_nuclei_and_cells (Cells and nuclei) on the nuclear and cytoplasm "
        "channels of cells_2d, and of cells_3d with the nuclear channel chosen. Whole cells in the Z stack "
        "are reported without a limit: the model is 2D and splits some of them between planes. Where "
        "Cellpose runs too, its results on the same scenes, and both methods' on the noise scenes, are "
        "listed side by side, without a limit.",
        ["nuclei, 2D: F1 at IoU 0.5 >= {is2d_f1} and mean IoU >= {is2d_iou}",
         "nuclei, 3D per plane, stitched: F1 at IoU 0.5 >= {is3d_f1}",
         "whole cells, 2D: F1 at IoU 0.5 >= {is_cells_f1} and mean IoU >= {is_cells_iou}",
         "their nuclei, 2D: F1 at IoU 0.5 >= {is_cells_f1}",
         "their nuclei, 3D, with the nuclear channel: F1 at IoU 0.5 >= {is_nuclei_3d_f1}",
         "every nucleus has the number of the cell it lies in"],
        needs=["instanseg"], scenes=["nuclei_2d", "nuclei_3d", "cells_2d", "cells_3d", "snr_20", "snr_8", "snr_4",
                                     "snr_2"]),
    Requirement(
        "VV-SEG-15", "Segmentation", "Detect + classify turns a network's boxes into objects with a class",
        "The Detect + classify tab shall run a detector over the whole image in overlapping tiles at the "
        "detector's pixel size, count an object seen in two tiles once, make one object per box (or name the "
        "objects of another segmentation), and carry each object's class to Measurements and Cytometry.",
        "Segmentation section, Detect + classify tab; Measurements; Cytometry",
        "Test on a drawn scene of four rows of cells at half the detector's pixel size, with a stand-in network that "
        "finds every whole bright area of a tile. It tests everything but the trained network (VV-SEG-16).",
        ["every cell is found once, with its class",
         "every side of every box is within {det_box_px} px of the truth",
         "every ellipse's area is within {det_area_rel} (relative) of its round cell's",
         "Name existing objects: every object keeps its number and pixels, and gets its class",
         "in a Z stack, the objects of the projection are on every plane",
         "Cytometry counts the objects of each class that were drawn"],
        needs=["torch"]),
    Requirement(
        "VV-SEG-16", "Segmentation", "Inner and outer hair cells are found and told apart",
        "The Detect + classify tab's hair cell model shall find the hair cells of the cochlea in fluorescence images "
        "of their hair bundles and cell bodies, and tell inner from outer ones.",
        "Segmentation section, Detect + classify tab (Hair cells (HCAT), the tab's defaults)",
        "Test with the published weights on the CPU, on 10 published images with boxes drawn by experts "
        "(zenodo.org/records/10476880, CC BY 4.0): the first image under 30 MB of each lab whose description names "
        "both stains and the pixel size, large ones cropped where they have the most cells. Some of these images "
        "were probably used to train the model, so new images may score lower.",
        ["all images together: F1 (boxes, IoU 0.3) >= {hc_f1}",
         "all images together: mean share of inner and of outer hair cells given their class >= {hc_class}"],
        needs=["hair_cells"]),
    Requirement(
        "VV-SEG-17", "Segmentation", "A click outlines the object clicked on",
        "The Click to segment tab shall outline the object that is clicked on, improve the outline with further "
        "clicks on and beside the object, and follow it through a Z stack.",
        "Segmentation section, Click to segment tab",
        "Test with the tab's default micro-sam 2 model on the CPU. Every nucleus of nuclei_2d and every cell of cells_2d "
        "(cytoplasm channel) is clicked once at its deepest point, then up to twice more where the outline is most "
        "wrong, on or off the object as a person would. The six largest nuclei of nuclei_3d are clicked once on "
        "their largest plane and followed.",
        ["nuclei, 2D: mean IoU after one click >= {click_nuclei_iou}",
         "whole cells, 2D: mean IoU after one click >= {click_cells_iou}",
         "2D, both: mean IoU after up to two corrections >= {click_corrected_iou}",
         "nuclei, 3D: mean IoU, followed from one click >= {click_follow_iou}",
         "every outline holds the click it was made from"],
        needs=["clicks"], scenes=["nuclei_2d", "cells_2d", "nuclei_3d"]),
    Requirement(
        "VV-SEG-09", "Segmentation", "Touching nuclei are split by the watershed",
        "Nuclei that touch shall be separated by the watershed rather than merged as one "
        "connected component.",
        "Segmentation section, Threshold + watershed tab: Split touching objects",
        "Test on touching_2d and touching_3d (nuclei packed so that some press into each other), "
        "with the distance watershed (default) and with connected components only.",
        ["with the watershed: F1 at IoU 0.5 >= {touch_f1} in 2D and 3D",
         "the watershed's F1 is at least {touch_gain} higher than connected components alone",
         "the watershed merges fewer nuclei than connected components"],
        scenes=["touching_2d", "touching_3d"]),
    Requirement(
        "VV-SEG-11", "Segmentation", "Sum channels adds the channels exactly, without overflow",
        "With Sum channels, the Segmentation tabs shall segment the pixel-by-pixel sum of the "
        "ticked channels, made in a type wide enough that no sum overflows or wraps round, placed "
        "over the first channel, made once and reused; channels of different shapes shall be "
        "refused, and one chosen channel shall be segmented as itself, as before.",
        "Segmentation section, all tabs: Image, Sum channels",
        "Test: the nuclei, cytoplasm and membrane channels of cells_3d (uint16), full-scale "
        "8- and 16-bit pairs and a dask (lazily read) channel, summed by the plugin and by an "
        "independent 64-bit NumPy sum; the summed layer made in a napari viewer model.",
        ["sum identical to the independent 64-bit sum (cells_3d, full-scale 8- and 16-bit, dask)",
         "two full-scale 16-bit channels sum to 131070 (no overflow); type float32",
         "the summed layer has the first channel's axes, scale and translate, and is made once",
         "different shapes refused; one channel gives that layer itself"],
        kind="verification", needs=["napari"], scenes=["cells_3d"]),
    Requirement(
        "VV-SEG-12", "Segmentation", "Whole cells are found in the sum of a nuclear and a cytoplasm channel",
        "Segmenting the sum of a nuclear and a cytoplasm (cell body) channel shall give whole cells, "
        "nucleus included, as one object each.",
        "Segmentation section, Threshold + watershed tab: Image, Sum channels",
        "Test on cells_2d and cells_3d (cytoplasm stain is dark over the nucleus) with the tab's "
        "defaults, on nuclei + cytoplasm; the nuclear channel alone is reported for comparison.",
        ["F1 at IoU 0.5 against the true cells >= {sum_f1} in 2D and 3D",
         "mean IoU of matched cells >= {sum_iou} in 2D and 3D",
         "share of true nuclear pixels inside a found cell >= {sum_nuclei_inside}"],
        scenes=["cells_2d", "cells_3d"]),
    Requirement(
        "VV-SEG-13", "Segmentation", "Cellpose finds whole cells in the sum of a nuclear and a cytoplasm channel",
        "Cellpose on the sum of a nuclear and a cytoplasm channel, with no separate nuclear channel, "
        "shall find and outline whole cells.",
        "Segmentation section, Cellpose tab: Image, Sum channels (Nuclear channel: none)",
        "Test on cells_2d with the chosen segmentation back-end, on nuclei + cytoplasm summed as the "
        "panel sums them.",
        ["F1 at IoU 0.5 >= {sum_cp_f1}", "mean IoU of matched cells >= {sum_cp_iou}"],
        needs=["segmentation"], scenes=["cells_2d"]),
    # ---- Cellpose 3 built in ----------------------------------------------------------------
    Requirement(
        "VV-CP3-01", "Cellpose 3 built in", "Cellpose 3's models find the same objects as in real Cellpose 3",
        "Next to Cellpose 4, cyto3, nuclei and a Cellpose 3 model file shall give the objects that "
        "Cellpose 3.1.1.3 gives, in 2D, per plane with stitching, and in true 3D.",
        "Segmentation section, Cellpose tab: Model (cyto3, nuclei, a model file)",
        "Test: the same scenes and settings here and in an environment with Cellpose 3.1.1.3 "
        "(nuclei_2d, cells_2d with the nuclear channel, nuclei_3d), object by object.",
        ["each case: objects found, and >= {cp3_share:.0%} of them the same at IoU >= {cp3_iou}",
         "each case: object counts within {cp3_count:.0%}"],
        kind="verification", needs=["cellpose3_copy", "cellpose3_reference"],
        scenes=["nuclei_2d", "cells_2d", "nuclei_3d"]),
    Requirement(
        "VV-CP3-02", "Cellpose 3 built in", "The automatic diameter equals real Cellpose 3's",
        "The diameter estimated by the size models of cyto3 and nuclei shall be that of Cellpose 3.1.1.3.",
        "Segmentation section, Cellpose tab: Diameter automatic",
        "Test on nuclei_2d, against an environment with Cellpose 3.1.1.3.",
        ["each model: relative difference <= {cp3_diameter:.0%}"],
        kind="verification", needs=["cellpose3_copy", "cellpose3_reference"], scenes=["nuclei_2d"]),
    Requirement(
        "VV-CP3-03", "Cellpose 3 built in", "Restored images equal real Cellpose 3's",
        "Cellpose 3's denoise, deblur, upsample and one-click models shall give the images that "
        "Cellpose 3.1.1.3 gives.",
        "Processing section: Cellpose 3 restoration",
        "Test on snr_4 with the models for cells and for nuclei, against an environment with Cellpose 3.1.1.3.",
        ["each model: largest difference <= {cp3_restore} (the networks' 0-1 units)"],
        kind="verification", needs=["cellpose3_copy", "cellpose3_reference"], scenes=["snr_4"]),
    Requirement(
        "VV-CP3-04", "Cellpose 3 built in", "Denoising a noisy image does not cost objects",
        "Segmenting an image denoised by the Cellpose 3 restoration step shall find the nuclei of a "
        "noisy image about as well as, or better than, segmenting the raw image with the same "
        "Cellpose 3 model. The effect on the outlines, of the other restoration models and on "
        "Cellpose 4's default model is reported.",
        "Processing section: Cellpose 3 restoration, then Segmentation",
        "Test on 6 scenes (120 nuclei) at each of SNR 2, 4 and 8: the Processing step (denoise, nuclei), then "
        "the nuclei model on the raw and the restored images, against the truth; and Cellpose 4's default "
        "model on snr_2 and snr_4.",
        ["nuclei model, each SNR, over its 120 nuclei: F1 at IoU 0.5 lost <= {cp3_restore_f1_drop}",
         "reported, not a criterion: the mean IoU of the outlines, and F1 on single scenes of 20 nuclei"],
        needs=["cellpose3_copy", "cellpose"], scenes=["snr_2", "snr_4"]),
    Requirement(
        "VV-CP3-05", "Cellpose 3 built in", "Cellpose 3's models run as fast as in real Cellpose 3",
        "Segmentation with the built-in Cellpose 3 shall not take longer than with Cellpose 3.1.1.3.",
        "Segmentation section, Cellpose tab: Model (nuclei)",
        "Test on nuclei_2d on the CPU: the fastest of 7 runs here and in an environment with Cellpose "
        "3.1.1.3, the median of 11 rounds, the two taking turns in new processes.",
        ["time / real Cellpose 3's time <= {cp3_time}"],
        kind="verification", needs=["cellpose3_copy", "cellpose3_reference"], scenes=["nuclei_2d"]),
    # ---- secondary objects ------------------------------------------------------------------
    Requirement(
        "VV-SEC-01", "Secondary objects", "Expand grows objects by the set distance",
        "Expand shall grow each object by the set distance in µm (anisotropic voxels "
        "included), keep its number, and give contested pixels to the nearer object.",
        "Secondary objects section: Expand", "Test on the truth nuclei of cells_3d, "
        "against an independent distance calculation.",
        ["every expanded pixel is within the distance of its own object",
         "every pixel within the distance of an object is assigned (to the nearest object)",
         "every object keeps its number and all of its pixels"],
        kind="verification", scenes=["cells_3d"]),
    Requirement(
        "VV-SEC-02", "Secondary objects", "Rings and rims have the set gap and width",
        "Ring shall make a band from the gap to gap + width outside each object, and Rim a "
        "band of the width inside it, in µm.",
        "Secondary objects section: Ring, Rim", "Test on the truth nuclei of cells_3d.",
        ["ring pixels lie between gap and gap + width from their own object",
         "rim pixels lie inside their object, closer than the width to its edge",
         "numbers kept"],
        kind="verification", scenes=["cells_3d"]),
    Requirement(
        "VV-SEC-03", "Secondary objects", "Whole cells grown from nuclei match the true cells",
        "Whole cells grown from nuclei in a cell channel shall match the true cells, each "
        "with its nucleus's number; the cytoplasm shall be the cell minus its nucleus.",
        "Secondary objects section: Whole cells from these seeds (Cytoplasm, Membranes), "
        "Also add cytoplasm",
        "Test with the truth nuclei as seeds on cells_2d and cells_3d: the cytoplasm channel "
        "as Cytoplasm and the membrane channel as Membranes, with the panel's defaults (Otsu "
        "threshold x 1.0, no maximum distance). In the membrane channel the inside of each "
        "cell is as dark as the background.",
        ["mean IoU with the true cells >= {seeded_iou}", "F1 at IoU 0.5 >= {seeded_f1}",
         "every cell has its seed's number, and no true cell's membrane is mostly another seed's number",
         "cytoplasm = cell minus nucleus, exactly"],
        scenes=["cells_2d", "cells_3d"]),
    Requirement(
        "VV-SEC-04", "Secondary objects", "Whole cells from a membrane stain stay within their membranes",
        "Whole cells grown from nuclei in a membrane channel shall not depend on which automatic "
        "threshold is chosen, shall stop at their membrane without a maximum distance, and shall "
        "leave a cell that has no nucleus (or an enclosed lumen) empty rather than give it to a "
        "neighbour.",
        "Secondary objects section: Whole cells from these seeds, Channel shows: Membranes",
        "Test with the truth nuclei as seeds on the membrane channel of cells_2d and cells_3d "
        "(the inside of each cell is as dark as the background), with smoothing 0.5 µm and no "
        "maximum distance: (1) Otsu, Li and Triangle; (2) the default Otsu, measuring how much "
        "of each grown cell lies outside its true cell and membrane; (3) each nucleus left out "
        "of the seeds in turn. A sweep of Threshold x from 0.3 to 1.5 is reported as evidence "
        "(not a criterion), to show the range where the method holds.",
        ["Otsu, Li and Triangle give the same cells: mean IoU with Otsu's cells >= {membrane_agree}",
         "with each of them, mean IoU with the true cells >= {seeded_iou}",
         "share of grown voxels outside their true cell and its membrane <= {membrane_spill}",
         "no grown cell larger than {membrane_size_ratio} x its true cell",
         "a cell left without its nucleus: at most {unseeded_taken} of its inside taken by other cells"],
        scenes=["cells_2d", "cells_3d"]),
    # ---- measurements ---------------------------------------------------------------------
    Requirement(
        "VV-SEC-05", "Secondary objects", "Touching inclusions are split by the watershed",
        "Structures inside each object shall tell touching inclusions apart with a seeded "
        "watershed (on by default), in 2D and in 3D stacks with anisotropic voxels, and number "
        "them one by one.",
        "Secondary objects section: Structures inside each object, Find: Spots, Split touching: "
        "Watershed (distance); the '<objects> spots inclusions' layer",
        "Test on synthetic cells holding 1-3 spots (radius 0.4-0.5 µm) and, in about half of "
        "them, a pair of spots pressed together (4 scenes in 2D at 0.1 µm pixels, 4 in 3D at "
        "0.3 x 0.1 x 0.1 µm, SNR 8), with Otsu, Size 1.5 µm and Smoothing 0.1 µm. The same is run "
        "without a split and with the intensity watershed (shown, not a criterion).",
        ["mean F1 at IoU 0.5 >= {incl_f1}, and >= {incl_f1_low} in every scene, in 2D and 3D",
         "inclusions counted exactly in a mean share >= {incl_count} of the cells",
         "F1 at least {incl_gain} higher than without a split (mean of the scenes)"]),
    Requirement(
        "VV-SEC-06", "Secondary objects", "Every inclusion is linked to the one object it is in",
        "Each inclusion numbered one by one shall lie inside a single object; the layer numbered "
        "by object shall hold the same pixels with the object's number; the measurements shall give "
        "each inclusion the number of its object ('parent') and each object the number of its "
        "inclusions ('inclusions').",
        "Secondary objects section: Structures inside each object (both layers); Measurements "
        "section: parent and inclusions columns",
        "Test on the VV-SEC-05 scenes, with every split method, against an independent count.",
        ["inclusions spanning more than one object: 0",
         "pixels where the two layers disagree: 0",
         "inclusions whose 'parent' differs from the object they are in: 0",
         "objects whose 'inclusions' differs from the independent count: 0"],
        kind="verification"),
    Requirement(
        "VV-SEC-07", "Secondary objects", "Spots found by Cellpose",
        "Structures inside each object shall find spots with Cellpose (the default built-in "
        "model, where Segmentation → Cellpose runs) and give each spot to the object it lies in.",
        "Secondary objects section: Structures inside each object, Find: Spots, Method: Cellpose",
        "Test on the VV-SEC-05 scenes (4 in 2D, 1 in 3D; SNR 8) with real Cellpose on the CPU, the "
        "panel's settings (spot diameter 0.9 µm, probability threshold 0, at most 50 % outside the "
        "object, Cellpose shown only the objects, 3D per plane and stitched, enlarged to the spot "
        "diameter). Intensity + watershed, and Cellpose without rescaling, on the same scenes are "
        "shown for comparison.",
        ["mean F1 at IoU 0.5 >= {cp_spot_f1} in 2D and in 3D",
         "every spot kept lies in a single object"],
        needs=["cellpose"]),
    Requirement(
        "VV-SEC-09", "Secondary objects", "Cellpose spots stay within the memory free",
        "When Cellpose, enlarging the image for small spots, would need more memory than it may use, "
        "Structures inside each object shall show it the objects in groups that each fit, with the "
        "same spots as in one go, numbered one by one; and where one object alone does not fit it "
        "shall say what to change instead of running out of memory.",
        "Secondary objects section: Structures inside each object, Method: Cellpose, Cellpose in 3D: "
        "True 3D, Cellpose scaling: Enlarge to the spot diameter",
        "Test on the VV-SEC-05 3D scenes with Cellpose's settings for spots of 0.5 µm in true 3D "
        "(enlarged 2x, Z stretched 3x), a memory budget of a quarter of what one call would need, and "
        "a stand-in for Cellpose (the spots above half the brightness) run as the step runs it. The "
        "reported case (351 planes of 2992 x 2992) is estimated as a check of the memory model.",
        ["the reported case is estimated above 35 GiB (the array Cellpose failed to allocate)",
         "every Cellpose call within the budget, and more than one call",
         "spots found in groups identical, voxel for voxel, to those found in one go",
         "inclusions numbered 1...n without gaps or repeats",
         "a budget below one object: refused with the settings to change"],
        kind="verification"),
    Requirement(
        "VV-SEC-10", "Secondary objects", "Whole cells by the Segmentation tab's model take their seeds' numbers",
        "Whole cells from these seeds by Cellpose or StarDist shall run the model and settings of the "
        "Segmentation tab as they are, give each cell the model finds the number of the seed it covers "
        "most, drop cells over no seed, keep one cell per seed, and keep each seed inside its cell; and "
        "where Cellpose would need more memory than it may use, it shall say what to change instead.",
        "Secondary objects section: Whole cells from these seeds, Cells by: Cellpose / StarDist "
        "(the model of Segmentation → Cellpose / StarDist)",
        "Test on cells_2d and cells_3d with the truth nuclei as seeds and a stand-in model run as the "
        "step runs it: it returns the true cells renumbered at random, with the first cell split in two, "
        "half the seed pixels of the second left out of its cell and one extra cell over no seed; with the "
        "settings of a custom Cellpose model and of a StarDist model folder.",
        ["the model and every Segmentation tab setting reach the model as they are; the anisotropy is "
         "the seeds' voxel size",
         "every true cell but the split one found with its seed's number, voxel for voxel",
         "the split cell: the part covering more of its seed kept, the other part dropped",
         "the extra cell over no seed: dropped; every seed inside its cell",
         "cytoplasm = cell minus seed, exactly",
         "Cellpose needing more than the memory budget: refused, naming the Diameter to change"],
        kind="verification", scenes=["cells_2d", "cells_3d"]),
    # ---- processing ----------------------------------------------------------------------
    Requirement(
        "VV-PROC-01", "Processing", "The pipeline runs its steps in order on a copy",
        "The Processing pipeline shall run its enabled steps in order, each on the result of the "
        "one before, skip disabled steps, leave the input unchanged and record every step with its "
        "settings.",
        "Processing section: Pipeline, Run pipeline",
        "Test: two registration steps (along T, then along Z) on a moving 3D time-lapse, run as a "
        "pipeline and one after the other by hand; the same with the second step disabled.",
        ["pipeline result equals the steps run by hand (largest difference) == 0",
         "with the second step disabled, the result equals the first step alone",
         "input changed: 0 voxels", "steps recorded, in order, with their settings"],
        kind="verification"),
    Requirement(
        "VV-PROC-02", "Processing", "Stack registration recovers known shifts",
        "Stack registration (Translation) shall undo the drift of a time-lapse (2D and 3D) and of "
        "the planes of a Z stack to a fraction of a pixel.",
        "Processing section: Stack registration, Correct along T / Z, Transform: Translation",
        "Test on synthetic moving samples with a known movement (shifts up to 15 px, 1.5 planes in "
        "Z; 4 scenes of 8 frames each in 2D at SNR 8 and SNR 4, 2 of 4 Z stacks in 3D, 2 Z stacks "
        "whose planes drift). The residual is the RMS distance between what each registered frame "
        "and the reference read at each pixel, from the scene's truth.",
        ["2D, SNR 8: mean residual <= {reg_rms_snr8} px", "2D, SNR 4 (smoothing 0.5 µm): mean residual "
         "<= {reg_rms_snr4} px", "3D: mean residual <= {reg_rms_3d} px",
         "along Z: mean residual between neighbouring planes <= {reg_z_step} px"]),
    Requirement(
        "VV-PROC-03", "Processing", "Stack registration recovers known rotations",
        "Stack registration (Rigid) shall undo rotations of up to 10° in the YX plane, with shifts.",
        "Processing section: Stack registration, Transform: Rigid (translation + rotation)",
        "Test on synthetic moving samples rotated by up to ±10° (2D, 3 scenes of 6 frames) and ±6° "
        "(3D, 1 scene of 4 frames), SNR 8.",
        ["largest rotation error <= {reg_angle_deg}°", "mean residual <= {reg_rms_rigid} px"]),
    Requirement(
        "VV-PROC-04", "Processing", "Registration moves every channel alike and leaves still frames alone",
        "The transform measured on the reference channel shall be applied unchanged to every channel; "
        "frames that did not move shall not be moved; labels moved by a registration shall keep "
        "their numbers.",
        "Processing section: Stack registration (Reference channel); Registration results: Apply to",
        "Test: a two-channel time-lapse (the second channel a different image); a series of "
        "identical frames; a labels layer moved with the records of a registration.",
        ["second channel vs the same transforms applied by hand: largest difference == 0",
         "identical frames: largest shift found <= {reg_identity_px} px",
         "labels moved: new label numbers == 0, and each label's size within 10 %"],
        kind="verification"),
    Requirement(
        "VV-PROC-05", "Processing", "Affine and non-rigid registration undo deformation",
        "Stack registration shall undo a change of scale (Affine) and a smooth local warp of the "
        "tissue on top of drift (Non-rigid, rigid first then a smooth warp, as in IMART).",
        "Processing section: Stack registration, Transform: Affine / Non-rigid (after rigid)",
        "Test on synthetic moving samples: magnified by up to ±4 % with rotations up to 4° and "
        "shifts (3 scenes of 5 frames); warped by a smooth breathing-like field of up to 3 px on top "
        "of shifts (3 scenes of 5 frames, and one 3D scene of 3 frames). SNR 8, default settings.",
        ["affine: mean residual <= {reg_rms_affine} px",
         "non-rigid: mean residual <= {reg_rms_nonrigid} px (2D and 3D)",
         "non-rigid residual / rigid-only residual <= {reg_nonrigid_share}"]),
    Requirement(
        "VV-PROC-06", "Processing", "Registration takes the drift out of segmented cell tracks",
        "Segmenting a drifting time-lapse after Stack registration shall give cell positions that "
        "stay put, as the cells do.",
        "Processing section: Stack registration + Segmentation (Threshold + watershed) + Measurements",
        "Test: a synthetic nuclei scene whose field drifts (random walk, up to 6 µm), 8 time points; "
        "nuclei segmented in each frame with Threshold + watershed, matched frame to frame, before "
        "and after registration.",
        ["share of the track jitter (RMS centroid movement) removed >= {reg_jitter_cut}",
         "the first frame's nuclei are found again in the other frames as often after registration "
         "as before (within 5 %)"]),
    Requirement(
        "VV-PROC-07", "Processing", "Registration keeps intensities",
        "Stack registration (linear interpolation) shall not change the intensities it moves.",
        "Processing section: Stack registration, Interpolation: Linear",
        "Test: the VV-PROC-02 2D scenes (SNR 8); mean intensity inside the field, away from the "
        "edges uncovered by the movement, of each registered frame vs the reference frame.",
        ["largest relative difference <= {reg_intensity_rel}"],
        kind="verification"),
    Requirement(
        "VV-PROC-08", "Processing", "A pipeline gives the same result on a server",
        "A Processing pipeline run on ibif-napari-server (a facility server, or a cluster job, "
        "which runs the same server) shall give the same images and records as on this computer.",
        "Processing section: Run on (a server or a connected cluster)",
        "Test: an ibif-napari-server started here (HTTP on localhost); a two-channel time-lapse "
        "with two positions (sent one position at a time) registered locally and on the server.",
        ["largest difference between the images == 0", "records identical", "positions sent "
         "separately and put back in place"],
        kind="verification"),
    Requirement(
        "VV-ILL-01", "Processing", "Illumination correction recovers the shading",
        "Illumination correction shall find the uneven brightness of the field from the images "
        "themselves, for sparse and for packed cells.",
        "Processing section: Illumination correction (Flat-field, Estimate from)",
        "Test: 10 and 30 synthetic fields of sparse and of packed cells (512 × 512 px, three seeds) "
        "under one off-centre shading pattern (about 15 % RMS), with noise and a camera offset; RMS "
        "difference between the field found and the true one.",
        ["sparse cells: shading left <= {ill_sparse:.1%}", "packed cells: shading left <= {ill_dense:.1%}"],
        kind="validation"),
    Requirement(
        "VV-ILL-02", "Processing", "Illumination correction keeps intensities comparable",
        "Illumination correction shall leave evenly lit images as they are, make cells of the same "
        "brightness read the same wherever they lie, and undo a known loss of light with depth.",
        "Processing section: Illumination correction (Camera offset, Z intensity decay)",
        "Test: 20 evenly lit fields; 20 shaded fields, each cell's mean over 7 × 7 px relative to "
        "the truth; a 20-plane stack dimmed by exp(-0.05 z).",
        ["evenly lit images: RMS change <= {ill_even:.1%}",
         "spread of the cells' brightness / truth <= {ill_cells:.1%}",
         "decay found within {ill_decay} per µm"],
        kind="validation"),
    Requirement(
        "VV-UNM-01", "Processing", "Spectral unmixing finds the amount of each dye",
        "Spectral unmixing with the right mixing matrix shall find the amount of each dye, leave little "
        "of a dye in another's image, and its Poisson method shall do no worse than least squares.",
        "Processing section: Spectral unmixing (Method, Camera offset)",
        "Test: synthetic cells with four dyes that overlap, in 4 filter channels and in a lambda stack "
        "of 32 bands, 1000 and 100 photons in a dye's brightest channel, with photon noise and a camera "
        "offset (three seeds); RMS error of the amounts, worst dye, and what is read where only "
        "other dyes are.",
        ["1000 photons: error of the amounts <= {unm_error_1000:.0%}, bleed-through left <= {unm_bleed_1000:.1%}",
         "100 photons: error of the amounts <= {unm_error_100:.0%}, bleed-through left <= {unm_bleed_100:.1%}",
         "Poisson error <= least-squares error"],
        kind="validation"),
    Requirement(
        "VV-UNM-02", "Processing", "Single-stained controls give the dyes' spectra",
        "The spectrum of a dye measured in a control with only that dye shall be its true spectrum, so "
        "that unmixing with it is as good as with the true one.",
        "Processing section: Mixing matrix (A single-stained control)",
        "Test: one synthetic control per dye (four dyes, 4 filter channels and 32 bands); the spectra "
        "compared with the true ones, and the error of the amounts with either.",
        ["largest error of a spectrum <= {unm_control} (1 is the brightest channel)",
         "error added to the amounts <= {unm_control_added:.1%}"],
        kind="validation"),
    Requirement(
        "VV-UNM-03", "Processing", "Spectra are found without controls",
        "When every dye has places of its own, the spectra estimated from the mixed image alone shall be "
        "close to the true ones.",
        "Processing section: Mixing matrix (This image, no controls)",
        "Test: the images of VV-UNM-01, with the number of dyes given; the angle between each estimated "
        "and true spectrum, and the error of the amounts when unmixed with them.",
        ["1000 photons: angle <= {unm_angle_1000}°, error of the amounts <= {unm_blind_1000:.0%}",
         "100 photons: angle <= {unm_angle_100}°, error of the amounts <= {unm_blind_100:.0%}"],
        kind="validation"),
    Requirement(
        "VV-DEC-01", "Processing", "The computed PSF is the diffraction model",
        "The PSF model shall reproduce the closed forms of scalar diffraction (the Airy pattern in "
        "focus, the on-axis intensity through focus at high NA), and the textbook widths of "
        "widefield and confocal PSFs; a confocal PSF with a closed pinhole shall be the product of "
        "the excitation and emission PSFs.",
        "Processing section: Deconvolution (objective, microscope, wavelengths, pinhole)",
        "Test: the field of `_restoration.psf` against [2 J1(v)/v]² (NA 0.5, in focus) and against "
        "the closed-form integral of the on-axis field (NA 1.4 oil, ±1.5 µm), both without "
        "apodisation; lateral FWHM at 520 nm, NA 1.4 vs 0.51 λ/NA (widefield) and 0.37 λ/NA "
        "(confocal, closed pinhole, equal wavelengths); closed-pinhole confocal vs excitation × "
        "emission.",
        ["largest difference from the closed forms <= {dec_psf_closed} of the peak",
         "FWHM within {dec_psf_textbook:.0%} of the textbook values",
         "closed pinhole: within 3 % of the peak of excitation × emission"],
        kind="verification"),
    Requirement(
        "VV-DEC-02", "Processing", "Deconvolution sharpens beads and keeps their intensities",
        "Deconvolution (Richardson–Lucy, default settings) shall make sub-resolution beads "
        "narrower, laterally and axially, and keep each bead's total intensity, for the "
        "confocal and spinning-disk microscopes and the 60×/1.4 oil and 20×/0.75 air objectives.",
        "Processing section: Deconvolution (Richardson–Lucy)",
        "Test: lattices of 108 point beads of random brightness (500–2000) spaced 6 lateral and 4 "
        "axial FWHM apart, blurred with the model PSF (sample index 1.45), with Poisson noise at a "
        "peak SNR of 10 and 30; 60× at 0.065 / 0.2 µm voxels, 20× at 0.2 / 0.8 µm. Widths are the "
        "median FWHM through each bead; intensity the sum around each bead over its true value.",
        ["lateral FWHM after / before <= {dec_lateral} in every case",
         "axial FWHM after / before <= {dec_axial} in every case",
         "|median bead intensity / truth - 1| <= {dec_flux} in every case",
         "spread (CV) of bead intensity / truth no larger after than before"]),
    Requirement(
        "VV-DEC-03", "Processing", "Wiener–Butterworth needs fewer iterations",
        "Deconvolution with the Wiener–Butterworth back projector (Guo et al. 2020) shall reach in "
        "2 iterations the sharpness that classic Richardson–Lucy reaches in several.",
        "Processing section: Deconvolution, Method: Wiener–Butterworth (fast)",
        "Test: the VV-DEC-02 60× scenes at SNR 30 (confocal and spinning disk); the number of "
        "classic iterations whose lateral bead FWHM is no larger than Wiener–Butterworth's with 2.",
        ["classic iterations needed >= {dec_wb_iterations} in each case"],
        kind="verification"),
    Requirement(
        "VV-DEC-04", "Processing", "Tiles and the GPU give the same deconvolution",
        "A volume deconvolved in tiles shall equal the volume deconvolved whole, and the PyTorch "
        "(GPU) code shall give the NumPy (CPU) result.",
        "Processing section: Deconvolution, Tile size, Use the GPU",
        "Test: a 60× confocal bead scene (SNR 30) deconvolved whole and in 40-pixel tiles (both "
        "methods), and with NumPy and PyTorch (the best device PyTorch finds, or its CPU).",
        ["tiled vs whole, Richardson–Lucy: largest difference <= {dec_tile_rl:g} of the range",
         "tiled vs whole, Wiener–Butterworth: largest difference <= {dec_tile_wb:g} of the range",
         "PyTorch vs NumPy: largest difference <= {dec_backend:g} of the brightest voxel (when "
         "PyTorch is installed)"],
        kind="verification"),
    Requirement(
        "VV-DEC-05", "Processing", "A PSF measured from beads is the microscope's",
        "Averaging the beads of an image shall give the PSF they were imaged with, and deconvolving "
        "with it shall sharpen as the true PSF does, also when the computed PSF would be wrong.",
        "Processing section: Deconvolution: Measured PSF (Use these beads)",
        "Test: 16 beads at random sub-voxel places, blurred with a widefield PSF (NA 1.4) aberrated by "
        "10 µm of depth, with noise; correlation and FWHM of the averaged PSF vs the true one; a second "
        "bead image on other voxels, deconvolved with the measured, the true and the unaberrated "
        "computed PSF.",
        ["correlation with the true PSF >= {dec_beads_ncc}", "FWHM within {dec_beads_width:.0%}",
         "FWHM after deconvolution within {dec_beads_width:.0%} of that with the true PSF"],
        kind="validation"),
    Requirement(
        "VV-DL-01", "Processing", "The bundled networks restore structures they never saw",
        "Each bundled deep-learning deconvolution model (RLN, trained on synthetic points, spheres, "
        "shells and filaments) shall restore objects of a shape it was not trained on at least as "
        "well as Richardson–Lucy, and better than the raw image.",
        "Processing section: Deep-learning deconvolution (RLN)",
        "Test: per bundled model, 4 new synthetic volumes (32 × 96 × 96) of textured ellipsoids "
        "(never in training) and 4 of the training structures with a new seed, at the model's "
        "microscope and voxel size, with Poisson and read noise; PSNR and SSIM against the target "
        "(the object at half the PSF's width) after a least-squares gain and offset, for the raw "
        "image, Richardson–Lucy (20 iterations) and the model; and the model's total light over the "
        "objects' (without background).",
        ["model SSIM - Richardson–Lucy SSIM >= {dl_ssim_vs_rl} on the unseen shapes, every model",
         "model PSNR - Richardson–Lucy PSNR >= {dl_psnr_vs_rl} dB on the unseen shapes, every model",
         "model SSIM > raw SSIM on both sets, every model",
         "reported, not a criterion: the restored light over the objects' true light per volume "
         "(network output is not for intensity measurement)"],
        needs=["torch", "rln_models"]),
    Requirement(
        "VV-DL-02", "Processing", "The networks do not invent objects",
        "A bundled model shall not put light where the sample has none: an object removed from "
        "the scene shall vanish from the output, and pure noise shall not become brighter spots "
        "than Richardson–Lucy makes of it.",
        "Processing section: Deep-learning deconvolution (RLN)",
        "Test: per bundled model, a synthetic scene restored with and without one of its objects "
        "(same noise elsewhere): the output's light in the removed object's place over that with "
        "the object, for 6 objects; and volumes of background and noise only, restored by the "
        "model and by Richardson–Lucy (20 iterations): the brightest voxel; and a "
        "volume with objects in one third only, restored in 96-pixel tiles (each tile is "
        "normalised by the network on its own): the brightest voxel in the empty part over that "
        "on the objects, against Richardson–Lucy's.",
        ["light left where an object was removed <= {dl_ghost:.0%} of the light with it (median)",
         "brightest voxel on pure noise, model over Richardson–Lucy <= {dl_noise_peaks}",
         "empty-tile peak over object peak, model over Richardson–Lucy <= {dl_noise_peaks}"],
        needs=["torch", "rln_models"]),
    Requirement(
        "VV-DL-03", "Processing", "Training a deconvolution model is reproducible",
        "Training from the same recipe and seed on a CPU, with the same number of threads, "
        "shall give the same weights, a different seed shall not, and training shall lower the loss.",
        "Processing section: Deep-learning deconvolution (RLN): Train a model for your microscope",
        "Test: a 40×/1.15 water recipe trained for 60 steps, twice with one seed and once with "
        "another, on the CPU; the loss of the last steps vs the first.",
        ["same seed: largest difference between the weights == 0", "another seed: weights differ",
         "last loss < first loss"],
        kind="verification", needs=["torch"]),
    Requirement(
        "VV-DL-04", "Processing", "A model used outside its training is reported",
        "The deep-learning deconvolution step shall warn when the image's voxel size or emission "
        "wavelength is far from the model's, and resampling to the model's voxel size shall keep "
        "the result close to that on the model's own voxels; how much the result degrades is "
        "measured.",
        "Processing section: Deep-learning deconvolution (RLN): Match the model's voxel size; "
        "the step's summary and records",
        "Test: the 60× oil confocal model on synthetic volumes at its voxel size, at voxels 25 % "
        "larger in Z and Y-X (resampled, and not) and at an emission 80 nm longer; SSIM against the "
        "target in each case, and the step's summary.",
        ["voxel size and emission mismatches named in the summary",
         "SSIM lost with resampling <= {dl_resample}"],
        kind="verification", needs=["torch", "rln_models"]),
    Requirement(
        "VV-DL-07", "Processing", "Noise2Void removes noise and invents nothing",
        "Noise2Void denoising, trained on the noisy images alone, shall bring them closer to the "
        "truth than a blur can, keep the objects' brightness, and leave images of noise alone empty.",
        "Processing section: Denoising (Noise2Void): Network: train on these images, 2D",
        "Test: 12 synthetic images (256 × 256 px, cells and fibres, Poisson and Gaussian noise) at "
        "SNR 4 and 8, the default settings; PSNR against the truth, compared with the best of six "
        "Gaussian blurs; mean of the bright pixels vs the truth; the trained network on 4 images with "
        "background and noise only; tiled vs whole.",
        ["PSNR gain at SNR 4 >= {n2v_gain} dB", "PSNR minus the best Gaussian's >= {n2v_vs_blur} dB",
         "mean of the bright pixels within {n2v_mean:.0%} of the raw image's",
         "noise only: spread left <= {n2v_ghost:.0%} of the noise", "tiled = whole within 1e-3 of the SD"],
        kind="validation", needs=["torch"]),
    Requirement(
        "VV-SEC-08", "Secondary objects", "Spots found by StarDist",
        "Structures inside each object shall find spots with StarDist and give each to the object "
        "it lies in.",
        "Secondary objects section: Structures inside each object, Method: StarDist",
        "Test on the VV-SEC-05 scenes (4 in 2D, 1 in 3D per plane; SNR 8) with real StarDist "
        "(2D_versatile_fluo) on the CPU, shown only the objects as the panel does; scales 1 and 2 "
        "(the spots are smaller than the nuclei the model was trained on). Reported per scale.",
        ["mean F1 at IoU 0.5 at the better scale >= {sd_spot_f1} in 2D and in 3D",
         "every spot kept lies in a single object"],
        needs=["stardist"]),
    Requirement(
        "VV-MEAS-01", "Measurements", "Object size in µm² / µm³",
        "The measured area or volume shall equal the voxel count times the voxel size, and "
        "agree with the true shape's analytic size.",
        "Measurements section: area / volume, equivalent diameter",
        "Test on the truth nuclei and cells of nuclei_2d and cells_3d.",
        ["size = voxel count x voxel size (relative error <= {exact_rel:g})",
         "median relative difference from the analytic ellipse / ellipsoid size <= {analytic_size_rel:.0%}"],
        kind="verification", scenes=["nuclei_2d", "cells_3d"]),
    Requirement(
        "VV-MEAS-02", "Measurements", "Object centroids in µm",
        "Measured centroids shall be in µm in the image's coordinates (including its offset).",
        "Measurements section: centroid Z/Y/X (µm), click a row to go to the object",
        "Test on timelapse_3d (offset origin) through napari layers, against the analytic "
        "centres and an independent centre-of-mass calculation.",
        ["equal to the independent centre of mass (relative error <= {exact_rel:g})",
         "within {centroid_voxels} voxel diagonal of the true centre"],
        kind="verification", needs=["napari"], scenes=["timelapse_3d"]),
    Requirement(
        "VV-MEAS-03", "Measurements", "Intensity statistics per object",
        "Mean, median, min, max, standard deviation and sum of each channel shall be exact "
        "for each object, and the mean shall estimate the true (noise-free) mean.",
        "Measurements section: <channel> mean / median / min / max / std / sum",
        "Test on cells_3d (3 channels) against independent statistics, and against the "
        "noise-free image.",
        ["all six statistics equal the independent values (relative error <= {exact_rel:g})",
         "mean within {noise_se} standard errors of the noise-free mean for every object"],
        scenes=["cells_3d"]),
    Requirement(
        "VV-MEAS-04", "Measurements", "Time series and joined tables",
        "Measuring a time series shall give one row per object and time point, and the "
        "joined table shall put nucleus, cell and cytoplasm of the same number on one row.",
        "Measurements section: T column, All objects (one row per label)",
        "Test on timelapse_3d (3 time points, intensity rising 25% per step).",
        ["one row per object and time point", "intensity ratio to time 0 within "
         "{drift_rel:.0%} of the true ratio", "joined table: one row per (T, label) with all three objects"],
        needs=["napari"], scenes=["timelapse_3d"]),
    Requirement(
        "VV-MEAS-05", "Measurements", "Measurements on segmented nuclei are accurate",
        "Measurements of segmented nuclei shall be close to those of the true nuclei.",
        "Segmentation section + Measurements section", "Test: segment nuclei_3d, match to the "
        "truth, compare volume and mean intensity of the matched nuclei.",
        ["median relative volume error <= {e2e_size_rel:.0%}",
         "median relative mean-intensity error <= {e2e_mean_rel:.0%}"],
        needs=["segmentation"], scenes=["nuclei_3d"]),
    # ---- saving --------------------------------------------------------------------------
    Requirement(
        "VV-MEAS-06", "Measurements", "Inclusions summarised in the objects around them",
        "For objects holding inclusions, the measurements shall give the number of inclusions, "
        "their mean, median, sd and total size, the fraction of the object they cover, and per "
        "channel their mean and total intensity.",
        "Measurements section: Summarise the inclusions inside each object (<inclusions> count, "
        "mean / median / sd / total area or volume, fraction, <channel> mean / total)",
        "Test on the VV-SEC-05 scenes (2D and 3D) with their true spots as the inclusions, against "
        "a calculation of the same values straight from the arrays.",
        ["largest relative difference over every object and summary column <= {exact_rel}",
         "objects with a wrong count: 0"],
        kind="verification"),
    Requirement(
        "VV-WS-01", "Saving", "A saved workspace reopens exactly",
        "Saving the workspace and opening it again shall restore every image and labels "
        "layer bit for bit, with its voxel size, offset and the measurement tables.",
        "Save workspace section: Save workspace / Open workspace", "Test on cells_3d.",
        ["arrays identical", "scale and translate identical", "measurement tables identical"],
        kind="verification", needs=["napari"], scenes=["cells_3d"]),
    Requirement(
        "VV-PROT-06", "Saving", "The experiment record is complete",
        "Every action that makes, changes or removes a layer or a table shall add one entry to the "
        "experiment record, with every setting needed to repeat it and its inputs linked to the "
        "layers they were, and the record shall reopen unchanged from a saved workspace.",
        "Protocol section: the experiment record; Save workspace / Open workspace",
        "Test on cells_3d: threshold + watershed, expand, NOT, Measurements, a manual edit, a rename, a "
        "removal and a failed run, done as the panels do them; each step is then run again from its "
        "entry alone.",
        ["one entry per action, in order, each finished or failed as it was",
         "every step's entry holds all its settings and links each input to a layer by id",
         "each step run again from its entry gives its layer bit for bit",
         "the record reopens from the workspace with the same entries"],
        kind="verification", needs=["napari"], scenes=["cells_3d"]),
    # ---- protocols and batch runs ------------------------------------------------------------
    Requirement(
        "VV-PROT-01", "Protocols", "A session made into a protocol and replayed gives the same results",
        "A protocol made from the experiment record of an interactive session shall, run by ibif-napari-run on "
        "the same file, give the same layers and tables.",
        "Protocol section: Make protocol from selected layers; ibif-napari-run",
        "Test on timelapse_3d: registration, threshold + watershed, a trial expansion removed again, expand, "
        "NOT, Measurements and a rename, done as the sections do them; the protocol is made from the record and "
        "replayed on the file.",
        ["the protocol has the steps that made the results, in order (the trial left out)", "the replay finished",
         "labels identical (CPU steps)", "measurement table equal"],
        kind="verification", needs=["napari"], scenes=["timelapse_3d"]),
    Requirement(
        "VV-PROT-02", "Protocols", "A protocol gives the same results wherever it runs",
        "A protocol run on the same datasets by the editor, from the command line, with its GPU steps on a "
        "facility server, and as a Slurm array job (files and regions uploaded, results fetched back) shall give "
        "the same layers and tables: exactly for CPU steps, and within GPU round-off for GPU steps.",
        "Protocol editor (Test here); ibif-napari-run (--server); Run batch… (Run on: a server, a Slurm cluster, "
        "a workstation); Batch jobs",
        "Three copies of cells_3d, one with a drawn region; Cellpose (marked for the GPU) played by a stand-in "
        "with its interface, an in-process facility server, and a stand-in Slurm reached through a local shell.",
        ["the command line finished", "the server ran the GPU step and only it", "one Slurm array task per dataset",
         "the region was uploaded with the batch", "the cluster batch finished and was fetched",
         "command line: labels and tables identical to the editor's",
         "server: labels and tables identical to the editor's",
         "Slurm array: labels and tables identical to the editor's", "the region applied everywhere"],
        kind="verification", scenes=["cells_3d"]),
    Requirement(
        "VV-PROT-03", "Protocols", "Protocols reopen exactly and wrong ones are refused",
        "A saved protocol shall reopen identical; an unknown step, unknown setting, out-of-range value, input "
        "that is not an earlier step or a dataset input, extra field or newer format version shall be refused, "
        "naming the step.",
        "Protocol files (*.ibif-protocol.json); ibif-napari-run",
        "A protocol of four steps is saved and reopened, then eight kinds of wrong protocol are loaded.",
        ["JSON round trip exact", "every wrong protocol refused", "every refusal names the step (or the format)"],
        kind="verification"),
    Requirement(
        "VV-PROT-04", "Protocols", "Dataset channels are matched to the protocol's inputs",
        "A protocol's inputs shall be matched to each dataset's channels by name, then emission wavelength "
        "(± 15 nm), then position if allowed; a dataset that does not match shall be reported and not run.",
        "ibif-napari-run (preflight, --check)",
        "Five copies of cells_3d: as is, channels reordered, renamed with emissions, a channel missing, renamed "
        "without emissions.",
        ["every match or mismatch as expected", "the matched datasets ran", "nothing ran on a mismatched dataset"],
        kind="verification", scenes=["cells_3d"]),
    Requirement(
        "VV-PROT-05", "Protocols", "A stopped batch resumes with the same results",
        "A dataset stopped part-way shall resume after its last finished step and give the same results as a "
        "run never stopped; a finished dataset shall be skipped.",
        "ibif-napari-run (resume)",
        "A run on cells_3d is stopped as its third step starts, then run again, and compared with a clean run.",
        ["the run was stopped part-way", "same outputs as an uninterrupted run", "no step run twice to completion",
         "a finished dataset is skipped"],
        kind="verification", scenes=["cells_3d"]),
    Requirement(
        "VV-PROT-07", "Protocols", "A batch equals running each dataset by hand, and pools their tables",
        "Each dataset of a batch shall get the same results as its steps run one by one, and the pooled table "
        "shall be the datasets' tables joined with a dataset column.",
        "ibif-napari-run (results per dataset, pooled tables)",
        "Five datasets made from cells_3d (shifted, each with its own noise), against the steps called directly.",
        ["every dataset finished", "each dataset equals its steps run by hand",
         "the pooled table equals the datasets' tables joined"],
        kind="verification", scenes=["cells_3d"]),
    Requirement(
        "VV-PROT-08", "Protocols", "A region per dataset restricts a batch exactly as the Segmentation tab does",
        "A batch with a drawn region, a region from a layer and a region file shall each give what interactive "
        "segmentation gives with the same region (bounding-box crop, objects mostly outside a painted area "
        "dropped); Whole image shall equal no region. Exact for CPU steps.",
        "Run batch… (Region column), ibif-napari-run --regions",
        "Four copies of cells_3d tiled 2 x 2: a painted disc, a Shapes rectangle in µm, a region TIFF, and the whole image, "
        "against the Segmentation tab's own region code on the same region layers.",
        ["every dataset finished", "a drawn region equals the tab's", "a region from a layer equals the tab's",
         "a region file equals the tab's", "whole image equals no region",
         "regions stored with the batch, source and fingerprint reported"],
        kind="verification", scenes=["cells_3d"]),
    Requirement(
        "VV-PROT-09", "Protocols", "Gates and trained classifiers give the same classes in a batch as interactively",
        "A protocol's cytometry.gate and cytometry.classify steps shall give each dataset the gate, phenotype "
        "and class columns that the Cytometry workbench and Classification tab give on that dataset's table "
        "(drawn gates as fixed limits), and the pooled table shall hold every dataset's classified objects.",
        "Protocol editor (Cytometry steps), Make protocol from session (and their Cytometry), "
        "Cytometry: Open a batch's pooled table…",
        "Three copies of cells_3d tiled 3 x 3: a gate, a phenotype and a classifier trained on the first dataset, "
        "batch against the workbench code on each dataset's own table.",
        ["every dataset finished", "gate and phenotype columns equal the workbench's",
         "classes equal the Classification tab's on the gated objects",
         "the pooled table holds every dataset's classified objects"],
        kind="verification", scenes=["cells_3d"]),
    # ---- spatial hierarchy -----------------------------------------------------------------
    Requirement(
        "VV-SPA-01", "Spatial hierarchy", "Neighbourhoods are drawn around every object and overlap",
        "A neighbourhood shall be drawn around every object: the object and every object within "
        "the radius (or its k nearest, exactly k even when distances tie), so neighbourhoods overlap "
        "and an object is in as many as there are objects within the radius of it.",
        "Cytometry workbench, Neighbourhoods tab: Run, Make a level from this (memberships column)",
        "Test on a synthetic tissue of 1,152 square cells on a 10 µm lattice (many tied distances), "
        "against a brute-force distance calculation.",
        ["every window's members are exactly the cells within the radius of its own cell",
         "each cell's memberships = the cells within the radius of it",
         "k nearest: every window has k + 1 members, its own cell included, despite ties",
         "windows overlap: the median cell is in more than one"],
        kind="verification", needs=["napari"]),
    Requirement(
        "VV-SPA-02", "Spatial hierarchy", "Neighbourhood types and regions recover known tissue structure",
        "Neighbourhood types of the cells, and of windows built on them, shall recover a known "
        "arrangement of tissue compartments, and regions of the windows of one type shall be the "
        "compartments themselves, one region each.",
        "Neighbourhoods tab at two levels (cells, then their windows), Make regions…",
        "Synthetic tissue: 8 vertical bands 60 µm wide, alternating tubule (80% epithelial cells) and "
        "interstitium (60% stromal, 25% immune), cell classes drawn at random. Types: radius 15 µm, "
        "2 types, k-means; regions of the windows' tubule type, joined where their cells touch, "
        "member closeness 0.5, at least 10 windows.",
        ["adjusted Rand index of the cells' types with the bands >= {spa_cells_ari}",
         "adjusted Rand index of the windows' types (level 1) with the bands >= {spa_windows_ari}",
         "one region per tubule band, and no other region",
         "each region: share of its cells in its band >= {spa_region_purity}",
         "each band: share of its cells in its region >= {spa_region_recall}"],
        kind="validation", needs=["napari"]),
    Requirement(
        "VV-SPA-03", "Spatial hierarchy", "Moving between levels is exact",
        "Following a selection to another level, showing a level on the image, bringing columns from "
        "another level and saving the workspace shall give exactly what the levels' memberships say.",
        "Cytometry workbench: Follow selection to, Show on image (at a level), Columns from levels…, "
        "Save workspace / Open workspace",
        "On the levels of VV-SPA-02, against products of the membership matrices computed here.",
        ["members of the regions (down two levels) = the cells their windows contain",
         "windows containing the epithelial cells (up) = those with an epithelial member",
         "on the image, every cell's pixels carry the value of its own window",
         "a column brought down = the mean over the windows containing each cell",
         "levels, their tables and memberships reopen identical from a saved workspace"],
        kind="verification", needs=["napari"]),
]

BY_ID = {r.id: r for r in REQUIREMENTS}


def markdown(limits=None):
    """The requirements as a Markdown document (docs/vv/requirements.md)."""
    lines = [
        "# IBIF napari: V&V requirements",
        "",
        "Generated from `src/ibif_napari/vv/requirements.py` "
        "(`ibif-napari-vv requirements > docs/vv/requirements.md`). Do not edit by hand.",
        "",
        "*Verification* compares the tool with an independent calculation of the same thing; "
        "*validation* compares it with the synthetic truth, within a tolerance.",
        "",
        "| ID | Area | Requirement | Feature | Kind |",
        "|---|---|---|---|---|",
    ]
    for r in REQUIREMENTS:
        lines.append(f"| {r.id} | {r.area} | {r.title} | {r.feature} | {r.kind} |")
    for r in REQUIREMENTS:
        lines += ["", f"## {r.id}: {r.title}", "", f"**Requirement.** {r.statement}", "",
                  f"**Feature.** {r.feature}", "", f"**Method.** {r.method}", "",
                  "**Acceptance criteria.**", ""]
        lines += [f"- {c}" for c in r.criteria_text(limits)]
        extra = []
        if r.scenes:
            extra.append("scenes: " + ", ".join(f"`{s}`" for s in r.scenes))
        if r.needs:
            extra.append("needs: " + ", ".join(r.needs))
        if extra:
            lines += ["", "*" + "; ".join(extra) + "*"]
    return "\n".join(lines) + "\n"
