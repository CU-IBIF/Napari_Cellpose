"""A methods paragraph written from the experiment record (RQ-REC-07).

Each finished step that made a result is described in a sentence with its settings;
trial runs whose results were removed, failed and cancelled runs, renames and previews are
left out. The text ends with the software versions and the references of the methods used.
It is a draft to edit, not a finished methods section.
"""
from __future__ import annotations

from .._cellpose import CELLPOSE3_MODELS

REFERENCES = {
    "cellpose": "Stringer C, Wang T, Michaelos M, Pachitariu M. Cellpose: a generalist algorithm for cellular "
                "segmentation. Nat Methods 18:100-106 (2021).",
    "cellpose3": "Stringer C, Pachitariu M. Cellpose3: one-click image restoration for improved cellular "
                 "segmentation. Nat Methods 22:592-599 (2025).",
    "cellpose4": "Pachitariu M, Rariden M, Stringer C. Cellpose-SAM: superhuman generalization for cellular "
                 "segmentation. bioRxiv (2025).",
    "stardist": "Schmidt U, Weigert M, Broaddus C, Myers G. Cell detection with star-convex polygons. "
                "MICCAI (2018); Weigert M, Schmidt U, Haase R, Sugawara K, Myers G. Star-convex polyhedra for 3D "
                "object detection and segmentation in microscopy. WACV (2020).",
    "instanseg": "Goldsborough T, et al. A novel channel invariant architecture for the segmentation of cells and "
                 "nuclei in multiplexed images using InstanSeg. bioRxiv 2024.09.04.611150 (2024).",
    "sam2": "Ravi N, et al. SAM 2: Segment Anything in images and videos. arXiv:2408.00714 (2024).",
    "microsam2": "Archit A, et al. Segment Anything for Microscopy 2. bioRxiv 2026.11.12.766082 (2026).",
    "hcat": "Buswinka CJ, Osgood RT, Simikyan RG, Rosenberg DB, Indzhykulian AA. The hair cell analysis toolbox is a "
            "precise and fully automated pipeline for whole cochlea hair cell quantification. PLoS Biol "
            "21:e3002041 (2023).",
    "otsu": "Otsu N. A threshold selection method from gray-level histograms. IEEE Trans Syst Man Cybern "
            "9:62-66 (1979).",
    "watershed": "Vincent L, Soille P. Watersheds in digital spaces: an efficient algorithm based on immersion "
                 "simulations. IEEE Trans Pattern Anal Mach Intell 13:583-598 (1991).",
    "cellprofiler": "Stirling DR, Swain-Bowden MJ, Lucas AM, Carpenter AE, Cimini BA, Goodman A. CellProfiler 4: "
                    "improvements in speed, utility and usability. BMC Bioinformatics 22:433 (2021).",
    "poisson_em": "Shepp LA, Vardi Y. Maximum likelihood reconstruction for emission tomography. "
                  "IEEE Trans Med Imaging 1:113-122 (1982).",
    "rlsu": "Kumar A, McNally KE, Zhang Y, et al. Multispectral live-cell imaging with uncompromised "
            "spatiotemporal resolution. Nat Photonics 19:1146-1156 (2025).",
    "basic": "Peng T, Thorn K, Schroeder T, Wang L, Theis FJ, Marr C, Navab N. A BaSiC tool for background and "
             "shading correction of optical microscopy images. Nat Commun 8:14836 (2017).",
    "noise2void": "Krull A, Buchholz TO, Jug F. Noise2Void - learning denoising from single noisy images. "
                  "Proc IEEE/CVF CVPR 2129-2137 (2019).",
    "napari": "napari contributors. napari: a multi-dimensional image viewer for Python. "
              "doi:10.5281/zenodo.3555620.",
}

SKIP = {"session.started", "layer.renamed", "layer.removed", "layer.added", "workspace.saved", "workspace.opened",
        "region.added", "measure.combined"}


def _fmt(value, unit=""):
    if value is None:
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        value = f"{value:g}"
    return f"{value} {unit}".strip()


def _name(item, ctx):
    """A layer's name as it is now (it may have been renamed since)."""
    if isinstance(item, dict):
        return ctx.get("names", {}).get(item.get("id"), item.get("name"))
    return str(item)


def _names(entry, ctx=None):
    names = []
    for value in (entry.get("inputs") or {}).values():
        for item in value if isinstance(value, list) else [value]:
            names.append(_name(item, ctx or {}))
    return ", ".join(f"*{n}*" for n in names if n)


def _made(entry, ctx=None):
    ctx = ctx or {}
    removed = ctx.get("removed", set())
    return ", ".join(f"*{_name(o, ctx)}*" for o in entry.get("outputs") or []
                     if o.get("name") and o.get("id") not in removed)


def _context(entries):
    """Layers' latest names (by id) and the ids of layers removed again."""
    names, removed = {}, set()
    for e in entries:
        layer = (e.get("inputs") or {}).get("layer") or {}
        if e["step"] == "layer.renamed":
            names[layer.get("id")] = (e.get("settings") or {}).get("to")
        elif e["step"] == "layer.removed":
            removed.add(layer.get("id"))
    return {"names": names, "removed": removed}


def _cellpose_name(model, refs):
    """'Cellpose 3' for its built-in models, which the built-in copy runs next to Cellpose 4 (the
    software versions then list Cellpose 4), else 'Cellpose'; adds the references to cite."""
    model = str(model or "")
    refs.add("cellpose")
    if model.startswith("cpsam"):
        refs.add("cellpose4")
    if model == "cyto3":
        refs.add("cellpose3")
    return "Cellpose 3" if model in CELLPOSE3_MODELS else "Cellpose"


def _finder_name(settings, model, refs):
    """What found the objects of a Secondary objects step: StarDist, or Cellpose (3)."""
    if settings.get("finder") == "stardist":
        refs.add("stardist")
        return "StarDist"
    return _cellpose_name(model, refs)


def _sentence(entry, refs, ctx=None):
    step, s = entry["step"], entry.get("settings") or {}
    made = _made(entry, ctx)
    src = _names(entry, ctx)
    if step == "file.opened":
        what = ", ".join(f"*{n}*" for n in [_name(o, ctx or {}) for o in entry.get("outputs") or []] if n)
        return f"{what or 'Images'} were read from {s.get('file') or 'the microscope file'}."
    if step == "processing":
        if any(x.get("key") == "cp3_restoration" for x in s.get("steps", [])):
            refs.add("cellpose3")
        if any(x.get("key") == "illumination" for x in s.get("steps", [])):
            refs.add("basic")
        for x in s.get("steps", []):
            if x.get("key") == "unmixing" and str((x.get("params") or {}).get("method", "Poisson")).startswith("Poisson"):
                refs.update({"poisson_em", "rlsu"})
        if any(x.get("key") == "n2v_denoising" for x in s.get("steps", [])):
            refs.add("noise2void")
        steps = ", then ".join(x.get("title") or x.get("key", "?") for x in s.get("steps", []))
        return f"{src or 'The images'} were processed ({steps or 'pipeline'}), giving {made}."
    if step == "channels.summed":
        kind = "32-bit" if s.get("dtype") == "float32" else "64-bit" if s.get("dtype") == "float64" else ""
        return (f"{made or 'A summed image'} was made by adding the channels {src} pixel by pixel"
                f"{f' (in {kind} floating point, so no sum overflowed)' if kind else ''}.")
    if step == "segment.cellpose":
        name = _cellpose_name(s.get("model"), refs)
        mode = "in 3D" if s.get("do_3D") else ("in 2D per plane, stitched (threshold "
                                               f"{_fmt(s.get('stitch_threshold'))})" if s.get("stitch_threshold")
                                               else "in 2D")
        diam = "an automatic diameter" if not s.get("diameter") else f"a diameter of {_fmt(s['diameter'])} px"
        return (f"{made or 'Objects'} were segmented in {src} with {name} (model {s.get('model') or 'default'}) "
                f"{mode}, with {diam}, flow threshold {_fmt(s.get('flow_threshold'))}, cell probability "
                f"threshold {_fmt(s.get('cellprob_threshold'))} and a minimum size of {_fmt(s.get('min_size'))} px.")
    if step == "segment.stardist":
        refs.add("stardist")
        return (f"{made or 'Objects'} were segmented in {src} with StarDist (model {s.get('model')}, "
                f"{'per plane, stitched' if s.get('mode') == 'planes' else 'in 3D'}, probability threshold "
                f"{_fmt(s.get('prob_thresh')) if s.get('prob_thresh') else 'the model default'}).")
    if step == "segment.instanseg":
        refs.add("instanseg")
        what = {"both": "Whole cells and their nuclei", "cells": "Whole cells", "nuclei": "Nuclei"}.get(
            s.get("find"), "Objects")
        if s.get("model") == "single_channel_nuclei":
            what = "Nuclei"
        nuclear = (entry.get("inputs") or {}).get("nuclei")
        alone = f", the nuclei in {f'*{_name(nuclear, ctx or {})}*'} alone" if nuclear else ""
        px = f"{_fmt(s['pixel_size'], 'µm')}" if s.get("pixel_size") else "the image's"
        given = "".join(f", {label} threshold {_fmt(s[k])}" for k, label in (
            ("seed_threshold", "detection"), ("mask_threshold", "outline")) if s.get(k) is not None)
        channels = ", ".join(f"*{_name(c, ctx or {})}*" for c in (entry.get("inputs") or {}).get("channels") or [])
        return (f"{what}{f' ({made})' if made else ''} were segmented in {channels or 'the image'} with InstanSeg "
                f"(model {s.get('model')}{alone}), in 2D (Z stacks per plane, stitched at an overlap of "
                f"{_fmt(s.get('stitch_threshold'))}), at a pixel size of {px}{given}, with objects under "
                f"{_fmt(s.get('min_size'))} px removed.")
    if step == "segment.detect":
        from .._detect import MODELS

        model = MODELS.get(s.get("model"))
        refs.add("hcat")
        inputs = entry.get("inputs") or {}
        channels = ", ".join(f"*{_name(c, ctx or {})}*" for c in inputs.get("channels") or [])
        how = {"ellipse": "each drawn as the ellipse in its box, which is not its outline",
               "outline": "each outlined as what is bright in its box (an Otsu threshold and a watershed)",
               "existing": f"and the objects of *{_name(inputs.get('objects'), ctx or {})}* were given the class of the "
                           "detection they overlap most"}.get(s.get("make"), "")
        px = f"{_fmt(s['pixel_size'], 'µm')}" if s.get("pixel_size") else "the image's"
        return (f"{model.about.split(' (')[0] if model else 'Objects'}{f' ({made})' if made else ''} were detected and "
                f"classified in {channels or 'the image'} with {model.title if model else s.get('model')}, a "
                f"Faster R-CNN, in 2D (the maximum projection of a Z stack), at a pixel size of {px}, with a "
                f"confidence of at least {_fmt(s.get('confidence'))} and an allowed overlap of "
                f"{_fmt(s.get('overlap'))}, {how}.")
    if step == "segment.classic":
        refs.update({"watershed"} | ({"otsu"} if s.get("threshold") == "otsu" else set()))
        split = {"distance": "a watershed of the distance transform", "intensity": "an intensity watershed",
                 "none": "connected components"}.get(s.get("split"), s.get("split"))
        return (f"{made or 'Objects'} were segmented in {src} by a {s.get('threshold')} threshold "
                f"(× {_fmt(s.get('factor'))}) after Gaussian smoothing (σ {_fmt(s.get('smooth'))} px), with "
                f"touching objects split by {split} and objects under {_fmt(s.get('min_size'))} px removed.")
    if step == "secondary.expand":
        return f"{made} were made by expanding {src} by {_fmt(s.get('distance'), 'µm')} without overlap."
    if step == "secondary.ring":
        return (f"{made} were made as a band {_fmt(s.get('width'), 'µm')} wide, {_fmt(s.get('gap'), 'µm')} "
                f"from the edge of {src}.")
    if step == "secondary.rim":
        return f"{made} were made as the {_fmt(s.get('width'), 'µm')} band inside the edge of {src}."
    if step == "secondary.cells":
        refs.update({"watershed", "cellprofiler"})
        limit = f", up to {_fmt(s['max_distance'], 'µm')} from the seed" if s.get("max_distance") else ""
        return (f"Whole cells ({made}) were grown from {src} by a seeded watershed ({s.get('kind')} stain, "
                f"{s.get('threshold')} foreground{limit}).")
    if step == "secondary.cells_deep":
        model = (s.get("engine") or {}).get("model")
        name = _finder_name(s, model, refs)
        return (f"Whole cells ({made}) were segmented by {name}{f' (model {model})' if model else ''} and each "
                f"was given the number of the seed in {src} that it covers most.")
    if step in ("secondary.structures", "secondary.structures_deep"):
        if step.endswith("deep"):
            model = (s.get("engine") or {}).get("model")
            how = f"by {_finder_name(s, model, refs)}{f' (model {model})' if model else ''}"
        else:
            how = f"by a {s.get('threshold')} threshold of the {s.get('structure')} response, split by {s.get('split')}"
        return f"Structures inside each object of {src} were found {how}, giving {made}."
    if step == "secondary.logic":
        op = {"and": "AND", "or": "OR", "not": "NOT", "xor": "XOR"}.get(s.get("operator"), s.get("operator"))
        whole = " keeping or dropping whole objects" if s.get("level") == "objects" else ""
        return f"{made} were made as {src.replace(', ', f' {op} ', 1)}{whole}."
    if step == "measure":
        return f"Size, position and intensity statistics of {src.split(', ')[0]} were measured ({s.get('units')})."
    if step == "segment.clicks":
        refs.update({"sam2", "microsam2"})
        n = int(s.get("objects") or 0)
        image, into = (_name((entry.get("inputs") or {}).get(k), ctx or {}) for k in ("image", "labels"))
        if not n:
            return ""
        return (f"{n} object{'' if n == 1 else 's'} {'was' if n == 1 else 'were'} outlined in *{image}* by clicking on "
                f"{'it' if n == 1 else 'them'}, with Segment Anything 2 and the micro-sam 2 model {s.get('model')}"
                f"{f' ({made})' if made else f', and added to *{into}*' if into else ''}.")
    if step == "labels.edited":
        n = s.get("strokes")
        return f"{src} were corrected by hand ({n} edit{'' if n == 1 else 's'})." if n else \
            f"{src} were corrected by hand."
    if step == "extract":
        what = s.get("what") or "current time point / position"
        at = f" ({s['at']})" if s.get("at") and s.get("at") != "copy" else ""
        return f"The {what}{at} of {src} was taken as {made}."
    if step == "filaments":
        return f"Filaments were traced in {src}, giving {made}."
    if step.startswith("cytometry."):
        if (s.get("settings") or {}).get("measured"):
            return ""  # said with the detection
        title = entry.get("title", step)
        return f"{title}: {s.get('name') or s.get('source') or ''}".rstrip(": ") + "."
    return f"{entry.get('title', step)}{(' on ' + src) if src else ''}{(', giving ' + made) if made else ''}."


def used(entries):
    """The finished entries that belong in a methods text: those whose results were not all
    removed again (trial runs), minus bookkeeping events."""
    removed = _context(entries)["removed"]
    out = []
    for e in entries:
        if e.get("status") != "finished" or e["step"] in SKIP:
            continue
        outputs = [o for o in e.get("outputs") or [] if o.get("id")]
        if outputs and all(o["id"] in removed for o in outputs):
            continue
        out.append(e)
    return out


def methods_text(entries, references=True):
    """A methods paragraph (Markdown) for the record's `entries`."""
    entries = list(entries)
    refs = {"napari"}
    ctx = _context(entries)
    sentences = [s for s in (_sentence(e, refs, ctx) for e in used(entries)) if s]
    env = next((e.get("settings", {}) for e in reversed(entries) if e["step"] == "session.started"), {})
    pkgs = env.get("packages") or {}
    soft = ", ".join(f"{n} {pkgs[n]}" for n in ("ibif-napari", "napari", "cellpose", "stardist", "instanseg-torch", "sam2",
                                                 "scikit-image", "scipy", "numpy") if n in pkgs)
    text = "Images were analysed in IBIF napari"
    text += f" ({soft}; Python {env['python']})." if soft and env.get("python") else "."
    if sentences:
        text += " " + " ".join(sentences)
    if references:
        text += "\n\n**References**\n\n" + "\n".join(f"- {REFERENCES[r]}" for r in sorted(refs))
    return text + "\n"
