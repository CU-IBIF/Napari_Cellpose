"""One check per requirement (see requirements.py).

Every check runs the plugin's own code (the functions its panels call) on the synthetic
scenes and compares the results with the truth or with an independent calculation.
A check returns a `Result`: PASS / FAIL per acceptance criterion, the numbers behind
them, tables and figures, and a short plain-language account of the evidence.
"""
from __future__ import annotations

import io
import os
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import metrics, synth
from .requirements import BY_ID, LIMITS, REQUIREMENTS

PASS, FAIL, NOT_RUN, ERROR = "PASS", "FAIL", "NOT RUN", "ERROR"
CHECKS = {}


def check(req_id):
    def register(func):
        CHECKS[req_id] = func
        return func
    return register


# ---- results ---------------------------------------------------------------------------------


class Result:
    def __init__(self, req):
        self.req = req
        self.status = None
        self.criteria = []  # {name, measured, op, limit, passed, text}
        self.evidence = []  # sentences
        self.metrics = {}
        self.tables = {}  # name -> DataFrame
        self.figures = []  # (caption, png bytes)
        self.notes = []
        self.seconds = 0.0

    def check(self, name, measured, op, limit, fmt="{:.3g}"):
        measured_v = bool(measured) if op == "is" else float(measured)
        if op == ">=":
            passed = measured_v >= limit - 1e-12
        elif op == "<=":
            passed = measured_v <= limit + 1e-12
        elif op == "==":
            passed = measured_v == limit
        elif op == "is":
            passed = measured_v is bool(limit)
        else:
            raise ValueError(op)
        shown = ("yes" if measured_v else "no") if op == "is" else fmt.format(measured_v)
        want = ("yes" if limit else "no") if op == "is" else f"{op} {fmt.format(limit)}"
        self.criteria.append(dict(name=name, measured=measured_v, shown=shown, op=op,
                                  limit=limit if op != "is" else bool(limit), want=want,
                                  passed=bool(passed)))
        return passed

    def not_run(self, why):
        self.status = NOT_RUN
        self.notes.append(why)

    def finish(self):
        if self.status is None:
            self.status = PASS if self.criteria and all(c["passed"] for c in self.criteria) else FAIL
        return self

    def to_json(self):
        return {"id": self.req.id, "status": self.status, "criteria": self.criteria,
                "evidence": self.evidence, "metrics": _plain(self.metrics), "notes": self.notes,
                "seconds": round(self.seconds, 2), "tables": list(self.tables),
                "figures": [c for c, _ in self.figures]}


def _plain(obj):
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


# ---- context ---------------------------------------------------------------------------------


class Context:
    """What the checks share: the truth scenes, the back-end and its cached results."""

    def __init__(self, truth_dir, out_dir, backend, limits=None, log=print):
        self.truth_dir = Path(truth_dir)
        self.out = Path(out_dir)
        self.backend = backend
        self.limits = {**LIMITS, **(limits or {})}
        self.log = log
        self._scenes = {}
        self._pred = {}
        self.timings = {}
        self.backend_ok, self.backend_why = backend.available()

    def scene(self, name):
        if name not in self._scenes:
            folder = self.truth_dir / name
            if not (folder / "scene.json").exists():
                raise FileNotFoundError(f"scene {name!r} not found in {self.truth_dir} (run 'generate' first)")
            self._scenes[name] = synth.load(folder)
        return self._scenes[name]

    def predict(self, name, kind="nuclei", do_3D=True):
        """The back-end's segmentation of a scene (cached, and saved as a TIFF)."""
        key = (name, kind, do_3D)
        if key not in self._pred:
            sc = self.scene(name)
            if kind == "nuclei":
                image, nuc, truth = sc.acquired["nuclei"], None, sc.nuclei
            else:
                image, nuc, truth = sc.acquired["cytoplasm"], sc.acquired["nuclei"], sc.cells
            self.log(f"  segmenting {name} ({kind}{'' if do_3D or sc.spec.ndim == 2 else ', per plane + stitch'}) "
                     f"with {self.backend.name}…")
            t0 = time.perf_counter()
            pred = np.asarray(self.backend.segment(image, nuclei=nuc, spacing=sc.spec.spacing,
                                                   do_3D=do_3D, truth=truth, kind=kind))
            seconds = time.perf_counter() - t0
            import tifffile

            folder = self.out / "predictions"
            folder.mkdir(parents=True, exist_ok=True)
            suffix = "" if do_3D or sc.spec.ndim == 2 else "_stitched"
            tifffile.imwrite(folder / f"{name}_{kind}{suffix}.tif", pred.astype(np.uint32))
            self.timings[f"{name} {kind}{suffix}"] = seconds
            self._pred[key] = (pred, seconds)
        return self._pred[key]


def run_checks(ctx, only=None):
    results = []
    for req in REQUIREMENTS:
        if only and req.id not in only:
            continue
        res = Result(req)
        ctx.log(f"{req.id} {req.title}")
        t0 = time.perf_counter()
        try:
            missing = _missing(ctx, req)
            if missing:
                res.not_run(missing)
            else:
                CHECKS[req.id](ctx, res)
        except Exception as e:  # a crash is a failed check, with the traceback kept
            res.status = ERROR
            res.notes.append(f"{type(e).__name__}: {e}")
            res.notes.append(traceback.format_exc())
        res.seconds = time.perf_counter() - t0
        res.finish()
        ctx.log(f"  -> {res.status} ({res.seconds:.0f} s)")
        if res.status in (FAIL, ERROR) or only:  # why, also where only the log can be read
            for line in explain(res):
                ctx.log(f"     {line}")
        results.append(res)
    return results


def explain(res):
    """The lines that explain a result: criteria not met, evidence, notes and tables."""
    lines = [f"{c['name']}: {c['shown']}, wanted {c['want']}" for c in res.criteria if not c["passed"]]
    lines += res.evidence
    for text in res.notes:
        lines += str(text).splitlines()
    for name, table in res.tables.items():
        if hasattr(table, "to_string") and len(table) <= 200:
            lines += [f"{name}:"] + table.to_string(index=False).splitlines()
    return lines


def _missing(ctx, req):
    from importlib.util import find_spec

    for need in req.needs:
        if need == "segmentation" and not ctx.backend_ok:
            return f"segmentation back-end '{ctx.backend.name}' not available: {ctx.backend_why}"
        if need == "cellpose":
            from .backends import CellposeBackend

            ok, why = CellposeBackend().available()
            if not ok:
                return f"Cellpose not available: {why}"
        if need == "cellpose3_copy":
            from .. import _cellpose

            if not _cellpose.cellpose3_copy_available():
                return "the built-in Cellpose 3 needs Cellpose 4, PyTorch and numba"
            try:
                for name in ("cyto3", "nuclei"):  # downloads the weights if needed
                    for _ in _cellpose.ensure_weights(name):
                        pass
            except Exception as e:  # e.g. no internet access to download them
                return f"Cellpose 3's models could not be downloaded ({e})"
        if need == "cellpose3_reference":
            from . import cellpose3_reference

            ok, why = cellpose3_reference.available()
            if not ok:
                return why
        if need == "stardist":
            from .. import _stardist

            ok, why = _stardist.available()
            if ok:
                try:
                    _stardist.get_model(_stardist.DEFAULT_MODEL)  # downloads the weights if needed
                except Exception as e:  # e.g. no internet access to download them
                    ok, why = False, f"the StarDist model could not be loaded ({e})"
            if not ok:
                return why
        if need == "instanseg":
            from .. import _instanseg

            ok, why = _instanseg.available()
            if ok and _instanseg.download(report=ctx.log):
                ok, why = False, "InstanSeg's models could not be downloaded"
            if not ok:
                return why
        if need == "clicks":
            from .. import _clicks

            ok, why = _clicks.available()
            if ok and _clicks.download(report=lambda _line: None):
                ok, why = False, "Click to segment's model could not be downloaded"
            if not ok:
                return why
        if need == "hair_cells":
            from .. import _detect
            from . import hair_cells

            ok, why = _detect.available()
            if ok and _detect.download(["hair_cells"], report=lambda _line: None):
                ok, why = False, "the hair cell model's weights could not be downloaded"
            if ok:
                try:
                    hair_cells.fetch(report=ctx.log)
                except Exception as e:
                    ok, why = False, f"the published hair cell images could not be downloaded ({e})"
            if not ok:
                return why
        if need == "napari" and find_spec("napari") is None:
            return "napari is not installed"
        if need == "czi" and (find_spec("pylibCZIrw") is None or find_spec("bioio_czi") is None):
            return "writing/reading CZI needs pylibCZIrw and bioio-czi"
        if need == "lif" and find_spec("bioio_lif") is None:
            return "reading LIF needs bioio-lif"
        if need == "torch" and find_spec("torch") is None:
            return "PyTorch is not installed (deep-learning restoration)"
        if need == "rln_models":
            from .._restoration import bundled, models

            have = {m.name for m in models.available().values() if m.bundled}
            if not have & set(bundled.SPECS):
                return "no bundled restoration model is installed"
    return None


# ---- figures -----------------------------------------------------------------------------------


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return buf.getvalue()


def _plt():
    import matplotlib

    matplotlib.use("Agg", force=False)
    import matplotlib.pyplot as plt

    return plt


def _plane(arr, truth):
    """The Z plane with the most truth objects (2D arrays unchanged)."""
    if arr.ndim == 2:
        return arr
    z = int(np.argmax([len(np.unique(p)) for p in truth]))
    return arr[z]


def seg_figure(image, truth, pred, title):
    from skimage.segmentation import find_boundaries

    plt = _plt()
    img, t, p = _plane(image, truth), _plane(truth, truth), _plane(pred, truth)
    lo, hi = np.percentile(img, (1, 99.7))
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.7))
    for ax in axes:
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi)
        ax.set_axis_off()
    axes[0].set_title("image")
    rgba = np.zeros(img.shape + (4,))
    rgba[find_boundaries(t)] = (0.1, 0.9, 0.2, 1)
    axes[1].imshow(rgba)
    axes[1].set_title("truth (green)")
    rgba = np.zeros(img.shape + (4,))
    rgba[find_boundaries(t)] = (0.1, 0.9, 0.2, 0.8)
    rgba[find_boundaries(p)] = (1.0, 0.1, 0.9, 1)
    axes[2].imshow(rgba)
    axes[2].set_title("result (magenta) on truth")
    fig.suptitle(title + (" — middle plane" if image.ndim == 3 else ""), fontsize=10)
    return _png(fig)


def curve_figure(m, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(m["thresholds"], m["f1"], "o-", label="F1")
    ax.plot(m["thresholds"], m["ap"], "s-", label="AP")
    ax.axvline(0.5, color="0.7", lw=0.8)
    ax.set_xlabel("IoU threshold")
    ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.3)
    return _png(fig)


def scatter_figure(expected, measured, xlabel, ylabel, title):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.scatter(expected, measured, s=14)
    lo = float(min(np.min(expected), np.min(measured)))
    hi = float(max(np.max(expected), np.max(measured)))
    ax.plot([lo, hi], [lo, hi], color="0.5", lw=0.8)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    return _png(fig)


# ---- helpers --------------------------------------------------------------------------------------


def _renumber(labels, seed=0):
    ids = np.unique(labels)
    ids = ids[ids != 0]
    lut = np.zeros(int(labels.max()) + 1, np.int64)
    lut[ids] = np.random.default_rng(seed).permutation(len(ids)) + 1
    return lut[labels]


def _matching_table(m):
    return pd.DataFrame({k: m[k] for k in ("thresholds", "tp", "fp", "fn", "precision", "recall", "f1", "ap")})


def _seg_account(res, m, what, backend):
    tp, fp, fn = m["tp"][0], m["fp"][0], m["fn"][0]
    res.evidence.append(
        f"{backend} found {tp} of the {m['n_true']} true {what} (recall {m['recall@0.5']:.2f}) "
        f"with {fp} extra object(s) (precision {m['precision@0.5']:.2f}); F1 {m['f1@0.5']:.3f}, "
        f"AP {m['ap@0.5']:.3f} at IoU 0.5, mAP(0.5:0.95) {m['map']:.3f}.")
    res.evidence.append(
        f"The matched {what} overlap the truth with a mean IoU of {m['mean_iou']:.3f} "
        f"(Dice {m['mean_dice']:.3f}); {m['splits']} split and {m['merges']} merged; "
        f"{fn} missed.")


def _stub(data, spacing, origin=None, kind="image"):
    """What the panel's region functions read from a napari layer."""
    n = len(spacing)
    return SimpleNamespace(data=data, scale=np.asarray(spacing, float),
                           translate=np.asarray(origin if origin is not None else (0.0,) * n, float),
                           _type_string=kind)


def _distances(labels, spacing):
    """Distance (µm) of every pixel to each object: {label: array}."""
    out = {}
    for i in np.unique(labels):
        if i == 0:
            continue
        out[int(i)] = ndi.distance_transform_edt(labels != i, sampling=spacing)
    return out


def _nearest(dist):
    ids = np.array(list(dist))
    stack = np.stack([dist[i] for i in ids])
    order = np.argsort(stack, axis=0)
    best = np.take_along_axis(stack, order[:1], 0)[0]
    second = np.take_along_axis(stack, order[1:2], 0)[0] if len(ids) > 1 else np.full(best.shape, np.inf)
    return ids[order[0]], best, np.abs(second - best) < 1e-6


# ==================================================================================================
# Checks
# ==================================================================================================


@check("VV-H-01")
def _harness(ctx, res):
    sc = ctx.scene("nuclei_2d")
    t = sc.nuclei.astype(np.int64)
    perfect = metrics.match(t, _renumber(t))
    res.check("perfect: F1", perfect["f1@0.5"], "==", 1.0)
    res.check("perfect: AP over 0.5-0.95 (mAP)", perfect["map"], "==", 1.0)
    res.check("perfect: mean IoU", perfect["mean_iou"], "==", 1.0)
    res.check("perfect: splits + merges", perfect["splits"] + perfect["merges"], "==", 0, "{:.0f}")

    ids = np.unique(t)[1:]
    sizes = {i: int((t == i).sum()) for i in ids}
    by_size = sorted(ids, key=lambda i: sizes[i])
    gone, small, big, split = by_size[0], by_size[1], by_size[-1], by_size[-2]
    pred = _renumber(t, seed=1)
    lut = {int(i): int(pred[t == i][0]) for i in ids}
    pred[t == gone] = 0  # missed
    pred[t == small] = lut[int(big)]  # merged into the biggest (it keeps IoU >= 0.5)
    ys = np.nonzero(t == split)
    cut = np.percentile(ys[1], 30)  # split 30 / 70 along X
    part = (t == split) & (np.arange(t.shape[1])[None, :] < cut)
    pred[part] = pred.max() + 1
    dist = ndi.distance_transform_edt(t == 0)
    cy, cx = np.unravel_index(np.argmax(dist), t.shape)
    yy, xx = np.ogrid[: t.shape[0], : t.shape[1]]
    pred[(yy - cy) ** 2 + (xx - cx) ** 2 <= 16] = pred.max() + 1  # a false object in the background
    m = metrics.match(t, pred)
    n = len(ids)
    expect = {"recall@0.5": (n - 2) / n, "precision@0.5": (n - 2) / n, "ap@0.5": (n - 2) / (n + 2)}
    for key, value in expect.items():
        res.check(f"defects: {key} (expected {value:.4f})", abs(m[key] - value), "<=", 1e-12, "{:.1e}")
    res.check("defects: splits", m["splits"], "==", 1, "{:.0f}")
    res.check("defects: merges", m["merges"], "==", 1, "{:.0f}")
    res.metrics = {"perfect": metrics.summary(perfect), "defects": metrics.summary(m)}
    res.evidence.append(
        f"A renumbered copy of the {n} true nuclei scores F1 = mAP = mean IoU = 1. With one nucleus "
        f"removed, two merged, one split 30/70 and one false object added, the metrics give "
        f"recall = precision = {(n - 2) / n:.4f} and AP = {(n - 2) / (n + 2):.4f} exactly as defined, "
        f"and count 1 split and 1 merge: the suite measures what it claims to measure.")


@check("VV-SEG-01")
def _seg2d(ctx, res):
    _segmentation(ctx, res, "nuclei_2d", "nuclei", True,
                  [("F1 at IoU 0.5", "f1@0.5", ">=", "seg2d_f1"),
                   ("mean IoU of matched nuclei", "mean_iou", ">=", "seg2d_iou"),
                   ("|count error|", "abs_count", "<=", "seg2d_count")])


@check("VV-SEG-02")
def _seg3d(ctx, res):
    _segmentation(ctx, res, "nuclei_3d", "nuclei", True,
                  [("F1 at IoU 0.5", "f1@0.5", ">=", "seg3d_f1"),
                   ("mean IoU of matched nuclei", "mean_iou", ">=", "seg3d_iou")])


@check("VV-SEG-03")
def _stitch(ctx, res):
    _segmentation(ctx, res, "nuclei_3d", "nuclei", False,
                  [("F1 at IoU 0.5", "f1@0.5", ">=", "stitch_f1")])


@check("VV-SEG-04")
def _cells(ctx, res):
    _segmentation(ctx, res, "cells_2d", "cells", True,
                  [("F1 at IoU 0.5", "f1@0.5", ">=", "cells_f1"),
                   ("mean IoU of matched cells", "mean_iou", ">=", "cells_iou")])


def _segmentation(ctx, res, name, kind, do_3D, criteria):
    sc = ctx.scene(name)
    pred, seconds = ctx.predict(name, kind, do_3D)
    truth = sc.nuclei if kind == "nuclei" else sc.cells
    m = metrics.match(truth, pred)
    m["abs_count"] = abs(m["count_error"])
    for label, key, op, limit in criteria:
        res.check(label, m[key], op, ctx.limits[limit])
    res.metrics = {**metrics.summary(m), "seconds": seconds}
    res.tables["matching"] = _matching_table(m)
    _seg_account(res, m, kind, ctx.backend.name)
    res.evidence.append(f"Segmentation took {seconds:.1f} s.")
    image = sc.acquired["cytoplasm" if kind == "cells" else "nuclei"]
    res.figures.append((f"{name}: truth and result outlines", seg_figure(image, truth, pred, name)))
    res.figures.append((f"{name}: F1 and AP against the IoU threshold", curve_figure(m, name)))


@check("VV-SEG-05")
def _snr(ctx, res):
    rows = []
    for snr, limit in ((20, "snr_high_f1"), (8, "snr_high_f1"), (4, "snr_low_f1"), (2, None)):
        name = f"snr_{snr}"
        sc = ctx.scene(name)
        pred, seconds = ctx.predict(name)
        m = metrics.match(sc.nuclei, pred)
        rows.append({"SNR": snr, **metrics.summary(m), "seconds": seconds})
        if limit:
            res.check(f"F1 at IoU 0.5, SNR {snr}", m["f1@0.5"], ">=", ctx.limits[limit])
    table = pd.DataFrame(rows)
    res.tables["snr"] = table
    res.metrics = {f"snr_{r['SNR']}": {k: r[k] for k in ("f1@0.5", "mean_iou")} for r in rows}
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4.6, 3.2))
    ax.plot(table["SNR"], table["f1@0.5"], "o-", label="F1 at IoU 0.5")
    ax.plot(table["SNR"], table["mean_iou"], "s-", label="mean matched IoU")
    ax.set_xscale("log")
    ax.set_xticks(table["SNR"], [str(s) for s in table["SNR"]])
    ax.set_xlabel("signal-to-noise ratio")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    res.figures.append(("Segmentation quality against noise", _png(fig)))
    sc = ctx.scene("snr_4")
    res.figures.append(("SNR 4: truth and result outlines",
                        seg_figure(sc.acquired["nuclei"], sc.nuclei, ctx.predict("snr_4")[0], "snr_4")))
    res.evidence.append(
        "F1 at IoU 0.5 by SNR: " + ", ".join(f"SNR {r['SNR']}: {r['f1@0.5']:.3f}" for r in rows) + ".")


@check("VV-SEG-07")
def _classic_steps(ctx, res):
    from skimage.filters import threshold_otsu

    from .. import _classic

    rows, worst = [], {"thr": 0.0, "cc": True, "cover": True, "within": True, "numbers": True, "manual": True}
    for name in ("nuclei_2d", "nuclei_3d"):
        sc = ctx.scene(name)
        image = np.asarray(sc.acquired["nuclei"], float)
        sp = np.asarray(sc.spec.spacing, float)
        rel = sp / sp[-1]
        s = _classic.Settings()
        # Independent: the same normalisation, smoothing and Otsu, with numpy / scipy.
        lo, hi = np.percentile(image, (0.1, 99.9))
        work = np.clip((image - lo) / (hi - lo), 0, 1)
        work = ndi.gaussian_filter(work.astype(np.float32), sigma=list(s.smooth / rel))
        expected = float(threshold_otsu(work)) * (hi - lo) + lo
        fg, info, _ = _classic.foreground(image, s, rel)
        thr_err = abs(info["threshold"] - expected) / abs(expected)
        worst["thr"] = max(worst["thr"], thr_err)
        # Connected components of the same foreground.
        cc, _ = _classic.segment(image, sp, split="none")
        ref, _ = ndi.label(fg, structure=ndi.generate_binary_structure(fg.ndim, 1))
        sizes = np.bincount(ref.ravel())
        ref = np.where(sizes[ref] >= s.min_size, ref, 0)
        same_cc = _same_partition(cc, ref)
        worst["cc"] &= same_cc
        # The watershed: within the foreground, each object inside one component.
        ws, _ = _classic.segment(image, sp)
        kept = np.zeros(fg.shape, bool)
        cover = bool(np.all(ws[~fg] == 0))
        # Pixels lost only from pieces the minimum size removed.
        lost = fg & (ws == 0)
        if lost.any():
            pieces, _ = ndi.label(lost)
            cover &= bool(np.all(np.bincount(pieces.ravel())[1:] < s.min_size))
        kept |= ws > 0
        pairs = np.unique(np.stack([ws[kept], ref[kept]]), axis=1)
        within = len(np.unique(pairs[0])) == pairs.shape[1]
        n = int(ws.max())
        numbers = set(np.unique(ws)) == set(range(n + 1)) and \
            (np.bincount(ws.ravel())[1:] >= s.min_size).all()
        worst["cover"] &= cover
        worst["within"] &= within
        worst["numbers"] &= numbers
        # Manual threshold, nothing else: exactly image > value.
        value = float(np.percentile(image, 97))
        man, _ = _classic.segment(image, sp, threshold="manual", value=value, smooth=0, fill_holes=False,
                                  min_size=0, split="none")
        ref_man, _ = ndi.label(image > value, structure=ndi.generate_binary_structure(image.ndim, 1))
        same_man = _same_partition(man, ref_man)
        worst["manual"] &= same_man
        rows.append({"scene": name, "threshold": info["threshold"], "independent Otsu": expected,
                     "relative error": thr_err, "components identical": same_cc,
                     "objects (watershed)": n, "objects (components)": int(cc.max()),
                     "within the foreground": cover, "within one component": within,
                     "numbered 1..n": numbers, "manual = image > value": same_man})
    res.check("threshold vs independent Otsu (relative error)", worst["thr"], "<=", ctx.limits["exact_rel"], "{:.2g}")
    res.check("connected components identical", worst["cc"], "is", True)
    res.check("watershed objects cover the foreground", worst["cover"], "is", True)
    res.check("each watershed object within one component", worst["within"], "is", True)
    res.check("numbered 1..n, none below the minimum size", worst["numbers"], "is", True)
    res.check("manual threshold = components of image > value", worst["manual"], "is", True)
    res.tables["steps"] = pd.DataFrame(rows)
    res.evidence.append(
        "On both scenes the threshold equals an independent Otsu of the same processed image, "
        "'Split: none' is exactly SciPy's connected-components labelling of the same foreground, "
        "and the watershed only divides that foreground: "
        + "; ".join(f"{r['scene']}: {r['objects (components)']} components -> {r['objects (watershed)']} objects"
                    for r in rows) + ".")


def _same_partition(a, b):
    """True if two label images are the same objects (numbering aside)."""
    if a.shape != b.shape or not np.array_equal(a > 0, b > 0):
        return False
    both = a > 0
    if not both.any():
        return True
    pairs = np.unique(np.stack([a[both], b[both]]), axis=1)
    return len(np.unique(pairs[0])) == len(np.unique(pairs[1])) == pairs.shape[1]


@check("VV-SEG-08")
def _classic_nuclei(ctx, res):
    from .. import _classic

    rows = []
    cases = (("nuclei_2d", "2D", _classic.segment, "classic2d_f1", "classic2d_iou"),
             ("snr_4", "SNR 4", _classic.segment, "classic_snr4_f1", None),
             ("nuclei_3d", "3D", _classic.segment, "classic3d_f1", "classic3d_iou"),
             ("nuclei_3d", "3D by planes + stitch", _classic.segment_planes, "classic3d_f1", None))
    for name, label, func, f1_limit, iou_limit in cases:
        sc = ctx.scene(name)
        t0 = time.perf_counter()
        pred, info = func(sc.acquired["nuclei"], sc.spec.spacing)
        seconds = time.perf_counter() - t0
        m = metrics.match(sc.nuclei, pred)
        res.check(f"{label}: F1 at IoU 0.5", m["f1@0.5"], ">=", ctx.limits[f1_limit])
        if iou_limit:
            res.check(f"{label}: mean IoU of matched nuclei", m["mean_iou"], ">=", ctx.limits[iou_limit])
        rows.append({"case": label, "scene": name, **metrics.summary(m), "seconds": seconds,
                     "threshold": info.get("threshold")})
        if label in ("2D", "3D"):
            _seg_account(res, m, f"nuclei ({label})", "Threshold + watershed")
            res.figures.append((f"Threshold + watershed, {name}: truth and result outlines",
                                seg_figure(sc.acquired["nuclei"], sc.nuclei, pred, name)))
    res.tables["classic"] = pd.DataFrame(rows)
    res.metrics = {r["case"]: {k: r[k] for k in ("f1@0.5", "mean_iou", "seconds")} for r in rows}
    res.evidence.append("Times on this computer's CPU: " + ", ".join(
        f"{r['case']} {r['seconds']:.2f} s" for r in rows) + ".")


@check("VV-SEG-10")
def _stardist_nuclei(ctx, res):
    from .. import _stardist

    rows = []
    for name, mode, f1_limit in (("nuclei_2d", "planes", "sd2d_f1"), ("nuclei_3d", "planes", "sd3d_f1")):
        sc = ctx.scene(name)
        spacing = sc.spec.spacing
        start = time.time()
        pred = _stardist.segment(sc.acquired["nuclei"], model=_stardist.DEFAULT_MODEL, mode=mode, min_size=15,
                                 anisotropy=spacing[0] / spacing[-1] if len(spacing) == 3 else None)
        seconds = time.time() - start
        m = metrics.match(sc.nuclei, pred)
        dim = "2D" if sc.nuclei.ndim == 2 else "3D per plane"
        res.check(f"{dim}: F1 at IoU 0.5", m["f1@0.5"], ">=", ctx.limits[f1_limit])
        if sc.nuclei.ndim == 2:
            res.check("2D: mean IoU", m["mean_iou"], ">=", ctx.limits["sd2d_iou"])
        rows.append({"scene": name, **metrics.summary(m), "seconds": seconds})
        res.figures.append((f"{name}: truth and StarDist outlines", seg_figure(sc.acquired["nuclei"], sc.nuclei,
                                                                               pred, f"StarDist {name}")))
    res.tables["stardist"] = pd.DataFrame(rows)
    res.metrics = {r["scene"]: {k: v for k, v in r.items() if k != "scene"} for r in rows}
    res.evidence.append("; ".join(f"{r['scene']}: F1 {r['f1@0.5']:.3f}, mean IoU {r['mean_iou']:.3f}, "
                                  f"{r['seconds']:.1f} s" for r in rows) + " (StarDist 2D_versatile_fluo).")


@check("VV-SEG-14")
def _instanseg_cells(ctx, res):
    from .. import _instanseg

    nuclei_model = _instanseg.NUCLEI_ONLY[0]
    rows, found = [], {}

    def add(method, scene, what, truth, pred, seconds):
        m = metrics.match(truth, pred)
        rows.append({"method": method, "scene": scene, "objects": what, **metrics.summary(m), "seconds": seconds})
        return m

    def run(scene, channels, nuclear=None, **params):
        sc = ctx.scene(scene)
        start = time.time()
        out = _instanseg.segment(np.stack([sc.acquired[c] for c in channels]),
                                 None if nuclear is None else sc.acquired[nuclear], pixel_size=sc.spec.spacing[-1],
                                 min_size=15, **params)
        return sc, out, time.time() - start

    for scene in ("nuclei_2d", "nuclei_3d", "snr_20", "snr_8", "snr_4", "snr_2"):
        sc, out, seconds = run(scene, ["nuclei"], model=nuclei_model, find="nuclei")
        found[scene] = add("InstanSeg", scene, "nuclei", sc.nuclei, out["labels"], seconds)
        if scene in ("nuclei_2d", "nuclei_3d"):
            res.figures.append((f"{scene}: truth and InstanSeg outlines",
                                seg_figure(sc.acquired["nuclei"], sc.nuclei, out["labels"], f"InstanSeg {scene}")))
    inside = []
    for scene, nuclear in (("cells_2d", None), ("cells_3d", "nuclei")):
        sc, out, seconds = run(scene, ["nuclei", "cytoplasm"], nuclear, find="both")
        found[scene] = add("InstanSeg", scene, "cells", sc.cells, out["labels"], seconds)
        found[f"{scene} nuclei"] = add("InstanSeg", scene, "nuclei", sc.nuclei, out["nuclei"], seconds)
        cells, nuclei = out["labels"], out["nuclei"]
        for i in np.unique(nuclei[nuclei > 0]):
            under = cells[(nuclei == i) & (cells > 0)]
            inside.append(under.size > 0 and int(np.bincount(under).argmax()) == int(i))
        res.figures.append((f"{scene}: true and InstanSeg whole cells",
                            seg_figure(sc.acquired["cytoplasm"], sc.cells, cells, f"InstanSeg {scene}")))

    f1, iou, limit = "f1@0.5", "mean_iou", ctx.limits
    res.check("nuclei, 2D: F1 at IoU 0.5", found["nuclei_2d"][f1], ">=", limit["is2d_f1"])
    res.check("nuclei, 2D: mean IoU", found["nuclei_2d"][iou], ">=", limit["is2d_iou"])
    res.check("nuclei, 3D per plane: F1 at IoU 0.5", found["nuclei_3d"][f1], ">=", limit["is3d_f1"])
    res.check("whole cells, 2D: F1 at IoU 0.5", found["cells_2d"][f1], ">=", limit["is_cells_f1"])
    res.check("whole cells, 2D: mean IoU", found["cells_2d"][iou], ">=", limit["is_cells_iou"])
    res.check("their nuclei, 2D: F1 at IoU 0.5", found["cells_2d nuclei"][f1], ">=", limit["is_cells_f1"])
    res.check("their nuclei, 3D: F1 at IoU 0.5", found["cells_3d nuclei"][f1], ">=", limit["is_nuclei_3d_f1"])
    res.check("every nucleus has its cell's number", bool(inside) and all(inside), "is", True)

    compared = getattr(ctx, "backend_ok", False)
    if compared:  # the suite's own segmentation (real Cellpose in the V&V workflow), for comparison
        name = ctx.backend.name
        for scene in ("nuclei_2d", "nuclei_3d", "snr_20", "snr_8", "snr_4", "snr_2"):
            pred, seconds = ctx.predict(scene)
            add(name, scene, "nuclei", ctx.scene(scene).nuclei, pred, seconds)
        for scene in ("cells_2d", "cells_3d"):
            pred, seconds = ctx.predict(scene, "cells")
            add(name, scene, "cells", ctx.scene(scene).cells, pred, seconds)
    table = pd.DataFrame(rows).sort_values(["scene", "objects", "method"], kind="stable").reset_index(drop=True)
    res.tables["methods compared"] = table
    res.metrics = {f"{r['method']} {r['scene']} {r['objects']}": {k: r[k] for k in (f1, iou, "seconds")} for r in rows}
    res.evidence.append("F1 at IoU 0.5 / mean IoU: " + "; ".join(
        f"{r['method']}, {r['scene']} {r['objects']} {r[f1]:.2f} / {r[iou]:.2f} ({r['seconds']:.1f} s)" for r in rows)
        + ("." if compared else ". Not compared with Cellpose, which is not available here."))


@check("VV-SEG-17")
def _clicked_objects(ctx, res):
    from .. import _clicks

    def middle(mask):  # where a person would click: the point deepest inside
        depth = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
        return [float(v) for v in np.unravel_index(depth.argmax(), mask.shape)]

    def iou(a, b):
        return float((a & b).sum() / max((a | b).sum(), 1))

    rows, inside, start = [], [], time.time()
    for scene, channel, truth in (("nuclei_2d", "nuclei", "nuclei"), ("cells_2d", "cytoplasm", "cells")):
        sc = ctx.scene(scene)
        image, labels = sc.acquired[channel], getattr(sc, truth)
        found = np.zeros(labels.shape, np.uint32)
        for i in np.unique(labels[labels > 0]):
            true = labels == i
            points, on, scores = [middle(true)], [1], []
            for n in range(3):  # one click, then up to two corrections where it is most wrong
                key = f"{scene} {channel}"
                out = _clicks.plane(key, points, on, model=_clicks.DEFAULT_MODEL) or \
                    _clicks.plane(key, points, on, image=image, model=_clicks.DEFAULT_MODEL)
                mask = out[0]
                scores.append(iou(mask, true))
                if n == 0:
                    inside.append(bool(mask[tuple(np.rint(points[0]).astype(int))]))
                missed, extra = true & ~mask, mask & ~true
                worst = missed if missed.sum() >= extra.sum() else extra
                if not worst.any():
                    break
                points.append(middle(worst))
                on.append(int(worst is missed))
            found[mask & (found == 0)] = i
            rows.append({"scene": scene, "object": int(i), "one click": scores[0], "corrected": scores[-1]})
        res.figures.append((f"{scene}: truth and what was outlined by clicks",
                            seg_figure(image, labels, found, f"Click to segment {scene}")))
    sc = ctx.scene("nuclei_3d")
    image, labels = sc.acquired["nuclei"], sc.nuclei
    size = np.bincount(labels.ravel())
    size[0] = 0
    for i in np.argsort(-size, kind="stable")[:6]:  # the largest: a CPU takes seconds for each plane
        true = labels == i
        z = int(true.sum(axis=(1, 2)).argmax())
        clicks = {z: ([middle(true[z])], [1])}
        _clicks.stack("nuclei_3d", clicks) or _clicks.stack("nuclei_3d", clicks, data=image)
        mask = np.zeros(true.shape, bool)
        while (plane := _clicks.following()) is not None:
            mask[plane[0]] = plane[1]
        rows.append({"scene": "nuclei_3d", "object": int(i), "one click": iou(mask, true), "corrected": np.nan})
    table = pd.DataFrame(rows)
    res.tables["IoU of each object"] = table
    mean = table.groupby("scene")[["one click", "corrected"]].mean()
    limit = ctx.limits
    res.check("nuclei, 2D: mean IoU after one click", mean.loc["nuclei_2d", "one click"], ">=", limit["click_nuclei_iou"])
    res.check("whole cells, 2D: mean IoU after one click", mean.loc["cells_2d", "one click"], ">=",
              limit["click_cells_iou"])
    res.check("2D: mean IoU after up to two corrections", mean.loc[["nuclei_2d", "cells_2d"], "corrected"].min(), ">=",
              limit["click_corrected_iou"])
    res.check("nuclei, 3D: mean IoU, followed from one click", mean.loc["nuclei_3d", "one click"], ">=",
              limit["click_follow_iou"])
    res.check("the outline holds the click", all(inside), "is", True)
    res.metrics = {s: {k: float(v) for k, v in r.items() if np.isfinite(v)} for s, r in mean.iterrows()}
    res.evidence.append(f"Model {_clicks.DEFAULT_MODEL}, {len(table)} objects in {time.time() - start:.0f} s. Mean IoU: "
                        + "; ".join(f"{s}, one click {r['one click']:.2f}" + (
                            f", corrected {r['corrected']:.2f}" if np.isfinite(r["corrected"]) else "")
                                    for s, r in mean.iterrows()) + ".")


@check("VV-SEG-15")
def _detect_objects(ctx, res):
    from .. import _cytometry, _detect
    from ..steps import Context, get
    from . import hair_cells

    scene, m = hair_cells.draw_scene(), _detect.MODELS["hair_cells"]
    network = hair_cells.stand_in_network()

    class Backend:  # the detector's process, here and now, with the stand-in network
        def load(self, *args):
            return iter(())

        def call(self, op, *args, **kwargs):
            return _detect.segment(*args, **kwargs)
            yield

    real, _detect.get_model = _detect.get_model, lambda name, gpu=False: network
    try:
        def run(channels, make="ellipse", objects=None):
            spacing = (1.0,) * (channels[0].ndim - 2) + (scene.pixel_size,) * 2
            return get("segment.detect").call({"channels": channels, "objects": objects}, {"make": make},
                                              Context(spacing=spacing, backend=Backend()))

        out = run([scene.bundle, scene.body])
        tiles = network.tiles
        named = run([scene.bundle, scene.body], "existing", scene.truth)
        stack = run([np.stack([np.zeros_like(c), c, c // 2]) for c in (scene.bundle, scene.body)])
    finally:
        _detect.get_model = real

    table, labels = out["classes"], out["labels"]
    boxes = table[list(_detect.COLUMNS[4:])].to_numpy(float)
    pairs = hair_cells.match_boxes(boxes, scene.boxes)
    f, t = np.array(pairs, int).reshape(-1, 2).T
    code = table["class"].to_numpy()
    right = len(pairs) == len(scene.boxes) == len(table) and bool((code[f] == scene.classes[t]).all())
    res.check("every cell found once, with its class", right, "is", True)
    res.check("largest error of a box's side (px)", float(np.abs(boxes[f] - scene.boxes[t]).max(initial=0)), "<=",
              ctx.limits["det_box_px"])
    drawn = np.bincount(labels.ravel(), minlength=len(table) + 1)[table["label"].to_numpy()][f]
    true = np.bincount(scene.truth.ravel())[t + 1]
    res.check("largest relative error of an ellipse's area", float(np.abs(drawn / true - 1).max(initial=0)), "<=",
              ctx.limits["det_area_rel"])
    given = dict(zip(named["classes"]["label"], named["classes"]["class"]))
    res.check("existing objects keep their numbers and get their class",
              np.array_equal(named["labels"], scene.truth)
              and given == {i + 1: int(c) for i, c in enumerate(scene.classes)}, "is", True)
    res.check("Z stack: the projection's objects on every plane",
              all(np.array_equal(plane, labels) for plane in stack["labels"]), "is", True)

    measured = get("measure").call({"labels": labels}, {}, Context(spacing=(scene.pixel_size,) * 2))["table"]
    state = _cytometry.Cytometry(None)
    state.set_table("cells", _detect.add_class_columns(measured, _detect.class_info(table)), None)
    counts = {c: n for c, n, _ in state.classification_counts(m.objects)}
    truth = {c: int((scene.classes == k).sum()) for k, c in enumerate(m.classes, 1)}
    res.check("objects per class in Cytometry", counts == truth, "is", True)
    res.metrics = {"cells": len(scene.boxes), "found": len(table), "tiles": tiles}
    res.evidence.append(f"{len(table)} of {len(scene.boxes)} cells found in {tiles} tiles; in Cytometry: "
                        + ", ".join(f"{n} {c}" for c, n in counts.items()) + ".")
    res.figures.append(("Drawn cells: truth and the ellipses made from the boxes",
                        seg_figure(scene.body, scene.truth, labels, "Detect + classify (stand-in network)")))


@check("VV-SEG-16")
def _hair_cells(ctx, res):
    from .. import _detect
    from . import hair_cells

    rows, confusion, shown = [], np.zeros((2, 2), int), None
    for name, ext in hair_cells.IMAGES:
        image = hair_cells.load(name, ext)
        start = time.time()
        found = _detect.segment(image.channels, pixel_size=image.pixel_size)
        pairs = hair_cells.match_boxes(found["boxes"], image.boxes)
        for i, j in pairs:
            confusion[image.classes[j] - 1, found["classes"][i] - 1] += 1
        n_found, n_true = len(found["boxes"]), len(image.boxes)
        rows.append({"image": name.replace("Confocal/", ""), "cells": n_true, "found": n_found, "right": len(pairs),
                     "F1": 2 * len(pairs) / max(n_found + n_true, 1), "tiles": found["tiles"],
                     "seconds": time.time() - start})
        if shown is None or 40 < n_true < len(shown[0].boxes):
            shown = (image, found)
    table = pd.DataFrame(rows)
    right, found, true = (int(table[c].sum()) for c in ("right", "found", "cells"))
    f1, classes = 2 * right / max(found + true, 1), float(np.mean(np.diag(confusion) / confusion.sum(1).clip(1)))
    res.check("F1 (boxes, IoU 0.3), all images together", f1, ">=", ctx.limits["hc_f1"])
    res.check("classes right, mean of inner and outer", classes, ">=", ctx.limits["hc_class"])
    res.tables["hair cells"] = table
    res.metrics = {"f1": f1, "precision": right / max(found, 1), "recall": right / max(true, 1), "classes": classes}
    res.evidence.append(f"{true} cells in {len(table)} images: {found} found, {right} of them right (F1 {f1:.3f}); "
                        f"classes right {classes:.3f}. F1 per image from {table['F1'].min():.2f} to "
                        f"{table['F1'].max():.2f}.")
    image, found = shown
    shape = image.channels.shape[1:]
    res.figures.append((f"{image.name}: experts' boxes and the model's, as ellipses",
                        seg_figure(image.channels[0], _detect.ellipses(image.boxes, shape),
                                   _detect.ellipses(found["boxes"], shape), "Hair cells (HCAT)")))


@check("VV-SEG-09")
def _touching(ctx, res):
    from .. import _classic

    rows = []
    for name in ("touching_2d", "touching_3d"):
        sc = ctx.scene(name)
        _, groups = ndi.label(sc.nuclei > 0)
        n_true = int(len(np.unique(sc.nuclei)) - 1)
        out = {}
        for split in ("distance", "none"):
            pred, _ = _classic.segment(sc.acquired["nuclei"], sc.spec.spacing, split=split)
            out[split] = (pred, metrics.match(sc.nuclei, pred))
        ws, cc = out["distance"][1], out["none"][1]
        dim = name.split("_")[1].upper()
        res.check(f"{dim}: F1 at IoU 0.5 with the watershed", ws["f1@0.5"], ">=", ctx.limits["touch_f1"])
        res.check(f"{dim}: F1 gained over connected components", ws["f1@0.5"] - cc["f1@0.5"], ">=",
                  ctx.limits["touch_gain"])
        res.check(f"{dim}: merges, watershed minus components", ws["merges"] - cc["merges"], "<=", -1, "{:.0f}")
        rows.append({"scene": name, "true nuclei": n_true, "touching contacts": n_true - groups,
                     "F1 watershed": ws["f1@0.5"], "F1 components": cc["f1@0.5"],
                     "merges watershed": ws["merges"], "merges components": cc["merges"],
                     "mean IoU watershed": ws["mean_iou"]})
        res.figures.append((f"{name}: truth and watershed outlines",
                            seg_figure(sc.acquired["nuclei"], sc.nuclei, out["distance"][0], name)))
        res.figures.append((f"{name}: truth and connected components (no split)",
                            seg_figure(sc.acquired["nuclei"], sc.nuclei, out["none"][0], name + " (components)")))
    res.tables["touching"] = pd.DataFrame(rows)
    res.metrics = {r["scene"]: {k: v for k, v in r.items() if k != "scene"} for r in rows}
    res.evidence.append("; ".join(
        f"{r['scene']}: {r['touching contacts']} contact(s) between nuclei; connected components merge "
        f"{r['merges components']} (F1 {r['F1 components']:.3f}), the watershed {r['merges watershed']} "
        f"(F1 {r['F1 watershed']:.3f})" for r in rows) + ".")


@check("VV-SEG-11")
def _sum_exact(ctx, res):
    import dask.array as da
    from napari.components import ViewerModel

    from .. import _channels

    sc = ctx.scene("cells_3d")
    names = [c for c in ("nuclei", "cytoplasm", "membrane") if c in sc.acquired]
    chans = [np.asarray(sc.acquired[c]) for c in names]
    rows = []

    def compare(what, arrays):
        got = np.asarray(_channels.sum_arrays(arrays))
        want = np.zeros(np.shape(arrays[0]), np.int64) if all(
            np.dtype(a.dtype).kind in "iu" for a in arrays) else np.zeros(np.shape(arrays[0]))
        for a in arrays:
            want = want + np.asarray(a).astype(want.dtype)
        same = bool(np.array_equal(got, want))
        rows.append({"inputs": what, "types": ", ".join(str(np.dtype(a.dtype)) for a in arrays),
                     "sum type": str(got.dtype), "largest sum": float(got.max()), "identical": same})
        return same, got

    same_scene, _ = compare(f"cells_3d: {' + '.join(names)}", chans)
    full16 = [np.full((4, 6), 65535, np.uint16), np.full((4, 6), 65535, np.uint16)]
    same16, got16 = compare("full-scale uint16 x 2", full16)
    same8, _ = compare("full-scale uint8 x 3", [np.full((4, 6), 255, np.uint8)] * 3)
    lazy = da.from_array(chans[0], chunks=(1,) + chans[0].shape[1:])
    same_dask, _ = compare("cells_3d nuclei (dask) + cytoplasm", [lazy, chans[1]])
    res.check("sum identical to the independent 64-bit sum", same_scene and same16 and same8 and same_dask, "is", True)
    res.check("two full-scale 16-bit channels: largest sum", float(got16.max()), "==", 131070.0, "{:.0f}")
    res.check("sum of 16-bit channels is float32", got16.dtype == np.float32, "is", True)

    v = ViewerModel()
    sp, origin = tuple(sc.spec.spacing), (3.0, 1.5, -2.0)
    layers = [v.add_image(a, name=n, scale=sp, translate=origin, metadata={"ibif_axes": "ZYX"})
              for a, n in zip(chans, names)]
    summed, why = _channels.resolve(v, names[:2], True)
    placed = (summed is not None and list(summed.scale) == list(sp) and list(summed.translate) == list(origin)
              and summed.metadata.get("ibif_axes") == "ZYX"
              and summed.metadata[_channels.SUM_KEY]["from"] == names[:2])
    again, _ = _channels.resolve(v, names[:2], True)
    once = again is summed and sum(1 for l in v.layers if _channels.SUM_KEY in (l.metadata or {})) == 1
    res.check("summed layer over the first channel (axes, scale, translate)", placed, "is", True)
    res.check("summed layer made once and reused", once, "is", True)
    v.add_image(np.zeros(chans[0].shape[:-1] + (chans[0].shape[-1] + 1,), np.uint16), name="other")
    refused, why_refused = _channels.resolve(v, [names[0], "other"], True)
    single, _ = _channels.resolve(v, [names[1]], False)
    res.check("different shapes refused", refused is None and "same shape" in (why_refused or ""), "is", True)
    res.check("one channel gives that layer itself", single is layers[1], "is", True)
    res.tables["sums"] = pd.DataFrame(rows)
    res.evidence.append(
        "The plugin's sum equals an independent 64-bit NumPy sum for "
        + "; ".join(f"{r['inputs']} ({r['types']} -> {r['sum type']}, largest {r['largest sum']:g})" for r in rows)
        + f". Summed layer '{summed.name if summed is not None else '-'}' sits over its first channel; "
        f"mismatched shapes give: {why_refused}")


@check("VV-SEG-12")
def _sum_cells(ctx, res):
    from .. import _channels, _classic

    rows = []
    worst_inside = 1.0
    for name in ("cells_2d", "cells_3d"):
        sc = ctx.scene(name)
        total = np.asarray(_channels.sum_arrays([sc.acquired["nuclei"], sc.acquired["cytoplasm"]]))
        pred, _ = _classic.segment(total, sc.spec.spacing)
        alone, _ = _classic.segment(sc.acquired["nuclei"], sc.spec.spacing)
        m, m_alone = metrics.match(sc.cells, pred), metrics.match(sc.cells, alone)
        inside = float(np.mean(pred[sc.nuclei > 0] > 0))
        worst_inside = min(worst_inside, inside)
        dim = name.split("_")[1].upper()
        res.check(f"{dim}: F1 at IoU 0.5 (nuclei + cytoplasm)", m["f1@0.5"], ">=", ctx.limits["sum_f1"])
        res.check(f"{dim}: mean IoU of matched cells", m["mean_iou"], ">=", ctx.limits["sum_iou"])
        rows.append({"scene": name, "true cells": int(len(np.unique(sc.cells)) - 1),
                     "F1 sum": m["f1@0.5"], "mean IoU sum": m["mean_iou"], "nuclear pixels inside": inside,
                     "F1 nuclei alone": m_alone["f1@0.5"], "mean IoU nuclei alone": m_alone["mean_iou"]})
        res.figures.append((f"{name}: true cells and outlines found in nuclei + cytoplasm",
                            seg_figure(total, sc.cells, pred, f"{name} (sum)")))
    res.check("share of true nuclear pixels inside a found cell", worst_inside, ">=",
              ctx.limits["sum_nuclei_inside"])
    res.tables["sum"] = pd.DataFrame(rows)
    res.metrics = {r["scene"]: {k: v for k, v in r.items() if k != "scene"} for r in rows}
    res.evidence.append("; ".join(
        f"{r['scene']}: the sum gives F1 {r['F1 sum']:.3f}, mean IoU {r['mean IoU sum']:.3f} against the true "
        f"cells, the nuclear channel alone F1 {r['F1 nuclei alone']:.3f}" for r in rows)
        + " (Threshold + watershed, its defaults).")


@check("VV-SEG-13")
def _sum_cells_cellpose(ctx, res):
    from .. import _channels

    sc = ctx.scene("cells_2d")
    total = np.asarray(_channels.sum_arrays([sc.acquired["nuclei"], sc.acquired["cytoplasm"]]))
    t0 = time.perf_counter()
    pred = np.asarray(ctx.backend.segment(total, nuclei=None, spacing=sc.spec.spacing, do_3D=True,
                                          truth=sc.cells, kind="cells"))
    seconds = time.perf_counter() - t0
    m = metrics.match(sc.cells, pred)
    res.check("F1 at IoU 0.5", m["f1@0.5"], ">=", ctx.limits["sum_cp_f1"])
    res.check("mean IoU of matched cells", m["mean_iou"], ">=", ctx.limits["sum_cp_iou"])
    res.metrics = {**metrics.summary(m), "seconds": seconds}
    res.tables["matching"] = _matching_table(m)
    _seg_account(res, m, "cells", ctx.backend.name)
    res.evidence.append(f"Segmenting the sum took {seconds:.1f} s.")
    res.figures.append(("cells_2d: true cells and outlines found in nuclei + cytoplasm",
                        seg_figure(total, sc.cells, pred, "cells_2d (sum)")))


@check("VV-SEG-06")
def _region(ctx, res):
    from .._region import keep_inside, painted_mask, region_crop

    sc = ctx.scene("nuclei_2d")
    sp = sc.spec.spacing
    image = sc.acquired["nuclei"]
    ny, nx = image.shape
    yy, xx = np.ogrid[:ny, :nx]
    radius = min(ny, nx) * 0.3
    disc = ((yy - ny * 0.45) ** 2 + (xx - nx * 0.55) ** 2 <= radius ** 2).astype(np.uint8)
    img_layer = _stub(image, sp)
    region = _stub(disc, sp, kind="labels")
    crop = region_crop(img_layer, "YX", region, None)
    rows, cols = np.nonzero(disc)
    expected = {"Y": (rows.min(), rows.max() + 1), "X": (cols.min(), cols.max() + 1)}
    res.check("image read = region bounding box", crop == {k: tuple(map(int, v)) for k, v in expected.items()},
              "is", True)
    (y0, y1), (x0, x1) = crop["Y"], crop["X"]
    vol = image[y0:y1, x0:x1]
    t0 = time.perf_counter()
    masks = np.asarray(ctx.backend.segment(vol, spacing=sp, truth=sc.nuclei[y0:y1, x0:x1]))
    seconds = time.perf_counter() - t0
    mask = painted_mask(img_layer, region, crop)
    kept = keep_inside(masks, mask)
    # Placed back on the full image the way the panel places it (translate = crop start).
    full = np.zeros(image.shape, kept.dtype)
    full[y0:y1, x0:x1] = kept
    inside = disc.astype(bool)

    def mostly_inside(labels):
        ids = np.unique(labels)
        ids = ids[ids != 0]
        total = np.bincount(labels.ravel(), minlength=labels.max() + 1)
        within = np.bincount(labels[inside], minlength=labels.max() + 1)
        return ids, within[ids] / np.maximum(total[ids], 1)

    ids, frac = mostly_inside(full)
    res.check("objects mostly outside the painted area", int(np.sum(frac < 0.5)), "==", 0, "{:.0f}")
    # Truth the run can see: the true nuclei mostly inside the disc, clipped to the box.
    t_box = np.zeros_like(sc.nuclei)
    t_box[y0:y1, x0:x1] = sc.nuclei[y0:y1, x0:x1]
    t_ids, t_frac = mostly_inside(sc.nuclei)
    keep_t = t_ids[t_frac >= 0.5]
    truth_in = np.where(np.isin(t_box, keep_t), t_box, 0)
    m = metrics.match(truth_in, full)
    whole = metrics.match(sc.nuclei, ctx.predict("nuclei_2d")[0])
    res.check("F1 drop from the whole-image run", whole["f1@0.5"] - m["f1@0.5"], "<=",
              ctx.limits["region_f1_drop"])
    res.metrics = {"region": metrics.summary(m), "whole image": metrics.summary(whole),
                   "crop": {k: list(v) for k, v in crop.items()}, "seconds": seconds}
    frac_read = vol.size / image.size
    res.evidence.append(
        f"The run read a {y1 - y0}×{x1 - x0} box ({frac_read:.0%} of the image), the painted disc's "
        f"bounding box. It kept {len(ids)} objects, none mostly outside the disc, and found "
        f"{m['tp'][0]} of the {m['n_true']} true nuclei inside the disc (F1 {m['f1@0.5']:.3f}; "
        f"whole image {whole['f1@0.5']:.3f}).")
    plt = _plt()
    from skimage.segmentation import find_boundaries

    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    lo, hi = np.percentile(image, (1, 99.7))
    ax.imshow(image, cmap="gray", vmin=lo, vmax=hi)
    rgba = np.zeros(image.shape + (4,))
    rgba[find_boundaries(disc)] = (1, 0.8, 0, 1)
    rgba[find_boundaries(sc.nuclei)] = (0.1, 0.9, 0.2, 0.7)
    rgba[find_boundaries(full)] = (1, 0.1, 0.9, 1)
    ax.imshow(rgba)
    ax.add_patch(plt.Rectangle((x0 - 0.5, y0 - 0.5), x1 - x0, y1 - y0, fill=False, ec="cyan", lw=1))
    ax.set_axis_off()
    ax.set_title("painted area (yellow), box read (cyan), truth (green), result (magenta)", fontsize=8)
    res.figures.append(("Region run", _png(fig)))


INCLUSION_SCENES = {2: (0, 1, 2, 3), 3: (0, 1, 2, 3)}  # seeds of the synthetic scenes
INCLUSION_SETTINGS = dict(kind="spots", size=1.5, threshold="otsu", smooth=0.1)


def _inclusion_runs():
    """[(dimensions, seed, scene, {split: (by object, one by one)})] on the inclusion
    scenes, computed once per run."""
    from .. import _secondary

    if _inclusion_runs.cache is None:
        runs = []
        for ndim, seeds in INCLUSION_SCENES.items():
            for seed in seeds:
                sc = synth.inclusion_scene(ndim, seed)
                min_size = 0.05 if ndim == 2 else 0.02  # µm² / µm³: noise specks
                out = {}
                for split in ("distance", "none", "intensity"):
                    found, _, single = _secondary.structures(
                        sc.cells, sc.image, sc.spacing, min_size=min_size, split=split,
                        return_inclusions=True, **INCLUSION_SETTINGS)
                    out[split] = (found, single)
                runs.append((ndim, seed, sc, out))
        _inclusion_runs.cache = runs
    return _inclusion_runs.cache


_inclusion_runs.cache = None


def _true_counts(sc):
    counts = dict.fromkeys(range(1, int(sc.cells.max()) + 1), 0)
    for parent in sc.parent.values():
        counts[parent] += 1
    return counts


@check("VV-SEC-05")
def _inclusions(ctx, res):
    from .._measure import count_per_object

    rows = []
    for ndim, seed, sc, out in _inclusion_runs():
        truth = _true_counts(sc)
        row = {"scene": f"{ndim}D seed {seed}", "dims": ndim, "inclusions": len(sc.parent),
               "touching pairs": sc.touching}
        for split, (_, single) in out.items():
            m = metrics.match(sc.spots, single)
            got = count_per_object(sc.cells, single)
            row[f"F1 {split}"] = m["f1@0.5"]
            row[f"merges {split}"] = m["merges"]
            row[f"counted exactly {split}"] = float(np.mean([got.get(k, 0) == n for k, n in truth.items()]))
        rows.append(row)
    table = pd.DataFrame(rows)
    for ndim in sorted(INCLUSION_SCENES):
        part = table[table["dims"] == ndim]
        res.check(f"{ndim}D: mean F1 at IoU 0.5 (distance watershed)", part["F1 distance"].mean(), ">=",
                  ctx.limits["incl_f1"])
        res.check(f"{ndim}D: lowest F1 of a scene", part["F1 distance"].min(), ">=", ctx.limits["incl_f1_low"])
        res.check(f"{ndim}D: share of cells counted exactly", part["counted exactly distance"].mean(), ">=",
                  ctx.limits["incl_count"])
        res.check(f"{ndim}D: F1 gained over no split", (part["F1 distance"] - part["F1 none"]).mean(), ">=",
                  ctx.limits["incl_gain"])
    res.tables["inclusions"] = table
    res.metrics = {r["scene"]: {k: v for k, v in r.items() if k != "scene"} for r in rows}
    ndim, seed, sc, out = next(r for r in _inclusion_runs() if r[0] == 2)
    res.figures.append(("2D scene: truth spots and inclusions split by the watershed",
                        seg_figure(sc.image, sc.spots, out["distance"][1], f"inclusions 2D seed {seed}")))
    res.evidence.append(
        f"{len(rows)} synthetic scenes ({sum(r['inclusions'] for r in rows)} spots, "
        f"{sum(r['touching pairs'] for r in rows)} touching pairs). With the distance watershed the mean "
        f"F1 is {table['F1 distance'].mean():.3f} (no split {table['F1 none'].mean():.3f}, intensity "
        f"watershed {table['F1 intensity'].mean():.3f}); {table['counted exactly distance'].mean():.0%} of "
        f"the cells have their spots counted exactly (no split "
        f"{table['counted exactly none'].mean():.0%}). Settings: Otsu, Size 1.5 µm, Smoothing 0.1 µm.")


CELLPOSE_SPOT_SCENES = {2: (0, 1, 2, 3), 3: (0,)}


@check("VV-SEC-07")
def _cellpose_spots(ctx, res):
    from .. import _cellpose, _secondary

    model = _cellpose.default_model()
    rows, spanning = [], 0
    for ndim, seeds in CELLPOSE_SPOT_SCENES.items():
        for seed in seeds:
            sc = synth.inclusion_scene(ndim, seed)
            image = _secondary.combine_channels([sc.image])  # as the panel does
            params = _secondary.cellpose_spot_params(sc.spacing, 2 * sc.radius, model)  # per plane in 3D
            # As the panel does: only the objects (and a spot's width around them) are shown.
            plan = _secondary.CellposePlan(sc.cells, image, [max(1, int(np.ceil(2 * sc.radius / s)))
                                                             for s in sc.spacing])
            start = time.time()
            masks = plan.unpack(_cellpose.segment(np.ascontiguousarray(plan.image), None, **params), 0.5)
            seconds = time.time() - start
            # The same without rescaling (Cellpose scaling: No rescaling), for comparison.
            start = time.time()
            native_params = _secondary.cellpose_spot_params(sc.spacing, 2 * sc.radius, model, rescale=False)
            native = plan.unpack(_cellpose.segment(np.ascontiguousarray(plan.image), None, **native_params), 0.5)
            native_seconds = time.time() - start
            _, native_single = _secondary.assign_to_parents(sc.cells, native, sc.spacing, 0.5)
            found, single = _secondary.assign_to_parents(sc.cells, masks, sc.spacing, 0.5)
            spanning += sum(len(np.unique(sc.cells[single == i])) != 1 for i in range(1, int(single.max()) + 1))
            m = metrics.match(sc.spots, single)
            _, _, classic = _secondary.structures(sc.cells, sc.image, sc.spacing, min_size=0.05 if ndim == 2
                                                  else 0.02, return_inclusions=True, **INCLUSION_SETTINGS)
            rows.append({"scene": f"{ndim}D seed {seed}", "dims": ndim, "spots": len(sc.parent),
                         "touching pairs": sc.touching, "found": int(single.max()), "F1 Cellpose": m["f1@0.5"],
                         "mean IoU": m["mean_iou"], "merges": m["merges"], "splits": m["splits"],
                         "F1 intensity + watershed": metrics.match(sc.spots, classic)["f1@0.5"],
                         "F1 no rescaling": metrics.match(sc.spots, native_single)["f1@0.5"],
                         "seconds": seconds, "seconds no rescaling": native_seconds})
            if seed == seeds[0]:
                res.figures.append((f"{ndim}D: truth spots and Cellpose's",
                                    seg_figure(sc.image, sc.spots, single, f"Cellpose spots {ndim}D seed {seed}")))
    table = pd.DataFrame(rows)
    for ndim in sorted(CELLPOSE_SPOT_SCENES):
        res.check(f"{ndim}D: mean F1 at IoU 0.5", table[table["dims"] == ndim]["F1 Cellpose"].mean(), ">=",
                  ctx.limits["cp_spot_f1"])
    res.check("spots spanning more than one object", spanning, "==", 0, "{:.0f}")
    res.tables["cellpose spots"] = table
    res.metrics = {r["scene"]: {k: v for k, v in r.items() if k != "scene"} for r in rows}
    res.evidence.append(
        f"Cellpose model '{model}' on {len(rows)} scenes ({table['spots'].sum()} spots): mean F1 "
        f"{table['F1 Cellpose'].mean():.3f} (intensity + watershed {table['F1 intensity + watershed'].mean():.3f}), "
        f"{table['seconds'].sum():.0f} s of Cellpose in all. Without rescaling (shown, not a criterion): "
        f"F1 {table['F1 no rescaling'].mean():.3f} in {table['seconds no rescaling'].sum():.0f} s.")


@check("VV-SEC-09")
def _cellpose_spots_memory(ctx, res):
    from .. import _secondary, steps

    # The reported failure: Cellpose 3 allocating (351, 3, 2992, 2992) float32 (35.1 GiB) for its
    # flows in true 3D; the whole run needs several such arrays.
    reported = _secondary.cellpose_memory((351, 2992, 2992), {"do_3D": True, "diameter": 30.0})
    res.check("reported case: estimated GiB", reported / 2**30, ">=", 35.2, "{:.1f}")
    rows, calls_over, mismatched, numbering_bad, n_calls = [], 0, 0, 0, []
    for seed in (0, 1):
        sc = synth.inclusion_scene(3, seed)
        image = _secondary.combine_channels([sc.image])
        engine = _secondary.cellpose_spot_params(sc.spacing, 0.5, "cyto3", mode="3d")
        margin = [max(1, int(np.ceil(0.5 / s))) for s in sc.spacing]
        whole = _secondary.CellposePlan(sc.cells, image, margin)
        budget = _secondary.cellpose_memory(whole.image.shape, engine) / 4

        def stand_in(img):
            return ndi.label(img > 0.5)[0]

        calls = []

        class Process:
            def call(self, op, img, nuclei=None, **params):
                calls.append(_secondary.cellpose_memory(img.shape, params))
                yield "working"
                return stand_in(img)

        old = os.environ.get("IBIF_CELLPOSE_MEMORY_GB")
        os.environ["IBIF_CELLPOSE_MEMORY_GB"] = repr(budget / 2**30)
        try:
            settings = {"finder": "cellpose", "size": 0.5, "max_outside": 0.5, "min_size": 0.0, "engine": engine}
            out = steps.drain(steps.get("secondary.structures_deep").run(
                {"objects": sc.cells, "channels": [sc.image]}, settings,
                steps.Context(spacing=sc.spacing, backend=SimpleNamespace(process=Process()))))
        finally:
            if old is None:
                os.environ.pop("IBIF_CELLPOSE_MEMORY_GB")
            else:
                os.environ["IBIF_CELLPOSE_MEMORY_GB"] = old
        # The same in one go (as before the fix, with all the memory it needs).
        one_go = whole.unpack(stand_in(whole.image), 0.5)
        _, single = _secondary.assign_to_parents(sc.cells, one_go, sc.spacing, 0.5)
        calls_over += sum(c > budget * (1 + 1e-9) for c in calls)
        n_calls.append(len(calls))
        mismatched += int(np.sum((out["inclusions"] > 0) != (single > 0)))
        ids = np.unique(out["inclusions"][out["inclusions"] > 0])
        numbering_bad += int(not np.array_equal(ids, np.arange(1, len(ids) + 1)))
        rows.append({"scene": f"3D seed {seed}", "objects": int(sc.cells.max()), "calls": len(calls),
                     "budget MiB": budget / 2**20, "largest call MiB": max(calls) / 2**20,
                     "one go MiB": _secondary.cellpose_memory(whole.image.shape, engine) / 2**20,
                     "stand-in objects": len(ids)})
    res.check("Cellpose calls over the budget", calls_over, "==", 0, "{:.0f}")
    res.check("fewest Cellpose calls in a scene", min(n_calls), ">=", 2, "{:.0f}")
    res.check("voxels where the spots differ from one go", mismatched, "==", 0, "{:.0f}")
    res.check("scenes with inclusions not numbered 1...n", numbering_bad, "==", 0, "{:.0f}")
    refused = 0
    try:
        _secondary.cellpose_plans(sc.cells, image, margin, engine, budget=2**10)
    except MemoryError as e:
        refused = int("Per plane" in str(e) and "No rescaling" in str(e))
    res.check("one object too big: refused, naming the settings to change", refused, "==", 1, "{:.0f}")
    table = pd.DataFrame(rows)
    res.tables["cellpose memory"] = table
    res.metrics = {r["scene"]: {k: v for k, v in r.items() if k != "scene"} for r in rows}
    res.evidence.append(
        f"The reported case is estimated at {reported / 2**30:,.0f} GiB. On {len(rows)} 3D scenes with a "
        f"budget of a quarter of one call, the step made {', '.join(map(str, n_calls))} Cellpose calls, "
        f"each within the budget, and found the same spots as in one go.")


@check("VV-SEC-10")
def _cells_by_model(ctx, res):
    from .. import _secondary, steps

    engines = {
        "cellpose": dict(model="/models/my_cells", gpu=False, do_3D=True, anisotropy=1.0, diameter=40.0,
                         flow_threshold=0.6, cellprob_threshold=-1.0, stitch_threshold=0.3, min_size=15),
        "stardist": dict(model="/models/my_stardist_cells", gpu=False, mode="planes", prob_thresh=0.6,
                         nms_thresh=0.3, scale=1.0, stitch_threshold=0.3, min_size=15, anisotropy=None),
    }
    rows = []
    passed_ok = numbers_ok = split_ok = extra_ok = seeds_ok = cyto_ok = True
    for name in ("cells_2d", "cells_3d"):
        sc = ctx.scene(name)
        sp = tuple(float(s) for s in sc.spec.spacing)
        seeds, truth = sc.nuclei, sc.cells
        ids = [int(i) for i in np.unique(seeds)[1:] if (truth == i).any()]
        split_id, unseeded_id = ids[0], ids[1]
        # The stand-in model: the true cells renumbered at random; the first split in two across its
        # seed (the larger part of the seed on one side), the second missing half its seed's pixels, and
        # one extra cell over no seed.
        rng = np.random.default_rng(len(name))
        perm = np.zeros(int(truth.max()) + 1, np.int64)
        perm[1:] = rng.permutation(np.arange(1, int(truth.max()) + 1)) + 100
        model = perm[truth]
        z = np.argwhere(seeds == split_id)
        cut_at = int(np.percentile(z[:, -1], 30))  # 70 % of the seed lies right of the cut
        left = (truth == split_id) & (np.indices(truth.shape)[-1] <= cut_at)
        model[left] = 99  # the smaller part of the seed
        part = np.argwhere(seeds == unseeded_id)
        part = part[part[:, -1] <= np.median(part[:, -1])]
        model[tuple(part.T)] = 0  # half of its seed left out of its cell
        background = (truth == 0) & ~ndi.binary_dilation(truth > 0, iterations=3)
        spot = np.argwhere(background)[len(np.argwhere(background)) // 2]
        box = tuple(slice(max(0, c - 2), c + 3) for c in spot)
        model[box] = np.where(background[box], 98, model[box])
        for finder, engine in engines.items():
            seen = []

            class Process:
                def call(self, op, img, nuclei=None, **params):
                    seen.append(params)
                    yield "working"
                    return model.astype(np.uint32)

            out = steps.drain(steps.get("secondary.cells_deep").run(
                {"objects": seeds, "channels": [sc.acquired["cytoplasm"]]},
                {"finder": finder, "min_overlap": 0.0, "cytoplasm": True, "engine": engine},
                steps.Context(spacing=sp, backend=SimpleNamespace(process=Process()))))
            cells = out["labels"]
            want = dict(engine)
            if len(sp) == 3:
                want["anisotropy"] = sp[0] / sp[-1]
            passed = len(seen) == 1 and seen[0] == want
            others = [i for i in ids if i not in (split_id,)]
            exact = all(np.array_equal(cells == i, (truth == i) | (seeds == i)) for i in others)
            kept = (truth == split_id) & ~left
            split_good = np.array_equal(cells == split_id, kept | (seeds == split_id))
            extra_gone = not cells[model == 98].any()
            seeds_in = all(np.all(cells[seeds == i] == i) for i in ids)
            cyto = np.array_equal(out["cytoplasm"], np.where(seeds > 0, 0, cells))
            passed_ok &= passed
            numbers_ok &= exact
            split_ok &= split_good
            extra_ok &= extra_gone
            seeds_ok &= seeds_in
            cyto_ok &= cyto
            rows.append({"scene": name, "model": finder, "seeds": len(ids), "cells": len(np.unique(cells)) - 1,
                         "settings passed as they are": passed, "cells exact": exact, "split kept larger part":
                         split_good, "extra dropped": extra_gone, "seeds inside": seeds_in, "cytoplasm exact": cyto})
    res.check("model and Segmentation tab settings passed as they are", passed_ok, "is", True)
    res.check("true cells found with their seed's number, voxel for voxel", numbers_ok, "is", True)
    res.check("split cell: the part covering more of its seed kept", split_ok, "is", True)
    res.check("extra cell over no seed dropped", extra_ok, "is", True)
    res.check("every seed inside its cell", seeds_ok, "is", True)
    res.check("cytoplasm = cell minus seed", cyto_ok, "is", True)
    old = os.environ.get("IBIF_CELLPOSE_MEMORY_GB")
    os.environ["IBIF_CELLPOSE_MEMORY_GB"] = "0.000001"
    refused = 0
    try:
        steps.drain(steps.get("secondary.cells_deep").run(
            {"objects": seeds, "channels": [sc.acquired["cytoplasm"]]},
            {"finder": "cellpose", "min_overlap": 0.0, "cytoplasm": False, "engine": engines["cellpose"]},
            steps.Context(spacing=sp, backend=SimpleNamespace(process=None))))
    except MemoryError as e:
        refused = int("Diameter" in str(e))
    finally:
        if old is None:
            os.environ.pop("IBIF_CELLPOSE_MEMORY_GB")
        else:
            os.environ["IBIF_CELLPOSE_MEMORY_GB"] = old
    res.check("Cellpose over the memory budget: refused, naming the Diameter", refused, "==", 1, "{:.0f}")
    res.tables["cells by a model"] = pd.DataFrame(rows)
    res.metrics = {f"{r['scene']} {r['model']}": {"seeds": r["seeds"], "cells": r["cells"]} for r in rows}
    res.evidence.append(
        f"On cells_2d and cells_3d, with a stand-in for a custom Cellpose model and a StarDist model folder, "
        f"the step passed the Segmentation tab's settings to the model as they are and numbered "
        f"{', '.join(str(r['cells']) for r in rows)} cells by their seeds, dropping the cell over no seed "
        f"and the smaller part of the split cell.")


@check("VV-SEC-08")
def _stardist_spots(ctx, res):
    from .. import _secondary, _stardist

    rows, spanning = [], 0
    for ndim, seeds in CELLPOSE_SPOT_SCENES.items():
        for seed in seeds:
            sc = synth.inclusion_scene(ndim, seed)
            image = _secondary.combine_channels([sc.image])
            plan = _secondary.CellposePlan(sc.cells, image, [max(1, int(np.ceil(2 * sc.radius / s)))
                                                             for s in sc.spacing])
            row = {"scene": f"{ndim}D seed {seed}", "dims": ndim, "spots": len(sc.parent)}
            for scale in (1.0, 2.0):
                start = time.time()
                found = _stardist.segment(np.ascontiguousarray(plan.image), model=_stardist.DEFAULT_MODEL,
                                          mode="planes", scale=scale, min_size=3)
                masks = plan.unpack(found, 0.5)
                _, single = _secondary.assign_to_parents(sc.cells, masks, sc.spacing, 0.5)
                spanning += sum(len(np.unique(sc.cells[single == i])) != 1 for i in range(1, int(single.max()) + 1))
                row[f"F1 scale {scale:g}"] = metrics.match(sc.spots, single)["f1@0.5"]
                row[f"seconds scale {scale:g}"] = time.time() - start
            rows.append(row)
    table = pd.DataFrame(rows)
    for ndim in sorted(CELLPOSE_SPOT_SCENES):
        part = table[table["dims"] == ndim]
        best = max(part["F1 scale 1"].mean(), part["F1 scale 2"].mean())
        res.check(f"{ndim}D: mean F1 at IoU 0.5 (better scale)", best, ">=", ctx.limits["sd_spot_f1"])
    res.check("spots spanning more than one object", spanning, "==", 0, "{:.0f}")
    res.tables["stardist spots"] = table
    res.metrics = {r["scene"]: {k: v for k, v in r.items() if k != "scene"} for r in rows}
    res.evidence.append(
        f"StarDist 2D_versatile_fluo on {len(rows)} scenes ({table['spots'].sum()} spots): mean F1 "
        f"{table['F1 scale 1'].mean():.3f} at scale 1, {table['F1 scale 2'].mean():.3f} at scale 2.")


@check("VV-SEC-06")
def _inclusion_links(ctx, res):
    from .._measure import measure_block

    spanning = disagree = wrong_parent = wrong_count = n = 0
    for _, _, sc, out in _inclusion_runs():
        for found, single in out.values():
            n += int(single.max())
            for i in range(1, int(single.max()) + 1):
                if len(np.unique(sc.cells[single == i])) != 1:
                    spanning += 1
            disagree += int(np.sum(found != np.where(single > 0, sc.cells, 0)))
            per = measure_block(single, parents=sc.cells)
            for label, parent in zip(per["label"], per["parent"]):
                inside = np.unique(sc.cells[single == label])
                wrong_parent += int(len(inside) != 1 or inside[0] != parent)
            objects = measure_block(found, inclusions=True, inclusion_labels=single)
            for label, count in zip(objects["label"], objects["inclusions"]):
                independent = len(set(single[(found == label) & (single > 0)].tolist()))
                wrong_count += int(count != independent)
    res.check("inclusions spanning more than one object", spanning, "==", 0, "{:.0f}")
    res.check("pixels where the two layers disagree", disagree, "==", 0, "{:.0f}")
    res.check("inclusions with a wrong 'parent'", wrong_parent, "==", 0, "{:.0f}")
    res.check("objects with a wrong 'inclusions' count", wrong_count, "==", 0, "{:.0f}")
    res.metrics = {"inclusions checked": n}
    res.evidence.append(
        f"{n} inclusions from the VV-SEC-05 scenes (every split method): each lies in one object, the "
        f"layer numbered by object matches them pixel for pixel, and the measurements' parent and "
        f"inclusions columns match an independent count.")


# ---- processing: stack registration -----------------------------------------------------------


def _reg_residual(scene, k, t, ref=0, t_ref=None, border=20):
    """RMS distance (pixels of the sample) between what the registered frame k and the
    (registered) reference frame read at each pixel, from the scene's truth."""
    shape = scene.frames.shape[1:]
    n = len(shape)
    coords = np.indices(shape).astype(float)
    sl = (slice(None),) + tuple(slice(border, -border) if i >= n - 2 else slice(2, -2) for i in range(n))
    coords = coords[sl]

    def reads(tr):
        if tr is None:
            return coords
        read = coords + (tr.flow[sl] if tr.flow is not None else 0)
        return np.tensordot(tr.matrix[:n, :n], read, axes=1) + tr.matrix[:n, n].reshape((n,) + (1,) * n)

    d = scene.source(k, reads(t)) - scene.source(ref, reads(t_ref))
    return float(np.sqrt(np.mean(np.sum(d ** 2, axis=0))))


def _reg_series(scene, model="translation", reference="first", smooth=0.0):
    from .._processing import registration as R

    spacing = scene.spacing[1:] if scene.along == "Z" else scene.spacing
    return R.register_frames(scene.frames, model, reference, spacing=spacing, smooth=smooth)


@check("VV-MEAS-06")
def _inclusion_summary(ctx, res):
    from .. import _measure

    worst, wrong, n_obj = 0.0, 0, 0
    for ndim, seeds in INCLUSION_SCENES.items():
        for seed in seeds[:2]:
            sc = synth.inclusion_scene(ndim, seed)
            sp = np.asarray(sc.spacing)
            voxel = float(np.prod(sp))
            image = sc.image.astype(np.float64)
            cells = _measure.measure_block(sc.cells, {"img": image}, sc.spacing)
            spots = _measure.measure_block(sc.spots, {"img": image}, sc.spacing, parents=sc.cells)
            out = _measure.summarise_inclusions(cells, spots, "spots").set_index("label")
            kind = "volume" if ndim == 3 else "area"
            unit = "(µm³)" if ndim == 3 else "(µm²)"
            for cell in range(1, int(sc.cells.max()) + 1):
                n_obj += 1
                mine = [s for s, p in sc.parent.items() if p == cell and (sc.spots == s).any()]
                wrong += int(out.loc[cell, "spots count"] != len(mine))
                if not mine:
                    continue
                sizes = np.array([(sc.spots == s).sum() * voxel for s in mine])
                means = np.array([image[sc.spots == s].mean() for s in mine])
                sums = np.array([image[sc.spots == s].sum() for s in mine])
                expected = {f"spots mean {kind} {unit}": sizes.mean(), f"spots median {kind} {unit}": np.median(sizes),
                            f"spots total {kind} {unit}": sizes.sum(),
                            f"spots {kind} fraction": sizes.sum() / ((sc.cells == cell).sum() * voxel),
                            "spots img mean": means.mean(), "spots img total": sums.sum()}
                if len(mine) > 1:
                    expected[f"spots sd {kind} {unit}"] = sizes.std(ddof=1)
                for col, value in expected.items():
                    worst = max(worst, abs(out.loc[cell, col] - value) / max(abs(value), 1e-12))
    res.check("largest relative difference", worst, "<=", ctx.limits["exact_rel"])
    res.check("objects with a wrong count", wrong, "==", 0, "{:.0f}")
    res.metrics = {"objects": n_obj, "largest relative difference": worst}
    res.evidence.append(f"{n_obj} cells of 4 synthetic scenes (2D and 3D): the inclusion summaries match a direct "
                        f"calculation from the arrays (largest relative difference {worst:.1e}); every count is right.")


@check("VV-PROC-01")
def _pipeline_order(ctx, res):
    from .._processing import Pipeline, Stack

    sc = synth.motion_scene(ndim=3, n=3, seed=11, max_shift=6)
    data = sc.frames.copy()
    stack = Stack({"A": data}, "TZYX", dict(zip("ZYX", sc.spacing)))
    pipe = Pipeline()
    pipe.add("registration")
    pipe.add("registration", {"axis": "Z (planes)", "reference": "Previous frame (cumulative)"})
    result = pipe.run(stack)
    first = Pipeline([pipe.steps[0]]).run(stack)
    by_hand = Pipeline([pipe.steps[1]]).run(first.stack)
    diff = float(np.nanmax(np.abs(result.stack.channels["A"] - by_hand.stack.channels["A"])))
    pipe.steps[1].enabled = False
    skipped = pipe.run(stack)
    diff_skip = float(np.nanmax(np.abs(skipped.stack.channels["A"] - first.stack.channels["A"])))
    recorded = [(s["key"], s["params"]["axis"]) for s in result.steps]
    res.check("pipeline result vs the steps by hand (largest difference)", diff, "==", 0.0)
    res.check("second step disabled vs the first step alone (largest difference)", diff_skip, "==", 0.0)
    res.check("input voxels changed", int(np.sum(data != sc.frames)), "==", 0, "{:.0f}")
    res.check("steps recorded in order with their settings",
              recorded == [("registration", "T (time points)"), ("registration", "Z (planes)")], "is", True)
    res.evidence.append(
        f"A pipeline of registration along T then along Z on a {sc.frames.shape} time-lapse gives exactly "
        f"what the two steps give one after the other (largest difference {diff:g}); with the second step "
        f"disabled it equals the first step alone; the input is unchanged, and both steps are recorded.")


@check("VV-PROC-02")
def _reg_shifts(ctx, res):
    rows = []
    groups = {"2D SNR 8": [], "2D SNR 4": [], "3D": [], "Z": []}
    for seed in range(4):
        for snr, name, smooth in ((8.0, "2D SNR 8", 0.0), (4.0, "2D SNR 4", 0.5)):
            sc = synth.motion_scene(seed=seed, snr=snr)
            tr = _reg_series(sc, smooth=smooth)
            r = [_reg_residual(sc, k, t) for k, t in enumerate(tr)][1:]
            groups[name] += r
            rows.append({"scene": f"{name} seed {seed}", "frames": len(tr), "mean residual (px)": np.mean(r),
                         "largest residual (px)": np.max(r), "largest shift (px)": max(
                             np.hypot(*t["shift"]) for t in sc.truth)})
    for seed in range(2):
        sc = synth.motion_scene(ndim=3, n=4, seed=seed)
        tr = _reg_series(sc)
        r = [_reg_residual(sc, k, t) for k, t in enumerate(tr)][1:]
        groups["3D"] += r
        rows.append({"scene": f"3D seed {seed}", "frames": len(tr), "mean residual (px)": np.mean(r),
                     "largest residual (px)": np.max(r), "largest shift (px)": max(
                         np.linalg.norm(t["shift"]) for t in sc.truth)})
        sz = synth.motion_scene(along="Z", seed=seed)
        tz = _reg_series(sz, reference="previous")
        r = [_reg_residual(sz, k, tz[k], ref=k - 1, t_ref=tz[k - 1]) for k in range(1, len(tz))]
        drift = _reg_residual(sz, len(tz) - 1, tz[-1], ref=0, t_ref=tz[0])
        groups["Z"] += r
        rows.append({"scene": f"Z planes seed {seed}", "frames": len(tz), "mean residual (px)": np.mean(r),
                     "largest residual (px)": np.max(r), "largest shift (px)": max(
                         np.hypot(*t["shift"]) for t in sz.truth), "last plane vs first (px)": drift})
    res.check("2D, SNR 8: mean residual (px)", np.mean(groups["2D SNR 8"]), "<=", ctx.limits["reg_rms_snr8"])
    res.check("2D, SNR 4: mean residual (px)", np.mean(groups["2D SNR 4"]), "<=", ctx.limits["reg_rms_snr4"])
    res.check("3D: mean residual (px)", np.mean(groups["3D"]), "<=", ctx.limits["reg_rms_3d"])
    res.check("along Z: mean residual between neighbouring planes (px)", np.mean(groups["Z"]), "<=",
              ctx.limits["reg_z_step"])
    table = pd.DataFrame(rows)
    res.tables["registration"] = table
    res.metrics = {k: {"mean": float(np.mean(v)), "max": float(np.max(v))} for k, v in groups.items()}
    sc = synth.motion_scene(seed=0)
    tr = _reg_series(sc)
    from .._processing import registration as R

    res.figures.append(("Frame 5 of a 2D scene over the first frame, before (left) and after (right)",
                        _overlay_figure(sc.frames[0], sc.frames[5], R.warp(sc.frames[5], tr[5]))))
    res.evidence.append(
        "Residual movement after registration (RMS, pixels): " + "; ".join(
            f"{k} mean {np.mean(v):.3f}, largest {np.max(v):.3f}" for k, v in groups.items()) +
        ". Along Z each plane is registered to the one before, so small errors add up over the stack "
        "(the last plane vs the first is in the table).")


def _overlay_figure(reference, before, after, titles=("before", "after")):
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    for ax, img, title in ((axes[0], before, titles[0]), (axes[1], after, titles[1])):
        lo, hi = np.nanpercentile(reference, (1, 99.5))
        rgb = np.zeros(reference.shape + (3,))
        rgb[..., 0] = np.clip((np.nan_to_num(img) - lo) / (hi - lo), 0, 1)
        rgb[..., 1] = np.clip((reference - lo) / (hi - lo), 0, 1)
        ax.imshow(rgb)
        ax.set_axis_off()
        ax.set_title(f"{title}: frame (magenta) on reference (green)", fontsize=8)
        rgb[..., 2] = rgb[..., 0]
    return _png(fig)


@check("VV-PROC-03")
def _reg_rotation(ctx, res):
    angles, resid, rows = [], [], []
    for ndim, seeds, max_angle, n in ((2, (0, 1, 2), 10.0, 6), (3, (0,), 6.0, 4)):
        for seed in seeds:
            sc = synth.motion_scene(ndim=ndim, seed=seed, max_angle=max_angle, n=n)
            tr = _reg_series(sc, "rigid")
            for k in range(1, len(tr)):
                err = abs(tr[k].angle - sc.truth[k]["angle"])  # the scene measures angles the other way
                r = _reg_residual(sc, k, tr[k])
                angles.append(err)
                resid.append(r)
                rows.append({"scene": f"{ndim}D seed {seed}", "frame": k, "true rotation (°)": sc.truth[k]["angle"],
                             "rotation error (°)": err, "residual (px)": r})
    res.check("largest rotation error (°)", max(angles), "<=", ctx.limits["reg_angle_deg"])
    res.check("mean residual (px)", np.mean(resid), "<=", ctx.limits["reg_rms_rigid"])
    res.tables["rotation"] = pd.DataFrame(rows)
    res.metrics = {"largest rotation error": max(angles), "mean residual": float(np.mean(resid))}
    res.evidence.append(
        f"{len(rows)} rotated frames (up to ±10° in 2D, ±6° in 3D, with shifts): rotation error at most "
        f"{max(angles):.3f}°, mean residual {np.mean(resid):.3f} px.")


@check("VV-PROC-04")
def _reg_channels(ctx, res):
    from .._processing import Pipeline, Stack
    from .._processing import registration as R

    sc = synth.motion_scene(seed=12, n=4)
    other = synth.motion_scene(seed=13, n=4).frames  # a different image as the second channel
    pipe = Pipeline()
    pipe.add("registration")
    result = pipe.run(Stack({"A": sc.frames, "B": other}, "TYX", {"Y": 0.5, "X": 0.5}, reference="A"))
    records = result.steps[0]["records"]
    by_hand = np.stack([R.warp(f, R.Transform(np.asarray(r["matrix"]))) for f, r in zip(other, records)])
    diff = float(np.max(np.abs(by_hand - result.stack.channels["B"])))
    still = np.repeat(sc.frames[:1], 4, axis=0)
    shifts = [np.hypot(*t.shift) for t in R.register_frames(still, "translation", "first")]
    labels = np.zeros(sc.frames.shape, np.uint16)
    rng = np.random.default_rng(0)
    for i in range(1, 30):
        y, x = rng.integers(25, 135, 2)
        labels[:, y:y + 8, x:x + 8] = i
    moved = R.apply_records(labels, "TYX", records, "T", labels=True)
    new = len(set(np.unique(moved)) - set(np.unique(labels)))
    sizes = [np.bincount(f.ravel(), minlength=30)[1:] for f in (labels[1], moved[1])]
    keep = sizes[1] > 0
    size_change = float(np.max(np.abs(sizes[1][keep] / sizes[0][keep] - 1))) if keep.any() else 1.0
    res.check("second channel vs the transforms applied by hand (largest difference)", diff, "==", 0.0)
    res.check("identical frames: largest shift found (px)", max(shifts), "<=", ctx.limits["reg_identity_px"])
    res.check("labels moved: new label numbers", new, "==", 0, "{:.0f}")
    res.check("labels moved: largest change in a label's size", size_change, "<=", 0.10)
    res.evidence.append(
        f"The second channel was moved exactly as the reference channel's transforms say (largest "
        f"difference {diff:g}); identical frames gave shifts of at most {max(shifts):.3f} px; labels moved "
        f"by the records keep their numbers (sizes within {size_change:.0%}).")


@check("VV-PROC-05")
def _reg_deformation(ctx, res):
    from .._processing import registration as R

    rows = []
    affine, rigid_z, nonrigid, rigid_w = [], [], [], []
    for seed in range(3):
        sc = synth.motion_scene(seed=seed, n=5, max_shift=8, max_angle=4, max_zoom=0.04)
        a, r = _reg_series(sc, "affine"), _reg_series(sc, "rigid")
        for k in range(1, 5):
            affine.append(_reg_residual(sc, k, a[k]))
            rigid_z.append(_reg_residual(sc, k, r[k]))
            rows.append({"test": "affine", "scene": f"2D seed {seed}", "frame": k, "zoom": sc.truth[k]["zoom"],
                         "residual (px)": affine[-1], "rigid only (px)": rigid_z[-1]})
    scenes = [synth.motion_scene(seed=seed, n=5, max_shift=8, warp=3) for seed in range(3)]
    scenes.append(synth.motion_scene(ndim=3, seed=0, n=3, max_shift=6, warp=3))
    for sc in scenes:
        nr, r = _reg_series(sc, "nonrigid"), _reg_series(sc, "rigid")
        for k in range(1, len(nr)):
            nonrigid.append(_reg_residual(sc, k, nr[k]))
            rigid_w.append(_reg_residual(sc, k, r[k]))
            rows.append({"test": "non-rigid", "scene": f"{sc.frames.ndim - 1}D", "frame": k,
                         "warp (px)": sc.truth[k]["warp"], "residual (px)": nonrigid[-1],
                         "rigid only (px)": rigid_w[-1]})
    res.check("affine: mean residual (px)", np.mean(affine), "<=", ctx.limits["reg_rms_affine"])
    res.check("non-rigid: mean residual (px)", np.mean(nonrigid), "<=", ctx.limits["reg_rms_nonrigid"])
    res.check("non-rigid / rigid-only residual", np.mean(nonrigid) / np.mean(rigid_w), "<=",
              ctx.limits["reg_nonrigid_share"])
    res.tables["deformation"] = pd.DataFrame(rows)
    res.metrics = {"affine": float(np.mean(affine)), "rigid on zoomed": float(np.mean(rigid_z)),
                   "non-rigid": float(np.mean(nonrigid)), "rigid on warped": float(np.mean(rigid_w))}
    sc = scenes[0]
    nr = _reg_series(sc, "nonrigid")
    rg = _reg_series(sc, "rigid")
    res.figures.append(("A warped frame on the first frame: rigid only (left), non-rigid (right)",
                        _overlay_figure(sc.frames[0], R.warp(sc.frames[3], rg[3]), R.warp(sc.frames[3], nr[3]),
                                        ("rigid only", "non-rigid"))))
    res.evidence.append(
        f"Magnified frames: affine leaves {np.mean(affine):.3f} px (rigid alone {np.mean(rigid_z):.3f}). "
        f"Warped frames (up to 3 px): non-rigid leaves {np.mean(nonrigid):.3f} px (rigid alone "
        f"{np.mean(rigid_w):.3f}), in 2D and 3D.")


@check("VV-PROC-08")
def _reg_server(ctx, res):
    import tempfile
    import threading

    from .._process import wait
    from .._processing import Pipeline, Stack
    from .._remote import RemoteProcess
    from .._server import CellposeServer, Users, make_http_server

    frames = synth.motion_scene(seed=14, n=3, size=96, max_shift=6).frames
    data = np.stack([frames, np.roll(frames, 5, axis=-1)])  # two positions
    stack = Stack({"GFP": data, "DAPI": (data * 2).astype(np.float32)}, "PTYX", {"Y": 0.5, "X": 0.5}, "GFP")
    pipe = Pipeline()
    pipe.add("registration", {"model": "Rigid (translation + rotation)"})
    local = pipe.run(stack)
    with tempfile.TemporaryDirectory() as tmp:
        users = Users(Path(tmp) / "users.json")
        token = users.add("vv")
        app = CellposeServer(users, gpu=False, model_names=lambda: [], prepare=lambda name: iter(()))
        httpd = make_http_server(app, "127.0.0.1", 0)
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            client = RemoteProcess(f"http://127.0.0.1:{httpd.server_address[1]}", token, name="local server")
            uploads = []
            post = client._request

            def counting(method, path, *a, **kw):
                if method == "POST":
                    uploads.append(path)
                return post(method, path, *a, **kw)

            client._request = counting
            remote_stack, steps = wait(client.process(stack, pipe), timeout=600)
        finally:
            httpd.shutdown()
            httpd.server_close()
            app.close()
    diff = max(float(np.max(np.abs(remote_stack.channels[n] - local.stack.channels[n]))) for n in stack.channels)
    key = lambda r: (r["P"], r["T"])  # noqa: E731
    same = sorted(steps[0]["records"], key=key) == sorted(local.steps[0]["records"], key=key)
    res.check("largest difference between the images", diff, "==", 0.0)
    res.check("records identical", same, "is", True)
    res.check("uploads (one per position)", len(uploads), "==", 2, "{:.0f}")
    res.evidence.append(
        f"A rigid registration of a two-channel, two-position time-lapse {data.shape} run on an "
        f"ibif-napari-server gave exactly the local result (largest difference {diff:g}) and the same "
        f"records, in {len(uploads)} uploads (one per position).")


@check("VV-PROC-06")
def _reg_tracks(ctx, res):
    from .. import _classic
    from .._processing import registration as R

    spec = synth.SceneSpec("drift", shape=(300, 300), spacing=(0.5, 0.5), n_objects=40, seed=21, snr=12)
    scene = synth.generate(spec)
    rng = np.random.default_rng(21)
    size, n = 256, 8
    walk = np.vstack([[0, 0], np.cumsum(rng.integers(-4, 5, (n - 1, 2)), axis=0)])
    walk = np.clip(walk, -12, 12)
    ideal = scene.ideal["nuclei"] * spec.peak + spec.background
    frames = []
    for dy, dx in walk:  # the field moves by (dy, dx): content moves the other way
        y0, x0 = 22 + dy, 22 + dx
        frames.append(ideal[y0:y0 + size, x0:x0 + size] + rng.normal(0, scene.noise_sigma, (size, size)))
    frames = np.stack(frames).astype(np.float32)
    transforms = R.register_frames(frames, "translation", "first", spacing=spec.spacing)
    registered = np.stack([R.warp(f, t, fill="nan") for f, t in zip(frames, transforms)])

    def centroids(img):
        img = np.nan_to_num(img, nan=float(np.nanmin(img)))
        labels, _ = _classic.segment(img, spec.spacing)
        ids = np.arange(1, labels.max() + 1)
        return np.asarray(ndi.center_of_mass(np.ones(labels.shape), labels, ids)).reshape(-1, 2)

    def tracks(series, offsets):
        """RMS movement of the first frame's nuclei (away from the edges) over the frames,
        and the share of them found again (within 4 px of where they should be: moved by
        the drift before registration, in place after)."""
        first = centroids(series[0])
        first = first[np.all((first > 30) & (first < size - 30), axis=1)]
        moves, found = [], []
        for k in range(1, len(series)):
            c = centroids(series[k])
            expected = first - offsets[k]  # where each nucleus should be in frame k
            d = np.linalg.norm(c[None, :, :] - expected[:, None, :], axis=2)
            j = d.argmin(axis=1)
            ok = d[np.arange(len(first)), j] < 4
            moves.append(np.linalg.norm(c[j[ok]] - first[ok], axis=1))
            found.append(ok.mean())
        return float(np.sqrt(np.mean(np.concatenate(moves) ** 2))), len(first), np.asarray(found)

    before, n_before, found_before = tracks(frames, walk)
    after, _, found_after = tracks(registered, np.zeros_like(walk))
    removed = 1 - after / before if before else 0.0
    res.check("share of the track jitter removed", removed, ">=", ctx.limits["reg_jitter_cut"])
    res.check("nuclei found again in every frame: before minus after", float(found_before.mean() - found_after.mean()),
              "<=", 0.05)
    res.metrics = {"jitter before (px)": before, "jitter after (px)": after, "nuclei tracked": n_before}
    res.tables["tracks"] = pd.DataFrame({"T": range(1, n), "drift Y (px)": walk[1:, 0], "drift X (px)": walk[1:, 1],
                                         "found again before": found_before, "found again after": found_after})
    res.evidence.append(
        f"{n_before} nuclei tracked over {n} time points of a field drifting by up to "
        f"{np.abs(walk).max()} px: their positions moved by {before:.2f} px RMS before registration and "
        f"{after:.2f} px after ({removed:.0%} of the jitter removed).")


@check("VV-PROC-07")
def _reg_intensity(ctx, res):
    worst = 0.0
    for seed in range(4):
        sc = synth.motion_scene(seed=seed)
        from .._processing import registration as R

        tr = _reg_series(sc)
        m = int(np.ceil(max(np.abs(np.asarray(t["shift"])).max() for t in sc.truth))) + 2
        inner = (slice(m, -m), slice(m, -m))
        ref = float(np.mean(sc.frames[0][inner]))
        for k in range(1, len(tr)):
            out = R.warp(sc.frames[k], tr[k], order=1)
            worst = max(worst, abs(float(np.mean(out[inner])) / ref - 1))
    res.check("largest relative difference in mean intensity", worst, "<=", ctx.limits["reg_intensity_rel"])
    res.metrics = {"largest relative difference": worst}
    res.evidence.append(f"Mean intensity of the field after registration is within {worst:.2%} of the "
                        f"reference frame's (28 frames, linear interpolation).")


# ---- illumination ----------------------------------------------------------------------------


def _shaded_scene(n, dense, seed, size=512, offset=100.0, even=False):
    """`n` fields of cells (sparse, or packed as in tissue) of random brightness, under one
    shading pattern, with Poisson and read noise: (images, truth, shading, cells per field)."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    y, x = np.mgrid[:size, :size] / (size - 1)
    cy, cx = rng.uniform(0.35, 0.65, 2)
    shade = np.ones((size, size)) if even else 1 - 0.9 * ((y - cy) ** 2 + (x - cx) ** 2)
    shade = shade / shade.mean()
    images, truths, cells = [], [], []
    for _ in range(n):
        im = np.zeros((size, size), np.float32)
        spots = np.c_[rng.uniform(0, size, (900 if dense else 60, 2)), rng.uniform(9, 14, 900 if dense else 60)]
        level = rng.uniform(300, 900, len(spots))
        for (py, px, r), a in zip(spots, level):
            y0, x0 = max(0, int(py) - 16), max(0, int(px) - 16)
            box = np.s_[y0:int(py) + 17, x0:int(px) + 17]
            yy, xx = np.ogrid[y0:min(size, int(py) + 17), x0:min(size, int(px) + 17)]
            im[box] = np.maximum(im[box], a * (np.hypot(yy - py, xx - px) < r))
        truth = gaussian_filter(im, 1.5) + 150
        truths.append(truth)
        images.append(rng.poisson(truth * shade) + rng.normal(offset, 3, truth.shape))
        cells.append(spots)
    return np.array(images, np.float32), np.array(truths), shade, cells


def _illumination(images, **params):
    from .._processing import Pipeline, PipelineStep, Stack

    pipe = Pipeline([PipelineStep("illumination", {"offset": 100.0, **params})])
    result = pipe.run(Stack({"A": images}, "TYX"))
    return result.stack.channels["A"], result.steps[0]["records"][0]


def _rms(got, truth):
    r = got / truth
    return float(np.sqrt(np.mean((r / r.mean() - 1) ** 2)))


# ---- spectral unmixing -------------------------------------------------------------------------

_FILTERS = np.array([[1, 0.08, 0, 0], [0.35, 1, 0.12, 0], [0.05, 0.4, 1, 0.1], [0, 0.05, 0.3, 1]])
_BANDS = [420.0 + 9 * i for i in range(32)]


def _spectra(kind):
    """(mixing matrix, wavelengths or None): 4 dyes in 4 filter channels, or in 32 bands."""
    if kind == "filters":
        return _FILTERS, None
    nm = np.array(_BANDS)[:, None]
    peaks, blue, red = np.array([455, 520, 580, 645.0]), 14.0, 32.0  # a steep blue side, a red tail
    m = np.exp(-0.5 * ((nm - peaks) / np.where(nm < peaks, blue, red)) ** 2)
    return m / m.max(0), _BANDS


def _dye_scene(seed, dyes=4, size=256):
    """Amounts (dyes, Y, X): cells with one or two of the dyes, on nothing."""
    from scipy.ndimage import gaussian_filter

    rng = np.random.default_rng(seed)
    x = np.zeros((dyes, size, size))
    yy, xx = np.ogrid[:size, :size]
    for k in range(dyes):
        for _ in range(14):
            cy, cx = rng.uniform(0, size, 2)
            x[k][np.hypot(yy - cy, xx - cx) < rng.uniform(8, 16)] = rng.uniform(0.4, 1)
    return np.stack([gaussian_filter(p, 1.5) for p in x])


def _mixture(m, x, photons, seed, offset=100.0):
    """Poisson counts: `photons` in a dye's brightest channel where it is at 1; and the offset."""
    return (np.random.default_rng(seed).poisson(np.tensordot(m, x * photons, 1)) + offset).astype(np.uint16)


def _unmix(images, m, nm, **params):
    from .._processing import Pipeline, PipelineStep, Stack
    from .._processing.unmixing import make_matrix

    names = [f"c{i}" for i in range(len(images))]
    matrix = make_matrix(names, [f"dye {i}" for i in range(m.shape[1])], m, nm, nm is not None)
    pipe = Pipeline([PipelineStep("unmixing", {"offset": 100.0, "matrix": matrix, "gpu": False, **params})])
    return np.stack(list(pipe.run(Stack(dict(zip(names, images)), "YX")).stack.channels.values()))


def _amount_error(got, truth):
    """RMS error of the amounts relative to their RMS (worst dye)."""
    return float(max(np.sqrt(((g - t) ** 2).mean() / (t ** 2).mean()) for g, t in zip(got, truth)))


def _spectral_angle(got, truth):
    """Largest angle between a found and a true spectrum, in degrees."""
    c = (got * truth).sum(0) / np.linalg.norm(got, axis=0) / np.linalg.norm(truth, axis=0)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))).max())


@check("VV-UNM-01")
def _unm_solvers(ctx, res):
    from .._processing.unmixing import LEAST_SQUARES, POISSON

    rows = []
    for kind in ("filters", "lambda"):
        m, nm = _spectra(kind)
        for photons in (1000, 100):
            err = {POISSON: [], LEAST_SQUARES: [], "bleed": [], "none": []}
            for seed in range(3):
                x = _dye_scene(seed)
                y = _mixture(m, x, photons, seed)
                for method in (POISSON, LEAST_SQUARES):
                    got = _unmix(y, m, nm, method=method)
                    err[method].append(_amount_error(got, x * photons))
                    if method == POISSON:
                        # What is read in a dye's image where only other dyes are.
                        others = x.sum(0) - x
                        err["bleed"].append(max(
                            float(g[(t < 1e-3) & (o > 0.4)].mean() / photons) for g, t, o in zip(got, x, others)))
                peaks = m.argmax(0)
                err["none"].append(_amount_error(y[peaks] - 100.0, x * photons))
            row = {"data": kind, "photons": photons, "error, not unmixed": max(err["none"]),
                   "error, least squares": max(err[LEAST_SQUARES]), "error, Poisson": max(err[POISSON]),
                   "bleed-through left": max(err["bleed"])}
            rows.append(row)
            res.check(f"{kind}, {photons} photons: error of the amounts", row["error, Poisson"], "<=",
                      ctx.limits[f"unm_error_{photons}"])
            res.check(f"{kind}, {photons} photons: bleed-through left", row["bleed-through left"], "<=",
                      ctx.limits[f"unm_bleed_{photons}"])
            res.check(f"{kind}, {photons} photons: Poisson / least squares error",
                      row["error, Poisson"] / row["error, least squares"], "<=", 1.0)
    res.tables["unmixing"] = pd.DataFrame(rows)
    res.evidence.append("RMS error of the amounts, worst dye of 3 seeds: " + "; ".join(
        f"{r['data']}, {r['photons']} photons {r['error, not unmixed']:.0%} before, {r['error, least squares']:.1%} "
        f"least squares, {r['error, Poisson']:.1%} Poisson" for r in rows) + ".")


@check("VV-UNM-02")
def _unm_controls(ctx, res):
    from .._processing.unmixing import reference

    for kind in ("filters", "lambda"):
        m, nm = _spectra(kind)
        found = []
        for k in range(m.shape[1]):
            only = np.zeros((m.shape[1], 256, 256))
            only[k] = _dye_scene(10 + k)[k]
            found.append(reference(list(_mixture(m, only, 1000, k)))[0])
        found = np.array(found).T
        worst = float(np.abs(found - m).max())
        x = _dye_scene(0)
        y = _mixture(m, x, 1000, 0)
        extra = _amount_error(_unmix(y, found, nm), x * 1000) - _amount_error(_unmix(y, m, nm), x * 1000)
        res.check(f"{kind}: largest error of a spectrum", worst, "<=", ctx.limits["unm_control"])
        res.check(f"{kind}: error added to the amounts", extra, "<=", ctx.limits["unm_control_added"])
        res.evidence.append(f"{kind}: spectra from four controls are within {worst:.3f} of the true ones (1 is a dye's "
                            f"brightest channel); using them adds {extra:.2%} to the error of the amounts.")


@check("VV-UNM-03")
def _unm_blind(ctx, res):
    from .._processing.unmixing import estimate

    rows = []
    for kind in ("filters", "lambda"):
        m, nm = _spectra(kind)
        for photons in (1000, 100):
            angles, errors = [], []
            for seed in range(3):
                x = _dye_scene(seed)
                y = _mixture(m, x, photons, seed)
                found = estimate(list(y), m.shape[1], 100.0)
                angles.append(_spectral_angle(found, m))
                errors.append(_amount_error(_unmix(y, found, nm), x * photons))
            rows.append({"data": kind, "photons": photons, "angle (degrees)": max(angles), "error": max(errors)})
            res.check(f"{kind}, {photons} photons: largest angle to a true spectrum", max(angles), "<=",
                      ctx.limits[f"unm_angle_{photons}"])
            res.check(f"{kind}, {photons} photons: error of the amounts", max(errors), "<=",
                      ctx.limits[f"unm_blind_{photons}"])
    res.tables["without controls"] = pd.DataFrame(rows)
    res.evidence.append("Spectra estimated from the mixed image alone (worst dye of 3 seeds): " + "; ".join(
        f"{r['data']}, {r['photons']} photons {r['angle (degrees)']:.1f}° from the true ones, amounts within "
        f"{r['error']:.1%}" for r in rows) + ".")


@check("VV-ILL-01")
def _ill_shading(ctx, res):
    from .._processing.illumination import expand

    rows = []
    for name, dense in (("sparse cells", False), ("packed cells", True)):
        for n in (10, 30):
            left, before = [], []
            for seed in range(3):
                images, _, shade, _ = _shaded_scene(n, dense, seed)
                _, record = _illumination(images)
                left.append(_rms(expand(record["field"]["flat"], shade.shape), shade))
                before.append(_rms(np.ones_like(shade), shade))
            rows.append({"scene": name, "images": n, "uneven before": np.mean(before), "left after": max(left)})
            res.check(f"{name}, {n} images: shading left", max(left), "<=",
                      ctx.limits["ill_dense" if dense else "ill_sparse"])
    res.metrics = {f"{r['scene']}, {r['images']} images": r["left after"] for r in rows}
    res.evidence.append("RMS unevenness of the field, before and after (worst of 3 seeds): " + "; ".join(
        f"{r['scene']}, {r['images']} images {r['uneven before']:.1%} to {r['left after']:.1%}" for r in rows) + ".")


@check("VV-ILL-02")
def _ill_intensity(ctx, res):
    even, _, _, _ = _shaded_scene(20, False, 5, even=True)
    out, _ = _illumination(even)
    changed = _rms(out - 100 + 1000, even - 100 + 1000)  # + 1000: not ruled by noise near 0
    images, truth, shade, cells = _shaded_scene(20, False, 6)
    out, _ = _illumination(images)

    def readings(stack):
        got = []
        for im, tr, spots in zip(stack, truth, cells):
            for y, x, _ in spots:
                box = np.s_[max(0, int(y) - 3):int(y) + 4, max(0, int(x) - 3):int(x) + 4]
                got.append(float(np.mean(im[box] - 100) / np.mean(tr[box])))
        got = np.array(got)
        return got / got.mean()

    raw, fixed = readings(images), readings(out)
    # Z decay: 5 % per plane in a stack of cells
    rng = np.random.default_rng(7)
    gone = np.exp(-0.05 * np.arange(20))
    deep = rng.poisson(truth * gone[:, None, None]).astype(np.float32)
    from .._processing import Pipeline, Stack

    pipe = Pipeline.from_dict({"steps": [{"key": "illumination", "params": {"flatfield": False, "z_decay": True}}]})
    found = pipe.run(Stack({"A": deep}, "ZYX", {"Z": 1.0})).steps[0]["records"][0]["Z decay (1/µm)"][0]
    res.check("evenly lit images: RMS change", changed, "<=", ctx.limits["ill_even"])
    res.check("spread of the cells' brightness / truth after correction", float(fixed.std()), "<=",
              ctx.limits["ill_cells"])
    res.check("Z decay of 0.05 per µm: error", abs(found - 0.05), "<=", ctx.limits["ill_decay"])
    res.metrics = {"even images": changed, "cells before": float(raw.std()), "cells after": float(fixed.std()),
                   "Z decay": found}
    res.evidence.append(
        f"Evenly lit images change by {changed:.2%}. The cells' brightness relative to the truth spreads "
        f"by {raw.std():.1%} under the shading and {fixed.std():.1%} after correction. A Z decay of 0.05 per µm "
        f"is found as {found:.3f}.")


# ---- deconvolution ---------------------------------------------------------------------------


DEC_CASES = (("60× / 1.4 oil", (0.2, 0.065, 0.065)), ("20× / 0.75 air", (0.8, 0.2, 0.2)))


def _bead_scene(objective, modality, spacing, snr, seed=0):
    """A lattice of point beads of random brightness, blurred with the model PSF (sample
    index 1.45) with Poisson noise at a peak SNR: (image, psf, points, brightness, half box)."""
    from .._restoration import psf as P

    kw = dict(modality=modality, sample=1.45, emission=520.0)
    if modality == "spinning disk":
        kw.update(disk_pinhole_um=P.DISK_PINHOLE_UM, crosstalk=P.disk_crosstalk())
    o = P.optics_for(objective, **kw)
    widths = P.fwhm(P.compute(spacing, o), spacing)
    step_z = int(np.ceil(4 * widths[0] / spacing[0]))
    step_xy = int(np.ceil(6 * widths[1] / spacing[1]))
    shape = (4 * step_z, 7 * step_xy, 7 * step_xy)
    rng = np.random.default_rng(seed)
    truth = np.zeros(shape, np.float32)
    points, bright = [], []
    for z in range(step_z, shape[0] - step_z + 1, step_z):
        for y in range(step_xy, shape[1] - step_xy + 1, step_xy):
            for x in range(step_xy, shape[2] - step_xy + 1, step_xy):
                b = rng.uniform(500, 2000)
                truth[z, y, x] = b
                points.append((z, y, x))
                bright.append(b)
    h = P.compute(spacing, o, max_shape=shape)
    from scipy.signal import fftconvolve

    img = np.clip(fftconvolve(truth, h, mode="same"), 0, None)
    scale = snr ** 2 / img.max()
    noisy = (rng.poisson(img * scale) / scale).astype(np.float32)
    return noisy, h, points, np.array(bright), (step_z // 2, step_xy // 2, step_xy // 2)


def _bead_stats(img, points, bright, spacing, half):
    from .._restoration import psf as P

    widths, ratio = [], []
    for p, b in zip(points, bright):
        box = tuple(slice(c - h, c + h + 1) for c, h in zip(p, half))
        widths.append(P.fwhm(img[box], spacing))
        ratio.append(img[box].sum() / b)
    ratio = np.array(ratio)
    return np.median(widths, axis=0), float(np.median(ratio)), float(ratio.std() / ratio.mean())


@check("VV-DEC-01")
def _dec_psf(ctx, res):
    import math

    from scipy import special

    from .._restoration import psf as P

    o = P.Optics(na=0.5, immersion=1.0, sample=1.0, emission=500, modality="widefield")
    r = np.linspace(0.0, 2.0, 81)
    got = P.field_intensity(r, [0.0], 500, o, apodize=False)[:, 0]
    v = 2 * math.pi / 0.5 * 0.5 * r
    with np.errstate(invalid="ignore", divide="ignore"):
        airy = np.where(v > 0, (special.j1(v) / v) ** 2, 0.25)
    airy_err = float(np.max(np.abs(got / got[0] - airy / airy[0])))
    n, na, lam = 1.515, 1.4, 520.0
    o = P.Optics(na=na, immersion=n, sample=n, emission=lam, modality="widefield")
    z = np.linspace(-1.5, 1.5, 61)
    got = P.field_intensity([0.0], z, lam, o, apodize=False)[0]
    k = 2 * math.pi / (lam / 1000)
    c0 = math.sqrt(n ** 2 - na ** 2)
    exact = []
    for zz in z:
        if abs(zz) < 1e-12:
            e = (n ** 2 - c0 ** 2) / 2
        else:
            a = k * zz
            f = (lambda c, a=a: np.exp(1j * a * c) * (c / (1j * a) + 1 / a ** 2))
            e = f(n) - f(c0)
        exact.append(abs(e / na ** 2) ** 2)
    exact = np.array(exact)
    axial_err = float(np.max(np.abs(got / got.max() - exact / exact.max())))
    sp = (0.1, 0.02, 0.02)
    wf = P.fwhm(P.compute(sp, P.Optics(na=1.4, emission=lam, modality="widefield"), shape=(5, 81, 81)), sp)[2]
    cf = P.fwhm(P.compute(sp, P.Optics(na=1.4, emission=lam, excitation=lam, pinhole=0.0, modality="confocal"),
                          shape=(5, 81, 81)), sp)[2]
    wf_rel = abs(wf / (0.51 * lam / 1000 / 1.4) - 1)
    cf_rel = abs(cf / (0.37 * lam / 1000 / 1.4) - 1)
    sp = (0.15, 0.04, 0.04)
    base = dict(na=1.4, emission=520, excitation=488)
    closed = P.compute(sp, P.Optics(modality="confocal", pinhole=0.0, **base), shape=(9, 61, 61))
    ex = P.compute(sp, P.Optics(modality="widefield", **{**base, "emission": 488}), shape=(9, 61, 61))
    em = P.compute(sp, P.Optics(modality="widefield", **base), shape=(9, 61, 61))
    prod = ex.astype(float) * em
    prod /= prod.sum()
    prod_err = float(np.abs(closed - prod).max() / prod.max())
    res.check("Airy pattern in focus: largest difference (of the peak)", airy_err, "<=", ctx.limits["dec_psf_closed"])
    res.check("on-axis intensity through focus: largest difference (of the peak)", axial_err, "<=",
              ctx.limits["dec_psf_closed"])
    res.check("widefield lateral FWHM vs 0.51 λ/NA", wf_rel, "<=", ctx.limits["dec_psf_textbook"])
    res.check("confocal (closed pinhole) lateral FWHM vs 0.37 λ/NA", cf_rel, "<=", ctx.limits["dec_psf_textbook"])
    res.check("closed pinhole vs excitation × emission (of the peak)", prod_err, "<=", 0.03)
    res.metrics = {"airy": airy_err, "on_axis": axial_err, "widefield_fwhm_um": wf, "confocal_fwhm_um": cf,
                   "closed_pinhole": prod_err}
    res.evidence.append(
        f"The model's field matches the Airy pattern to {airy_err:.1e} and the high-NA on-axis closed form "
        f"to {axial_err:.1e} of the peak. At 520 nm and NA 1.4 the lateral FWHM is {wf * 1000:.0f} nm "
        f"(widefield; textbook {0.51 * 520 / 1.4:.0f} nm) and {cf * 1000:.0f} nm (confocal, closed pinhole; "
        f"textbook {0.37 * 520 / 1.4:.0f} nm). The scalar model with aplanatic apodisation is expected to "
        f"differ from the vectorial one by a few per cent at NA 1.4.")


@check("VV-DEC-02")
def _dec_beads(ctx, res):
    from .. import _restoration as R

    be = R.backend(gpu=False)
    rows = []
    for objective, spacing in DEC_CASES:
        for modality in ("confocal", "spinning disk"):
            for snr in (10, 30):
                img, h, pts, bright, half = _bead_scene(objective, modality, spacing, snr)
                w0, f0, cv0 = _bead_stats(img, pts, bright, spacing, half)
                out = R.deconvolve(img, h, "richardson-lucy", be=be)
                w1, f1, cv1 = _bead_stats(out, pts, bright, spacing, half)
                rows.append({"objective": objective, "microscope": modality, "SNR": snr,
                             "lateral FWHM before (µm)": w0[2], "lateral FWHM after (µm)": w1[2],
                             "axial FWHM before (µm)": w0[0], "axial FWHM after (µm)": w1[0],
                             "lateral ratio": w1[2] / w0[2], "axial ratio": w1[0] / w0[0],
                             "bead intensity / truth": f1, "CV before": cv0, "CV after": cv1})
    t = pd.DataFrame(rows)
    res.tables["beads"] = t
    res.check("largest lateral FWHM after / before", t["lateral ratio"].max(), "<=", ctx.limits["dec_lateral"])
    res.check("largest axial FWHM after / before", t["axial ratio"].max(), "<=", ctx.limits["dec_axial"])
    res.check("largest |median bead intensity / truth - 1|", (t["bead intensity / truth"] - 1).abs().max(), "<=",
              ctx.limits["dec_flux"])
    res.check("cases whose intensity spread grew", int((t["CV after"] > t["CV before"] + 1e-9).sum()), "==", 0,
              "{:.0f}")
    res.metrics = {"lateral_ratio_max": float(t["lateral ratio"].max()), "axial_ratio_max": float(t["axial ratio"].max())}
    res.evidence.append(
        f"Over {len(t)} scenes (two objectives, confocal and spinning disk, SNR 10 and 30), Richardson–Lucy "
        f"with the default 20 iterations narrowed the beads to {t['lateral ratio'].min():.2f}–"
        f"{t['lateral ratio'].max():.2f} of their lateral and {t['axial ratio'].min():.2f}–"
        f"{t['axial ratio'].max():.2f} of their axial width, and kept the median bead intensity within "
        f"{(t['bead intensity / truth'] - 1).abs().max():.1%} of the truth. At 20× the pixels limit how "
        f"narrow a point can become.")


@check("VV-DEC-03")
def _dec_wb(ctx, res):
    from .. import _restoration as R

    be = R.backend(gpu=False)
    rows = []
    for modality in ("confocal", "spinning disk"):
        objective, spacing = DEC_CASES[0]
        img, h, pts, bright, half = _bead_scene(objective, modality, spacing, 30)
        wb = _bead_stats(R.deconvolve(img, h, "wiener-butterworth", 2, be=be), pts, bright, spacing, half)[0][2]
        needed = None
        for k in range(1, 41):
            lat = _bead_stats(R.deconvolve(img, h, "richardson-lucy", k, be=be), pts, bright, spacing, half)[0][2]
            if lat <= wb + 1e-9:
                needed = k
                break
        rows.append({"microscope": modality, "Wiener–Butterworth (2) lateral FWHM (µm)": wb,
                     "classic iterations needed": needed if needed is not None else 41})
    t = pd.DataFrame(rows)
    res.tables["iterations"] = t
    res.check("fewest classic iterations needed", t["classic iterations needed"].min(), ">=",
              ctx.limits["dec_wb_iterations"], "{:.0f}")
    res.evidence.append(
        "Classic Richardson–Lucy needed " + " and ".join(
            f"{r['classic iterations needed']} iterations ({r['microscope']})" for r in rows) +
        " to make the beads as narrow as Wiener–Butterworth does in 2. The gain is smaller than the "
        "tenfold reported for widefield and light-sheet data, where classic deconvolution needs many "
        "more iterations.")


@check("VV-DEC-04")
def _dec_tiles(ctx, res):
    from .. import _restoration as R

    objective, spacing = DEC_CASES[0]
    img, h, *_ = _bead_scene(objective, "confocal", spacing, 30, seed=3)
    be = R.backend(gpu=False)
    rows = []
    for method, limit in (("richardson-lucy", "dec_tile_rl"), ("wiener-butterworth", "dec_tile_wb")):
        whole = R.deconvolve(img, h, method, be=be, tile=0)
        tiled = R.deconvolve(img, h, method, be=be, tile=40)
        diff = float(np.abs(whole - tiled).max() / (whole.max() - whole.min()))
        rows.append({"comparison": f"tiled vs whole, {method}", "largest difference (relative)": diff})
        res.check(f"tiled vs whole, {method} (of the range)", diff, "<=", ctx.limits[limit], "{:.2e}")
    try:
        import torch  # noqa: F401
    except Exception:
        res.notes.append("PyTorch is not installed: the GPU code was not compared.")
    else:
        tb = R.backend(name="torch")
        for method in ("richardson-lucy", "wiener-butterworth"):
            a = R.deconvolve(img, h, method, be=be)
            b = R.deconvolve(img, h, method, be=tb)
            diff = float(np.abs(a - b).max() / a.max())
            rows.append({"comparison": f"PyTorch ({tb.label}) vs NumPy, {method}", "largest difference (relative)": diff})
            res.check(f"PyTorch ({tb.label}) vs NumPy, {method} (of the brightest voxel)", diff, "<=",
                      ctx.limits["dec_backend"], "{:.2e}")
    res.tables["agreement"] = pd.DataFrame(rows)
    res.evidence.append("; ".join(f"{r['comparison']}: {r['largest difference (relative)']:.1e}" for r in rows) + ".")


# ---- deep-learning deconvolution (VV-DL) ---------------------------------------------------------


def _dl_models():
    """The bundled models with their synthetic-data generators, in recipe order."""
    from .._restoration import bundled, models

    have = {m.name: m for m in models.available().values() if m.bundled}
    return [(name, have[name], bundled.generator(spec)) for name, spec in bundled.SPECS.items() if name in have]


def _scattered_beads(h, seed, pitch=(1, 56, 56), n=4):
    """`n` x `n` beads at random sub-voxel places, blurred with `h`, with noise."""
    from scipy import ndimage as ndi

    rng = np.random.default_rng(seed)
    half = [s // 2 for s in h.shape]
    out = np.zeros((h.shape[0] + 8, n * pitch[1], n * pitch[2]))
    cz, unit = out.shape[0] // 2, h.astype(np.float64) / h.max()
    for i in range(n):
        for j in range(n):
            y, x = i * pitch[1] + pitch[1] // 2, j * pitch[2] + pitch[2] // 2
            out[cz - half[0]:cz + half[0] + 1, y - half[1]:y + half[1] + 1, x - half[2]:x + half[2] + 1] += \
                ndi.shift(unit, rng.uniform(-0.5, 0.5, 3), order=3) * rng.uniform(800, 1200)
    return (rng.poisson(np.clip(out, 0, None) + 20) + 100).astype(np.float32)


@check("VV-DEC-05")
def _dec_measured(ctx, res):
    from .. import _restoration as R

    P = R.psf
    optics = dict(na=1.4, immersion=1.515, sample=1.38, emission=520, modality="widefield")
    fine, coarse = (0.2, 0.08, 0.08), (0.3, 0.11, 0.11)
    truth = P.compute(fine, P.Optics(depth=10.0, **optics), shape=(31, 45, 45))
    psf, info = R.beads.average_beads(_scattered_beads(truth, 0), fine)
    shape = tuple(min(a, b) for a, b in zip(psf.shape, truth.shape))
    # Both as the step uses them (`measured` puts the centre of the light in the centre).
    a, b = P.measured(psf, fine, shape=shape).ravel(), P.measured(truth, fine, shape=shape).ravel()
    ncc = float(np.corrcoef(a, b)[0, 1])
    want = P.fwhm(P.measured(truth, fine), fine)
    width = max(abs(g / w - 1) for g, w in zip(info["fwhm"], want))
    other = P.compute(coarse, P.Optics(depth=10.0, **optics), shape=(21, 33, 33))
    image = _scattered_beads(other, 1, pitch=(1, 44, 44))
    be, got = R.backend(gpu=False), {}
    for name, h in (("true", other), ("measured", P.measured(psf, fine, target_spacing=coarse)),
                    ("computed", P.compute(coarse, P.Optics(depth=0.0, **optics), shape=(21, 33, 33)))):
        out = R.deconvolve(image, h, "richardson-lucy", 20, background=120, spacing=coarse, be=be)
        got[name] = R.beads.average_beads(out, coarse)[1]["fwhm"]
    after = max(abs(g / w - 1) for g, w in zip(got["measured"], got["true"]))
    res.check("correlation with the true PSF", ncc, ">=", ctx.limits["dec_beads_ncc"])
    res.check("FWHM vs the true PSF's", width, "<=", ctx.limits["dec_beads_width"])
    res.check("FWHM after deconvolution vs with the true PSF", after, "<=", ctx.limits["dec_beads_width"])
    res.metrics = {"correlation": ncc, "FWHM error": width, "after deconvolution": after}
    res.evidence.append(
        f"{info['beads used']} beads averaged: correlation {ncc:.4f} with the true PSF, FWHM within {width:.1%}. "
        "Axial and lateral FWHM of beads after deconvolution (µm): " + "; ".join(
            f"{k} PSF {v[0]:.2f} and {(v[1] + v[2]) / 2:.3f}" for k, v in got.items()) + ".")


@check("VV-DL-01")
def _dl_generalise(ctx, res):
    from .._restoration import bundled, synthetic

    rows = []
    for name, model, gen in _dl_models():
        net = model.network()
        for label, structures, seed in (("unseen shapes", synthetic.HELD_OUT, 1000),
                                        ("training shapes, new seed", synthetic.STRUCTURES, 3000)):
            sc = bundled.score(net, gen, structures=structures, seed=seed)
            rows.append({"model": name, "volumes": label,
                         **{f"{m} {k}": sc[m][k] for m in ("raw", "richardson-lucy", "model") for k in ("ssim", "psnr")},
                         "worst light / truth": max(sc["model"]["flux"], key=lambda f: abs(f - 1))})
    t = pd.DataFrame(rows)
    res.tables["scores"] = t
    unseen = t[t["volumes"] == "unseen shapes"]
    d_ssim = unseen["model ssim"] - unseen["richardson-lucy ssim"]
    d_psnr = unseen["model psnr"] - unseen["richardson-lucy psnr"]
    res.check("smallest SSIM gain over Richardson–Lucy, unseen shapes", d_ssim.min(), ">=",
              ctx.limits["dl_ssim_vs_rl"], "{:+.3f}")
    res.check("smallest PSNR gain over Richardson–Lucy, unseen shapes (dB)", d_psnr.min(), ">=",
              ctx.limits["dl_psnr_vs_rl"], "{:+.2f}")
    res.check("cases where the model's SSIM is not above the raw image's",
              int((t["model ssim"] <= t["raw ssim"]).sum()), "==", 0, "{:.0f}")
    # Reported, not a criterion: the network does not conserve intensity, and its output
    # is not for intensity measurement (Measurements warns).
    flux_err = float((t["worst light / truth"] - 1).abs().max())
    res.notes.append(
        f"Restored light over the objects' true light, worst volume per model: "
        + "; ".join(f"{r['model']} ({r['volumes']}) {r['worst light / truth']:.2f}" for _, r in t.iterrows())
        + ". Reported only: the network does not conserve intensity (Richardson–Lucy does, VV-DEC-02); "
          "measure intensities on the raw or Richardson–Lucy image.")
    res.metrics = {"ssim_gain_min": float(d_ssim.min()), "psnr_gain_min": float(d_psnr.min()),
                   "flux_error_max": flux_err}
    res.evidence.append(
        f"{len(unseen)} bundled model{'s' if len(unseen) > 1 else ''}: on textured ellipsoids, a shape never in "
        f"training, SSIM {unseen['model ssim'].min():.2f}–{unseen['model ssim'].max():.2f} against "
        f"{unseen['richardson-lucy ssim'].min():.2f}–{unseen['richardson-lucy ssim'].max():.2f} for "
        f"Richardson–Lucy and {unseen['raw ssim'].min():.2f}–{unseen['raw ssim'].max():.2f} raw; PSNR "
        f"{d_psnr.min():+.1f} to {d_psnr.max():+.1f} dB over Richardson–Lucy.")


def _dl_scene_without(gen, shape, rng, n_remove):
    """A phantom, its raw image, and the raw image of the same phantom with object k
    removed (same noise realisation elsewhere), for k < n_remove; with the object masks."""
    from scipy import ndimage as ndi

    from .._restoration import synthetic as S

    obj = S.phantom(shape, gen.spacing, rng, structures=("spheres",), density=1.0)
    lab, n = ndi.label(obj > 0)
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = [i + 1 for i in np.argsort(sizes)[::-1] if sizes[i] >= 20][:n_remove]
    clean = S._fft_blur(obj, gen.psf)
    scale = 200.0 / max(float(clean.max()), 1e-9)
    noise_seed = int(rng.integers(1 << 30))
    out = []
    for k in [None] + keep:
        o = obj if k is None else np.where(lab == k, 0, obj).astype(np.float32)
        c = S._fft_blur(o, gen.psf) * scale + 2.0
        r = np.random.default_rng(noise_seed)
        out.append(r.poisson(c).astype(np.float32))
    return out[0], out[1:], [lab == k for k in keep]


@check("VV-DL-02")
def _dl_ghosts(ctx, res):
    from scipy import ndimage as ndi

    from .._restoration import predict as Pr
    from .._restoration import richardson_lucy as RL

    from .._restoration import synthetic as S

    rows, noise_rows, tiled_rows = [], [], []
    be = RL.backend(gpu=False)
    for name, model, gen in _dl_models():
        net = model.network()
        rng = np.random.default_rng(7)
        full, without, masks = _dl_scene_without(gen, (32, 96, 96), rng, 6)
        out_full = Pr.restore(net, full)
        for raw, mask in zip(without, masks):
            region = ndi.binary_dilation(mask, iterations=1)
            out = Pr.restore(net, raw)
            bg = float(np.median(out))
            with_obj = float((out_full[region] - bg).sum())
            left = float((out[region] - bg).sum())
            rows.append({"model": name, "object voxels": int(mask.sum()), "light with": with_obj,
                         "light without": left, "ratio": max(left, 0.0) / max(with_obj, 1e-9)})
        noise = np.random.default_rng(8).poisson(5.0, (32, 96, 96)).astype(np.float32)
        noise += np.random.default_rng(9).normal(0, 1.5, noise.shape).astype(np.float32)
        m = Pr.restore(net, noise)
        r = RL.deconvolve(noise, gen.psf, "richardson-lucy", 20, background=float(np.percentile(noise, 1)), be=be)
        pm, pr = float(m.max()), float(r.max())
        noise_rows.append({"model": name, "model brightest voxel": pm, "Richardson–Lucy brightest voxel": pr,
                           "ratio": pm / pr})
        # Objects in one third of a wide volume, restored in tiles: tiles over empty space
        # are normalised on their own and must stay dark.
        rng = np.random.default_rng(10)
        obj = S.phantom((32, 96, 288), gen.spacing, rng, structures=("spheres", "filaments"))
        obj[:, :, 96:] = 0
        clean = S._fft_blur(obj, gen.psf)
        clean *= 200.0 / max(float(clean.max()), 1e-9)
        raw = rng.poisson(clean + 5.0).astype(np.float32)
        tiled = Pr.restore(net, raw, tile=96)
        r = RL.deconvolve(raw, gen.psf, "richardson-lucy", 20, background=float(np.percentile(raw, 1)), be=be)
        # Well away from the objects' blur, on both sides (the blur wraps around the edges).
        empty = slice(144, 240)
        tiled_rows.append({"model": name,
                           "model: empty peak / object peak": float(tiled[..., empty].max() / tiled[..., :96].max()),
                           "Richardson–Lucy: empty peak / object peak": float(r[..., empty].max() / r[..., :96].max())})
    t, tn, tt = pd.DataFrame(rows), pd.DataFrame(noise_rows), pd.DataFrame(tiled_rows)
    res.tables["removed objects"], res.tables["noise only"], res.tables["empty tiles"] = t, tn, tt
    tt["ratio"] = tt["model: empty peak / object peak"] / tt["Richardson–Lucy: empty peak / object peak"]
    per_model = t.groupby("model")["ratio"].median()
    res.check("largest median light left where an object was removed", per_model.max(), "<=",
              ctx.limits["dl_ghost"], "{:.1%}")
    res.check("largest brightest voxel on noise, model over Richardson–Lucy", tn["ratio"].max(), "<=",
              ctx.limits["dl_noise_peaks"], "{:.2f}")
    res.check("largest empty-tile peak (of the object peak), model over Richardson–Lucy", tt["ratio"].max(),
              "<=", ctx.limits["dl_noise_peaks"], "{:.2f}")
    res.metrics = {"ghost_max": float(per_model.max()), "noise_ratio_max": float(tn["ratio"].max()),
                   "empty_tile_ratio_max": float(tt["ratio"].max())}
    res.evidence.append(
        f"Removing an object left {per_model.min():.1%}–{per_model.max():.1%} of its light in its place "
        f"(median of 6 per model); on noise only, the brightest voxel was "
        f"{tn['ratio'].min():.2f}–{tn['ratio'].max():.2f} times Richardson–Lucy's; restored in 96-pixel tiles, "
        f"empty tiles peaked at {tt['model: empty peak / object peak'].max():.1%} of the objects' peak "
        f"(Richardson–Lucy {tt['Richardson–Lucy: empty peak / object peak'].max():.1%}).")


def _fibre_scene(rng, size=256):
    from scipy.ndimage import gaussian_filter

    im = np.zeros((size, size), np.float32)
    yy, xx = np.mgrid[:size, :size]
    for _ in range(22):
        y, x, r = *rng.uniform(0, size, 2), rng.uniform(9, 15)
        im = np.maximum(im, rng.uniform(0.4, 1) * (np.hypot(yy - y, xx - x) < r))
    for _ in range(12):
        t, (oy, ox) = rng.uniform(0, np.pi), rng.uniform(0, size, 2)
        im = np.maximum(im, 0.7 * (np.abs((yy - oy) * np.cos(t) + (xx - ox) * np.sin(t)) < 1))
    return gaussian_filter(im, 1.2)


def _camera(truth, snr, rng):
    """`truth` (peak 1) at a peak SNR: Poisson noise with a background of 2 photons, and
    read noise of 1 electron."""
    peak = snr ** 2
    return ((rng.poisson(truth * peak + 2) + rng.normal(0, 1, truth.shape)) - 2).astype(np.float32) / peak


@check("VV-DL-03")
def _dl_training(ctx, res):
    from .._processing import rln_training as T
    from .._restoration import rln
    from .._restoration import training

    recipe = T.check_recipe({
        "name": "check", "voxel_z": 0.4, "voxel_xy": 0.12, "objective": "Custom (NA and immersion below)",
        "na": 1.15, "immersion": 1.333, "sample_index": 1.38, "wavelength": 610.0, "steps": 60})
    runs = []
    for seed in (1, 1, 2):
        data = training.pool(T.generator(recipe), 8, (16, 48, 48), seed=seed)
        model, history = training.train(data, steps=60, crop=(16, 32, 32), seed=seed, log_every=10)
        runs.append((rln.state_arrays(model), history))
    (a, ha), (b, _), (c, _) = runs
    same = max(float(np.abs(a[k] - b[k]).max()) for k in a)
    other = max(float(np.abs(a[k] - c[k]).max()) for k in a)
    res.check("same seed: largest difference between the weights", same, "==", 0)
    res.check("another seed gives other weights", other > 0, "is", True)
    res.check("the loss fell", ha[-1][1] < ha[0][1], "is", True)
    res.metrics = {"same seed": same, "first loss": ha[0][1], "last loss": ha[-1][1]}
    res.evidence.append(f"Two runs with one seed gave identical weights; the loss fell from {ha[0][1]:.3f} to "
                        f"{ha[-1][1]:.3f} in 60 steps.")


@check("VV-DL-07")
def _n2v(ctx, res):
    from scipy.ndimage import gaussian_filter

    from .._processing import Pipeline, Stack
    from .._restoration import n2v

    def psnr(a, b):
        return float(10 * np.log10(1 / np.mean((a - b) ** 2)))

    rng = np.random.default_rng(1)
    truth = np.stack([_fibre_scene(rng) for _ in range(12)])
    step = Pipeline.from_dict({"steps": [{"key": "n2v_denoising", "params": {"gpu": False}}]})
    said = []
    for snr in (4, 8):
        noisy = np.stack([_camera(t, snr, rng) for t in truth])
        out = step.run(Stack({"A": noisy}, "TYX")).stack.channels["A"]
        raw, got = psnr(noisy, truth), psnr(out, truth)
        blur = max(psnr(np.stack([gaussian_filter(p, s) for p in noisy]), truth) for s in (0.5, 0.7, 1, 1.4, 2, 3))
        bright = truth > 0.3
        level = abs(float(out[bright].mean() / noisy[bright].mean()) - 1)
        if snr == 4:
            res.check("SNR 4: PSNR gain (dB)", got - raw, ">=", ctx.limits["n2v_gain"])
        res.check(f"SNR {snr}: PSNR minus the best Gaussian's (dB)", got - blur, ">=", ctx.limits["n2v_vs_blur"])
        res.check(f"SNR {snr}: mean of the bright pixels vs raw", level, "<=", ctx.limits["n2v_mean"])
        res.metrics.update({f"SNR {snr} raw (dB)": raw, f"SNR {snr} best blur (dB)": blur,
                            f"SNR {snr} Noise2Void (dB)": got})
        said.append(f"SNR {snr}: {raw:.1f} dB raw, {blur:.1f} dB with the best blur, {got:.1f} dB with Noise2Void")
        if snr == 4:
            net, _ = n2v.train(list(noisy), steps=400)
            empty = np.stack([_camera(np.zeros_like(truth[0]), snr, rng) for _ in range(4)])
            clean = np.stack([n2v.predict(net, e) for e in empty])
            ghost = float(clean.std() / empty.std())
            tiled = float(np.abs(n2v.predict(net, noisy[0], tile=100) - n2v.predict(net, noisy[0], tile=0)).max()
                          / noisy[0].std())
            res.check("noise only: spread left / the noise's", ghost, "<=", ctx.limits["n2v_ghost"])
            res.check("tiled vs whole (of the image's SD)", tiled, "<=", 1e-3)
            res.metrics["noise only"] = ghost
            said.append(f"images of noise alone keep {ghost:.0%} of its spread")
    res.evidence.append("; ".join(said) + ".")


@check("VV-DL-04")
def _dl_mismatch(ctx, res):
    from dataclasses import replace

    from .. import _processing
    from .._processing import dl_deconvolution as D
    from .._restoration import bundled, predict as Pr, synthetic as S
    from .._restoration.bundled import metrics

    name = "RLN 60x oil confocal"
    models = {n: m for n, m, _ in _dl_models()}
    if name not in models:
        name = next(iter(models))
    model = models[name]
    spec = bundled.SPECS[name]
    net = model.network()
    shape = (32, 96, 96)
    off = tuple(1.25 * s for s in model.spacing)
    cases = {"model's voxels": (bundled.generator(spec), None),
             "voxels 25 % larger, resampled": (S.Generator(off, bundled.optics(spec)), True),
             "voxels 25 % larger, not resampled": (S.Generator(off, bundled.optics(spec)), False),
             "emission 80 nm longer": (S.Generator(model.spacing, replace(bundled.optics(spec),
                                                                          emission=model.emission + 80)), None)}
    rows = []
    for label, (gen, resample) in cases.items():
        scores = []
        rng = np.random.default_rng(11)
        for _ in range(3):
            raw, target = gen.pair(shape, rng, structures=S.HELD_OUT + ("filaments",))
            if resample:
                small = Pr.resample(raw, gen.spacing, model.spacing)
                out = Pr.resample(Pr.restore(net, small), model.spacing, gen.spacing, shape=raw.shape)
            else:
                out = Pr.restore(net, raw)
            scores.append(metrics(out, target)["ssim"])
        rows.append({"case": label, "SSIM": float(np.mean(scores))})
    t = pd.DataFrame(rows).set_index("case")
    t["SSIM lost"] = t.loc["model's voxels", "SSIM"] - t["SSIM"]
    res.tables["degradation"] = t.reset_index()
    # The step's own report of a mismatch.
    data = np.random.default_rng(12).poisson(4.0, (8, 48, 48)).astype(np.float32)
    stack = _processing.Stack({"C1": data}, "ZYX", dict(zip("ZYX", off)), emission={"C1": model.emission + 80})
    _, records, summary = D.restore_stack(stack, {"model": name, "resample": False, "tile": 0, "gpu": False},
                                          lambda *a: None)
    named = all(s in summary for s in ("Z voxel", "Y voxel", "X voxel", "emission"))
    res.check("voxel size and emission mismatches named in the summary", named, "is", True)
    lost = float(t.loc["voxels 25 % larger, resampled", "SSIM lost"])
    res.check("SSIM lost on 25 %-off voxels with resampling", lost, "<=", ctx.limits["dl_resample"], "{:.3f}")
    res.metrics = {k: float(v) for k, v in t["SSIM lost"].items()}
    own = float(t.loc["model's voxels", "SSIM"])
    res.evidence.append(
        f"{name}: SSIM {own:.3f} on its own voxels; with voxels 25 % larger it lost "
        f"{lost:.3f} when resampled and {t.loc['voxels 25 % larger, not resampled', 'SSIM lost']:.3f} when not; an "
        f"emission 80 nm longer lost {t.loc['emission 80 nm longer', 'SSIM lost']:.3f}. The step's summary: "
        f"“{summary}”")


# ---- Cellpose 3 built in -------------------------------------------------------------------------


def _cp3_both(ctx, res, cases, inputs):
    """The cases on the built-in Cellpose 3 (here) and on real Cellpose 3.1.1.3 (its own
    environment): (ours, reference, our seconds, reference seconds)."""
    from . import cellpose3_reference as ref

    ours, seconds, engine = ref.run_cases(cases, inputs)
    want, want_seconds, want_engine = ref.run_reference(cases, inputs, ctx.out / "cellpose3" / res.req.id)
    if "built into" not in engine or want_engine != f"Cellpose {ref.VERSION}":
        raise RuntimeError(f"wrong engines compared: {engine} and {want_engine}")
    res.evidence.append(f"Compared {engine} with {want_engine} in its own environment.")
    return ours, want, seconds, want_seconds


@check("VV-CP3-01")
def _cp3_segmentation(ctx, res):
    n2, n3, c2 = ctx.scene("nuclei_2d"), ctx.scene("nuclei_3d"), ctx.scene("cells_2d")
    spacing = n3.spec.spacing
    inputs = {"nuclei_2d": n2.acquired["nuclei"], "nuclei_3d": n3.acquired["nuclei"],
              "cells_cyto": c2.acquired["cytoplasm"], "cells_nuc": c2.acquired["nuclei"]}
    cases = [
        dict(id="nuclei_2d", kind="segment", model="nuclei", image="nuclei_2d"),
        dict(id="cyto3_cells_2d", kind="segment", model="cyto3", image="cells_cyto", nuclei="cells_nuc"),
        dict(id="cyto3_model_file_2d", kind="model_file", model="cyto3", image="nuclei_2d", diameter=16.0),
        dict(id="nuclei_stitched", kind="segment", model="nuclei", image="nuclei_3d", do_3D=False,
             stitch_threshold=0.3),
        dict(id="nuclei_3d", kind="segment", model="nuclei", image="nuclei_3d", do_3D=True,
             anisotropy=float(spacing[0]) / float(spacing[1])),
        dict(id="cyto3_3d", kind="segment", model="cyto3", image="nuclei_3d", do_3D=True,
             anisotropy=float(spacing[0]) / float(spacing[1])),
    ]
    ours, want, seconds, want_seconds = _cp3_both(ctx, res, cases, inputs)
    rows = []
    for case in cases:
        name = case["id"]
        m = metrics.match(want[name], ours[name])
        same = sum(p[2] >= ctx.limits["cp3_iou"] for p in m["pairs"]) / max(m["n_true"], m["n_pred"], 1)
        # No objects in either would pass without comparing anything.
        res.check(f"{name}: objects found by real Cellpose 3", m["n_true"], ">=", 1, "{:.0f}")
        res.check(f"{name}: share of objects the same", same, ">=", ctx.limits["cp3_share"])
        res.check(f"{name}: |count difference|", abs(m["count_error"]), "<=", ctx.limits["cp3_count"])
        rows.append({"case": name, "objects, real": m["n_true"], "objects, built in": m["n_pred"],
                     "share the same": same, "pixels different": int(np.sum((want[name] > 0) != (ours[name] > 0))),
                     "seconds, real": want_seconds[name], "seconds, built in": seconds[name]})
    res.tables["cases"] = pd.DataFrame(rows)
    res.metrics = {r["case"]: {k: v for k, v in r.items() if k != "case"} for r in rows}


@check("VV-CP3-02")
def _cp3_diameter(ctx, res):
    cases = [dict(id=m, kind="diameter", model=m, image="image") for m in ("cyto3", "nuclei")]
    ours, want, _, _ = _cp3_both(ctx, res, cases, {"image": ctx.scene("nuclei_2d").acquired["nuclei"]})
    for case in cases:
        a, b = float(ours[case["id"]][0]), float(want[case["id"]][0])
        res.check(f"{case['id']}: relative difference", abs(a - b) / max(abs(b), 1e-12), "<=",
                  ctx.limits["cp3_diameter"])
        res.metrics[case["id"]] = {"built in (px)": a, "real (px)": b}
        res.evidence.append(f"{case['id']}: {a:.3f} px, real Cellpose 3 {b:.3f} px.")


@check("VV-CP3-03")
def _cp3_restoration(ctx, res):
    from .. import _cellpose

    cases = [dict(id=name, kind="restore", model=name, image="image", diameter=16.0)
             for kind in ("cyto3", "nuclei") for name in
             (_cellpose.restoration_model(task, kind) for task in _cellpose.RESTORATION_TASKS)]
    ours, want, _, _ = _cp3_both(ctx, res, cases, {"image": ctx.scene("snr_4").acquired["nuclei"]})
    for case in cases:
        a, b = ours[case["id"]], want[case["id"]]
        largest = float(np.abs(a - b).max()) if a.shape == b.shape else np.inf
        res.check(f"{case['id']}: largest difference", largest, "<=", ctx.limits["cp3_restore"])
        res.metrics[case["id"]] = {"largest difference": largest, "range": float(np.ptp(b))}


def _cp3_restoration_repeats(seeds=range(101, 107)):
    """The nuclei model (automatic diameter) on 6 scenes per noise level, 120 nuclei, raw and
    restored: objects found, missed and false, summed over the scenes. One scene has 20 nuclei,
    so a single one lost would already cost it 0.025 to 0.05 of F1."""
    from dataclasses import replace

    from .. import _cellpose, _processing

    base = next(s for s in synth.standard_scenes() if s.name == "snr_4")
    ways = {"raw": None, "denoise (nuclei)": ("denoise", "nuclei"), "denoise (cyto3)": ("denoise", "cells (cyto3)"),
            "one-click (nuclei)": ("one-click (denoise, deblur, upsample)", "nuclei")}
    rows = []
    for snr in (2.0, 4.0, 8.0):
        scenes = [synth.generate(replace(base, name=f"snr_{snr:g}_{seed}", snr=snr, seed=seed)) for seed in seeds]
        for way, step in ways.items():
            images = []
            for sc in scenes:
                image = sc.acquired["nuclei"]
                if step:
                    pipe = _processing.Pipeline()
                    pipe.add("cp3_restoration", {"task": step[0], "trained_on": step[1], "diameter": 16.0, "gpu": False})
                    stack = _processing.Stack({"n": image}, "YX", dict(zip("YX", sc.spec.spacing)))
                    image = pipe.run(stack).stack.channels["n"]
                images.append(image)
            found = [metrics.match(sc.nuclei, _cellpose.segment(im, model="nuclei", gpu=False), thresholds=(0.5,))
                     for sc, im in zip(scenes, images)]
            tp, fp, fn = (sum(f[k][0] for f in found) for k in ("tp", "fp", "fn"))
            rows.append({"SNR": snr, "image": way, "nuclei": tp + fn, "found": tp, "missed": fn, "false": fp,
                         "F1": 2 * tp / max(2 * tp + fp + fn, 1),
                         "mean IoU": float(np.mean([f["mean_iou"] for f in found]))})
    return pd.DataFrame(rows)


@check("VV-CP3-04")
def _cp3_restoration_effect(ctx, res):
    from .. import _cellpose, _processing

    rows = []
    for name in ("snr_2", "snr_4"):
        sc = ctx.scene(name)
        raw = sc.acquired["nuclei"]
        stack = _processing.Stack({"nuclei": raw}, "YX", {"Y": sc.spec.spacing[0], "X": sc.spec.spacing[1]})
        pipe = _processing.Pipeline()
        pipe.add("cp3_restoration", {"task": "denoise", "trained_on": "nuclei", "diameter": 16.0, "gpu": False})
        restored = pipe.run(stack).stack.channels["nuclei"]
        for model in ("nuclei", _cellpose.default_model()):
            f1 = {}
            for what, image in (("raw", raw), ("restored", restored)):
                f1[what] = metrics.match(sc.nuclei, _cellpose.segment(image, model=model, gpu=False))["f1@0.5"]
            rows.append({"scene": name, "model": model, "F1, raw": f1["raw"], "F1, restored": f1["restored"]})
    table = _cp3_restoration_repeats()
    by = table.set_index(["SNR", "image"])
    for snr in table["SNR"].unique():
        raw, restored = by.loc[(snr, "raw")], by.loc[(snr, "denoise (nuclei)")]
        res.check(f"SNR {snr:g}, nuclei model, {raw['nuclei']:.0f} nuclei: F1 lost", raw["F1"] - restored["F1"], "<=",
                  ctx.limits["cp3_restore_f1_drop"])
    res.tables["nuclei model, 6 scenes per noise level"] = table
    res.tables["one scene"] = pd.DataFrame(rows)
    res.evidence.append("Nuclei model, F1 (mean IoU of the outlines), raw to denoised (nuclei): " + "; ".join(
        f"SNR {snr:g} {by.loc[(snr, 'raw'), 'F1']:.3f} ({by.loc[(snr, 'raw'), 'mean IoU']:.2f}) to "
        f"{by.loc[(snr, 'denoise (nuclei)'), 'F1']:.3f} ({by.loc[(snr, 'denoise (nuclei)'), 'mean IoU']:.2f})"
        for snr in table["SNR"].unique()) + ".")
    res.metrics = {f"{r['scene']} {r['model']}": {k: r[k] for k in ("F1, raw", "F1, restored")} for r in rows}
    res.evidence.append("One scene of 20 nuclei each, F1 at IoU 0.5, raw to denoised (nuclei): " + "; ".join(
        f"{r['scene']} {r['model']} {r['F1, raw']:.3f} to {r['F1, restored']:.3f}" for r in rows) + ".")


@check("VV-CP3-05")
def _cp3_speed(ctx, res, rounds=11):
    """Both sides in new processes, in turn, so that a computer that gets busier or quieter
    during the check (shared CI runners do) affects both, and neither runs inside the long V&V
    process, with all it has loaded. The fastest run differs by about 10%
    from process to process, so the medians over the rounds are compared."""
    import sys

    from . import cellpose3_reference as ref

    cases = [dict(id=f"run_{i}", kind="segment", model="nuclei", image="image", diameter=16.0) for i in range(7)]
    inputs = {"image": ctx.scene("nuclei_2d").acquired["nuclei"]}
    folder = ctx.out / "cellpose3" / res.req.id
    rows = []
    for k in range(rounds):
        row = {"round": k + 1}
        for side in ("built in", "real") if k % 2 == 0 else ("real", "built in"):
            python = sys.executable if side == "built in" else None
            _, seconds, engine = ref.run_reference(cases, inputs, folder, python=python)
            if ("built into" in engine) != (side == "built in"):
                raise RuntimeError(f"wrong engine timed as {side}: {engine}")
            row[f"{side} (s)"] = min(seconds.values())
        rows.append(row)
    table = pd.DataFrame(rows)
    a, b = table["built in (s)"].median(), table["real (s)"].median()
    res.check("time / real Cellpose 3's", a / b, "<=", ctx.limits["cp3_time"])
    res.tables["fastest of 7 runs"] = table
    res.metrics = {"built in (s)": a, "real (s)": b}
    res.evidence.append(f"Fastest of 7 runs on the CPU, median of {rounds} rounds in turn: {a:.2f} s, "
                        f"real Cellpose 3 {b:.2f} s.")


@check("VV-SEC-01")
def _expand(ctx, res):
    from .. import _secondary

    sc = ctx.scene("cells_3d")
    sp = sc.spec.spacing
    seeds = sc.nuclei
    d = 2.0
    out = _secondary.expand(seeds, d, sp)
    dist = _distances(seeds, sp)
    near, best, tie = _nearest(dist)
    assigned = out > 0
    own = np.zeros(out.shape)
    for i, di in dist.items():
        own[out == i] = di[out == i]
    res.check("pixels farther than the distance from their object", int(np.sum(assigned & (own > d + 1e-9))),
              "==", 0, "{:.0f}")
    res.check("pixels within the distance left unassigned", int(np.sum((best <= d - 1e-9) & ~assigned)),
              "==", 0, "{:.0f}")
    res.check("pixels given to a farther object (ties excluded)",
              int(np.sum(assigned & ~tie & (out != near))), "==", 0, "{:.0f}")
    res.check("object pixels changed", int(np.sum((seeds > 0) & (out != seeds))), "==", 0, "{:.0f}")
    grown = np.bincount(out.ravel())[1:].sum() / max(np.bincount(seeds.ravel())[1:].sum(), 1)
    res.metrics = {"distance_um": d, "spacing_um": list(sp), "size_ratio": grown}
    res.evidence.append(
        f"Each truth nucleus of cells_3d (voxels {sp[0]}×{sp[1]}×{sp[2]} µm) was expanded by {d} µm. "
        f"An independent distance map per object confirms every added voxel is within {d} µm of its "
        f"own nucleus, every voxel within {d} µm of a nucleus was assigned, contested voxels went to the "
        f"nearer nucleus, and the nuclei were unchanged (total size ×{grown:.2f}).")


@check("VV-SEC-02")
def _ring(ctx, res):
    from .. import _secondary

    sc = ctx.scene("cells_3d")
    sp = sc.spec.spacing
    seeds = sc.nuclei
    gap, width, rim_w = 1.0, 1.5, 1.0
    ring = _secondary.ring(seeds, width, gap, sp)
    dist = _distances(seeds, sp)
    near, best, tie = _nearest(dist)
    own = np.zeros(ring.shape)
    for i, di in dist.items():
        own[ring == i] = di[ring == i]
    in_ring = ring > 0
    res.check("ring pixels outside gap..gap+width",
              int(np.sum(in_ring & ((own <= gap - 1e-9) | (own > gap + width + 1e-9)))), "==", 0, "{:.0f}")
    want = (seeds == 0) & (best > gap + 1e-9) & (best <= gap + width - 1e-9)
    res.check("pixels in the band left out", int(np.sum(want & ~in_ring)), "==", 0, "{:.0f}")
    res.check("ring pixels given to a farther object (ties excluded)",
              int(np.sum(in_ring & ~tie & (ring != near))), "==", 0, "{:.0f}")
    rim = _secondary.ring(seeds, rim_w, spacing=sp, inside=True)
    # Independent rim: object pixels whose distance to the object's edge pixels (pixels with
    # a face neighbour outside the object) is below the width.
    edge = np.zeros(seeds.shape, bool)
    for ax in range(seeds.ndim):
        for shift in (1, -1):
            nb = np.roll(seeds, shift, axis=ax)
            sl = [slice(None)] * seeds.ndim
            sl[ax] = 0 if shift == 1 else -1
            nb[tuple(sl)] = seeds[tuple(sl)]
            edge |= (seeds > 0) & (nb != seeds)
    d_edge = ndi.distance_transform_edt(~edge, sampling=sp)
    expected_rim = np.where((seeds > 0) & (d_edge < rim_w), seeds, 0)
    res.check("rim pixels differing from the independent rim", int(np.sum(rim != expected_rim)),
              "==", 0, "{:.0f}")
    res.check("rim pixels outside their object", int(np.sum((rim > 0) & (rim != seeds))), "==", 0, "{:.0f}")
    # Mean thickness of the ring, from its volume and the nuclei's surface: informative.
    res.metrics = {"gap_um": gap, "width_um": width, "rim_um": rim_w,
                   "ring_voxels": int(in_ring.sum()), "rim_voxels": int((rim > 0).sum())}
    res.evidence.append(
        f"The ring ({gap} µm gap, {width} µm wide) and rim ({rim_w} µm) of each cells_3d nucleus were "
        f"compared with independent per-object distance maps in µm: every ring voxel lies {gap}–"
        f"{gap + width} µm from its own nucleus and the band is complete; the rim equals an "
        f"independently computed rim voxel for voxel; numbers are kept.")


@check("VV-SEC-03")
def _seeded(ctx, res):
    from .. import _secondary

    rows = []
    for name in ("cells_2d", "cells_3d"):
        sc = ctx.scene(name)
        sp = sc.spec.spacing
        border = synth._borders(sc.cells)  # each true cell's membrane voxels
        for kind in ("cytoplasm", "membrane"):
            # The panel's defaults: Otsu x 1.0, smoothing 0.5 µm, no maximum distance.
            cells, used = _secondary.seeded_cells(sc.nuclei, sc.acquired[kind], sp, kind=kind,
                                                  threshold="otsu", smooth=0.5)
            m = metrics.match(sc.cells, cells)
            same = all(p[0] == p[1] for p in m["pairs"] if p[2] >= 0.5)
            own_seed = all(np.all(cells[sc.nuclei == i] == i) for i in np.unique(sc.nuclei)[1:])
            stolen = 0  # true cells whose membrane mostly carries another seed's number
            for i in np.unique(sc.cells)[1:]:
                got = cells[(sc.cells == i) & border]
                stolen += int(np.mean((got != i) & (got != 0)) > 0.5)
            cyto = _secondary.cytoplasm(cells, sc.nuclei)
            cyto_ok = np.array_equal(cyto, np.where(sc.nuclei > 0, 0, cells))
            label = f"{name}, {kind}"
            res.check(f"{label}: mean IoU with the true cells", m["mean_iou"], ">=", ctx.limits["seeded_iou"])
            res.check(f"{label}: F1 at IoU 0.5", m["f1@0.5"], ">=", ctx.limits["seeded_f1"])
            res.check(f"{label}: every cell has its seed's number", same and own_seed, "is", True)
            res.check(f"{label}: membranes mostly given another seed's number", stolen, "==", 0)
            res.check(f"{label}: cytoplasm = cell minus nucleus", cyto_ok, "is", True)
            rows.append({"scene": name, "channel": kind, **metrics.summary(m), "threshold": used,
                         "membranes given to another cell": stolen})
            res.figures.append((f"{label}: cells grown from the true nuclei",
                                seg_figure(sc.acquired[kind], sc.cells, cells, name)))
            res.evidence.append(
                f"{label}: cells grown from the {m['n_true']} true nuclei match the true cells with "
                f"mean IoU {m['mean_iou']:.3f} (F1 {m['f1@0.5']:.3f}); each keeps its nucleus's number"
                f" and {stolen} true cells have their membrane mostly labelled as another cell.")
    res.tables["seeded cells"] = pd.DataFrame(rows)
    res.metrics = {f"{r['scene']} {r['channel']}": {k: r[k] for k in ("f1@0.5", "mean_iou")} for r in rows}


def _pair_iou(a, b):
    """Mean IoU between same-numbered objects of two label images (numbers of `a`)."""
    ious = []
    for i in np.unique(a)[1:]:
        x, y = a == i, b == i
        ious.append((x & y).sum() / max((x | y).sum(), 1))
    return float(np.mean(ious)) if ious else 1.0


@check("VV-SEC-04")
def _membrane(ctx, res):
    from .. import _secondary

    rows, sweep = [], []
    for name in ("cells_2d", "cells_3d"):
        sc = ctx.scene(name)
        sp = sc.spec.spacing
        image = sc.acquired["membrane"]
        border = synth._borders(sc.cells)  # each true cell's membrane voxels

        def grow(seeds, threshold="otsu", factor=1.0):
            return _secondary.seeded_cells(seeds, image, sp, kind="membrane", threshold=threshold,
                                           factor=factor, smooth=0.5)[0]

        # (1) the automatic thresholds agree, and each is accurate
        found = {t: grow(sc.nuclei, t) for t in ("otsu", "li", "triangle")}
        for t, cells in found.items():
            agree = _pair_iou(found["otsu"], cells)
            iou = metrics.match(sc.cells, cells)["mean_iou"]
            if t != "otsu":
                res.check(f"{name}: {t.title()} vs Otsu, mean IoU of the cells", agree, ">=",
                          ctx.limits["membrane_agree"])
            res.check(f"{name}: {t.title()}, mean IoU with the true cells", iou, ">=", ctx.limits["seeded_iou"])
            rows.append({"scene": name, "test": f"threshold {t}", "mean IoU with true cells": iou,
                         "mean IoU with Otsu's cells": agree})

        # (2) cells stop at their membrane (no maximum distance)
        cells = found["otsu"]
        outside = (cells > 0) & (cells != sc.cells) & ~border
        spill = outside.sum() / max(int((cells > 0).sum()), 1)
        ratio = max((cells == i).sum() / (sc.cells == i).sum() for i in np.unique(sc.cells)[1:])
        res.check(f"{name}: share of grown voxels outside their true cell", spill, "<=",
                  ctx.limits["membrane_spill"], "{:.1%}")
        res.check(f"{name}: largest grown cell / its true cell", ratio, "<=", ctx.limits["membrane_size_ratio"],
                  "{:.2f}")
        rows.append({"scene": name, "test": "spill (Otsu)", "share outside": spill, "largest size ratio": ratio})

        # (3) a cell without its nucleus stays empty
        taken = []
        for i in np.unique(sc.nuclei)[1:]:
            seeds = np.where(sc.nuclei == i, 0, sc.nuclei)
            inside = (sc.cells == i) & ~border
            taken.append(float(np.mean(grow(seeds)[inside] > 0)))
        res.check(f"{name}: most of a cell without its nucleus taken by others", max(taken), "<=",
                  ctx.limits["unseeded_taken"], "{:.1%}")
        rows.append({"scene": name, "test": "each nucleus left out in turn", "largest share taken": max(taken)})

        # evidence only: where the method holds as Threshold x changes
        for factor in (0.3, 0.5, 0.7, 1.0, 1.2, 1.5):
            cells = found["otsu"] if factor == 1.0 else grow(sc.nuclei, "otsu", factor)
            ratio = max((cells == i).sum() / (sc.cells == i).sum() for i in np.unique(sc.cells)[1:])
            sweep.append({"scene": name, "Threshold x": factor,
                          "mean IoU with true cells": metrics.match(sc.cells, cells)["mean_iou"],
                          "largest size ratio": ratio})
        res.figures.append((f"{name}: cells grown in the membrane channel (Otsu)",
                            seg_figure(image, sc.cells, found["otsu"], name)))
    res.tables["membrane cells"] = pd.DataFrame(rows)
    res.tables["Threshold x sweep (evidence, not a criterion)"] = sweep_df = pd.DataFrame(sweep)
    weak = sweep_df[(sweep_df["mean IoU with true cells"] < ctx.limits["seeded_iou"])
                    | (sweep_df["largest size ratio"] > ctx.limits["membrane_size_ratio"])]
    res.evidence.append(
        "Otsu, Li and Triangle give the same cells, which stop at their membranes without a "
        "maximum distance, and a cell without a nucleus stays empty rather than being taken by its "
        "neighbours.")
    res.evidence.append(
        "Threshold x sweep: " + ("the cells stay accurate from 0.3 to 1.5." if weak.empty else
        "accuracy drops at " + ", ".join(f"{r['scene']} x{r['Threshold x']:g} (mean IoU "
        f"{r['mean IoU with true cells']:.2f}, largest cell {r['largest size ratio']:.1f}x its true size)"
        for _, r in weak.iterrows())
        + ". Far below the automatic threshold, noise inside the dark cells counts as membrane; "
        "above it, gaps open in the membrane and a cell can run into the background. Keep "
        "Threshold x near 1 for membrane stains, or set a maximum distance."))
    res.metrics = {f"{r['scene']} {r['test']}": {k: v for k, v in r.items() if k not in ("scene", "test")}
                   for r in rows}


@check("VV-MEAS-01")
def _size(ctx, res):
    from .. import _measure

    rows = []
    for name in ("nuclei_2d", "cells_3d"):
        sc = ctx.scene(name)
        sp = sc.spec.spacing
        unit = "µm³" if sc.spec.ndim == 3 else "µm²"
        col = f"volume ({unit})" if sc.spec.ndim == 3 else f"area ({unit})"
        for what, lab in (("nucleus", sc.nuclei), ("cell", sc.cells)):
            table = _measure.measure_block(lab, None, sp).set_index("label")
            truth = sc.truth.set_index("label")
            exact = metrics.relative_error(table[col], truth.loc[table.index, f"{what} size ({unit})"])
            res.check(f"{name} {what}: size vs voxel count x voxel size", exact.max(), "<=",
                      ctx.limits["exact_rel"], "{:.1e}")
            eq = table[f"equivalent diameter (µm)"]
            eq_ref = np.cbrt(6 * table[col] / np.pi) if sc.spec.ndim == 3 else np.sqrt(4 * table[col] / np.pi)
            res.check(f"{name} {what}: equivalent diameter formula", metrics.relative_error(eq, eq_ref).max(),
                      "<=", ctx.limits["exact_rel"], "{:.1e}")
            if what == "nucleus":
                analytic = truth.loc[table.index, f"nucleus analytic size ({unit})"]
                rel = pd.Series(metrics.relative_error(table[col], analytic), index=table.index)
                res.check(f"{name}: median difference from the analytic size", float(np.median(rel)), "<=",
                          ctx.limits["analytic_size_rel"], "{:.1%}")
                rows += [{"scene": name, "label": i, "measured": table.loc[i, col], "analytic": analytic.loc[i],
                          "relative difference": rel.loc[i]} for i in table.index]
                res.figures.append((f"{name}: measured nucleus size vs the analytic size",
                                    scatter_figure(analytic, table[col], f"analytic ({unit})",
                                                   f"measured ({unit})", name)))
    res.tables["sizes"] = pd.DataFrame(rows)
    res.evidence.append(
        "Areas and volumes equal the voxel count times the voxel size to round-off. Against the "
        "analytic ellipse/ellipsoid sizes the measured sizes differ by a median of "
        + ", ".join(f"{g}: {d['relative difference'].median():.1%}" for g, d in pd.DataFrame(rows).groupby("scene"))
        + " — the expected discretisation error for objects a few µm across.")


def _timelapse_viewer(sc):
    """A napari viewer holding the timelapse scene as the panels would see it."""
    from napari.components import ViewerModel

    from .. import _secondary

    sp = sc.spec.spacing
    origin = sc.spec.origin_um
    T = sc.spec.timepoints
    meta = {"ibif_axes": "TZYX", "ibif_voxel_um": dict(zip("ZYX", sp))}
    v = ViewerModel()
    common = dict(scale=(1.0, *sp), translate=(0.0, *origin), metadata=meta)
    images = [v.add_image(sc.acquired[c], name=c, **common) for c in sc.acquired]
    nuclei = v.add_labels(np.stack([sc.nuclei] * T), name="nucleus objects", **common)
    cells = v.add_labels(np.stack([sc.cells] * T), name="cell objects", **common)
    cyto = v.add_labels(np.stack([_secondary.cytoplasm(sc.cells, sc.nuclei)] * T), name="cytoplasm objects",
                        **common)
    return v, images, nuclei, cells, cyto


@check("VV-MEAS-02")
def _centroid(ctx, res):
    from .. import _measure

    sc = ctx.scene("timelapse_3d")
    sp = np.asarray(sc.spec.spacing)
    origin = np.asarray(sc.spec.origin_um)
    v, images, nuclei, cells, _ = _timelapse_viewer(sc)
    table = _measure.measure_layer(v, nuclei, images)
    t0 = table[table["T"] == 0].set_index("label")
    truth = sc.truth[sc.truth["T"] == 0].set_index("label")
    coords = np.nonzero(sc.nuclei)
    lab = sc.nuclei[coords]
    ids = t0.index.to_numpy()
    worst_exact, worst_true = 0.0, 0.0
    errs = []
    for k, ax in enumerate("ZYX"):
        com = np.bincount(lab, weights=coords[k], minlength=ids.max() + 1)[ids] / np.bincount(lab)[ids]
        independent = com * sp[k] + origin[k]
        measured = t0[f"centroid {ax} (µm)"].to_numpy()
        worst_exact = max(worst_exact, float(np.max(np.abs(measured - independent) / np.maximum(np.abs(independent), 1))))
        errs.append(measured - truth.loc[ids, f"centre {ax} (µm)"].to_numpy())
    err = np.sqrt(np.sum(np.square(errs), axis=0))
    diag = float(np.linalg.norm(sp))
    res.check("centroid vs independent centre of mass (relative)", worst_exact, "<=", ctx.limits["exact_rel"], "{:.1e}")
    res.check("largest distance from the true centre (voxel diagonals)", err.max() / diag, "<=",
              ctx.limits["centroid_voxels"])
    res.tables["centroids"] = pd.DataFrame({"label": ids, "error (µm)": err})
    res.metrics = {"max_error_um": float(err.max()), "voxel_diagonal_um": diag}
    res.evidence.append(
        f"Through napari layers with an offset origin {tuple(origin)} µm, the measured centroids equal an "
        f"independent centre of mass to round-off and lie at most {err.max():.3f} µm "
        f"({err.max() / diag:.2f} voxel diagonals) from the true centres.")


@check("VV-MEAS-03")
def _intensity(ctx, res):
    from .. import _measure

    sc = ctx.scene("cells_3d")
    sp = sc.spec.spacing
    rows = []
    for what, lab in (("nucleus", sc.nuclei), ("cell", sc.cells)):
        table = _measure.measure_block(lab, sc.acquired, sp).set_index("label")
        truth = sc.truth.set_index("label").loc[table.index]
        worst = 0.0
        for ch in sc.acquired:
            for stat in ("mean", "median", "min", "max", "std", "sum"):
                worst = max(worst, float(metrics.relative_error(table[f"{ch} {stat}"],
                                                                truth[f"{what} {ch} acquired {stat}"]).max()))
            n = truth[f"{what} voxels"].to_numpy()
            se = sc.noise_sigma / np.sqrt(n)
            z = np.abs(table[f"{ch} mean"].to_numpy() - truth[f"{what} {ch} ideal mean"].to_numpy()) / se
            res.check(f"{what} {ch}: largest |mean - noise-free mean| (standard errors)", z.max(), "<=",
                      ctx.limits["noise_se"], "{:.2f}")
            rows += [{"object": what, "channel": ch, "label": i, "measured mean": a, "noise-free mean": b,
                      "standard errors": zz}
                     for i, a, b, zz in zip(table.index, table[f"{ch} mean"], truth[f"{what} {ch} ideal mean"], z)]
        res.check(f"{what}: all statistics vs independent values (relative)", worst, "<=",
                  ctx.limits["exact_rel"], "{:.1e}")
    df = pd.DataFrame(rows)
    res.tables["intensities"] = df
    res.figures.append(("Measured mean vs noise-free mean, every object and channel",
                        scatter_figure(df["noise-free mean"], df["measured mean"], "noise-free mean (counts)",
                                       "measured mean (counts)", "cells_3d")))
    res.evidence.append(
        f"For the {sc.truth.shape[0]} nuclei and cells of cells_3d in 3 channels, mean, median, min, max, "
        f"std and sum equal independent NumPy statistics to round-off, and every measured mean is within "
        f"{df['standard errors'].max():.2f} standard errors of the noise-free value (noise σ "
        f"{sc.noise_sigma:.0f} counts).")


@check("VV-MEAS-04")
def _timeseries(ctx, res):
    from .. import _measure

    sc = ctx.scene("timelapse_3d")
    T, n = sc.spec.timepoints, len(np.unique(sc.nuclei)) - 1
    v, images, nuclei, cells, cyto = _timelapse_viewer(sc)
    tables = {layer.name: _measure.measure_layer(v, layer, images) for layer in (nuclei, cells, cyto)}
    rows_ok = all(len(t) == T * n and set(zip(t["T"], t["label"])) ==
                  {(a, b) for a in range(T) for b in range(1, n + 1)} for t in tables.values())
    res.check("one row per object and time point", rows_ok, "is", True)
    t = tables["nucleus objects"].set_index(["T", "label"])
    bg = sc.spec.background
    worst = 0.0
    ratios = []
    for time_point in range(1, T):
        for label in range(1, n + 1):
            r = (t.loc[(time_point, label), "nuclei mean"] - bg) / (t.loc[(0, label), "nuclei mean"] - bg)
            true = 1 + sc.spec.intensity_drift * time_point
            ratios.append({"T": time_point, "label": label, "measured ratio": r, "true ratio": true})
            worst = max(worst, abs(r - true) / true)
    res.check("intensity ratio to time 0 (relative error)", worst, "<=", ctx.limits["drift_rel"], "{:.2%}")
    combined = _measure.combine(tables)
    full = combined.notna().all(axis=1).all() and len(combined) == T * n
    res.check("joined table: one complete row per (T, label)", bool(full), "is", True)
    res.tables["ratios"] = pd.DataFrame(ratios)
    res.tables["joined"] = combined
    res.evidence.append(
        f"Measuring the {T}-time-point series gave {T * n} rows per layer, the nuclear intensity rose by "
        f"the true 25% per step within {worst:.2%}, and the joined table has one complete row per "
        f"time point and label with nucleus, cell and cytoplasm columns.")


@check("VV-MEAS-05")
def _e2e(ctx, res):
    from .. import _measure

    sc = ctx.scene("nuclei_3d")
    sp = sc.spec.spacing
    pred, _ = ctx.predict("nuclei_3d")
    m = metrics.match(sc.nuclei, pred)
    image = {"nuclei": sc.acquired["nuclei"]}
    a = _measure.measure_block(sc.nuclei, image, sp).set_index("label")
    b = _measure.measure_block(pred, image, sp).set_index("label")
    rows = []
    for t_id, p_id, iou in m["pairs"]:
        if iou < 0.5:
            continue
        rows.append({"truth": t_id, "result": p_id, "IoU": iou,
                     "true volume": a.loc[t_id, "volume (µm³)"], "measured volume": b.loc[p_id, "volume (µm³)"],
                     "true mean": a.loc[t_id, "nuclei mean"], "measured mean": b.loc[p_id, "nuclei mean"]})
    df = pd.DataFrame(rows)
    if df.empty:
        res.check("matched nuclei", 0, ">=", 1, "{:.0f}")
        return
    vol = metrics.relative_error(df["measured volume"], df["true volume"])
    mean = metrics.relative_error(df["measured mean"], df["true mean"])
    res.check("median relative volume error", float(np.median(vol)), "<=", ctx.limits["e2e_size_rel"], "{:.1%}")
    res.check("median relative mean-intensity error", float(np.median(mean)), "<=", ctx.limits["e2e_mean_rel"],
              "{:.1%}")
    res.tables["matched nuclei"] = df
    res.figures.append(("Volume of matched nuclei: segmented vs true",
                        scatter_figure(df["true volume"], df["measured volume"], "true (µm³)", "segmented (µm³)",
                                       "nuclei_3d")))
    bias = float(np.median((df["measured volume"] - df["true volume"]) / df["true volume"]))
    res.evidence.append(
        f"For the {len(df)} matched nuclei, the segmented volume differs from the true volume by a median "
        f"{np.median(vol):.1%} (median bias {bias:+.1%}) and the mean intensity by {np.median(mean):.1%}.")


@check("VV-WS-01")
def _workspace(ctx, res):
    from napari.components import ViewerModel

    from .. import _measure, _workspace

    sc = ctx.scene("cells_3d")
    sp = sc.spec.spacing
    v = ViewerModel()
    meta = {"ibif_axes": "ZYX", "ibif_voxel_um": dict(zip("ZYX", sp))}
    for c, arr in sc.acquired.items():
        v.add_image(arr, name=c, scale=sp, translate=(2.0, -1.0, 3.5), metadata=meta)
    v.add_labels(sc.nuclei, name="nuclei", scale=sp, translate=(2.0, -1.0, 3.5), metadata=meta)
    v.add_labels(sc.cells, name="cells", scale=sp, translate=(2.0, -1.0, 3.5), metadata=meta)
    tables = {"nuclei": _measure.measure_layer(v, v.layers["nuclei"], [v.layers[c] for c in sc.acquired])}
    _measure.remember(v, tables)
    folder, notes = _workspace.save_workspace(v, ctx.out / "workspace" / "vv")
    w = ViewerModel()
    load_notes = _workspace.load_workspace(w, folder)
    same = [l.name for l in v.layers] == [l.name for l in w.layers]
    arrays = same and all(np.array_equal(np.asarray(a.data), np.asarray(b.data)) for a, b in zip(v.layers, w.layers))
    geometry = same and all(np.allclose(a.scale, b.scale) and np.allclose(a.translate, b.translate)
                            for a, b in zip(v.layers, w.layers))
    restored = _measure.tables_of(w).get("nuclei")
    tables_ok = restored is not None and np.allclose(restored.to_numpy(float), tables["nuclei"].to_numpy(float),
                                                     rtol=1e-12, equal_nan=True)
    res.check("arrays identical", arrays, "is", True)
    res.check("scale and translate identical", geometry, "is", True)
    res.check("measurement table identical", tables_ok, "is", True)
    res.notes += list(notes) + list(load_notes)
    res.evidence.append(
        f"A workspace with {len(v.layers)} layers (3 channels, nuclei and cells, voxel size and offset) and "
        f"its measurement table was saved to {folder.name} and reopened; every array, scale, offset and "
        f"table value came back identical.")


@check("VV-PROT-06")
def _record_complete(ctx, res):
    from napari.components import ViewerModel

    from .. import _measure, _record, _workspace, steps

    sc = ctx.scene("cells_3d")
    sp = tuple(float(s) for s in sc.spec.spacing)
    v = ViewerModel()
    tracker = _record.track(v)
    meta = {"ibif_axes": "ZYX", "ibif_voxel_um": dict(zip("ZYX", sp)), "ibif_source": "cells_3d.tif"}
    names = list(sc.acquired)
    for c, arr in sc.acquired.items():
        v.add_image(arr, name=c, scale=sp, metadata=meta)
    nuc_ch = next((c for c in names if "nuc" in c.lower() or "dapi" in c.lower()), names[-1])
    stepctx = steps.Context(spacing=sp)

    def run(key, inputs, settings, layer_inputs, name, **extra):
        """As the panels do: run the step, add its layer with the step's record."""
        step = steps.get(key)
        out = step.call(inputs, settings, stepctx)["labels"]
        rec = step.record(settings, layer_inputs, **extra)
        return v.add_labels(out, name=name, scale=sp,
                            metadata={**v.layers[next(iter(layer_inputs.values()))].metadata, "ibif_step": rec})

    nuclei = run("segment.classic", {"image": np.asarray(sc.acquired[nuc_ch])}, {"min_size": 30},
                 {"image": nuc_ch}, "nuclei objects")
    expanded = run("secondary.expand", {"objects": nuclei.data}, {"distance": 1.5}, {"objects": nuclei.name},
                   "objects expanded")
    band = run("secondary.logic", {"objects": expanded.data, "second": nuclei.data},
               {"operator": "not", "numbering": "shared"}, {"objects": expanded.name, "second": nuclei.name},
               "band")
    tables = {nuclei.name: _measure.measure_layer(v, nuclei, [v.layers[c] for c in names])}
    _measure.remember(v, tables)
    band.mode = "paint"
    band.paint(tuple(int(s) // 2 for s in band.data.shape), 99)
    band.mode = "pan_zoom"
    expanded.name = "cells"
    v.layers.remove(expanded)
    _record.note(v, "segment.cellpose", {"model": "cpsam"}, "failed", "no GPU", {"image": nuc_ch})

    entries = [e for e in tracker.record if e["step"] not in ("session.started", "file.opened")]
    expected = ["segment.classic", "secondary.expand", "secondary.logic", "measure", "labels.edited",
                "layer.renamed", "layer.removed", "segment.cellpose"]
    statuses = [e["status"] for e in entries]
    res.check("one entry per action, in order", [e["step"] for e in entries] == expected, "is", True)
    res.check("statuses as they were", statuses == ["finished"] * 7 + ["failed"], "is", True)

    ids = {_record.layer_id(layer) for layer in v.layers} | {
        o["id"] for e in tracker.record for o in e.get("outputs") or []}
    complete, linked, same = True, True, True
    by_id = {}
    for e in tracker.record:
        for o in e.get("outputs") or []:
            by_id[o["id"]] = o
    arrays = {_record.layer_id(x): np.asarray(x.data) for x in v.layers}
    arrays[_record.layer_id(expanded)] = np.asarray(expanded.data)
    arrays[_record.layer_id(band)] = None  # edited by hand since: compare with the step's own output
    for e in entries:
        if e["step"] not in ("segment.classic", "secondary.expand", "secondary.logic", "measure"):
            continue
        step = steps.get(e["step"])
        complete &= set(e["settings"]) >= {p.name for p in step.params}
        refs = [r for val in e["inputs"].values() for r in (val if isinstance(val, list) else [val])]
        linked &= all(isinstance(r, dict) and r.get("id") in ids for r in refs)
    # Run each layer step again from its entry alone (its inputs found by id).
    made = {}
    for e in entries:
        if e["step"] not in ("segment.classic", "secondary.expand", "secondary.logic"):
            continue
        step = steps.get(e["step"])
        ins = {k: made.get(r["id"], arrays.get(r["id"])) for k, r in e["inputs"].items()}
        again = step.call(ins, e["settings"], steps.Context(spacing=sp))["labels"]
        out_id = e["outputs"][0]["id"]
        made[out_id] = again
        reference = arrays.get(out_id)
        if reference is not None and not np.array_equal(again, reference):
            same = False
            res.notes.append(f"{e['step']} ({e['id']}) run again from its entry: "
                             f"{int(np.count_nonzero(np.asarray(again) != reference))} voxels differ")
    res.check("every step's entry holds all its settings", complete, "is", True)
    res.check("every input linked to a layer by id", linked, "is", True)
    res.check("each step run again from its entry gives its layer bit for bit", same, "is", True)

    folder, notes = _workspace.save_workspace(v, ctx.out / "workspace" / "record", include_images=True)
    w = ViewerModel()
    load_notes = _workspace.load_workspace(w, folder)
    reopened = _record.record_of(w).entries
    saved = tracker.record.entries
    res.check("the record reopens with the same entries", reopened[:len(saved)] == saved, "is", True)
    res.notes += list(notes) + list(load_notes)
    res.evidence.append(
        f"{len(entries)} actions on cells_3d (threshold + watershed on {nuc_ch}, expand 1.5 µm, NOT, "
        f"Measurements, a painted edit, a rename, a removal and a failed Cellpose run) gave {len(entries)} "
        f"entries in order; each step re-run from its entry alone matched its layer; the record "
        f"({len(saved)} entries) reopened identical from {folder.name}.")


# ---- file reading -----------------------------------------------------------------------------


def _channels_of(layer_data):
    """{name: array} from a reader's (data, kwargs, kind) tuple."""
    data, kw, _ = layer_data
    names = kw["name"] if isinstance(kw["name"], list) else [kw["name"]]
    axis = kw.get("channel_axis")
    if axis is None:
        return {names[0]: np.asarray(data)}, kw
    return {n: np.asarray(np.take(data, i, axis=axis)) for i, n in enumerate(names)}, kw


@check("VV-IO-01")
def _czi(ctx, res):
    from pylibCZIrw import czi as pyczi

    from .._reader import napari_get_reader

    sc = ctx.scene("cells_3d")
    sp = sc.spec.spacing
    chans = {"DAPI": sc.acquired["nuclei"], "AF488": sc.acquired["cytoplasm"]}
    folder = ctx.out / "files"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "vv_cells.czi"
    path.unlink(missing_ok=True)
    with pyczi.create_czi(str(path)) as w:
        for c, arr in enumerate(chans.values()):
            for z in range(arr.shape[0]):
                w.write(arr[z][..., None], plane={"Z": z, "C": c})
        w.write_metadata(channel_names=dict(enumerate(chans)), scale_x=sp[2] * 1e-6, scale_y=sp[1] * 1e-6,
                         scale_z=sp[0] * 1e-6)
    layers = napari_get_reader(str(path))(str(path))
    got, kw = _channels_of(layers[0])
    names_ok = list(got) == [f"vv_cells {n}" for n in chans]
    values_ok = names_ok and all(np.array_equal(got[f"vv_cells {n}"], a) for n, a in chans.items())
    vox = kw["metadata"][0]["ibif_voxel_um"]
    vox_err = max(abs(vox[a] - s) for a, s in zip("ZYX", sp))
    res.check("pixel values identical", values_ok, "is", True)
    res.check("channel names identical", names_ok, "is", True)
    res.check("voxel size error (µm)", vox_err, "<=", 1e-6, "{:.1e}")
    res.metrics = {"names": list(got), "voxel_um": vox, "axes": kw["metadata"][0].get("ibif_axes")}
    res.evidence.append(
        f"A {len(chans)}-channel {sc.nuclei.shape} Z stack written as CZI opened as layers "
        f"{', '.join(got)} with identical pixel values and voxel size {vox} µm.")


@check("VV-IO-02")
def _lif(ctx, res):
    from .._lif import read_lif
    from ._lif_writer import write_lif

    sc = ctx.scene("timelapse_3d")
    sp = sc.spec.spacing
    folder = ctx.out / "files"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "vv_project.lif"
    series = np.stack([sc.acquired["nuclei"], sc.acquired["cytoplasm"]], axis=2)  # T Z C Y X
    single = sc.acquired["nuclei"][:1]  # T=1
    write_lif(path, [("Live", series, ["Blue", "Green"], sp[1], sp[0], 30.0),
                     ("Still", single[:, :, None], ["Gray"], sp[1], sp[0], 1)])
    listed = {}
    ok = True
    vox_err = 0.0
    interval = None
    for index, expected in ((0, {"vv_project Blue": series[:, :, 0], "vv_project Green": series[:, :, 1]}),
                            (1, {"vv_project Gray": single[0]})):
        def choose(title, scenes, index=index):
            listed[title] = [s.name for s in scenes]
            return [index], False

        layers = read_lif(path, choose=choose)
        got, kw = _channels_of(layers[0])
        ok &= list(got) == list(expected) and all(np.array_equal(got[k], expected[k]) for k in expected)
        meta = kw["metadata"][0]
        vox_err = max(vox_err, *(abs(meta["ibif_voxel_um"][a] - s) for a, s in zip("ZYX", sp)))
        if index == 0:
            interval = meta.get("ibif_time_interval_s")
    res.check("both images listed in the chooser", listed.get("vv_project") == ["Live", "Still"], "is", True)
    res.check("pixel values and channel names identical", bool(ok), "is", True)
    res.check("voxel size error (µm)", vox_err, "<=", 1e-6, "{:.1e}")
    res.check("time interval error (s)", abs((interval or 0) - 30.0), "<=", 1e-6, "{:.1e}")
    res.evidence.append(
        "A LIF file with a 3-time-point, 2-channel Z stack and a single image listed both images in the "
        "chooser; each opened with identical pixel values, channel names, voxel size and the 30 s interval.")


# ---- spatial hierarchy -------------------------------------------------------------------------

SPA_CELL, SPA_BAND = 10, 6  # µm per cell; cells per band
SPA_MIX = {0: [0.80, 0.10, 0.10], 1: [0.15, 0.60, 0.25]}  # tubule, interstitium: epithelial / stromal / immune


def _spatial_tissue(seed=0, ncol=48, nrow=24):
    """A viewer with a tissue of square cells (1 µm pixels, touching) in vertical bands
    alternating tubule and interstitium, its measurement table in the cytometry state
    with phenotypes epithelial / stromal / immune; and per cell its band and zone."""
    from napari.components import ViewerModel

    from .. import _cytometry as cy

    rng = np.random.default_rng(seed)
    rows, cols = (a.ravel() for a in np.meshgrid(np.arange(nrow), np.arange(ncol), indexing="ij"))
    band = cols // SPA_BAND
    zone = band % 2
    kind = np.array([rng.choice(3, p=SPA_MIX[z]) for z in zone])
    labels = np.zeros((nrow * SPA_CELL, ncol * SPA_CELL), np.uint16)
    for i, (r, c) in enumerate(zip(rows, cols)):
        labels[r * SPA_CELL:(r + 1) * SPA_CELL, c * SPA_CELL:(c + 1) * SPA_CELL] = i + 1
    table = pd.DataFrame({"label": np.arange(1, len(rows) + 1),
                          "centroid Y (µm)": rows * SPA_CELL + (SPA_CELL - 1) / 2,
                          "centroid X (µm)": cols * SPA_CELL + (SPA_CELL - 1) / 2,
                          "kind": kind.astype(float)})
    from .. import _measure

    viewer = ViewerModel()
    viewer.add_labels(labels, name="cells")
    _measure.remember(viewer, {"cells": table})  # as the Measurements section keeps it
    state = cy.state_of(viewer)
    state.set_table("cells", table, "cells")
    for code, name in ((0, "epithelial"), (1, "stromal"), (2, "immune")):
        state.add_phenotype(name, f"kind == {code}")
    return viewer, state, band, zone


SPA_SETTINGS = {"classes": "phenotype", "class_label": "Phenotypes (deepest)", "method": "radius",
                "radius": 15.0, "k": 10, "n_types": 2, "permutations": 0, "seed": 0}


def _spatial_levels(ctx):
    """The tissue with its two levels (cached for the checks that share it): types of
    the cells (NB), their windows (W) with types of their own (NB2), and regions of the
    tubule windows (R)."""
    if getattr(ctx, "_spatial", None) is not None:
        return ctx._spatial
    from .. import _cytometry as cy

    viewer, s, band, zone = _spatial_tissue()
    s.add_neighbourhoods("NB", SPA_SETTINGS, s.neighbourhood_job(SPA_SETTINGS)())
    s.make_windows_level("NB", "W", select=True)
    level = {**SPA_SETTINGS, "classes": cy.LEVEL_TYPE, "class_label": "types"}
    s.add_neighbourhoods("NB2", level, s.neighbourhood_job(level)())
    window_types = s.column("NB2 neighbourhood").astype(int)
    tubule = int(np.bincount(window_types[zone == 0]).argmax())
    s.make_regions_level("NB2", "R", values=[tubule], touching=True, tau=0.5, min_size=10, select=False)
    s.set_level("Objects")
    ctx._spatial = (viewer, s, band, zone, tubule)
    return ctx._spatial


@check("VV-SPA-01")
def _spa_windows(ctx, res):
    from scipy.spatial.distance import cdist

    viewer, s, band, zone = _spatial_tissue(seed=1)
    points = s.positions()
    near = cdist(points, points) <= SPA_SETTINGS["radius"] + 1e-9
    s.add_neighbourhoods("NB", SPA_SETTINGS, s.neighbourhood_job(SPA_SETTINGS)())
    level = s.make_windows_level("NB", "W", select=False)
    m = s._info["W"]["geometry"]["membership"].toarray().astype(bool)
    seeds = s._info["W"]["geometry"]["seeds"]
    wrong = int((m != near[seeds]).sum())
    memberships = s.column("NB memberships").astype(int)
    res.check("window members different from the cells within the radius", wrong, "==", 0, "{:.0f}")
    res.check("cells whose memberships differ from the cells within the radius of them",
              int((memberships != near.sum(axis=0)).sum()), "==", 0, "{:.0f}")
    k = 6
    nearest = {**SPA_SETTINGS, "method": "nearest", "k": k}
    s.add_neighbourhoods("NBk", nearest, s.neighbourhood_job(nearest)())
    s.make_windows_level("NBk", "Wk", select=False)
    mk = s._info["Wk"]["geometry"]["membership"].toarray().astype(bool)
    sizes = mk.sum(axis=1)
    own = mk[np.arange(len(mk)), s._info["Wk"]["geometry"]["seeds"]]
    # the k nearest by brute force: no other cell is nearer than the farthest member
    d = cdist(points, points)
    farthest = np.array([d[i][mk[i]].max() for i in range(len(mk))])
    closer_left_out = int(sum(((d[i] < farthest[i] - 1e-9) & ~mk[i]).sum() for i in range(len(mk))))
    res.check(f"k = {k}: windows without exactly k + 1 members", int((sizes != k + 1).sum()), "==", 0, "{:.0f}")
    res.check(f"k = {k}: windows missing their own cell", int((~own).sum()), "==", 0, "{:.0f}")
    res.check(f"k = {k}: cells nearer than a window's farthest member left out", closer_left_out, "==", 0,
              "{:.0f}")
    res.check("median memberships per cell (overlap)", float(np.median(memberships)), ">=", 2, "{:.0f}")
    ties = int(sum((np.isclose(d[i], farthest[i]).sum() > 1) for i in range(len(mk))))
    res.metrics = {"cells": len(points), "radius_um": SPA_SETTINGS["radius"], "k": k,
                   "median_memberships": float(np.median(memberships)), "windows_with_tied_kth": ties}
    res.tables["memberships"] = pd.DataFrame({"memberships": memberships, "within_radius": near.sum(axis=0)})
    res.evidence.append(
        f"On {len(points):,} cells on a {SPA_CELL} µm lattice, a window was drawn around every cell. With a "
        f"radius of {SPA_SETTINGS['radius']:g} µm each window held exactly the cells within it (brute force), "
        f"and each cell was a member of as many windows as there are cells within the radius of it (median "
        f"{np.median(memberships):.0f}): windows overlap. With the {k} nearest, every window had exactly "
        f"{k + 1} members including its own cell, although {ties:,} windows had ties at the {k}th distance.")


@check("VV-SPA-02")
def _spa_structure(ctx, res):
    from sklearn.metrics import adjusted_rand_score

    from .. import _cyto_levels

    viewer, s, band, zone, tubule = _spatial_levels(ctx)
    cells_ari = adjusted_rand_score(zone, s.level("Objects").column("NB neighbourhood").astype(int))
    windows_ari = adjusted_rand_score(zone, s.level("W").column("NB2 neighbourhood").astype(int))
    res.check("ARI of the cells' types with the bands", cells_ari, ">=", ctx.limits["spa_cells_ari"])
    res.check("ARI of the windows' types (level 1) with the bands", windows_ari, ">=",
              ctx.limits["spa_windows_ari"])
    own = _cyto_levels.own_rows(s, "R")  # the region of each cell (through its window)
    tubule_bands = sorted(set(band[zone == 0]))
    rows = []
    for r in range(len(s.level("R").table)):
        cells = own == r
        counts = np.bincount(band[cells], minlength=band.max() + 1)
        best = int(counts.argmax())
        rows.append({"region": r + 1, "cells": int(cells.sum()), "band": best,
                     "purity": counts[best] / cells.sum(), "recall": counts[best] / (band == best).sum()})
    table = pd.DataFrame(rows)
    matched = sorted(table["band"]) == tubule_bands
    res.check("one region per tubule band, and no other region", matched, "is", True)
    res.check("lowest purity of a region", table["purity"].min(), ">=", ctx.limits["spa_region_purity"])
    res.check("lowest recall of a band", table["recall"].min(), ">=", ctx.limits["spa_region_recall"])
    res.metrics = {"cells_ari": cells_ari, "windows_ari": windows_ari, "regions": len(table),
                   "tubule_bands": len(tubule_bands)}
    res.tables["regions"] = table
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    shape = (24, 48)
    for ax, values, title in ((axes[0], zone, "truth: tubule (0) / interstitium (1)"),
                              (axes[1], s.level("W").column("NB2 neighbourhood").astype(int),
                               "window types (level 1)"),
                              (axes[2], own + 1, "regions (level 2), 0 = none")):
        ax.imshow(np.asarray(values).reshape(shape), cmap="tab10", interpolation="nearest")
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    res.figures.append(("Truth, the windows' types and the regions, one square per cell", _png(fig)))
    res.evidence.append(
        f"Eight 60 µm bands of cells alternated between tubule and interstitium, with classes drawn at random "
        f"from each band's mix. Neighbourhood types of the cells matched the bands with ARI {cells_ari:.2f}; "
        f"types of their windows, one level up, with ARI {windows_ari:.2f}. Regions of the tubule-type "
        f"windows, joined where their cells touch, gave {len(table)} regions for {len(tubule_bands)} tubule "
        f"bands, one each, at least {table['purity'].min():.0%} pure and holding at least "
        f"{table['recall'].min():.0%} of their band.")


@check("VV-SPA-03")
def _spa_moving(ctx, res):
    import tempfile
    from pathlib import Path

    from napari.components import ViewerModel

    from .. import _cyto_levels, _workspace
    from .. import _cytometry as cy

    viewer, s, band, zone, tubule = _spatial_levels(ctx)
    m_w = s._info["W"]["geometry"]["membership"].toarray() > 0  # windows x cells
    m_r = s._info["R"]["geometry"]["membership"].toarray() > 0  # regions x windows
    down = ((m_r.astype(int) @ m_w.astype(int)).sum(axis=0) > 0)
    name = s.link_selection("R", "all", None, "Objects", select=False)
    got = s.level("Objects").mask("selection", name)
    res.check("cells followed down from the regions that differ", int((got != down).sum()), "==", 0, "{:.0f}")
    epithelial = s.level("Objects").mask("phenotype", "epithelial")
    up = (m_w.astype(int) @ epithelial.astype(int)) > 0
    name = s.link_selection("Objects", "phenotype", "epithelial", "W", select=False)
    got = s.level("W").mask("selection", name)
    res.check("windows followed up from the epithelial cells that differ", int((got != up).sum()), "==", 0,
              "{:.0f}")
    s.set_level("W")
    values = s.column("NB2 neighbourhood").astype(np.int64)
    layer = s.paint(values, "level check", {1: "#ff0000", 2: "#0000ff"})
    seeds = s._info["W"]["geometry"]["seeds"]
    expected = np.zeros(len(s.root.table), np.int64)
    expected[seeds] = values
    lut = np.zeros(int(viewer.layers["cells"].data.max()) + 1, np.int64)
    lut[s.root.table["label"].to_numpy(np.int64)] = expected
    painted_wrong = int((np.asarray(layer.data) != lut[np.asarray(viewer.layers["cells"].data)]).sum())
    res.check("pixels not carrying their cell's own window value", painted_wrong, "==", 0, "{:.0f}")
    s.set_level("Objects")
    new = s.bring_columns("W", ["n objects"], "Objects", "mean")
    n_obj = s.level("W").column("n objects")
    mean = (m_w.T.astype(float) @ n_obj) / np.maximum(m_w.sum(axis=0), 1)
    err = float(np.nanmax(np.abs(s.column(new[0]) - mean)))
    res.check("largest error of a column brought down", err, "<=", ctx.limits["exact_rel"], "{:.1e}")
    with tempfile.TemporaryDirectory() as tmp:
        folder, _notes = _workspace.save_workspace(viewer, Path(tmp) / "w")
        other = ViewerModel()
        _workspace.load_workspace(other, folder)
        r = cy.state_of(other)
        same = r.level_tree() == s.level_tree()
        for level in ("W", "R"):
            a, b = s._info[level]["geometry"]["membership"], r._info[level]["geometry"]["membership"]
            same &= (a != b).nnz == 0
            same &= s.level(level).table.round(9).equals(r.level(level).table.round(9))
    res.check("levels, tables and memberships reopen identical", bool(same), "is", True)
    res.metrics = {"cells_down": int(down.sum()), "windows_up": int(up.sum())}
    res.evidence.append(
        f"On the levels of VV-SPA-02: following all regions down two levels gave exactly the {int(down.sum()):,} "
        f"cells their windows contain; following the epithelial cells up gave exactly the {int(up.sum()):,} "
        "windows with an epithelial member; showing the windows' types on the image put each window's "
        "type on the pixels of the cell it is centred on, and nowhere else; the windows' sizes brought down "
        "to the cells equalled the mean over the windows containing each; and the saved workspace reopened "
        "with the same levels, tables and memberships.")


from . import checks_protocol  # noqa: E402,F401  (registers the protocol checks)
