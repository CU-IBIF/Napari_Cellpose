"""`ibif-napari`: napari with the IBIF napari panel docked (Configuration, Segmentation,
Secondary objects, Measurements, Cytometry, Filament tracing and Save workspace).

Cellpose's model is preloaded in the background.

This is ordinary napari: other plugins install and run as usual (Plugins menu), and
`napari file.nd2` also works because the ND2 reader is a regular napari plugin.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

from ._cellpose import PRELOAD_ENV

PLUGIN = "ibif-napari"


def main(argv=None):
    parser = argparse.ArgumentParser(prog="ibif-napari", description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="ND2, CZI, LIF, TIFF files, .ibif workspaces (or any napari-readable files) to open")
    parser.add_argument("--model", help="Cellpose model to preload (default: the newest built-in)")
    parser.add_argument("--no-preload", action="store_true", help="don't load Cellpose at startup")
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="download the Cellpose model weights, Cellpose 3's models (cyto3, nuclei, cyto2, cyto), "
             "which run next to Cellpose 4, and the models of StarDist (its default), InstanSeg and "
             "Click to segment (its default) when those are installed, then exit (run after installing and after upgrading)",
    )
    parser.add_argument(
        "--no-cellpose3",
        action="store_true",
        help="with --download-models: leave out Cellpose 3's models (about 100 MB)",
    )
    parser.add_argument(
        "--restoration",
        action="store_true",
        help="with --download-models: also Cellpose 3's restoration models for cells (cyto3) and "
             "nuclei (denoise, deblur, upsample, one-click; about 210 MB), for Processing",
    )
    parser.add_argument(
        "--hair-cells",
        action="store_true",
        help="with --download-models: also the hair cell model of the Detect + classify tab (HCAT, "
             "420 MB, from its authors)",
    )
    parser.add_argument(
        "--download-stardist-models",
        nargs="*",
        metavar="MODEL",
        help="download StarDist's pretrained models and exit (default: 2D_versatile_fluo; "
             "'all' for every one); needs the optional StarDist install",
    )
    args = parser.parse_args(argv)

    if args.download_models:
        return download_models(args.model, cellpose3=not args.no_cellpose3, restoration=args.restoration,
                               hair_cells=args.hair_cells)
    if args.download_stardist_models is not None:
        return download_stardist_models(args.download_stardist_models)

    # Show Cellpose's own messages (model loading, 3D progress) in the terminal.
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", "%H:%M:%S"))
    logging.getLogger("cellpose").addHandler(handler)
    logging.getLogger("cellpose").setLevel(logging.INFO)

    # Read by the Cellpose panel when it is created: "0" = don't preload, else a model name.
    os.environ[PRELOAD_ENV] = "0" if args.no_preload else (args.model or "")

    import napari

    viewer = napari.Viewer(title="IBIF napari")
    # One dock with icon buttons for the sections; it opens on Configuration.
    viewer.window.add_plugin_dock_widget(PLUGIN, "IBIF napari")
    for path in args.files:
        ours = path.lower().rstrip("/\\").endswith((".nd2", ".czi", ".lif", ".tif", ".tiff", ".btf", ".ibif"))
        viewer.open(path, plugin=PLUGIN if ours else None)
    napari.run()
    return 0


def download_models(model=None, cellpose3=True, restoration=False, hair_cells=False):
    """The models IBIF napari uses: the installed Cellpose's default (or `model`), Cellpose 3's
    models (run by IBIF napari's copy of Cellpose 3 next to Cellpose 4, or by an environment
    with Cellpose 3: Cellpose keeps its models in one folder for every version), Cellpose 3's
    restoration models for cells and nuclei when `restoration`, the hair cell model when `hair_cells`, and the models of StarDist
    (its default one), InstanSeg and Click to segment (its default one) when those are installed."""
    from . import _cellpose, _clicks, _instanseg, _stardist

    names = [model] if model else _cellpose.builtin_models()[:1]
    stardist, _ = _stardist.available()
    instanseg, _ = _instanseg.available()
    clicks, _ = _clicks.available()
    if not names and not stardist and not instanseg and not clicks and not cellpose3:
        print("Cellpose is not installed.", file=sys.stderr)
        return 1
    for name in names:
        for message in _cellpose.load_model(name, gpu=False):
            print(message, flush=True)
    failed = False
    if cellpose3:
        missing = _cellpose.cellpose3_missing()
        if missing:
            print(f"Cellpose 3's models ({', '.join(missing)}; user guide, 7.1):", flush=True)
            try:
                last = None
                for message in _cellpose.download_cellpose3(missing):
                    if message and message.split(":")[0] != last:  # one line per file, not per MB
                        last = message.split(":")[0]
                        print(message, flush=True)
                print(f"  in {_cellpose.models_dir()}", flush=True)
            except RuntimeError as e:
                print(f"Could not download Cellpose 3's models: {e}", file=sys.stderr)
                failed = True
    if restoration:
        names = [_cellpose.restoration_model(t, k) for k in ("cyto3", "nuclei") for t in _cellpose.RESTORATION_TASKS]
        missing = [n for n in names if not (_cellpose.models_dir() / n).exists()]
        if missing:
            print(f"Cellpose 3's restoration models ({', '.join(missing)}):", flush=True)
        try:
            for name in missing:
                last = None
                for message in _cellpose.ensure_restoration_weights(name):
                    if message and message.split(":")[0] != last:
                        last = message.split(":")[0]
                        print(message, flush=True)
        except RuntimeError as e:
            print(f"Could not download Cellpose 3's restoration models: {e}", file=sys.stderr)
            failed = True
    if stardist and _stardist.download():  # its default model, when it is installed
        print("Could not download StarDist's model; see the user guide, section 7.7.", file=sys.stderr)
        failed = True
    if instanseg and _instanseg.download():
        print("Could not download InstanSeg's models; see the user guide, section 7.8.", file=sys.stderr)
        failed = True
    if clicks and _clicks.download(report=_tenths()):
        print("Could not download Click to segment's model; see the user guide, section 7.10.", file=sys.stderr)
        failed = True
    if hair_cells:
        from . import _detect

        if _detect.download(["hair_cells"], report=_tenths()):
            print("Could not download the hair cell model; see the user guide, section 7.9.", file=sys.stderr)
            failed = True
    if failed:
        return 1
    print("Done.")
    return 0


def _tenths():
    """Prints a download's messages: a line per 10 %, not per MB."""
    last = None

    def report(message):
        nonlocal last
        now = message
        if message.startswith("Downloading"):
            done, total = message.rsplit(": ", 1)[-1].split(" MB")[0].split(" of ")
            now = int(10 * float(done) / max(float(total), 1))
        if now != last:
            last = now
            print(message, flush=True)

    return report


def download_stardist_models(names=None):
    from . import _stardist

    ok, why = _stardist.available()
    if not ok:
        print(why, file=sys.stderr)
        return 1
    failed = _stardist.download(names or None)
    if failed:
        print("Could not download: " + ", ".join(failed) + ". See the user guide, section 7.7, for "
              "downloading them by hand.", file=sys.stderr)
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
