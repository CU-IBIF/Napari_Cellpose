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
        help="download the Cellpose model weights (and StarDist's default model, when StarDist is "
             "installed) and exit (run once after installing)",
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
        return download_models(args.model)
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


def download_models(model=None):
    from . import _cellpose

    from . import _stardist

    names = [model] if model else _cellpose.builtin_models()[:1]
    stardist, _ = _stardist.available()
    if not names and not stardist:
        print("Cellpose is not installed.", file=sys.stderr)
        return 1
    for name in names:
        for message in _cellpose.load_model(name, gpu=False):
            print(message, flush=True)
    failed = _stardist.download() if stardist else []  # its default model, when it is installed
    if failed:
        print("Could not download StarDist's model; see the user guide, section 7.7.", file=sys.stderr)
        return 1
    print("Done.")
    return 0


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
