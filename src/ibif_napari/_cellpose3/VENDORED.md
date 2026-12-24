# Vendored: Cellpose 3.1.1.3

Source: the `cellpose==3.1.1.3` wheel from PyPI
(`cellpose-3.1.1.3-py3-none-any.whl`, sha256 `0c309f306a8356ba2779054dfd8a1b4a88ea7d6c3388a6fdac99b91b21ce7ff2`),
from https://github.com/MouseLand/cellpose. Licence: BSD-3-Clause, copied unchanged to
`LICENSE`.

Why: one Python environment holds one Cellpose version, and Cellpose 4 cannot run Cellpose
3's networks. With this copy, Cellpose 3's models run next to Cellpose 4 in one environment.
Cellpose 4 rewrote the code that turns flows into masks, so this copies Cellpose 3 whole
rather than reusing Cellpose 4's parts, and its results match real Cellpose 3 exactly
(`tests/test_cellpose3_port.py`). Plan: `docs/cellpose3-port-plan.md`.

## Files

Copied: `models.py`, `core.py`, `dynamics.py`, `transforms.py`, `resnet_torch.py`,
`utils.py`, `metrics.py`, `plot.py`, `denoise.py`.

Not copied: `io.py`, `gui/`, `cli.py`, `__main__.py`, `export.py`, `train.py`,
`segformer.py` (the optional transformer backbone, `backbone="transformer"`, which then
fails to import), `version.py`, `test_mkl.py`. `__init__.py` is IBIF napari's own.

## Edits (every one, also marked `# IBIF napari:` in the code)

| File | Line | Change | Why |
| --- | --- | --- | --- |
| `plot.py` | 9 | `from . import utils, io, transforms` → `from . import utils, transforms` | `io` is not copied; `plot` uses it only to save figures (`show_segmentation`). |
| `denoise.py` | 19–22 | `from cellpose import …` / `from cellpose.core` / `.resnet_torch` / `.models import …` → relative imports, without `io` | These were absolute imports: left as they were, they would load the installed Cellpose 4's modules. `io` is used only by the training functions (`train`, `seg_train_noisy`), which are not used here. |

Everything else is byte-for-byte 3.1.1.3, including MKL-DNN on CPU (it works on
PyTorch 2.16, with FutureWarnings from `torch.utils.mkldnn`, and is what real Cellpose 3
does) and the model folder: `~/.cellpose/models`,
or `CELLPOSE_LOCAL_MODELS_PATH`, shared with Cellpose 4. Cellpose 3's `numpy<2.1` pin is
package metadata, not code: the tests run it on NumPy 2.

## Updating

Do not edit these files beyond the table above. If a newer PyTorch or NumPy breaks them,
make the smallest fix, add it to the table and mark it in the code, and re-run
`tests/test_cellpose3_port.py`. Its references were made with real Cellpose 3.1.1.3 by
`tests/make_cellpose3_reference.py`.
