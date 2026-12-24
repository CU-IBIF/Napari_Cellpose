"""Cellpose 3.1.1.3's inference code, copied into IBIF napari so that Cellpose 3's models
(cyto3, nuclei, cyto2, cyto, Cellpose 3 custom models) and its image restoration models
run in the same environment as Cellpose 4.

Copyright (c) 2020 Howard Hughes Medical Institute, by Carsen Stringer and Marius
Pachitariu; BSD-3-Clause, see LICENSE in this folder. VENDORED.md lists the source and every
edit. Nothing here is imported when IBIF napari starts: import a submodule (for example
``from ibif_napari._cellpose3 import models``) when it is needed, since that loads PyTorch.

Plan: docs/cellpose3-port-plan.md.
"""
CELLPOSE_VERSION = "3.1.1.3"
