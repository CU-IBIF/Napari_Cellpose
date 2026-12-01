"""Steps planned for later ("coming soon"). They are listed in the library with their
planned settings so the pipeline's shape is visible, but they have no implementation
and cannot be added to a pipeline. Each is a project of its own (see
docs/processing-and-inclusions-plan.md, section 4). Deconvolution, the other stub, is built
(deconvolution.py, docs/dl-restoration-plan.md D1)."""
from __future__ import annotations

from . import register
from .base import COMING_SOON, Param, StepSpec

ILLUMINATION = register(StepSpec(
    key="illumination",
    title="Illumination correction (BaSiC)",
    category="Intensity",
    status=COMING_SOON,
    description=(
        "Corrects uneven illumination across the field (flat-field and dark-field, as BaSiC "
        "estimates them from the images themselves, Peng et al. 2017) and the loss of "
        "intensity with depth in Z stacks. Feature coming soon."),
    params=(
        Param("flatfield", "Flat-field", "bool", True, "Correct the uneven brightness across the field"),
        Param("darkfield", "Dark-field", "bool", False, "Also correct the camera offset pattern"),
        Param("smoothness", "Smoothness", "float", 1.0, "How smooth the estimated fields are",
              minimum=0.1, maximum=10.0, step=0.1),
        Param("z_decay", "Z intensity decay", "bool", False, "Correct the dimming with depth in a Z stack"),
        Param("estimate_from", "Estimate from", "choice", "this image",
              "Images the correction is estimated from", options=("this image", "every position")),
    ),
))
