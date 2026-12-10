"""Cytometry steps (P6): gates and phenotypes, and a trained classifier, applied to a table
of objects as the Cytometry workbench applies them (see `ibif_napari.protocol.cytometry`).

They take the whole table of a dataset (every time point and position), not one block."""
from __future__ import annotations

from . import Param, Port, Step, register


def _gate(inputs, settings, ctx):
    from ..protocol import cytometry as pc

    state = pc.build(inputs["table"], settings["analysis"], settings["renames"] or None,
                     image_gates=settings["image_gates"])
    return {"table": pc.typed_table(state), "counts": pc.counts(state)}
    yield  # a generator, like every step


GATE = register(Step(
    key="cytometry.gate", title="Cytometry: gates and phenotypes", section="Cytometry",
    description="The gates drawn on the plot or the image and the phenotypes, applied to every object; "
                "adds a column per gate and per phenotype and the objects' phenotype",
    run=_gate,
    params=(
        Param("analysis", "Gates and phenotypes", "mapping", {"actions": []},
              tip="In the order they were made, as the Cytometry workbench saves them"),
        Param("renames", "Column names", "mapping", {},
              tip="Names in the session (layer names) and what the batch's tables call them"),
        Param("image_gates", "Gates drawn on the image", "choice", "apply", options=("apply", "all"),
              tip="apply: the same area (in µm) on every dataset; all: every object passes"),
    ),
    inputs=(Port("table", "table", "Objects (Measurements)"),),
    outputs=(Port("table", "table", "Objects with gates and phenotypes"),
             Port("counts", "table", "Objects per gate and phenotype")),
))


def _classify(inputs, settings, ctx):
    from ..protocol import cytometry as pc

    yield f"classifying with {settings['model_name'] or settings['model']}"
    table, _info = pc.classify(inputs["table"], settings["model"], settings["name"], settings["population"],
                               settings["model_hash"], settings["columns"] or None, settings["renames"] or None)
    return {"table": table}


CLASSIFY = register(Step(
    key="cytometry.classify", title="Cytometry: classify with a trained model", section="Cytometry",
    description="A trained classifier (a model folder) gives each object a class and its confidence",
    run=_classify,
    params=(
        Param("model", "Model folder", "text", "",
              tip="Found again by its name in the model library (or the batch's models) if it has moved"),
        Param("model_name", "Model", "text", ""),
        Param("model_hash", "Model fingerprint", "text", "",
              tip="The model must be this exact version (empty: any model of that name)"),
        Param("name", "Result name", "text", "Classes", tip="Columns '<name> class', '<name> confidence'…"),
        Param("population", "Objects", "text", "",
              tip="A rule choosing the objects to classify, e.g. `gate: CD3+`; empty: every object"),
        Param("columns", "Feature columns", "mapping", {}, tip="Model feature -> table column, where they differ"),
        Param("renames", "Column names", "mapping", {},
              tip="Names in the session (layer names) and what the batch's tables call them"),
    ),
    inputs=(Port("table", "table", "Objects (Measurements)"),),
    outputs=(Port("table", "table", "Objects with classes"),),
))
