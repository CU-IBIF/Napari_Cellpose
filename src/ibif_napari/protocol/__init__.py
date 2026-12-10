"""Experiment records, protocols and the protocol runner.

See docs/protocols-and-batch-plan.md. This package is headless: it imports neither napari
nor Qt. The napari side (following a viewer's layers into its record) is `ibif_napari._record`.
"""
from __future__ import annotations

from .methods import methods_text  # noqa: F401
from .record import ExperimentRecord, environment, file_info, sha256  # noqa: F401
from .format import Protocol  # noqa: F401


def make_protocol(entries, targets, **kw):
    """See `protocol.make.make_protocol`."""
    from .make import make_protocol as make

    return make(entries, targets, **kw)
