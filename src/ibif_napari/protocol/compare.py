"""Comparing a protocol's test results with the session's own (RQ-PROT-06): object counts,
the mean IoU of matched objects, and differences between measurement tables."""
from __future__ import annotations

import numpy as np


def place(labels, shape, offset):
    """`labels` placed at pixel `offset` in a zero array of `shape` (e.g. a result made on a
    region crop, against one of the whole image); parts outside are dropped."""
    labels = np.asarray(labels)
    if labels.shape == tuple(shape) and not any(offset):
        return labels
    out = np.zeros(shape, labels.dtype)
    src, dst = [], []
    for n, size, off in zip(labels.shape, shape, offset):
        a, b = max(0, off), min(size, off + n)
        if b <= a:
            return out
        dst.append(slice(a, b))
        src.append(slice(a - off, b - off))
    out[tuple(dst)] = labels[tuple(src)]
    return out


def compare_labels(test, session):
    """How alike two label images of the same shape are: counts, each test object's best IoU
    with a session object, their mean, and how many match (IoU ≥ 0.5)."""
    a, b = np.asarray(test), np.asarray(session)
    if a.shape != b.shape:
        raise ValueError(f"the results differ in size: {a.shape} and {b.shape}")
    ids_a, ids_b = np.unique(a[a > 0]), np.unique(b[b > 0])
    out = {"test_objects": int(len(ids_a)), "session_objects": int(len(ids_b)), "identical": bool(np.array_equal(a, b))}
    if not len(ids_a) or not len(ids_b):
        out.update(mean_iou=1.0 if not len(ids_a) and not len(ids_b) else 0.0, matched=0)
        return out
    both = (a > 0) & (b > 0)
    pairs, counts = np.unique(np.stack([a[both], b[both]]), axis=1, return_counts=True)
    size_a = dict(zip(*np.unique(a[a > 0], return_counts=True)))
    size_b = dict(zip(*np.unique(b[b > 0], return_counts=True)))
    best = {int(i): 0.0 for i in ids_a}
    for (i, j), n in zip(pairs.T, counts):
        iou = n / (size_a[i] + size_b[j] - n)
        if iou > best[int(i)]:
            best[int(i)] = float(iou)
    values = np.array(list(best.values()))
    out.update(mean_iou=round(float(values.mean()), 4), matched=int((values >= 0.5).sum()))
    return out


def compare_tables(test, session, key="label"):
    """Rows of each, and per numeric column the largest difference between rows of the same
    object (matched on `key`, with the time point / position columns if both have them)."""
    out = {"test_rows": int(len(test)), "session_rows": int(len(session)), "columns": {}}
    keys = [c for c in ("T", "P", "position", key) if c in test.columns and c in session.columns]
    if key not in keys:
        return out
    joined = test.merge(session, on=keys, suffixes=(" test", " session"))
    out["matched_rows"] = int(len(joined))
    for c in test.columns:
        if c in keys or c not in session.columns:
            continue
        x, y = joined.get(f"{c} test"), joined.get(f"{c} session")
        if x is None or y is None or not (np.issubdtype(x.dtype, np.number) and np.issubdtype(y.dtype, np.number)):
            continue
        diff = (x.astype(float) - y.astype(float)).abs()
        out["columns"][c] = round(float(diff.max()), 6) if len(diff) else 0.0
    return out


def summary_line(name, result):
    """One line for the editor's status."""
    if "mean_iou" in result:
        same = " (identical)" if result.get("identical") else ""
        return (f"{name}: {result['test_objects']} objects (session {result['session_objects']}), "
                f"mean IoU {result['mean_iou']:.3f}, {result['matched']} matched{same}")
    worst = max(result["columns"].items(), key=lambda kv: kv[1], default=None)
    return (f"{name}: {result['test_rows']} rows (session {result['session_rows']})"
            + (f", largest difference {worst[1]:.4g} in {worst[0]}" if worst else ""))


__all__ = ["place", "compare_labels", "compare_tables", "summary_line"]
