"""Real-data acceptance of protocols (plan §5.3, P7): a batch's results on the dataset the
protocol was built on, against the interactive session's own, and a random sample of
objects on the other datasets to check by eye.

    ibif-napari-vv acceptance SESSION.ibif RESULTS --built-on embryo1 [--cytometry export.csv]

SESSION.ibif is the workspace saved after working the protocol out; RESULTS the batch's
results folder (here, or fetched from the cluster). Writes RESULTS/acceptance/ with
acceptance.md (the comparison, to attach to the sign-off) and sample.csv (objects to check).

Limits are VV-PROT-01's: labels made on the CPU identical and their tables equal; labels made
by Cellpose, StarDist or InstanSeg (or on a GPU) a mean IoU of at least 0.99.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

GPU_KEYS = ("segment.cellpose", "segment.stardist", "segment.instanseg", "segment.detect")
MIN_IOU = 0.99
TABLE_TOL = 1e-6  # relative, for tables of identical labels
CYTO_PREFIXES = ("gate: ", "image gate: ", "in phenotype: ")
CYTO_COLUMNS = ("phenotype", "phenotype path")


def _workspace(path):
    path = Path(path)
    state = json.loads((path / "workspace.json").read_text(encoding="utf-8"))
    labels = {e["name"]: path / e["file"] for e in state.get("layers", []) if e.get("type") == "labels" and e.get("file")}
    tables = {name: path / rel for name, rel in (state.get("measurements") or {}).items()}
    return labels, tables


def _made_by(report):
    """{output name: (step key, where it ran)} from a dataset's report.json."""
    out = {}
    for s in report.get("steps", []):
        for o in s.get("outputs", []):
            out[o.get("name")] = (s.get("key", ""), str(s.get("ran_on", "")))
    return out


def _read_labels(path):
    import tifffile

    return np.asarray(tifffile.imread(path))


def compare_dataset(session, dataset, cytometry=None):
    """The rows of the comparison: (what, name, result, passed, detail)."""
    import pandas as pd

    from ..protocol.compare import compare_labels, compare_tables

    labels, tables = _workspace(session)
    dataset = Path(dataset)
    report = json.loads((dataset / "report.json").read_text(encoding="utf-8"))
    made_by = _made_by(report)
    rows, exact = [], {}
    for name, path in labels.items():
        out = dataset / f"{name}.tif"
        if not out.exists():
            continue
        batch, mine = _read_labels(out), _read_labels(path)
        if batch.shape != mine.shape and batch.squeeze().shape == mine.squeeze().shape:
            batch, mine = batch.squeeze(), mine.squeeze()
        try:
            r = compare_labels(batch, mine)
        except ValueError as e:
            rows.append(("labels", name, str(e), False, ""))
            continue
        key, ran_on = made_by.get(name, ("", ""))
        gpu = key in GPU_KEYS or "gpu" in ran_on.lower() or "server" in ran_on.lower()
        exact[name] = r["identical"]
        if r["identical"]:
            ok, limit = True, "identical"
        elif gpu:
            ok, limit = r["mean_iou"] >= MIN_IOU, f"mean IoU ≥ {MIN_IOU} ({key or 'GPU'})"
        else:
            ok, limit = False, "identical (CPU step)"
        rows.append(("labels", name, f"{r['test_objects']} objects (session {r['session_objects']}), mean IoU "
                     f"{r['mean_iou']:.4f}" + (", identical" if r["identical"] else ""), ok, limit))
    for name, path in tables.items():
        out = dataset / f"{name}.csv"
        if not out.exists():
            continue
        batch, mine = pd.read_csv(out), pd.read_csv(path)
        r = compare_tables(batch, mine)
        worst = max(r["columns"].items(), key=lambda kv: kv[1], default=(None, 0.0))
        scale = float(np.nanmax(np.abs(mine[worst[0]].to_numpy(float)))) if worst[0] in mine.columns else 1.0
        rel = worst[1] / scale if scale else worst[1]
        labels_exact = all(exact.values()) if exact else True
        if labels_exact:
            ok = r["test_rows"] == r["session_rows"] == r.get("matched_rows", -1) and rel <= TABLE_TOL
            limit = "equal (labels identical)"
        else:
            ok = None
            limit = ("reported (the labels differ within the GPU limit)" if all(r[3] for r in rows if r[0] == "labels")
                     else "not judged: the labels differ")
        rows.append(("table", name, f"{r['test_rows']} rows (session {r['session_rows']}), largest difference "
                     f"{worst[1]:.3g}" + (f" in {worst[0]}" if worst[0] else ""), ok, limit))
    if cytometry is not None:
        rows.extend(compare_cytometry(cytometry, dataset))
    return rows, report


def compare_cytometry(export, dataset):
    """The workbench's Export… against the batch's last Cytometry table: gate, phenotype and
    class columns of the same objects."""
    import pandas as pd

    mine = pd.read_csv(export)
    found = sorted(Path(dataset).glob("* cytometry.csv"))
    if not found:
        return [("cytometry", Path(export).name, "the batch wrote no Cytometry table", False, "")]
    rows = []
    for out in found:
        batch = pd.read_csv(out)
        keys = [k for k in ("T", "P", "label") if k in batch.columns and k in mine.columns]
        cols = [c for c in mine.columns if c in batch.columns and (c.startswith(CYTO_PREFIXES) or c in CYTO_COLUMNS
                                                                   or c.endswith((" class", " class name")))]
        joined = batch.merge(mine, on=keys, suffixes=(" batch", " session"))
        differ = {c: int((joined[f"{c} batch"].fillna("").astype(str)
                          != joined[f"{c} session"].fillna("").astype(str)).sum()) for c in cols}
        bad = {c: n for c, n in differ.items() if n}
        ok = bool(cols) and len(joined) == len(mine) == len(batch) and not bad
        detail = (f"{len(joined)} objects matched of {len(mine)} (batch {len(batch)}), {len(cols)} columns compared"
                  + (": differ in " + ", ".join(f"{c} ({n})" for c, n in bad.items()) if bad else ", all equal"))
        rows.append(("cytometry", out.stem, detail, ok, "identical gate, phenotype and class columns"))
    return rows


def sample_objects(results, skip, n=20, seed=0):
    """`n` random objects of each labels result of every dataset but `skip`: where to look."""
    import pandas as pd
    import tifffile

    rng = np.random.default_rng(seed)
    out = []
    for ds in sorted(p for p in Path(results).iterdir() if (p / "report.json").exists() and p.name != skip):
        report = json.loads((ds / "report.json").read_text(encoding="utf-8"))
        names = [o["name"] for o in report.get("outputs", []) if o.get("kind") == "labels"]
        for name in names:
            path = ds / f"{name}.tif"
            if not path.exists():
                continue
            lab = np.asarray(tifffile.imread(path))
            ids = np.unique(lab[lab > 0])
            for i in rng.choice(ids, size=min(n, len(ids)), replace=False) if len(ids) else []:
                where = np.argwhere(lab == i)
                centre = where.mean(axis=0).round().astype(int).tolist()
                out.append({"dataset": ds.name, "result": name, "label": int(i),
                            "position (index)": " ".join(str(c) for c in centre), "voxels": int(len(where)),
                            "correct (y/n)": "", "note": ""})
    return pd.DataFrame(out, columns=["dataset", "result", "label", "position (index)", "voxels",
                                      "correct (y/n)", "note"])


def run(session, results, built_on, cytometry=None, n=20, seed=0, out=None):
    """Compare and sample; write acceptance.md and sample.csv. Returns (passed, folder)."""
    from .. import __version__

    results = Path(results)
    out = Path(out) if out else results / "acceptance"
    out.mkdir(parents=True, exist_ok=True)
    rows, report = compare_dataset(session, results / built_on, cytometry)
    sample = sample_objects(results, built_on, n=n, seed=seed)
    sample.to_csv(out / "sample.csv", index=False)
    checked = [r for r in rows if r[3] is not None]
    passed = bool(checked) and all(r[3] for r in checked)
    batch = {}
    if (results / "batch.json").exists():
        batch = json.loads((results / "batch.json").read_text(encoding="utf-8"))
    datasets = batch.get("datasets") or []
    mark = {True: "PASS", False: "FAIL", None: "reported"}
    lines = [
        "# Protocol acceptance: comparison with the interactive session", "",
        f"- Session workspace: `{Path(session).name}`",
        f"- Batch results: `{results}` ({len(datasets) or '?'} datasets"
        + (f", {sum(d.get('status') == 'finished' for d in datasets)} finished" if datasets else "") + ")",
        f"- Protocol built on: **{built_on}**; protocol `{report.get('protocol', {}).get('name') or '(unnamed)'}`",
        f"- IBIF napari {report.get('versions', {}).get('ibif-napari', '?')} in the batch, {__version__} here",
        f"- Result: **{'PASS' if passed else 'FAIL'}** (limits of VV-PROT-01)", "",
        "| What | Name | Result | Limit | Verdict |", "|---|---|---|---|---|",
        *[f"| {w} | {name} | {res} | {lim} | {mark[ok]} |" for w, name, res, ok, lim in rows],
        "", "## Objects to check by eye", "",
        f"`sample.csv` lists {len(sample)} objects ({n} per result and dataset, seed {seed}) of the "
        f"{sample['dataset'].nunique() if len(sample) else 0} other datasets. Open each dataset's workspace "
        "(`<dataset>/<dataset>.ibif`), go to each object (its position is in pixels: [T] [Z] Y X) and fill in "
        "*correct (y/n)*: is it one whole object, not two merged or one split, nothing missed around it?",
        "",
    ]
    (out / "acceptance.md").write_text("\n".join(lines), encoding="utf-8")
    return passed, out


def main(args):
    passed, out = run(args.session, args.results, args.built_on, cytometry=args.cytometry, n=args.sample,
                      seed=args.seed, out=args.out)
    print((out / "acceptance.md").read_text(encoding="utf-8"))
    print(f"Written: {out / 'acceptance.md'}, {out / 'sample.csv'}")
    return 0 if passed else 1
