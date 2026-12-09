import numpy as np
import pandas as pd
import pytest

pytest.importorskip("napari")

from test_secondary_widget import make_viewer  # noqa: E402

from ibif_napari._measure import tables_of  # noqa: E402
from ibif_napari._measure_widget import COMBINED, MeasureWidget  # noqa: E402
from ibif_napari._secondary import seeded_cells  # noqa: E402


def test_measurements_panel(qtbot, tmp_path):
    v = make_viewer()  # T=2 Z=3 membrane + DAPI channels; nuclei labels cropped to a region
    nuclei = v.layers["nuclei"]
    cells = np.stack([seeded_cells(nuclei.data[t], v.layers["s Membrane"].data[t, :, 5:35, 0:50],
                                   spacing=(2, .5, .5), factor=0.5, smooth=0)[0] for t in range(2)])
    v.add_labels(cells, name="cells", scale=nuclei.scale, translate=nuclei.translate, metadata=dict(nuclei.metadata))
    w = MeasureWidget(v)
    qtbot.addWidget(w)
    assert not w.save_btn.isEnabled()
    w.measure()
    assert "Tick at least one" in w.status.text()

    w.check(objects=["nuclei", "cells"], channels=["s Membrane"])
    w.measure()
    qtbot.waitUntil(lambda: w._worker is None, timeout=30000)
    assert w.status.text().startswith("Measured nuclei: 4, cells: 4")
    assert [w.view.itemText(i) for i in range(w.view.count())] == ["nuclei", "cells", COMBINED]
    combined = w.tables[COMBINED]
    assert list(combined[["T", "label"]].itertuples(index=False, name=None)) == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert "nuclei: volume (µm³)" in combined and "cells: s Membrane mean" in combined
    # Nucleus volume: 49 px per plane x 3 planes x 2 x 0.5 x 0.5 µm³.
    assert combined["nuclei: volume (µm³)"].iloc[0] == pytest.approx(49 * 3 * 0.5)
    # Membrane intensity inside nucleus 1 (cell interior, 0.3) and whole cell 1 (includes membrane).
    assert combined["nuclei: s Membrane mean"].iloc[0] == pytest.approx(0.3)
    assert combined["cells: s Membrane max"].iloc[0] == pytest.approx(1.0)
    assert w.model.rowCount() == 4 and tables_of(v)[COMBINED] is combined
    record = w.tables["cells"].attrs["ibif_step"]
    assert record["key"] == "measure" and record["settings"] == {"units": "µm", "inclusions": False}
    assert record["inputs"] == {"labels": "cells", "channels": ["s Membrane"]}
    # Saved with the workspace and restored with the tables.
    from napari.components import ViewerModel

    from ibif_napari._workspace import load_workspace, save_workspace

    folder, _ = save_workspace(v, tmp_path / "ws")
    v2 = ViewerModel()
    load_workspace(v2, folder)
    assert tables_of(v2)["cells"].attrs["ibif_step"] == record

    # Clicking a row goes to that object: time point 1, nucleus 2.
    assert w.proxy_row(T=1, label=2).row() == 3  # shown in natural order
    w._go_to(w.proxy_row(T=1, label=2))
    assert v.dims.current_step[0] == 1 and nuclei.selected_label == 2
    camera = getattr(getattr(v, "scene", None), "camera", None) or v.camera
    assert camera.center[-1] == pytest.approx(combined["nuclei: centroid X (µm)"].iloc[3])

    paths = w.save_all(tmp_path)
    assert sorted(p.split("/")[-1] for p in paths) == [
        "all objects measurements.csv", "cells measurements.csv", "nuclei measurements.csv"]
    assert pd.read_csv(tmp_path / "all objects measurements.csv").shape == combined.shape
    w.view.setCurrentText("nuclei")
    assert w.save_table(str(tmp_path / "n.xlsx")).endswith("n.xlsx")


def test_inclusions_numbered_one_by_one_are_not_joined(qtbot):
    """The layer of inclusions numbered one by one gets its own table with a 'parent'
    column; it is not joined by label number with the objects it lies in."""
    v = make_viewer()
    nuclei = v.layers["nuclei"]
    spots = np.zeros_like(nuclei.data)
    single = np.zeros(nuclei.data.shape, np.uint32)
    for t in range(2):
        spots[t, :, 14, 13] = spots[t, :, 14, 16] = 1  # two in nucleus 1 (centre x=15)
        single[t, :, 14, 13], single[t, :, 14, 16] = 1, 2
    common = dict(scale=nuclei.scale, translate=nuclei.translate)
    v.add_labels(single, name="spots inclusions", **common,
                 metadata={**nuclei.metadata, "ibif_inclusion_ids": True, "ibif_seeds": "nuclei"})
    v.add_labels(spots, name="spots", **common, metadata={**nuclei.metadata, "ibif_inclusions": True,
                                                          "ibif_inclusion_layer": "spots inclusions"})
    w = MeasureWidget(v)
    qtbot.addWidget(w)
    w.check(objects=["nuclei", "spots", "spots inclusions"])
    w.measure()
    qtbot.waitUntil(lambda: w._worker is None, timeout=30000)
    combined = w.tables[COMBINED]
    assert not any(c.startswith("spots inclusions:") for c in combined.columns)
    assert list(combined.dropna(subset=["spots: inclusions"])["spots: inclusions"]) == [2, 2]
    per = w.tables["spots inclusions"]
    assert list(per["parent"]) == [1, 1, 1, 1] and list(per["label"]) == [1, 2, 1, 2]


def test_renamed_layers_can_still_be_measured(qtbot):
    """Renaming layers (e.g. 'DAPI stardist' to 'nuclei') updates the panels' lists and the
    links between layers, so they can still be ticked and measured, with their parent and
    inclusion counts."""
    from napari.components import ViewerModel

    from ibif_napari._measure import measure_layer

    v = ViewerModel()
    w = MeasureWidget(v)
    qtbot.addWidget(w)
    nuclei = np.zeros((40, 40), np.uint16)
    nuclei[5:20, 5:20], nuclei[22:38, 22:38] = 1, 2
    spots = np.zeros_like(nuclei)
    single = np.zeros(nuclei.shape, np.uint32)
    for k, (y, x, parent) in enumerate(((8, 8, 1), (9, 10, 1), (30, 30, 2)), start=1):
        spots[y:y + 2, x:x + 2], single[y:y + 2, x:x + 2] = parent, k  # two touching spots in nucleus 1
    v.add_image(np.random.rand(40, 40).astype(np.float32), name="GFP")
    v.add_labels(nuclei, name="DAPI stardist")
    v.add_labels(single, name="DAPI stardist spots inclusions",
                 metadata={"ibif_inclusion_ids": True, "ibif_seeds": "DAPI stardist"})
    v.add_labels(spots, name="DAPI stardist spots", metadata={
        "ibif_inclusions": True, "ibif_inclusion_layer": "DAPI stardist spots inclusions",
        "ibif_seeds": "DAPI stardist"})
    v.layers["DAPI stardist"].name = "nuclei"
    v.layers["DAPI stardist spots inclusions"].name = "vesicles each"
    v.layers["DAPI stardist spots"].name = "vesicles"
    assert [w.objects.item(i).text() for i in range(w.objects.count())] == ["nuclei", "vesicles each", "vesicles"]
    assert v.layers["vesicles"].metadata["ibif_inclusion_layer"] == "vesicles each"
    assert v.layers["vesicles each"].metadata["ibif_seeds"] == "nuclei"
    w.check(objects=["nuclei", "vesicles", "vesicles each"], channels=["GFP"])
    w.measure()
    qtbot.waitUntil(lambda: w._worker is None, timeout=30000)
    assert w.status.text().startswith("Measured nuclei: 2, vesicles each: 3, vesicles: 2")
    assert list(measure_layer(v, v.layers["vesicles each"])["parent"]) == [1, 1, 2]
    # Counted by the inclusions layer (the touching pair is two), not by connected pieces.
    assert list(measure_layer(v, v.layers["vesicles"])["inclusions"]) == [2, 1]


def test_inclusions_are_summarised_in_the_objects_around_them(qtbot):
    """Vesicles found in the cytoplasm are summarised in the cells (which hold them) and in
    the nuclei (which do not); the inclusion layers themselves get no summary."""
    from napari.components import ViewerModel

    v = ViewerModel()
    w = MeasureWidget(v)
    qtbot.addWidget(w)
    cells = np.zeros((40, 60), np.uint16)
    cells[2:38, 2:29], cells[2:38, 31:58] = 1, 2
    nuclei = np.zeros_like(cells)
    nuclei[15:25, 10:20], nuclei[15:25, 40:50] = 1, 2
    single = np.zeros(cells.shape, np.uint32)
    single[4:6, 4:6], single[30:34, 4:8], single[4:7, 34:37] = 1, 2, 3  # 4 + 16 px in cell 1, 9 in cell 2
    gfp = np.where(single > 0, 100.0, 1.0).astype(np.float32)
    v.add_image(gfp, name="GFP")
    v.add_labels(cells, name="cells")
    v.add_labels(nuclei, name="nuclei")
    v.add_labels(single, name="vesicles", metadata={"ibif_inclusion_ids": True, "ibif_seeds": "cytoplasm"})
    assert w.summarise.isChecked()
    w.check(objects=["cells", "nuclei"], channels=["GFP"])
    w.measure()
    qtbot.waitUntil(lambda: w._worker is None, timeout=30000)
    c = w.tables["cells"].set_index("label")
    assert list(c["vesicles count"]) == [2, 1]
    assert c.loc[1, "vesicles mean area (px²)"] == 10 and c.loc[1, "vesicles total area (px²)"] == 20
    assert c.loc[1, "vesicles area fraction"] == pytest.approx(20 / (36 * 27))
    assert c.loc[2, "vesicles GFP mean"] == 100 and c.loc[2, "vesicles GFP total"] == 900
    assert list(w.tables["nuclei"]["vesicles count"]) == [0, 0]
    assert "cells: vesicles count" in w.tables[COMBINED]
    assert "Inclusions summarised: vesicles in cells; vesicles in nuclei" in w.status.text()
    # Off: no summary columns.
    w.summarise.setChecked(False)
    w.measure()
    qtbot.waitUntil(lambda: w._worker is None, timeout=30000)
    assert "vesicles count" not in w.tables["cells"]
