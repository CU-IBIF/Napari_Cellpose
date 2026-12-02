import numpy as np
import pandas as pd
import pytest

from ibif_napari._measure import combine, measure_block, save_table


def test_measure_block_2d():
    labels = np.zeros((10, 10), np.uint16)
    labels[1:3, 1:4] = 4  # 6 px
    labels[6:9, 6:9] = 7  # 9 px
    image = np.arange(100, dtype=np.float32).reshape(10, 10)
    t = measure_block(labels, {"GFP": image}, spacing=(0.5, 0.5), origin=(10.0, 20.0))
    assert list(t["label"]) == [4, 7] and list(t["voxels"]) == [6, 9]
    assert t["area (µm²)"].tolist() == pytest.approx([1.5, 2.25])
    obj = image[labels == 4]
    row = t.iloc[0]
    for stat, value in (("mean", obj.mean()), ("median", np.median(obj)), ("min", obj.min()),
                        ("max", obj.max()), ("std", obj.std()), ("sum", obj.sum())):
        assert row[f"GFP {stat}"] == pytest.approx(value)
    assert row["centroid Y (µm)"] == pytest.approx(10 + 1.5 * 0.5)
    assert row["centroid X (µm)"] == pytest.approx(20 + 2 * 0.5)
    assert row["equivalent diameter (µm)"] == pytest.approx(np.sqrt(4 * 1.5 / np.pi))


def test_measure_block_3d_and_empty():
    labels = np.zeros((4, 6, 6), np.uint8)
    labels[1:3, 2:4, 2:4] = 1  # 8 voxels of 2 x 0.5 x 0.5 µm
    t = measure_block(labels, spacing=(2, 0.5, 0.5))
    assert t["volume (µm³)"].tolist() == pytest.approx([8 * 0.5])
    assert t["centroid Z (µm)"].tolist() == pytest.approx([3.0])
    assert len(measure_block(np.zeros((4, 4), np.uint8))) == 0
    with pytest.raises(ValueError, match="differ in size"):
        measure_block(labels, {"x": np.zeros((2, 2))})


def test_combine_and_save(tmp_path):
    nuclei = pd.DataFrame({"T": [0, 0, 1], "label": [1, 2, 1], "area (µm²)": [5.0, 6.0, 7.0]})
    cells = pd.DataFrame({"T": [0, 1, 1], "label": [1, 1, 3], "area (µm²)": [20.0, 21.0, 9.0],
                          "GFP mean": [1.0, 2.0, 3.0]})
    c = combine({"nuclei": nuclei, "cells": cells})
    assert list(c.columns) == ["T", "label", "nuclei: area (µm²)", "cells: area (µm²)", "cells: GFP mean"]
    assert len(c) == 4  # (0,1) (0,2) (1,1) (1,3)
    row = c[(c["T"] == 0) & (c["label"] == 1)].iloc[0]
    assert row["nuclei: area (µm²)"] == 5 and row["cells: area (µm²)"] == 20
    assert np.isnan(c[(c["T"] == 0) & (c["label"] == 2)]["cells: area (µm²)"]).all()  # nucleus without cell
    csv = save_table(c, tmp_path / "m.csv")
    assert pd.read_csv(csv).shape == c.shape
    xlsx = save_table(c, tmp_path / "m.xlsx")
    assert pd.read_excel(xlsx).shape == c.shape


def test_structures_link_to_their_cell_and_count_inclusions():
    """nuclei -> cytoplasm -> vesicles: the vesicles inside cytoplasm 1 are one object
    numbered 1, so they share a row with nucleus 1 and cytoplasm 1."""
    from ibif_napari._secondary import structures

    cells = np.zeros((20, 40), np.uint16)
    cells[2:18, 2:18], cells[2:18, 22:38] = 1, 2
    nuclei = np.zeros_like(cells)
    nuclei[7:13, 7:13], nuclei[7:13, 27:33] = 1, 2
    cyto = np.where(nuclei > 0, 0, cells)
    img = np.zeros(cells.shape, np.float32)
    img[3:5, 3:5] = img[15:17, 15:17] = img[3:5, 35:37] = 1.0  # 2 vesicles in cell 1, 1 in cell 2
    img[9:11, 9:11] = 1.0  # inside nucleus 1: not in the cytoplasm, so not a vesicle
    vesicles, _ = structures(cyto, img, kind="regions", smooth=0)
    t = combine({
        "nuclei": measure_block(nuclei),
        "cytoplasm": measure_block(cyto),
        "vesicles": measure_block(vesicles, {"GFP": img}, inclusions=True),
    })
    assert list(t["label"]) == [1, 2]
    assert list(t["vesicles: inclusions"]) == [2, 1]
    assert list(t["vesicles: voxels"]) == [8, 4]
    assert list(t["nuclei: voxels"]) == [36, 36] and list(t["cytoplasm: voxels"]) == [220, 220]
    assert "inclusions" not in measure_block(cells).columns


def test_old_pieces_names_are_upgraded_to_inclusions():
    from ibif_napari._measure import upgrade_name, upgrade_names, upgrade_table

    assert upgrade_name("pieces") == "inclusions"
    assert upgrade_name("vesicles: pieces") == "vesicles: inclusions"
    assert upgrade_name("my pieces mean") == "my pieces mean"  # a channel that happens to say "pieces"
    assert upgrade_name(3) == 3
    t = upgrade_table(pd.DataFrame({"label": [1], "pieces": [2], "cells: pieces": [2]}))
    assert list(t.columns) == ["label", "inclusions", "cells: inclusions"]
    state = {"gates": [{"x": "vesicles: pieces", "y": "area (µm²)"}], "features": ["pieces", "label"],
             "vesicles: pieces": {"min": 1}}
    assert upgrade_names(state) == {"gates": [{"x": "vesicles: inclusions", "y": "area (µm²)"}],
                                    "features": ["inclusions", "label"], "vesicles: inclusions": {"min": 1}}


def test_short_label_of_inclusions():
    from ibif_napari._cyto_labels import short_names

    labels = short_names(["vesicles: inclusions", "vesicles: volume (µm³)"])
    assert "incl" in labels["vesicles: inclusions"]


def test_count_pieces_is_kept_as_an_alias():
    from ibif_napari import _secondary

    assert _secondary.count_pieces is _secondary.count_inclusions
    assert measure_block(np.ones((3, 3), np.uint8), pieces=True)["inclusions"].tolist() == [1]


def test_inclusions_summarised_in_their_objects():
    from ibif_napari._measure import summarise_inclusions

    cells = pd.DataFrame({"T": [0, 0, 1], "label": [1, 2, 1], "area (µm²)": [100.0, 50.0, 80.0]})
    inc = pd.DataFrame({"T": [0, 0, 0, 1, 0], "label": [1, 2, 3, 1, 4], "parent": [1, 1, 2, 1, 0],
                        "area (µm²)": [2.0, 4.0, 5.0, 8.0, 9.0], "GFP mean": [10.0, 20.0, 30.0, 40.0, 99.0],
                        "GFP sum": [20.0, 80.0, 150.0, 320.0, 99.0]})
    out = summarise_inclusions(cells, inc, "vesicles")
    row = out[(out["T"] == 0) & (out["label"] == 1)].iloc[0]
    assert row["vesicles count"] == 2 and row["vesicles mean area (µm²)"] == 3.0
    assert row["vesicles median area (µm²)"] == 3.0 and row["vesicles sd area (µm²)"] == pytest.approx(np.sqrt(2))
    assert row["vesicles total area (µm²)"] == 6.0 and row["vesicles area fraction"] == pytest.approx(0.06)
    assert row["vesicles GFP mean"] == 15.0 and row["vesicles GFP total"] == 100.0
    assert out[(out["T"] == 1)]["vesicles count"].tolist() == [1]  # time points kept apart
    lone = out[(out["T"] == 0) & (out["label"] == 2)].iloc[0]
    assert lone["vesicles count"] == 1 and np.isnan(lone["vesicles sd area (µm²)"])  # one inclusion: no spread
    empty = summarise_inclusions(cells.assign(label=[5, 6, 7]), inc, "vesicles")
    assert list(empty["vesicles count"]) == [0, 0, 0] and list(empty["vesicles total area (µm²)"]) == [0, 0, 0]
    assert np.isnan(empty["vesicles GFP mean"]).all() and list(empty["vesicles area fraction"]) == [0, 0, 0]
    again = summarise_inclusions(out, inc, "vesicles")  # no duplicated columns
    assert list(again.columns) == list(out.columns)
    with pytest.raises(ValueError, match="no 'parent'"):
        summarise_inclusions(cells, inc.drop(columns="parent"), "vesicles")


def test_parent_is_the_object_holding_most_of_an_inclusion():
    objects = np.zeros((10, 10), np.uint16)
    objects[:, :5], objects[:, 5:] = 1, 2
    inclusions = np.zeros_like(objects)
    inclusions[2:4, 3:6] = 1  # 4 px in object 1, 2 in object 2
    inclusions[8, 8] = 2
    table = measure_block(inclusions, parents=objects)
    assert list(table["parent"]) == [1, 2]
