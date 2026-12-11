import numpy as np
import pytest
from scipy import ndimage as ndi

from ibif_napari._secondary import (
    combine_channels,
    count_inclusions,
    cytoplasm,
    expand,
    foreground,
    ring,
    seeded_cells,
    structures,
)


def disk(shape, center, radius, value=1):
    yy, xx = np.indices(shape)
    return np.where((yy - center[0]) ** 2 + (xx - center[1]) ** 2 <= radius ** 2, value, 0)


def two_nuclei():
    a = disk((40, 60), (20, 15), 4, 1)
    b = disk((40, 60), (20, 33), 4, 2)
    return (a + b).astype(np.uint16)


def test_expand_keeps_ids_and_does_not_merge():
    nuclei = two_nuclei()
    out = expand(nuclei, 6)
    assert out.dtype == nuclei.dtype and set(np.unique(out)) == {0, 1, 2}
    assert (out[nuclei > 0] == nuclei[nuclei > 0]).all()  # objects keep their own pixels
    # Grown by 6 px: radius 4 -> ~10 on the free side; nucleus 1's left edge at x=11 -> ~5.
    assert out[20, 5] == 1 and out[20, 3] == 0
    # Between the nuclei (x=15 and x=33) the border is half way, at x=24.
    assert out[20, 23] == 1 and out[20, 25] == 2


def test_expand_uses_physical_spacing_in_3d():
    labels = np.zeros((11, 21, 21), np.uint8)
    labels[5, 10, 10] = 1
    out = expand(labels, 2.0, spacing=(2.0, 0.5, 0.5))  # 2 µm: 1 plane up/down, 4 px sideways
    assert out[4, 10, 10] == 1 and out[3, 10, 10] == 0
    assert out[5, 10, 14] == 1 and out[5, 10, 15] == 0


def test_ring_outside_and_inside():
    nuclei = two_nuclei()
    r = ring(nuclei, width=3, gap=1)
    assert set(np.unique(r)) == {0, 1, 2}
    assert not (r[nuclei > 0]).any()  # never on the object itself
    assert r[20, 10] == 0  # 1 px from nucleus 1 (edge at x=11): inside the gap
    assert r[20, 8] == 1  # 3 px away: in the band (gap 1, width 3)
    assert r[20, 6] == 0  # 5 px away: beyond the band

    rim = ring(nuclei, width=2, inside=True)
    assert set(np.unique(rim)) == {0, 1, 2}
    assert rim[20, 11] == 1 and rim[20, 12] == 1  # edge pixels of nucleus 1
    assert rim[20, 15] == 0  # its centre is not in a 2 px rim
    assert not rim[nuclei == 0].any()


def test_combine_and_threshold():
    a = np.zeros((10, 10)); a[:5] = 1000
    b = np.zeros((10, 10)); b[:, :5] = 1
    combined = combine_channels([a, b])
    assert combined.max() == pytest.approx(1.0) and combined[0, 0] == pytest.approx(1.0)
    assert combined[0, 9] == pytest.approx(0.5) and combined[9, 9] == 0
    mask, t = foreground(combined, "otsu")
    assert mask[0, 0] and not mask[9, 9] and 0 < t < 1
    mask, t = foreground(combined, "manual", 0.75)
    assert mask.sum() == 25 and t == 0.75
    assert foreground(combined, "none")[0].all()
    with pytest.raises(ValueError):
        combine_channels([])


def cells_image():
    """Two touching square cells with bright membranes, each with a nucleus."""
    img = np.zeros((40, 60), np.float32)
    img[10:31, 5:26] = 0.3  # cell 1 interior (cytoplasm signal)
    img[10:31, 24:46] = 0.3  # cell 2 interior
    img[10, 5:46] = img[30, 5:46] = 1.0  # membranes
    img[10:31, 5] = img[10:31, 45] = img[10:31, 24] = 1.0
    return img


def test_seeded_cells_membrane_stain():
    nuclei = two_nuclei()
    cells, t = seeded_cells(nuclei, cells_image(), kind="membrane", threshold="otsu", factor=0.5, smooth=0)
    assert set(np.unique(cells)) == {0, 1, 2}
    assert cells[20, 15] == 1 and cells[20, 33] == 2  # the nuclei
    assert cells[12, 8] == 1 and cells[28, 42] == 2  # far corners of each cell
    assert cells[20, 22] == 1 and cells[20, 27] == 2  # the shared membrane splits them
    assert cells[2, 2] == 0 and cells[38, 58] == 0  # background stays empty
    assert (cells[nuclei > 0] == nuclei[nuclei > 0]).all()


def dark_interior_cells():
    """Two touching cells whose membranes are the only signal (dark inside, as many membrane
    stains are), plus an enclosed space with no nucleus (a lumen) on the right."""
    img = np.zeros((40, 80), np.float32)
    img[10, 5:66] = img[30, 5:66] = 1.0  # top and bottom membranes
    for x in (5, 24, 45, 65):
        img[10:31, x] = 1.0  # side membranes: cell 1 | cell 2 | lumen
    return img


def test_seeded_cells_membrane_stain_with_a_dark_interior():
    nuclei = np.zeros((40, 80), np.uint16)
    yy, xx = np.indices(nuclei.shape)
    nuclei[((yy - 20) ** 2 + (xx - 14) ** 2) <= 9] = 1
    nuclei[((yy - 20) ** 2 + (xx - 34) ** 2) <= 9] = 2
    # The default threshold keeps only the membranes; the cells must still fill them.
    cells, _ = seeded_cells(nuclei, dark_interior_cells(), kind="membrane", threshold="otsu", smooth=0)
    assert cells[12, 7] == 1 and cells[28, 22] == 1  # far corners of cell 1
    assert cells[12, 26] == 2 and cells[28, 43] == 2  # far corners of cell 2
    assert (cells[10:31, 6:24] == 1).all() and (cells[11:30, 25:45] == 2).all()
    assert (cells[11:30, 46:65] == 0).all()  # the lumen has no nucleus: not a cell
    assert cells[2, 2] == 0 and cells[38, 78] == 0  # background stays empty
    # In 3D, per Z plane.
    cells3d, _ = seeded_cells(np.stack([nuclei] * 3), np.stack([dark_interior_cells()] * 3),
                              spacing=(2.0, 1.0, 1.0), kind="membrane", smooth=0)
    for plane in cells3d:
        assert (plane[11:30, 6:24] == 1).all() and (plane[11:30, 25:45] == 2).all()
        assert (plane[11:30, 46:65] == 0).all() and plane[2, 2] == 0


def test_seeded_cells_cytoplasm_distance_limit_and_cytoplasm():
    nuclei = two_nuclei()
    img = np.zeros((40, 60), np.float32)
    img[10:31, 5:46] = 1.0  # one bright block of cytoplasm around both nuclei
    cells, _ = seeded_cells(nuclei, img, kind="cytoplasm", threshold="otsu", smooth=0)
    assert set(np.unique(cells)) == {0, 1, 2} and cells[20, 6] == 1 and cells[20, 44] == 2
    limited, _ = seeded_cells(nuclei, img, kind="distance", threshold="otsu", max_distance=3, smooth=0)
    assert limited[20, 6] == 0 and limited[20, 8] == 1  # 3 px from nucleus 1's edge at x=11
    cyto = cytoplasm(cells, nuclei)
    assert not cyto[nuclei > 0].any() and cyto[20, 6] == 1


def test_seeded_cells_in_3d_and_input_checks():
    nuclei = np.zeros((6, 20, 20), np.uint16)
    nuclei[2:4, 8:12, 8:12] = 5
    img = np.zeros((6, 20, 20), np.float32)
    img[1:5, 4:16, 4:16] = 1.0
    cells, _ = seeded_cells(nuclei, img, spacing=(2.0, 0.5, 0.5), kind="cytoplasm", smooth=0.5)
    assert set(np.unique(cells)) == {0, 5} and cells[1, 5, 5] == 5 and cells[0, 10, 10] == 0
    with pytest.raises(ValueError, match="differ in size"):
        seeded_cells(nuclei, img[:3])
    with pytest.raises(ValueError, match="spacing"):
        expand(nuclei, 1, spacing=(1, 1))
    assert not seeded_cells(np.zeros_like(nuclei), img)[0].any()


def membrane_only_image():
    """Two touching square cells as seen in a membrane stain: each cell has its own bright
    one-pixel membrane, the two membranes touch, and the cell insides are as dark as the
    background. Returns (image, true cells)."""
    truth = np.zeros((40, 60), np.uint16)
    truth[10:31, 5:25] = 1
    truth[10:31, 25:46] = 2
    img = np.zeros((40, 60), np.float32)
    for label in (1, 2):
        cell = truth == label
        img[cell & ~ndi.binary_erosion(cell)] = 1.0
    return img, truth


def test_seeded_cells_membrane_with_dark_inside_keeps_each_ring():
    # With the default Otsu foreground only the membranes are kept. A cell's own ring is cut
    # off from its nucleus by the dark inside, but touches the neighbour's ring, and the
    # neighbour's nucleus touches that ring; the ring must still get the cell's own number.
    nuclei = two_nuclei()
    nuclei[nuclei == 2] = 0
    nuclei[disk(nuclei.shape, (20, 40), 4) > 0] = 2  # touches its own right membrane (x=45)
    img, truth = membrane_only_image()
    for smooth in (0, 1.0):
        cells, _ = seeded_cells(nuclei, img, kind="membrane", threshold="otsu", smooth=smooth)
        assert set(np.unique(cells)) == {0, 1, 2}
        assert (cells[nuclei > 0] == nuclei[nuclei > 0]).all()
        for label in (1, 2):
            ring = (truth == label) & ~ndi.binary_erosion(truth == label)
            assert not np.isin(cells[ring], [0, label], invert=True).any()  # no other cell's number
            inner = ndi.binary_erosion(truth == label)
            assert (cells[inner] == label).all()  # the dark inside belongs to the cell
        assert cells[20, 24] == 1 and cells[20, 25] == 2  # the two touching membranes
        # The dark outside stays background (after blurring, cells may take 1 px of it).
        outside = (truth == 0) if smooth == 0 else ~ndi.binary_dilation(truth > 0)
        assert not cells[outside].any()
    # A maximum distance still limits the cells.
    limited, _ = seeded_cells(nuclei, img, kind="membrane", threshold="otsu", smooth=0, max_distance=3)
    assert limited[20, 8] == 1 and limited[20, 6] == 0


# ---- structures inside objects ---------------------------------------------------------------

def two_cells():
    cells = np.zeros((40, 70), np.uint16)
    cells[5:35, 5:33] = 1
    cells[5:35, 37:65] = 2
    return cells


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


def test_structures_spots_take_their_objects_number():
    cells = two_cells()
    truth = np.zeros(cells.shape, bool)
    for y, x in ((12, 12), (25, 22), (18, 28), (20, 50)):  # 3 in cell 1, 1 in cell 2
        truth |= disk(cells.shape, (y, x), 2) > 0
    outside = disk(cells.shape, (20, 68), 2) > 0  # a spot outside every cell
    rng = np.random.default_rng(1)
    img = (0.2 + 0.02 * rng.standard_normal(cells.shape)).astype(np.float32)
    img[cells > 0] += 0.1  # the cells are brighter than the background, spots more so
    img[truth | outside] = 1.0
    found, used = structures(cells, img, kind="spots", size=3, smooth=0)
    assert len(used) == 1
    assert set(np.unique(found)) == {0, 1, 2}
    assert (found[found > 0] == cells[found > 0]).all()  # each piece has its cell's number
    assert not found[outside].any() and not found[cells == 0].any()
    assert iou(found > 0, truth) > 0.8
    assert count_inclusions(found) == {1: 3, 2: 1}


def test_structures_dark_nucleoli_in_a_dna_stain():
    nuclei = np.zeros((40, 70), np.uint16)
    nuclei[disk(nuclei.shape, (20, 18), 12) > 0] = 1
    nuclei[disk(nuclei.shape, (20, 52), 12) > 0] = 2
    nucleoli = (disk(nuclei.shape, (16, 15), 3) | disk(nuclei.shape, (24, 22), 2)
                | disk(nuclei.shape, (20, 52), 4)) > 0
    img = np.where(nuclei > 0, 1.0, 0.05).astype(np.float32)
    img[nucleoli] = 0.3  # nucleoli: holes in the DNA stain
    for kind in ("regions", "spots"):
        found, _ = structures(nuclei, img, kind=kind, size=4, dark=True, smooth=0)
        assert (found[found > 0] == nuclei[found > 0]).all()
        assert iou(found > 0, nucleoli) > 0.7, kind
        assert count_inclusions(found) == {1: 2, 2: 1}, kind


def test_structures_filaments():
    cells = two_cells()
    line = np.zeros(cells.shape, bool)
    line[20, 8:30] = True  # a 1 px filament in cell 1
    line[10:30, 50] = True  # and one in cell 2
    rng = np.random.default_rng(2)
    img = (0.1 + 0.02 * rng.standard_normal(cells.shape)).astype(np.float32)
    img[line] = 1.0
    found, _ = structures(cells, img, kind="filaments", size=1.0, smooth=0)
    assert (found[found > 0] == cells[found > 0]).all()
    assert (found[line] > 0).mean() > 0.9
    assert (found > 0).sum() < 3 * line.sum()  # thin, not a blob
    assert count_inclusions(found) == {1: 1, 2: 1}
    # 3D with long Z voxels: the ridge filter runs per plane.
    cells3 = np.stack([cells] * 3)
    found3, _ = structures(cells3, np.stack([img] * 3), spacing=(2.0, 0.5, 0.5), kind="filaments",
                           size=0.5, smooth=0)
    assert all((plane[line] > 0).mean() > 0.9 for plane in found3)


def test_structures_threshold_per_object_and_min_size():
    cells = two_cells()
    dim = disk(cells.shape, (15, 15), 2) > 0
    bright = disk(cells.shape, (15, 50), 2) > 0
    rng = np.random.default_rng(3)
    img = (0.005 * rng.standard_normal(cells.shape)).astype(np.float32)
    img[cells == 1] += 0.1  # cell 1 is dim, with a dim spot
    img[dim] = 0.2
    img[cells == 2] += 0.5  # cell 2 is bright all over, with a bright spot
    img[bright] = 1.0
    together, _ = structures(cells, img, kind="regions", threshold="otsu", smooth=0)
    assert (together[cells == 2] == 2).all()  # one threshold for all: cell 2 is all "structure"
    each, used = structures(cells, img, kind="regions", threshold="otsu", per_object=True, smooth=0,
                            min_size=2)  # (no single noise pixels)
    assert len(used) == 2
    assert iou(each > 0, dim | bright) == 1.0  # a threshold per cell finds just the spots
    # A tiny piece (1 px = 0.25 µm² at 0.5 µm pixels) is dropped by a minimum size.
    img[30, 10] = 0.2
    kept, _ = structures(cells, img, spacing=(0.5, 0.5), kind="regions", per_object=True, smooth=0)
    assert kept[30, 10] == 1
    dropped, _ = structures(cells, img, spacing=(0.5, 0.5), kind="regions", per_object=True, smooth=0,
                            min_size=1.0)
    assert dropped[30, 10] == 0 and dropped[dim].all()  # the 13 px spot (3.25 µm²) stays
    manual, used = structures(cells, img, kind="regions", threshold="manual", value=0.8, smooth=0)
    assert used == [0.8] and iou(manual > 0, bright) == 1.0


def test_structures_input_checks():
    cells = two_cells()
    img = np.zeros(cells.shape, np.float32)
    with pytest.raises(ValueError, match="differ in size"):
        structures(cells, img[:5])
    with pytest.raises(ValueError, match="unknown structure kind"):
        structures(cells, img, kind="blobs")
    with pytest.raises(ValueError, match="choose a threshold"):
        structures(cells, img, threshold="none")
    with pytest.raises(ValueError, match="threshold value"):
        structures(cells, img, threshold="manual")
    assert not structures(np.zeros_like(cells), img)[0].any()
    assert not structures(cells, img)[0].any()  # a flat channel has no structures


# ---- inclusions: touching ones told apart (watershed) -------------------------------------

def _balls(shape, centres, radius, spacing):
    """Mask of balls (radius in µm) at `centres` (pixel coordinates), with per-axis spacing."""
    grids = np.indices(shape).astype(float)
    mask = np.zeros(shape, bool)
    for c in centres:
        d2 = sum(((g - ci) * s) ** 2 for g, ci, s in zip(grids, c, spacing))
        mask |= d2 <= radius ** 2
    return mask


def test_touching_inclusions_are_split_by_the_watershed():
    from ibif_napari._secondary import split_inclusions

    mask = _balls((40, 40), [(20, 14), (20, 25)], 6.0, (1, 1))  # two discs that overlap a little
    assert ndi.label(mask)[1] == 1
    parents = mask.astype(np.uint16) * 3
    assert split_inclusions(parents, spacing=(1, 1), split="none").max() == 1
    split = split_inclusions(parents, spacing=(1, 1))  # default: distance
    assert split.max() == 2 and ((split > 0) == mask).all()
    assert split[20, 14] != split[20, 25]
    # A diameter much larger than the discs merges their seeds (of unequal discs: equal
    # peaks are both kept, as in Segmentation -> Threshold + watershed).
    uneven = _balls((40, 40), [(20, 14), (20, 25)], 6.0, (1, 1)) | _balls((40, 40), [(20, 14)], 7.0, (1, 1))
    uneven = uneven.astype(np.uint16)
    assert split_inclusions(uneven, spacing=(1, 1)).max() == 2
    assert split_inclusions(uneven, spacing=(1, 1), diameter=40).max() == 1


def test_touching_inclusions_in_an_anisotropic_stack():
    from ibif_napari._secondary import split_inclusions

    spacing = (2.0, 0.5, 0.5)  # Z steps 4x the pixel size
    mask = _balls((9, 40, 50), [(4, 20, 17), (4, 20, 31)], 3.8, spacing)
    assert ndi.label(mask)[1] == 1
    split = split_inclusions(mask.astype(np.uint16), spacing=spacing)
    assert split.max() == 2 and split[4, 20, 17] != split[4, 20, 31]


def test_split_by_intensity_finds_one_inclusion_per_bright_centre():
    from ibif_napari._secondary import split_inclusions

    yy, xx = np.indices((30, 40))
    image = np.exp(-((yy - 15) ** 2 + (xx - 14) ** 2) / 18.0) + np.exp(-((yy - 15) ** 2 + (xx - 24) ** 2) / 18.0)
    mask = image > 0.2
    assert ndi.label(mask)[1] == 1
    split = split_inclusions(mask.astype(np.uint8), image, split="intensity")
    assert split.max() == 2 and split[15, 14] != split[15, 24]
    with pytest.raises(ValueError, match="needs the image"):
        split_inclusions(mask.astype(np.uint8), None, split="intensity")


def test_an_inclusion_never_spans_two_objects():
    from ibif_napari._secondary import split_inclusions

    parents = np.zeros((20, 30), np.uint16)
    parents[:, :15] = 1
    parents[:, 15:] = 2
    structures = np.zeros_like(parents)
    structures[8:12, 12:18] = parents[8:12, 12:18]  # one blob across the border of 1 and 2
    for how in ("none", "distance", "intensity"):
        single = split_inclusions(structures, structures.astype(float), split=how)
        assert single.max() == 2, how
        for i in (1, 2):
            assert len(np.unique(parents[single == i])) == 1, how  # each in one object


def test_structures_return_the_inclusions_one_by_one():
    cells = np.zeros((40, 60), np.uint16)
    cells[2:38, 2:29] = 1
    cells[2:38, 31:58] = 2
    image = np.zeros(cells.shape, np.float32)
    image[_balls(cells.shape, [(20, 10), (20, 17)], 4.2, (1, 1))] = 1.0  # two touching spots in cell 1
    image[_balls(cells.shape, [(20, 45)], 3.0, (1, 1))] = 1.0  # one in cell 2
    image[5, 40] = 1.0  # a 1-px speck in cell 2
    found, used, single = structures(cells, image, kind="regions", min_size=4, return_inclusions=True)
    assert single.dtype == np.uint32 and single.max() == 3  # the speck is dropped
    assert found[5, 40] == 0 and ((found > 0) == (single > 0)).all()
    assert count_inclusions(found) == {1: 1, 2: 1}  # connected pieces: the touching pair is one
    from ibif_napari._measure import count_per_object

    assert count_per_object(found, single) == {1: 2, 2: 1}
    _, _, none = structures(cells, image, kind="regions", min_size=4, split="none", return_inclusions=True)
    assert none.max() == 2
    # Filaments are never split.
    _, _, lines = structures(cells, image, kind="filaments", size=1.0, return_inclusions=True)
    assert lines.max() == len(np.unique(ndi.label(lines > 0, structure=np.ones((3, 3)))[0])) - 1
    with pytest.raises(ValueError, match="unknown split"):
        structures(cells, image, split="sideways")


def test_spots_found_on_their_own_are_assigned_to_their_object():
    from ibif_napari._secondary import assign_to_parents

    cells = np.zeros((20, 40), np.uint16)
    cells[:, :20] = 1
    cells[:, 20:] = 2
    cells[:, 38:] = 0  # background on the right
    spots = np.zeros_like(cells)
    spots[2:6, 2:6] = 5  # inside cell 1
    spots[8:12, 17:22] = 6  # across the border: 3 columns in cell 1, 2 in cell 2
    spots[14:18, 36:40] = 7  # half outside the cells (2 columns in cell 2)
    spots[15:18, 10] = 8  # a sliver of 3 px in cell 1
    by_object, single = assign_to_parents(cells, spots, spacing=(1, 1))
    assert single.dtype == np.uint32 and single.max() == 4
    assert (by_object[2:6, 2:6] == 1).all()
    assert (by_object[8:12, 17:20] == 1).all() and not by_object[8:12, 20:22].any()  # cut to its owner
    assert (by_object[14:18, 36:38] == 2).all() and not by_object[14:18, 38:].any()  # half out: kept
    for i in range(1, 5):  # one object per inclusion
        assert len(np.unique(cells[single == i])) == 1
    assert ((single > 0) == (by_object > 0)).all()
    # Stricter: a spot with any part outside its object is dropped; small ones too.
    by_object, single = assign_to_parents(cells, spots, max_outside=0.0, min_size=4)
    assert single.max() == 1 and (by_object[2:6, 2:6] == 1).all()
    assert assign_to_parents(cells, np.zeros_like(cells))[1].max() == 0
    with pytest.raises(ValueError, match="differ in size"):
        assign_to_parents(cells, spots[:10])


# ---- Cellpose for spots: only the objects are shown to it ------------------------------------

def _sparse_scene(shape=(300, 300), centres=((40, 40), (60, 230), (230, 70), (250, 250)), r=15):
    parents = np.zeros(shape, np.uint16)
    yy, xx = np.indices(shape[-2:])
    image = np.full(shape, 0.1, np.float32)
    for k, (cy, cx) in enumerate(centres, start=1):
        parents[..., (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2] = k
        image[..., (yy - cy - 4) ** 2 + (xx - cx) ** 2 <= 6] = 1.0  # a spot in each object
    image[..., (yy - 150) ** 2 + (xx - 150) ** 2 <= 6] = 1.0  # one outside every object
    return parents, image


def _cellpose_stand_in(image):
    return ndi.label(image > 0.5)[0]


def test_cellpose_is_shown_only_the_objects_packed():
    from ibif_napari._secondary import CellposePlan

    parents, image = _sparse_scene()
    plan = CellposePlan(parents, image, margin=4)
    assert plan.packed and plan.size < 0.25 * parents.size
    assert np.sum(plan.image > 0.5) == 4 * np.sum(image[parents == 1] > 0.5)  # not the spot outside
    found = plan.unpack(_cellpose_stand_in(plan.image))
    assert found.max() == 4 and found[150, 150] == 0
    for k in range(1, 5):  # each spot back in its own object, where it was
        spot = (found > 0) & (parents == k)
        assert spot.sum() == np.sum((image > 0.5) & (parents == k))
    from ibif_napari._secondary import assign_to_parents

    by_object, single = assign_to_parents(parents, found)
    assert sorted(np.unique(by_object)) == [0, 1, 2, 3, 4]


def test_cellpose_plan_in_place_when_objects_fill_the_field():
    from ibif_napari._secondary import CellposePlan

    parents = np.zeros((60, 60), np.uint16)
    parents[2:30, 2:58], parents[31:58, 2:58] = 1, 2
    image = np.full(parents.shape, 0.1, np.float32)
    image[10:13, 10:13] = image[40:43, 40:43] = 1.0
    image[0, :] = 5.0  # outside the objects, beyond the margin: hidden
    plan = CellposePlan(parents, image, margin=1)
    assert not plan.packed and plan.image.max() == 1.0
    found = plan.unpack(_cellpose_stand_in(plan.image))
    assert found.max() == 2 and found[11, 11] and found[41, 41]


def test_cellpose_plan_3d_and_spots_mostly_outside():
    from ibif_napari._secondary import CellposePlan

    parents, image = _sparse_scene(shape=(5, 300, 300))
    image[:, 40:44, 54:58] = 1.0  # a spot mostly outside object 1 (its edge is at x = 55)
    plan = CellposePlan(parents, image, margin=(1, 6, 6))
    assert plan.packed and plan.image.shape[0] == 5
    found = plan.unpack(_cellpose_stand_in(plan.image), max_outside=0.5)
    assert found[:, 40:44, 54:58].max() == 0  # dropped
    kept = plan.unpack(_cellpose_stand_in(plan.image), max_outside=1.0)[:, 40:44, 54:58]
    assert np.array_equal(kept > 0, parents[:, 40:44, 54:58] == 1)  # kept, cut to the object
    assert CellposePlan(np.zeros((4, 4), np.uint8), np.zeros((4, 4)), 1).unpack(np.zeros((1, 1))).max() == 0
    with pytest.raises(ValueError, match="Cellpose gave"):
        plan.unpack(np.zeros((2, 2)))


def test_cellpose_settings_for_spots():
    from ibif_napari._secondary import cellpose_spot_params, cellpose_work

    planes = cellpose_spot_params((1.0, 0.2, 0.2), 1.0, "cpsam")
    assert not planes["do_3D"] and planes["stitch_threshold"] > 0 and planes["diameter"] == pytest.approx(5)
    true3d = cellpose_spot_params((1.0, 0.2, 0.2), 1.0, "cpsam", mode="3d")
    assert true3d["do_3D"] and true3d["anisotropy"] == pytest.approx(5) and true3d["stitch_threshold"] == 0
    assert not cellpose_spot_params((0.2, 0.2), 1.0, "cpsam")["do_3D"]
    # 5 px spots are enlarged 6x; true 3D also stretches Z by 5 and runs along 3 axes.
    w_planes, rescale = cellpose_work((30, 100, 100), planes)
    w_3d, _ = cellpose_work((30, 100, 100), true3d)
    assert rescale == pytest.approx(6) and w_planes == pytest.approx(30 * 600 * 600)
    assert w_3d / w_planes == pytest.approx(3 * 5 * 6)
    with pytest.raises(ValueError):
        cellpose_spot_params((0.2, 0.2), 1.0, "cpsam", mode="4d")
    # No rescaling: a diameter of 30 px makes Cellpose's 30 / diameter exactly 1.
    native = cellpose_spot_params((1.0, 0.2, 0.2), 1.0, "cpsam", rescale=False)
    assert native["diameter"] == 30.0 and not native["do_3D"]
    w_native, rescale = cellpose_work((30, 100, 100), native)
    assert rescale == 1.0 and w_native == pytest.approx(30 * 100 * 100) and w_planes / w_native == pytest.approx(36)


def test_cellpose_memory_of_small_spots_in_true_3d():
    """The reported failure: small spots in true 3D made Cellpose 3 enlarge the whole packed
    image to 351 planes of 2992 x 2992 and fail allocating 35 GiB for one of its arrays."""
    from ibif_napari._secondary import CELLPOSE_BYTES_3D, cellpose_memory, cellpose_spot_params

    true3d = cellpose_spot_params((0.5, 0.1, 0.1), 0.5, "cyto3", mode="3d")  # 5 px: enlarged 6x
    shape = (12, 499, 499)  # Z stretched by 5 then 6: 360 planes of 2994 x 2994
    need = cellpose_memory(shape, true3d)
    assert need == pytest.approx(CELLPOSE_BYTES_3D * 360 * 2994 * 2994)
    assert need > 3 * 35 * 2**30  # its flows alone are three such arrays
    planes = cellpose_spot_params((0.5, 0.1, 0.1), 0.5, "cyto3")
    assert cellpose_memory(shape, planes) < need / 50


def test_cellpose_memory_budget(monkeypatch):
    from ibif_napari._secondary import cellpose_memory_budget

    monkeypatch.setenv("IBIF_CELLPOSE_MEMORY_GB", "3")
    assert cellpose_memory_budget() == 3 * 2**30
    monkeypatch.delenv("IBIF_CELLPOSE_MEMORY_GB")
    assert cellpose_memory_budget() > 0


def _many_objects_3d():
    centres = [(30 + 60 * i, 30 + 60 * j) for i in range(4) for j in range(4)]
    return _sparse_scene(shape=(6, 260, 260), centres=centres, r=12)


def test_cellpose_plans_split_the_objects_to_fit_the_memory():
    from ibif_napari._secondary import CellposePlan, cellpose_memory, cellpose_plans, cellpose_spot_params

    parents, image = _many_objects_3d()
    params = cellpose_spot_params((0.5, 0.1, 0.1), 0.5, "cyto3", mode="3d")
    margin = (1, 5, 5)
    whole = CellposePlan(parents, image, margin)
    assert cellpose_plans(parents, image, margin, params, budget=1e15)[0].image.shape == whole.image.shape
    budget = cellpose_memory(whole.image.shape, params) / 5
    plans = cellpose_plans(parents, image, margin, params, budget=budget)
    assert len(plans) >= 5
    assert all(cellpose_memory(p.image.shape, params) <= budget for p in plans)
    labels = [label for p in plans for label, _, _ in p.pieces]
    assert sorted(labels) == list(range(1, 17))  # every object in exactly one part
    # The spots found part by part are those found in one go.
    expected = whole.unpack(_cellpose_stand_in(whole.image)) > 0
    found = np.zeros(parents.shape, bool)
    for p in plans:
        found |= p.unpack(_cellpose_stand_in(p.image)) > 0
    assert np.array_equal(found, expected) and found.sum() > 0


def test_cellpose_plans_name_the_fix_when_one_object_is_too_big():
    from ibif_napari._secondary import cellpose_plans, cellpose_spot_params

    parents, image = _many_objects_3d()
    params = cellpose_spot_params((0.5, 0.1, 0.1), 0.5, "cyto3", mode="3d")
    with pytest.raises(MemoryError, match="Per plane.*No rescaling"):
        cellpose_plans(parents, image, (1, 5, 5), params, budget=2**20)


def test_cellpose_spots_step_runs_in_parts(monkeypatch):
    from ibif_napari import steps
    from ibif_napari._secondary import CellposePlan, cellpose_memory, cellpose_spot_params

    parents, image = _many_objects_3d()
    engine = cellpose_spot_params((0.5, 0.1, 0.1), 0.5, "cyto3", mode="3d")
    whole = CellposePlan(parents, image, (1, 5, 5))
    monkeypatch.setenv("IBIF_CELLPOSE_MEMORY_GB", str(cellpose_memory(whole.image.shape, engine) / 4 / 2**30))

    class Process:
        shapes = []

        def call(self, op, image, nuclei=None, **params):
            self.shapes.append(image.shape)
            yield "working"
            return _cellpose_stand_in(image)

    class Backend:
        process = Process()

    settings = {"finder": "cellpose", "size": 0.5, "max_outside": 0.5, "min_size": 0.0, "engine": engine}
    out = steps.drain(steps.get("secondary.structures_deep").run(
        {"objects": parents, "channels": [image]}, settings, steps.Context(spacing=(0.5, 0.1, 0.1), backend=Backend())))
    assert len(Process.shapes) >= 4
    assert out["inclusions"].max() == 16  # one spot in each object, numbered one by one across the parts
    assert set(np.unique(out["labels"])) == set(range(17))
def test_cells_found_by_a_model_take_their_seed_numbers():
    from ibif_napari import _secondary

    seeds = np.zeros((20, 30), np.uint16)
    seeds[4:7, 4:7] = 5  # its cell left out its edge
    seeds[12:15, 4:7] = 9  # split into two cells: the one covering more of it wins
    seeds[4:7, 20:23] = 3  # no cell
    masks = np.zeros_like(seeds)
    masks[2:9, 2:6] = 1  # nucleus 5's cell (misses column 6 of it)
    masks[10:17, 2:5] = 2  # nucleus 9: covers 1 column (dropped)
    masks[10:17, 5:9] = 3  # nucleus 9: covers 2 columns
    masks[10:17, 15:19] = 4  # no seed: dropped
    cells, missing = _secondary.cells_from_masks(seeds, masks)
    assert missing == 1
    assert sorted(np.unique(cells)) == [0, 5, 9]
    assert (cells[masks == 1] == 5).all() and (cells[4:7, 6] == 5).all()  # the seed's pixels are added
    assert (cells[masks == 3] == 9).all() and not cells[masks == 4].any()
    assert (cells[10:17, 2:4] == 0).all()  # the smaller piece of nucleus 9's cell
    assert (cells[12:15, 4] == 9).all()  # but the seed's own pixels in it are its cell's
    # A cell must cover a share of its seed with min_overlap.
    _, missing = _secondary.cells_from_masks(seeds, masks, min_overlap=0.9)
    assert missing == 3
    with pytest.raises(ValueError, match="differ in size"):
        _secondary.cells_from_masks(seeds, masks[:5])
