import numpy as np
import pytest

from ibif_napari._logic import combine, resolve_numbering, shared_numbering


def strips():
    """Two objects in A (1: x 0-3, 2: x 6-9) and two in B (5: x 2-7, 9: x 12-13), one row."""
    a = np.zeros((1, 14), np.uint16)
    a[0, 0:4] = 1
    a[0, 6:10] = 2
    b = np.zeros((1, 14), np.uint16)
    b[0, 2:8] = 5
    b[0, 12:14] = 9
    return a, b


def test_pixels_and_not_keep_the_first_layers_numbers():
    a, b = strips()
    both = combine(a, b, "and")
    assert both[0].tolist() == [0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0]
    minus = combine(a, b, "not")
    assert minus[0].tolist() == [1, 1, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0]
    assert both.dtype == a.dtype


def test_pixels_or_xor_number_the_second_layers_objects_after_the_first():
    a, b = strips()
    either = combine(a, b, "or", numbering="first")
    # A where A is; B's own pixels as 3 (B's 5) and 4 (B's 9).
    assert either[0].tolist() == [1, 1, 1, 1, 3, 3, 2, 2, 2, 2, 0, 0, 4, 4]
    one = combine(a, b, "xor", numbering="first")
    assert one[0].tolist() == [1, 1, 0, 0, 3, 3, 0, 0, 2, 2, 0, 0, 4, 4]
    assert combine(a, b, "or", numbering="auto").tolist() == either.tolist()  # unrelated layers


def test_shared_numbering_for_related_layers():
    nuclei = np.zeros((1, 12), np.uint8)
    nuclei[0, 1:3] = 1
    nuclei[0, 7:9] = 2
    cells = np.zeros((1, 12), np.uint8)
    cells[0, 0:5] = 1
    cells[0, 6:11] = 2
    assert shared_numbering(nuclei, cells) and resolve_numbering("auto", nuclei, cells) == "shared"
    assert combine(nuclei, cells, "or").tolist() == cells.tolist()  # nucleus 1 OR cell 1 is 1
    assert combine(cells, nuclei, "not")[0].tolist() == [1, 0, 0, 1, 1, 0, 2, 0, 0, 2, 2, 0]  # cytoplasm


def test_new_numbering_numbers_each_piece():
    a, b = strips()
    pieces = combine(a, b, "not", numbering="new")
    assert pieces[0].tolist() == [1, 1, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0]
    # A cut in two by B becomes two objects; touching objects of A and B stay apart.
    a = np.zeros((1, 9), np.uint8)
    a[0, 0:9] = 1
    b = np.zeros((1, 9), np.uint8)
    b[0, 4] = 1
    assert combine(a, b, "not", numbering="new")[0].tolist() == [1, 1, 1, 1, 0, 2, 2, 2, 2]
    a = np.array([[1, 1, 0, 0]], np.uint8)
    b = np.array([[0, 0, 1, 1]], np.uint8)
    assert combine(a, b, "or", numbering="new")[0].tolist() == [1, 1, 2, 2]


def test_whole_objects():
    a, b = strips()
    b[0, 2:8] = 0
    b[0, 3] = 5  # touches A's object 1 only, by one pixel
    assert combine(a, b, "and", "objects")[0].tolist() == [1, 1, 1, 1] + [0] * 10
    assert combine(a, b, "not", "objects")[0].tolist() == [0] * 6 + [2, 2, 2, 2, 0, 0, 0, 0]
    assert combine(a, b, "or", "objects", "first")[0].tolist() == \
        [1, 1, 1, 1, 0, 0, 2, 2, 2, 2, 0, 0, 3, 3]  # B's 9 overlaps nothing: kept, as 3
    assert combine(a, b, "xor", "objects", "first")[0].tolist() == \
        [0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 3, 3]
    # One pixel of four is 25%: enough for 25%, not for 30%.
    assert combine(a, b, "and", "objects", min_overlap=0.25).any()
    assert not combine(a, b, "and", "objects", min_overlap=0.3).any()


def test_3d_and_wide_numbers():
    a = np.zeros((2, 4, 4), np.uint8)
    a[:, :2] = 255
    b = np.zeros((2, 4, 4), np.uint8)
    b[:, 2:] = 7
    out = combine(a, b, "or", numbering="first")
    assert out.dtype == np.uint16 and set(np.unique(out)) == {255, 256}


def test_errors():
    a, b = strips()
    with pytest.raises(ValueError, match="differ in size"):
        combine(a, b[:, :5], "and")
    with pytest.raises(ValueError, match="unknown operator"):
        combine(a, b, "nand")
    with pytest.raises(ValueError, match="unknown numbering"):
        combine(a, b, "and", numbering="mine")
    assert not combine(np.zeros_like(a), np.zeros_like(b), "or", numbering="new").any()
