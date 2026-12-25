import time

import numpy as np
import pytest

from ibif_napari._process import Cancelled, CellposeProcess, wait


@pytest.fixture
def proc():
    p = CellposeProcess(backend="_fake_cellpose")
    yield p
    p.close()


def test_load_and_segment_in_child(proc):
    messages = list(m for m in proc.load("cpsam") if m)
    assert messages == ["Loading Cellpose model 'cpsam' (CPU)…"]
    assert list(m for m in proc.load("cpsam") if m) == []  # already loaded
    masks = wait(proc.call("segment", np.zeros((3, 8, 8)), model="x"), timeout=60)
    assert masks.shape == (3, 8, 8) and masks.max() == 2


def test_errors_are_reported(proc):
    with pytest.raises(RuntimeError, match="no such model"):
        wait(proc.load("missing"), timeout=60)


def test_cancel_stops_the_computation_at_once(proc):
    wait(proc.load("cpsam"), timeout=60)
    gen = proc.call("segment", np.zeros((8, 8)), model="slow")
    t = time.monotonic()
    while time.monotonic() - t < 1:  # let it start
        next(gen)
    child = proc._proc
    t = time.monotonic()
    proc.cancel()
    with pytest.raises(Cancelled):
        wait(gen, timeout=10)
    assert time.monotonic() - t < 5
    assert not child.is_alive()
    assert not proc.busy and proc.loaded == set()
    # A fresh process serves the next request.
    assert wait(proc.call("segment", np.zeros((4, 4)), model="x"), timeout=60).shape == (4, 4)


def test_late_cancel_spares_the_next_request(proc):
    """A Cancel that is still stopping the old child must not stop the request that started
    meanwhile: the server's worker sees the child die, finishes the cancelled job and starts
    the next request (a fresh child) while `cancel()` is still waiting for the old one."""
    wait(proc.load("cpsam"), timeout=60)
    first = proc.call("segment", np.zeros((8, 8)), model="slow")
    t = time.monotonic()
    while time.monotonic() - t < 1:  # let it start
        next(first)
    old = proc._proc
    join = old.join
    state = {}

    def slow_join(timeout=None):  # the worker runs on while cancel() waits for the old child
        join(timeout)
        if "next" not in state:
            with pytest.raises(Cancelled):
                wait(first, timeout=10)
            state["next"] = proc.call("segment", np.zeros((4, 4)), model="slow")
            next(state["next"])  # sent to the new child, still running
            state["child"] = proc._proc

    old.join = slow_join
    proc.cancel()
    assert not old.is_alive()
    assert proc._proc is state["child"] and proc._proc.is_alive() and proc.busy
    for _ in range(3):  # the next request runs on, not cancelled
        assert next(state["next"]) is None
    proc.cancel()  # its own Cancel still stops it
    with pytest.raises(Cancelled):
        wait(state["next"], timeout=10)
    assert not proc.busy
    assert wait(proc.call("segment", np.zeros((4, 4)), model="x"), timeout=60).shape == (4, 4)


def test_abandoned_request_does_not_block_the_next(proc):
    gen = proc.call("segment", np.zeros((8, 8)), model="slow")
    next(gen)
    proc.cancel()
    del gen  # e.g. a napari worker that was aborted mid-request
    assert wait(proc.call("segment", np.zeros((4, 4)), model="x"), timeout=60).shape == (4, 4)


def test_crash_is_an_error_not_a_hang(proc):
    with pytest.raises(RuntimeError, match="stopped unexpectedly"):
        wait(proc.call("segment", np.zeros((4, 4)), model="crash"), timeout=60)
    assert wait(proc.call("segment", np.zeros((4, 4)), model="x"), timeout=60).shape == (4, 4)


def test_closing_a_request_midway_does_not_mix_up_replies(proc):
    wait(proc.load("cpsam"), timeout=60)
    gen = proc.call("segment", np.zeros((8, 8)), model="slow")
    next(gen)
    gen.close()  # abandoned without cancel()
    out = wait(proc.call("segment", np.zeros((5, 5)), model="x"), timeout=60)
    assert out.shape == (5, 5)


def test_cancel_just_after_the_child_starts_is_a_cancel(proc, monkeypatch):
    # Another thread's Cancel can land between starting the child and using it; the
    # request must then end as cancelled, not fail on the forgotten child.
    start = proc._start

    def start_then_cancel():
        out = start()
        proc.cancel()
        return out

    monkeypatch.setattr(proc, "_start", start_then_cancel)
    with pytest.raises(Cancelled):
        wait(proc.call("segment", np.zeros((4, 4)), model="x"), timeout=60)
    monkeypatch.undo()
    assert not proc.busy
    assert wait(proc.call("segment", np.zeros((4, 4)), model="x"), timeout=60).shape == (4, 4)


@pytest.mark.parametrize("during", ["send", "recv"])
def test_cancel_during_a_transfer_is_a_cancel(proc, monkeypatch, during):
    # A Cancel closes the pipe while a large image goes through it: the transfer then fails
    # with a TypeError (no handle), which must not reach the user as an error.
    start = proc._start

    def start_with_a_pipe_that_closes():
        child, conn = start()

        def transfer(*args):
            proc.cancel()
            assert conn.closed
            raise TypeError("'NoneType' object cannot be interpreted as an integer")

        monkeypatch.setattr(conn, during, transfer, raising=False)
        return child, conn

    monkeypatch.setattr(proc, "_start", start_with_a_pipe_that_closes)
    with pytest.raises(Cancelled):
        wait(proc.call("segment", np.zeros((4, 4)), model="x"), timeout=60)
    assert not proc.busy


def test_a_request_that_cannot_be_sent_says_so(proc):
    with pytest.raises(TypeError, match="generator"):
        wait(proc.call("segment", (i for i in range(3)), model="x"), timeout=60)
