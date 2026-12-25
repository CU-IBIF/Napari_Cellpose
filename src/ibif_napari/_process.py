"""Run Cellpose in a separate process that keeps the model loaded.

A Python thread cannot be interrupted while Cellpose (PyTorch) is computing, so cancelling
a thread only takes effect when the segmentation finishes. A process can be stopped at
once, which frees the CPU/GPU immediately; a crash or out-of-memory in Cellpose also
leaves napari running.
"""
from __future__ import annotations

import importlib
import logging
import multiprocessing as mp
import threading
import time
import traceback

BACKEND = "ibif_napari._cellpose"  # module with get_model(name, gpu) and segment(...)


class Cancelled(Exception):
    pass


def _serve(conn, backend):
    """Child process: answer ("load", args) and ("segment", args) requests until EOF."""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(name)s: %(message)s", "%H:%M:%S"))
    logging.getLogger("cellpose").addHandler(handler)
    logging.getLogger("cellpose").setLevel(logging.INFO)
    module = importlib.import_module(backend)
    while True:
        try:
            op, args, kwargs = conn.recv()
        except (EOFError, OSError):
            return
        try:
            if op == "load":
                module.get_model(*args, **kwargs)
                result = None
            elif op == "segment":
                result = module.segment(*args, **kwargs)
            elif op == "info":  # where it runs (device, versions), if the back-end says
                result = module.info() if hasattr(module, "info") else {}
            elif op == "process":  # a Processing pipeline (whatever the Cellpose back-end)
                from ._processing.remote import run_payload

                result = run_payload(*args, **kwargs)
            elif op == "train_rln":  # a deconvolution network
                from ._processing.rln_training import run_payload

                result = run_payload(*args, **kwargs)
            else:
                raise ValueError(f"unknown request {op!r}")
            conn.send(("ok", result))
        except Exception as e:
            conn.send(("error", f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}"))


# What using a pipe raises when its other end is gone, or when a Cancel in another thread closed
# it meanwhile (a transfer under way then finds None where its handle was: TypeError).
_PIPE_CLOSED = (EOFError, OSError, ValueError, TypeError)


class CellposeProcess:
    """One child process, one request at a time. `call` is a generator: it yields None
    while waiting (so a napari worker can be cancelled between polls) and returns the
    result."""

    poll_interval = 0.1

    def __init__(self, backend=BACKEND, label="Cellpose"):
        self.backend = backend
        self.label = label  # what the messages call it (Cellpose, StarDist)
        self._proc = None
        self._conn = None
        # The request in progress. A token rather than a lock: a cancelled request's
        # generator may be abandoned without ever reaching its `finally`.
        self._mutex = threading.Lock()
        self._owner = None
        self._cancelled = None  # the request a Cancel was for (its token)
        self.loaded = set()  # (model, gpu) loaded in the current child

    def _start(self):
        """The child and its pipe, started if needed. Returned rather than read back from
        `self`: a Cancel from another thread may forget them (`_reset`) at any moment."""
        with self._mutex:
            proc, conn = self._proc, self._conn
        if proc is not None and conn is not None and proc.is_alive():
            return proc, conn
        ctx = mp.get_context("spawn")  # fork is unsafe with Qt/PyTorch threads
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_serve, args=(child, self.backend), daemon=True)
        proc.start()
        child.close()
        with self._mutex:
            self._proc, self._conn = proc, parent
            self.loaded = set()
        return proc, parent

    def call(self, op, *args, **kwargs):
        token = object()
        waited = False
        while True:
            with self._mutex:
                if self._owner is None:
                    self._owner = token
                    break
            # Another request (e.g. the model preload) is still running.
            yield None if waited else "Waiting for the model to finish loading…"
            waited = True
        pending = None  # the pipe while our request is unanswered
        try:
            proc, conn = self._start()
            if self._cancelled is token:  # cancelled while the child was starting
                self._reset(conn)
                raise Cancelled()
            try:
                conn.send((op, args, kwargs))  # a large image takes a while to go through
            except _PIPE_CLOSED as e:  # the child was stopped meanwhile (Cancel), or died
                if isinstance(e, TypeError) and not conn.closed:  # something that cannot be sent
                    raise
                self._reset(conn)
                if self._cancelled is token:
                    raise Cancelled() from None
                raise RuntimeError(
                    f"the {self.label} process stopped unexpectedly (exit code {proc.exitcode}); "
                    "it may have run out of memory, try a smaller region") from None
            pending = conn
            while True:
                try:
                    ready = conn.poll(self.poll_interval)
                except _PIPE_CLOSED:
                    ready = True
                if ready:
                    try:
                        status, value = conn.recv()
                        pending = None
                        break
                    except _PIPE_CLOSED:
                        status, value = "died", None
                        break
                if not proc.is_alive() or self._conn is not conn:
                    status, value = "died", None
                    break
                yield None
            if status == "died":
                self._reset(conn)
                if self._cancelled is token:
                    raise Cancelled()
                raise RuntimeError(
                    f"the {self.label} process stopped unexpectedly (exit code {proc.exitcode}); "
                    "it may have run out of memory, try a smaller region"
                )
            if status == "error":
                raise RuntimeError(value)
            if op == "load":
                self.loaded.add((args[0], bool(args[1]) if len(args) > 1 else False))
            return value
        finally:
            owned = False
            with self._mutex:
                if self._owner is token:
                    self._owner = None
                    owned = True
            if owned and pending is not None and self._conn is pending:
                # Abandoned mid-request (generator closed): its reply would reach the next
                # request, so stop this child; the next request starts a fresh one.
                self.cancel()

    def load(self, name, gpu=False):
        if (name, bool(gpu)) not in self.loaded:
            # Cellpose is told GPU or CPU; others (StarDist: TensorFlow) choose for themselves.
            where = f" ({'GPU' if gpu else 'CPU'})" if self.label == "Cellpose" else ""
            yield f"Loading {self.label} model '{name}'{where}…"
            yield from self.call("load", name, gpu)

    def cancel(self):
        """Stop the running request immediately (the model must be loaded again).

        Only the request and child that are current when Cancel is pressed: stopping the child
        takes up to a few seconds, and meanwhile the next request may have started a new one
        (the server's worker does, as soon as it sees the old child die)."""
        with self._mutex:
            proc, conn, owner = self._proc, self._conn, self._owner
            self._cancelled = owner
        if proc is not None and proc.is_alive():
            proc.terminate()
            proc.join(2)
            if proc.is_alive():
                proc.kill()
                proc.join(2)
        if conn is not None:
            self._reset(conn)  # only if it is still the child we stopped
        with self._mutex:
            if self._owner is owner:
                self._owner = None

    def _reset(self, conn=None):
        """Forget the child (only if it is still `conn`'s child, when given)."""
        with self._mutex:
            if conn is not None and self._conn is not conn:
                return
            old, self._conn, self._proc = self._conn, None, None
            self.loaded = set()
        if old is not None:
            try:
                old.close()
            except OSError:
                pass

    def close(self):
        self.cancel()

    @property
    def busy(self):
        return self._owner is not None


_process = None


def get_process():
    global _process
    if _process is None:
        _process = CellposeProcess()
    return _process


def wait(gen, timeout=None):
    """Run a `call`/`load` generator to completion in the current thread (for scripts)."""
    start = time.monotonic()
    try:
        while True:
            next(gen)
            if timeout is not None and time.monotonic() - start > timeout:
                raise TimeoutError
    except StopIteration as stop:
        return stop.value
