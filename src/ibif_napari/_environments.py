"""Cellpose from another Python environment on this computer, e.g. Cellpose 3 next to
Cellpose 4.

A Python environment holds one Cellpose version, and Cellpose 4 cannot run Cellpose 3's
models (cyto3, nuclei, cyto2, cyto) nor Cellpose 3 those of Cellpose 4. So IBIF napari can
use a second environment, with IBIF napari and the other Cellpose installed: it starts
`ibif-napari-server` there with that environment's own Python, listening on this computer
only (127.0.0.1, a free port) and accepting only a one-off token, and connects to it like
to any server. Its models then appear in the Cellpose tab's Model list under Run on, next
to this environment's, and Cancel, Secondary objects and Processing work as with a server.
The server stops when the session is disconnected or napari quits.

Environments live in ~/.ibif-napari/environments.json: {"environments": [{"name", "python"}]}.
"""
from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from ._process import Cancelled
from ._remote import CONFIG as _SERVERS_CONFIG

CONFIG = _SERVERS_CONFIG.parent / "environments.json"
SUFFIX = " (environment)"
START_TIMEOUT_S = 300  # importing PyTorch and Cellpose the first time can take a while


@dataclass
class Environment:
    name: str
    python: str  # the environment's Python executable

    @property
    def label(self):
        """How it is listed under Run on."""
        return f"{self.name}{SUFFIX}"

    idle_minutes = None  # (cluster profiles have one; a local server runs until stopped)


def python_of(path):
    """The Python executable of an environment: `path` itself when it is a file, else the
    environment folder's python (bin/python, or python.exe on Windows)."""
    p = Path(path).expanduser()
    if p.is_file():
        return p
    for candidate in (p / "python.exe", p / "bin" / "python", p / "bin" / "python3", p / "Scripts" / "python.exe"):
        if candidate.is_file():
            return candidate
    raise ValueError(f"no Python in {p}: choose the environment's folder (e.g. …/envs/ibif-napari-cp3) "
                     f"or its python executable")


def load_environments(path=None):
    path = Path(path or CONFIG)
    try:
        entries = json.loads(path.read_text()).get("environments", [])
    except (OSError, ValueError):
        return []
    return [Environment(e["name"], e["python"]) for e in entries if e.get("name") and e.get("python")]


def save_environments(environments, path=None):
    path = Path(path or CONFIG)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"environments": [{"name": e.name, "python": e.python} for e in environments]},
                              indent=2))
    os.replace(tmp, path)


PROBE = ("import json, importlib.metadata as m\n"
         "def v(p):\n"
         "    try: return m.version(p)\n"
         "    except Exception: return None\n"
         "gpu = None\n"
    "try:\n"
    "    import torch\n"
    "    gpu = bool(torch.cuda.is_available() or (getattr(torch.backends, 'mps', None) is not None\n"
    "               and torch.backends.mps.is_available()))\n"
    "except Exception: pass\n"
    "print(json.dumps({'ibif_napari': v('ibif-napari'), 'cellpose': v('cellpose'), 'torch': v('torch'),\n"
    "                  'gpu': gpu}))")


def probe(python, timeout=120):
    """{"ibif_napari", "cellpose", "torch"} versions installed in an environment and whether
    its PyTorch can use a GPU ("gpu"), or
    ValueError saying what is missing."""
    try:
        out = subprocess.run([str(python), "-c", PROBE], capture_output=True, text=True, timeout=timeout,
                             **_no_window())
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ValueError(f"cannot run {python}: {e}") from None
    if out.returncode != 0:
        raise ValueError(f"{python} failed: {out.stderr.strip()[-300:]}")
    try:
        info = json.loads(out.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise ValueError(f"unexpected answer from {python}: {out.stdout[-200:]}") from None
    if not info.get("ibif_napari"):
        raise ValueError("IBIF napari is not installed in that environment: activate it and run "
                         'conda install -y git, then pip install "git+https://github.com/CU-IBIF/Napari_Cellpose"')
    if not info.get("cellpose"):
        raise ValueError("Cellpose is not installed in that environment (e.g. pip install \"cellpose>=3,<4\")")
    return info


def _no_window():
    """On Windows, start the server without a console window."""
    if sys.platform.startswith("win"):
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    return {}


class EnvironmentSession:
    """`ibif-napari-server` running in another environment on this computer, while this
    session lasts. `start()` is a generator (status messages) that returns a RemoteProcess;
    `stop()` ends the server. `extra_env` adds environment variables, `server_args` options of
    `ibif-napari-server run` (e.g. --device cpu, --models-dir; also used by the tests)."""

    def __init__(self, environment, extra_env=None, start_timeout=START_TIMEOUT_S, server_args=()):
        self.profile = environment
        self.extra_env = dict(extra_env or {})
        self.server_args = [str(a) for a in server_args]
        self.start_timeout = start_timeout
        self.process = None
        self.job_id = None  # the server's process id, once started
        self._proc = None
        self._dir = None
        self._log = None
        self._stopped = False

    def start(self):
        env = self.profile
        python = str(python_of(env.python))
        self._dir = Path(tempfile.mkdtemp(prefix="ibif-env-"))
        token = secrets.token_urlsafe(32)
        token_file = self._dir / "token"
        token_file.write_text(token)
        try:
            os.chmod(token_file, 0o600)
        except OSError:
            pass
        ready = self._dir / "ready.json"
        cmd = [python, "-m", "ibif_napari._server", "run", "--host", "127.0.0.1", "--port", "0",
               "--token-file", str(token_file), "--ready-file", str(ready), *self.server_args]
        yield f"Starting Cellpose in {env.name} ({python})…"
        if self._stopped:  # cancelled before it started
            raise Cancelled()
        self._log = log = open(self._dir / "server.log", "w")
        self._proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env={**os.environ, **self.extra_env}, **_no_window())
        self.job_id = f"pid {self._proc.pid}"
        deadline = time.monotonic() + self.start_timeout
        while not ready.exists():
            if self._stopped:
                raise Cancelled()
            if self._proc.poll() is not None:
                raise RuntimeError(f"Cellpose in {env.name} stopped while starting: {self._log_tail()}")
            if time.monotonic() > deadline:
                self.stop()
                raise RuntimeError(f"Cellpose in {env.name} did not start within {self.start_timeout} s: "
                                   f"{self._log_tail()}")
            yield None
            time.sleep(0.2)
        port = json.loads(ready.read_text())["port"]
        from ._remote import RemoteProcess

        self.process = RemoteProcess(f"http://127.0.0.1:{port}", token, name=env.name)
        info = self.process.status()
        yield f"Cellpose {info.get('cellpose')} ready in {env.name} ({info.get('device')})."
        return self.process

    def _log_tail(self, n=600):
        try:
            return (self._dir / "server.log").read_text()[-n:].strip() or "no output"
        except OSError:
            return "no log"

    def stop(self):
        self._stopped = True
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)
        if self._log is not None:
            self._log.close()
            self._log = None
        if self._dir is not None:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None


__all__ = ["Environment", "EnvironmentSession", "load_environments", "save_environments", "probe",
           "python_of", "CONFIG", "SUFFIX"]
