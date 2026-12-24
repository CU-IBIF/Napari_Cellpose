"""Restoration model files, their cards and the registry.

A model is one `.npz` file (read with allow_pickle=False, so opening it runs no code and
needs no PyTorch) holding the network's weights as float32 arrays and a JSON *card*
under the key `__card__`. The card says what the model is for and how it was made:

    name, architecture ("RLN", or "N2V" for denoising) and its settings, version, created,
    microscope: objective, NA, immersion, sample index, modality, pinhole (AU),
                emission (nm), voxel size (µm, ZYX),
    noise: photons, background, read noise of the training data,
    normalisation: input percentiles,
    training: data ("synthetic" or "paired"), steps, crop, seed, time, loss,
    validation: scores on held-out volumes,
    licence, credit.

Models are found in the bundled folder (`_restoration/models/`), in
`~/.ibif-napari/restoration-models` (or `$IBIF_NAPARI_HOME/restoration-models`) and in
the folders listed in `$IBIF_NAPARI_RESTORATION_MODELS` (separated by the path
separator). A model in a later folder with the same name replaces an earlier one.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CARD_KEY = "__card__"
SUFFIX = ".npz"
BUNDLED = Path(__file__).with_name("models")
CREDIT = ("RLN: Li Y. et al., Nat Methods 19:1427 (2022); network ported from "
          "github.com/MeatyPlus/RLN-package (MIT licence, (c) 2022 MeatyPlus)")


def user_folder():
    home = os.environ.get("IBIF_NAPARI_HOME")
    base = Path(home) if home else Path.home() / ".ibif-napari"
    return base / "restoration-models"


def folders():
    out = [BUNDLED, user_folder()]
    extra = os.environ.get("IBIF_NAPARI_RESTORATION_MODELS", "")
    out += [Path(p) for p in extra.split(os.pathsep) if p.strip()]
    return out


@dataclass(frozen=True)
class Model:
    path: Path
    card: dict

    @property
    def name(self):
        return self.card["name"]

    @property
    def architecture(self):
        return (self.card.get("architecture") or {}).get("name")

    @property
    def spacing(self):
        return tuple(float(s) for s in self.card["microscope"]["voxel_size_um"])

    @property
    def emission(self):
        return float(self.card["microscope"].get("emission_nm") or 0)

    @property
    def bundled(self):
        return self.path.parent == BUNDLED

    def sha256(self):
        return file_sha256(self.path)

    def weights(self):
        with np.load(self.path, allow_pickle=False) as z:
            return {k: np.asarray(z[k]) for k in z.files if k != CARD_KEY}

    def network(self):
        """The PyTorch network with its weights (imports torch)."""
        arch = self.card.get("architecture", {})
        if arch.get("name") == "N2V":
            from . import n2v
            return n2v.from_arrays(self.weights(), arch.get("config", {}), self.card["normalisation"]["mean_sd"])
        if arch.get("name") != "RLN":
            raise ValueError(f"{self.name}: unknown architecture {arch.get('name')!r}")
        from . import rln
        net = rln.from_arrays(self.weights(), arch.get("config", {}))
        net.gain = (self.card.get("normalisation") or {}).get("gain")
        return net

    def describe(self):
        m = self.card["microscope"]
        z, y, x = self.spacing
        return (f"{m.get('objective', '')} {m.get('modality', '')}, {m.get('emission_nm', '?')} nm, "
                f"voxel {z:g} × {y:g} × {x:g} µm")


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_card(path):
    with np.load(path, allow_pickle=False) as z:
        if CARD_KEY not in z.files:
            raise ValueError(f"{path} is not a restoration model (no card)")
        return json.loads(bytes(z[CARD_KEY]).decode("utf-8"))


def save(path, arrays, card):
    """Write weights and card to `path` (.npz)."""
    path = Path(path)
    if path.suffix != SUFFIX:
        path = path.with_suffix(SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    card = dict(card)
    card.setdefault("created", datetime.date.today().isoformat())
    if card.get("architecture", {}).get("name") == "RLN":
        card.setdefault("credit", CREDIT)
    blob = np.frombuffer(json.dumps(card, indent=1, ensure_ascii=False).encode("utf-8"), np.uint8)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **{CARD_KEY: blob}, **{k: np.asarray(v, np.float32) for k, v in arrays.items()})
    os.replace(tmp, path)
    return path


_CACHE = {}


def _signature():
    sig = []
    for folder in folders():
        try:
            sig.append((str(folder), folder.stat().st_mtime_ns,
                        tuple((p.name, p.stat().st_mtime_ns) for p in sorted(folder.glob("*" + SUFFIX)))))
        except OSError:
            sig.append((str(folder), None, ()))
    return tuple(sig)


def available(architecture=None):
    """{name: Model} from every folder (later folders win), all or of one architecture.
    Cached until a folder or a model file changes."""
    sig = _signature()
    if _CACHE.get("sig") != sig:
        _CACHE["sig"], _CACHE["models"] = sig, _scan()
    return {k: m for k, m in _CACHE["models"].items() if architecture in (None, m.architecture)}


def _scan():
    out = {}
    for folder in folders():
        if not folder.is_dir():
            continue
        for p in sorted(folder.glob("*" + SUFFIX)):
            try:
                card = read_card(p)
                out[card["name"]] = Model(p, card)
            except Exception:  # a broken file in a user folder must not break the list
                continue
    return out


def get(name):
    models = available()
    if name not in models:
        known = ", ".join(sorted(models)) or "none"
        raise KeyError(f"no restoration model called {name!r} (found: {known})")
    return models[name]
