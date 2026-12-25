"""Self-supervised denoising: Noise2Void (PyTorch).

Noise2Void (Krull, Buchholz & Jug, CVPR 2019) trains a network on the noisy images
themselves. Some pixels of each training patch are hidden (replaced by a value from their
neighbours) and the network has to predict them from what is around them. Structure can be
predicted from its surroundings and noise that is independent from pixel to pixel cannot, so
what the network learns to draw is the image without the noise. As in Noise2Void2 (Hoeck et
al. 2022), hidden pixels get the median of their neighbours and the network shrinks by
averaging, both of which avoid checkerboard patterns.

This is our own small implementation, written from the papers: CAREamics, the usual package,
needs zarr 3, which vtea-core did not support then and Python 3.10 does not have. The network is a U-Net with two reductions, in 2D
(plane by plane) or 3D (which also uses the neighbouring planes; it shrinks in Y and X only,
so any number of planes and any plane spacing will do).

It cannot remove noise that is shared between neighbouring pixels: stripes, camera pattern
noise, or an image that was resampled, smoothed or deconvolved after it was taken.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ARCHITECTURE = "N2V"
HIDDEN = 0.01  # share of the pixels hidden in each patch
WINDOW = 5  # hidden pixels get the median of the WINDOW x WINDOW around them (themselves left out)
MARGIN = 32  # px a tile sees around what it gives: more than the network's reach (22), a multiple of 4
MULTIPLE = 4  # Y and X sizes the network takes
PATCH = {2: (64, 64), 3: (16, 48, 48)}
BATCH = {2: 16, 3: 4}
MIN_PLANES = 4  # of a Z stack, for the 3D network
TILE = {"cpu": 512}  # px, per device
TILE_GPU = {2: 1024, 3: 256}


def _block(a, b, dims):
    conv, norm = (nn.Conv2d, nn.BatchNorm2d) if dims == 2 else (nn.Conv3d, nn.BatchNorm3d)
    return nn.Sequential(conv(a, b, 3, padding=1), norm(b), nn.ReLU(), conv(b, b, 3, padding=1), norm(b), nn.ReLU())


class UNet(nn.Module):
    """Input and output (batch, 1, [Z,] Y, X), Y and X multiples of 4."""

    def __init__(self, dims=2, width=16):
        super().__init__()
        self.config = {"dims": int(dims), "width": int(width)}
        w = int(width)
        self.dims = int(dims)
        self.down1, self.down2 = _block(1, w, dims), _block(w, 2 * w, dims)
        self.bottom = _block(2 * w, 4 * w, dims)
        self.up2, self.up1 = _block(6 * w, 2 * w, dims), _block(3 * w, w, dims)
        self.out = (nn.Conv2d if dims == 2 else nn.Conv3d)(w, 1, 1)

    def _shrink(self, x):
        return F.avg_pool2d(x, 2) if self.dims == 2 else F.avg_pool3d(x, (1, 2, 2))

    def _grow(self, x):
        return F.interpolate(x, scale_factor=2 if self.dims == 2 else (1, 2, 2), mode="nearest")

    def forward(self, x):
        a = self.down1(x)
        b = self.down2(self._shrink(a))
        c = self.bottom(self._shrink(b))
        c = self.up2(torch.cat([self._grow(c), b], 1))
        return self.out(self.up1(torch.cat([self._grow(c), a], 1)))


def hide(x, share=HIDDEN, generator=None):
    """(x with some pixels replaced by the median of their neighbours in the plane, mask)."""
    mask = torch.rand(x.shape, generator=generator).to(x.device) < share
    planes = x.reshape(-1, 1, *x.shape[-2:])
    r = WINDOW // 2
    where = mask.reshape(-1, *x.shape[-2:]).nonzero(as_tuple=True)
    padded = F.pad(planes, (r,) * 4, mode="reflect")[:, 0]
    dy, dx = torch.meshgrid(*[torch.arange(WINDOW, device=x.device)] * 2, indexing="ij")
    keep = (dy != r) | (dx != r)
    around = padded[where[0][:, None], where[1][:, None] + dy[keep][None], where[2][:, None] + dx[keep][None]]
    out = planes[:, 0].clone()
    out[where] = around.median(1).values
    return out.reshape(x.shape), mask


def train(images, dims=2, steps=400, width=16, seed=0, device="cpu", progress=None):
    """A network fitted to `images`: a list of noisy planes (YX) or, with dims=3, stacks (ZYX)
    of one channel. Returns (model, history); `model.scale` holds the (mean, SD) it works in.
    `progress(fraction, message)` may raise to stop."""
    images = [np.asarray(a, np.float32) for a in images]
    if not images or any(a.ndim != dims for a in images):
        raise ValueError(f"training needs {'planes (YX)' if dims == 2 else 'stacks (ZYX)'}")
    if min(min(a.shape[-2:]) for a in images) < 16:
        raise ValueError("Noise2Void needs images of at least 16 × 16 px")
    if dims == 3 and min(len(a) for a in images) < MIN_PLANES:
        raise ValueError(f"3D denoising needs at least {MIN_PLANES} planes; use 2D")
    count = sum(a.size for a in images)
    mean = sum(float(a.sum(dtype=np.float64)) for a in images) / count
    sd = (sum(float(((a - mean) ** 2).sum(dtype=np.float64)) for a in images) / count) ** 0.5
    if not np.isfinite(sd) or sd <= 0:
        raise ValueError("the images are empty (every pixel is the same)")
    patch = [min(p, min(a.shape[i] for a in images)) for i, p in enumerate(PATCH[dims])]
    patch[-2:] = [p // MULTIPLE * MULTIPLE for p in patch[-2:]]
    data = [torch.as_tensor((a - mean) / sd) for a in images]
    share = np.array([a.size for a in images], float) / count
    rng = np.random.default_rng(seed)
    draw = torch.Generator().manual_seed(seed)
    with torch.random.fork_rng():  # the weights are drawn from torch's global generator
        torch.manual_seed(seed)
        model = UNet(dims, width).to(device)
    model.scale = (mean, sd)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    history, running = [], []
    for step in range(1, steps + 1):
        batch = []
        for i in rng.choice(len(data), BATCH[dims], p=share):
            at = [rng.integers(0, s - p + 1) for s, p in zip(data[i].shape, patch)]
            piece = data[i][tuple(slice(a, a + p) for a, p in zip(at, patch))]
            flips = [d - 2 for d in range(2) if rng.random() < 0.5]
            piece = torch.flip(piece, flips) if flips else piece
            batch.append(piece.transpose(-1, -2) if patch[-1] == patch[-2] and rng.random() < 0.5 else piece)
        x = torch.stack(batch)[:, None].to(device)
        hidden, mask = hide(x, generator=draw)
        loss = ((model(hidden) - x)[mask] ** 2).mean()
        if not torch.isfinite(loss):
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        running.append(float(loss.detach()))
        if step % 25 == 0 or step == steps:
            history.append((step, float(np.mean(running or [np.nan]))))
            running = []
        if progress:
            progress(step / steps, f"training, step {step} of {steps}")
    model.eval()
    return model, history


def _starts(size, tile):
    """[(first px given, last + 1)] cutting `size` into tiles, on multiples of 4."""
    if not tile or size <= tile:
        return [(0, size)]
    step = max(MULTIPLE, tile // MULTIPLE * MULTIPLE)
    return [(a, min(size, a + step)) for a in range(0, size, step)]


@torch.no_grad()
def predict(model, image, device="cpu", tile=None, progress=None):
    """The denoised image (YX for a 2D network, ZYX for a 3D one), float32, in the image's own
    intensities. Tiles see 32 px more than they give, which is further than the network
    reaches, so tiling does not change the result."""
    image = np.asarray(image, np.float32)
    dims = model.dims
    if image.ndim != dims:
        raise ValueError(f"a {dims}D network needs a {dims}D image")
    if tile is None:
        tile = TILE["cpu"] if str(device) == "cpu" else TILE_GPU[dims]
    mean, sd = model.scale
    model = model.to(device).eval()
    h, w = image.shape[-2:]
    pad = [(0, 0)] * (dims - 2) + [(MARGIN, MARGIN + -h % MULTIPLE), (MARGIN, MARGIN + -w % MULTIPLE)]
    x = np.pad((image - np.float32(mean)) / np.float32(sd), pad, mode="symmetric")
    out = np.empty(image.shape, np.float32)
    boxes = [(ys, xs) for ys in _starts(h, tile) for xs in _starts(w, tile)]
    for n, ((y0, y1), (x0, x1)) in enumerate(boxes):
        hh, ww = y1 - y0 + (y0 - y1) % MULTIPLE, x1 - x0 + (x0 - x1) % MULTIPLE
        part = x[..., y0:y0 + hh + 2 * MARGIN, x0:x0 + ww + 2 * MARGIN]
        got = model(torch.as_tensor(np.ascontiguousarray(part))[None, None].to(device))[0, 0].cpu().numpy()
        out[..., y0:y1, x0:x1] = got[..., MARGIN:MARGIN + y1 - y0, MARGIN:MARGIN + x1 - x0]
        if progress:
            progress((n + 1) / len(boxes))
    return out * np.float32(sd) + np.float32(mean)


def state_arrays(model):
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()
            if not k.endswith("num_batches_tracked")}


def from_arrays(arrays, config, scale):
    model = UNet(**config)
    state = {k: v for k, v in model.state_dict().items() if not k.endswith("num_batches_tracked")}
    if set(state) != set(arrays) or any(tuple(arrays[k].shape) != tuple(v.shape) for k, v in state.items()):
        raise ValueError("the weights do not fit the network")
    model.load_state_dict({k: torch.as_tensor(np.asarray(arrays[k], np.float32)) for k in state}, strict=False)
    model.scale = (float(scale[0]), float(scale[1]))
    return model.eval()
