"""The Richardson-Lucy Network (RLN) in PyTorch.

RLN (Li et al., "Incorporating the image formation process into deep learning improves
network performance", Nat Methods 19:1427-1437, 2022) mirrors the steps of
Richardson-Lucy deconvolution: a learned forward projection (FP) of the estimate, the
division of the image by it (DV), a learned back projection (BP) of the ratio and a
multiplicative update, at half resolution (H1) and full resolution (H2), and a merge
(H3) of the two. It has about 16,000 parameters, so it is fast and generalises to
structures it was not trained on.

This is a port of the authors' TensorFlow 1.14 code (github.com/MeatyPlus/RLN-package,
single view, MIT licence, copyright (c) 2022 MeatyPlus), kept layer for layer:

* convolutions 3x3x3 without bias; "batch_norm" in the original is layer normalisation
  over all channels and voxels of a sample, with a scale and offset per channel;
* softplus activations; average pooling 2x2x2 and a 2x2x2 transposed convolution
  between the two resolutions;
* the forward projectors start from Gaussian kernels (sigma 0.5, 1.0, ... per output
  channel), the other kernels from a truncated normal with standard deviation 1;
* the division keeps the original's custom gradient (the dividend's gradient passes
  through unchanged, the divisor's is -(a/x)² dy);
* loss: 0.2 MSE(H1 update, 0.8 truth + 0.2 input) + MSE(output, truth)
  + (1 - SSIM(output, truth)), SSIM over the whole crop; Adam, learning rate 0.025
  decaying by 0.95 every 200 steps.

The network works on volumes whose sizes are even (pooling), normalised to the
image's percentiles (0.2 and 99.8 % by default); `predict` pads, tiles and blends.

The MIT licence of the original:

    Permission is hereby granted, free of charge, to any person obtaining a copy of
    this software and associated documentation files (the "Software"), to deal in the
    Software without restriction, including without limitation the rights to use, copy,
    modify, merge, publish, distribute, sublicense, and/or sell copies of the Software,
    and to permit persons to whom the Software is furnished to do so, subject to the
    following conditions: The above copyright notice and this permission notice shall
    be included in all copies or substantial portions of the Software. THE SOFTWARE IS
    PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIV_EPS = 1e-4
LN_EPS = 1e-12


# ---- building blocks ---------------------------------------------------------------------------


class _Divide(torch.autograd.Function):
    """a / (x + 1e-4) (0 where undefined), with the original's custom gradient."""

    @staticmethod
    def forward(ctx, a, x):
        m = torch.nan_to_num(a / (x + DIV_EPS), nan=0.0, posinf=0.0, neginf=0.0)
        ctx.save_for_backward(m)
        return m

    @staticmethod
    def backward(ctx, dy):
        (m,) = ctx.saved_tensors
        return dy, -(m * m) * dy


def divide(a, x):
    return _Divide.apply(a, x)


class _Collected(Exception):
    """Stops a forward pass once a layer has collected its statistics."""


class LayerNorm(nn.Module):
    """Normalise each sample over its channels and voxels; scale and offset per channel
    (tf.contrib.layers.layer_norm with its defaults)."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        # Tiled prediction (`predict`) sets these to use the whole volume's statistics:
        # `collect` (a function giving the voxels this tile owns) accumulates them,
        # `fixed` (mean, variance) applies them.
        self.collect = None
        self.fixed = None
        self.acc = None

    def forward(self, x):
        if self.fixed is not None:
            mean, var = self.fixed
        elif self.collect is not None:
            m = self.collect(x).to(x.dtype)
            n = float(m.sum()) * x.shape[1]
            xd = x.double()
            s, ss = float((xd * m).sum()), float((xd * xd * m).sum())
            a = self.acc or (0.0, 0.0, 0.0)
            self.acc = (a[0] + s, a[1] + ss, a[2] + n)
            raise _Collected
        else:
            dims = tuple(range(1, x.ndim))
            mean = x.mean(dim=dims, keepdim=True)
            var = x.var(dim=dims, keepdim=True, unbiased=False)
        x = (x - mean) / torch.sqrt(var + LN_EPS)
        shape = (1, -1) + (1,) * (x.ndim - 2)
        return x * self.weight.view(shape) + self.bias.view(shape)


def _conv(cin, cout, gaussian=False):
    c = nn.Conv3d(cin, cout, 3, padding=1, bias=False)
    with torch.no_grad():
        if gaussian:
            c.weight.copy_(_gaussian_kernels(cin, cout))
        else:
            nn.init.trunc_normal_(c.weight, std=1.0, a=-2.0, b=2.0)
    return c


def _gaussian_kernels(cin, cout):
    g = torch.arange(3, dtype=torch.float32) - 1.0
    zz, yy, xx = torch.meshgrid(g, g, g, indexing="ij")
    r2 = zz ** 2 + yy ** 2 + xx ** 2
    out = torch.empty(cout, cin, 3, 3, 3)
    scale = torch.empty(cin).uniform_(0.7, 1.0)
    for o in range(cout):
        sigma = 0.5 * (o + 1)
        k = torch.exp(-r2 / (2 * sigma ** 2))
        out[o] = (k / k.max())[None] * scale[:, None, None, None]
    return out


class _ConvLN(nn.Module):
    def __init__(self, cin, cout, gaussian=False):
        super().__init__()
        self.conv = _conv(cin, cout, gaussian)
        self.norm = LayerNorm(cout)

    def forward(self, x):
        return F.softplus(self.norm(self.conv(x)))


def _channel_mean(x):
    return x.mean(dim=1, keepdim=True)


# ---- the network -------------------------------------------------------------------------------


class RLN(nn.Module):
    """Single-view RLN. Input and outputs: (batch, 1, Z, Y, X), sizes even. `forward`
    returns (update H1, update H2, merged output)."""

    def __init__(self, fp_ch=4, bp_ch=8, merge_ch=8):
        super().__init__()
        self.config = {"fp_ch": fp_ch, "bp_ch": bp_ch, "merge_ch": merge_ch}
        # H1: half resolution
        self.fp1 = nn.ModuleList([_ConvLN(1, fp_ch, True), _ConvLN(fp_ch, fp_ch, True),
                                  _ConvLN(2 * fp_ch, fp_ch, True)])
        self.dv1 = LayerNorm(1)
        self.bp1 = nn.ModuleList([_ConvLN(1, bp_ch), _ConvLN(bp_ch, bp_ch), _ConvLN(2 * bp_ch, bp_ch)])
        self.up1 = nn.ConvTranspose3d(bp_ch, bp_ch // 2, 2, stride=2, bias=False)
        with torch.no_grad():
            nn.init.trunc_normal_(self.up1.weight, std=1.0, a=-2.0, b=2.0)
        self.up1_norm = LayerNorm(bp_ch // 2)
        self.up2 = _ConvLN(bp_ch // 2, bp_ch // 2)
        # H2: full resolution
        self.fp2 = nn.ModuleList([_ConvLN(1, fp_ch, True), _ConvLN(fp_ch, fp_ch, True)])
        self.dv2 = LayerNorm(1)
        self.bp2 = nn.ModuleList([_ConvLN(1, bp_ch), _ConvLN(bp_ch, bp_ch)])
        self.u2_in = LayerNorm(1)
        self.u2_out = LayerNorm(1)
        # H3: merge
        self.m_e1 = LayerNorm(1)
        self.m1 = _ConvLN(1, merge_ch)
        self.m2 = _ConvLN(merge_ch + 2, merge_ch)
        self.m3 = _ConvLN(2 * merge_ch, merge_ch)

    def forward(self, x):
        # H1
        pooled = F.avg_pool3d(x, 2)
        a = self.fp1[0](pooled)
        b = self.fp1[1](a)
        fp1 = self.fp1[2](torch.cat([b, a], 1))
        fp1 = fp1 + F.softplus(pooled.expand_as(fp1))
        dv1 = self.dv1(divide(pooled, _channel_mean(fp1)))
        a = self.bp1[0](dv1)
        b = self.bp1[1](a)
        c = self.bp1[2](torch.cat([b, a], 1))
        c = F.softplus(self.up1_norm(self.up1(c)))
        bp1 = _channel_mean(self.up2(c))
        update1 = x * bp1
        # H2
        a = self.fp2[0](x)
        fp2 = self.fp2[1](a) + F.softplus(x.expand(-1, a.shape[1], -1, -1, -1))
        dv2 = self.dv2(divide(x, _channel_mean(fp2)))
        a = self.bp2[0](dv2)
        bp2 = _channel_mean(self.bp2[1](a) + 1.0)
        update2 = F.softplus(self.u2_out(F.softplus(self.u2_in(update1)) * bp2))
        # H3
        e1 = F.softplus(self.m_e1(update1))
        t1 = self.m1(update2)
        layer = self.m2(torch.cat([t1, e1, update2], 1))
        merged = _channel_mean(self.m3(torch.cat([layer, t1], 1)))
        return update1, update2, merged


def n_parameters(model):
    return sum(p.numel() for p in model.parameters())


# ---- loss ------------------------------------------------------------------------------------


def _mse(a, b):
    return torch.mean((a - b) ** 2) + 1e-4


def _ssim_global(x, y):
    mx, my = x.mean(), y.mean()
    vx, vy = ((x - mx) ** 2).mean(), ((y - my) ** 2).mean()
    cov = ((x - mx) * (y - my)).mean()
    c1, c2 = 1e-4, 9e-4
    return ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))


def loss(outputs, x, truth):
    """The original's total loss for (update1, update2, merged) given input `x` and the
    normalised truth."""
    update1, _, merged = outputs
    loss1 = _mse(0.8 * truth + 0.2 * x, update1)
    loss2 = _mse(truth, merged) + (1.0 - _ssim_global(merged, truth))
    return 0.2 * loss1 + loss2


# ---- weights as plain arrays -----------------------------------------------------------------


def state_arrays(model):
    """The weights as {name: float32 array} (no pickled code)."""
    return {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}


def from_arrays(arrays, config):
    model = RLN(**config)
    state = model.state_dict()
    missing = set(state) - set(arrays)
    extra = set(arrays) - set(state)
    if missing or extra:
        raise ValueError("the weights do not fit the network" + (f"; missing {sorted(missing)[:3]}" if missing
                                                                   else "") + (f"; unexpected {sorted(extra)[:3]}"
                                                                               if extra else ""))
    for k, v in state.items():
        if tuple(arrays[k].shape) != tuple(v.shape):
            raise ValueError(f"the weights do not fit the network ({k}: {arrays[k].shape} vs {tuple(v.shape)})")
    model.load_state_dict({k: torch.as_tensor(np.asarray(arrays[k], np.float32)) for k in state})
    model.eval()
    return model


# ---- prediction --------------------------------------------------------------------------------


def normalise(x, pmin, pmax):
    """(x - lo) / (hi - lo) with lo, hi the pmin and pmax percentiles; returns (array,
    lo, hi)."""
    lo, hi = np.percentile(x, (pmin, pmax))
    if hi - lo < 1e-6 * max(abs(hi), 1.0):
        hi = lo + max(float(np.max(x)) - lo, 1.0)
    return ((x - lo) / (hi - lo)).astype(np.float32), float(lo), float(hi)


def _ramp(n, overlap):
    """Blending weights along one axis of a tile: rising over `overlap` at each end."""
    w = np.ones(n, np.float32)
    if overlap > 0 and n > 2:
        r = min(overlap, n // 2)
        edge = (np.arange(r, dtype=np.float32) + 1) / (r + 1)
        w[:r] = edge
        w[n - r:] = edge[::-1]
    return w


def _even_pad(shape, minimum=8):
    """Padding (before, after) per axis to an even size of at least `minimum`."""
    out = []
    for n in shape:
        m = max(n + (n % 2), minimum)
        out.append((0, m - n))
    return out


def _norm_layers(model, device):
    """The LayerNorm modules in the order a forward pass uses them."""
    order = []
    hooks = [m.register_forward_pre_hook(lambda mod, inp: order.append(mod))
             for m in model.modules() if isinstance(m, LayerNorm)]
    try:
        model(torch.zeros(1, 1, 8, 16, 16, device=device))
    finally:
        for h in hooks:
            h.remove()
    return order


def _owned(starts, n, size):
    """Per tile start, the [a, b) it owns along one axis (overlaps split in the middle,
    on even coordinates so the half-resolution path splits the same way)."""
    out = []
    for i, a in enumerate(starts):
        lo = 0 if i == 0 else (a + starts[i - 1] + size) // 2 // 2 * 2
        hi = n if i == len(starts) - 1 else (starts[i + 1] + a + size) // 2 // 2 * 2
        out.append((lo - a, hi - a))
    return out


def _mask_fn(full_shape, nz, own_y, own_x):
    """For a tensor of any resolution of a tile, the voxels the tile owns."""
    dz, dy, dx = full_shape

    def mask(x):
        d, h, w = x.shape[-3:]
        fz, fy, fx = dz // d, dy // h, dx // w
        m = torch.zeros((1, 1, d, h, w), dtype=torch.bool, device=x.device)
        m[..., : -(-nz // fz), own_y[0] // fy: own_y[1] // fy, own_x[0] // fx: own_x[1] // fx] = True
        return m
    return mask


@torch.no_grad()
def predict(model, volume, device="cpu", tile=0, overlap=32, progress=None):
    """Run the network on a normalised ZYX volume, in Y-X tiles of `tile` pixels (0: the
    whole volume) that overlap by `overlap` and are blended linearly. Returns float32.

    The network normalises its layers over the whole of its input, so a tile run on its
    own would be normalised to itself: a tile over empty space would have its noise
    stretched into bright spots. In tiles, each layer's statistics are therefore first
    gathered over the whole volume (each tile counting the voxels it owns), one layer
    after the other, and then used in every tile. That costs several passes over the
    tiles (more with many small tiles), and gives the whole volume's result to within a
    few % at the tiles' edges."""
    volume = np.asarray(volume, np.float32)
    if volume.ndim != 3:
        raise ValueError("RLN works on Z stacks (ZYX)")
    model = model.to(device)
    nz, ny, nx = volume.shape
    if not tile or (tile >= ny and tile >= nx):
        starts = [(0, 0, ny, nx)]
    else:
        step = max(16, tile - overlap)
        ys = list(range(0, max(ny - tile, 0) + 1, step))
        xs = list(range(0, max(nx - tile, 0) + 1, step))
        if ys[-1] + tile < ny:
            ys.append(ny - tile)
        if xs[-1] + tile < nx:
            xs.append(nx - tile)
        starts = [(y, x, min(tile, ny), min(tile, nx)) for y in ys for x in xs]
    def tensor(y0, x0, th, tw):
        block = volume[:, y0:y0 + th, x0:x0 + tw]
        pads = _even_pad(block.shape)
        padded = np.pad(block, pads, mode="reflect" if min(block.shape) > 1 else "edge")
        return torch.as_tensor(padded[None, None], device=device), block.shape

    layers = []
    if len(starts) > 1:
        ys = sorted({s[0] for s in starts})
        xs = sorted({s[1] for s in starts})
        own_y = dict(zip(ys, _owned(ys, ny, starts[0][2])))
        own_x = dict(zip(xs, _owned(xs, nx, starts[0][3])))
        layers = _norm_layers(model, device)
    try:
        for k, layer in enumerate(layers):
            layer.acc = None
            for y0, x0, th, tw in starts:
                t, _ = tensor(y0, x0, th, tw)
                layer.collect = _mask_fn(t.shape[-3:], nz, own_y[y0], own_x[x0])
                try:
                    model(t)
                except _Collected:
                    pass
            layer.collect = None
            s1, s2, cnt = layer.acc
            mean = s1 / cnt
            layer.fixed = (torch.tensor(mean, device=device, dtype=torch.float32),
                           torch.tensor(max(s2 / cnt - mean * mean, 0.0), device=device, dtype=torch.float32))
            if progress is not None:
                progress(0.5 * (k + 1) / len(layers), f"statistics of layer {k + 1} of {len(layers)}")
        out = _blend(model, starts, tensor, volume.shape, overlap, ny, nx, progress, 0.5 if layers else 0.0)
    finally:
        for layer in layers:
            layer.collect = layer.fixed = layer.acc = None
    return out


def _blend(model, starts, tensor, shape, overlap, ny, nx, progress, done):
    out = np.zeros(shape, np.float32)
    weight = np.zeros(shape[1:], np.float32)
    for n, (y0, x0, th, tw) in enumerate(starts):
        t, bshape = tensor(y0, x0, th, tw)
        pred = model(t)[2][0, 0].cpu().numpy()[: bshape[0], : bshape[1], : bshape[2]]
        w = (_ramp(th, overlap if th < ny else 0)[:, None] * _ramp(tw, overlap if tw < nx else 0)[None, :])
        out[:, y0:y0 + th, x0:x0 + tw] += pred * w[None]
        weight[y0:y0 + th, x0:x0 + tw] += w
        if progress is not None:
            progress(done + (1 - done) * (n + 1) / len(starts),
                     f"tile {n + 1} of {len(starts)}" if len(starts) > 1 else "")
    return out / np.maximum(weight, 1e-6)[None]


def auto_tile(shape, device="cpu", budget=None):
    """Y-X tile edge that fits the memory budget (0 = whole volume). The network keeps
    about 40 float32 values per voxel while it runs."""
    per_voxel = 40 * 4
    if budget is None:
        if str(device).startswith("cuda"):
            free, _ = torch.cuda.mem_get_info()
            budget = 0.5 * free
        else:
            budget = 2 * 2 ** 30
    nz = max(8, shape[0] + shape[0] % 2)
    if nz * shape[1] * shape[2] * per_voxel <= budget:
        return 0
    side = int(math.sqrt(budget / per_voxel / nz))
    return max(64, side // 16 * 16)
