"""The network of the hair cell detector (HCAT, Buswinka et al. 2023): torchvision's Faster R-CNN
with a ConvNeXt backbone and a feature pyramid.

Copyright (c) 2020 buswinka (hcat 0.2.29); ConvNeXt: Copyright (c) Meta Platforms, Inc. and
affiliates. Both MIT, see LICENSE in this folder. Reduced to what running the published weights
needs; the names of the layers must stay as they are, because the weights are stored under them.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.ops.feature_pyramid_network import FeaturePyramidNetwork


class LayerNorm(nn.Module):
    """Layer normalisation of (N, H, W, C), or of (N, C, H, W) with `channels_first`."""

    def __init__(self, dim, channels_first=False, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.channels_first, self.eps = channels_first, eps

    def forward(self, x):
        if not self.channels_first:
            return F.layer_norm(x, self.weight.shape, self.weight, self.bias, self.eps)
        mean = x.mean(1, keepdim=True)
        x = (x - mean) / torch.sqrt((x - mean).pow(2).mean(1, keepdim=True) + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = LayerNorm(dim)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(self, x):
        y = self.norm(self.dwconv(x).permute(0, 2, 3, 1))
        y = self.gamma * self.pwconv2(self.act(self.pwconv1(y)))
        return x + y.permute(0, 3, 1, 2)


class ConvNeXt(nn.Module):
    def __init__(self, depths, dims, out_channels=256):
        super().__init__()
        self.out_channels = out_channels
        self.fpn = FeaturePyramidNetwork(in_channels_list=dims, out_channels=out_channels)
        self.downsample_layers = nn.ModuleList([nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4), LayerNorm(dims[0], channels_first=True))])
        for a, b in zip(dims, dims[1:]):
            self.downsample_layers.append(nn.Sequential(LayerNorm(a, channels_first=True),
                                                        nn.Conv2d(a, b, kernel_size=2, stride=2)))
        self.stages = nn.ModuleList([nn.Sequential(*[Block(d) for _ in range(n)]) for d, n in zip(dims, depths)])
        self.norms = nn.ModuleList([LayerNorm(d, channels_first=True) for d in dims])

    def forward(self, x):
        out = OrderedDict()
        for i, (down, stage, norm) in enumerate(zip(self.downsample_layers, self.stages, self.norms)):
            x = norm(stage(down(x)))
            out[str(i)] = x
        return self.fpn(out)


def hair_cell_network():
    """The detector with random weights: 3 channels in; classes 1 and 2 (0 is the background)."""
    anchors = AnchorGenerator(sizes=((16,), (32,), (64,), (128,)), aspect_ratios=((0.5, 1.0, 2.0),) * 4)
    return FasterRCNN(ConvNeXt(depths=(3, 3, 27, 3), dims=(128, 256, 512, 1024)), num_classes=3,
                      rpn_anchor_generator=anchors, min_size=256, max_size=600).eval()
