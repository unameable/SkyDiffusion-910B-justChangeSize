"""Shared, multi-scale image encoder for the WHU source cameras.

The stage widths and two-block layout follow DepthSplat's UniMatch CNN.
GroupNorm keeps each image independent of the batch and the other views.
"""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .mv_transformer import MultiViewTransformer


class _ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(8, out_channels),
        )
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.GroupNorm(8, out_channels),
            )

    def forward(self, x):
        return torch.relu(self.skip(x) + self.residual(x))


class SharedResidualEncoder(nn.Module):
    """Map B,V,3,H,W to 64, 96 and 128 channels at strides 2, 4 and 8."""

    def __init__(self):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False),
                nn.GroupNorm(8, 64),
                nn.ReLU(),
                _ResidualBlock(64, 64),
                _ResidualBlock(64, 64),
            ),
            nn.Sequential(_ResidualBlock(64, 96, stride=2), _ResidualBlock(96, 96)),
            nn.Sequential(_ResidualBlock(96, 128, stride=2), _ResidualBlock(128, 128)),
        ])
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, images):
        if images.ndim != 5 or images.shape[2] != 3:
            raise ValueError("Expected RGB images with shape [B,V,3,H,W]")
        batch, views = images.shape[:2]
        x = images.flatten(0, 1)
        # Retain the three feature maps, but recompute internal activations
        # during backward at native resolution. No stochastic layers here.
        recompute = self.training and torch.is_grad_enabled() and x.shape[-2] * x.shape[-1] >= 384 * 768
        pyramid = []
        for stage in self.stages:
            if recompute:
                x = checkpoint(stage, x, use_reentrant=False, preserve_rng_state=False)
            else:
                x = stage(x)
            pyramid.append(x.unflatten(0, (batch, views)))
        return tuple(pyramid)


class MultiViewFeatures(nn.Module):
    """Add cross-view context to both local descriptors before projection.

    Preserve the channel count and per-depth memory footprint of the existing
    cost volumes. Small nonzero gains keep the initial matching costs close to
    the texture-only costs while allowing gradients to reach all six layers.
    """

    def __init__(self, channels, *, layers=6, heads=4, window_size=8):
        super().__init__()
        self.encoder = SharedResidualEncoder()
        self.transformer = MultiViewTransformer(128, layers, heads, window_size)
        self.context = nn.Conv2d(128, 32, 1)
        self.coarse = nn.Sequential(nn.Conv2d(96 + 32, 32, 3, padding=1, bias=False),
                                    nn.GroupNorm(8, 32), nn.SiLU())
        self.coarse_out = nn.Conv2d(32, channels, 1, bias=False)
        self.fine_out = nn.Sequential(nn.Conv2d(64 + 32, 32, 3, padding=1, bias=False),
                                      nn.GroupNorm(8, 32), nn.SiLU(),
                                      nn.Conv2d(32, channels, 1, bias=False))
        self.gains = nn.Parameter(torch.full((2, channels, 1, 1), 0.25))

    def forward(self, images):
        half, quarter, eighth = self.encoder(images)
        context = self.context(self.transformer(eighth).flatten(0, 1))

        def merge(local, extended):
            up = F.interpolate(extended, size=local.shape[-2:], mode="bilinear",
                               align_corners=False)
            return torch.cat((local.flatten(0, 1), up), dim=1)

        coarse = self.coarse(merge(quarter, context))
        fine = self.fine_out(merge(half, coarse))
        return tuple((F.normalize(value, dim=1, eps=1e-6) * gain).unflatten(0, images.shape[:2])
                     for value, gain in zip((self.coarse_out(coarse), fine), self.gains.unbind(0)))
