"""Learn image correspondences using local self-attention and global cross-view attention."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class _Attention(nn.Module):
    """Explicit attention for devices without fused attention kernels."""

    def __init__(self, channels, heads):
        super().__init__()
        self.heads = heads
        self.scale = (channels // heads) ** -0.5
        self.query = nn.Linear(channels, channels, bias=False)
        self.key_value = nn.Linear(channels, channels * 2, bias=False)
        self.output = nn.Linear(channels, channels)

    def forward(self, tokens, memory, valid=None):
        batch, length, channels = tokens.shape
        q = self.query(tokens).reshape(batch, length, self.heads, -1).transpose(1, 2)
        kv = self.key_value(memory).reshape(batch, memory.shape[1], 2, self.heads, -1)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(0)
        logits = (q * self.scale) @ k.transpose(-1, -2)
        if valid is not None:
            # Windows for each view use the same spatial padding mask.
            logits = logits.reshape(-1, valid.shape[0], self.heads, length, length)
            logits = logits.masked_fill(~valid[None, :, None, None], torch.finfo(logits.dtype).min)
            logits = logits.reshape(batch, self.heads, length, length)
        attended = logits.softmax(-1) @ v
        return self.output(attended.transpose(1, 2).reshape(batch, length, channels))


def _partition(x, size):
    """Split padded NHWC features into non-overlapping windows."""
    n, h, w, c = x.shape
    blocks = x.reshape(n, h // size, size, w // size, size, c)
    return blocks.transpose(2, 3).reshape(-1, size * size, c)


class _ViewLayer(nn.Module):
    def __init__(self, channels, heads, window_size):
        super().__init__()
        self.window_size = window_size
        self.self_norm = nn.LayerNorm(channels)
        self.self_attention = _Attention(channels, heads)
        self.cross_norm = nn.LayerNorm(channels)
        self.cross_attention = _Attention(channels, heads)
        self.ffn = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, 4 * channels),
                                 nn.GELU(), nn.Linear(4 * channels, channels))

    def forward(self, x, valid):
        b, views, h, w, c = x.shape
        size = self.window_size
        image = self.self_norm(x).reshape(b * views, h, w, c)
        if valid is not None:
            image = F.pad(image, (0, 0, 0, -w % size, 0, -h % size))
        hp, wp = image.shape[1:3]
        tiles = _partition(image, size)
        tiles = self.self_attention(tiles, tiles, valid)
        image = tiles.reshape(b * views, hp // size, wp // size, size, size, c)
        image = image.transpose(2, 3).reshape(b, views, hp, wp, c)
        x = x + image[:, :, :h, :w]

        # A corresponding point can lie far outside the reference window.
        # Pool only the other views' keys and values. Queries stay at full grid size.
        query = self.cross_norm(x).reshape(b * views, h * w, c)
        grid = query.transpose(1, 2).reshape(b * views, c, h, w)
        pooled = F.adaptive_avg_pool2d(grid, (min(h, 8), min(w, 8)))
        pooled = pooled.flatten(2).transpose(1, 2).reshape(b, views, -1, c)
        # Each cyclic shift supplies one distinct peer from the same scene.
        peers = torch.cat([pooled.roll(i, dims=1) for i in range(1, views)], dim=2)
        message = self.cross_attention(query, peers.reshape(b * views, -1, c))
        x = x + message.reshape_as(x)
        return x + self.ffn(x)


class MultiViewTransformer(nn.Module):
    """Update [B,V,C,H,W] features at 1/8 resolution before geometric matching.

    All views use the same position embedding and weights. Permuting the input
    cameras therefore permutes the outputs without changing scene content.
    """

    def __init__(self, channels=128, layers=6, heads=4, window_size=8):
        super().__init__()
        if min(channels, layers, heads, window_size) < 1 or channels % heads:
            raise ValueError("Use positive dimensions and a channel count divisible by heads")
        self.channels = channels
        self.window_size = window_size
        self.position = nn.Linear(2, channels, bias=False)
        self.layers = nn.ModuleList(_ViewLayer(channels, heads, window_size) for _ in range(layers))
        self.norm = nn.LayerNorm(channels)

    def forward(self, features):
        if features.ndim != 5 or features.shape[1] < 2 or features.shape[2] != self.channels:
            raise ValueError(f"Expected [B,V,{self.channels},H,W] with at least two views")
        b, views, _, h, w = features.shape
        if min(b, h, w) < 1:
            raise ValueError("Empty batch or spatial grid")
        # Normalized pixel centres avoid a learned table tied to the training resolution.
        axes = [(torch.arange(n, device=features.device, dtype=torch.float32) + .5) * (2 / n) - 1
                for n in (h, w)]
        position = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
        x = features.permute(0, 1, 3, 4, 2) + self.position(position.to(features.dtype))
        size = self.window_size
        valid = None
        if h % size or w % size:
            mask = features.new_ones(1, 1, h, w)
            mask = F.pad(mask, (0, -w % size, 0, -h % size))
            valid = _partition(mask.permute(0, 2, 3, 1), size).squeeze(-1).bool()
        # Recompute attention activations on large grids during the backward pass.
        recompute = self.training and torch.is_grad_enabled() and b * views * h * w >= 4096
        for layer in self.layers:
            if recompute:
                x = checkpoint(layer, x, valid, use_reentrant=False, preserve_rng_state=False)
            else:
                x = layer(x, valid)
        return self.norm(x).permute(0, 1, 4, 2, 3).contiguous()
