"""Query source PDFs and detail features from sparse target-view surface proposals."""
import torch
from torch import nn
from torch.nn import functional as F

from .bev_proposals import propose_heights
from .multiview import project_heights
from .source_depth import depth_consistency


def splat_evidence(values, grid, z, valid, depths, fine_hw):
    """Trilinear scatter from target queries into each source's (depth, y, x) grid.

    Average collisions, retaining fractional support for isolated query footprints.
    A missing query contributes neither evidence nor normalization mass.
    """
    b, v, channels = values.shape[:3]
    h, w = fine_hw
    d = depths.numel()
    x, y = grid.reshape(b * v, -1, 2).unbind(-1)
    iz = (z.reshape(b * v, -1) - depths[0]) / (depths[1] - depths[0])
    coords = torch.stack((iz, (y + 1) * (h / 2) - .5, (x + 1) * (w / 2) - .5), -1)
    mask = valid.reshape(b * v, -1, 1)
    coords = torch.where(mask, coords, 0.)
    base = coords.floor()
    corners = coords.new_tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
    delta = (coords - base).unsqueeze(-2)
    weight = (1 - (delta - corners).abs()).prod(-1)
    di, yi, xi = (base.unsqueeze(-2) + corners).long().unbind(-1)
    inside = mask & (di >= 0) & (di < d) & (yi >= 0) & (yi < h) & (xi >= 0) & (xi < w)
    index = torch.where(inside, (di * h + yi) * w + xi, 0).flatten(1)
    mass = weight * inside
    data = values.reshape(b * v, channels, -1, 1) * mass[:, None]
    result = values.new_zeros(b * v, channels, d * h * w)
    result.scatter_add_(2, index[:, None].expand(-1, channels, -1), data.flatten(2))
    count = values.new_zeros(b * v, 1, d * h * w)
    count.scatter_add_(2, index[:, None], mass.flatten(1)[:, None])
    return (result / count.clamp_min(1.)).view(b, v, channels, d, h, w)


def backward_evidence(inputs, coarse_prob, features, depths, heights, selected, temperature):
    """Project each target (pixel, world Z) into all views, then exclude self-votes."""
    grid, valid, z = project_heights(inputs, heights)
    b, v, p, ht, wt = z.shape
    cue, available = depth_consistency(
        coarse_prob.flatten(0, 1), depths, grid.reshape(b * v, p, ht, wt, 2),
        z.flatten(0, 1), (valid & selected[:, None]).flatten(0, 1))
    cue, available = cue.reshape_as(z), available.reshape_as(z)
    samples = F.grid_sample(features.flatten(0, 1), grid, padding_mode='border',
                            align_corners=False).view(b, v, -1, p, ht, wt)
    others = available.sum(1, keepdim=True) - available.long()
    usable = available & (others > 0)
    agreement = (cue.sum(1, keepdim=True) - cue) / others.clamp_min(1)
    # Sum squared residuals to all valid views. Self-residual is identically zero.
    masked = samples * available[:, :, None]
    total = masked.sum(1, keepdim=True)
    square_sum = masked.square().sum(1, keepdim=True)
    residual = square_sum - 2 * masked * total + masked.square() * available.sum(1, keepdim=True)[:, :, None]
    mse = residual.mean(2).clamp_min(0.) / others.clamp_min(1)
    similarity = torch.exp(-mse / temperature)
    # Compare proposals along the SAME target ray. With one proposal or tied
    # evidence the relative preference is neutral. Avoid softmax of all -inf.
    logits = agreement - mse / temperature
    preference = logits.masked_fill(~usable, torch.finfo(logits.dtype).min).softmax(2)
    preference = preference - 1. / usable.sum(2, keepdim=True).clamp_min(1)
    evidence = torch.stack((agreement, similarity, preference, others / (v - 1)), dim=2)
    return splat_evidence(evidence, grid, z, usable, depths, features.shape[-2:])


class BEVFeedback(nn.Module):
    """Extra input channels of the first fine Conv3d, initialized to zero."""
    def __init__(self, config, channels, temperature):
        super().__init__()
        self.stride = config['match_stride']
        self.z_min, self.z_max = config['z_min'], config['z_max']
        self.temperature = temperature
        self.conv = nn.Conv3d(4, channels, 3, padding=1, bias=False)
        nn.init.zeros_(self.conv.weight)

    def forward(self, inputs, coarse_prob, features, depths):
        target_hw = tuple(int(s) // self.stride for s in inputs['target_hw'][0].tolist())
        # Only the discrete proposal choice is detached. Backward queries train
        # both the coarse PDF and the fine image encoder through grid_sample.
        with torch.no_grad():
            heights, selected = propose_heights(inputs, coarse_prob, depths, target_hw,
                                                self.z_min, self.z_max, num_peaks=2)
        return backward_evidence(inputs, coarse_prob, features, depths, heights, selected,
                                 self.temperature)
