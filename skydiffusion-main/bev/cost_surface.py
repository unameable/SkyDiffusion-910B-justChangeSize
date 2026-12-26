"""Project the source cost-volume posterior directly onto the target grid."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .runtime import solve
from .baseline import scaled_intrinsics
from .source_depth import world_candidates


@dataclass
class ProjectedSurface:
    height: torch.Tensor
    supported: torch.Tensor
    margin: torch.Tensor


class CostSurface(nn.Module):
    """Bilinear forward splat of probability, world height and source margin.

    No target depth bins or learned colour-to-height scores. Keep the world
    bounds and spatial stride that the renderer and correction heads expect.
    """

    # Limit the per-corner scatter tables while retaining every view and bin.
    max_points = 900_000

    def __init__(self, config, power=2):
        super().__init__()
        self.config = {k: config[k] for k in ('plane_z', 'z_min', 'z_max', 'match_stride')}
        if power not in (1, 2):
            raise ValueError('Expected linear or squared posterior mass')
        self.power = power

    def forward(self, inputs, probabilities, depths):
        b, v, d, h, w = probabilities.shape
        sizes = inputs['target_hw']
        th, tw = map(int, sizes[0].tolist())
        stride = self.config['match_stride']
        oh, ow = th // stride, tw // stride
        if min(oh, ow) < 1 or not torch.all(sizes == sizes[0]):
            raise ValueError('Expected matching, nonempty target grids')
        if d != depths.numel() or d < 2 or inputs['images'].shape[:2] != (b, v):
            raise ValueError('Incompatible source posterior')
        source_K = scaled_intrinsics(inputs['K'], inputs['images'].shape[-2:], (h, w))
        target_K = scaled_intrinsics(inputs['target_K'], (th, tw), (oh, ow))
        first, second = probabilities.topk(2, dim=2).values.unbind(2)
        gap = (first - second)[:, :, None]
        chunk = max(1, self.max_points // (b * v * h * w))
        totals = None
        for i in range(0, d, chunk):
            args = (inputs, probabilities[:, :, i:i + chunk], depths[i:i + chunk],
                    gap, source_K, target_K, oh, ow)
            if chunk < d and torch.is_grad_enabled():
                part = checkpoint(self._moments, *args, use_reentrant=False, preserve_rng_state=False)
            else:
                part = self._moments(*args)
            totals = part if totals is None else totals + part
        # Normalize once per ray, after accumulating all depth slices.
        weight, offset, gap = totals.view(b, 3, oh, ow).unbind(1)
        supported = weight > 1e-8
        denom = weight.clamp_min(1e-8)
        return ProjectedSurface(self.config['plane_z'] + torch.where(supported, offset / denom, 0.),
                                supported, torch.where(supported, gap / denom, 0.))

    def _moments(self, inputs, probabilities, depths, gap, source_K, target_K, oh, ow):
        b, v, _, h, w = probabilities.shape
        world = world_candidates(source_K.flatten(0, 1), inputs['c2w'].flatten(0, 1),
                                 depths, h, w).view(b, v, 3, -1).transpose(1, 2).flatten(2)
        pose = inputs['target_c2w']
        # At the projected pixel p, Z_world = C_z + (R K^-1 p)_z * Z_target.
        # Accumulate Z_world itself, preserving level planes with tilted cameras.
        target = solve(pose[:, :3, :3], world - pose[:, :3, 3, None])
        camera_z = target[:, 2]
        z = world[:, 2]
        uv = (target_K @ target)[:, :2] / camera_z[:, None].clamp_min(1e-7)
        x, y = uv.unbind(1)
        valid = ((camera_z > 1e-7) & (x > -1) & (x < ow) & (y > -1) & (y < oh)
                 & (z >= self.config['z_min']) & (z <= self.config['z_max']))
        uv = torch.where(valid[:, None], uv, 0.)
        corner = uv.floor()
        x0, y0 = corner.long().unbind(1)
        dx, dy = (uv - corner).unbind(1)

        # Pool the source-ray top-two probability gap for the RGB gate. There
        # is no target height distribution from which to read a second margin.
        margin = gap.expand_as(probabilities).flatten(1)
        plane = self.config['plane_z']
        # Squaring before splatting limits contributions from diffuse rays.
        # No per-ray renormalization: a flat PDF should carry less total mass.
        mass = probabilities.flatten(1).pow(self.power) * valid
        moments = torch.stack((mass, mass * (z - plane), mass * margin), dim=1)
        totals = probabilities.new_zeros((b, 3, oh * ow))
        for ix, wx in ((x0, 1 - dx), (x0 + 1, dx)):
            for iy, wy in ((y0, 1 - dy), (y0 + 1, dy)):
                inside = (ix >= 0) & (ix < ow) & (iy >= 0) & (iy < oh)
                index = (iy * ow + ix).clamp(0, oh * ow - 1)
                totals.scatter_add_(2, index[:, None].expand_as(moments),
                                    moments * (wx * wy * inside)[:, None])
        return totals
