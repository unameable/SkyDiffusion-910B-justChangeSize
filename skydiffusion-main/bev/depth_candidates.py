"""Sparse fine matching with a shared physical depth axis for Conv3d and BEV."""
import torch
from torch import nn


class FineDepthCandidates(nn.Module):
    """One reusable sampling and interpolation plan per possible coarse peak.

    Global samples cover both endpoints. Local samples fill the nearest
    *unused* bins, including when a peak is at the near or far limit. The
    tables depend only on the configuration and add no checkpoint tensors.
    """
    def __init__(self, bins, fine_bins, local_bins):
        super().__init__()
        if (type(fine_bins) is not int or type(local_bins) is not int or
                not 0 <= local_bins <= fine_bins - 2 or fine_bins > bins):
            raise ValueError('Expected 2 <= fine_depth_bins <= depth_bins and at least 2 global bins')
        global_bins = fine_bins - local_bins
        anchors = torch.linspace(0, bins - 1, global_bins).round().long()
        selected = torch.zeros(bins, bins, dtype=torch.bool)
        selected[:, anchors] = True
        axis = torch.arange(bins)
        if local_bins:
            # Resolve equal distances deterministically toward smaller Z.
            distance = (axis[:, None] - axis).abs()
            order = (distance * bins + axis).masked_fill(selected, bins * bins).argsort(1)
            selected.scatter_(1, order[:, :local_bins], True)
        indices = axis.expand_as(selected)[selected].reshape(bins, fine_bins)
        lower = selected.long().cumsum(1) - 1
        upper = lower + (~selected).long()
        left, right = indices.gather(1, lower), indices.gather(1, upper)
        weight = (axis - left) / (right - left).clamp_min(1)
        for name, table in (('indices', indices), ('lower', lower),
                            ('upper', upper), ('weight', weight)):
            self.register_buffer(name, table, persistent=False)

    @staticmethod
    def _lookup(table, peak):
        b, h, w = peak.shape
        return table.index_select(0, peak.reshape(-1)).reshape(b, h, w, -1).movedim(-1, 1)

    def forward(self, depths, peak):
        """Return actual [B,Dfine,H,W] camera-Z queries for one reference band."""
        return depths[self._lookup(self.indices, peak)]

    def restore(self, match, peak):
        """Align cost channels before 3D filtering across neighbouring rays.

        Interpolate evidence, never normalized probability mass. A projected
        view count is discrete, so use the nearest measured support there.
        """
        lower = self._lookup(self.lower, peak)
        upper = self._lookup(self.upper, peak)
        weight = self._lookup(self.weight, peak)

        def interpolate(values):
            shape = (-1, values.shape[1], -1, -1, -1)
            left = values.gather(2, lower[:, None].expand(*shape))
            right = values.gather(2, upper[:, None].expand(*shape))
            return left + (right - left) * weight[:, None]

        cost, count, *extra = match
        nearest = torch.where(weight > .5, upper, lower)
        result = interpolate(cost), count.gather(2, nearest[:, None])
        if extra:
            return (*result, interpolate(extra[0][:, None])[:, 0])
        return result
