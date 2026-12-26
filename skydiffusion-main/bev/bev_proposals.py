"""Forward proposals for sparse target-to-source depth queries."""
import torch

from .runtime import solve
from .baseline import scaled_intrinsics
from .multiview import PROJECTION_POINTS
from .source_depth import world_candidates


@torch.no_grad()
def propose_heights(inputs, coarse_prob, depths, target_hw, z_min, z_max, num_peaks=2):
    """Splat B,V,D,H,W source PDFs and return B,P,Ht,Wt world Z and validity.

    The histogram only groups existing points. No target plane is reprojected
    here. Discrete selection is detached, so backward queries should sample
    the original source PDFs. Invalid slots contain z_min and must be masked.
    """
    b, v, d, h, w = coarse_prob.shape
    oh, ow = target_hw
    sizes = inputs['target_hw']
    if (min(v, h, w, oh, ow, num_peaks) < 1 or d < 2 or depths.shape != (d,)
            or inputs['images'].shape[:2] != (b, v) or not z_min < z_max
            or not torch.all(sizes == sizes[0])):
        raise ValueError('Invalid source posterior, target grid or height range')

    source_K = scaled_intrinsics(inputs['K'], inputs['images'].shape[-2:], (h, w))
    target_K = scaled_intrinsics(inputs['target_K'], sizes[0].tolist(), target_hw)
    pose = inputs['target_c2w']
    # Allow separated maxima even for small source lattices. Only two scalar
    # moments are stored per bucket, independent of the number of views.
    bins = max(d, 8)
    sums = source_K.new_zeros(b, 2, bins * oh * ow)

    def splat_chunk(i, axis, prob, supported):
        # Keep projection buffers local so they are released before the next chunk.
        world = world_candidates(source_K[:, i], inputs['c2w'][:, i], axis, h, w)
        camera = solve(pose[:, :3, :3], world - pose[:, :3, 3, None])
        camera_z, z = camera[:, 2], world[:, 2]
        uv = (target_K @ camera)[:, :2] / camera_z[:, None].clamp_min(1e-7)
        x, y = uv.unbind(1)
        valid = ((camera_z > 1e-7) & (x > -1) & (x < ow) & (y > -1) & (y < oh)
                 & (z >= z_min) & (z <= z_max))
        uv = torch.where(valid[:, None], uv, 0.)
        corner = uv.floor()
        x0, y0 = corner.long().unbind(1)
        dx, dy = (uv - corner).unbind(1)
        offset = torch.where(valid, z - z_min, 0.)
        bucket = (offset * ((bins - 1) / (z_max - z_min))).round().long()

        # Squaring suppresses diffuse votes without discarding secondary peaks.
        mass = torch.where(supported, prob.square(), 0.).flatten(1) * valid
        moments = torch.stack((mass, mass * offset), 1)
        for ix, wx in ((x0, 1 - dx), (x0 + 1, dx)):
            for iy, wy in ((y0, 1 - dy), (y0 + 1, dy)):
                inside = (ix >= 0) & (ix < ow) & (iy >= 0) & (iy < oh)
                index = bucket * (oh * ow) + (iy * ow + ix).clamp(0, oh * ow - 1)
                sums.scatter_add_(2, index[:, None].expand_as(moments),
                                  moments * (wx * wy * inside)[:, None])

    planes = max(1, PROJECTION_POINTS // (b * h * w))
    for i in range(v):
        # Individual chunks may be flat even when the full ray has support.
        prob = coarse_prob[:, i]
        supported = prob.amax(1, keepdim=True) > prob.amin(1, keepdim=True)
        for start in range(0, d, planes):
            band = slice(start, start + planes)
            splat_chunk(i, depths[band], prob[:, band], supported)

    weight, moment = sums.view(b, 2, bins, oh, ow).unbind(1)
    # Asymmetric ties retain one representative per plateau and prevent
    # adjacent height buckets from occupying both backward queries.
    peaks = weight > 1e-8
    peaks[:, 1:] &= weight[:, 1:] > weight[:, :-1]
    peaks[:, :-1] &= weight[:, :-1] >= weight[:, 1:]
    scores = weight.masked_fill(~peaks, 0.)
    heights, masks = [], []
    for _ in range(num_peaks):
        best, index = scores.max(1, keepdim=True)
        valid = best > 0
        offset = moment.gather(1, index) / best.clamp_min(1e-8)
        heights.append(z_min + torch.where(valid, offset, 0.))
        masks.append(valid)
        scores.scatter_(1, index, 0.)
    return torch.cat(heights, 1), torch.cat(masks, 1)
