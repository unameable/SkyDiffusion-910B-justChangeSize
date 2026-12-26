"""Sparse voxel indexing using tensor operations on the input device."""
import torch


def _group(coords):
    """Group signed XYZ rows in lexicographic order without packing large keys."""
    order = torch.sort(coords[:, 2], stable=True).indices
    for axis in (1, 0):
        order = order[torch.sort(coords[order, axis], stable=True).indices]
    rows = coords[order]
    changes = (rows[1:] != rows[:-1]).any(dim=1)
    first = torch.cat((changes.new_ones(1), changes)).int()
    starts = first.nonzero().flatten()
    counts = torch.cat((starts[1:], starts.new_full((1,), len(rows)))) - starts
    groups = first.cumsum(0, dtype=torch.int32) - 1
    inverse = torch.empty_like(groups).scatter_(0, order, groups)
    return rows[starts], inverse.long(), counts


def _neighbours(voxels):
    # In XYZ order, face-adjacent Z pairs must be consecutive. Two stable
    # sorts produce the corresponding orders for Y (ZXY) and X (YZX).
    by_z = torch.arange(len(voxels), device=voxels.device)
    by_y = torch.sort(voxels[:, 2], stable=True).indices
    by_x = by_y[torch.sort(voxels[by_y, 1], stable=True).indices]
    orders = torch.stack((by_x, by_y, by_z))
    rows = voxels[orders]
    axes = torch.eye(3, dtype=voxels.dtype, device=voxels.device)
    pairs = (rows[:, 1:] - rows[:, :-1] == axes[:, None]).all(dim=2)

    # Scatter both directions back into XYZ order. Each row is a permutation,
    # so there are no conflicting writes. Missing entries are masked on use.
    ids = orders.int()
    end = ids.new_full((3, 1), -1)
    pos = torch.cat((torch.where(pairs, ids[:, 1:], -1), end), dim=1)
    neg = torch.cat((end, torch.where(pairs, ids[:, :-1], -1)), dim=1)
    result = torch.cat((torch.empty_like(ids).scatter_(1, orders, pos),
                        torch.empty_like(ids).scatter_(1, orders, neg))).T.contiguous()
    return result.clamp_min(0).long(), result >= 0


@torch.no_grad()
def index_voxels(xyz, voxel_size, with_parent):
    """Index occupied cells, their six faces and optionally their 2x2x2 parents.

    The renderer passes nonempty [N, 3] world points. Only discrete indices
    are built here. Differentiable pooling still uses the original points.
    """
    coords = (xyz / voxel_size).floor().int()
    voxels, inverse, counts = _group(coords)
    indices, present = _neighbours(voxels)
    parent_group = parent_counts = None
    if with_parent:
        # Floor signed world cells before pooling one vote per occupied voxel.
        _, parent_group, parent_counts = _group(voxels // 2)
    return inverse, counts, indices, present, parent_group, parent_counts
