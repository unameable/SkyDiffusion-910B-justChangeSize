"""Depth ordering and per-pixel front-to-back transmittance."""
import torch

from . import runtime


def visibility_order(pixel, splat, z):
    """Order by pixel, increasing depth and finally original Gaussian index."""
    if runtime.use_npu_ops(z):
        # Footprints are emitted in splat order. Two stable sorts preserve
        # depth ties without packing pixel and rank into one large integer.
        by_depth = torch.sort(z[splat], stable=True).indices
        by_pixel = torch.sort(pixel[by_depth].int(), stable=True).indices
        return by_depth[by_pixel]
    ranks = torch.sort(z, stable=True).indices.argsort()
    return (pixel * z.numel() + ranks[splat]).argsort()


def _inclusive(pixel, values):
    """Segmented sum on runs of equal pixel ids, including the current value."""
    n = values.numel()
    if n <= 1:
        return values
    width = min(n, 32)
    pad = -n % width
    if pad:
        pixel = torch.cat((pixel, pixel.new_full((pad,), -1)))
        values = torch.cat((values, values.new_zeros(pad)))
    ids, sums = pixel.view(-1, width), values.view(-1, width)
    step = 1
    while step < width:
        same = ids[:, step:] == ids[:, :-step]
        tail = sums[:, step:] + torch.where(same, sums[:, :-step], 0.)
        sums = torch.cat((sums[:, :step], tail), dim=1)
        step *= 2
    # A pixel can span any number of blocks. Scan just the block tails,
    # then add each carry only to the matching leading run of the next block.
    if sums.shape[0] > 1:
        carry = _inclusive(ids[:-1, -1], sums[:-1, -1])
        same = ids[1:] == ids[:-1, -1:]
        sums = torch.cat((sums[:1], sums[1:] + torch.where(same, carry[:, None], 0.)))
    return sums.flatten()[:n]


def _exclusive(pixel, values):
    if values.numel() <= 1:
        return torch.zeros_like(values)
    prefix = _inclusive(pixel[:-1], values[:-1])
    return torch.cat((values.new_zeros(1), torch.where(pixel[1:] == pixel[:-1], prefix, 0.)))


class _PixelPrefix(torch.autograd.Function):
    """The transpose of a segmented exclusive sum is the same sum in reverse."""
    @staticmethod
    def forward(ctx, pixel, values):
        ctx.save_for_backward(pixel)
        return _exclusive(pixel, values)

    @staticmethod
    def backward(ctx, grad):
        pixel, = ctx.saved_tensors
        return None, _exclusive(pixel.flip(0), grad.flip(0)).flip(0)


def composite_weights(pixel, alpha, num_pixels):
    """Multiply opacity by the exclusive product of nearer transparencies."""
    if runtime.use_npu_ops(alpha):
        # Restart at each pixel. A global float32 prefix loses precision when
        # a long opaque foreground precedes a nearly transparent pixel.
        a = alpha.float()
        log_t = _PixelPrefix.apply(pixel.int(), torch.log1p(-a))
        return (a * log_t.exp()).to(alpha.dtype)
    # Keep the original CPU/CUDA reference for existing checkpoints.
    log_t = torch.log1p(-alpha.double())
    prefix = torch.cat((log_t.new_zeros(1), log_t.cumsum(0)))
    starts = torch.bincount(pixel, minlength=num_pixels).cumsum(0)
    starts = torch.cat((starts.new_zeros(1), starts[:-1]))
    return alpha * (prefix[:-1] - prefix[starts[pixel]]).exp().to(alpha.dtype)
