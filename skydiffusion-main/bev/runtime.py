"""Device selection and differentiable camera geometry for CUDA, Ascend and CPU."""
import os

import torch


_DEVICES = ('cpu', 'cuda', 'npu')


def add_device_argument(parser):
    default = os.environ.get('SKY_DEVICE')
    if default is None:
        default = 'cuda' if torch.cuda.is_available() else 'cpu'
    parser.add_argument('--device', choices=_DEVICES, default=default,
                        help='Execution device (default: SKY_DEVICE, otherwise CUDA if available or CPU)')


def configure_device(parser, device):
    """Check the requested backend before creating output or reading checkpoints."""
    # argparse does not validate choices for a default supplied by the environment.
    if device not in _DEVICES:
        parser.error(f'Invalid SKY_DEVICE={device!r}. Choose cpu, cuda or npu.')
    if device == 'npu':
        try:
            import torch_npu  # Register the NPU backend on PyTorch.
            available = torch.npu.is_available()
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            parser.error(f'Cannot initialize Ascend NPU. Check torch-npu and the CANN environment: {exc}')
        if not available:
            parser.error('Ascend NPU unavailable. Check npu-smi info, CANN and device visibility, '
                         'or explicitly pass --device cpu.')
    elif device == 'cuda' and not torch.cuda.is_available():
        if torch.version.cuda is None:
            parser.error(f'PyTorch {torch.__version__} has no CUDA support. '
                         'Activate an environment with CUDA-enabled PyTorch.')
        parser.error(f'CUDA {torch.version.cuda} unavailable. Check nvidia-smi, the driver '
                     'and CUDA_VISIBLE_DEVICES in this environment.')
    return device


def device_name(device):
    return 'cpu' if device == 'cpu' else getattr(torch, device).get_device_name()


def synchronize(device):
    if device != 'cpu':
        getattr(torch, device).synchronize()


def use_npu_ops(tensor):
    return tensor.device.type == 'npu'


def _camera_inverse(matrix):
    """Adjugate inverse for nonsingular WHU intrinsics and rounded rotations."""
    if matrix.shape[-2:] != (3, 3):
        raise ValueError('Camera matrices must have shape (..., 3, 3)')
    if matrix.dtype in (torch.float16, torch.bfloat16):
        matrix = matrix.float()
    a, b, c, d, e, f, g, h, i = matrix.flatten(-2).unbind(-1)
    # Using R.T instead would shift projections for rounded camera poses.
    p, q, r = e*i - f*h, f*g - d*i, d*h - e*g
    det = a*p + b*q + c*r
    adj = torch.stack((p, c*h - b*i, b*f - c*e,
                       q, a*i - c*g, c*d - a*f,
                       r, b*g - a*h, a*e - b*d), -1)
    return (adj / det[..., None]).reshape(matrix.shape)


def inverse3x3(matrix):
    if use_npu_ops(matrix):
        return _camera_inverse(matrix).to(matrix.dtype)
    return torch.linalg.inv(matrix)


def solve(matrix, rhs):
    """Solve a camera system with all projected points on the same device."""
    if use_npu_ops(matrix):
        inverse = _camera_inverse(matrix)
        vector = rhs.ndim == 1 or rhs.shape == matrix.shape[:-1]
        points = rhs.unsqueeze(-1) if vector else rhs
        result = (inverse @ points.to(inverse.dtype)).to(rhs.dtype)
        return result.squeeze(-1) if vector else result
    return torch.linalg.solve(matrix, rhs)


def _linear_stencil(x, size, padding_mode, align_corners):
    """Return the two sample indices and interpolation weights along one axis."""
    x = (x + 1) * ((size - 1) / 2) if align_corners else ((x + 1) * size - 1) / 2
    if padding_mode == 'border':
        # grid_sample assigns zero grid gradient at the border itself, too.
        x = torch.where((x > 0) & (x < size - 1), x, x.detach().clamp(0, size - 1))
    else:
        x = x.clamp(-2, size)
    lo = x.floor()
    frac = x - lo
    weight = torch.stack((1 - frac, frac), -1)
    index = torch.stack((lo, lo + 1), -1)
    if padding_mode == 'zeros':
        weight = weight * ((index >= 0) & (index < size))
    return index.clamp(0, size - 1).long(), weight


def _sample_points(volume, points, padding_mode, align_corners):
    b, c, d, h, w = volume.shape
    x, y, z = points.unbind(-1)
    ix, wx = _linear_stencil(x, w, padding_mode, align_corners)
    iy, wy = _linear_stencil(y, h, padding_mode, align_corners)
    iz, wz = _linear_stencil(z, d, padding_mode, align_corners)
    # Form all eight corners with one gather. The backward pass accumulates
    # repeated indices, including multiple projections into the same voxel.
    rows = (iz[..., :, None] * h + iy[..., None, :]).flatten(-2)
    index = (rows[..., :, None] * w + ix[..., None, :]).flatten(1)
    pair = (wz[..., :, None] * wy[..., None, :]).flatten(-2)
    weight = (pair[..., :, None] * wx[..., None, :]).flatten(-2)
    values = volume.flatten(2).gather(2, index[:, None].expand(-1, c, -1))
    return (values.reshape(b, c, points.shape[1], 8) * weight[:, None]).sum(-1)


# Bound temporary corner buffers even when a full-resolution volume is queried.
_VOLUME_CHUNK = 1 << 20


def sample_volume(volume, grid, *, mode='bilinear', padding_mode='zeros', align_corners=False):
    """Trilinear NCDHW sampling for the depth PDF, BEV feedback and volume head."""
    if not use_npu_ops(volume):
        return torch.nn.functional.grid_sample(volume, grid, mode=mode,
                                               padding_mode=padding_mode,
                                               align_corners=align_corners)
    if mode != 'bilinear' or padding_mode not in ('zeros', 'border'):
        raise ValueError('NPU volume sampling requires bilinear mode and zeros or border padding')
    if (volume.ndim != 5 or grid.ndim != 5 or grid.shape[-1] != 3
            or volume.shape[0] != grid.shape[0]):
        raise ValueError('Expected B,C,D,H,W volume and B,Dout,Hout,Wout,3 grid')
    b, c = volume.shape[:2]
    points = grid.flatten(1, 3)
    if points.dtype in (torch.float16, torch.bfloat16):
        points = points.float()
    # Keep each view intact when possible. Each backward gather then writes
    # only that view's gradient and keeps the order of repeated border samples.
    per_view = points.shape[1] * c
    if per_view <= _VOLUME_CHUNK < per_view * b:
        chunk = _VOLUME_CHUNK // per_view
        parts = [_sample_points(v, p, padding_mode, align_corners)
                 for v, p in zip(volume.split(chunk), points.split(chunk))]
        sampled = torch.cat(parts, dim=0)
    elif per_view > _VOLUME_CHUNK:
        chunk = max(1, _VOLUME_CHUNK // max(1, b * c))
        parts = [_sample_points(volume, part, padding_mode, align_corners)
                 for part in points.split(chunk, dim=1)]
        sampled = torch.cat(parts, dim=2)
    else:
        sampled = _sample_points(volume, points, padding_mode, align_corners)
    return sampled.reshape(b, c, *grid.shape[1:4]).to(volume.dtype)
