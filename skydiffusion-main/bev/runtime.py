"""Device selection and differentiable CPU operations for WHU on Ascend."""
from itertools import chain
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
        parser.error('CUDA unavailable. Check your CUDA installation or pass --device cpu.')
    return device


def device_name(device):
    return 'cpu' if device == 'cpu' else getattr(torch, device).get_device_name()


def synchronize(device):
    if device != 'cpu':
        getattr(torch, device).synchronize()


def solve(matrix, rhs):
    """Keep the camera solve differentiable on backends lacking a native solver."""
    if matrix.device.type == 'npu':
        return torch.linalg.solve(matrix.cpu(), rhs.cpu()).to(matrix.device)
    return torch.linalg.solve(matrix, rhs)


def sample_volume(volume, grid, **options):
    """Use the same 5D grid sampler and its backward pass across backends."""
    sample = torch.nn.functional.grid_sample
    if volume.device.type == 'npu':
        return sample(volume.cpu(), grid.cpu(), **options).to(volume.device)
    return sample(volume, grid, **options)


def cpu_gaussian(head, inputs, height, source_prob, depth_values, base_rgb, *,
                 support, return_unordered):
    """Preserve the renderer's FP64 transmittance scan and gradients on Ascend."""
    from torch.func import functional_call

    # Copy with autograd intact, including non-persistent buffers such as pixel_offsets.
    # The optimizer retains the original parameters on the training device.
    state = {key: value.cpu() for key, value in chain(head.named_parameters(), head.named_buffers())}
    args = ({key: value.cpu() for key, value in inputs.items()},
            height.cpu(), source_prob.cpu(), depth_values.cpu(), base_rgb.cpu())
    kwargs = dict(support=None if support is None else support.cpu(), return_unordered=return_unordered)
    result = functional_call(head, state, args, kwargs, strict=True)
    return {key: value.to(height.device) for key, value in result.items()}
