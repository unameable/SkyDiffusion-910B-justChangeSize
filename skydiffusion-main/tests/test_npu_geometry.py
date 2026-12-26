"""Exercise Ascend geometry with CPU tensors against PyTorch's reference kernels."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev import runtime


@patch.object(runtime, 'use_npu_ops', lambda tensor: True)
class NpuGeometryTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)

    def compare(self, result, reference, *inputs):
        cotangent = torch.randn_like(reference)
        actual = torch.autograd.grad(result, inputs, cotangent)
        expected = torch.autograd.grad(reference, inputs, cotangent)
        torch.testing.assert_close((result, *actual), (reference, *expected))

    def test_inverse_and_project_rounded_cameras(self):
        # Like the [..., :3, :3] views of the dataset poses, this is non-contiguous.
        poses = torch.eye(4) + .02 * torch.randn(2, 3, 4, 4)
        rot = poses[..., :3, :3].requires_grad_()
        points = torch.randn(2, 3, 3, 17, requires_grad=True)
        self.compare(runtime.inverse3x3(rot), torch.linalg.inv(rot), rot)
        self.compare(runtime.solve(rot, points), torch.linalg.solve(rot, points), rot, points)
        vector = points[..., 0]
        self.compare(runtime.solve(rot, vector), torch.linalg.solve(rot, vector), rot, vector)

    def test_unproject_pixel_centres(self):
        k = torch.tensor([[512., .1, 383.5], [0., 513., 191.5], [0., 0., 1.]],
                         dtype=torch.double).expand(3, -1, -1).requires_grad_()
        pixels = torch.tensor([[0., 383., 767.], [0., 191., 383.], [1., 1., 1.]],
                              dtype=k.dtype).expand(3, -1, -1).requires_grad_()
        self.compare(runtime.solve(k, pixels), torch.linalg.solve(k, pixels), k, pixels)

    def test_chunked_trilinear_samples_and_gradients(self):
        volume = torch.randn(2, 3, 4, 5, 6, dtype=torch.double).transpose(3, 4).requires_grad_()
        grid = torch.randn(2, 3, 2, 5, 3, dtype=volume.dtype).requires_grad_()
        for padding, chunk in (('zeros', 42), ('border', 100)):
            for align in (False, True):
                with self.subTest(padding=padding, align=align), patch.object(runtime, '_VOLUME_CHUNK', chunk):
                    options = dict(padding_mode=padding, align_corners=align)
                    self.compare(runtime.sample_volume(volume, grid, **options),
                                 F.grid_sample(volume, grid, **options), volume, grid)

    def test_boundary_gradients_and_repeated_samples(self):
        volume = torch.randn(1, 1, 2, 1, 4, requires_grad=True)
        # Exact first/last centres, outer faces, out-of-frame and duplicate queries.
        grid = torch.tensor([[-.75, 0, -.5], [.75, 0, .5], [-1., 0, -1.],
                             [1., 0, 1.], [3., -2., 4.], [-.75, 0, -.5]],
                            requires_grad=True).reshape(1, 2, 1, 3, 3)
        for padding in ('zeros', 'border'):
            with self.subTest(padding=padding):
                self.compare(runtime.sample_volume(volume, grid, padding_mode=padding),
                             F.grid_sample(volume, grid, padding_mode=padding, align_corners=False),
                             volume, grid)


if __name__ == '__main__':
    unittest.main()
