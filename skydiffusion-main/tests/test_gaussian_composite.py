"""Smoke checks for visibility sorting and the float32 segmented scan."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev import runtime
from bev.gaussian_composite import composite_weights, visibility_order


class CompositeTests(unittest.TestCase):
    def test_depth_ties_and_large_pixel_ranks(self):
        z = torch.full((150000,), 9.)
        z[1] = 8.
        splat = torch.tensor([0, 0, 1, 2, 2, 149999])
        pixel = torch.tensor([294911, 294910, 294911, 294910, 294911, 294911])
        with patch.object(runtime, 'use_npu_ops', lambda _: True):
            order = visibility_order(pixel, splat, z)
        torch.testing.assert_close(order, torch.tensor([1, 3, 2, 0, 4, 5]))

    def test_scan_and_backward_across_block_boundaries(self):
        torch.manual_seed(910)
        for lengths in ([], [1], [31, 1, 32, 33, 9], [2, 65537, 3, 2049, 1]):
            with self.subTest(lengths=lengths):
                pixel = torch.arange(len(lengths)).repeat_interleave(torch.tensor(lengths, dtype=torch.long))
                a = torch.rand(len(pixel)) * .01
                if len(lengths) > 1:
                    a[pixel == 1] = .999
                    a[pixel == 2] = .0001
                a.requires_grad_()
                grad = torch.randn_like(a)
                reference = composite_weights(pixel, a, len(lengths) + 1)
                expected = torch.autograd.grad(reference, a, grad)[0]
                with patch.object(runtime, 'use_npu_ops', lambda _: True):
                    weights = composite_weights(pixel, a, len(lengths) + 1)
                    actual = torch.autograd.grad(weights, a, grad)[0]
                torch.testing.assert_close(weights, reference, atol=2e-7, rtol=2e-5)
                torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()
