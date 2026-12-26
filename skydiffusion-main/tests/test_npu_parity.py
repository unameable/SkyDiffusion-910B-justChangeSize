"""Run the Ascend tensor algorithms on CPU against the ordinary PyTorch path."""
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev import guided_voxel_gaussian as renderer, runtime
from bev.height_consistency import DepthGuidedHeight
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from test_bev_multiview import plane_inputs, small_model


@contextmanager
def ascend_math_on_cpu():
    # Only the dispatch predicate is simulated. Keep both forward and backward
    # inside the guard, including checkpoint replay, to catch a CPU bridge.
    sample = F.grid_sample

    def sample_2d(tensor, *args, **kwargs):
        if tensor.ndim == 5:
            raise AssertionError("5D sampling bypassed Ascend interpolation")
        return sample(tensor, *args, **kwargs)

    with ExitStack() as stack:
        selected = stack.enter_context(patch.object(runtime, "use_npu_ops", return_value=True))
        stack.enter_context(patch.object(F, "grid_sample", sample_2d))
        for op in ("Tensor.cpu", "Tensor.double", "linalg.solve", "linalg.inv", "searchsorted", "bincount"):
            stack.enter_context(patch("torch." + op, side_effect=AssertionError("Unexpected torch." + op)))
        yield
        selected.assert_called()


class NpuParityTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(910)
        self.head = renderer.GuidedVoxelGaussian(refinement_channels=[128, 64])
        # Move past zero initialization so the loss reaches every upstream layer.
        with torch.no_grad():
            self.head.gaussian_head[-1].weight.normal_(std=.02)
            self.head.view_score[-1].weight.normal_(std=.02)

    def compare(self, expected, actual):
        torch.testing.assert_close(actual[0], expected[0], rtol=2e-4, atol=2e-6)
        torch.testing.assert_close(actual[1], expected[1], rtol=2e-4, atol=2e-8)

    def test_feedback_through_render_and_backward(self):
        depth = MultiScaleSourceDepthNet(6., 9., 4, channels=8, feedback_features={})
        guided = DepthGuidedHeight(small_model(), depth).use_cost_surface()
        depth.enable_bev_feedback(guided.sweep.config)
        with torch.no_grad():
            depth.bev_feedback.conv.weight.normal_(std=.03)
        guided.voxel_gaussian = self.head
        inputs = plane_inputs((-.8, .35, 1.2), h=16, w=24)
        inputs["images"].uniform_().requires_grad_()
        inputs["c2w"][0, :, 1, 3] = torch.tensor([.2, -.45, .7])
        parameters = dict(images=inputs["images"], coarse=depth.coarse.prior.weight,
                          fine=depth.refinement[-1].weight, feedback=depth.bev_feedback.conv.weight,
                          encoder=depth.view_features.encoder.stages[0][0].weight,
                          attention=depth.view_features.transformer.layers[0].cross_attention.query.weight,
                          refiner=self.head.voxel_refiner[0].weight, head=self.head.gaussian_head[-1].weight)

        def run():
            prob = guided.source_probabilities(inputs)
            out = guided.corrected(inputs, guided.prepare(inputs, prob), guided.strength,
                                   source_prob=prob, return_unordered=True)
            self.assertGreater(out["voxel_count"].item(), 0)
            self.assertFalse(torch.allclose(out["rgb"], out["unordered_rgb"]))
            loss = out["rgb"].square().mean() + out["gaussian_alpha"].mean()
            gradients = torch.autograd.grad(loss, parameters.values())
            for name, grad in zip(parameters, gradients):
                self.assertGreater(grad.abs().sum().item(), 0., name)
            return dict(out, probabilities=prob), dict(zip(parameters, gradients))

        expected = run()
        with ascend_math_on_cpu():
            actual = run()
        self.compare(expected, actual)

    def test_tiled_gaussians_with_empty_second_scene(self):
        inputs = {key: value.expand(2, *value.shape[1:]).clone() for key, value in plane_inputs().items()}
        inputs["images"].uniform_().requires_grad_()
        height = (2.1 + .2 * torch.rand(2, 8, 12)).requires_grad_()
        prob = torch.rand(2, 3, 4, 4, 6).softmax(2).requires_grad_()
        background = torch.rand(2, 3, 8, 12, requires_grad=True)
        support = torch.ones_like(height)
        support[1].zero_()
        parameters = dict(height=height, prob=prob, images=inputs["images"], background=background)
        parameters.update(self.head.named_parameters())

        def run():
            out = self.head(inputs, height, prob, torch.arange(6., 10.), background, support,
                            return_unordered=True)
            self.assertEqual(out["voxel_count"][1].item(), 0)
            torch.testing.assert_close(out["rgb"][1], background[1])
            loss = sum(out[key].square().mean() for key in ("rgb", "unordered_rgb", "alpha"))
            gradients = torch.autograd.grad(loss, parameters.values())
            return out, dict(zip(parameters, gradients))

        expected = run()
        with ascend_math_on_cpu(), patch.multiple(renderer, _MAX_DEPTH_VALUES=900, _MAX_SPLATS=17):
            actual = run()
        self.compare(expected, actual)


if __name__ == "__main__":
    unittest.main()
