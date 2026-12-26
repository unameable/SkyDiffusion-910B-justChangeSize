"""Cost-volume striping must agree with dense matching, including at seams."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from test_bev_multiview import plane_inputs, small_model


class NativeMatchingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def compare(self, feedback, bins=4, **options):
        model = MultiScaleSourceDepthNet(6., 9., bins, channels=4, **options)
        if feedback:
            model.enable_bev_feedback(small_model().config)
            with torch.no_grad():
                model.bev_feedback.conv.weight.normal_(0, .02)
        x = plane_inputs(h=36, w=20)
        # Displace one neighbour vertically so rays can cross stripe boundaries.
        x["c2w"][0, 2, 1, 3] += 2.75
        x = {k: torch.cat((value, value), 0) for k, value in x.items()}
        x["images"] = torch.rand_like(x["images"]).requires_grad_()
        goal = torch.randn(2, 3, bins, 18, 10)

        def gradients():
            result = model(x, return_matching=True)
            loss = (goal * result["log_probabilities"]).mean()
            return result, torch.autograd.grad(loss, (x["images"], *model.parameters()))

        dense, expected = gradients()
        # Both grids require multiple strips, including short final strips.
        with patch("bev.source_depth.MATCH_PIXELS", 61):
            split, actual = gradients()
            with torch.no_grad():
                inference = model(x, return_matching=True)
        for key, value in dense.items():
            torch.testing.assert_close(split[key], value)
            torch.testing.assert_close(inference[key], value)
        for before, after in zip(expected, actual):
            torch.testing.assert_close(before, after, atol=2e-6, rtol=1e-4)

    def test_standard(self):
        self.compare(False)

    def test_feedback(self):
        self.compare(True)

    def test_hybrid_feedback(self):
        self.compare(True, bins=16, fine_depth_bins=8, local_depth_bins=4)


if __name__ == "__main__":
    unittest.main()
