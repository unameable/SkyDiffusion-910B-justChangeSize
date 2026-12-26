"""Projection of per-pixel camera-Z hypotheses, including row stripes."""
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.matching_occlusion import CoarseVisibilityGate, prepare_visibility_volume
from bev.source_depth import reference_cost
from test_bev_multiview import plane_inputs


class CandidateGeometryTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        data = plane_inputs()
        self.args = tuple(torch.cat((data[k], data[k])) for k in ("images", "K", "c2w"))
        self.axis = torch.arange(6., 10.)
        self.grid = self.axis[None, :, None, None].expand(2, -1, 8, 12)
        self.rows = slice(3, 6)

    def test_repeated_depths_match_shared_axis_for_full_and_striped_grids(self):
        expected = reference_cost(*self.args, self.axis, 1)
        full = reference_cost(*self.args, self.grid, 1)
        for actual, target in zip(full, expected):
            torch.testing.assert_close(actual, target)
        for queries in (self.axis, self.grid, self.grid[:, :, self.rows]):
            stripe = reference_cost(*self.args, queries, 1, rows=self.rows)
            for actual, target in zip(stripe, expected):
                torch.testing.assert_close(actual, target[..., self.rows, :])

    def test_changed_pixel_has_analytic_cost_and_local_gradient(self):
        args = tuple(x[:, 1:] for x in self.args)  # cameras at x = 0 and x = 1
        queries = self.grid.clone()
        queries[1, 2, 4, 5] = 7.5
        queries.requires_grad_()
        # For this plane a unit translation shifts x by 8 / z pixels.
        # The red channel is affine in world X with slope 1 / 32.
        z = 7.5
        residual = (1 - 8 / z) / 32
        for grid in (queries, queries[:, :, self.rows]):
            cost, _ = reference_cost(*args, grid, 0, rows=self.rows)
            red = cost[:, 0, 2, 1, 5]
            torch.testing.assert_close(red, torch.tensor([0., residual**2]), atol=1e-9, rtol=1e-4)
            grad, = torch.autograd.grad(red.sum(), queries)
            expected = torch.zeros_like(queries)
            expected[1, 2, 4, 5] = 2 * residual * 8 / (z**2 * 32)
            torch.testing.assert_close(grad, expected, atol=1e-9, rtol=1e-4)

    def test_neighbour_volumes_use_their_own_axis(self):
        prob = torch.zeros(2, 3, 4, 4, 6)
        prob[:, 0, 0] = 1.
        prob[:, 1:, 2] = 1.
        options = dict(visibility_gate=CoarseVisibilityGate(),
                       visibility_volume=prepare_visibility_volume(prob),
                       consistency_volume=prob, rows=self.rows)
        expected = reference_cost(*self.args, self.axis, 1, **options)
        queries = self.grid[:, 1:3, self.rows]
        actual = reference_cost(*self.args, queries, 1, volume_depths=self.axis, **options)
        for value, target in zip(actual, expected):
            torch.testing.assert_close(value, target[..., 1:3, :, :])
        for key in ("consistency_volume", "visibility_volume"):
            with self.assertRaisesRegex(ValueError, "volume_depths"):
                reference_cost(*self.args, queries, 1, rows=self.rows, **{key: options[key]})


if __name__ == "__main__":
    unittest.main()
