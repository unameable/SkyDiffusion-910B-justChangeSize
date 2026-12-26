"""Small, synthetic checks of the depth grid and real geometric query counts."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.depth_candidates import FineDepthCandidates
from bev.scratch import scratch_config
from bev.source_depth import reference_cost, source_depth_loss
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from test_bev_multiview import plane_inputs, small_model


class DepthCandidateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(128)

    def test_every_peak_has_distinct_global_and_local_samples(self):
        plan = FineDepthCandidates(128, 64, 32)
        peak = torch.arange(128).reshape(2, 8, 8)
        queries = plan(torch.arange(128), peak).movedim(1, -1).reshape(128, 64)
        self.assertTrue((queries.diff(dim=1) > 0).all())
        anchors = set(torch.linspace(0, 127, 32).round().int().tolist())
        for z, ray in enumerate(queries.tolist()):
            self.assertTrue(anchors.issubset(ray))
            local = set(ray) - anchors
            omitted = set(range(128)) - set(ray)
            self.assertEqual(len(local), 32)
            self.assertLessEqual(max(abs(i-z) for i in local), min(abs(i-z) for i in omitted))
        self.assertFalse(plan.state_dict())

    def test_restore_linear_evidence_and_discrete_support(self):
        plan = FineDepthCandidates(16, 8, 4)
        peak = torch.tensor([[[0, 7, 15]], [[1, 9, 11]]])
        queries = plan(torch.arange(16.), peak)
        costs = queries[:, None].repeat(1, 2, 1, 1, 1).requires_grad_()
        counts = (queries[:, None] % 2) * 2
        full, support, consistency = plan.restore((costs, counts, 2 * queries - 5), peak)
        axis = torch.arange(16.).view(1, 16, 1, 1)
        torch.testing.assert_close(full, axis[:, None].expand_as(full))
        torch.testing.assert_close(consistency, (2 * axis - 5).expand_as(consistency))
        self.assertTrue(((support == 0) | (support == 2)).all())
        torch.testing.assert_close(support.gather(2, queries[:, None].long()), counts)
        full.sum().backward()
        self.assertTrue((costs.grad > 0).all())

    def test_joint_matching_samples_128_then_64_and_keeps_the_full_prior(self):
        options = scratch_config()["depth"]
        options.update(depth_min=6., depth_max=9.)
        model = MultiScaleSourceDepthNet(**options)
        model.enable_bev_feedback(small_model().config)
        inputs = plane_inputs(h=16, w=24)
        inputs["images"].uniform_()
        with patch("bev.source_depth.reference_cost", wraps=reference_cost) as coarse, \
                patch("bev.source_depth_multiscale.reference_cost", wraps=reference_cost) as fine:
            out = model(inputs, return_matching=True)
        self.assertEqual([tuple(c.args[3].shape) for c in coarse.call_args_list], [(128,)] * 3)
        self.assertEqual([tuple(c.args[3].shape) for c in fine.call_args_list], [(1, 64, 8, 12)] * 3)
        for key in ("log_probabilities", "coarse_log_prior", "matching_cost"):
            self.assertEqual(out[key].shape, (1, 3, 128, 8, 12))
        prob = out["log_probabilities"].exp()
        torch.testing.assert_close(prob.sum(2), torch.ones_like(out["depth"]))
        labels = dict(source_depth=torch.full_like(out["depth"], 8.),
                      source_depth_valid=torch.ones_like(out["depth"], dtype=torch.bool))
        loss, _ = source_depth_loss(out, labels, model.depth_values)
        loss.backward()
        for p in (model.coarse.prior.weight, model.refinement[-1].weight,
                  model.bev_feedback.conv.weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0.)

        with torch.no_grad():
            inputs["c2w"][0, :, 0, 3] = torch.tensor([0., 100., 200.])
            outside = model(inputs, return_matching=True)
            self.assertFalse(outside["has_overlap"].any())
            self.assertFalse(outside["matching_cost"].any())
            self.assertTrue(torch.isfinite(outside["log_probabilities"]).all())

    def test_invalid_plans(self):
        for fine, local in ((9, 3), (4, 3), (4, -1), (4.5, 1), (None, 1)):
            with self.subTest(fine=fine, local=local), self.assertRaises(ValueError):
                MultiScaleSourceDepthNet(depth_bins=8, fine_depth_bins=fine, local_depth_bins=local)


if __name__ == "__main__":
    unittest.main()
