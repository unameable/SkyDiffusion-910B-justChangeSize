"""BEV queries in the fine source volume, including two-view correction inputs."""
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.bev_feedback import backward_evidence, splat_evidence
from bev.height_consistency import DepthGuidedHeight
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from test_bev_multiview import plane_inputs, small_model


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        torch.set_num_threads(1)
        self.depths = torch.arange(6., 10.)
        self.heights = torch.tensor([2., 3.]).view(1, 2, 1, 1).expand(1, 2, 4, 6)
        self.selected = torch.ones_like(self.heights, dtype=torch.bool)

    def test_half_bin_and_half_pixel_reach_eight_voxels(self):
        grid = torch.tensor([[[[0., 0.]]]])
        z = torch.full((1, 1, 1, 1, 1), 7.5)
        values = torch.ones(1, 1, 1, 1, 1, 1)
        volume = splat_evidence(values, grid, z, z > 0, self.depths, (2, 2))
        expected = torch.zeros_like(volume)
        expected[:, :, :, 1:3] = 1 / 8
        torch.testing.assert_close(volume, expected)

    def test_query_compares_both_peaks_and_excludes_reference_vote(self):
        x = plane_inputs((0., 0.))
        prob = torch.zeros(1, 2, 4, 2, 3)
        prob[0, 0, 1], prob[0, 1, 2] = 1., 1.
        features = torch.zeros(1, 2, 4, 4, 6)
        features[:, 1] = .2
        prob.requires_grad_()
        features.requires_grad_()
        evidence = backward_evidence(x, prob, features, self.depths, self.heights, self.selected, .1)
        self.assertEqual(evidence.shape, (1, 2, 4, 4, 4, 6))
        # At world Z=2, source Z=8. Camera 1 agrees, camera 0 does not.
        expected = torch.tensor([math.log(2.5), math.exp(-.4), 5 / 6 - .5, 1.])
        torch.testing.assert_close(evidence[0, 0, :, 2, 2, 3], expected)
        torch.testing.assert_close(evidence[0, 1, :, 1, 2, 3], expected)
        self.assertLess(evidence[0, 0, 2, 1, 2, 3].item(), 0.)
        evidence[0, 0, :, 2].sum().backward()
        self.assertEqual(prob.grad[:, 0].count_nonzero().item(), 0)
        self.assertGreater(prob.grad[:, 1].abs().sum().item(), 0.)
        for view in range(2):
            self.assertGreater(features.grad[:, view].abs().sum().item(), 0.)

    def test_absent_peaks_and_missing_neighbours_abstain(self):
        prob = torch.rand(1, 3, 4, 2, 3).softmax(2)
        features = torch.rand(1, 3, 4, 4, 6)
        x = plane_inputs((0., 100., 200.))
        for data, mask in [(x, self.selected), (plane_inputs(), ~self.selected)]:
            evidence = backward_evidence(data, prob, features, self.depths, self.heights, mask, .1)
            self.assertEqual(evidence.count_nonzero().item(), 0)
        self.selected[:, 1] = False
        evidence = backward_evidence(plane_inputs(), prob, features, self.depths,
                                     self.heights, self.selected, .1)
        self.assertGreater(evidence[:, :, 3].sum().item(), 0.)
        self.assertEqual(evidence[:, :, 2].count_nonzero().item(), 0)

    def test_feedback_uses_per_view_camera_z_and_is_permutation_equivariant(self):
        x = plane_inputs()
        x['c2w'][0, 1, 2, 3] += .5
        features = torch.rand(1, 3, 4, 4, 6)
        prob = torch.rand(1, 3, 4, 2, 3).softmax(2)
        args = self.depths, self.heights, self.selected, .1
        a = backward_evidence(x, prob, features, *args)
        shuffled = {k: v.flip(1) if k in ('K', 'c2w', 'images') else v for k, v in x.items()}
        b = backward_evidence(shuffled, prob.flip(1), features.flip(1), *args)
        torch.testing.assert_close(a.flip(1), b)
        self.assertGreater(a[0, 1, 3, 3].sum().item(), 0.)
        self.assertEqual(a[0, 0, 3, 3].count_nonzero().item(), 0)

    def test_zero_start_and_live_feedback_before_activation_no_late_term(self):
        x = plane_inputs()
        depth = MultiScaleSourceDepthNet(6., 9., 4, channels=4)
        g = DepthGuidedHeight(small_model(), depth).use_cost_surface(strength=0.)
        plain = g.source_probabilities(x)
        depth.consistency_strength = 1.
        depth.enable_bev_feedback(g.sweep.config)
        self.assertEqual(depth.consistency_strength, 0.)
        with patch('bev.height_consistency.candidate_statistics', side_effect=AssertionError):
            same = g.source_probabilities(x)
            torch.testing.assert_close(plain, same, rtol=0, atol=0)
            same.square().sum().backward()
            conv = depth.bev_feedback.conv
            self.assertGreater(conv.weight.grad.abs().sum().item(), 0.)
            with torch.no_grad():
                conv.weight.fill_(.01)
                active = g.source_probabilities(dict(x, target_depth=torch.tensor(float('nan'))))
                self.assertGreater((active - plain).abs().max().item(), 1e-6)
                self.assertTrue(torch.isfinite(g(x)['height']).all())
                depth.feedback_enabled = False
                torch.testing.assert_close(plain, g.source_probabilities(x), rtol=0, atol=0)

    def test_chunked_proposals_preserve_full_ray_support_and_peaks(self):
        from bev import bev_proposals

        x = {k: torch.cat((t, t)) for k, t in plane_inputs().items()}
        depths = torch.arange(5., 10.)
        prob = torch.rand(2, 3, 5, 4, 6).softmax(2)
        # Every two-plane chunk is flat in batch 0. Its full PDF has two
        # distinct high regions, including the final one-plane chunk.
        prob[0] = torch.tensor([.30, .30, .02, .02, .36])[:, None, None]
        args = x, prob, depths, (4, 6), 0., 6.
        expected = bev_proposals.propose_heights(*args)
        self.assertTrue(expected[1][0, 1].any())
        with patch.object(bev_proposals, 'PROJECTION_POINTS', 2 * 2 * 4 * 6), \
                patch.object(bev_proposals, 'world_candidates',
                             wraps=bev_proposals.world_candidates) as project:
            actual = bev_proposals.propose_heights(*args)
        self.assertEqual([call.args[2].numel() for call in project.call_args_list], [2, 2, 1] * 3)
        for value, target in zip(actual, expected):
            torch.testing.assert_close(value, target)


if __name__ == '__main__':
    unittest.main()
