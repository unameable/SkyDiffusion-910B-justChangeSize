"""Analytic cost consistency, calibrated projection and compact-path tests."""
import math
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.cost_surface import CostSurface
from bev.guided_voxel_gaussian import GuidedVoxelGaussian
from bev.height_consistency import DepthGuidedHeight
from bev.local_reliability import extract_signals
from bev.source_depth import reference_cost
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from test_bev_multiview import plane_inputs, small_model


class CostSurfaceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(21)
        torch.set_num_threads(1)
        self.depths = torch.arange(6., 10.)
        self.splat = CostSurface(small_model().config)

    def test_neighbour_camera_z_interpolation_support_and_neutral_prior(self):
        x = plane_inputs((0., 0.))
        x['c2w'][0, 1, 2, 3] += .5
        args = (x['images'], x['K'], x['c2w'], self.depths, 0)
        original, support = reference_cost(*args)
        prob = torch.full((1, 2, 4, 2, 3), .25)
        cost, count, uniform = reference_cost(*args, consistency_volume=prob)
        torch.testing.assert_close(cost, original)
        torch.testing.assert_close(support, count)
        torch.testing.assert_close(uniform, torch.zeros_like(uniform))
        prob[:, 1].zero_()
        prob[:, 1, 1] = 1.
        cue = reference_cost(*args, consistency_volume=prob)[2]
        # Neighbour Z = 6.5, 7.5, 8.5, 9.5. Last query is outside the PDF.
        expected = torch.tensor([math.log(1.5), math.log(1.5), -math.log(2.), 0.])
        torch.testing.assert_close(cue[0, :, 3, 4], expected)
        x['c2w'][0, 1, 0, 3] = 100.
        self.assertEqual(reference_cost(*args, consistency_volume=prob)[2].count_nonzero(), 0)

    def test_scalar_evidence_changes_two_view_cost_ranking(self):
        x = plane_inputs((0., 0.))
        net = MultiScaleSourceDepthNet(6., 9., 4, channels=4)
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
        coarse = net._coarse_result(x)
        coarse['log_probabilities'] = coarse['log_probabilities'].detach().clone()
        coarse['log_probabilities'][:, 1] = -100.
        coarse['log_probabilities'][:, 1, 2] = 0.
        with patch.object(net, '_coarse_result', return_value=coarse):
            off = net(x)
            net.consistency_strength = 1.
            on = net(x)
            coarse['has_overlap'][:, 1] = False
            missing = net(x)
        torch.testing.assert_close(off['log_probabilities'], missing['log_probabilities'])
        self.assertTrue((on['map_depth'][:, 0] == 8).all())
        self.assertTrue((on['concentration'][:, 0] > off['concentration'][:, 0]).all())

    def test_tilted_target_preserves_world_plane_and_empty_batch_is_masked(self):
        x = plane_inputs()
        x = {k: v.expand(2, *v.shape[1:]).clone() for k, v in x.items()}
        a, b = math.cos(.15), math.sin(.15)
        x['target_c2w'][0, :3, :3] = torch.tensor([[a, 0., b], [0., -1., 0.], [b, 0., -a]])
        x['target_c2w'][1, 2, 3] = -10.
        prob = torch.zeros(2, 3, 4, 4, 6)
        prob[:, :, 1] = 1.  # Z_s=7, Z_world=3, fallback plane Z=2.
        result = self.splat(x, prob, self.depths)
        self.assertTrue(result.supported[0].any())
        self.assertFalse(result.supported[1].any())
        self.assertTrue((result.height[result.supported] == 3.).all())
        self.assertTrue((result.height[~result.supported] == 2.).all())
        torch.testing.assert_close(result.margin, result.supported.float())

    def test_probability_weighted_projection_and_view_symmetry(self):
        x = plane_inputs((0., 0., 0.))
        prob = torch.zeros(1, 3, 4, 4, 6)
        prob[:, :, 1], prob[:, :, 2] = .25, .75
        low = self.splat(x, prob, self.depths)
        torch.testing.assert_close(low.height, torch.full_like(low.height, 2.1))
        linear = CostSurface(small_model().config, power=1)(x, prob, self.depths)
        torch.testing.assert_close(linear.height, torch.full_like(low.height, 2.25))
        torch.testing.assert_close(low.margin, torch.full_like(low.height, .5))
        x = plane_inputs()
        p = torch.rand_like(prob).softmax(2)
        shuffled = {k: v.flip(1) if k in ('K', 'c2w', 'images') else v for k, v in x.items()}
        torch.testing.assert_close(self.splat(x, p, self.depths).height,
                                   self.splat(shuffled, p.flip(1), self.depths).height)

    def test_no_height_sweep_or_phantom_gaussians_and_gradients(self):
        x = plane_inputs()
        g = DepthGuidedHeight(small_model(), MultiScaleSourceDepthNet(6., 9., 4, channels=4))
        g.use_cost_surface()
        g.voxel_gaussian = GuidedVoxelGaussian()
        self.assertFalse(any(k.startswith('sweep.') for k in g.state_dict()))
        with patch('bev.height_consistency.candidate_statistics', side_effect=AssertionError):
            rendered, signals = extract_signals(x, g, return_surface=True)
            self.assertTrue(torch.isfinite(signals).all())
            self.assertGreater(rendered['voxel_count'].item(), 0)
            (rendered['height'].mean() + rendered['rgb'].mean()).backward()
            for param in (g.depth.coarse.prior.weight, g.depth.refinement[-1].weight,
                          g.voxel_gaussian.gaussian_head[-1].weight):
                self.assertTrue(torch.isfinite(param.grad).all())
                self.assertGreater(param.grad.abs().sum().item(), 0)
            g.sweep.config.update(z_min=4.5, z_max=5.)
            empty, signals = extract_signals(x, g, return_surface=True)
            self.assertEqual(empty['voxel_count'].item(), 0)
            self.assertEqual(signals.count_nonzero().item(), 0)
            self.assertTrue(torch.isfinite(empty['rgb']).all())


if __name__ == '__main__':
    unittest.main()
