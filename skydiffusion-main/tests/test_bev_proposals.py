"""Analytic checks for forward projection of coarse source posteriors."""
import math
import os
from pathlib import Path
import sys
import unittest

os.environ.setdefault('MKL_THREADING_LAYER', 'SEQUENTIAL')
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bev.bev_proposals import propose_heights
from test_bev_multiview import plane_inputs


class ProposalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.depths = torch.arange(6., 10.)
        self.hw = (4, 6)

    def test_48_depths_preserve_two_continuous_world_heights(self):
        inputs = plane_inputs((0., 0.))
        depths = torch.arange(1., 49.) / 8 + 4
        prob = torch.zeros(1, 2, 48, 2, 3)
        prob[:, :, 12], prob[:, :, 44] = .75, .25
        z, valid = propose_heights(inputs, prob.requires_grad_(), depths, self.hw, 0., 6.)
        self.assertEqual(valid.dtype, torch.bool)
        self.assertTrue(valid.all())
        self.assertFalse(z.requires_grad)
        expected = torch.tensor([4.375, .375]).view(1, 2, 1, 1).expand(1, 2, *self.hw)
        torch.testing.assert_close(z, expected)

    def test_suppress_adjacent_shoulder_and_abstain_on_flat_rays(self):
        inputs = plane_inputs((0.,))
        prob = torch.full((1, 1, 4, *self.hw), .25)
        prob[0, 0, :, 1, 2] = torch.tensor([.45, .35, 0., .2])
        z, valid = propose_heights(inputs, prob, self.depths, self.hw, 0., 6.)
        self.assertEqual(valid.sum().item(), 2)
        torch.testing.assert_close(z[0, :, 1, 2], torch.tensor([4., 1.]))

    def test_bilinear_projection_into_scaled_target_with_translation(self):
        inputs = plane_inputs((1.,))
        prob = torch.zeros(1, 1, 4, *self.hw)
        prob[0, 0, 2, 1, 2] = 1.
        z, valid = propose_heights(inputs, prob, self.depths, self.hw, 0., 6.)
        # At camera Z=8 and scaled fx=4 the one-metre baseline shifts x by .5.
        self.assertEqual(valid.sum().item(), 2)
        self.assertTrue(valid[0, 0, 1, 2:4].all())
        torch.testing.assert_close(z[valid], torch.tensor([2., 2.]))

    def test_same_bucket_uses_squared_probability_weighted_moment(self):
        inputs = plane_inputs((0., 0.), h=1, w=1)
        inputs['c2w'][0, 1, 2, 3] += .125
        prob = torch.zeros(1, 2, 4, 1, 1)
        prob[:, 0, 2] = 1.
        prob[:, 1, 2:] = .5  # The Z=1.125 tail falls below z_min.
        z, valid = propose_heights(inputs, prob, self.depths, (1, 1), 1.5, 6., num_peaks=1)
        self.assertTrue(valid.item())
        self.assertAlmostEqual(z.item(), (2. + .25 * 2.125) / 1.25, places=6)

    def test_tilted_camera_keeps_world_z_and_masks_empty_batches(self):
        inputs = {k: v.expand(4, *v.shape[1:]).clone() for k, v in plane_inputs().items()}
        a, b = math.cos(.2), math.sin(.2)
        inputs['target_c2w'][0, :3, :3] = torch.tensor([[a, 0., b], [0., -1., 0.], [b, 0., -a]])
        inputs['target_c2w'][1, 2, 3] = -10.  # behind target
        inputs['target_c2w'][2, 0, 3] = 100.  # outside field of view
        inputs['c2w'][3, :, 2, 3] = 15.      # above world height limit
        prob = torch.zeros(4, 3, 4, *self.hw)
        prob[:, :, 1] = 1.
        z, valid = propose_heights(inputs, prob, self.depths, self.hw, 1., 6.)
        self.assertTrue(valid[0, 0].any())
        self.assertFalse(valid[0, 1].any())
        self.assertFalse(valid[1:].any())
        torch.testing.assert_close(z[valid], torch.full_like(z[valid], 3.))
        torch.testing.assert_close(z[~valid], torch.ones_like(z[~valid]))

    def test_different_source_depths_vote_for_one_world_peak_in_any_order(self):
        inputs = plane_inputs()
        inputs['c2w'][0, :, 2, 3] = torch.tensor([8., 9., 10.])
        prob = torch.zeros(1, 3, 4, *self.hw)
        for i in range(3):
            prob[:, i, i] = 1.
        z, valid = propose_heights(inputs, prob, self.depths, self.hw, 0., 6.)
        self.assertTrue(valid[:, 0].all())
        self.assertFalse(valid[:, 1].any())
        torch.testing.assert_close(z[:, 0], torch.full_like(z[:, 0], 2.))
        flipped = {k: v.flip(1) if k in ('K', 'c2w', 'images') else v for k, v in inputs.items()}
        other, mask = propose_heights(flipped, prob.flip(1), self.depths, self.hw, 0., 6.)
        torch.testing.assert_close(mask, valid)
        torch.testing.assert_close(other, z)


if __name__ == '__main__':
    unittest.main()
