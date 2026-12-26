"""Native camera convention, pixel identity, correction grids and legacy compatibility."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import retrain_heads as heads
from bev.cost_surface import CostSurface
from bev.depth_feature_inference import RefinedSourceDepth
from bev.depth_feature_residual import ResidualDepthHead
from bev.height_consistency import candidate_depth_evidence
from bev.multiview import candidate_statistics
from bev.source_depth_multiscale import MultiScaleSourceDepthNet
from bev.dataset import load_frame
from bev.paths import WHU_ROOT, train_manifest
from bev.resolution import LEGACY_HW, NATIVE_HW, checkpoint_hw
from bev.training_data import JointTrainingDataset
from test_bev_multiview import plane_inputs, small_model


class ResolutionTests(unittest.TestCase):
    def test_native_pixels_and_cameras(self):
        ds = JointTrainingDataset(WHU_ROOT / "train/train", train_manifest("small"), "train")
        rec = ds.samples[0]
        with patch("PIL.Image.Image.resize", side_effect=AssertionError("unexpected resampling")):
            sample = ds[0]
        x, y = sample["inputs"], sample["supervision"]
        self.assertEqual(tuple(x["target_hw"]), NATIVE_HW)
        for i, r in enumerate([*rec["sources"], rec["target"]]):
            frame = load_frame(ds.root / rec["area"], r, use_depth_mask=True)
            rgb, K = (x["images"][i], x["K"][i]) if i < 3 else (y["rgb"], x["target_K"])
            np.testing.assert_array_equal(np.rint(rgb.transpose(1, 2, 0)*255), frame["rgb"])
            np.testing.assert_array_equal(K, frame["K"].astype(np.float32))
        np.testing.assert_array_equal(y["target_depth"], frame["depth"])
        legacy = JointTrainingDataset(ds.root, train_manifest("small"), "train", image_hw=LEGACY_HW)
        self.assertEqual(legacy[0]["inputs"]["images"].shape, (3, 3, *LEGACY_HW))

    def test_checkpoint_size_and_prediction_without_target(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "front.pt"
            torch.save(dict(model={"v": torch.ones(2)}), path)
            self.assertEqual(checkpoint_hw(path), LEGACY_HW)
            torch.save(dict(image_hw=NATIVE_HW), path)
            self.assertEqual(checkpoint_hw(path), NATIVE_HW)
        with patch("PIL.Image.Image.resize", side_effect=AssertionError("unexpected resampling")), \
                patch("bev.dataset.load_frame", wraps=load_frame) as read:
            inputs = heads.frozen_bev.load_inputs(image_hw=NATIVE_HW)
        self.assertEqual(read.call_count, 3)
        self.assertTrue(all(not call.args[2] for call in read.call_args_list))
        heads.frozen_bev._validate(inputs, NATIVE_HW)
        with self.assertRaises(ValueError):
            heads.frozen_bev._validate(inputs, LEGACY_HW)

    def test_correction_grids_and_last_pixel(self):
        for h, w in (LEGACY_HW, NATIVE_HW):
            d = dict(images=np.zeros((3, 3, h, w), np.float32), target_hw=np.array([h,w]),
                     inside=np.ones((h//2, w//2), bool), weights=np.array([.9]),
                     pixel=np.array([h*w-1]), splat=np.array([3]))
            ids, pix, weights = heads.rays.representatives(d)
            self.assertEqual(len(weights), h*w//4)
            self.assertEqual((ids[-1], pix[-1], weights[-1]), (3, h*w-1, .9))
            uv = np.array([[w-1,h-1], [w, h-1]])
            np.testing.assert_array_equal(heads.rays.source_pixels(uv, (h,w)), [h*w-1, -1])

    def test_linked_membership_matches_dense_graph(self):
        d = dict(pixel=np.array([0,0,1,1,2]), splat=np.array([0,1,1,2,3]),
                 z=np.array([1.,1.01,1.02,1.5]))
        extra = (d['pixel'], d['splat'], d['z'])
        ids = np.array([0,2,3])
        for ratio in (1.05,.95):
            dense = heads.risk_data.linked(d, extra, ids, ratio)
            lazy = heads.risk_data.linked(d, extra, ids, ratio, ray_queries=True)
            rows = np.array([[1],[2]])
            cols = np.array([[0,2,1],[3,1,0]])
            np.testing.assert_array_equal(lazy[rows,cols], dense[rows,cols])

    def test_blocked_depth_projection_and_derivative(self):
        torch.manual_seed(5)
        model = CostSurface(small_model().config)
        probs = torch.rand(1,3,4,4,6).softmax(2).requires_grad_()
        def result():
            out = model(plane_inputs(), probs, torch.arange(6.,10.))
            grad, = torch.autograd.grad((out.height + out.margin).sum(), probs)
            return out.height, out.margin, grad
        ref = result()
        with patch.object(model, "max_points", 80):
            torch.testing.assert_close(result(), ref, atol=2e-5, rtol=1e-5)

    def test_height_planes_reassemble_before_selection(self):
        inputs = plane_inputs()
        values = small_model().height_values
        prob = torch.rand(1, 3, 4, 4, 6).softmax(2).requires_grad_()
        def results():
            stats = candidate_statistics(inputs, values)
            heights = values[None,:,None,None].expand_as(stats['count'])
            evidence, valid = candidate_depth_evidence(inputs, heights, prob, torch.arange(6.,10.))
            grad, = torch.autograd.grad(evidence.mean(), prob)
            return stats, evidence, valid, grad
        dense = results()
        with patch("bev.multiview.PROJECTION_POINTS", 145), \
                patch("bev.height_consistency.PROJECTION_POINTS", 145):
            torch.testing.assert_close(results(), dense)

    def test_per_view_residual_projection(self):
        class Patches(torch.nn.Module):
            def forward(self, images, hw):
                patches = images[:, :, :1, ::4, ::4].repeat(1, 1, 8, 1, 1)
                if hw is None:
                    return patches
                resized = torch.nn.functional.interpolate(patches.flatten(0, 1), hw, mode='bilinear',
                                                          align_corners=False)
                return resized.reshape(*images.shape[:2], 8, *hw)

        x = plane_inputs()
        x['images'].requires_grad_()
        head = ResidualDepthHead(4, 8, True)
        torch.nn.init.normal_(head.refine[-1].weight, std=.02)
        model = RefinedSourceDepth(MultiScaleSourceDepthNet(6., 9., 4, channels=4), head, Patches())
        def evaluate():
            out = model(x, return_fine_features=True)
            self.assertEqual(out['fine_features'].shape, (1, 3, 4, 4, 6))
            grads = torch.autograd.grad(out['depth'].mean(), (x['images'], *head.parameters()))
            return out, grads
        dense = evaluate()
        with patch("bev.depth_feature_inference.RESIDUAL_PIXELS", 10):
            torch.testing.assert_close(evaluate(), dense, rtol=1e-4, atol=2e-6)
