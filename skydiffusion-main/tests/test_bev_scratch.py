"""Check offline initialization and restore without the old model archive."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_v64 as training
import torch
from bev.paths import PROJECT, project_path
from bev.scratch import scratch_config


def legacy_config():
    config = scratch_config()
    config["depth"].pop("fine_depth_bins")
    config["depth"].pop("local_depth_bins")
    config["depth"]["depth_bins"] = 48
    return config


class ScratchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_relative_data_root(self):
        self.assertEqual(project_path("datasets/WHU_OMVS"), PROJECT / "datasets/WHU_OMVS")
        self.assertEqual(project_path(PROJECT), PROJECT)

    @patch("train_v64.initial_model", side_effect=AssertionError("read old weights"))
    def test_dav2_is_built_from_config(self, archived):
        with patch("torch.load", side_effect=AssertionError("loaded a checkpoint")):
            net = training.JointFront(config=scratch_config())
        self.assertEqual(net.core.guided.depth.extractor.out_channels, 384)
        self.assertEqual(net.local.bias.item(), .5)
        self.assertTrue(net.core.guided.depth.extractor.backbone.embeddings.cls_token.requires_grad)
        archived.assert_not_called()

    @patch("train_v64.initial_model", side_effect=AssertionError("read old weights"))
    def test_feedback_restores_from_own_checkpoint(self, archived):
        config = scratch_config()
        net = training.JointFront(0., 2, config)
        net.core.guided.depth.enable_bev_feedback(net.core.guided.sweep.config)
        with torch.no_grad():
            net.core.guided.depth.bev_feedback.conv.weight.fill_(.125)
            net.output.bias.fill_(.3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "front.pt"
            training.save_atomic(path, dict(kind="whu_v64_cost_surface", scratch_config=config,
                                          cost_strength=0., splat_power=2, bev_feedback=True,
                                          model=net.state_dict()))
            restored = training.load_for_inference(path, "cpu")
        self.assertTrue(restored.guided.depth.feedback_enabled)
        voxel = restored.guided.voxel_gaussian
        self.assertEqual(voxel.prediction_head, "split")
        self.assertEqual(sum(p.numel() for p in voxel.gaussian_head.parameters()), 35851)
        self.assertEqual(sum(p.numel() for p in voxel.parameters()), 60100)
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), 2795769)
        self.assertEqual(restored.guided.depth.depth_values.numel(), 128)
        self.assertEqual(restored.guided.depth.candidates.indices.shape, (128, 64))
        torch.testing.assert_close(voxel.gaussian_head.state_dict(),
                                   net.core.guided.voxel_gaussian.gaussian_head.state_dict())
        for key, value in voxel.voxel_refiner.state_dict().items():
            torch.testing.assert_close(value, net.core.guided.voxel_gaussian.voxel_refiner.state_dict()[key])
        self.assertEqual(len(restored.guided.depth.view_features.transformer.layers), 6)
        torch.testing.assert_close(restored.guided.depth.view_features.gains,
                                   net.core.guided.depth.view_features.gains)
        self.assertAlmostEqual(restored.output_policy["blend"]["intercept"], .3)
        torch.testing.assert_close(restored.guided.depth.bev_feedback.conv.weight,
                                   net.core.guided.depth.bev_feedback.conv.weight)
        archived.assert_not_called()

    def test_dual_scale_checkpoint_without_prediction_head_loads_original_mlp(self):
        config = legacy_config()
        config["gaussian"].pop("prediction_head")
        net = training.JointFront(0., 1, config)
        net.core.guided.depth.enable_bev_feedback(net.core.guided.sweep.config)
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), 2761641)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "front.pt"
            training.save_atomic(path, dict(kind="whu_v64_cost_surface", scratch_config=config,
                                            cost_strength=0., splat_power=1, bev_feedback=True,
                                            model=net.state_dict()))
            restored = training.load_for_inference(path, "cpu")
        voxel = restored.guided.voxel_gaussian
        self.assertEqual(voxel.prediction_head, "legacy")
        self.assertEqual(sum(p.numel() for p in voxel.parameters()), 26692)
        self.assertEqual(voxel.gaussian_head[-1].weight.shape, (11, 32))
        self.assertIsNone(restored.guided.depth.candidates)
        self.assertEqual(restored.guided.depth.depth_values.numel(), 48)

    def test_previous_transformer_checkpoint_keeps_single_scale_gaussians(self):
        config = legacy_config()
        config["gaussian"].pop("prediction_head")
        config["gaussian"].pop("refinement_channels")
        net = training.JointFront(0., 1, config)
        net.core.guided.depth.enable_bev_feedback(net.core.guided.sweep.config)
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), 2738889)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "front.pt"
            training.save_atomic(path, dict(kind="whu_v64_cost_surface", scratch_config=config,
                                          cost_strength=0., splat_power=1, bev_feedback=True,
                                          model=net.state_dict()))
            restored = training.load_for_inference(path, "cpu")
        self.assertIsNone(restored.guided.voxel_gaussian.voxel_refiner)
        self.assertIsNotNone(restored.guided.depth.view_features)

    def test_pre_transformer_feedback_checkpoint_preserves_old_model(self):
        config = legacy_config()
        config["gaussian"].pop("prediction_head")
        config["depth"].pop("feedback_features")
        config["gaussian"].pop("refinement_channels")
        net = training.JointFront(0., 1, config)
        net.core.guided.depth.enable_bev_feedback(net.core.guided.sweep.config)
        self.assertEqual(sum(p.numel() for p in net.parameters() if p.requires_grad), 50969)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "front.pt"
            training.save_atomic(path, dict(kind="whu_v64_cost_surface", scratch_config=config,
                                          cost_strength=0., splat_power=1, bev_feedback=True,
                                          model=net.state_dict()))
            restored = training.load_for_inference(path, "cpu")
        self.assertIsNone(restored.guided.depth.view_features)
        self.assertTrue(restored.guided.depth.feedback_enabled)


if __name__ == "__main__":
    unittest.main()
