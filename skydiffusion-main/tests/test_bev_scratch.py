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
        self.assertAlmostEqual(restored.output_policy["blend"]["intercept"], .3)
        torch.testing.assert_close(restored.guided.depth.bev_feedback.conv.weight,
                                   net.core.guided.depth.bev_feedback.conv.weight)
        archived.assert_not_called()


if __name__ == "__main__":
    unittest.main()
