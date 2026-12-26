"""Build both V6.4 variants without reading any saved weights or fitted policies."""
import json

from .baseline import SingleViewBEV
from .depth_feature_inference import RefinedSourceDepth
from .depth_feature_residual import DAV2Features, ResidualDepthHead
from .guided_voxel_gaussian import GuidedVoxelGaussian
from .height_consistency import DepthGuidedHeight
from .local_reliability import SIGNAL_NAMES
from .multiview import MultiViewHeightWarp
from .output_blend import FEATURE_NAMES
from .output_blend_model import OutputBlendModel
from .paths import PROJECT
from .source_depth_multiscale import MultiScaleSourceDepthNet


def scratch_config():
    return json.loads((PROJECT / "configs/v64_scratch.json").read_bytes())


def _affine(n, bias):
    return dict(center=[0.] * n, scale=[1.] * n, coef=[0.] * n, intercept=bias)


def build_scratch(config, cost_strength=None, power=2):
    single = SingleViewBEV(**config["single"])
    depth = MultiScaleSourceDepthNet(**config["depth"])
    guided = DepthGuidedHeight(MultiViewHeightWarp(**config["sweep"]), depth)
    if cost_strength is None:
        extractor = DAV2Features(PROJECT / "configs/dav2-small", random_init=True)
        residual = ResidualDepthHead(depth.depth_values.numel(), extractor.out_channels, True)
        guided.depth = RefinedSourceDepth(depth, residual, extractor)
    else:
        guided.use_cost_surface(cost_strength, power)

    # Both trainable gates start at 50%. No normalization statistics from old runs.
    tile = config["tile_size"]
    local = dict(tile_size=tile, signals=list(SIGNAL_NAMES),
                 blend=_affine(len(SIGNAL_NAMES), .5), advantage=_affine(len(SIGNAL_NAMES), 0.))
    output = dict(tile_size=tile, features=list(FEATURE_NAMES), blend=_affine(len(FEATURE_NAMES), .5))
    model = OutputBlendModel(single, guided, local, output, support_weighted=True)
    return model.with_guided_voxel_gaussian(GuidedVoxelGaussian(**config["gaussian"]))
