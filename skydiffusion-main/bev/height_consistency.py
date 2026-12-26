"""Build a Gaussian anchor surface from source posteriors or a legacy height sweep."""
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .cost_surface import CostSurface, ProjectedSurface
from .depth_feature_inference import RefinedSourceDepth
from .depth_fusion import SourceDepthFusion
from .multiview import PROJECTION_POINTS, candidate_statistics, multiview_render, project_heights
from .source_depth import depth_consistency
from .source_depth_multiscale import MultiScaleSourceDepthNet


def candidate_depth_evidence(inputs, heights, probabilities, depths):
    b, v = probabilities.shape[:2]
    planes = max(1, PROJECTION_POINTS // (b * v * heights.shape[-2] * heights.shape[-1]))
    if heights.shape[1] > planes:
        portions = []
        for hh in heights.split(planes, dim=1):
            if torch.is_grad_enabled():
                result = checkpoint(candidate_depth_evidence, inputs, hh, probabilities, depths,
                                    use_reentrant=False, preserve_rng_state=False)
            else:
                result = candidate_depth_evidence(inputs, hh, probabilities, depths)
            portions.append(result)
        return tuple(torch.cat(group, 1) for group in zip(*portions))
    grid, valid, z = project_heights(inputs, heights)
    b, views, n, h, w = z.shape
    evidence, available = depth_consistency(probabilities.flatten(0, 1), depths,
                                            grid.reshape(b * views, n, h, w, 2),
                                            z.flatten(0, 1), valid.flatten(0, 1))
    return evidence.reshape_as(z).mean(1), available.reshape_as(z).any(1)


class DepthGuidedHeight(SourceDepthFusion):
    strength = 1.

    def __init__(self, sweep, depth):
        super().__init__(sweep, depth)
        self.voxel_gaussian = None

    @property
    def cost_surface_enabled(self):
        return isinstance(self.sweep, CostSurface)

    def use_cost_surface(self, strength=1., power=2):
        """Replace the DAV2 residual and RGB height sweep with direct projection."""
        if not math.isfinite(strength) or strength < 0:
            raise ValueError('Expected finite, nonnegative cost consistency strength')
        depth = self.depth.original if isinstance(self.depth, RefinedSourceDepth) else self.depth
        if not isinstance(depth, MultiScaleSourceDepthNet):
            raise ValueError('Cost projection requires multiscale source matching')
        self.sweep = CostSurface(self.sweep.config, power).train(self.training)
        self.depth = depth
        self.depth.consistency_strength = float(strength)
        return self

    def source_result(self, inputs, *, return_coarse=False):
        keys = ('images', 'K', 'c2w')
        if getattr(self.depth, 'feedback_enabled', False):
            keys += ('target_K', 'target_c2w', 'target_hw')
        source_inputs = {k: inputs[k] for k in keys}
        options = {}
        if getattr(self.voxel_gaussian, 'prediction_head', None) == 'split':
            options['return_fine_features'] = True
        if return_coarse:
            options['return_coarse'] = True
        return self.depth(source_inputs, **options)

    def source_for_render(self, inputs):
        """Get the posterior and optional fine descriptors from one matching pass."""
        source = self.source_result(inputs)
        return source['log_probabilities'].exp(), source.get('fine_features')

    def source_probabilities(self, inputs):
        return self.source_result(inputs)['log_probabilities'].exp()

    def prepare(self, inputs, source_probabilities=None):
        sweep = self.sweep
        if source_probabilities is None:
            source_probabilities = self.source_probabilities(inputs)
        if self.cost_surface_enabled:
            return sweep(inputs, source_probabilities, self.depth.depth_values)
        stats = candidate_statistics(inputs, sweep.height_values, sweep.config['match_stride'])
        heights = sweep.height_values[None, :, None, None].expand_as(stats['count'])
        evidence, available = candidate_depth_evidence(inputs, heights, source_probabilities,
                                                       self.depth.depth_values)
        if stats['count'].numel() > PROJECTION_POINTS and torch.is_grad_enabled():
            original = checkpoint(sweep.select, stats, use_reentrant=False, preserve_rng_state=False)[0]
            logits = checkpoint(sweep.select, stats, return_logits=True, single_supported=available,
                                use_reentrant=False, preserve_rng_state=False)[3]
        else:
            original = sweep.select(stats)[0]
            logits = sweep.select(stats, return_logits=True, single_supported=available)[3]
        return original, logits, evidence, stats['count'].any(1)

    def render(self, inputs, low, supported=None):
        size = tuple(inputs['target_hw'][0].tolist())
        def upsample(x):
            return F.interpolate(x[:, None], size, mode='bilinear', align_corners=False)[:, 0]

        if supported is None:
            height = upsample(low)
        else:
            # The fallback plane supplies background colour only. Exclude
            # unsupported cells from interpolation and Gaussian placement.
            weight = upsample(supported.to(low))
            height = upsample(low * supported) / weight.clamp_min(1e-8)
            height = torch.where(weight > 0, height, self.sweep.config['plane_z'])
        surface = dict(**multiview_render(inputs, height), height=height)
        if supported is not None:
            surface['in_bounds'] = surface['in_bounds'] & (weight > 0)
            surface['support_count'] = surface['support_count'] * surface['in_bounds']
        return surface

    def corrected(self, inputs, prepared, strength, *, source_prob=None, fine_features=None,
                  return_unordered=False):
        if isinstance(prepared, ProjectedSurface):
            surface = self.render(inputs, prepared.height, prepared.supported)
        else:
            original, logits, evidence, supported = prepared
            probs = (logits + strength * evidence).softmax(dim=1)
            low = (probs * self.sweep.height_values[None, :, None, None]).sum(1)
            surface = self.render(inputs, torch.where(supported, low, original))
        if self.voxel_gaussian is not None:
            if source_prob is None:
                source_prob, fine_features = self.source_for_render(inputs)
            splat = self.voxel_gaussian(
                inputs, surface['height'], source_prob, self.depth.depth_values,
                surface['rgb'], support=surface['in_bounds'], return_unordered=return_unordered,
                fine_features=fine_features)
            surface.update(guided_base=surface['rgb'], rgb=splat['rgb'], gaussian_alpha=splat['alpha'],
                           voxel_count=splat['voxel_count'])
            if return_unordered:
                surface['unordered_rgb'] = splat['unordered_rgb']
        return surface

    def forward(self, inputs):
        source_prob, fine_features = self.source_for_render(inputs)
        return self.corrected(inputs, self.prepare(inputs, source_prob), self.strength,
                              source_prob=source_prob, fine_features=fine_features)
