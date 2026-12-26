"""Two-scale source-camera depth matching on the baseline's output pixel grid."""
import torch
from torch import nn
from torch.nn import functional as F

from .baseline import scaled_intrinsics
from .bev_feedback import BEVFeedback
from .depth_candidates import FineDepthCandidates
from .matching_occlusion import prepare_visibility_volume
from .residual_encoder import MultiViewFeatures
from .source_depth import SourceDepthNet, match_rows, reference_cost


class MultiScaleSourceDepthNet(nn.Module):
    """Refine all coarse depth hypotheses with projected fine-scale evidence.

    Both stages match features from real source cameras. By retaining the full
    categorical distribution, the fine stage can change which surface wins at
    a boundary. The model returns the same tensors as SourceDepthNet.
    """

    def __init__(self, depth_min=180., depth_max=360., depth_bins=48,
                 channels=8, feature_stride=2, cost_temperature=.1, feedback_features=None,
                 fine_depth_bins=None, local_depth_bins=0):
        super().__init__()
        if feature_stride not in (1, 2, 4):
            raise ValueError('Expected feature stride 1, 2 or 4')
        # The coarse branch receives images and intrinsics at its own grid.
        self.coarse = SourceDepthNet(depth_min, depth_max, depth_bins, channels,
                                     feature_stride=1, cost_temperature=cost_temperature)
        self.config = dict(self.coarse.config, feature_stride=feature_stride)
        # Old configurations reproject every depth at both resolutions.
        self.candidates = None
        if fine_depth_bins is not None:
            self.candidates = FineDepthCandidates(depth_bins, fine_depth_bins, local_depth_bins)
            self.config.update(fine_depth_bins=fine_depth_bins, local_depth_bins=local_depth_bins)
        elif local_depth_bins:
            raise ValueError('local_depth_bins requires fine_depth_bins')
        if feedback_features is not None:
            if feature_stride != 2:
                raise ValueError('Feedback feature pyramid requires feature_stride=2')
            self.config['feedback_features'] = dict(feedback_features)
        self.view_features = None
        # Installed separately after loading the unmodified pretrained network.
        self.visibility_gate = None
        self.consistency_strength = 0.
        self.bev_feedback = None
        self.feedback_enabled = False
        # Encode RGB at native input resolution before pooling, so a learned
        # filter can respond to a roof edge before two surfaces are averaged.
        self.detail_encoder = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.GroupNorm(4, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.AvgPool2d(feature_stride, stride=feature_stride),
        )
        self.refinement = nn.Sequential(
            nn.Conv3d(2 * channels + 3, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv3d(channels, 1, 1),
        )

    @property
    def depth_values(self):
        return self.coarse.depth_values

    def enable_bev_feedback(self, config):
        if self.bev_feedback is not None:
            raise ValueError('BEV feedback is already installed')
        self.consistency_strength = 0.
        self.bev_feedback = BEVFeedback(config, self.config['channels'],
                                        self.config['cost_temperature']).to(self.depth_values)
        self.bev_feedback.train(self.training)
        # Older saved configurations omit feedback_features. Their state dicts
        # and optimizer groups must remain loadable without new parameters.
        if 'feedback_features' in self.config:
            self.view_features = MultiViewFeatures(
                self.config['channels'], **self.config['feedback_features']
            ).to(self.depth_values).train(self.training)
        self.feedback_enabled = True

    def _coarse_result(self, inputs):
        images = inputs['images']
        cameras = inputs['K']
        poses = inputs['c2w']
        if images.ndim != 5 or images.shape[1] < 2 or images.shape[2] != 3:
            raise ValueError('Expected B,V,3,H,W with at least two views')
        batch, views, _, height, width = images.shape
        if cameras.shape != (batch, views, 3, 3) or poses.shape != (batch, views, 4, 4):
            raise ValueError('Camera shapes do not match images')
        stride = self.config['feature_stride']
        if min(height, width) < stride or height % stride or width % stride:
            raise ValueError('Image dimensions must be divisible by feature_stride')
        if not torch.isfinite(images).all():
            raise ValueError('Nonfinite input RGB')

        fine_hw = (height // stride, width // stride)
        coarse_hw = tuple((size + 1) // 2 for size in fine_hw)
        flat_images = images.flatten(0, 1)
        # Bilinear resizing and both scaled intrinsics use pixel-centre coordinates.
        coarse_images = F.interpolate(flat_images, coarse_hw, mode='bilinear', align_corners=False)
        coarse_delta, fine_delta = (None, None)
        if self.view_features is not None:
            coarse_delta, fine_delta = self.view_features(images)
        result = self.coarse({
            'images': coarse_images.reshape(batch, views, 3, *coarse_hw),
            'K': scaled_intrinsics(cameras, (height, width), coarse_hw),
            'c2w': poses,
        }, feature_delta=coarse_delta)
        # Reuse one pyramid per batch for both matching grids.
        if fine_delta is not None:
            result['fine_delta'] = fine_delta
        return result

    @staticmethod
    def _supported_coarse_prob(coarse_result, coarse_prob):
        # A ray lacking a single coarse stereo match has only its learned image
        # prior. Preserve that prior in the depth model; abstain in visibility.
        return torch.where(coarse_result['has_overlap'].unsqueeze(2), coarse_prob,
                           torch.full_like(coarse_prob, 1 / coarse_prob.shape[2]))

    def coarse_posteriors(self, inputs):
        """Coarse probabilities for the gate, sharing the inference path with calibration."""
        result = self._coarse_result(inputs)
        return self._supported_coarse_prob(result, result['log_probabilities'].exp())

    def forward(self, inputs, *, return_matching=False, visibility_gate=None,
                return_fine_features=False, return_coarse=False):
        coarse_result = self._coarse_result(inputs)
        images, cameras, poses = inputs['images'], inputs['K'], inputs['c2w']
        batch, views, _, height, width = images.shape
        stride = self.config['feature_stride']
        fine_hw = (height // stride, width // stride)
        flat_images = images.flatten(0, 1)
        coarse_prob = coarse_result['log_probabilities'].exp()
        gate = self.visibility_gate if visibility_gate is None else visibility_gate
        visibility_volume = None
        consistency_volume = None
        if gate is not None or self.consistency_strength or self.feedback_enabled:
            supported = self._supported_coarse_prob(coarse_result, coarse_prob)
            if gate is not None:
                visibility_volume = prepare_visibility_volume(supported)
            if self.consistency_strength:
                consistency_volume = supported
        # Interpolate probabilities, not expected depths or MAP indices: a
        # mixture of foreground/background predictions keeps both peaks.
        depth_bins = self.depth_values.numel()
        prior = F.interpolate(coarse_prob.flatten(0, 1), fine_hw, mode='bilinear',
                              align_corners=False).reshape(batch, views, depth_bins, *fine_hw)
        # A small uniform component lets new evidence overturn a coarse error.
        prior = (0.95 * prior + 0.05 / depth_bins).log()

        features = self.detail_encoder(flat_images).reshape(batch, views, -1, *fine_hw)
        if 'fine_delta' in coarse_result:
            features = features + coarse_result['fine_delta']
        feedback = None
        if self.feedback_enabled:
            feedback = self.bev_feedback(inputs, supported, features, self.depth_values).unbind(1)
        fine_cameras = scaled_intrinsics(cameras, (height, width), fine_hw)
        depth_axis = torch.linspace(-1., 1., depth_bins, device=images.device, dtype=images.dtype)
        depth_axis = depth_axis.view(1, 1, -1, 1, 1).expand(batch, 1, -1, *fine_hw)
        priors = prior.unbind(1)

        def score_rows(features, ref, rows):
            band = rows if rows is not None else slice(None)
            ref_prior = priors[ref][..., band, :]
            queries = self.depth_values
            if self.candidates is not None:
                # Detach only the discrete choice. The full log prior below
                # still propagates gradients through both matching stages.
                peak = ref_prior.detach().argmax(1)
                queries = self.candidates(self.depth_values, peak)
            match = reference_cost(features, fine_cameras, poses, queries, ref,
                                   visibility_gate=gate, visibility_volume=visibility_volume,
                                   consistency_volume=consistency_volume, rows=rows,
                                   volume_depths=self.depth_values)
            if self.candidates is not None:
                match = self.candidates.restore(match, peak)
            cost, count = match[:2]
            context = features[:, ref, :, None, band, :].expand(-1, -1, depth_bins, -1, -1)
            evidence = torch.cat((cost, context, count / (views - 1), depth_axis[..., band, :],
                                  ref_prior.unsqueeze(1)), dim=1)
            if feedback is None:
                correction = self.refinement(evidence).squeeze(1)
            else:
                # Equivalent to appending channels to the first Conv3d, with
                # separate weights for exact loading of old checkpoints.
                hidden = self.refinement[0](evidence) + self.bev_feedback.conv(feedback[ref][..., band, :])
                correction = self.refinement[2](self.refinement[1](hidden)).squeeze(1)
            mean_cost = cost.mean(1) / self.config['cost_temperature']
            # Add evidence to the cost-volume logits so it still discriminates
            # depths with just one neighbour (a normalized weight cancels out).
            if consistency_volume is not None:
                mean_cost = mean_cost - self.consistency_strength * match[2]
            result = (ref_prior + correction - mean_cost, count.squeeze(1))
            return (*result, mean_cost) if return_matching else result

        scores, supports = [], []
        matching_costs = []
        for ref in range(views):
            result = match_rows(features, ref, score_rows, halo=1, depth_bins=depth_bins)
            scores.append(result[0])
            supports.append(result[1])
            if return_matching:
                matching_costs.append(result[2])

        log_prob = torch.stack(scores, 1).log_softmax(2)
        prob = log_prob.exp()
        counts = torch.stack(supports, 1)
        result = {
            'depth': (prob * self.depth_values.view(1, 1, -1, 1, 1)).sum(2),
            'map_depth': self.depth_values[prob.argmax(2)],
            'log_probabilities': log_prob,
            'in_bounds_support': (prob * counts).sum(2),
            'has_overlap': counts.any(2),
            'concentration': prob.max(2).values,
        }
        if return_matching:
            result.update(matching_cost=torch.stack(matching_costs, 1),
                          coarse_log_prior=prior, depth_values=self.depth_values)
        if return_coarse:
            # Supervise the actual coarse prediction before interpolation, the
            # uniform prior mixture, and discrete selection of fine candidates.
            result['coarse'] = {key: coarse_result[key] for key in ('depth', 'log_probabilities')}
        if return_fine_features:
            # Reuse the exact descriptors seen by the fine matcher, including
            # the multiview residual when enabled. Keep the gradient path live.
            result['fine_features'] = features
        return result
