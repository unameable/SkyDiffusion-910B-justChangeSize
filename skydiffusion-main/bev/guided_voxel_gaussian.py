"""Voxel-aligned Gaussian rendering on the predicted Guided target surface.

VolSplat (Wang et al., Fig. 2, sections III-B/C) motivates pooling evidence in
occupied world voxels before predicting Gaussians. Here the anchors are target
height intersections. Their appearance comes from the calibrated source views.
Six-neighbour features and occupied 2x2x2 parent cells supply sparse context.
The projected covariance and depth-ordered compositing follow Kerbl et al.,
3D Gaussian Splatting, Eqs. (5) and (3), with a finite pixel footprint.
"""
from functools import partial
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
try:
    from torch.func import functional_call
except ImportError:  # PyTorch 1.12/1.13 CUDA environments
    from torch.nn.utils.stateless import functional_call

from . import runtime
from .baseline import pixel_rays
from .gaussian_composite import composite_weights, visibility_order
from .multiview import project_heights
from .voxel_index import index_voxels


# Bound the depth-sampling scratch space to ~16 MiB per float32 array.
_MAX_DEPTH_VALUES = 4 * 1024 * 1024
_MAX_SPLATS = 16384
_FINE_CHANNELS = 8
_EVIDENCE_CHANNELS = 16  # RGB, RGB variance, appearance, agreement, view fraction


class SplitGaussianHead(nn.Module):
    """One shared projection followed by three independent attribute predictors."""

    def __init__(self, in_channels):
        super().__init__()
        self.shared = nn.Sequential(nn.Linear(in_channels, 128), nn.SiLU())

        def branch(outputs):
            out = nn.Linear(64, outputs)
            # Begin with the measured RGB and the renderer's default ellipsoid.
            nn.init.zeros_(out.weight)
            nn.init.zeros_(out.bias)
            return nn.Sequential(nn.Linear(128, 64), nn.SiLU(), out)

        self.geometry = branch(7)
        self.opacity = branch(1)
        self.color = branch(3)

    def forward(self, features):
        hidden = self.shared(features)
        # Preserve the renderer and scene exporter layout: xyz, scales, yaw, alpha, RGB.
        return torch.cat((self.geometry(hidden), self.opacity(hidden), self.color(hidden)), dim=-1)


class GuidedVoxelGaussian(nn.Module):
    """Decode one 3D Gaussian per occupied voxel using only inference inputs."""

    def __init__(self, voxel_size=1.0, hidden_channels=32, radius=3, refinement_channels=None,
                 prediction_head='legacy'):
        super().__init__()
        if (not math.isfinite(voxel_size) or voxel_size <= 0 or
                not isinstance(radius, int) or radius < 1 or hidden_channels < 1):
            raise ValueError('Expected positive voxel size, footprint radius and hidden width')
        self.voxel_size = voxel_size
        self.radius = radius
        self.config = dict(voxel_size=voxel_size, hidden_channels=hidden_channels, radius=radius)
        self.encoder = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(8, 8, 3, padding=1))
        # Learn a shared score per view on top of the source depth agreement.
        self.view_score = nn.Sequential(nn.Conv2d(12, 8, 1), nn.SiLU(), nn.Conv2d(8, 1, 1))
        # RGB, RGB variance, source features, agreement, view fraction, voxel count.
        self.voxel_encoder = nn.Sequential(nn.Linear(_EVIDENCE_CHANNELS + 1, hidden_channels), nn.SiLU())
        self.prediction_head = prediction_head
        if prediction_head == 'split':
            self.config['prediction_head'] = prediction_head
            # Two voxel descriptors, fine appearance, depth confidence and error,
            # then three local coordinates and three coordinate variances.
            self.gaussian_head = SplitGaussianHead(2 * hidden_channels + _FINE_CHANNELS + 2 + 6)
        elif prediction_head == 'legacy':
            self.gaussian_head = nn.Sequential(nn.Linear(2 * hidden_channels, hidden_channels),
                                               nn.SiLU(), nn.Linear(hidden_channels, 11))
            nn.init.zeros_(self.gaussian_head[-1].weight)
            nn.init.zeros_(self.gaussian_head[-1].bias)
        else:
            raise ValueError(f'Unknown Gaussian prediction head: {prediction_head!r}')
        # Old model configs omit this field. Keep their exact parameter layout.
        self.voxel_refiner = None
        if refinement_channels is not None:
            if (not isinstance(refinement_channels, (list, tuple)) or len(refinement_channels) != 2
                    or any(type(c) is not int or c < 1 for c in refinement_channels)):
                raise ValueError('Expected two positive voxel refinement widths')
            self.config['refinement_channels'] = list(refinement_channels)
            first, second = refinement_channels
            # Isolate initialization so enabling refinement does not change the
            # seeded weights of the Transformer constructed after this head.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.randint(2**31 - 1, ()).item())
                self.voxel_refiner = nn.Sequential(
                    nn.Linear(3 * hidden_channels, first), nn.SiLU(),
                    nn.Linear(first, second), nn.SiLU(),
                    nn.Linear(second, hidden_channels))
            nn.init.zeros_(self.voxel_refiner[-1].bias)
        nn.init.zeros_(self.view_score[-1].weight)
        nn.init.zeros_(self.view_score[-1].bias)
        axis = torch.arange(-radius, radius + 1)
        dy, dx = torch.meshgrid(axis, axis, indexing='ij')
        self.register_buffer('pixel_offsets', torch.stack((dx.flatten(), dy.flatten()), dim=-1),
                             persistent=False)

    def _gather_views(self, inputs, height, source_prob, depth_values, fine_features=None):
        if self.prediction_head == 'split':
            expected = (*source_prob.shape[:2], _FINE_CHANNELS, *source_prob.shape[-2:])
            if fine_features is None or fine_features.shape != expected:
                raise ValueError(f'Split Gaussian head requires fine_features with shape {expected}')
            fine_features = fine_features.flatten(0, 1)
        else:
            fine_features = None
        grid, valid, source_z = project_heights(inputs, height[:, None])
        valid, source_z = valid[:, :, 0], source_z[:, :, 0]
        batch, views, h, w = valid.shape
        rows = max(1, _MAX_DEPTH_VALUES // (batch * views * w * depth_values.numel()))
        # Encode whole images once. Only pointwise target-space computations are
        # tiled, so sampling coordinates and convolutional neighbourhoods are intact.
        rgb = inputs['images'].flatten(0, 1)
        encoded = torch.cat((rgb, self.encoder(rgb)), dim=1)
        if rows >= h:
            pooled = self._pool_rows(encoded, source_prob, depth_values, grid, valid, source_z,
                                     self.view_score, fine_features)
        else:
            pool = self._pool_rows
            score = self.view_score
            if torch.is_grad_enabled():
                # Retain the same weights when checkpoint replay is used with
                # a temporary parameter mapping (torch.func.functional_call).
                score = partial(functional_call, score, dict(score.named_parameters()))
                pool = partial(checkpoint, pool, use_reentrant=False, preserve_rng_state=False)
            pooled = torch.cat([
                pool(encoded, source_prob, depth_values, grid[:, i:i+rows],
                     valid[:, :, i:i+rows], source_z[:, :, i:i+rows], score, fine_features)
                for i in range(0, h, rows)
            ], dim=2)
        return pooled, valid.any(1)

    @staticmethod
    def _pool_rows(encoded, source_prob, depth_values, grid, valid, source_z, view_score, fine_features):
        batch, views, *hw = valid.shape

        def sample(tensor):
            values = F.grid_sample(tensor, grid, padding_mode='border', align_corners=False)
            return values.reshape(batch, views, -1, *hw)

        appearance = sample(encoded)
        probabilities = sample(source_prob.flatten(0, 1))
        # Source distributions use camera Z, while height uses world Z.
        sigma = 2 * (depth_values[1] - depth_values[0])
        distance = (source_z[:, :, None] - depth_values.view(1, 1, -1, 1, 1)) / sigma
        agreement = (probabilities * (-0.5 * distance.square()).exp()).sum(2)
        agreement = torch.where(valid, agreement, torch.zeros_like(agreement))
        features = torch.cat((appearance, agreement[:, :, None]), dim=2)
        score = view_score(features.flatten(0, 1)).reshape(batch, views, *hw)
        weights = (0.05 + 0.95 * agreement) * score.clamp(-6, 6).exp() * valid
        weights = weights / weights.sum(1, keepdim=True).clamp_min(1e-8)
        pooled = (weights[:, :, None] * appearance).sum(1)
        rgb = pooled[:, :3]
        variance = (weights[:, :, None] * (appearance[:, :, :3] - rgb[:, None]).square()).sum(1)
        features = torch.cat((rgb, variance, pooled[:, 3:],
                              (weights * agreement).sum(1, keepdim=True),
                              valid.float().mean(1, keepdim=True)), dim=1)
        if fine_features is not None:
            # All views use the same camera projections and valid-view weights as RGB.
            # Compare depths in source camera Z and normalize by the search range.
            fine = (weights[:, :, None] * sample(fine_features)).sum(1)
            confidence = probabilities.amax(2)
            expected_z = (probabilities * depth_values.view(1, 1, -1, 1, 1)).sum(2)
            residual = (expected_z - source_z) / (depth_values[-1] - depth_values[0])
            residual = torch.where(valid, residual, 0.)
            features = torch.cat((features, fine, (weights * confidence).sum(1, keepdim=True),
                                  (weights * residual).sum(1, keepdim=True)), dim=1)
        return features

    @staticmethod
    def _parent_context(code, group, count):
        """Pool occupied fine voxels equally, then broadcast to their children."""
        pooled = code.new_zeros(count.numel(), code.shape[1]).index_add_(0, group, code)
        return (pooled / count[:, None].to(code))[group]

    @staticmethod
    def _voxel_mlp(module, *inputs):
        # Bound hidden activations in both the refiner and the attribute branches.
        if inputs[0].shape[0] <= _MAX_SPLATS:
            return module(torch.cat(inputs, dim=1))
        if torch.is_grad_enabled():
            module = partial(functional_call, module, dict(module.named_parameters()))

        def block(*part):
            return module(torch.cat(part, dim=1))

        if torch.is_grad_enabled():
            block = partial(checkpoint, block, use_reentrant=False, preserve_rng_state=False)
        chunks = (x.split(_MAX_SPLATS) for x in inputs)
        return torch.cat([block(*part) for part in zip(*chunks)], dim=0)

    def _packed_index(self, xyz):
        # Quantize around a fixed world origin. Pack occupied coordinates into
        # scalar keys, leaving an empty cell around the bounds for neighbours.
        coords = (xyz / self.voxel_size).floor().long()
        origin = coords.amin(0) - 1
        coords = coords - origin
        extent = coords.amax(0) + 2
        strides = torch.stack((extent[1] * extent[2], extent[2], extent.new_ones(())))
        keys, inverse, counts = torch.unique((coords * strides).sum(1), sorted=True,
                                             return_inverse=True, return_counts=True)
        adjacent = keys[:, None] + torch.cat((strides, -strides))[None]
        indices = torch.searchsorted(keys, adjacent).clamp_max(keys.numel() - 1)
        present = keys[indices] == adjacent
        group = count = None
        if self.voxel_refiner is not None:
            # Restore world-grid parity before floor division, even for negative
            # coordinates. Cropping a scene must not change parent boundaries.
            local = (keys[:, None] // strides) % extent
            parent = (local + origin.remainder(2)) // 2
            _, group, count = torch.unique((parent * strides).sum(1), sorted=True,
                                           return_inverse=True, return_counts=True)
        return inverse, counts, indices, present, group, count

    def _predict(self, xyz, features):
        if runtime.use_npu_ops(xyz):
            index = index_voxels(xyz, self.voxel_size, self.voxel_refiner is not None)
        else:
            index = self._packed_index(xyz)
        inverse, counts, indices, present, group, count = index
        fields = [xyz, features]
        if self.prediction_head == 'split':
            # Local coordinates in voxel units avoid subtracting two large
            # world-space second moments, including for negative world cells.
            scaled = xyz / self.voxel_size
            local = scaled - scaled.floor() - .5
            fields.extend((local, local.square()))
        values = torch.cat(fields, dim=1)
        summed = values.new_zeros(counts.numel(), values.shape[1]).index_add(0, inverse, values)
        means = summed / counts[:, None]
        centers, evidence = means[:, :3], means[:, 3:3 + _EVIDENCE_CHANNELS]
        code = self.voxel_encoder(torch.cat((evidence, counts[:, None].to(xyz).log()), dim=1))
        context = (code[indices] * present[:, :, None]).sum(1) / present.sum(1)[:, None].clamp_min(1)
        if self.voxel_refiner is not None:
            parent = self._parent_context(code, group, count)
            code = code + self._voxel_mlp(self.voxel_refiner, code, context, parent)
        if self.prediction_head == 'split':
            appearance_depth, offset, second = means[:, 3 + _EVIDENCE_CHANNELS:].split(
                (_FINE_CHANNELS + 2, 3, 3), dim=1)
            variance = (second - offset.square()).clamp_min(0.)
            params = self._voxel_mlp(self.gaussian_head, code, context, appearance_depth, offset, variance)
        else:
            params = self.gaussian_head(torch.cat((code, context), dim=1))
        centers = centers + (0.5 * self.voxel_size) * params[:, :3].tanh()
        rgb = (evidence[:, :3] + 0.25 * params[:, 8:11].tanh()).clamp(0, 1)
        return centers, params, rgb

    @staticmethod
    def _footprints(uv, z, cov, offsets, h, w):
        """Enumerate a bounded number of kernels before global visibility sorting."""
        xx, xy, yy = cov[:, 0, 0], cov[:, 0, 1], cov[:, 1, 1]
        determinant = (xx * yy - xy.square()).clamp_min(1e-12)
        pixels = uv.round().long()[:, None] + offsets[None]
        px, py = pixels.unbind(-1)
        dx, dy = (pixels - uv[:, None]).unbind(-1)
        d2 = (yy[:, None] * dx.square() + xx[:, None] * dy.square()
              - 2 * xy[:, None] * dx * dy) / determinant[:, None]
        eligible = ((z[:, None] > 1e-6) & (px >= 0) & (px < w) & (py >= 0) & (py < h) & (d2 <= 9))
        splat, offset = eligible.nonzero(as_tuple=True)
        pixel = py[splat, offset] * w + px[splat, offset]
        return pixel, splat, d2[splat, offset]

    def _rasterize(self, centers, params, rgb, rotation, origin, K, background, return_unordered):
        h, w = background.shape[-2:]
        world_to_cam = runtime.inverse3x3(rotation)
        camera = (centers - origin) @ world_to_cam.T
        q = camera @ K.T
        z = camera[:, 2]
        uv = q[:, :2] / q[:, 2:].clamp_min(1e-6)
        # Pixel footprint sets a minimum world size for under-sampled surfaces.
        pixel_size = z.clamp_min(1e-6) / (K[0, 0] * K[1, 1]).abs().sqrt().clamp_min(1e-6)
        size = pixel_size.clamp_min(self.voxel_size)
        scales = size[:, None] * params[:, 3:6].tanh().exp() * size.new_tensor([.55, .55, .25])
        angle = math.pi * params[:, 6].tanh()
        cosine, sine = angle.cos(), angle.sin()
        opacity = (params[:, 7] + 1.4).sigmoid()
        # Rotate the two horizontal ellipsoid axes about world Z. Apply the
        # perspective Jacobian to all three scaled axes, yielding 2D covariance.
        projection = K @ world_to_cam
        jacobian = (projection[None, :2] - uv[:, :, None] * projection[2]) / q[:, 2:, None].clamp_min(1e-6)
        x, y, vertical = jacobian.unbind(-1)
        axes = torch.stack((cosine[:, None] * x + sine[:, None] * y,
                            -sine[:, None] * x + cosine[:, None] * y, vertical), dim=-1)
        factors = axes * scales[:, None]
        cov = factors @ factors.transpose(1, 2)
        cov = cov + 0.04 * torch.eye(2, dtype=cov.dtype, device=cov.device)
        # Limit the three-sigma extent to the actually enumerated pixel window.
        widest = torch.maximum(cov[:, 0, 0], cov[:, 1, 1]).clamp_min(1e-8)
        cov = cov * (((self.radius + .5) / 3) ** 2 / widest).clamp_max(1)[:, None, None]
        if len(z) <= _MAX_SPLATS:
            pixel, splat, d2 = self._footprints(uv, z, cov, self.pixel_offsets, h, w)
        else:
            footprints = self._footprints
            if torch.is_grad_enabled():
                footprints = partial(checkpoint, footprints, use_reentrant=False, preserve_rng_state=False)
            parts = []
            for i in range(0, len(z), _MAX_SPLATS):
                block = slice(i, i + _MAX_SPLATS)
                p, s, distance = footprints(uv[block], z[block], cov[block], self.pixel_offsets, h, w)
                parts.append((p, s + i, distance))
            pixel, splat, d2 = (torch.cat(values) for values in zip(*parts))
            del parts
        # Sort first by destination pixel, then by increasing target-camera Z.
        order = visibility_order(pixel, splat, z)
        pixel, splat = pixel[order], splat[order]
        alpha = opacity[splat] * (-.5 * d2[order]).exp()
        # In bfloat16 the upper bound .999 rounds to 1, making log1p(-alpha)
        # singular. Keep the clamp and transmittance in float32 in that case.
        if alpha.dtype == torch.bfloat16:
            alpha = alpha.float()
        alpha = alpha.clamp(0, .999)
        weights = composite_weights(pixel, alpha, h * w)
        if rgb.dtype != weights.dtype:
            rgb = rgb.to(weights.dtype)
        color = rgb.new_zeros(h * w, 3).index_add(0, pixel, weights[:, None] * rgb[splat])
        coverage = weights.new_zeros(h * w).index_add(0, pixel, weights).clamp(0, 1).view(1, h, w)
        residual = (1 - coverage) * background
        result = color.T.reshape(3, h, w) + residual
        unordered = None
        if return_unordered:
            # Same primitives, projected kernels, opacity and coverage. This
            # control removes only the preferential weight of nearer splats.
            mass = alpha.new_zeros(h * w).index_add(0, pixel, alpha)
            color = rgb.new_zeros(h * w, 3).index_add(0, pixel, alpha[:, None] * rgb[splat])
            mixture = color / mass[:, None].clamp_min(1e-12)
            unordered = coverage * mixture.T.reshape(3, h, w) + residual
        return result, coverage, unordered

    def forward(self, inputs, height, source_prob, depth_values, base_rgb, support=None,
                *, return_unordered=False, fine_features=None):
        """Return RGB [B,3,H,W], accumulated alpha [B,1,H,W], and voxel count [B].

        height is world Z [B,H,W]; source_prob is normalized on its camera-Z
        axis [B,V,D,Hs,Ws]. The split head consumes fine_features [B,V,8,Hs,Ws]
        from the same matching pass. Support may mask out target anchors.
        Uncovered rays use base_rgb; partially covered rays retain its residual
        transmittance. No target RGB or labelled depths are consumed.
        """
        batch, h, w = height.shape
        if base_rgb.shape != (batch, 3, h, w) or source_prob.shape[:3] != (
                batch, inputs['images'].shape[1], depth_values.numel()) or depth_values.numel() < 2:
            raise ValueError('Incompatible base RGB or source depth dimensions')
        if support is not None and support.shape not in ((batch, h, w), (batch, 1, h, w)):
            raise ValueError('Support must mask target pixels')
        K, poses = inputs['target_K'], inputs['target_c2w']
        rotation, origin = poses[:, :3, :3], poses[:, :3, 3]
        rays = rotation @ pixel_rays(K, h, w)
        dz = rays[:, 2]
        depth = (height.flatten(1) - origin[:, 2, None]) / torch.where(
            dz.abs() > 1e-7, dz, torch.ones_like(dz))
        xyz = origin[:, None] + rays.transpose(1, 2) * depth[:, :, None]
        features, visible = self._gather_views(inputs, height, source_prob, depth_values, fine_features)
        anchors = visible.flatten(1) & (dz.abs() > 1e-7) & (depth > 0) & torch.isfinite(xyz).all(-1)
        if support is not None:
            anchors = anchors & (support.reshape_as(anchors) > 0)
        features = features.flatten(2).transpose(1, 2)
        images, coverage, counts, mixtures = [], [], [], []
        for i in range(batch):
            points = xyz[i, anchors[i]]
            if points.shape[0]:
                centers, params, rgb = self._predict(points, features[i, anchors[i]])
                result, alpha, mixture = self._rasterize(
                    centers, params, rgb, rotation[i], origin[i], K[i], base_rgb[i], return_unordered)
                counts.append(centers.shape[0])
            else:
                # Retain a zero gradient path when an entire training tile is empty.
                result = base_rgb[i] + sum(p.flatten()[0] * 0 for p in self.parameters())
                alpha = base_rgb.new_zeros(1, h, w)
                mixture = result
                counts.append(0)
            images.append(result)
            coverage.append(alpha)
            if return_unordered:
                mixtures.append(mixture)
        outputs = dict(rgb=torch.stack(images), alpha=torch.stack(coverage),
                       voxel_count=height.new_tensor(counts, dtype=torch.long))
        if return_unordered:
            outputs['unordered_rgb'] = torch.stack(mixtures)
        return outputs
