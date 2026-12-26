"""Load the trained depth residual on top of the matching frozen guided expert."""
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .depth_feature_residual import DAV2Features, ResidualDepthHead
from .paths import DAV2_DIR

RESIDUAL_PIXELS = 48 * 96


class RefinedSourceDepth(nn.Module):
    def __init__(self, original, head, extractor):
        super().__init__()
        self.original = original
        self.head = head
        self.extractor = extractor

    @property
    def depth_values(self):
        return self.original.depth_values

    def forward(self, inputs, *, return_fine_features=False, return_coarse=False):
        base = self.original(inputs, return_matching=True, return_fine_features=return_fine_features,
                             return_coarse=return_coarse)
        h, w = base['log_probabilities'].shape[-2:]
        if self.extractor is not None and h * w > RESIDUAL_PIXELS:
            # Geometry has already matched the full set of views. The residual head
            # has per-view GroupNorm; only expand one 384-channel patch map at a time.
            patches = self.extractor(inputs['images'], None).flatten(0, 1)
            batch, views = inputs['images'].shape[:2]
            keys = ('log_probabilities', 'coarse_log_prior', 'matching_cost')
            fields = [base[key].flatten(0, 1) for key in keys]
            axis = base['depth_values']

            def refine(patch, *parts):
                mono = F.interpolate(patch, size=(h, w), mode='bilinear', align_corners=False)
                one = {k: v[:, None] for k, v in zip(keys, parts)}
                one['depth_values'] = axis
                return self.head(one, mono[:, None])

            rows = []
            for i in range(batch * views):
                args = [x[i:i+1] for x in (patches, *fields)]
                if torch.is_grad_enabled():
                    rows.append(checkpoint(refine, *args, use_reentrant=False, preserve_rng_state=False))
                else:
                    rows.append(refine(*args))
            result = {k: torch.cat([row[k] for row in rows], 0).view(batch, views, *rows[0][k].shape[2:])
                      for k in rows[0]}
        else:
            mono = None if self.extractor is None else self.extractor(inputs['images'], (h, w))
            result = self.head(base, mono)
        if return_fine_features:
            result['fine_features'] = base['fine_features']
        if return_coarse:
            result['coarse'] = base['coarse']
        return result


def install_depth_feature_residual(guided, checkpoint, base_path, model_dir=None):
    state = torch.load(checkpoint, map_location='cpu')
    if state.get('kind') != 'depth_feature_residual_v1' or state.get('mode') not in ('matching', 'dav2'):
        raise ValueError('Expected a trained depth feature residual checkpoint')
    if sha256(base_path.read_bytes()).hexdigest() != state['base_sha256']:
        raise ValueError('Frozen blend checkpoint differs from the one used to train the residual')
    if state['depth_bins'] != guided.depth.depth_values.numel():
        raise ValueError('Residual depth bins do not match the frozen guided model')
    use_mono = state['mode'] == 'dav2'
    extractor = None
    info = dict(mode=state['mode'], checkpoint=str(checkpoint.resolve()), base_sha256=state['base_sha256'])
    if use_mono:
        # Historical checkpoints may record the producer's Windows drive.
        directory = Path(model_dir) if model_dir is not None else DAV2_DIR
        if model_dir is None and not directory.is_dir() and state.get('model_dir'):
            directory = Path(state['model_dir'])
        if sha256((directory / 'model.safetensors').read_bytes()).hexdigest() != state['dav2_sha256']:
            raise ValueError('Local DAV2 weights differ from those used to train the residual')
        extractor = DAV2Features(directory)
        info.update(model_dir=str(directory.resolve()), dav2_sha256=state['dav2_sha256'])
    head = ResidualDepthHead(state['depth_bins'], state['mono_channels'], use_mono)
    head.load_state_dict(state['model'])
    device = guided.depth.depth_values.device
    guided.depth = RefinedSourceDepth(guided.depth, head, extractor).to(device).requires_grad_(False).eval()
    return info
