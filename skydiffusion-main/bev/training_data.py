"""Stream WHU RGB, camera data and labels. Worker processes never create device tensors."""
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from .dataset import load_frame
from .source_depth_data import SourceDepthDataset


class JointTrainingDataset(SourceDepthDataset):
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        rec = self.samples[index]
        target = load_frame(self.root / rec["area"], rec["target"], True, self.image_hw,
                            use_depth_mask=self.use_depth_masks)
        sample["inputs"].update(target_hw=np.array(self.image_hw, dtype=np.int64),
                                target_K=target["K"].astype(np.float32),
                                target_c2w=target["c2w"].astype(np.float32))
        sample["supervision"].update(target_depth=target["depth"], valid=target["depth_valid"],
                                     rgb=target["rgb"].transpose(2, 0, 1).astype(np.float32) / 255.)
        return sample


class EpochSampler(Sampler):
    """Reproduce the old seed + epoch permutation, including after a restart."""
    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = 1

    def __len__(self):
        return self.size

    def __iter__(self):
        order = list(range(self.size))
        random.Random(self.seed + self.epoch).shuffle(order)
        return iter(order)


def _init_worker(worker_id):
    import cv2
    cv2.setNumThreads(1)


def make_loader(dataset, args):
    count = min(len(dataset), 2 * args.batch_size) if args.smoke else len(dataset)
    options = {}
    if args.num_workers:
        # Do not fork after the accelerator runtime has been initialized.
        options.update(multiprocessing_context="spawn", worker_init_fn=_init_worker,
                       prefetch_factor=args.prefetch_factor, persistent_workers=not args.smoke)
    return DataLoader(dataset, batch_size=args.batch_size,
                      sampler=EpochSampler(count, args.seed), drop_last=False,
                      pin_memory=getattr(args, "device", None) == "cuda",
                      num_workers=args.num_workers, generator=torch.Generator().manual_seed(args.seed),
                      **options)
