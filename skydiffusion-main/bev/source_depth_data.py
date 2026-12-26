"""Source-only dataset: never opens target images, target depth, or target cameras."""
import numpy as np
from PIL import Image
from .dataset import WHUOMVSDataset, load_frame
from .geometry import resize_intrinsics
from .resolution import NATIVE_HW


def sample_native_depth(depth, valid, output_hw):
    h,w = output_hw
    ih,iw = depth.shape
    yy = np.minimum(((np.arange(h)+.5)*ih/h).astype(np.int64),ih-1)
    xx = np.minimum(((np.arange(w)+.5)*iw/w).astype(np.int64),iw-1)
    value = depth[yy[:,None],xx[None,:]]
    mask = valid[yy[:,None],xx[None,:]] & np.isfinite(value) & (value>0)
    return np.where(mask,value,0).astype(np.float32),mask


class SourceDepthDataset(WHUOMVSDataset):
    def __init__(self, root, manifest, split, image_hw=NATIVE_HW, feature_stride=2,
                 include_supervision=True, *, use_depth_masks=True):
        if (feature_stride not in (1,2,4) or len(image_hw)!=2 or
                min(image_hw)<1 or any(s%feature_stride for s in image_hw)):
            raise ValueError('Invalid image size or feature stride')
        super().__init__(root,manifest,split,include_supervision,image_hw,num_views=3)
        self.output_hw = tuple(s//feature_stride for s in image_hw)
        self.coarse_hw = tuple((s + 1) // 2 for s in self.output_hw)
        self.use_depth_masks = use_depth_masks

    def __getitem__(self,index):
        sample=self.samples[index]
        images, cameras, poses, labels, masks = [],[],[],[],[]
        coarse_labels, coarse_masks = [], []
        for rec in sample['sources'][:3]:
            frame=load_frame(self.root/sample['area'],rec,self.include_supervision,
                             use_depth_mask=self.use_depth_masks)
            old_hw=frame['rgb'].shape[:2]
            image, K = frame['rgb'], frame['K']
            if old_hw != tuple(self.image_hw):
                if tuple(self.image_hw) == NATIVE_HW:
                    raise ValueError(f"Native WHU frame {rec['name']} has shape {old_hw}, expected {NATIVE_HW}")
                image = Image.fromarray(image).resize(self.image_hw[::-1], Image.Resampling.BILINEAR)
                K = resize_intrinsics(K, old_hw, self.image_hw)
            images.append(np.asarray(image).transpose(2,0,1).astype(np.float32)/255)
            cameras.append(K.astype(np.float32))
            poses.append(frame['c2w'].astype(np.float32))
            if self.include_supervision:
                depth,valid=sample_native_depth(frame['depth'],frame['depth_valid'],self.output_hw)
                labels.append(depth);masks.append(valid)
                # Sampling a second time from the fine grid shifts the chosen
                # centre at even strides. Use the native EXR for both scales.
                coarse, keep = sample_native_depth(frame['depth'], frame['depth_valid'], self.coarse_hw)
                coarse_labels.append(coarse)
                coarse_masks.append(keep)
        result=dict(sample_id=sample['sample_id'],area=sample['area'],inputs=dict(images=np.stack(images),
                    K=np.stack(cameras),c2w=np.stack(poses)))
        if self.include_supervision:
            result['supervision']=dict(source_depth=np.stack(labels),source_depth_valid=np.stack(masks),
                                       coarse_source_depth=np.stack(coarse_labels),
                                       coarse_source_depth_valid=np.stack(coarse_masks))
        return result
