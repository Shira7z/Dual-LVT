from typing import Tuple
import random

import numpy as np
from scipy import ndimage
from monai.transforms import (Compose,
                              CenterSpatialCrop,
                              SpatialPad,
                              RandAffined, 
                              EnsureTyped)

class Transform3D:
    def __init__(self, split: str = 'train'):
        
        if split == 'train':
            self.monai_transform = Compose([RandAffined(keys=['image', 'mask'],
                                                        rotate_range=(0.2618, 0.2618, 0.2618),
                                                        translate_range=(10, 10, 10),
                                                        scale_range=None,
                                                        mode=('bilinear', 'nearest'),
                                                        prob=0.3,),
                                            EnsureTyped(keys=['image', 'mask']),])
        else:
            self.monai_transform = Compose([EnsureTyped(keys=['image', 'mask'])])

    def __call__(self, sample):
        sample = self.monai_transform(sample)
        return sample

class Transform2D:
    def __init__(self, 
                 crop_size: int, 
                 split: str='train', 
                 prob_rot_flip: float=0.5, 
                 prob_rotate: float=0.5):
        """
        Args:
            crop_size (int): image size input to DNN
            prob_rot_flip (float)
            prob_rotate (float)
        """
        self.split = split
        self.prob_rot_flip = prob_rot_flip
        self.prob_rotate = prob_rotate

        # resize to target
        self.size_transform = Compose([CenterSpatialCrop(roi_size=(crop_size, crop_size)),
                                       SpatialPad(spatial_size=(crop_size, crop_size))])

    def __call__(self, image, label):
        # (H, W)，-> (1, H, W)
        if image.ndim == 2:
            image = np.expand_dims(image, axis=0)
        if label.ndim == 2:
            label = np.expand_dims(label, axis=0)
        
        image = self.size_transform(image)
        label = self.size_transform(label)
        # (1, H, W) -> (H, W)
        image = np.squeeze(image, axis=0)
        label = np.squeeze(label, axis=0)

        if self.split == 'train':
            if random.random() < self.prob_rot_flip:
                k = np.random.randint(0, 4)
                image = np.rot90(image, k)
                label = np.rot90(label, k)

                axis = np.random.randint(0, 2)
                image = np.flip(image, axis=axis).copy()
                label = np.flip(label, axis=axis).copy()

            elif random.random() < self.prob_rotate:
                angle = np.random.randint(-20, 20)
                image = ndimage.rotate(image, angle, order=0, reshape=False, mode='nearest')
                label = ndimage.rotate(label, angle, order=0, reshape=False, mode='nearest')

        return image, label    