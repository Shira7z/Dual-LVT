import os
from PIL import Image
from typing import Callable

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from monai.transforms import (Compose,
                              CropForegroundd, 
                              CenterSpatialCropd, 
                              EnsureTyped)
from tqdm import tqdm

class Radcure(Dataset):
    def __init__(self, 
                 data_dir: str, 
                 crop_size: int, 
                 transform: Callable=None):
        
        self.data_dir = data_dir
        self.images_dir = os.path.join(data_dir, "images")
        self.masks_dir = os.path.join(data_dir, "masks")
        self.embeddings_dir = os.path.join(data_dir, "embeddings")
        self.patient_ids = [f.split('.')[0] for f in os.listdir(self.images_dir)]
        self.transform = transform
        self.crop_size = crop_size
        
        crop_fn = Compose([CropForegroundd(keys=['image', 'mask'],
                                           source_key='mask',
                                           select_fn=lambda x: x > 0,
                                           k_divisible=32,
                                           margin=(32, crop_size // 2, crop_size // 2)),
                           CenterSpatialCropd(keys=['image', 'mask'],
                                            roi_size=(64, crop_size, crop_size)),
                           EnsureTyped(keys=['image', 'mask']),])
        
        # cache the images into memory
        self.ct_images = []
        for patient_id in tqdm(self.patient_ids, desc="Loading Images", ncols=80):
            with np.load(os.path.join(self.images_dir, f"{patient_id}.npz")) as arc: 
                self.ct_images.append(torch.from_numpy(arc['ct_images'].astype(np.float32)).unsqueeze(0))
            
        self.masks = []
        for patient_id in tqdm(self.patient_ids, desc="Loading Masks", ncols=80):
            with np.load(os.path.join(self.masks_dir, f"{patient_id}.npz")) as arc:
                self.masks.append(torch.from_numpy(arc['masks'].astype(np.float32)).unsqueeze(0))
            
        self.embeddings = []
        for patient_id in tqdm(self.patient_ids, desc="Loading Embeddings", ncols=80):
            with np.load(os.path.join(self.embeddings_dir, f"{patient_id}.npz")) as arc:
                self.embeddings.append(torch.from_numpy(arc['embeddings'].astype(np.float32)))
        
        for i in range(len(self.ct_images)):
            image = self.ct_images[i]
            cropped_input = crop_fn({"image": image, "mask": self.masks[i]})
            image = cropped_input["image"]
            
            self.ct_images[i] = image
            self.masks[i] = cropped_input["mask"]

    def __len__(self):
        return len(self.patient_ids)

    def __getitem__(self, idx):
        
        image = self.ct_images[idx]
        masks = self.masks[idx]
        embeddings = self.embeddings[idx]

        sample = {"image": image, "mask": masks}
        if self.transform:
            sample = self.transform(sample)

        return {'image': sample['image'],
                'label': sample['mask'].squeeze(0),
                'embedding': embeddings}
        
class QaTaCOV19(Dataset):
    def __init__(self, 
                 data_dir: str, 
                 split: str='train', 
                 transform: Callable=None):
        
        self.image_dir = os.path.join(data_dir, 'images', split)
        self.mask_dir = os.path.join(data_dir, 'masks', split)
        self.embed_dir = os.path.join(data_dir, 'embeddings', split)
        self.image_filenames = sorted(os.listdir(self.image_dir))
        self.transform = transform
        
    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        image_name = self.image_filenames[idx]
        mask_name = 'mask_' + image_name 
        base_name = os.path.splitext(mask_name)[0]  #remove '.png'
        image_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        # load image and mask
        image = np.array(Image.open(image_path).convert('L'))  
        mask = np.array(Image.open(mask_path).convert('L'))    

        if self.transform:
            image, mask = self.transform(image, mask)
        
        # load image and mask
        image_tensor = transforms.ToTensor()(image)  # [1, H, W] float, in [0,1]
        mask_tensor = torch.from_numpy(np.array(mask, dtype=np.int64)).ne(0).long()  # [H, W] int64

        # load text embedding
        embedding_path = os.path.join(self.embed_dir, base_name + '.npz')
        embedding_np = np.load(embedding_path)['embeddings']  # (max_token_length, 768) max=24(QaTa) 19(MosMed) 
        embedding_tensor = torch.from_numpy(embedding_np).float()
        
        return image_tensor, mask_tensor, embedding_tensor

class MosMed(Dataset):
    def __init__(self, data_dir, split='train', transform=None, load_embeddings=True):
        """
        Args:
            root_dir (str)
            split (str): 'train' / 'valid' / 'test'
            transform
        """
        self.image_dir = os.path.join(data_dir, 'images', split)
        self.mask_dir = os.path.join(data_dir, 'masks', split)
        self.embed_dir = os.path.join(data_dir, 'embeddings', split)
        self.image_filenames = sorted(os.listdir(self.image_dir))
        self.transform = transform
        self.load_embeddings = load_embeddings

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        image_name = self.image_filenames[idx]
        mask_name = image_name  
        base_name = os.path.splitext(image_name)[0]  #remove '.png'
        image_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.mask_dir, mask_name)

        image = np.array(Image.open(image_path).convert('L'))
        mask = np.array(Image.open(mask_path).convert('L'))

        if self.transform:
            image, mask = self.transform(image, mask)

        # load image and mask
        image_tensor = transforms.ToTensor()(image)  # [1, H, W] float, in [0,1]
        mask_tensor = torch.from_numpy(np.array(mask, dtype=np.int64)).ne(0).long()  # [H, W] int64

        # load lang embedding
        embedding_path = os.path.join(self.embed_dir, base_name + '.npz')
        embedding_np = np.load(embedding_path)['embeddings']  # (max_token_length, 768) max=24(QaTa) 19(MosMed) 
        embedding_tensor = torch.from_numpy(embedding_np).float()
        
        return image_tensor, mask_tensor, embedding_tensor
