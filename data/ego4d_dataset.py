import torch
from torch.utils.data import Dataset
import json
import os
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from PIL import ImageEnhance


class Ego4DDataset(Dataset):
    """
    Ego4D Dataset for VQ2D and VQ3D tasks
    """
    
    def __init__(self, data_root, annotation_file, mode='train', 
                 transform=None, image_size=(448, 448), max_frames=300):
        """
        Args:
            data_root: Root directory of dataset
            annotation_file: Path to annotation JSON file
            mode: 'train', 'val', or 'test'
            transform: Data augmentation config
            image_size: Target image size (H, W)
            max_frames: Maximum number of frames to load
        """
        self.data_root = data_root
        self.mode = mode
        self.transform = transform
        self.image_size = image_size
        self.max_frames = max_frames
        
        # Load annotations
        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)
        
        print(f"Loaded {len(self.annotations)} annotations from {annotation_file}")
        
        # Basic transforms
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        self.resize = transforms.Resize(image_size)
        
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        ann = self.annotations[idx]
        
        # Load query image
        query_path = os.path.join(self.data_root, ann['query_frame'])
        query_image = Image.open(query_path).convert('RGB')
        query_bbox = np.array(ann['query_bbox'], dtype=np.float32)  # [x, y, w, h]
        
        # Load video frames
        video_frames = []
        frame_paths = ann['video_frames']
        
        # Sample frames if exceeds max_frames
        if len(frame_paths) > self.max_frames:
            indices = np.linspace(0, len(frame_paths)-1, self.max_frames, dtype=int)
            frame_paths = [frame_paths[i] for i in indices]
        
        for frame_path in frame_paths:
            frame = Image.open(os.path.join(self.data_root, frame_path)).convert('RGB')
            video_frames.append(frame)
        
        # Load ground truth
        gt_masks = []
        gt_bboxes = []
        
        if 'gt_masks' in ann:
            for mask_path in ann['gt_masks']:
                mask = Image.open(os.path.join(self.data_root, mask_path))
                mask = np.array(mask, dtype=np.float32) / 255.0
                gt_masks.append(mask)
        
        if 'gt_bboxes' in ann:
            for bbox in ann['gt_bboxes']:
                gt_bboxes.append(np.array(bbox, dtype=np.float32))
        
        # Apply augmentations
        if self.transform and self.mode == 'train':
            query_image, video_frames = self._apply_augmentation(
                query_image, video_frames
            )
        
        # Resize and convert to tensors
        query_image = self.resize(query_image)
        query_tensor = self.normalize(self.to_tensor(query_image))
        
        video_tensors = []
        for frame in video_frames:
            frame = self.resize(frame)
            frame_tensor = self.normalize(self.to_tensor(frame))
            video_tensors.append(frame_tensor)
        
        video_tensor = torch.stack(video_tensors, dim=0)  # (T, 3, H, W)
        
        # Convert ground truth to tensors
        if len(gt_masks) > 0:
            gt_masks_tensor = torch.stack([
                torch.from_numpy(m).float() for m in gt_masks
            ])
        else:
            gt_masks_tensor = torch.zeros(len(video_frames), *self.image_size)
        
        if len(gt_bboxes) > 0:
            gt_bboxes_tensor = torch.stack([
                torch.from_numpy(b).float() for b in gt_bboxes
            ])
        else:
            gt_bboxes_tensor = torch.zeros(len(video_frames), 4)
        
        # Response frame index
        response_frame = ann.get('response_track', len(video_frames) - 1)
        
        return {
            'query_image': query_tensor,
            'query_bbox': torch.from_numpy(query_bbox).float(),
            'search_images': video_tensor,
            'gt_masks': gt_masks_tensor,
            'gt_bboxes': gt_bboxes_tensor,
            'response_frame': torch.tensor(response_frame, dtype=torch.long),
            'video_id': ann.get('video_id', ''),
            'query_frame': ann.get('query_frame', '')
        }
    
    def _apply_augmentation(self, query_image, video_frames):
        """Apply data augmentation"""
        if not self.transform or not self.transform.get('enabled', False):
            return query_image, video_frames
        
        # Random rotation
        if 'random_rotation' in self.transform:
            angle_range = self.transform['random_rotation']
            angle = np.random.uniform(angle_range[0], angle_range[1])
            query_image = query_image.rotate(angle, resample=Image.BILINEAR)
            video_frames = [f.rotate(angle, resample=Image.BILINEAR) for f in video_frames]
        
        # Random brightness
        if 'random_brightness' in self.transform:
            brightness_range = self.transform['random_brightness']
            factor = np.random.uniform(brightness_range[0], brightness_range[1])
            enhancer = ImageEnhance.Brightness(query_image)
            query_image = enhancer.enhance(factor)
            
            video_frames = [
                ImageEnhance.Brightness(f).enhance(factor) 
                for f in video_frames
            ]
        
        # Random horizontal flip
        if self.transform.get('random_flip', False):
            if np.random.rand() > 0.5:
                query_image = query_image.transpose(Image.FLIP_LEFT_RIGHT)
                video_frames = [f.transpose(Image.FLIP_LEFT_RIGHT) for f in video_frames]
        
        return query_image, video_frames