import torch
from torch.utils.data import Dataset
import json
import os
from PIL import Image
import numpy as np
import torchvision.transforms as transforms


class VISORDataset(Dataset):
    """
    VISOR Dataset for visual object search and localization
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
            max_frames: Maximum number of frames
        """
        self.data_root = data_root
        self.mode = mode
        self.transform = transform
        self.image_size = image_size
        self.max_frames = max_frames
        
        # Load annotations
        with open(annotation_file, 'r') as f:
            self.annotations = json.load(f)
        
        print(f"Loaded {len(self.annotations)} VISOR annotations")
        
        # Transforms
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
        query_bbox = np.array(ann['query_bbox'], dtype=np.float32)
        
        # Load video frames
        video_frames = []
        gt_bboxes = []
        
        for frame_info in ann['video_frames'][:self.max_frames]:
            frame_path = os.path.join(self.data_root, frame_info['path'])
            frame = Image.open(frame_path).convert('RGB')
            video_frames.append(frame)
            
            if 'bbox' in frame_info:
                gt_bboxes.append(np.array(frame_info['bbox'], dtype=np.float32))
            else:
                gt_bboxes.append(np.array([0, 0, 0, 0], dtype=np.float32))
        
        # Resize and convert to tensors
        query_image = self.resize(query_image)
        query_tensor = self.normalize(self.to_tensor(query_image))
        
        video_tensors = []
        for frame in video_frames:
            frame = self.resize(frame)
            frame_tensor = self.normalize(self.to_tensor(frame))
            video_tensors.append(frame_tensor)
        
        video_tensor = torch.stack(video_tensors, dim=0)
        gt_bboxes_tensor = torch.from_numpy(np.stack(gt_bboxes)).float()
        
        return {
            'query_image': query_tensor,
            'query_bbox': torch.from_numpy(query_bbox).float(),
            'search_images': video_tensor,
            'gt_bboxes': gt_bboxes_tensor,
            'video_id': ann.get('video_id', ''),
            'query_frame': ann.get('query_frame', '')
        }