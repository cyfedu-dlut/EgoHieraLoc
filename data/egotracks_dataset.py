import torch
from torch.utils.data import Dataset
import json
import os
from PIL import Image
import numpy as np


class EgoTracksDataset(Dataset):
    """
    EgoTracks Dataset for egocentric object tracking
    """
    
    def __init__(self, data_root, annotation_file=None, mode='test'):
        """
        Args:
            data_root: Root directory of EgoTracks dataset
            annotation_file: Path to annotation JSON file
            mode: 'test' (tracking is typically evaluation only)
        """
        self.data_root = data_root
        self.mode = mode
        
        if annotation_file and os.path.exists(annotation_file):
            with open(annotation_file, 'r') as f:
                self.sequences = json.load(f)
        else:
            # Auto-discover sequences
            self.sequences = self._discover_sequences()
        
        print(f"Loaded {len(self.sequences)} EgoTracks sequences")
    
    def _discover_sequences(self):
        """Automatically discover sequences from directory structure"""
        sequences = []
        
        for video_dir in os.listdir(self.data_root):
            video_path = os.path.join(self.data_root, video_dir)
            
            if not os.path.isdir(video_path):
                continue
            
            # Look for frames and ground truth
            frames_dir = os.path.join(video_path, 'frames')
            gt_file = os.path.join(video_path, 'groundtruth.txt')
            
            if os.path.exists(frames_dir) and os.path.exists(gt_file):
                frame_files = sorted([
                    f for f in os.listdir(frames_dir) 
                    if f.endswith(('.jpg', '.png'))
                ])
                
                gt_bboxes = np.loadtxt(gt_file, delimiter=',')
                
                sequences.append({
                    'video_id': video_dir,
                    'frames_dir': frames_dir,
                    'frame_files': frame_files,
                    'gt_bboxes': gt_bboxes
                })
        
        return sequences
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        seq = self.sequences[idx]
        
        # Load all frames
        frames = []
        for frame_file in seq['frame_files']:
            frame_path = os.path.join(seq['frames_dir'], frame_file)
            frame = Image.open(frame_path).convert('RGB')
            frames.append(np.array(frame))
        
        frames = np.stack(frames)  # (T, H, W, 3)
        
        # Ground truth bboxes
        gt_bboxes = seq['gt_bboxes']  # (T, 4)
        
        # Initial bbox (first frame)
        init_bbox = gt_bboxes[0]
        
        return {
            'frames': frames,
            'init_bbox': init_bbox,
            'gt_bboxes': gt_bboxes,
            'video_id': seq['video_id'],
            'num_frames': len(frames)
        }