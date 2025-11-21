import torch
from torch.utils.data import Dataset
import os
from PIL import Image
import numpy as np


class TREK150Dataset(Dataset):
    """
    TREK-150 Dataset for egocentric tracking
    """
    
    def __init__(self, data_root, mode='test'):
        """
        Args:
            data_root: Root directory of TREK-150 dataset
            mode: 'test' (tracking evaluation)
        """
        self.data_root = data_root
        self.mode = mode
        
        # Discover sequences
        self.sequences = self._discover_sequences()
        
        print(f"Loaded {len(self.sequences)} TREK-150 sequences")
    
    def _discover_sequences(self):
        """Discover all sequences in dataset"""
        sequences = []
        
        for seq_name in os.listdir(self.data_root):
            seq_path = os.path.join(self.data_root, seq_name)
            
            if not os.path.isdir(seq_path):
                continue
            
            # TREK-150 structure: sequence_name/color/*.jpg
            color_dir = os.path.join(seq_path, 'color')
            gt_file = os.path.join(seq_path, 'groundtruth.txt')
            
            if not os.path.exists(color_dir) or not os.path.exists(gt_file):
                continue
            
            frame_files = sorted([
                f for f in os.listdir(color_dir) 
                if f.endswith('.jpg')
            ])
            
            # Load ground truth (format: x,y,w,h per line)
            gt_bboxes = np.loadtxt(gt_file, delimiter=',')
            
            sequences.append({
                'sequence_name': seq_name,
                'color_dir': color_dir,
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
            frame_path = os.path.join(seq['color_dir'], frame_file)
            frame = Image.open(frame_path).convert('RGB')
            frames.append(np.array(frame))
        
        frames = np.stack(frames)  # (T, H, W, 3)
        
        # Ground truth
        gt_bboxes = seq['gt_bboxes']
        init_bbox = gt_bboxes[0]
        
        return {
            'frames': frames,
            'init_bbox': init_bbox,
            'gt_bboxes': gt_bboxes,
            'sequence_name': seq['sequence_name'],
            'num_frames': len(frames)
        }