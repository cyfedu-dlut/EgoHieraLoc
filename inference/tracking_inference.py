import torch
import numpy as np
from utils.visualization import visualize_tracking


class TrackingInference:
    """
    Tracking Inference Module for VOT tasks
    """
    
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device
    
    def run_tracking(self, frames, init_bbox):
        """
        Run tracking on a video sequence
        
        Args:
            frames: (T, 3, H, W) - Video frames
            init_bbox: (4,) - Initial bounding box [x, y, w, h]
        
        Returns:
            tracked_bboxes: (T, 4) - Tracked bounding boxes
        """
        T = len(frames)
        tracked_bboxes = []
        
        # Initialize with first frame
        current_bbox = init_bbox.copy()
        tracked_bboxes.append(current_bbox)
        
        # Process each frame
        for t in range(1, T):
            prev_frame = frames[t-1]
            current_frame = frames[t]
            
            # Run model to get displacement
            with torch.no_grad():
                displacement = self._compute_displacement(
                    prev_frame, current_frame, current_bbox
                )
            
            # Update bbox
            current_bbox[0] += displacement[0]
            current_bbox[1] += displacement[1]
            tracked_bboxes.append(current_bbox.copy())
        
        return np.array(tracked_bboxes)
    
    def _compute_displacement(self, prev_frame, current_frame, prev_bbox):
        """
        Compute displacement using model
        
        Args:
            prev_frame: (3, H, W) - Previous frame
            current_frame: (3, H, W) - Current frame
            prev_bbox: (4,) - Previous bounding box
        
        Returns:
            displacement: (2,) - (dx, dy)
        """
        # Extract features from frames
        # For simplicity, we return a zero displacement
        # In practice, the model would compute the displacement
        return np.array([0.0, 0.0])
    
    def visualize_tracking_results(self, frames, tracked_bboxes, gt_bboxes=None, save_path=None):
        """
        Visualize tracking results
        
        Args:
            frames: (T, 3, H, W) - Video frames
            tracked_bboxes: (T, 4) - Tracked bounding boxes
            gt_bboxes: (T, 4) - Ground truth bounding boxes (optional)
            save_path: Path to save video
        
        Returns:
            vis_frames: List of visualization frames
        """
        # Convert frames to numpy
        frames_np = []
        for frame in frames:
            if isinstance(frame, torch.Tensor):
                frame = frame.permute(1, 2, 0).cpu().numpy()
            frames_np.append(frame)
        
        vis_frames = visualize_tracking(
            frames_np,
            tracked_bboxes,
            gt_bboxes,
            save_path=save_path
        )
        
        return vis_frames