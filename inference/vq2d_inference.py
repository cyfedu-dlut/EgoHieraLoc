import torch
import numpy as np
from utils.bbox_utils import clip_bbox
from utils.visualization import visualize_predictions


class VQ2DInference:
    """
    VQ2D Inference Module
    """
    
    def __init__(self, model, config):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device
        
    def run_vq2d_inference(self, query_image, search_images):
        """
        Run VQ2D inference on a query and video frames
        
        Args:
            query_image: (3, H, W) - Query image tensor
            search_images: (T, 3, H, W) - Video frames
        
        Returns:
            predictions: dict with predicted frame index, bbox, mask, etc.
        """
        # Add batch dimension
        query_image = query_image.unsqueeze(0).to(self.device)  # (1, 3, H, W)
        search_images = search_images.unsqueeze(0).to(self.device)  # (1, T, 3, H, W)
        
        # Run model
        with torch.no_grad():
            outputs = self.model(query_image, search_images, mode='inference')
        
        # Post-process outputs
        predicted_frame_idx = outputs['predicted_frame_idx']
        predicted_bbox = outputs['predicted_bbox']
        predicted_mask = outputs['predicted_mask']
        confidence_scores = outputs['confidence_scores']
        
        # Clip bbox to image boundaries
        H, W = search_images.shape[-2:]
        if predicted_bbox is not None:
            predicted_bbox = clip_bbox(predicted_bbox, (H, W))
        
        return {
            'predicted_frame_idx': predicted_frame_idx,
            'predicted_bbox': predicted_bbox,
            'predicted_mask': predicted_mask,
            'confidence_scores': confidence_scores
        }
    
    def visualize_results(self, query_image, search_images, predictions, save_dir=None):
        """
        Visualize VQ2D results
        
        Args:
            query_image: (3, H, W) - Query image
            search_images: (T, 3, H, W) - Video frames
            predictions: dict from run_vq2d_inference
            save_dir: Directory to save visualizations
        
        Returns:
            vis_frames: List of visualization frames
        """
        # Visualize query image
        query_vis = visualize_predictions(
            query_image, 
            pred_bbox=None, 
            save_path=os.path.join(save_dir, 'query.png') if save_dir else None
        )
        
        # Visualize predicted frame
        pred_frame_idx = predictions['predicted_frame_idx']
        pred_frame = search_images[pred_frame_idx]
        pred_bbox = predictions['predicted_bbox']
        pred_mask = predictions['predicted_mask']
        
        pred_vis = visualize_predictions(
            pred_frame,
            pred_bbox=pred_bbox,
            pred_mask=pred_mask,
            save_path=os.path.join(save_dir, 'prediction.png') if save_dir else None
        )
        
        # Visualize confidence scores
        if save_dir:
            plot_confidence_scores(
                predictions['confidence_scores'],
                predicted_frame_idx,
                save_path=os.path.join(save_dir, 'confidence.png')
            )
        
        return [query_vis, pred_vis]