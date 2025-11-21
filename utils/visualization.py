import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch


def visualize_predictions(image, pred_bbox=None, gt_bbox=None, pred_mask=None, 
                         confidence=None, save_path=None):
    """
    Visualize predictions on image
    
    Args:
        image: (H, W, 3) or (3, H, W) image
        pred_bbox: (4,) predicted bbox [x, y, w, h]
        gt_bbox: (4,) ground truth bbox
        pred_mask: (H, W) predicted mask
        confidence: float confidence score
        save_path: Path to save visualization
    
    Returns:
        vis_image: (H, W, 3) visualization
    """
    # Convert image to numpy if tensor
    if isinstance(image, torch.Tensor):
        if image.dim() == 3 and image.shape[0] == 3:
            image = image.permute(1, 2, 0)
        image = image.cpu().numpy()
    
    # Denormalize if normalized
    if image.max() <= 1.0:
        image = (image * 255).astype(np.uint8)
    else:
        image = image.astype(np.uint8)
    
    # Make a copy for visualization
    vis_image = image.copy()
    
    # Draw predicted mask
    if pred_mask is not None:
        if isinstance(pred_mask, torch.Tensor):
            pred_mask = pred_mask.cpu().numpy()
        
        mask_binary = (pred_mask > 0.5).astype(np.uint8)
        
        # Overlay mask with transparency
        mask_color = np.zeros_like(vis_image)
        mask_color[:, :, 1] = 255  # Green color
        
        vis_image = cv2.addWeighted(vis_image, 0.7, 
                                   cv2.bitwise_and(mask_color, mask_color, mask=mask_binary), 
                                   0.3, 0)
    
    # Draw ground truth bbox (red)
    if gt_bbox is not None:
        if isinstance(gt_bbox, torch.Tensor):
            gt_bbox = gt_bbox.cpu().numpy()
        
        x, y, w, h = gt_bbox
        x1, y1 = int(x - w/2), int(y - h/2)
        x2, y2 = int(x + w/2), int(y + h/2)
        
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(vis_image, 'GT', (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    
    # Draw predicted bbox (green)
    if pred_bbox is not None:
        if isinstance(pred_bbox, torch.Tensor):
            pred_bbox = pred_bbox.cpu().numpy()
        
        x, y, w, h = pred_bbox
        x1, y1 = int(x - w/2), int(y - h/2)
        x2, y2 = int(x + w/2), int(y + h/2)
        
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        
        label = 'Pred'
        if confidence is not None:
            label += f': {confidence:.2f}'
        
        cv2.putText(vis_image, label, (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Save if path provided
    if save_path is not None:
        cv2.imwrite(save_path, cv2.cvtColor(vis_image, cv2.COLOR_RGB2BGR))
    
    return vis_image


def visualize_tracking(frames, predicted_bboxes, gt_bboxes=None, save_path=None):
    """
    Visualize tracking results across video frames
    
    Args:
        frames: List of (H, W, 3) frames or (T, H, W, 3)
        predicted_bboxes: (T, 4) predicted bboxes
        gt_bboxes: (T, 4) ground truth bboxes (optional)
        save_path: Path to save video
    
    Returns:
        vis_frames: List of visualization frames
    """
    if isinstance(frames, np.ndarray) and frames.ndim == 4:
        frames = [frames[i] for i in range(len(frames))]
    
    vis_frames = []
    
    for t, frame in enumerate(frames):
        pred_bbox = predicted_bboxes[t] if t < len(predicted_bboxes) else None
        gt_bbox = gt_bboxes[t] if gt_bboxes is not None and t < len(gt_bboxes) else None
        
        vis_frame = visualize_predictions(frame, pred_bbox=pred_bbox, gt_bbox=gt_bbox)
        
        # Add frame number
        cv2.putText(vis_frame, f'Frame {t}', (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        vis_frames.append(vis_frame)
    
    # Save as video if path provided
    if save_path is not None:
        save_video(vis_frames, save_path, fps=30)
    
    return vis_frames


def save_video(frames, save_path, fps=30):
    """
    Save frames as video
    
    Args:
        frames: List of (H, W, 3) frames
        save_path: Output video path
        fps: Frames per second
    """
    if len(frames) == 0:
        return
    
    H, W = frames[0].shape[:2]
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(save_path, fourcc, fps, (W, H))
    
    for frame in frames:
        # Convert RGB to BGR for OpenCV
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        out.write(frame_bgr)
    
    out.release()
    print(f"Video saved to {save_path}")


def plot_confidence_scores(confidence_scores, predicted_frame=None, gt_frame=None, save_path=None):
    """
    Plot confidence scores across frames
    
    Args:
        confidence_scores: (T,) confidence scores
        predicted_frame: Predicted response frame index
        gt_frame: Ground truth frame index
        save_path: Path to save plot
    """
    if isinstance(confidence_scores, torch.Tensor):
        confidence_scores = confidence_scores.cpu().numpy()
    
    plt.figure(figsize=(12, 4))
    plt.plot(confidence_scores, linewidth=2, label='Confidence')
    
    if predicted_frame is not None:
        plt.axvline(x=predicted_frame, color='g', linestyle='--', label=f'Predicted: {predicted_frame}')
    
    if gt_frame is not None:
        plt.axvline(x=gt_frame, color='r', linestyle='--', label=f'Ground Truth: {gt_frame}')
    
    plt.xlabel('Frame Index')
    plt.ylabel('Confidence Score')
    plt.title('Temporal Confidence Scores')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=150)
    
    plt.close()


def visualize_response_map(response_map, save_path=None):
    """
    Visualize response map as heatmap
    
    Args:
        response_map: (H, W) response map
        save_path: Path to save visualization
    
    Returns:
        heatmap: (H, W, 3) heatmap visualization
    """
    if isinstance(response_map, torch.Tensor):
        response_map = response_map.cpu().numpy()
    
    # Normalize to [0, 255]
    response_normalized = (response_map - response_map.min()) / (response_map.max() - response_map.min() + 1e-8)
    response_uint8 = (response_normalized * 255).astype(np.uint8)
    
    # Apply colormap
    heatmap = cv2.applyColorMap(response_uint8, cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    if save_path is not None:
        cv2.imwrite(save_path, cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR))
    
    return heatmap