import numpy as np
import torch
from .bbox_utils import compute_iou


def compute_vq2d_metrics(predictions, ground_truths):
    """
    Compute VQ2D evaluation metrics
    
    Args:
        predictions: List of dicts with 'frame_idx', 'bbox', 'confidence'
        ground_truths: List of dicts with 'frame_idx', 'bbox'
    
    Returns:
        metrics: dict with evaluation metrics
    """
    metrics = {
        'success_rate': 0.0,
        'avg_iou': 0.0,
        'temporal_accuracy': 0.0,
        'num_samples': len(predictions)
    }
    
    if len(predictions) == 0:
        return metrics
    
    success_count = 0
    iou_sum = 0.0
    temporal_correct = 0
    
    for pred, gt in zip(predictions, ground_truths):
        # Frame accuracy
        pred_frame = pred.get('frame_idx', -1)
        gt_frame = gt.get('frame_idx', -1)
        
        if pred_frame == gt_frame:
            temporal_correct += 1
        
        # Bbox IoU
        pred_bbox = pred.get('bbox')
        gt_bbox = gt.get('bbox')
        
        if pred_bbox is not None and gt_bbox is not None:
            iou = compute_iou(pred_bbox, gt_bbox)
            iou_sum += iou
            
            # Success if IoU > 0.5
            if iou > 0.5:
                success_count += 1
    
    metrics['success_rate'] = success_count / len(predictions)
    metrics['avg_iou'] = iou_sum / len(predictions)
    metrics['temporal_accuracy'] = temporal_correct / len(predictions)
    
    return metrics


def compute_vq3d_metrics(predicted_positions, ground_truth_positions, threshold=0.5):
    """
    Compute VQ3D evaluation metrics
    
    Args:
        predicted_positions: (N, 3) predicted 3D positions
        ground_truth_positions: (N, 3) ground truth 3D positions
        threshold: Distance threshold in meters
    
    Returns:
        metrics: dict with evaluation metrics
    """
    if isinstance(predicted_positions, torch.Tensor):
        predicted_positions = predicted_positions.cpu().numpy()
    if isinstance(ground_truth_positions, torch.Tensor):
        ground_truth_positions = ground_truth_positions.cpu().numpy()
    
    # Compute Euclidean distances
    distances = np.linalg.norm(predicted_positions - ground_truth_positions, axis=1)
    
    # Success rate (within threshold)
    success_rate = (distances < threshold).mean()
    
    # Average distance error
    avg_distance = distances.mean()
    
    # Median distance error
    median_distance = np.median(distances)
    
    metrics = {
        'success_rate': success_rate,
        'avg_distance': avg_distance,
        'median_distance': median_distance,
        'distances': distances
    }
    
    return metrics


def compute_tracking_metrics(predicted_bboxes, ground_truth_bboxes):
    """
    Compute tracking evaluation metrics (VOT-style)
    
    Args:
        predicted_bboxes: (T, 4) predicted bboxes
        ground_truth_bboxes: (T, 4) ground truth bboxes
    
    Returns:
        metrics: dict with tracking metrics
    """
    if isinstance(predicted_bboxes, torch.Tensor):
        predicted_bboxes = predicted_bboxes.cpu().numpy()
    if isinstance(ground_truth_bboxes, torch.Tensor):
        ground_truth_bboxes = ground_truth_bboxes.cpu().numpy()
    
    T = len(predicted_bboxes)
    
    # Compute per-frame IoU
    ious = []
    for t in range(T):
        iou = compute_iou(predicted_bboxes[t], ground_truth_bboxes[t])
        ious.append(iou)
    
    ious = np.array(ious)
    
    # Accuracy (average IoU)
    accuracy = ious.mean()
    
    # Robustness (number of failures)
    failures = (ious < 0.5).sum()
    robustness = 1.0 - (failures / T)
    
    # EAO (Expected Average Overlap) - simplified version
    eao = np.mean(ious[ious > 0])
    
    metrics = {
        'accuracy': accuracy,
        'robustness': robustness,
        'eao': eao,
        'avg_iou': accuracy,
        'failures': failures,
        'per_frame_iou': ious
    }
    
    return metrics


def compute_precision_recall(predictions, ground_truths, iou_threshold=0.5):
    """
    Compute precision and recall
    
    Args:
        predictions: List of predicted bboxes
        ground_truths: List of ground truth bboxes
        iou_threshold: IoU threshold for positive match
    
    Returns:
        precision, recall, f1_score
    """
    if len(predictions) == 0:
        return 0.0, 0.0, 0.0
    
    true_positives = 0
    false_positives = 0
    false_negatives = 0
    
    for pred, gt in zip(predictions, ground_truths):
        if pred is None:
            if gt is not None:
                false_negatives += 1
            continue
        
        if gt is None:
            false_positives += 1
            continue
        
        iou = compute_iou(pred, gt)
        
        if iou >= iou_threshold:
            true_positives += 1
        else:
            false_positives += 1
    
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0.0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0.0
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return precision, recall, f1_score


def compute_ap(recalls, precisions):
    """
    Compute Average Precision (AP)
    
    Args:
        recalls: List of recall values
        precisions: List of precision values
    
    Returns:
        ap: Average Precision
    """
    recalls = np.array(recalls)
    precisions = np.array(precisions)
    
    # Sort by recall
    sorted_indices = np.argsort(recalls)
    recalls = recalls[sorted_indices]
    precisions = precisions[sorted_indices]
    
    # Compute AP using interpolation
    ap = 0.0
    for i in range(len(recalls) - 1):
        ap += (recalls[i+1] - recalls[i]) * precisions[i+1]
    
    return ap


def compute_success_plot(ious, thresholds=None):
    """
    Compute success plot for tracking
    
    Args:
        ious: (T,) IoU values per frame
        thresholds: List of IoU thresholds
    
    Returns:
        success_rates: Success rate at each threshold
        auc: Area Under Curve
    """
    if thresholds is None:
        thresholds = np.linspace(0, 1, 21)
    
    success_rates = []
    
    for thresh in thresholds:
        success_rate = (ious >= thresh).mean()
        success_rates.append(success_rate)
    
    # Compute AUC
    auc = np.trapz(success_rates, thresholds)
    
    return np.array(success_rates), auc


def compute_center_error(predicted_bboxes, ground_truth_bboxes):
    """
    Compute center location error
    
    Args:
        predicted_bboxes: (T, 4) [cx, cy, w, h]
        ground_truth_bboxes: (T, 4) [cx, cy, w, h]
    
    Returns:
        center_errors: (T,) Euclidean distance between centers
        avg_error: Average center error
    """
    if isinstance(predicted_bboxes, torch.Tensor):
        predicted_bboxes = predicted_bboxes.cpu().numpy()
    if isinstance(ground_truth_bboxes, torch.Tensor):
        ground_truth_bboxes = ground_truth_bboxes.cpu().numpy()
    
    pred_centers = predicted_bboxes[:, :2]
    gt_centers = ground_truth_bboxes[:, :2]
    
    center_errors = np.linalg.norm(pred_centers - gt_centers, axis=1)
    avg_error = center_errors.mean()
    
    return center_errors, avg_error