import torch
import numpy as np


def bbox_xywh_to_xyxy(bbox):
    """
    Convert bbox from [x, y, w, h] to [x1, y1, x2, y2]
    
    Args:
        bbox: (..., 4) - Bounding box in [x, y, w, h] format
    
    Returns:
        bbox_xyxy: (..., 4) - Bounding box in [x1, y1, x2, y2] format
    """
    if isinstance(bbox, torch.Tensor):
        x, y, w, h = bbox[..., 0], bbox[..., 1], bbox[..., 2], bbox[..., 3]
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return torch.stack([x1, y1, x2, y2], dim=-1)
    else:
        x, y, w, h = bbox[..., 0], bbox[..., 1], bbox[..., 2], bbox[..., 3]
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2
        return np.stack([x1, y1, x2, y2], axis=-1)


def bbox_xyxy_to_xywh(bbox):
    """
    Convert bbox from [x1, y1, x2, y2] to [x, y, w, h]
    
    Args:
        bbox: (..., 4) - Bounding box in [x1, y1, x2, y2] format
    
    Returns:
        bbox_xywh: (..., 4) - Bounding box in [x, y, w, h] format
    """
    if isinstance(bbox, torch.Tensor):
        x1, y1, x2, y2 = bbox[..., 0], bbox[..., 1], bbox[..., 2], bbox[..., 3]
        x = (x1 + x2) / 2
        y = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        return torch.stack([x, y, w, h], dim=-1)
    else:
        x1, y1, x2, y2 = bbox[..., 0], bbox[..., 1], bbox[..., 2], bbox[..., 3]
        x = (x1 + x2) / 2
        y = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
        return np.stack([x, y, w, h], axis=-1)


def compute_iou(bbox1, bbox2):
    """
    Compute IoU between two bounding boxes
    
    Args:
        bbox1, bbox2: (4,) or (N, 4) in [x, y, w, h] or [x1, y1, x2, y2] format
    
    Returns:
        iou: scalar or (N,)
    """
    # Ensure xyxy format
    if bbox1.shape[-1] == 4:
        # Check if xywh or xyxy
        if isinstance(bbox1, torch.Tensor):
            if bbox1[..., 2] < bbox1[..., 0]:  # Likely xywh
                bbox1 = bbox_xywh_to_xyxy(bbox1)
            if bbox2[..., 2] < bbox2[..., 0]:
                bbox2 = bbox_xywh_to_xyxy(bbox2)
        else:
            # Heuristic: if w < x, it's likely xywh
            if np.any(bbox1[..., 2] > 0) and np.any(bbox1[..., 2] < bbox1[..., 0]):
                bbox1 = bbox_xywh_to_xyxy(bbox1)
            if np.any(bbox2[..., 2] > 0) and np.any(bbox2[..., 2] < bbox2[..., 0]):
                bbox2 = bbox_xywh_to_xyxy(bbox2)
    
    # Compute intersection
    if isinstance(bbox1, torch.Tensor):
        x1_inter = torch.maximum(bbox1[..., 0], bbox2[..., 0])
        y1_inter = torch.maximum(bbox1[..., 1], bbox2[..., 1])
        x2_inter = torch.minimum(bbox1[..., 2], bbox2[..., 2])
        y2_inter = torch.minimum(bbox1[..., 3], bbox2[..., 3])
        
        inter_area = torch.clamp(x2_inter - x1_inter, min=0) * torch.clamp(y2_inter - y1_inter, min=0)
        
        bbox1_area = (bbox1[..., 2] - bbox1[..., 0]) * (bbox1[..., 3] - bbox1[..., 1])
        bbox2_area = (bbox2[..., 2] - bbox2[..., 0]) * (bbox2[..., 3] - bbox2[..., 1])
        
        union_area = bbox1_area + bbox2_area - inter_area
        iou = inter_area / (union_area + 1e-8)
    else:
        x1_inter = np.maximum(bbox1[..., 0], bbox2[..., 0])
        y1_inter = np.maximum(bbox1[..., 1], bbox2[..., 1])
        x2_inter = np.minimum(bbox1[..., 2], bbox2[..., 2])
        y2_inter = np.minimum(bbox1[..., 3], bbox2[..., 3])
        
        inter_area = np.maximum(x2_inter - x1_inter, 0) * np.maximum(y2_inter - y1_inter, 0)
        
        bbox1_area = (bbox1[..., 2] - bbox1[..., 0]) * (bbox1[..., 3] - bbox1[..., 1])
        bbox2_area = (bbox2[..., 2] - bbox2[..., 0]) * (bbox2[..., 3] - bbox2[..., 1])
        
        union_area = bbox1_area + bbox2_area - inter_area
        iou = inter_area / (union_area + 1e-8)
    
    return iou


def compute_giou(bbox1, bbox2):
    """
    Compute GIoU between two bounding boxes
    
    Args:
        bbox1, bbox2: (4,) or (N, 4) in [x, y, w, h] format
    
    Returns:
        giou: scalar or (N,)
    """
    # Convert to xyxy
    bbox1_xyxy = bbox_xywh_to_xyxy(bbox1)
    bbox2_xyxy = bbox_xywh_to_xyxy(bbox2)
    
    # Compute IoU
    iou = compute_iou(bbox1_xyxy, bbox2_xyxy)
    
    # Compute enclosing box
    if isinstance(bbox1, torch.Tensor):
        x1_c = torch.minimum(bbox1_xyxy[..., 0], bbox2_xyxy[..., 0])
        y1_c = torch.minimum(bbox1_xyxy[..., 1], bbox2_xyxy[..., 1])
        x2_c = torch.maximum(bbox1_xyxy[..., 2], bbox2_xyxy[..., 2])
        y2_c = torch.maximum(bbox1_xyxy[..., 3], bbox2_xyxy[..., 3])
    else:
        x1_c = np.minimum(bbox1_xyxy[..., 0], bbox2_xyxy[..., 0])
        y1_c = np.minimum(bbox1_xyxy[..., 1], bbox2_xyxy[..., 1])
        x2_c = np.maximum(bbox1_xyxy[..., 2], bbox2_xyxy[..., 2])
        y2_c = np.maximum(bbox1_xyxy[..., 3], bbox2_xyxy[..., 3])
    
    c_area = (x2_c - x1_c) * (y2_c - y1_c)
    
    # Compute union
    bbox1_area = bbox1[..., 2] * bbox1[..., 3]
    bbox2_area = bbox2[..., 2] * bbox2[..., 3]
    
    if isinstance(bbox1, torch.Tensor):
        inter_area = iou * (bbox1_area + bbox2_area) / (1 + iou + 1e-8)
        union_area = bbox1_area + bbox2_area - inter_area
        giou = iou - (c_area - union_area) / (c_area + 1e-8)
    else:
        inter_area = iou * (bbox1_area + bbox2_area) / (1 + iou + 1e-8)
        union_area = bbox1_area + bbox2_area - inter_area
        giou = iou - (c_area - union_area) / (c_area + 1e-8)
    
    return giou


def scale_bbox(bbox, scale_factor):
    """
    Scale bounding box by a factor
    
    Args:
        bbox: (4,) [x, y, w, h]
        scale_factor: float or (2,) for (scale_w, scale_h)
    
    Returns:
        scaled_bbox: (4,) [x, y, w, h]
    """
    if isinstance(bbox, torch.Tensor):
        x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
        if isinstance(scale_factor, (int, float)):
            w_new = w * scale_factor
            h_new = h * scale_factor
        else:
            w_new = w * scale_factor[0]
            h_new = h * scale_factor[1]
        return torch.tensor([x, y, w_new, h_new], dtype=bbox.dtype, device=bbox.device)
    else:
        x, y, w, h = bbox[0], bbox[1], bbox[2], bbox[3]
        if isinstance(scale_factor, (int, float)):
            w_new = w * scale_factor
            h_new = h * scale_factor
        else:
            w_new = w * scale_factor[0]
            h_new = h * scale_factor[1]
        return np.array([x, y, w_new, h_new])


def clip_bbox(bbox, image_shape):
    """
    Clip bounding box to image boundaries
    
    Args:
        bbox: (4,) [x, y, w, h]
        image_shape: (H, W)
    
    Returns:
        clipped_bbox: (4,) [x, y, w, h]
    """
    H, W = image_shape
    
    bbox_xyxy = bbox_xywh_to_xyxy(bbox)
    
    if isinstance(bbox, torch.Tensor):
        x1 = torch.clamp(bbox_xyxy[0], 0, W)
        y1 = torch.clamp(bbox_xyxy[1], 0, H)
        x2 = torch.clamp(bbox_xyxy[2], 0, W)
        y2 = torch.clamp(bbox_xyxy[3], 0, H)
        clipped_xyxy = torch.tensor([x1, y1, x2, y2], dtype=bbox.dtype, device=bbox.device)
    else:
        x1 = np.clip(bbox_xyxy[0], 0, W)
        y1 = np.clip(bbox_xyxy[1], 0, H)
        x2 = np.clip(bbox_xyxy[2], 0, W)
        y2 = np.clip(bbox_xyxy[3], 0, H)
        clipped_xyxy = np.array([x1, y1, x2, y2])
    
    return bbox_xyxy_to_xywh(clipped_xyxy)