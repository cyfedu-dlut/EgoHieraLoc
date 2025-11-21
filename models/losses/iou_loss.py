import torch
import torch.nn as nn


class IoULoss(nn.Module):
    """
    IoU Loss for bbox regression
    """
    
    def __init__(self, loss_type='iou', reduction='mean'):
        """
        Args:
            loss_type: 'iou', 'giou', or 'diou'
            reduction: 'mean', 'sum', or 'none'
        """
        super(IoULoss, self).__init__()
        self.loss_type = loss_type
        self.reduction = reduction
        
    def forward(self, pred_boxes, target_boxes, mask=None):
        """
        Args:
            pred_boxes: (B, 4) - Predicted boxes [cx, cy, w, h]
            target_boxes: (B, 4) - Target boxes [cx, cy, w, h]
            mask: (B,) - Valid sample mask
        
        Returns:
            loss: scalar
        """
        iou = self._compute_iou(pred_boxes, target_boxes)
        
        if self.loss_type == 'iou':
            loss = 1 - iou
        elif self.loss_type == 'giou':
            giou = self._compute_giou(pred_boxes, target_boxes)
            loss = 1 - giou
        elif self.loss_type == 'diou':
            diou = self._compute_diou(pred_boxes, target_boxes)
            loss = 1 - diou
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")
        
        if mask is not None:
            loss = loss * mask
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss
    
    def _compute_iou(self, boxes1, boxes2):
        """
        Compute IoU between two sets of boxes
        
        Args:
            boxes1, boxes2: (B, 4) [cx, cy, w, h]
        
        Returns:
            iou: (B,)
        """
        # Convert to [x1, y1, x2, y2]
        boxes1_xyxy = self._cxcywh_to_xyxy(boxes1)
        boxes2_xyxy = self._cxcywh_to_xyxy(boxes2)
        
        # Compute intersection
        x1_inter = torch.max(boxes1_xyxy[:, 0], boxes2_xyxy[:, 0])
        y1_inter = torch.max(boxes1_xyxy[:, 1], boxes2_xyxy[:, 1])
        x2_inter = torch.min(boxes1_xyxy[:, 2], boxes2_xyxy[:, 2])
        y2_inter = torch.min(boxes1_xyxy[:, 3], boxes2_xyxy[:, 3])
        
        inter_area = torch.clamp(x2_inter - x1_inter, min=0) * torch.clamp(y2_inter - y1_inter, min=0)
        
        # Compute union
        boxes1_area = boxes1[:, 2] * boxes1[:, 3]
        boxes2_area = boxes2[:, 2] * boxes2[:, 3]
        union_area = boxes1_area + boxes2_area - inter_area
        
        # Compute IoU
        iou = inter_area / (union_area + 1e-8)
        
        return iou
    
    def _compute_giou(self, boxes1, boxes2):
        """Compute GIoU"""
        iou = self._compute_iou(boxes1, boxes2)
        
        boxes1_xyxy = self._cxcywh_to_xyxy(boxes1)
        boxes2_xyxy = self._cxcywh_to_xyxy(boxes2)
        
        # Compute enclosing box
        x1_c = torch.min(boxes1_xyxy[:, 0], boxes2_xyxy[:, 0])
        y1_c = torch.min(boxes1_xyxy[:, 1], boxes2_xyxy[:, 1])
        x2_c = torch.max(boxes1_xyxy[:, 2], boxes2_xyxy[:, 2])
        y2_c = torch.max(boxes1_xyxy[:, 3], boxes2_xyxy[:, 3])
        
        c_area = (x2_c - x1_c) * (y2_c - y1_c)
        
        # Compute union
        boxes1_area = boxes1[:, 2] * boxes1[:, 3]
        boxes2_area = boxes2[:, 2] * boxes2[:, 3]
        inter_area = iou * (boxes1_area + boxes2_area) / (1 + iou + 1e-8)
        union_area = boxes1_area + boxes2_area - inter_area
        
        # GIoU
        giou = iou - (c_area - union_area) / (c_area + 1e-8)
        
        return giou
    
    def _compute_diou(self, boxes1, boxes2):
        """Compute DIoU"""
        iou = self._compute_iou(boxes1, boxes2)
        
        # Center distance
        center_dist = torch.sum((boxes1[:, :2] - boxes2[:, :2]) ** 2, dim=1)
        
        # Diagonal of enclosing box
        boxes1_xyxy = self._cxcywh_to_xyxy(boxes1)
        boxes2_xyxy = self._cxcywh_to_xyxy(boxes2)
        
        x1_c = torch.min(boxes1_xyxy[:, 0], boxes2_xyxy[:, 0])
        y1_c = torch.min(boxes1_xyxy[:, 1], boxes2_xyxy[:, 1])
        x2_c = torch.max(boxes1_xyxy[:, 2], boxes2_xyxy[:, 2])
        y2_c = torch.max(boxes1_xyxy[:, 3], boxes2_xyxy[:, 3])
        
        c_diag = (x2_c - x1_c) ** 2 + (y2_c - y1_c) ** 2
        
        # DIoU
        diou = iou - center_dist / (c_diag + 1e-8)
        
        return diou
    
    def _cxcywh_to_xyxy(self, boxes):
        """Convert [cx, cy, w, h] to [x1, y1, x2, y2]"""
        cx, cy, w, h = boxes.unbind(dim=1)
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return torch.stack([x1, y1, x2, y2], dim=1)