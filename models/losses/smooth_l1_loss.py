import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothL1Loss(nn.Module):
    """
    Smooth L1 Loss for bbox regression
    """
    
    def __init__(self, beta=1.0, reduction='mean'):
        super(SmoothL1Loss, self).__init__()
        self.beta = beta
        self.reduction = reduction
        
    def forward(self, pred, target, mask=None):
        """
        Args:
            pred: (B, 4) - Predicted bboxes [cx, cy, w, h]
            target: (B, 4) - Ground truth bboxes
            mask: (B,) - Valid sample mask
        
        Returns:
            loss: scalar
        """
        diff = torch.abs(pred - target)
        
        loss = torch.where(
            diff < self.beta,
            0.5 * diff ** 2 / self.beta,
            diff - 0.5 * self.beta
        )
        
        if mask is not None:
            loss = loss * mask.unsqueeze(1)
        
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss