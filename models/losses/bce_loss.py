import torch
import torch.nn as nn
import torch.nn.functional as F


class BCELoss(nn.Module):
    """
    Binary Cross-Entropy Loss for classification
    """
    
    def __init__(self, reduction='mean', pos_weight=None):
        super(BCELoss, self).__init__()
        self.reduction = reduction
        self.pos_weight = pos_weight
        
    def forward(self, pred, target):
        """
        Args:
            pred: (B, ...) - Predicted probabilities
            target: (B, ...) - Ground truth (0 or 1)
        
        Returns:
            loss: scalar
        """
        if self.pos_weight is not None:
            loss = F.binary_cross_entropy(
                pred, target, 
                reduction=self.reduction,
                weight=self.pos_weight
            )
        else:
            loss = F.binary_cross_entropy(
                pred, target, 
                reduction=self.reduction
            )
        
        return loss