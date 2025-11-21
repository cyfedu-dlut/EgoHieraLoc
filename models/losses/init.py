from .bce_loss import BCELoss
from .smooth_l1_loss import SmoothL1Loss
from .iou_loss import IoULoss
from .composite_loss import CompositeLoss

__all__ = [
    'BCELoss',
    'SmoothL1Loss',
    'IoULoss',
    'CompositeLoss'
]