import torch
import torch.nn as nn
from .bce_loss import BCELoss
from .smooth_l1_loss import SmoothL1Loss
from .iou_loss import IoULoss


class CompositeLoss(nn.Module):
    """
    Composite Loss for EgoHieraLoc
    
    L_total = η1 * L_bce + η2 * (L_reg + L_iou) + η3 * L_dcf
    
    Paper Equation (10)
    """
    
    def __init__(self, eta1=0.1, eta2=0.4, eta3=0.1):
        """
        Args:
            eta1: Weight for BCE loss (classification)
            eta2: Weight for regression loss (Smooth L1 + IoU)
            eta3: Weight for DCF loss
        """
        super(CompositeLoss, self).__init__()
        self.eta1 = eta1
        self.eta2 = eta2
        self.eta3 = eta3
        
        self.bce_loss = BCELoss(reduction='mean')
        self.smooth_l1_loss = SmoothL1Loss(beta=1.0, reduction='mean')
        self.iou_loss = IoULoss(loss_type='giou', reduction='mean')
        
    def forward(self, predictions, targets):
        """
        Args:
            predictions: dict containing
                - confidence_scores: (B, T) or (B,)
                - predicted_bboxes: (B, 4) or None
                - response_maps: (B, T, H, W) or None
            targets: dict containing
                - gt_labels: (B, T) or (B,)
                - gt_bboxes: (B, 4)
                - response_frame: (B,)
        
        Returns:
            loss_dict: dict with total loss and individual components
        """
        loss_dict = {}
        total_loss = 0.0
        
        # 1. BCE Loss for frame classification
        if 'confidence_scores' in predictions and 'gt_labels' in targets:
            conf_scores = predictions['confidence_scores']
            gt_labels = targets['gt_labels']
            
            # Handle both (B, T) and (B,) shapes
            if conf_scores.dim() == 1:
                conf_scores = conf_scores.unsqueeze(1)
            if gt_labels.dim() == 1:
                gt_labels = gt_labels.unsqueeze(1)
            
            bce_loss = self.bce_loss(conf_scores, gt_labels.float())
            loss_dict['bce_loss'] = bce_loss
            total_loss += self.eta1 * bce_loss
        
        # 2. Regression Loss (Smooth L1 + IoU)
        if 'predicted_bboxes' in predictions and predictions['predicted_bboxes'] is not None:
            pred_bboxes = predictions['predicted_bboxes']
            gt_bboxes = targets['gt_bboxes']
            
            # Filter valid bboxes
            valid_mask = (gt_bboxes[:, 2] > 0) & (gt_bboxes[:, 3] > 0)
            
            if valid_mask.sum() > 0:
                pred_bboxes_valid = pred_bboxes[valid_mask]
                gt_bboxes_valid = gt_bboxes[valid_mask]
                
                # Smooth L1 loss
                smooth_l1 = self.smooth_l1_loss(pred_bboxes_valid, gt_bboxes_valid)
                loss_dict['smooth_l1_loss'] = smooth_l1
                
                # IoU loss
                iou_loss = self.iou_loss(pred_bboxes_valid, gt_bboxes_valid)
                loss_dict['iou_loss'] = iou_loss
                
                # Combined regression loss
                reg_loss = smooth_l1 + iou_loss
                loss_dict['reg_loss'] = reg_loss
                total_loss += self.eta2 * reg_loss
        
        # 3. DCF Loss (response map regularization)
        if 'response_maps' in predictions and predictions['response_maps'] is not None:
            response_maps = predictions['response_maps']
            response_frame = targets.get('response_frame', None)
            
            if response_frame is not None:
                # Encourage high response at ground truth frame
                B = response_maps.shape[0]
                dcf_loss = 0.0
                
                for b in range(B):
                    gt_frame_idx = response_frame[b].item()
                    if 0 <= gt_frame_idx < response_maps.shape[1]:
                        # Target: high response at GT frame, low at others
                        target_response = torch.zeros_like(response_maps[b])
                        target_response[gt_frame_idx] = 1.0
                        
                        # MSE loss on response magnitudes
                        frame_responses = response_maps[b].mean(dim=(1, 2))  # Average spatial response
                        dcf_loss += F.mse_loss(frame_responses, target_response.mean(dim=(1, 2)))
                
                dcf_loss = dcf_loss / B
                loss_dict['dcf_loss'] = dcf_loss
                total_loss += self.eta3 * dcf_loss
        
        loss_dict['total_loss'] = total_loss
        
        return loss_dict