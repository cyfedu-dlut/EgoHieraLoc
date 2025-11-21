import torch
import torch.nn as nn
import numpy as np


class SAMWrapper(nn.Module):
    """
    Wrapper for Segment Anything Model (SAM)
    Used for query object segmentation
    """
    
    def __init__(self, model_type='vit_h', checkpoint_path='pretrained/sam_vit_h_4b8939.pth'):
        super(SAMWrapper, self).__init__()
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            from segment_anything import sam_model_registry, SamPredictor
            
            # Load SAM model
            self.sam = sam_model_registry[model_type](checkpoint=checkpoint_path)
            self.sam.to(self.device)
            self.sam.eval()
            
            self.predictor = SamPredictor(self.sam)
            self.available = True
            print(f"SAM model loaded successfully: {model_type}")
        except Exception as e:
            print(f"Warning: Could not load SAM model. Error: {e}")
            print("SAM segmentation will use fallback method.")
            self.available = False
    
    @torch.no_grad()
    def segment(self, images, bboxes=None, points=None):
        """
        Generate segmentation masks for query images
        
        Args:
            images: (B, 3, H, W) - Input images (normalized)
            bboxes: Optional (B, 4) bboxes for prompting [x, y, w, h]
            points: Optional (B, N, 2) points for prompting
        
        Returns:
            masks: (B, H, W) - Binary segmentation masks
        """
        if not self.available:
            return self._fallback_segment(images)
        
        B, _, H, W = images.shape
        masks = []
        
        for b in range(B):
            # Convert from normalized tensor to numpy image
            image = images[b].cpu().numpy()  # (3, H, W)
            image = np.transpose(image, (1, 2, 0))  # (H, W, 3)
            
            # Denormalize (reverse ImageNet normalization)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = image * std + mean
            image = np.clip(image * 255, 0, 255).astype(np.uint8)
            
            # Set image for SAM
            self.predictor.set_image(image)
            
            # Generate prompt
            if bboxes is not None:
                # Use bbox prompt
                bbox = bboxes[b].cpu().numpy()  # [cx, cy, w, h]
                cx, cy, w, h = bbox
                x1 = cx - w / 2
                y1 = cy - h / 2
                x2 = cx + w / 2
                y2 = cy + h / 2
                input_box = np.array([x1, y1, x2, y2])
                
                mask, scores, logits = self.predictor.predict(
                    box=input_box,
                    multimask_output=False
                )
            elif points is not None:
                # Use point prompts
                point_coords = points[b].cpu().numpy()
                point_labels = np.ones(len(point_coords))
                
                mask, scores, logits = self.predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=False
                )
            else:
                # Use center point as default prompt
                point_coords = np.array([[W // 2, H // 2]])
                point_labels = np.array([1])
                
                mask, scores, logits = self.predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    multimask_output=False
                )
            
            mask_tensor = torch.from_numpy(mask[0]).float()
            masks.append(mask_tensor)
        
        masks = torch.stack(masks, dim=0).to(self.device)  # (B, H, W)
        
        return masks
    
    def _fallback_segment(self, images):
        """
        Fallback segmentation using simple thresholding
        Used when SAM is not available
        """
        B, _, H, W = images.shape
        
        # Simple center-crop mask as fallback
        masks = torch.zeros(B, H, W, device=images.device)
        
        h_start = H // 4
        h_end = 3 * H // 4
        w_start = W // 4
        w_end = 3 * W // 4
        
        masks[:, h_start:h_end, w_start:w_end] = 1.0
        
        return masks