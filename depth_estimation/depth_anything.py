import torch
import torch.nn as nn
import cv2
import numpy as np


class DepthAnything(nn.Module):
    """
    Wrapper for Depth Anything model
    Used for monocular depth estimation in VQ3D
    """
    
    def __init__(self, checkpoint_path='pretrained/depth_anything_vitl14.pth', 
                 encoder='vitl', device='cuda'):
        super(DepthAnything, self).__init__()
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        try:
            from depth_anything.dpt import DepthAnything as DepthAnythingModel
            
            self.model = DepthAnythingModel.from_pretrained(
                f'LiheYoung/depth_anything_{encoder}14'
            )
            
            if checkpoint_path and os.path.exists(checkpoint_path):
                state_dict = torch.load(checkpoint_path, map_location='cpu')
                self.model.load_state_dict(state_dict)
            
            self.model.to(self.device)
            self.model.eval()
            self.available = True
            print("Depth Anything model loaded successfully")
        except Exception as e:
            print(f"Warning: Could not load Depth Anything model. Error: {e}")
            print("Depth estimation will use fallback method.")
            self.available = False
    
    @torch.no_grad()
    def predict(self, images):
        """
        Predict depth maps for input images
        
        Args:
            images: (B, 3, H, W) normalized images or (H, W, 3) single image
        
        Returns:
            depth_maps: (B, H, W) or (H, W) depth maps
        """
        if not self.available:
            return self._fallback_depth(images)
        
        # Handle single image
        single_image = False
        if isinstance(images, np.ndarray):
            if images.ndim == 3:
                single_image = True
                images = torch.from_numpy(images).permute(2, 0, 1).unsqueeze(0).float()
            else:
                images = torch.from_numpy(images).float()
        
        if images.dim() == 3:
            single_image = True
            images = images.unsqueeze(0)
        
        images = images.to(self.device)
        
        # Denormalize if normalized
        if images.max() <= 1.0:
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
            images = images * std + mean
        
        # Predict depth
        depth_maps = self.model(images)
        
        if single_image:
            depth_maps = depth_maps.squeeze(0)
        
        return depth_maps
    
    def _fallback_depth(self, images):
        """
        Fallback depth estimation using simple heuristics
        """
        if isinstance(images, torch.Tensor):
            B, _, H, W = images.shape if images.dim() == 4 else (1, *images.shape)
            depth = torch.ones(B, H, W, device=images.device) * 5.0  # Default depth = 5m
        else:
            if images.ndim == 4:
                B, H, W = images.shape[0], images.shape[1], images.shape[2]
                depth = np.ones((B, H, W), dtype=np.float32) * 5.0
            else:
                H, W = images.shape[:2]
                depth = np.ones((H, W), dtype=np.float32) * 5.0
        
        return depth


def load_depth_anything(checkpoint_path='pretrained/depth_anything_vitl14.pth', 
                       encoder='vitl', device='cuda'):
    """
    Load Depth Anything model
    
    Args:
        checkpoint_path: Path to model checkpoint
        encoder: Encoder type ('vits', 'vitb', 'vitl')
        device: Device to load model on
    
    Returns:
        model: DepthAnything model
    """
    model = DepthAnything(checkpoint_path, encoder, device)
    return model