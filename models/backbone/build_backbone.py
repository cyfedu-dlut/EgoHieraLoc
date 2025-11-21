import torch
from .pvt import (
    pvt_v2_b0, pvt_v2_b1, pvt_v2_b2, pvt_v2_b3, pvt_v2_b4, pvt_v2_b5
)


def build_pvt_backbone(model_name='pvt_v2_b2', pretrained=True, freeze_weights=False):
    """
    Build PVT backbone
    
    Args:
        model_name: Name of PVT model variant
        pretrained: Whether to load pretrained weights
        freeze_weights: Whether to freeze backbone weights
    
    Returns:
        model: PVT backbone model
    """
    model_dict = {
        'pvt_v2_b0': pvt_v2_b0,
        'pvt_v2_b1': pvt_v2_b1,
        'pvt_v2_b2': pvt_v2_b2,
        'pvt_v2_b3': pvt_v2_b3,
        'pvt_v2_b4': pvt_v2_b4,
        'pvt_v2_b5': pvt_v2_b5,
    }
    
    if model_name not in model_dict:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(model_dict.keys())}")
    
    model = model_dict[model_name]()
    
    # Load pretrained weights if available
    if pretrained:
        try:
            checkpoint_path = f'pretrained/{model_name}.pth'
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            model.load_state_dict(checkpoint, strict=False)
            print(f"Loaded pretrained weights from {checkpoint_path}")
        except:
            print(f"Warning: Could not load pretrained weights for {model_name}")
    
    # Freeze weights if specified
    if freeze_weights:
        for param in model.parameters():
            param.requires_grad = False
        print(f"Frozen backbone weights")
    
    return model