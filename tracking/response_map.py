import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter


def compute_response_map(features, template, method='correlation'):
    """
    Compute response map between features and template
    
    Args:
        features: (D, H, W) or (B, D, H, W) feature map
        template: (D, H_t, W_t) template features
        method: 'correlation' or 'cosine'
    
    Returns:
        response_map: (H, W) or (B, H, W) response map
    """
    if isinstance(features, np.ndarray):
        features = torch.from_numpy(features)
    if isinstance(template, np.ndarray):
        template = torch.from_numpy(template)
    
    batch_mode = features.dim() == 4
    if not batch_mode:
        features = features.unsqueeze(0)
    
    B, D, H, W = features.shape
    
    # Normalize features
    features_norm = F.normalize(features.view(B, D, -1), p=2, dim=1).view(B, D, H, W)
    template_norm = F.normalize(template.view(D, -1), p=2, dim=1).view(D, template.shape[1], template.shape[2])
    
    if method == 'correlation':
        # Compute correlation using convolution
        response = F.conv2d(
            features_norm,
            template_norm.unsqueeze(0),
            padding=(template.shape[1]//2, template.shape[2]//2)
        )
    elif method == 'cosine':
        # Compute cosine similarity at each position
        template_flat = template_norm.view(D, -1).mean(dim=1, keepdim=True)  # (D, 1)
        features_flat = features_norm.view(B, D, H*W)  # (B, D, H*W)
        
        response = torch.matmul(template_flat.T, features_flat).view(B, 1, H, W)
    else:
        raise ValueError(f"Unknown method: {method}")
    
    response = response.squeeze(1)  # (B, H, W)
    
    if not batch_mode:
        response = response.squeeze(0)
    
    return response


def detect_peaks(response_map, num_peaks=5, min_distance=10, threshold=0.1):
    """
    Detect peaks in response map
    
    Args:
        response_map: (H, W) response map
        num_peaks: Maximum number of peaks to detect
        min_distance: Minimum distance between peaks (in pixels)
        threshold: Minimum response threshold (relative to max)
    
    Returns:
        peaks: List of (y, x, score) tuples
    """
    if isinstance(response_map, torch.Tensor):
        response_map = response_map.cpu().numpy()
    
    H, W = response_map.shape
    
    # Find local maxima
    local_max = maximum_filter(response_map, size=min_distance)
    peaks_mask = (response_map == local_max) & (response_map > threshold * response_map.max())
    
    # Get peak coordinates and scores
    peak_coords = np.argwhere(peaks_mask)
    peak_scores = response_map[peaks_mask]
    
    # Sort by score
    sorted_indices = np.argsort(peak_scores)[::-1]
    peak_coords = peak_coords[sorted_indices]
    peak_scores = peak_scores[sorted_indices]
    
    # Keep top-k peaks
    peaks = []
    for i in range(min(num_peaks, len(peak_coords))):
        y, x = peak_coords[i]
        score = peak_scores[i]
        peaks.append((y, x, score))
    
    return peaks


def apply_spatial_penalty(response_map, center_pos, sigma=None):
    """
    Apply spatial penalty based on distance from center
    
    Args:
        response_map: (H, W) response map
        center_pos: (y, x) center position
        sigma: Standard deviation for Gaussian penalty (default: H/4)
    
    Returns:
        weighted_response: (H, W) weighted response map
    """
    if isinstance(response_map, torch.Tensor):
        H, W = response_map.shape
        device = response_map.device
        
        if sigma is None:
            sigma = H / 4.0
        
        cy, cx = center_pos
        
        y, x = torch.meshgrid(torch.arange(H, device=device), 
                             torch.arange(W, device=device), 
                             indexing='ij')
        
        penalty = torch.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))
        weighted_response = response_map * penalty
    else:
        H, W = response_map.shape
        
        if sigma is None:
            sigma = H / 4.0
        
        cy, cx = center_pos
        
        y, x = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        
        penalty = np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * sigma**2))
        weighted_response = response_map * penalty
    
    return weighted_response


def interpolate_response(response_map, position):
    """
    Bilinear interpolation of response at sub-pixel position
    
    Args:
        response_map: (H, W) response map
        position: (y, x) sub-pixel position
    
    Returns:
        value: Interpolated response value
    """
    if isinstance(response_map, torch.Tensor):
        response_map = response_map.cpu().numpy()
    
    H, W = response_map.shape
    y, x = position
    
    # Clip to valid range
    y = np.clip(y, 0, H - 1.001)
    x = np.clip(x, 0, W - 1.001)
    
    # Get integer and fractional parts
    y0 = int(np.floor(y))
    y1 = min(y0 + 1, H - 1)
    x0 = int(np.floor(x))
    x1 = min(x0 + 1, W - 1)
    
    wy = y - y0
    wx = x - x0
    
    # Bilinear interpolation
    value = (1 - wy) * (1 - wx) * response_map[y0, x0] + \
            (1 - wy) * wx * response_map[y0, x1] + \
            wy * (1 - wx) * response_map[y1, x0] + \
            wy * wx * response_map[y1, x1]
    
    return value


def smooth_response_map(response_map, kernel_size=5):
    """
    Smooth response map with Gaussian filter
    
    Args:
        response_map: (H, W) response map
        kernel_size: Size of Gaussian kernel
    
    Returns:
        smoothed: (H, W) smoothed response map
    """
    if isinstance(response_map, torch.Tensor):
        # Create Gaussian kernel
        sigma = kernel_size / 6.0
        x = torch.arange(kernel_size, dtype=torch.float32, device=response_map.device) - kernel_size // 2
        gauss_1d = torch.exp(-x**2 / (2 * sigma**2))
        gauss_1d = gauss_1d / gauss_1d.sum()
        
        gauss_2d = gauss_1d.unsqueeze(1) @ gauss_1d.unsqueeze(0)
        gauss_2d = gauss_2d.unsqueeze(0).unsqueeze(0)
        
        # Apply convolution
        response_padded = F.pad(response_map.unsqueeze(0).unsqueeze(0), 
                                (kernel_size//2, kernel_size//2, kernel_size//2, kernel_size//2),
                                mode='reflect')
        smoothed = F.conv2d(response_padded, gauss_2d).squeeze(0).squeeze(0)
    else:
        import cv2
        smoothed = cv2.GaussianBlur(response_map, (kernel_size, kernel_size), 0)
    
    return smoothed


def normalize_response_map(response_map, method='minmax'):
    """
    Normalize response map
    
    Args:
        response_map: (H, W) or (B, H, W) response map
        method: 'minmax' or 'zscore'
    
    Returns:
        normalized: Normalized response map
    """
    if isinstance(response_map, torch.Tensor):
        if method == 'minmax':
            min_val = response_map.min()
            max_val = response_map.max()
            normalized = (response_map - min_val) / (max_val - min_val + 1e-8)
        elif method == 'zscore':
            mean = response_map.mean()
            std = response_map.std()
            normalized = (response_map - mean) / (std + 1e-8)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    else:
        if method == 'minmax':
            min_val = response_map.min()
            max_val = response_map.max()
            normalized = (response_map - min_val) / (max_val - min_val + 1e-8)
        elif method == 'zscore':
            mean = response_map.mean()
            std = response_map.std()
            normalized = (response_map - mean) / (std + 1e-8)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
    
    return normalized


def compute_response_peak_quality(response_map, peak_position, window_size=11):
    """
    Compute quality metrics for a peak in response map
    
    Args:
        response_map: (H, W) response map
        peak_position: (y, x) peak position
        window_size: Size of window around peak
    
    Returns:
        quality_metrics: dict with PSR, APCE, etc.
    """
    if isinstance(response_map, torch.Tensor):
        response_map = response_map.cpu().numpy()
    
    H, W = response_map.shape
    py, px = peak_position
    
    # Extract window around peak
    half_size = window_size // 2
    y1 = max(0, py - half_size)
    y2 = min(H, py + half_size + 1)
    x1 = max(0, px - half_size)
    x2 = min(W, px + half_size + 1)
    
    window = response_map[y1:y2, x1:x2]
    
    # Peak-to-Sidelobe Ratio (PSR)
    peak_value = response_map[py, px]
    mean_response = window.mean()
    std_response = window.std()
    psr = (peak_value - mean_response) / (std_response + 1e-8)
    
    # Average Peak-to-Correlation Energy (APCE)
    max_val = window.max()
    min_val = window.min()
    apce = (max_val - min_val)**2 / (window.var() + 1e-8)
    
    # Peak sharpness (second derivative)
    if py > 0 and py < H-1 and px > 0 and px < W-1:
        sharpness = abs(
            2*response_map[py, px] - 
            response_map[py-1, px] - response_map[py+1, px] - 
            response_map[py, px-1] - response_map[py, px+1]
        )
    else:
        sharpness = 0.0
    
    return {
        'psr': psr,
        'apce': apce,
        'sharpness': sharpness,
        'peak_value': peak_value,
        'mean_response': mean_response
    }