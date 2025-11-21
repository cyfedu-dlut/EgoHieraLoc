import torch
import numpy as np
import cv2


def normalize_depth(depth, min_depth=0.0, max_depth=10.0):
    """
    Normalize depth map to [0, 1]
    
    Args:
        depth: (H, W) or (B, H, W) depth map
        min_depth: Minimum depth value
        max_depth: Maximum depth value
    
    Returns:
        normalized_depth: (H, W) or (B, H, W)
    """
    if isinstance(depth, torch.Tensor):
        depth_clipped = torch.clamp(depth, min_depth, max_depth)
        normalized = (depth_clipped - min_depth) / (max_depth - min_depth)
    else:
        depth_clipped = np.clip(depth, min_depth, max_depth)
        normalized = (depth_clipped - min_depth) / (max_depth - min_depth)
    
    return normalized


def depth_to_pointcloud(depth, intrinsics, extrinsics=None):
    """
    Convert depth map to 3D point cloud
    
    Args:
        depth: (H, W) depth map
        intrinsics: (3, 3) camera intrinsic matrix
        extrinsics: (4, 4) camera extrinsic matrix (optional)
    
    Returns:
        points: (N, 3) 3D points in camera or world coordinates
    """
    H, W = depth.shape
    
    # Create pixel coordinates
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    u = u.flatten()
    v = v.flatten()
    depth_flat = depth.flatten()
    
    # Filter valid depths
    valid_mask = depth_flat > 0
    u = u[valid_mask]
    v = v[valid_mask]
    depth_flat = depth_flat[valid_mask]
    
    # Back-project to 3D
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]
    
    x = (u - cx) * depth_flat / fx
    y = (v - cy) * depth_flat / fy
    z = depth_flat
    
    points = np.stack([x, y, z], axis=1)  # (N, 3)
    
    # Transform to world coordinates if extrinsics provided
    if extrinsics is not None:
        # Convert to homogeneous coordinates
        points_hom = np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)
        # Apply transformation
        points_world = (extrinsics @ points_hom.T).T
        points = points_world[:, :3]
    
    return points


def pointcloud_to_depth(points, intrinsics, image_shape):
    """
    Project 3D point cloud to depth map
    
    Args:
        points: (N, 3) 3D points in camera coordinates
        intrinsics: (3, 3) camera intrinsic matrix
        image_shape: (H, W)
    
    Returns:
        depth: (H, W) depth map
    """
    H, W = image_shape
    
    # Project to image plane
    fx = intrinsics[0, 0]
    fy = intrinsics[1, 1]
    cx = intrinsics[0, 2]
    cy = intrinsics[1, 2]
    
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    
    u = (fx * x / z + cx).astype(int)
    v = (fy * y / z + cy).astype(int)
    
    # Filter valid projections
    valid_mask = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (z > 0)
    u = u[valid_mask]
    v = v[valid_mask]
    z = z[valid_mask]
    
    # Create depth map
    depth = np.zeros((H, W), dtype=np.float32)
    
    # Handle multiple points projecting to same pixel (keep closest)
    for i in range(len(u)):
        if depth[v[i], u[i]] == 0 or z[i] < depth[v[i], u[i]]:
            depth[v[i], u[i]] = z[i]
    
    return depth


def align_depth_to_rgb(depth, rgb_shape):
    """
    Align depth map to RGB image size
    
    Args:
        depth: (H_d, W_d) depth map
        rgb_shape: (H_rgb, W_rgb)
    
    Returns:
        aligned_depth: (H_rgb, W_rgb)
    """
    H_rgb, W_rgb = rgb_shape
    
    if isinstance(depth, torch.Tensor):
        aligned = torch.nn.functional.interpolate(
            depth.unsqueeze(0).unsqueeze(0),
            size=(H_rgb, W_rgb),
            mode='bilinear',
            align_corners=False
        ).squeeze(0).squeeze(0)
    else:
        aligned = cv2.resize(depth, (W_rgb, H_rgb), interpolation=cv2.INTER_LINEAR)
    
    return aligned


def filter_depth_outliers(depth, max_depth=10.0, kernel_size=5):
    """
    Filter depth outliers using median filtering
    
    Args:
        depth: (H, W) depth map
        max_depth: Maximum valid depth
        kernel_size: Median filter kernel size
    
    Returns:
        filtered_depth: (H, W)
    """
    # Clip to max depth
    depth_clipped = np.clip(depth, 0, max_depth)
    
    # Median filter
    filtered = cv2.medianBlur(depth_clipped.astype(np.float32), kernel_size)
    
    return filtered


def inpaint_depth(depth, mask=None):
    """
    Inpaint missing depth values
    
    Args:
        depth: (H, W) depth map with zeros for missing values
        mask: (H, W) binary mask of invalid pixels (optional)
    
    Returns:
        inpainted_depth: (H, W)
    """
    if mask is None:
        mask = (depth == 0).astype(np.uint8)
    
    # Convert to uint8 for inpainting
    depth_normalized = (depth * 255 / depth.max()).astype(np.uint8)
    
    # Inpaint
    inpainted = cv2.inpaint(depth_normalized, mask, 3, cv2.INPAINT_TELEA)
    
    # Convert back to original scale
    inpainted_depth = inpainted.astype(np.float32) * depth.max() / 255.0
    
    return inpainted_depth