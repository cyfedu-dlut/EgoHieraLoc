import torch
import numpy as np
from utils.camera_utils import project_3d_to_2d
from utils.depth_utils import depth_to_pointcloud, pointcloud_to_depth


class VQ3DInference:
    """
    VQ3D Inference Module
    """
    
    def __init__(self, model, config, depth_model=None):
        self.model = model
        self.config = config
        self.device = next(model.parameters()).device
        self.depth_model = depth_model
    
    def run_vq3d_inference(self, query_image, search_images, depth_maps=None, camera_poses=None):
        """
        Run VQ3D inference
        
        Args:
            query_image: (3, H, W) - Query image
            search_images: (T, 3, H, W) - Video frames
            depth_maps: (T, H, W) - Depth maps for each frame (optional)
            camera_poses: dict with keys:
                - intrinsic: (3, 3) - Camera intrinsic matrix
                - extrinsic: (4, 4) - Camera extrinsic matrix (world to camera)
        
        Returns:
            predictions: dict with displacement, aggregated 3D, etc.
        """
        # Run VQ2D inference first
        vq2d_results = VQ2DInference(self.model, self.config).run_vq2d_inference(
            query_image, search_images
        )
        
        # If depth model provided, estimate depth
        if depth_maps is None and self.depth_model is not None:
            depth_maps = self._estimate_depth(search_images)
        
        # Ensure we have depth and camera poses
        if depth_maps is None or camera_poses is None:
            raise ValueError("Depth maps and camera poses are required for VQ3D")
        
        # Get predicted frame
        pred_frame_idx = vq2d_results['predicted_frame_idx']
        pred_frame = search_images[pred_frame_idx]
        pred_bbox = vq2d_results['predicted_bbox']
        
        # Back-project to 3D
        depth_map = depth_maps[pred_frame_idx]
        intrinsic = camera_poses['intrinsic']
        extrinsic = camera_poses['extrinsic']
        
        # Back-project bbox center to 3D
        cx, cy = pred_bbox[0], pred_bbox[1]
        point_3d = self._backproject_point(cx, cy, depth_map, intrinsic, extrinsic)
        
        # For simplicity, return the 3D point
        # In full implementation, we would aggregate over multiple frames
        return {
            'displacement': point_3d,  # Relative to query position
            'aggregated_3d': point_3d,
            'success': True
        }
    
    def _estimate_depth(self, images):
        """
        Estimate depth for a batch of images
        
        Args:
            images: (T, 3, H, W) - Video frames
        
        Returns:
            depth_maps: (T, H, W) - Estimated depth maps
        """
        if self.depth_model is None:
            return None
        
        depth_maps = []
        
        for image in images:
            depth_map = self.depth_model(image.unsqueeze(0))
            depth_maps.append(depth_map.squeeze(0))
        
        return torch.stack(depth_maps, dim=0)
    
    def _backproject_point(self, x, y, depth_map, intrinsic, extrinsic):
        """
        Back-project a 2D point to 3D
        
        Args:
            x, y: Pixel coordinates
            depth_map: (H, W) - Depth map
            intrinsic: (3, 3) - Camera intrinsic matrix
            extrinsic: (4, 4) - Camera extrinsic matrix (world to camera)
        
        Returns:
            point_3d: (3,) - 3D point in world coordinates
        """
        # Get depth at point
        depth = depth_map[int(y), int(x)]
        
        # Back-project to camera coordinates
        fx = intrinsic[0, 0]
        fy = intrinsic[1, 1]
        cx = intrinsic[0, 2]
        cy = intrinsic[1, 2]
        
        X_c = (x - cx) * depth / fx
        Y_c = (y - cy) * depth / fy
        Z_c = depth
        
        point_camera = np.array([X_c, Y_c, Z_c, 1.0])
        
        # Transform to world coordinates
        point_world = np.linalg.inv(extrinsic) @ point_camera
        point_world = point_world[:3] / point_world[3]
        
        return point_world