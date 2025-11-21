import subprocess
import os
import numpy as np
from ..utils.colmap_utils import (
    read_cameras_binary,
    read_images_binary,
    read_points3D_binary,
    parse_colmap_cameras,
    parse_colmap_images
)


class SfMPipeline:
    """
    Structure from Motion pipeline using COLMAP
    For camera pose estimation in VQ3D
    """
    
    def __init__(self, colmap_bin='colmap', workspace='./colmap_workspace'):
        """
        Args:
            colmap_bin: Path to COLMAP executable
            workspace: Working directory for COLMAP
        """
        self.colmap_bin = colmap_bin
        self.workspace = workspace
        
        # Create workspace directories
        os.makedirs(workspace, exist_ok=True)
        os.makedirs(os.path.join(workspace, 'images'), exist_ok=True)
        os.makedirs(os.path.join(workspace, 'database.db'), exist_ok=True)
        os.makedirs(os.path.join(workspace, 'sparse'), exist_ok=True)
        
    def run(self, image_dir, output_dir=None):
        """
        Run full SfM pipeline
        
        Args:
            image_dir: Directory containing input images
            output_dir: Output directory for results
        
        Returns:
            cameras: Camera intrinsics
            poses: Camera poses (extrinsics)
            points3D: 3D point cloud
        """
        if output_dir is None:
            output_dir = self.workspace
        
        print("Running COLMAP SfM pipeline...")
        
        # Step 1: Feature extraction
        print("Step 1/4: Feature extraction")
        self._feature_extraction(image_dir)
        
        # Step 2: Feature matching
        print("Step 2/4: Feature matching")
        self._feature_matching()
        
        # Step 3: Sparse reconstruction
        print("Step 3/4: Sparse reconstruction")
        self._sparse_reconstruction()
        
        # Step 4: Parse results
        print("Step 4/4: Parsing results")
        cameras, poses, points3D = self._parse_results()
        
        print("SfM pipeline completed successfully")
        
        return cameras, poses, points3D
    
    def _feature_extraction(self, image_dir):
        """Run COLMAP feature extraction"""
        database_path = os.path.join(self.workspace, 'database.db')
        
        cmd = [
            self.colmap_bin, 'feature_extractor',
            '--database_path', database_path,
            '--image_path', image_dir,
            '--ImageReader.single_camera', '1',
            '--ImageReader.camera_model', 'PINHOLE'
        ]
        
        subprocess.run(cmd, check=True)
    
    def _feature_matching(self):
        """Run COLMAP feature matching"""
        database_path = os.path.join(self.workspace, 'database.db')
        
        cmd = [
            self.colmap_bin, 'exhaustive_matcher',
            '--database_path', database_path
        ]
        
        subprocess.run(cmd, check=True)
    
    def _sparse_reconstruction(self):
        """Run COLMAP sparse reconstruction"""
        database_path = os.path.join(self.workspace, 'database.db')
        image_dir = os.path.join(self.workspace, 'images')
        output_dir = os.path.join(self.workspace, 'sparse')
        
        cmd = [
            self.colmap_bin, 'mapper',
            '--database_path', database_path,
            '--image_path', image_dir,
            '--output_path', output_dir
        ]
        
        subprocess.run(cmd, check=True)
    
    def _parse_results(self):
        """Parse COLMAP output"""
        sparse_dir = os.path.join(self.workspace, 'sparse', '0')
        
        # Read binary files
        cameras_file = os.path.join(sparse_dir, 'cameras.bin')
        images_file = os.path.join(sparse_dir, 'images.bin')
        points3D_file = os.path.join(sparse_dir, 'points3D.bin')
        
        cameras_dict = read_cameras_binary(cameras_file)
        images_dict = read_images_binary(images_file)
        points3D_dict = read_points3D_binary(points3D_file)
        
        # Parse to matrices
        cameras = parse_colmap_cameras(cameras_dict)
        poses = parse_colmap_images(images_dict)
        
        return cameras, poses, points3D_dict