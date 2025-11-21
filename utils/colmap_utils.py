import numpy as np
import struct
import os


def read_cameras_binary(path_to_model_file):
    """
    Read COLMAP cameras.bin file
    
    Args:
        path_to_model_file: Path to cameras.bin
    
    Returns:
        cameras: dict of camera parameters
    """
    cameras = {}
    
    with open(path_to_model_file, "rb") as fid:
        num_cameras = struct.unpack('Q', fid.read(8))[0]
        
        for _ in range(num_cameras):
            camera_properties = struct.unpack('iiQQ', fid.read(24))
            camera_id = camera_properties[0]
            model_id = camera_properties[1]
            width = camera_properties[2]
            height = camera_properties[3]
            
            num_params = 4  # Assume PINHOLE model
            params = struct.unpack('d' * num_params, fid.read(8 * num_params))
            
            cameras[camera_id] = {
                'model': 'PINHOLE',
                'width': width,
                'height': height,
                'params': params  # [fx, fy, cx, cy]
            }
    
    return cameras


def read_images_binary(path_to_model_file):
    """
    Read COLMAP images.bin file
    
    Args:
        path_to_model_file: Path to images.bin
    
    Returns:
        images: dict of image poses
    """
    images = {}
    
    with open(path_to_model_file, "rb") as fid:
        num_images = struct.unpack('Q', fid.read(8))[0]
        
        for _ in range(num_images):
            image_id = struct.unpack('i', fid.read(4))[0]
            qvec = struct.unpack('dddd', fid.read(32))  # Quaternion
            tvec = struct.unpack('ddd', fid.read(24))   # Translation
            camera_id = struct.unpack('i', fid.read(4))[0]
            
            # Read image name
            image_name = ""
            while True:
                char = fid.read(1)
                if char == b'\x00':
                    break
                image_name += char.decode('utf-8')
            
            # Read 2D points
            num_points2D = struct.unpack('Q', fid.read(8))[0]
            points2D = []
            for _ in range(num_points2D):
                x, y = struct.unpack('dd', fid.read(16))
                point3D_id = struct.unpack('Q', fid.read(8))[0]
                points2D.append((x, y, point3D_id))
            
            images[image_id] = {
                'qvec': qvec,
                'tvec': tvec,
                'camera_id': camera_id,
                'name': image_name,
                'points2D': points2D
            }
    
    return images


def read_points3D_binary(path_to_model_file):
    """
    Read COLMAP points3D.bin file
    
    Args:
        path_to_model_file: Path to points3D.bin
    
    Returns:
        points3D: dict of 3D points
    """
    points3D = {}
    
    with open(path_to_model_file, "rb") as fid:
        num_points = struct.unpack('Q', fid.read(8))[0]
        
        for _ in range(num_points):
            point3D_id = struct.unpack('Q', fid.read(8))[0]
            xyz = struct.unpack('ddd', fid.read(24))
            rgb = struct.unpack('BBB', fid.read(3))
            error = struct.unpack('d', fid.read(8))[0]
            
            # Read track
            track_length = struct.unpack('Q', fid.read(8))[0]
            track = []
            for _ in range(track_length):
                image_id = struct.unpack('i', fid.read(4))[0]
                point2D_idx = struct.unpack('i', fid.read(4))[0]
                track.append((image_id, point2D_idx))
            
            points3D[point3D_id] = {
                'xyz': xyz,
                'rgb': rgb,
                'error': error,
                'track': track
            }
    
    return points3D


def parse_colmap_cameras(cameras_dict):
    """
    Parse COLMAP cameras to intrinsic matrices
    
    Args:
        cameras_dict: Output from read_cameras_binary
    
    Returns:
        intrinsics: dict of (3, 3) intrinsic matrices
    """
    intrinsics = {}
    
    for camera_id, camera in cameras_dict.items():
        fx, fy, cx, cy = camera['params']
        
        K = np.array([
            [fx,  0, cx],
            [ 0, fy, cy],
            [ 0,  0,  1]
        ], dtype=np.float32)
        
        intrinsics[camera_id] = K
    
    return intrinsics


def parse_colmap_images(images_dict):
    """
    Parse COLMAP images to extrinsic matrices
    
    Args:
        images_dict: Output from read_images_binary
    
    Returns:
        extrinsics: dict of (4, 4) extrinsic matrices
    """
    extrinsics = {}
    
    for image_id, image in images_dict.items():
        qvec = np.array(image['qvec'])
        tvec = np.array(image['tvec'])
        
        # Convert quaternion to rotation matrix
        R = qvec_to_rotmat(qvec)
        
        # Build extrinsic matrix
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        T[:3, 3] = tvec
        
        extrinsics[image_id] = T
    
    return extrinsics


def qvec_to_rotmat(qvec):
    """
    Convert quaternion to rotation matrix
    
    Args:
        qvec: (4,) quaternion [w, x, y, z]
    
    Returns:
        R: (3, 3) rotation matrix
    """
    w, x, y, z = qvec
    
    R = np.array([
        [1 - 2*y*y - 2*z*z,     2*x*y - 2*w*z,     2*x*z + 2*w*y],
        [    2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z,     2*y*z - 2*w*x],
        [    2*x*z - 2*w*y,     2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
    ], dtype=np.float32)
    
    return R


def save_colmap_poses(images_dict, output_file):
    """
    Save COLMAP poses to text file
    
    Args:
        images_dict: Output from read_images_binary
        output_file: Path to output text file
    """
    with open(output_file, 'w') as f:
        f.write("# Image poses from COLMAP\n")
        f.write("# image_id qw qx qy qz tx ty tz camera_id image_name\n")
        
        for image_id, image in sorted(images_dict.items()):
            qvec = image['qvec']
            tvec = image['tvec']
            camera_id = image['camera_id']
            name = image['name']
            
            f.write(f"{image_id} {qvec[0]} {qvec[1]} {qvec[2]} {qvec[3]} ")
            f.write(f"{tvec[0]} {tvec[1]} {tvec[2]} {camera_id} {name}\n")
    
    print(f"Saved COLMAP poses to {output_file}")