import numpy as np
from scipy.spatial.transform import Rotation


def align_poses(src_poses, tgt_poses):
    """
    Align source poses to target poses using Procrustes analysis
    
    Args:
        src_poses: List of (4, 4) source pose matrices
        tgt_poses: List of (4, 4) target pose matrices
    
    Returns:
        aligned_poses: List of (4, 4) aligned pose matrices
        transform: (4, 4) alignment transformation
    """
    # Extract positions
    src_positions = np.array([pose[:3, 3] for pose in src_poses])
    tgt_positions = np.array([pose[:3, 3] for pose in tgt_poses])
    
    # Compute centroids
    src_centroid = src_positions.mean(axis=0)
    tgt_centroid = tgt_positions.mean(axis=0)
    
    # Center the point sets
    src_centered = src_positions - src_centroid
    tgt_centered = tgt_positions - tgt_centroid
    
    # Compute optimal rotation using SVD
    H = src_centered.T @ tgt_centered
    U, S, Vt = np.linalg.svd(H)
    R_optimal = Vt.T @ U.T
    
    # Handle reflection case
    if np.linalg.det(R_optimal) < 0:
        Vt[-1, :] *= -1
        R_optimal = Vt.T @ U.T
    
    # Compute optimal translation
    t_optimal = tgt_centroid - R_optimal @ src_centroid
    
    # Build transformation matrix
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = R_optimal
    transform[:3, 3] = t_optimal
    
    # Apply transformation to all poses
    aligned_poses = []
    for pose in src_poses:
        aligned_pose = transform @ pose
        aligned_poses.append(aligned_pose)
    
    return aligned_poses, transform


def compute_pose_error(pred_pose, gt_pose):
    """
    Compute pose error (rotation and translation)
    
    Args:
        pred_pose: (4, 4) predicted pose
        gt_pose: (4, 4) ground truth pose
    
    Returns:
        rotation_error: Rotation error in degrees
        translation_error: Translation error (Euclidean distance)
    """
    # Extract rotation and translation
    R_pred = pred_pose[:3, :3]
    t_pred = pred_pose[:3, 3]
    
    R_gt = gt_pose[:3, :3]
    t_gt = gt_pose[:3, 3]
    
    # Rotation error
    R_error = R_gt.T @ R_pred
    rotation_error = np.arccos((np.trace(R_error) - 1) / 2) * 180 / np.pi
    
    # Translation error
    translation_error = np.linalg.norm(t_pred - t_gt)
    
    return rotation_error, translation_error


def interpolate_poses(pose1, pose2, alpha):
    """
    Interpolate between two poses
    
    Args:
        pose1, pose2: (4, 4) pose matrices
        alpha: Interpolation factor [0, 1]
    
    Returns:
        interpolated_pose: (4, 4) interpolated pose
    """
    # Extract rotation and translation
    R1 = pose1[:3, :3]
    t1 = pose1[:3, 3]
    
    R2 = pose2[:3, :3]
    t2 = pose2[:3, 3]
    
    # Interpolate rotation using SLERP
    rot1 = Rotation.from_matrix(R1)
    rot2 = Rotation.from_matrix(R2)
    
    slerp = Rotation.from_quat([
        rot1.as_quat() * (1 - alpha) + rot2.as_quat() * alpha
    ])
    R_interp = slerp.as_matrix()[0]
    
    # Interpolate translation linearly
    t_interp = t1 * (1 - alpha) + t2 * alpha
    
    # Build interpolated pose
    pose_interp = np.eye(4, dtype=np.float32)
    pose_interp[:3, :3] = R_interp
    pose_interp[:3, 3] = t_interp
    
    return pose_interp