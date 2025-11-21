import torch
import torch.nn as nn
import torch.nn.functional as F


class DiscriminativeParsingModule(nn.Module):
    """
    Discriminative Parsing Module (DPM)
    
    Mimics V1 simple cells for foreground/background discrimination
    Paper Section III-A
    """
    
    def __init__(self, feature_dim=256, K=3, stride=1, epsilon=1e-8):
        """
        Args:
            feature_dim: Feature dimension
            K: Number of top similar features to select
            stride: Stride for feature extraction
            epsilon: Small constant for numerical stability
        """
        super(DiscriminativeParsingModule, self).__init__()
        self.feature_dim = feature_dim
        self.K = K
        self.stride = stride
        self.epsilon = epsilon
        
    def forward(self, frame_features, query_obj_features, query_bg_features):
        """
        Args:
            frame_features: (B, D, H, W) - Frame features from backbone
            query_obj_features: List of (N_obj, D) - Query object features
            query_bg_features: List of (N_bg, D) - Query background features
        
        Returns:
            output: dict containing
                - foreground_map: (B, H, W) - Foreground likelihood map
                - background_map: (B, H, W) - Background likelihood map
                - likelihood_map: (B, 2, H, W) - Combined likelihood
        """
        B, D, H, W = frame_features.shape
        
        foreground_maps = []
        background_maps = []
        
        for b in range(B):
            frame_feat = frame_features[b]  # (D, H, W)
            obj_feat = query_obj_features[b]  # (N_obj, D)
            bg_feat = query_bg_features[b]  # (N_bg, D)
            
            # Compute foreground likelihood
            fg_map = self._compute_likelihood_map(frame_feat, obj_feat)  # (H, W)
            
            # Compute background likelihood
            bg_map = self._compute_likelihood_map(frame_feat, bg_feat)  # (H, W)
            
            foreground_maps.append(fg_map)
            background_maps.append(bg_map)
        
        foreground_map = torch.stack(foreground_maps, dim=0)  # (B, H, W)
        background_map = torch.stack(background_maps, dim=0)  # (B, H, W)
        
        # Combine into likelihood map
        likelihood_map = torch.stack([foreground_map, background_map], dim=1)  # (B, 2, H, W)
        
        # Normalize with softmax
        likelihood_map = F.softmax(likelihood_map, dim=1)
        
        return {
            'foreground_map': likelihood_map[:, 0],  # (B, H, W)
            'background_map': likelihood_map[:, 1],  # (B, H, W)
            'likelihood_map': likelihood_map  # (B, 2, H, W)
        }
    
    def _compute_likelihood_map(self, frame_features, template_features):
        """
        Compute likelihood map between frame and template features
        
        Args:
            frame_features: (D, H, W)
            template_features: (N, D)
        
        Returns:
            likelihood_map: (H, W)
        """
        D, H, W = frame_features.shape
        N = template_features.shape[0]
        
        # Reshape frame features to (H*W, D)
        frame_feat_flat = frame_features.view(D, -1).permute(1, 0)  # (H*W, D)
        
        # Normalize features
        frame_feat_norm = F.normalize(frame_feat_flat, p=2, dim=1)  # (H*W, D)
        template_feat_norm = F.normalize(template_features, p=2, dim=1)  # (N, D)
        
        # Compute cosine similarity: (H*W, N)
        similarity = torch.mm(frame_feat_norm, template_feat_norm.t())  # (H*W, N)
        
        # Select top-K similar features
        if N > self.K:
            topk_sim, topk_indices = torch.topk(similarity, self.K, dim=1)  # (H*W, K)
            likelihood_scores = topk_sim.mean(dim=1)  # (H*W,)
        else:
            likelihood_scores = similarity.mean(dim=1)  # (H*W,)
        
        # Reshape to spatial map
        likelihood_map = likelihood_scores.view(H, W)
        
        # Apply ReLU to ensure non-negative
        likelihood_map = F.relu(likelihood_map)
        
        return likelihood_map