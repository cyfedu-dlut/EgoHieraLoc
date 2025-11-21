import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class QueryAwareModule(nn.Module):
    """
    Query-Aware Module (QAM)
    
    Integrates DCF tracking with deformable peak candidates
    Mimics V4/MT cortical processing
    Paper Section III-B
    """
    
    def __init__(self, feature_dim=256, lambda_reg=0.01, alpha=1.0, 
                 gamma=0.4, eta=0.7, lambda_e=0.5, top_k_candidates=5):
        """
        Args:
            feature_dim: Feature dimension
            lambda_reg: DCF regularization parameter
            alpha: Spatial penalty weight
            gamma: Temporal consistency weight
            eta: Confidence weighting factor
            lambda_e: Elastic deformation constraint
            top_k_candidates: Number of candidate peaks
        """
        super(QueryAwareModule, self).__init__()
        self.feature_dim = feature_dim
        self.lambda_reg = lambda_reg
        self.alpha = alpha
        self.gamma = gamma
        self.eta = eta
        self.lambda_e = lambda_e
        self.top_k_candidates = top_k_candidates
        
        # DCF filter (learned or initialized)
        self.dcf_filter = None
        
    def forward(self, frame_features, query_features, foreground_map, prev_position=None):
        """
        Args:
            frame_features: (B, D, H, W) - Current frame features
            query_features: (B, D, H', W') - Query features
            foreground_map: (B, H, W) - Foreground likelihood from DPM
            prev_position: Previous frame's refined position (for temporal consistency)
        
        Returns:
            output: dict containing
                - response_map: (B, H, W) - DCF response map
                - refined_position: List of (y, x) tuples
                - candidate_peak: Top-K candidate positions
                - confidence: Confidence score
        """
        B, D, H, W = frame_features.shape
        
        response_maps = []
        refined_positions = []
        candidate_peaks_list = []
        
        for b in range(B):
            frame_feat = frame_features[b]  # (D, H, W)
            query_feat = query_features[b]  # (D, H', W')
            fg_map = foreground_map[b]  # (H, W)
            
            # Step 1: Compute DCF response
            response_map = self._compute_dcf_response(frame_feat, query_feat)  # (H, W)
            
            # Step 2: Modulate with foreground map
            modulated_response = response_map * fg_map
            
            # Step 3: Apply spatial penalty
            if prev_position is not None and len(prev_position) > b:
                prev_pos = prev_position[b]
                spatial_penalty = self._compute_spatial_penalty(H, W, prev_pos)
                modulated_response = modulated_response * spatial_penalty
            
            # Step 4: Detect candidate peaks
            candidate_peaks = self._detect_candidate_peaks(modulated_response, self.top_k_candidates)
            
            # Step 5: Deformable peak selection with elastic constraint
            refined_pos = self._deformable_peak_selection(
                modulated_response, 
                candidate_peaks,
                prev_position[b] if prev_position is not None and len(prev_position) > b else None
            )
            
            response_maps.append(modulated_response)
            refined_positions.append(refined_pos)
            candidate_peaks_list.append(candidate_peaks)
        
        response_map_batch = torch.stack(response_maps, dim=0)  # (B, H, W)
        
        return {
            'response_map': response_map_batch,
            'refined_position': refined_positions,
            'candidate_peak': candidate_peaks_list
        }
    
    def _compute_dcf_response(self, frame_features, query_features):
        """
        Compute DCF correlation response
        
        Args:
            frame_features: (D, H, W)
            query_features: (D, H', W')
        
        Returns:
            response_map: (H, W)
        """
        # Resize query features to match frame size
        D, H, W = frame_features.shape
        query_resized = F.interpolate(
            query_features.unsqueeze(0), 
            size=(H, W), 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)  # (D, H, W)
        
        # Normalize features
        frame_norm = F.normalize(frame_features.view(D, -1), p=2, dim=0).view(D, H, W)
        query_norm = F.normalize(query_resized.view(D, -1), p=2, dim=0).view(D, H, W)
        
        # Compute correlation in frequency domain (DCF)
        # For simplicity, use spatial correlation here
        response_map = (frame_norm * query_norm).sum(dim=0)  # (H, W)
        
        # Apply Gaussian weighting (simulating DCF output)
        response_map = self._apply_gaussian_weighting(response_map)
        
        return response_map
    
    def _apply_gaussian_weighting(self, response_map):
        """Apply Gaussian weighting to response map"""
        H, W = response_map.shape
        
        # Create Gaussian kernel
        sigma = min(H, W) * 0.1
        y, x = torch.meshgrid(torch.arange(H, device=response_map.device), 
                             torch.arange(W, device=response_map.device), indexing='ij')
        center_y, center_x = H // 2, W // 2
        
        gaussian = torch.exp(-((x - center_x)**2 + (y - center_y)**2) / (2 * sigma**2))
        
        # Weight response map
        weighted_response = response_map * gaussian
        
        return weighted_response
    
    def _compute_spatial_penalty(self, H, W, prev_position):
        """
        Compute spatial penalty based on previous position
        
        Args:
            H, W: Height and width
            prev_position: (y, x) tuple
        
        Returns:
            penalty_map: (H, W)
        """
        prev_y, prev_x = prev_position
        
        # Create coordinate grids
        y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        y = y.float().to(prev_y.device if torch.is_tensor(prev_y) else 'cpu')
        x = x.float().to(prev_x.device if torch.is_tensor(prev_x) else 'cpu')
        
        if torch.is_tensor(prev_y):
            prev_y = prev_y.item()
        if torch.is_tensor(prev_x):
            prev_x = prev_x.item()
        
        # Compute distance from previous position
        dist = torch.sqrt((x - prev_x)**2 + (y - prev_y)**2)
        
        # Gaussian penalty (closer to previous position = higher weight)
        sigma = min(H, W) * 0.2
        penalty_map = torch.exp(-self.alpha * dist**2 / (2 * sigma**2))
        
        return penalty_map
    
    def _detect_candidate_peaks(self, response_map, top_k):
        """
        Detect top-K candidate peaks in response map
        
        Args:
            response_map: (H, W)
            top_k: Number of peaks to detect
        
        Returns:
            candidate_peaks: List of (y, x, score) tuples
        """
        H, W = response_map.shape
        
        # Flatten and get top-K values
        response_flat = response_map.view(-1)
        topk_values, topk_indices = torch.topk(response_flat, min(top_k, H*W))
        
        # Convert to (y, x) coordinates
        candidate_peaks = []
        for i in range(len(topk_indices)):
            idx = topk_indices[i].item()
            y = idx // W
            x = idx % W
            score = topk_values[i].item()
            candidate_peaks.append((y, x, score))
        
        return candidate_peaks
    
    def _deformable_peak_selection(self, response_map, candidate_peaks, prev_position):
        """
        Select best peak using deformable model with elastic constraint
        
        Args:
            response_map: (H, W)
            candidate_peaks: List of (y, x, score) tuples
            prev_position: Previous position (y, x) or None
        
        Returns:
            refined_position: (y, x) tuple
        """
        if len(candidate_peaks) == 0:
            H, W = response_map.shape
            return (H // 2, W // 2)
        
        best_peak = candidate_peaks[0]
        best_score = -float('inf')
        
        for y, x, score in candidate_peaks:
            # Compute total score with elastic constraint
            total_score = score
            
            if prev_position is not None:
                prev_y, prev_x = prev_position
                if torch.is_tensor(prev_y):
                    prev_y = prev_y.item()
                if torch.is_tensor(prev_x):
                    prev_x = prev_x.item()
                
                # Elastic deformation penalty
                displacement = np.sqrt((x - prev_x)**2 + (y - prev_y)**2)
                elastic_penalty = self.lambda_e * displacement
                
                total_score = score - elastic_penalty
            
            if total_score > best_score:
                best_score = total_score
                best_peak = (y, x)
        
        return best_peak