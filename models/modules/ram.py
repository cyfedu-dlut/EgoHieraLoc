import torch
import torch.nn as nn
import torch.nn.functional as F


class RegionalAdaptationModule(nn.Module):
    """
    Regional Adaptation Module (RAM)
    
    Multi-scale feature refinement with cross-attention
    Mimics IT/PFC cortical processing
    Paper Section III-C
    """
    
    def __init__(self, in_channels=[64, 128, 320, 512], num_stages=4, 
                 num_heads=4, use_pe=True, dropout=0.1):
        """
        Args:
            in_channels: List of input channels from backbone stages
            num_stages: Number of pyramid stages
            num_heads: Number of attention heads
            use_pe: Whether to use positional encoding
            dropout: Dropout rate
        """
        super(RegionalAdaptationModule, self).__init__()
        self.num_stages = num_stages
        self.in_channels = in_channels
        self.use_pe = use_pe
        
        # Feature dimension alignment
        self.feature_dim = 256
        
        # Project different stages to same dimension
        self.stage_projectors = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_ch, self.feature_dim, 1),
                nn.BatchNorm2d(self.feature_dim),
                nn.ReLU(inplace=True)
            ) for in_ch in in_channels
        ])
        
        # Cross-attention modules for each stage
        self.cross_attentions = nn.ModuleList([
            CrossAttentionBlock(self.feature_dim, num_heads, dropout)
            for _ in range(num_stages)
        ])
        
        # Fusion layers
        self.fusion_conv = nn.Sequential(
            nn.Conv2d(self.feature_dim * num_stages, self.feature_dim, 3, padding=1),
            nn.BatchNorm2d(self.feature_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.feature_dim, self.feature_dim, 3, padding=1),
            nn.BatchNorm2d(self.feature_dim),
            nn.ReLU(inplace=True)
        )
        
        # Segmentation head
        self.seg_head = nn.Sequential(
            nn.Conv2d(self.feature_dim, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1),
            nn.Sigmoid()
        )
        
        # Confidence estimation head
        self.confidence_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(self.feature_dim, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
    def forward(self, concatenated_features, multiscale_features):
        """
        Args:
            concatenated_features: (B, 4, H, W) - Concatenated DPM + QAM features
            multiscale_features: List of (B, C_i, H_i, W_i) from backbone
        
        Returns:
            output: dict containing
                - segmentation_mask: (B, 1, H, W)
                - confidence_score: (B,)
        """
        B, _, H_input, W_input = concatenated_features.shape
        
        # Process multi-scale features
        refined_features = []
        
        for i, (projector, attention, feat) in enumerate(zip(
            self.stage_projectors, self.cross_attentions, multiscale_features
        )):
            # Project to common dimension
            projected_feat = projector(feat)  # (B, D, H_i, W_i)
            
            # Resize to target size
            _, _, H_i, W_i = projected_feat.shape
            target_size = (H_input, W_input)
            
            projected_feat_resized = F.interpolate(
                projected_feat, size=target_size, mode='bilinear', align_corners=False
            )
            
            # Cross-attention with concatenated features
            refined_feat = attention(projected_feat_resized, concatenated_features)
            
            refined_features.append(refined_feat)
        
        # Concatenate all refined features
        concatenated = torch.cat(refined_features, dim=1)  # (B, D*num_stages, H, W)
        
        # Fusion
        fused_features = self.fusion_conv(concatenated)  # (B, D, H, W)
        
        # Generate segmentation mask
        segmentation_mask = self.seg_head(fused_features)  # (B, 1, H, W)
        
        # Estimate confidence score
        confidence_score = self.confidence_head(fused_features).squeeze(1)  # (B,)
        
        return {
            'segmentation_mask': segmentation_mask,
            'confidence_score': confidence_score,
            'fused_features': fused_features
        }


class CrossAttentionBlock(nn.Module):
    """Cross-attention block for feature refinement"""
    
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super(CrossAttentionBlock, self).__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        assert dim % num_heads == 0, "dim must be divisible by num_heads"
        
        self.q_proj = nn.Conv2d(dim, dim, 1)
        self.k_proj = nn.Conv2d(dim, dim, 1)
        self.v_proj = nn.Conv2d(dim, dim, 1)
        
        self.out_proj = nn.Conv2d(dim, dim, 1)
        
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        
        self.dropout = nn.Dropout(dropout)
        
        # Feedforward
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Conv2d(dim * 4, dim, 1),
            nn.Dropout(dropout)
        )
        
    def forward(self, query_feat, key_value_feat):
        """
        Args:
            query_feat: (B, D, H, W) - Query features from backbone stage
            key_value_feat: (B, D, H, W) - Key/Value features from concatenated maps
        
        Returns:
            output: (B, D, H, W) - Refined features
        """
        B, D, H, W = query_feat.shape
        
        # Generate Q, K, V
        Q = self.q_proj(query_feat)  # (B, D, H, W)
        K = self.k_proj(key_value_feat)  # (B, D, H, W)
        V = self.v_proj(key_value_feat)  # (B, D, H, W)
        
        # Reshape for multi-head attention
        Q = Q.view(B, self.num_heads, self.head_dim, H * W).permute(0, 1, 3, 2)  # (B, heads, HW, head_dim)
        K = K.view(B, self.num_heads, self.head_dim, H * W).permute(0, 1, 3, 2)  # (B, heads, HW, head_dim)
        V = V.view(B, self.num_heads, self.head_dim, H * W).permute(0, 1, 3, 2)  # (B, heads, HW, head_dim)
        
        # Compute attention
        scale = self.head_dim ** -0.5
        attn = torch.matmul(Q, K.transpose(-2, -1)) * scale  # (B, heads, HW, HW)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # Apply attention to values
        out = torch.matmul(attn, V)  # (B, heads, HW, head_dim)
        
        # Reshape back
        out = out.permute(0, 1, 3, 2).contiguous().view(B, D, H, W)
        out = self.out_proj(out)
        
        # Residual connection and normalization
        query_feat_norm = self.norm1(query_feat.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        out = query_feat + self.dropout(out)
        
        # Feedforward
        out_ffn = self.ffn(out)
        out = out + out_ffn
        
        return out