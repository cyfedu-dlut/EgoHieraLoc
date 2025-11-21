import torch
import torch.nn as nn
import torch.nn.functional as F
from .backbone.build_backbone import build_pvt_backbone
from .modules.dpm import DiscriminativeParsingModule
from .modules.qam import QueryAwareModule
from .modules.ram import RegionalAdaptationModule
from .sam.sam_wrapper import SAMWrapper


class EgoHieraLoc(nn.Module):
    """
    EgoHieraLoc: Cortically Inspired Hierarchical Segmentation-Guided Framework
    for Egocentric Episodic Memory Localization
    
    Paper: EgoHieraLoc (IEEE TCSVT)
    """
    
    def __init__(self, config):
        super(EgoHieraLoc, self).__init__()
        self.config = config
        
        # Backbone: PVT (Pyramid Vision Transformer)
        self.backbone = build_pvt_backbone(
            model_name=config['backbone']['model_name'],
            pretrained=config['backbone']['pretrained'],
            freeze_weights=config['backbone']['freeze']
        )
        
        # SAM for query segmentation
        self.sam = SAMWrapper(
            model_type=config['sam']['model_type'],
            checkpoint_path=config['sam']['checkpoint_path']
        )
        
        # Three core modules
        self.dpm = DiscriminativeParsingModule(
            feature_dim=config['dpm']['feature_dim'],
            K=config['dpm']['top_k'],
            stride=config['dpm']['stride'],
            epsilon=config['dpm']['epsilon']
        )
        
        self.qam = QueryAwareModule(
            feature_dim=config['qam']['feature_dim'],
            lambda_reg=config['qam']['lambda_reg'],
            alpha=config['qam']['alpha'],
            gamma=config['qam']['gamma'],
            eta=config['qam']['eta'],
            lambda_e=config['qam']['lambda_e'],
            top_k_candidates=config['qam']['top_k']
        )
        
        self.ram = RegionalAdaptationModule(
            in_channels=config['ram']['in_channels'],
            num_stages=config['ram']['num_stages'],
            num_heads=config['ram']['num_heads'],
            use_pe=config['ram']['use_pe']
        )
        
        # Feature dimension alignment
        backbone_out_dim = config['backbone']['out_channels'][-1]
        feature_dim = config['feature_dim']
        
        self.feature_projector = nn.Sequential(
            nn.Conv2d(backbone_out_dim, feature_dim, 1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, query_image, search_images, mode='train'):
        """
        Args:
            query_image: (B, 3, H, W) - Query image
            search_images: (B, T, 3, H, W) - Video frames
            mode: 'train' or 'inference'
        
        Returns:
            outputs: dict containing predictions
        """
        batch_size = query_image.shape[0]
        num_frames = search_images.shape[1]
        
        # Step 1: Extract query features and generate segmentation mask
        query_mask = self.sam.segment(query_image)  # (B, H, W)
        query_features_multiscale = self.backbone(query_image)
        query_features = query_features_multiscale[-1]  # Use last stage
        query_features = self.feature_projector(query_features)  # (B, D, H', W')
        
        # Step 2: Extract query-specific features using DPM
        query_obj_features, query_bg_features = self._extract_masked_features(
            query_features, query_mask
        )
        
        outputs = {
            'query_mask': query_mask,
            'frame_predictions': []
        }
        
        # Step 3: Process each video frame
        for t in range(num_frames):
            frame = search_images[:, t]  # (B, 3, H, W)
            
            prev_position = None
            if t > 0 and len(outputs['frame_predictions']) > 0:
                prev_position = outputs['frame_predictions'][-1]['refined_position']
            
            frame_output = self._process_frame(
                frame, 
                query_obj_features, 
                query_bg_features,
                query_features,
                prev_position=prev_position
            )
            outputs['frame_predictions'].append(frame_output)
        
        # Step 4: Aggregate temporal predictions
        outputs = self._aggregate_predictions(outputs, mode)
        
        return outputs
    
    def _extract_masked_features(self, features, mask):
        """
        Extract foreground and background features based on mask
        Args:
            features: (B, D, H, W)
            mask: (B, H_orig, W_orig)
        Returns:
            obj_features: List of object feature vectors (length B)
            bg_features: List of background feature vectors (length B)
        """
        B, D, H, W = features.shape
        
        # Resize mask to match feature dimensions
        mask_resized = F.interpolate(
            mask.unsqueeze(1).float(), 
            size=(H, W), 
            mode='bilinear', 
            align_corners=False
        ).squeeze(1)  # (B, H, W)
        
        # Threshold to binary
        mask_binary = (mask_resized > 0.5).float()
        
        obj_features = []
        bg_features = []
        
        for b in range(B):
            feat = features[b]  # (D, H, W)
            m = mask_binary[b]  # (H, W)
            
            # Extract object features
            obj_indices = torch.where(m > 0)
            if len(obj_indices[0]) > 0:
                obj_feat = feat[:, obj_indices[0], obj_indices[1]].permute(1, 0)  # (N_obj, D)
                obj_features.append(obj_feat)
            else:
                # Fallback: use center features
                obj_features.append(torch.zeros(1, D, device=features.device))
            
            # Extract background features
            bg_indices = torch.where(m == 0)
            if len(bg_indices[0]) > 0:
                bg_feat = feat[:, bg_indices[0], bg_indices[1]].permute(1, 0)  # (N_bg, D)
                bg_features.append(bg_feat)
            else:
                bg_features.append(torch.zeros(1, D, device=features.device))
        
        return obj_features, bg_features
    
    def _process_frame(self, frame, query_obj_features, query_bg_features, 
                      query_features, prev_position=None):
        """
        Process a single video frame
        
        Args:
            frame: (B, 3, H, W)
            query_obj_features: List of (N_obj, D)
            query_bg_features: List of (N_bg, D)
            query_features: (B, D, H', W')
            prev_position: Previous frame's refined position
        
        Returns:
            frame_output: dict with predictions for this frame
        """
        # Extract frame features
        frame_features_multiscale = self.backbone(frame)
        frame_features = frame_features_multiscale[-1]
        frame_features = self.feature_projector(frame_features)  # (B, D, H', W')
        
        # DPM: Generate foreground/background likelihood maps
        dpm_output = self.dpm(
            frame_features, 
            query_obj_features, 
            query_bg_features
        )
        foreground_map = dpm_output['foreground_map']  # (B, H, W)
        likelihood_map = dpm_output['likelihood_map']  # (B, 2, H, W)
        
        # QAM: Localize target with DCF and deformable modeling
        qam_output = self.qam(
            frame_features,
            query_features,
            foreground_map,
            prev_position=prev_position
        )
        response_map = qam_output['response_map']  # (B, H, W)
        refined_position = qam_output['refined_position']  # List of (y, x) tuples
        candidate_peak = qam_output['candidate_peak']
        
        # RAM: Refine segmentation with multi-scale features
        # Concatenate DPM and QAM outputs
        B, _, H_feat, W_feat = frame_features.shape
        
        # Ensure all maps have the same spatial size
        foreground_map_resized = F.interpolate(
            foreground_map.unsqueeze(1), 
            size=(H_feat, W_feat), 
            mode='bilinear', 
            align_corners=False
        )  # (B, 1, H', W')
        
        likelihood_map_resized = F.interpolate(
            likelihood_map, 
            size=(H_feat, W_feat), 
            mode='bilinear', 
            align_corners=False
        )  # (B, 2, H', W')
        
        response_map_resized = F.interpolate(
            response_map.unsqueeze(1), 
            size=(H_feat, W_feat), 
            mode='bilinear', 
            align_corners=False
        )  # (B, 1, H', W')
        
        concatenated_features = torch.cat([
            foreground_map_resized,
            likelihood_map_resized,
            response_map_resized
        ], dim=1)  # (B, 4, H', W')
        
        ram_output = self.ram(
            concatenated_features,
            frame_features_multiscale
        )
        
        segmentation_mask = ram_output['segmentation_mask']  # (B, 1, H, W)
        confidence_score = ram_output['confidence_score']  # (B,)
        
        return {
            'foreground_map': foreground_map,
            'likelihood_map': likelihood_map,
            'response_map': response_map,
            'refined_position': refined_position,
            'candidate_peak': candidate_peak,
            'segmentation_mask': segmentation_mask,
            'confidence_score': confidence_score
        }
    
    def _aggregate_predictions(self, outputs, mode):
        """
        Aggregate frame predictions and generate final output
        
        Args:
            outputs: dict with 'frame_predictions' list
            mode: 'train' or 'inference'
        
        Returns:
            outputs: Updated dict with final predictions
        """
        frame_predictions = outputs['frame_predictions']
        
        if len(frame_predictions) == 0:
            outputs['predicted_frame_idx'] = -1
            outputs['predicted_bbox'] = None
            outputs['predicted_mask'] = None
            outputs['confidence_scores'] = torch.tensor([])
            return outputs
        
        # Extract confidence scores
        confidence_scores = torch.stack([
            pred['confidence_score'] for pred in frame_predictions
        ], dim=1)  # (B, T)
        
        # Apply median filter (window size = 5)
        confidence_scores_filtered = self._median_filter_batch(
            confidence_scores, window_size=5
        )
        
        # Process each sample in batch
        batch_size = confidence_scores.shape[0]
        predicted_frame_indices = []
        predicted_bboxes = []
        predicted_masks = []
        
        for b in range(batch_size):
            conf_scores = confidence_scores_filtered[b]  # (T,)
            
            # Peak detection
            max_peak = conf_scores.max()
            threshold = 0.8 * max_peak
            
            # Find last valid interval
            valid_indices = torch.where(conf_scores > threshold)[0]
            
            if len(valid_indices) > 0:
                last_frame_idx = valid_indices[-1].item()
                predicted_frame_indices.append(last_frame_idx)
                
                # Extract bbox and mask from predicted frame
                pred_mask = frame_predictions[last_frame_idx]['segmentation_mask'][b]  # (1, H, W)
                bbox = self._mask_to_bbox(pred_mask)
                
                predicted_bboxes.append(bbox)
                predicted_masks.append(pred_mask)
            else:
                predicted_frame_indices.append(-1)
                predicted_bboxes.append(None)
                predicted_masks.append(None)
        
        outputs['predicted_frame_idx'] = predicted_frame_indices[0] if batch_size == 1 else predicted_frame_indices
        outputs['predicted_bbox'] = predicted_bboxes[0] if batch_size == 1 else predicted_bboxes
        outputs['predicted_mask'] = predicted_masks[0] if batch_size == 1 else predicted_masks
        outputs['confidence_scores'] = confidence_scores_filtered
        
        return outputs
    
    def _median_filter_batch(self, tensor, window_size=5):
        """
        Apply median filter to batch of 1D tensors
        Args:
            tensor: (B, T)
            window_size: int
        Returns:
            filtered: (B, T)
        """
        B, T = tensor.shape
        padding = window_size // 2
        
        # Pad tensor
        padded = F.pad(tensor.unsqueeze(1), (padding, padding), mode='replicate')  # (B, 1, T+pad)
        
        # Unfold for sliding window
        unfolded = padded.unfold(2, window_size, 1)  # (B, 1, T, window_size)
        
        # Compute median
        filtered = unfolded.median(dim=-1)[0].squeeze(1)  # (B, T)
        
        return filtered
    
    def _mask_to_bbox(self, mask):
        """
        Convert segmentation mask to bounding box
        Args:
            mask: (1, H, W) or (H, W)
        Returns:
            bbox: torch.Tensor [cx, cy, w, h] or None
        """
        if mask.dim() == 3:
            mask = mask.squeeze(0)  # (H, W)
        
        # Threshold mask
        binary_mask = (mask > 0.5).float()
        
        # Find non-zero positions
        nonzero_indices = torch.nonzero(binary_mask, as_tuple=True)
        
        if len(nonzero_indices[0]) == 0:
            return None
        
        y_coords = nonzero_indices[0].float()
        x_coords = nonzero_indices[1].float()
        
        y_min = y_coords.min()
        y_max = y_coords.max()
        x_min = x_coords.min()
        x_max = x_coords.max()
        
        # Compute center and size
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        width = x_max - x_min
        height = y_max - y_min
        
        bbox = torch.tensor([center_x, center_y, width, height], device=mask.device)
        
        return bbox