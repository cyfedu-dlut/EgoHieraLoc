import numpy as np
import cv2
import torch
import torch.nn.functional as F


class DCFTracker:
    """
    Discriminative Correlation Filter (DCF) Tracker
    Used in Query-Aware Module (QAM)
    """
    
    def __init__(self, lambda_reg=0.01, padding=2.0, output_sigma_factor=0.0625, learning_rate=0.02):
        """
        Args:
            lambda_reg: Regularization parameter
            padding: Padding factor for search region
            output_sigma_factor: Spatial bandwidth factor
            learning_rate: Learning rate for filter update
        """
        self.lambda_reg = lambda_reg
        self.padding = padding
        self.output_sigma_factor = output_sigma_factor
        self.learning_rate = learning_rate
        
        self.filter = None
        self.window = None
        self.target_size = None
        
    def initialize(self, image, bbox):
        """
        Initialize tracker with first frame
        
        Args:
            image: (H, W, 3) or (3, H, W) image
            bbox: (4,) bounding box [cx, cy, w, h]
        """
        # Extract target patch
        target_patch = self._extract_patch(image, bbox)
        
        # Get features
        features = self._get_features(target_patch)
        
        # Create Gaussian label
        target_size = (features.shape[-2], features.shape[-1])
        self.target_size = target_size
        gaussian_label = self._create_gaussian_label(target_size)
        
        # Create cosine window
        self.window = self._create_cosine_window(target_size)
        
        # Train initial filter
        self.filter = self._train_filter(features, gaussian_label)
        
    def update(self, image, prev_bbox):
        """
        Update tracker with new frame
        
        Args:
            image: (H, W, 3) or (3, H, W) image
            prev_bbox: (4,) previous bounding box
        
        Returns:
            new_bbox: (4,) updated bounding box
            confidence: float confidence score
        """
        # Extract search patch
        search_patch = self._extract_patch(image, prev_bbox)
        
        # Get features
        features = self._get_features(search_patch)
        
        # Compute response map
        response = self._compute_response(features)
        
        # Find peak
        peak_y, peak_x, confidence = self._find_peak(response)
        
        # Compute displacement
        H, W = response.shape
        disp_y = (peak_y - H // 2) / self.target_size[0] * prev_bbox[3]
        disp_x = (peak_x - W // 2) / self.target_size[1] * prev_bbox[2]
        
        # Update bbox
        new_bbox = prev_bbox.copy()
        new_bbox[0] += disp_x
        new_bbox[1] += disp_y
        
        # Update filter
        target_patch = self._extract_patch(image, new_bbox)
        new_features = self._get_features(target_patch)
        gaussian_label = self._create_gaussian_label(self.target_size)
        
        new_filter = self._train_filter(new_features, gaussian_label)
        self.filter = (1 - self.learning_rate) * self.filter + self.learning_rate * new_filter
        
        return new_bbox, confidence
    
    def _extract_patch(self, image, bbox):
        """Extract image patch around bbox"""
        if isinstance(image, torch.Tensor):
            if image.dim() == 3 and image.shape[0] == 3:
                image = image.permute(1, 2, 0).cpu().numpy()
            else:
                image = image.cpu().numpy()
        
        cx, cy, w, h = bbox
        
        # Compute padded size
        patch_w = int(w * (1 + self.padding))
        patch_h = int(h * (1 + self.padding))
        
        # Extract patch
        x1 = int(cx - patch_w / 2)
        y1 = int(cy - patch_h / 2)
        x2 = int(cx + patch_w / 2)
        y2 = int(cy + patch_h / 2)
        
        H, W = image.shape[:2]
        x1 = max(0, min(x1, W))
        y1 = max(0, min(y1, H))
        x2 = max(0, min(x2, W))
        y2 = max(0, min(y2, H))
        
        patch = image[y1:y2, x1:x2]
        
        # Resize to target size
        patch = cv2.resize(patch, (64, 64))
        
        return patch
    
    def _get_features(self, patch):
        """Extract HOG features from patch"""
        if patch.ndim == 3:
            gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        else:
            gray = patch
        
        # Simple gradient features
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        
        features = np.stack([gray, gx, gy], axis=0).astype(np.float32)
        
        # Apply window
        if self.window is not None:
            features = features * self.window
        
        return features
    
    def _create_gaussian_label(self, size):
        """Create Gaussian shaped label"""
        H, W = size
        sigma = self.output_sigma_factor * np.sqrt(H * W)
        
        y, x = np.ogrid[-H//2:H//2, -W//2:W//2]
        gaussian = np.exp(-(x**2 + y**2) / (2 * sigma**2))
        
        return gaussian.astype(np.float32)
    
    def _create_cosine_window(self, size):
        """Create cosine window for reducing boundary effects"""
        H, W = size
        
        hann_h = np.hanning(H)
        hann_w = np.hanning(W)
        
        window = np.outer(hann_h, hann_w)
        
        return window.astype(np.float32)
    
    def _train_filter(self, features, label):
        """Train DCF filter"""
        # FFT of features and label
        features_fft = np.fft.fft2(features, axes=(-2, -1))
        label_fft = np.fft.fft2(label)
        
        # Compute filter in frequency domain
        numerator = np.conj(features_fft) * label_fft
        denominator = np.sum(features_fft * np.conj(features_fft), axis=0) + self.lambda_reg
        
        filter_fft = numerator / (denominator + 1e-8)
        
        return filter_fft
    
    def _compute_response(self, features):
        """Compute response map using trained filter"""
        # FFT of features
        features_fft = np.fft.fft2(features, axes=(-2, -1))
        
        # Correlation in frequency domain
        response_fft = np.sum(self.filter * features_fft, axis=0)
        
        # IFFT to get response map
        response = np.real(np.fft.ifft2(response_fft))
        
        # Shift zero frequency to center
        response = np.fft.fftshift(response)
        
        return response
    
    def _find_peak(self, response):
        """Find peak in response map"""
        peak_idx = np.argmax(response)
        H, W = response.shape
        
        peak_y = peak_idx // W
        peak_x = peak_idx % W
        
        confidence = response[peak_y, peak_x] / response.max()
        
        return peak_y, peak_x, confidence