# EgoHieraLoc: A Cortically Inspired Hierarchical Segmentation-Guided Framework for Egocentric Episodic Memory Localization

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 1.12+](https://img.shields.io/badge/pytorch-1.12+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Official PyTorch implementation of **EgoHieraLoc**, a hierarchical localization framework for egocentric visual queries. This work addresses Visual Query 2D (VQ2D), Visual Query 3D (VQ3D), and object tracking tasks in first-person videos.

## 📖 Overview

EgoHieraLoc is a unified framework that performs hierarchical visual localization in egocentric videos：

The framework supports:
- ✅ **VQ2D**: Finding when and where a query object appears in video
- ✅ **VQ3D**: Localizing objects in 3D space using monocular depth estimation
- ✅ **Object Tracking**: Long-term tracking in egocentric videos

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     EgoHieraLoc                         │
├─────────────────────────────────────────────────────────┤
│  Query Frames                    Video Frames           │
│       ↓                                ↓                │
│  ┌─────────┐                    ┌─────────┐            │
│  │   DPM   │ ← Feature Fusion → │   DPM   │            │
│  └─────────┘                    └─────────┘            │
│       ↓                                ↓                │
│  ┌────────────────────────────────────────┐            │
│  │          QAM (Query-Aware)             │            │
│  │  Response Maps + Temporal Localization │            │
│  └────────────────────────────────────────┘            │
│                      ↓                                  │
│  ┌────────────────────────────────────────┐            │
│  │    RAM (Retrieval & Aggregation)       │            │
│  │  Segmentation + BBox + 3D Projection   │            │
│  └────────────────────────────────────────┘            │
│                      ↓                                  │
│         VQ2D / VQ3D / Tracking Results                  │
└─────────────────────────────────────────────────────────┘
```

---

## 📦 Installation

### Prerequisites

- Python >= 3.8
- CUDA >= 11.3 (for GPU support)
- PyTorch >= 1.12.0

### Setup Environment

```bash
# Clone repository
git clone https://github.com/cyfedu-dlut/EgoHieraLoc.git
cd EgoHieraLoc

# Create conda environment
conda create -n egohieraloc python=3.8
conda activate egohieraloc

# Install dependencies
pip install -r requirements.txt

# Install the package
pip install -e .
```

### Download Pretrained Models

```bash
# Create pretrained directory
mkdir -p pretrained

# Download PVT-v2 backbone
wget https://github.com/whai362/PVT/releases/download/v2/pvt_v2_b2.pth -O pretrained/pvt_v2_b2.pth

# Download SAM checkpoint
wget https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O pretrained/sam_vit_h_4b8939.pth

# Download Depth Anything model
wget https://huggingface.co/spaces/LiheYoung/Depth-Anything/resolve/main/checkpoints/depth_anything_vitl14.pth -O pretrained/depth_anything_vitl14.pth
```

---

## 📊 Datasets

### Supported Datasets

- **Ego4D**: Large-scale egocentric video dataset
- **VISOR**: Hand-object interaction annotations
- **EgoTracks**: Object tracking annotations
- **TREK-150**: Egocentric tracking benchmark

### Data Preparation

#### 1. Download Ego4D

```bash
# Install Ego4D CLI
pip install ego4d

# Download VQ annotations and videos
ego4d --output_directory data/ego4d --datasets full_scale annotations

# Or download specific components
ego4d --output_directory data/ego4d --datasets vq2d_clips vq3d_clips
```

#### 2. Preprocess Data

```bash
# Extract frames from videos
python tools/extract_frames.py \
    --video data/ego4d/videos/video_001.mp4 \
    --output_dir data/ego4d/frames/video_001 \
    --fps 5

# Prepare annotations
python scripts/preprocess_data.py \
    --dataset ego4d \
    --data_root data/ego4d \
    --output_root data/ego4d/processed
```

---

## 🚀 Quick Start

### VQ2D Inference

```python
import torch
from inference import VQ2DInference
from data import load_video_frames

# Load model
config = {
    'backbone': 'pvt_v2_b2',
    'num_queries': 5,
    'hidden_dim': 256
}
model = VQ2DInference('checkpoints/vq2d_best.pth', config)

# Load data
query_frames = load_video_frames('path/to/query_clip')  # (N, 3, H, W)
video_frames = load_video_frames('path/to/video')       # (T, 3, H, W)

# Predict
predictions = model.predict(query_frames, video_frames)

print(f"Response Frame: {predictions['response_frame']}")
print(f"Bounding Box: {predictions['bbox']}")
print(f"Confidence: {predictions['confidence']:.4f}")
```

### VQ3D Inference

```python
from inference import VQ3DInference

# Load model with depth estimation
model = VQ3DInference('checkpoints/vq3d_best.pth', config)

# Predict 3D location
predictions = model.predict(query_frames, video_frames, camera_intrinsics=K)

print(f"3D Position: {predictions['position_3d']}")  # [x, y, z]
print(f"Depth: {predictions['depth']:.2f}m")
```

### Object Tracking

```python
from inference import TrackingInference

# Load tracking model
model = TrackingInference('checkpoints/tracking_best.pth', config)

# Track object
init_bbox = [cx, cy, w, h]  # Initial bounding box
tracked_bboxes, confidences = model.track(video_frames, init_bbox)

print(f"Tracked {len(tracked_bboxes)} frames")
```

---

## 🔧 Advanced Usage

### Custom Dataset

```python
from torch.utils.data import Dataset
from data import EgoHieraLocDataset

class CustomDataset(EgoHieraLocDataset):
    def __init__(self, data_root, split='train', task='vq2d'):
        super().__init__(data_root, split, task)
        # Add custom initialization
    
    def __getitem__(self, idx):
        # Load custom data
        query_frames = self.load_query_frames(idx)
        video_frames = self.load_video_frames(idx)
        annotations = self.load_annotations(idx)
        
        return {
            'query_frames': query_frames,
            'video_frames': video_frames,
            'gt_frame_idx': annotations['frame_idx'],
            'gt_bbox': annotations['bbox']
        }
```

### Custom Loss Function

```python
from models.losses import CompositeLoss

class CustomLoss(CompositeLoss):
    def __init__(self, config):
        super().__init__(config)
        # Add custom loss components
    
    def forward(self, predictions, targets):
        loss = super().forward(predictions, targets)
        
        # Add custom loss term
        custom_loss = self.compute_custom_loss(predictions, targets)
        loss['total'] += 0.1 * custom_loss
        loss['custom'] = custom_loss
        
        return loss
```

### Visualization

```python
from utils.visualization import visualize_vq2d_results

# Visualize predictions
visualize_vq2d_results(
    video_frames=video_frames,
    predictions=predictions,
    ground_truth=ground_truth,
    output_path='results/visualization.mp4',
    fps=5
)
```

### Export to ONNX

```python
import torch
from models import EgoHieraLoc

# Load model
model = EgoHieraLoc(config)
model.load_state_dict(torch.load('checkpoints/vq2d_best.pth')['model_state_dict'])
model.eval()

# Create dummy input
query_frames = torch.randn(1, 5, 3, 224, 224)
video_frames = torch.randn(1, 100, 3, 224, 224)

# Export to ONNX
torch.onnx.export(
    model,
    (query_frames, video_frames),
    'checkpoints/egohieraloc.onnx',
    opset_version=14,
    input_names=['query_frames', 'video_frames'],
    output_names=['confidence_scores', 'predicted_bboxes'],
    dynamic_axes={
        'query_frames': {1: 'num_query_frames'},
        'video_frames': {1: 'num_video_frames'}
    }
)
```

## 🛠️ Tools

### Extract Frames from Videos

```bash
python tools/extract_frames.py \
    --video data/video.mp4 \
    --output_dir data/frames \
    --fps 5 \
    --max_frames 1000
```

### Run COLMAP for 3D Reconstruction

```bash
python tools/run_colmap.py \
    --image_dir data/frames \
    --output_dir data/colmap_output \
    --colmap_bin /usr/local/bin/colmap
```

---

## 📂 Project Structure

```
EgoHieraLoc/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── setup.py                       # Package setup
│
├── configs/                       # Configuration files
│   ├── default.yaml
│   ├── vq2d_train.yaml
│   ├── vq3d_train.yaml
│   └── tracking_config.yaml
│
├── data/                          # Dataset implementations
│   ├── __init__.py
│   ├── ego4d_dataset.py          # Ego4D dataset loader
│   ├── visor_dataset.py          # VISOR dataset loader
│   ├── egotracks_dataset.py      # EgoTracks dataset
│   ├── trek150_dataset.py        # TREK-150 dataset
│   ├── data_loader.py            # DataLoader utilities
│   └── augmentation.py           # Data augmentation
│
├── models/                        # Model implementations
│   ├── __init__.py
│   ├── egohieraloc.py            # Main model
│   ├── backbone/                 # Backbone networks
│   │   ├── pvt.py               # Pyramid Vision Transformer
│   │   └── build_backbone.py
│   ├── modules/                  # Core modules
│   │   ├── dpm.py               # Dual-Path Module
│   │   ├── qam.py               # Query-Aware Module
│   │   └── ram.py               # Retrieval & Aggregation Module
│   ├── losses/                   # Loss functions
│   │   ├── bce_loss.py
│   │   ├── smooth_l1_loss.py
│   │   ├── iou_loss.py
│   │   └── composite_loss.py
│   └── sam/                      # SAM integration
│       └── sam_wrapper.py
│
├── utils/                         # Utility functions
│   ├── __init__.py
│   ├── bbox_utils.py             # Bounding box operations
│   ├── depth_utils.py            # Depth processing
│   ├── camera_utils.py           # Camera geometry
│   ├── visualization.py          # Visualization tools
│   ├── metrics.py                # Evaluation metrics
│   └── colmap_utils.py           # COLMAP utilities
│
├── depth_estimation/              # Depth estimation
│   ├── __init__.py
│   └── depth_anything.py         # Depth Anything wrapper
│
├── structure_from_motion/         # 3D reconstruction
│   ├── __init__.py
│   ├── sfm_pipeline.py           # SfM pipeline
│   └── pose_alignment.py         # Pose alignment
│
├── tracking/                      # Tracking modules
│   ├── __init__.py
│   ├── dcf_tracker.py            # DCF tracker
│   └── response_map.py           # Response map computation
│
├── training/                      # Training utilities
│   ├── __init__.py
│   ├── trainer.py                # Main training loop
│   └── optimizer.py              # Optimizer configuration
│
├── inference/                     # Inference pipelines
│   ├── __init__.py
│   ├── vq2d_inference.py         # VQ2D inference
│   ├── vq3d_inference.py         # VQ3D inference
│   └── tracking_inference.py     # Tracking inference
│
├── scripts/                       # Training/evaluation scripts
│   ├── train_vq2d.py             # Train VQ2D model
│   ├── train_vq3d.py             # Train VQ3D model
│   ├── evaluate_vq2d.py          # Evaluate VQ2D
│   ├── evaluate_vq3d.py          # Evaluate VQ3D
│   ├── test_tracking.py          # Test tracking
│   └── preprocess_data.py        # Preprocess datasets
│
└── tools/                         # Utility tools
    ├── prepare_ego4d.py          # Prepare Ego4D dataset
    ├── extract_frames.py         # Extract video frames
    └── run_colmap.py             # Run COLMAP SfM
```

### Development Setup

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Check code style
flake8 .
black .
```

---

## 🙏 Acknowledgments

- **Ego4D Team** for the amazing egocentric video dataset
- **Meta AI (FAIR)** for the Segment Anything Model (SAM)
- **Depth Anything** team for monocular depth estimation
- **PVT Authors** for the Pyramid Vision Transformer backbone
- **COLMAP** developers for structure-from-motion tools

---

## 🗺️ Roadmap

- [x] VQ2D implementation
- [x] VQ3D implementation
- [x] Object tracking
- [ ] Real-time inference optimization
- [ ] Mobile deployment (TensorRT/ONNX)
- [ ] Web demo interface
- [ ] Multi-object tracking support
- [ ] Active learning integration
- [ ] Temporal action localization

---


