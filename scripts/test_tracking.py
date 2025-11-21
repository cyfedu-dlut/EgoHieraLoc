import argparse
import yaml
import torch
from data import build_dataloader
from models import EgoHieraLoc
from inference import TrackingInference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/tracking_config.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--dataset', type=str, choices=['egotracks', 'trek150'], required=True)
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Build model
    model = EgoHieraLoc(config['model']).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded checkpoint from {args.checkpoint}")
    
    # Build dataloader
    config['dataset'] = args.dataset
    test_loader = build_dataloader(config, 'test')
    
    # Build inference module
    inference = TrackingInference(model, config)
    
    # Evaluate on test set
    all_metrics = []
    
    for batch in test_loader:
        frames = batch['frames']  # (T, H, W, 3)
        init_bbox = batch['init_bbox']
        gt_bboxes = batch['gt_bboxes']
        
        # Convert frames to tensor
        frames_tensor = torch.stack([torch.from_numpy(frame) for frame in frames], dim=0).permute(0, 3, 1, 2)
        
        # Run tracking
        tracked_bboxes = inference.run_tracking(frames_tensor, init_bbox)
        
        # Compute metrics
        from utils.metrics import compute_tracking_metrics
        metrics = compute_tracking_metrics(tracked_bboxes, gt_bboxes)
        all_metrics.append(metrics)
    
    # Aggregate metrics
    mean_iou = np.mean([m['mean_iou'] for m in all_metrics])
    mean_center_error = np.mean([m['mean_center_error'] for m in all_metrics])
    success_rate = np.mean([m['success_rate'] for m in all_metrics])
    
    print("Tracking Metrics:")
    print(f"Mean IoU: {mean_iou:.4f}")
    print(f"Mean Center Error: {mean_center_error:.4f}")
    print(f"Success Rate: {success_rate:.4f}")


if __name__ == '__main__':
    main()