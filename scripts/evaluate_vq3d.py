import argparse
import yaml
import torch
from data import build_dataloader
from models import EgoHieraLoc
from inference import VQ3DInference
from depth_estimation import DepthAnything


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/vq3d_train.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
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
    
    # Build depth model
    depth_model = DepthAnything(config['vq3d']['depth_model'])
    depth_model.to(device)
    
    # Build dataloader
    test_loader = build_dataloader(config, 'test')
    
    # Build inference module
    inference = VQ3DInference(model, config, depth_model)
    
    # Evaluate on test set
    all_predictions = []
    all_targets = []
    
    for batch in test_loader:
        query_image = batch['query_image'].to(device)
        search_images = batch['search_images'].to(device)
        
        # Run inference
        predictions = inference.run_vq3d_inference(
            query_image, search_images, 
            depth_maps=None,  # Will be estimated
            camera_poses=batch.get('camera_poses', None)
        )
        
        # Collect for metrics
        all_predictions.append(predictions)
        all_targets.append({
            'displacement': batch['displacement'],
            'query_position': batch['query_position']
        })
    
    # Compute metrics
    from utils.metrics import compute_vq3d_metrics
    metrics = compute_vq3d_metrics(all_predictions, all_targets)
    
    print("VQ3D Metrics:")
    print(f"Success Rate: {metrics['success_rate']:.4f}")
    print(f"L2 Error: {metrics['l2_error']:.4f}")
    print(f"Angular Error: {metrics['angular_error']:.4f}")
    print(f"QwP: {metrics['qwp']:.4f}")


if __name__ == '__main__':
    main()