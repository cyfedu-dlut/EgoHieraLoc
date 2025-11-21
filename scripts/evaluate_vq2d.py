import argparse
import yaml
import torch
from data import build_dataloader
from models import EgoHieraLoc
from inference import VQ2DInference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/vq2d_train.yaml')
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
    
    # Build dataloader
    test_loader = build_dataloader(config, 'test')
    
    # Build inference module
    inference = VQ2DInference(model, config)
    
    # Evaluate on test set
    all_predictions = []
    all_targets = []
    
    for batch in test_loader:
        query_image = batch['query_image'].to(device)
        search_images = batch['search_images'].to(device)
        
        # Run inference
        predictions = inference.run_vq2d_inference(query_image, search_images)
        
        # Collect for metrics
        all_predictions.append(predictions)
        all_targets.append({
            'response_frame': batch['response_frame'],
            'gt_bbox': batch['gt_bboxes']
        })
    
    # Compute metrics
    from utils.metrics import compute_vq2d_metrics
    metrics = compute_vq2d_metrics(all_predictions, all_targets)
    
    print("VQ2D Metrics:")
    print(f"tAP@0.25: {metrics['tAP@0.25']:.4f}")
    print(f"tAP@0.5: {metrics['tAP@0.5']:.4f}")
    print(f"stAP@0.25: {metrics['stAP@0.25']:.4f}")
    print(f"stAP@0.5: {metrics['stAP@0.5']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"Success: {metrics['success']:.4f}")


if __name__ == '__main__':
    main()