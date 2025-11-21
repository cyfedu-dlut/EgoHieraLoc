import argparse
import yaml
import torch
from data import build_dataloader
from models import EgoHieraLoc
from training import build_optimizer, build_scheduler, Trainer
from models.losses import CompositeLoss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/vq2d_train.yaml')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Build model
    model = EgoHieraLoc(config['model']).to(device)
    
    # Build datasets
    train_loader = build_dataloader(config, 'train')
    val_loader = build_dataloader(config, 'val')
    
    # Build optimizer and scheduler
    optimizer = build_optimizer(model, config)
    scheduler = build_scheduler(optimizer, config)
    
    # Build loss
    loss_fn = CompositeLoss(
        eta1=config['loss']['eta1'],
        eta2=config['loss']['eta2'],
        eta3=config['loss']['eta3']
    )
    
    # Build trainer
    trainer = Trainer(
        model, optimizer, scheduler, loss_fn,
        train_loader, val_loader, config, device
    )
    
    # Train
    num_epochs = config['training']['num_epochs']
    trainer.train(num_epochs)


if __name__ == '__main__':
    main()