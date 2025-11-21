import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
import numpy as np
import os
from tqdm import tqdm
from utils.metrics import compute_vq2d_metrics, compute_vq3d_metrics


class Trainer:
    """
    Training and evaluation module for EgoHieraLoc
    """
    
    def __init__(self, model, optimizer, scheduler, loss_fn, 
                 train_loader, val_loader, config, device):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.checkpoint_dir = config['training']['checkpoint_dir']
        
        # Create checkpoint directory
        os.makedirs(self.checkpoint_dir, exist_ok=True)
    
    def train(self, num_epochs):
        """
        Train the model for specified epochs
        
        Args:
            num_epochs: Number of epochs to train
        """
        best_val_loss = float('inf')
        
        for epoch in range(1, num_epochs + 1):
            # Train one epoch
            train_loss = self._train_epoch(epoch)
            
            # Validate
            val_loss, val_metrics = self._validate(epoch)
            
            # Save checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self._save_checkpoint(epoch, best=True)
            
            # Save periodic checkpoint
            if epoch % self.config['training']['save_interval'] == 0:
                self._save_checkpoint(epoch, best=False)
    
    def _train_epoch(self, epoch):
        self.model.train()
        total_loss = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            query_image = batch['query_image'].to(self.device)
            search_images = batch['search_images'].to(self.device)
            gt_masks = batch['gt_masks'].to(self.device)
            gt_bboxes = batch['gt_bboxes'].to(self.device)
            
            # Forward pass
            outputs = self.model(query_image, search_images, mode='train')
            
            # Compute loss
            loss = self.loss_fn(outputs, {
                'gt_mask': gt_masks,
                'gt_bbox': gt_bboxes
            })
            
            # Backward pass
            self.optimizer.zero_grad()
            loss['total_loss'].backward()
            self.optimizer.step()
            
            # Update learning rate
            if self.scheduler is not None:
                self.scheduler.step()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss['total_loss'].item():.4f}",
                'bce': f"{loss.get('bce_loss', 0):.4f}",
                'reg': f"{loss.get('reg_loss', 0):.4f}"
            })
            
            total_loss += loss['total_loss'].item()
        
        avg_loss = total_loss / num_batches
        return avg_loss
    
    def _validate(self, epoch):
        self.model.eval()
        total_loss = 0.0
        num_batches = len(self.val_loader)
        
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc=f'Validation Epoch {epoch}')
            for batch in pbar:
                # Move data to device
                query_image = batch['query_image'].to(self.device)
                search_images = batch['search_images'].to(self.device)
                gt_masks = batch['gt_masks'].to(self.device)
                gt_bboxes = batch['gt_bboxes'].to(self.device)
                
                # Forward pass
                outputs = self.model(query_image, search_images, mode='inference')
                
                # Compute loss
                loss = self.loss_fn(outputs, {
                    'gt_mask': gt_masks,
                    'gt_bbox': gt_bboxes
                })
                
                total_loss += loss['total_loss'].item()
                
                # Collect predictions for metrics
                # (simplified; in practice, we would format predictions and targets)
                all_predictions.append(outputs)
                all_targets.append({
                    'gt_bboxes': gt_bboxes,
                    'response_frame': batch['response_frame']
                })
        
        avg_loss = total_loss / num_batches
        
        # Compute metrics (VQ2D)
        metrics = compute_vq2d_metrics(all_predictions, all_targets)
        
        return avg_loss, metrics
    
    def _save_checkpoint(self, epoch, best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': self.config
        }
        
        if best:
            filename = os.path.join(self.checkpoint_dir, 'best_model.pth')
        else:
            filename = os.path.join(self.checkpoint_dir, f'checkpoint_epoch_{epoch}.pth')
        
        torch.save(checkpoint, filename)
        print(f"Saved checkpoint to {filename}")
    
    def load_checkpoint(self, checkpoint_path):
        """
        Load model checkpoint
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        print(f"Loaded checkpoint from {checkpoint_path} (epoch {checkpoint['epoch']})")
        return checkpoint['epoch']