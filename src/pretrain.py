"""
MOSAIC - Pretraining Script

Cross-modal contrastive pretraining for SAR-Optical foundation model.
"""

import os
import sys
import argparse
import time
import json
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import yaml

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.mosaic import create_mosaic, count_parameters
from src.losses.contrastive import InfoNCELoss
from src.losses.miacl import CrossModalMIACL
from src.data.sen12ms import create_dataloaders


def parse_args():
    parser = argparse.ArgumentParser(description='MOSAIC Pretraining')
    parser.add_argument('--config', type=str, default='configs/pretrain.yaml',
                        help='Path to config file')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--output_dir', type=str, default='experiments/pretrain',
                        help='Output directory')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use')
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


class AverageMeter:
    """Computes and stores the average and current value. Skips NaN."""
    
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        import math
        if math.isnan(val) or math.isinf(val):
            return
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0


class MOSAICTrainer:
    """Trainer class for MOSAIC pretraining."""
    
    def __init__(self, config: dict, output_dir: str, device: str = 'cuda'):
        self.config = config
        self.output_dir = Path(output_dir)
        self.device = device
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / 'checkpoints').mkdir(exist_ok=True)
        
        # Save config
        with open(self.output_dir / 'config.yaml', 'w') as f:
            yaml.dump(config, f)
        
        # Initialize components
        self._init_model()
        self._init_losses()
        self._init_optimizer()
        self._init_dataloaders()
        self._init_logging()
        
        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_loss = float('inf')
    
    def _init_model(self):
        """Initialize MOSAIC model."""
        model_config = self.config.get('model', {})
        data_config = self.config.get('data', {})
        
        self.model = create_mosaic(
            model_size=model_config.get('size', 'base'),
            img_size=model_config.get('img_size', 224),
            proj_dim=model_config.get('proj_dim', 512),
            use_checkpoint=model_config.get('use_checkpoint', True),
            pretrained_optical=model_config.get('pretrained_optical', True),
            with_miacl=model_config.get('with_miacl', True),
            optical_channels=data_config.get('optical_channels', 12)
        )
        
        self.model = self.model.to(self.device)
        
        # Print model info
        params = count_parameters(self.model)
        print(f"\nModel Parameters: {params['total'] / 1e6:.2f}M")
        for name, count in params['components'].items():
            print(f"  {name}: {count / 1e6:.2f}M")
    
    def _init_losses(self):
        """Initialize loss functions."""
        loss_config = self.config.get('loss', {})
        
        self.contrastive_loss = InfoNCELoss(
            temperature=loss_config.get('temperature', 0.07),
            learnable_temp=loss_config.get('learnable_temp', False)
        )
        
        self.contrastive_weight = loss_config.get('contrastive_weight', 1.0)
        self.miacl_weight = loss_config.get('miacl_weight', 0.1)
    
    def _init_optimizer(self):
        """Initialize optimizer and scheduler."""
        opt_config = self.config.get('optimizer', {})
        
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=opt_config.get('lr', 1e-4),
            weight_decay=opt_config.get('weight_decay', 0.05),
            betas=(opt_config.get('beta1', 0.9), opt_config.get('beta2', 0.999))
        )
        
        # Learning rate scheduler
        sched_config = self.config.get('scheduler', {})
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config.get('training', {}).get('epochs', 100),
            eta_min=sched_config.get('min_lr', 1e-6)
        )
        
        # Mixed precision scaler
        self.scaler = GradScaler('cuda')
        
        # Gradient accumulation
        self.accumulation_steps = self.config.get('training', {}).get('accumulation_steps', 4)
    
    def _init_dataloaders(self):
        """Initialize data loaders."""
        data_config = self.config.get('data', {})
        
        self.dataloaders = create_dataloaders(
            root_dir=data_config.get('root_dir', 'data/sen12ms_cr'),
            batch_size=data_config.get('batch_size', 64),
            image_size=data_config.get('img_size', 224),
            num_workers=data_config.get('num_workers', 4),
            task='pretrain',
            optical_channels=data_config.get('optical_channels', 12),
            season=data_config.get('season', 'spring')
        )
        
        print(f"\nDataset sizes:")
        for split, loader in self.dataloaders.items():
            print(f"  {split}: {len(loader.dataset)} samples, {len(loader)} batches")
    
    def _init_logging(self):
        """Initialize logging."""
        self.writer = SummaryWriter(self.output_dir / 'logs')
        self.history = {'train': [], 'val': []}
    
    def train_epoch(self) -> dict:
        """Train for one epoch."""
        self.model.train()
        
        meters = {
            'loss': AverageMeter(),
            'contrastive': AverageMeter(),
            'miacl': AverageMeter(),
            'acc_s2o': AverageMeter(),
            'acc_o2s': AverageMeter()
        }
        
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(self.dataloaders['train']):
            # Move to device
            sar = batch['sar'].to(self.device)
            optical = batch['optical'].to(self.device)
            
            # Forward pass with mixed precision
            with autocast('cuda'):
                output = self.model(sar, optical, return_features=True, compute_miacl=True)
                
                # Contrastive loss
                contrastive_loss, contrastive_metrics = self.contrastive_loss(
                    output['sar_embeddings'],
                    output['optical_embeddings']
                )
                
                # MIACL loss
                miacl_loss = output.get('miacl_loss', torch.tensor(0.0, device=self.device))
                
                # Total loss
                loss = (
                    self.contrastive_weight * contrastive_loss +
                    self.miacl_weight * miacl_loss
                )
                
                # Scale for gradient accumulation
                loss = loss / self.accumulation_steps
            
            # Skip NaN losses to prevent gradient corruption
            total_loss_val = loss.item() * self.accumulation_steps
            if not (torch.isnan(loss) or torch.isinf(loss)):
                # Backward pass
                self.scaler.scale(loss).backward()
                
                # Gradient accumulation
                if (batch_idx + 1) % self.accumulation_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.global_step += 1
            else:
                self.optimizer.zero_grad()
            
            # Update meters
            batch_size = sar.shape[0]
            meters['loss'].update(total_loss_val, batch_size)
            meters['contrastive'].update(contrastive_loss.item(), batch_size)
            meters['miacl'].update(miacl_loss.item() if isinstance(miacl_loss, torch.Tensor) else miacl_loss, batch_size)
            meters['acc_s2o'].update(contrastive_metrics['acc_s2o'], batch_size)
            meters['acc_o2s'].update(contrastive_metrics['acc_o2s'], batch_size)
            
            # Logging
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}/{len(self.dataloaders['train'])}: "
                      f"Loss={meters['loss'].avg:.4f}, "
                      f"Acc={meters['acc_s2o'].avg:.4f}", flush=True)
        
        return {k: v.avg for k, v in meters.items()}
    
    @torch.no_grad()
    def validate(self) -> dict:
        """Validate model.
        
        Uses model.train() to keep BN using batch statistics (avoids
        corrupted running stats from AMP NaN batches during training).
        Gradients are disabled via the decorator.
        """
        self.model.train()
        
        meters = {
            'loss': AverageMeter(),
            'contrastive': AverageMeter(),
            'miacl': AverageMeter(),
            'acc_s2o': AverageMeter(),
            'acc_o2s': AverageMeter()
        }
        
        for batch in self.dataloaders['val']:
            sar = batch['sar'].to(self.device)
            optical = batch['optical'].to(self.device)
            
            with autocast('cuda'):
                output = self.model(sar, optical, return_features=True, compute_miacl=True)
                
                contrastive_loss, contrastive_metrics = self.contrastive_loss(
                    output['sar_embeddings'],
                    output['optical_embeddings']
                )
                
                miacl_loss = output.get('miacl_loss', torch.tensor(0.0, device=self.device))
                
                loss = (
                    self.contrastive_weight * contrastive_loss +
                    self.miacl_weight * miacl_loss
                )
            
            batch_size = sar.shape[0]
            meters['loss'].update(loss.item(), batch_size)
            meters['contrastive'].update(contrastive_loss.item(), batch_size)
            meters['miacl'].update(miacl_loss.item() if isinstance(miacl_loss, torch.Tensor) else miacl_loss, batch_size)
            meters['acc_s2o'].update(contrastive_metrics['acc_s2o'], batch_size)
            meters['acc_o2s'].update(contrastive_metrics['acc_o2s'], batch_size)
        
        return {k: v.avg for k, v in meters.items()}
    
    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save checkpoint."""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scaler_state_dict': self.scaler.state_dict(),
            'best_loss': self.best_loss,
            'config': self.config,
            'history': self.history
        }
        
        path = self.output_dir / 'checkpoints' / filename
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = self.output_dir / 'checkpoints' / 'best.pt'
            torch.save(checkpoint, best_path)
    
    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.scaler.load_state_dict(checkpoint['scaler_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_loss = checkpoint['best_loss']
        self.history = checkpoint.get('history', {'train': [], 'val': []})
        
        print(f"Loaded checkpoint from epoch {self.epoch}")
    
    def train(self):
        """Main training loop."""
        num_epochs = self.config.get('training', {}).get('epochs', 100)
        
        print(f"\nStarting training for {num_epochs} epochs...")
        print(f"Output directory: {self.output_dir}")
        
        start_time = time.time()
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            epoch_start = time.time()
            
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print("-" * 50)
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Update scheduler
            self.scheduler.step()
            
            # Log metrics
            for key, value in train_metrics.items():
                self.writer.add_scalar(f'train/{key}', value, epoch)
            for key, value in val_metrics.items():
                self.writer.add_scalar(f'val/{key}', value, epoch)
            self.writer.add_scalar('lr', self.scheduler.get_last_lr()[0], epoch)
            
            # Save history
            self.history['train'].append(train_metrics)
            self.history['val'].append(val_metrics)
            
            # Check if best
            is_best = val_metrics['loss'] < self.best_loss
            if is_best:
                self.best_loss = val_metrics['loss']
            
            # Store the next epoch to run so --resume continues after this
            # completed epoch. Keep regular checkpointing lightweight: latest
            # is overwritten every epoch, while archival checkpoints follow
            # the configured save_every cadence.
            completed_epoch = epoch + 1
            self.epoch = completed_epoch
            save_every = self.config.get('training', {}).get('save_every', 10)
            self.save_checkpoint('latest.pt', is_best=is_best)
            if save_every and (completed_epoch % save_every == 0 or completed_epoch == num_epochs):
                self.save_checkpoint(f'epoch_{completed_epoch}.pt')
            
            # Print metrics
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch + 1} Summary (Time: {epoch_time:.1f}s):")
            print(f"  Train - Loss: {train_metrics['loss']:.4f}, "
                  f"Contrastive: {train_metrics['contrastive']:.4f}, "
                  f"MIACL: {train_metrics['miacl']:.4f}, "
                  f"Acc: {train_metrics['acc_s2o']:.4f}")
            print(f"  Val   - Loss: {val_metrics['loss']:.4f}, "
                  f"Contrastive: {val_metrics['contrastive']:.4f}, "
                  f"MIACL: {val_metrics['miacl']:.4f}, "
                  f"Acc: {val_metrics['acc_s2o']:.4f}")
            print(f"  LR: {self.scheduler.get_last_lr()[0]:.6f}")
            if is_best:
                print("  ** New best model! **")
        
        total_time = time.time() - start_time
        print(f"\nTraining complete! Total time: {total_time / 3600:.2f} hours")
        
        # Save final history
        with open(self.output_dir / 'history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        self.writer.close()


def main():
    args = parse_args()
    
    # Load config
    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        # Default config
        config = {
            'model': {
                'size': 'base',
                'img_size': 224,
                'proj_dim': 512,
                'use_checkpoint': True,
                'pretrained_optical': True,
                'with_miacl': True
            },
            'loss': {
                'temperature': 0.07,
                'contrastive_weight': 1.0,
                'miacl_weight': 0.1
            },
            'optimizer': {
                'lr': 1e-4,
                'weight_decay': 0.05
            },
            'scheduler': {
                'min_lr': 1e-6
            },
            'data': {
                'root_dir': 'data/sen12ms_cr',
                'batch_size': 64,
                'img_size': 224,
                'num_workers': 4,
                'optical_channels': 12
            },
            'training': {
                'epochs': 100,
                'accumulation_steps': 4
            }
        }
    
    # Create trainer
    trainer = MOSAICTrainer(
        config=config,
        output_dir=args.output_dir,
        device=args.device
    )
    
    # Resume if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()

