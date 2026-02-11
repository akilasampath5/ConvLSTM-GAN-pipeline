"""
Training script for ConvLSTM-GAN
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import yaml
import argparse
from pathlib import Path
from tqdm import tqdm
import numpy as np
import sys
import os

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gan import ConvLSTMGAN
from utils.dataset import create_dataloaders


class Trainer:
    """Training pipeline for ConvLSTM-GAN"""
    
    def __init__(self, config: dict, resume: bool = False):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Using device: {self.device}")
        
        # Create directories
        self.save_dir = Path(config['training']['save_dir'])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        self.log_dir = Path(config['training']['log_dir'])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize model
        self.model = ConvLSTMGAN(
            input_channels=config['model']['input_channels'],
            output_channels=config['model']['input_channels'],
            hidden_dims=config['model']['hidden_channels'],
            discriminator_channels=config['model']['discriminator_channels'],
            use_perceptual_loss=config['model']['perceptual_weight'] > 0
        ).to(self.device)
        
        # Optimizers
        self.optimizer_g = optim.Adam(
            self.model.generator.parameters(),
            lr=config['training']['learning_rate_g'],
            betas=(config['training']['beta1'], config['training']['beta2'])
        )
        
        self.optimizer_d = optim.Adam(
            self.model.discriminator.parameters(),
            lr=config['training']['learning_rate_d'],
            betas=(config['training']['beta1'], config['training']['beta2'])
        )
        
        # Learning rate schedulers
        self.scheduler_g = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer_g, mode='min', factor=0.5, patience=5
        )
        
        self.scheduler_d = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer_d, mode='min', factor=0.5, patience=5
        )
        
        # Tensorboard
        if config['training']['tensorboard']:
            self.writer = SummaryWriter(log_dir=str(self.log_dir))
        else:
            self.writer = None
        
        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')
        
        # Resume from checkpoint
        if resume:
            self.load_checkpoint()
    
    def train_epoch(self, train_loader, epoch: int):
        """Train for one epoch"""
        self.model.train()
        
        total_g_loss = 0
        total_d_loss = 0
        total_d_acc = 0
        
        # Get training parameters
        warmup_epochs = self.config['training']['warmup_epochs']
        d_steps = self.config['training']['d_steps']
        use_adversarial = epoch >= warmup_epochs
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}')
        
        for batch_idx, (input_seq, target_seq) in enumerate(pbar):
            batch_size = input_seq.size(0)
            input_seq = input_seq.to(self.device)  # [B, T_in, C, H, W]
            target_seq = target_seq.to(self.device)  # [B, T_out, C, H, W]
            
            target_len = target_seq.size(1)
            
            # =================== Train Discriminator ===================
            if use_adversarial:
                for _ in range(d_steps):
                    self.optimizer_d.zero_grad()
                    
                    # Generate fake sequences
                    with torch.no_grad():
                        fake_seq = self.model.generate(input_seq, target_len)
                    
                    # Compute discriminator loss
                    d_loss, d_acc = self.model.compute_discriminator_loss(
                        target_seq, fake_seq
                    )
                    
                    d_loss.backward()
                    self.optimizer_d.step()
                    
                    total_d_loss += d_loss.item()
                    total_d_acc += d_acc
            
            # =================== Train Generator ===================
            self.optimizer_g.zero_grad()
            
            # Generate predictions
            fake_seq = self.model.generate(input_seq, target_len)
            
            # Compute generator loss
            if use_adversarial:
                g_loss, g_components = self.model.compute_generator_loss(
                    target_seq,
                    fake_seq,
                    adversarial_weight=self.config['model']['adversarial_weight'],
                    reconstruction_weight=self.config['model']['reconstruction_weight'],
                    perceptual_weight=self.config['model']['perceptual_weight']
                )
            else:
                # Warmup: only reconstruction loss
                g_loss = nn.functional.l1_loss(fake_seq, target_seq)
                g_components = {'reconstruction': g_loss.item(), 'adversarial': 0, 'perceptual': 0}
            
            g_loss.backward()
            self.optimizer_g.step()
            
            total_g_loss += g_loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'G_loss': f'{g_loss.item():.4f}',
                'D_loss': f'{d_loss.item():.4f}' if use_adversarial else 'N/A',
                'D_acc': f'{d_acc:.3f}' if use_adversarial else 'N/A'
            })
            
            # Log to tensorboard
            if self.writer and batch_idx % 50 == 0:
                step = epoch * len(train_loader) + batch_idx
                self.writer.add_scalar('Train/G_loss', g_loss.item(), step)
                self.writer.add_scalar('Train/G_recon', g_components['reconstruction'], step)
                
                if use_adversarial:
                    self.writer.add_scalar('Train/D_loss', d_loss.item(), step)
                    self.writer.add_scalar('Train/D_acc', d_acc, step)
                    self.writer.add_scalar('Train/G_adv', g_components['adversarial'], step)
                    if g_components['perceptual'] > 0:
                        self.writer.add_scalar('Train/G_perceptual', g_components['perceptual'], step)
        
        # Average losses
        avg_g_loss = total_g_loss / len(train_loader)
        avg_d_loss = total_d_loss / (len(train_loader) * d_steps) if use_adversarial else 0
        avg_d_acc = total_d_acc / (len(train_loader) * d_steps) if use_adversarial else 0
        
        return avg_g_loss, avg_d_loss, avg_d_acc
    
    def validate(self, val_loader, epoch: int):
        """Validate the model"""
        self.model.eval()
        
        total_loss = 0
        total_mse = 0
        total_mae = 0
        
        with torch.no_grad():
            for input_seq, target_seq in tqdm(val_loader, desc='Validation'):
                input_seq = input_seq.to(self.device)
                target_seq = target_seq.to(self.device)
                
                target_len = target_seq.size(1)
                
                # Generate predictions
                fake_seq = self.model.generate(input_seq, target_len)
                
                # Compute metrics
                mse = nn.functional.mse_loss(fake_seq, target_seq)
                mae = nn.functional.l1_loss(fake_seq, target_seq)
                
                total_loss += mae.item()
                total_mse += mse.item()
                total_mae += mae.item()
        
        avg_loss = total_loss / len(val_loader)
        avg_mse = total_mse / len(val_loader)
        avg_mae = total_mae / len(val_loader)
        
        # Log to tensorboard
        if self.writer:
            self.writer.add_scalar('Val/Loss', avg_loss, epoch)
            self.writer.add_scalar('Val/MSE', avg_mse, epoch)
            self.writer.add_scalar('Val/MAE', avg_mae, epoch)
            
            # Log sample predictions
            self._log_predictions(input_seq[:4], target_seq[:4], fake_seq[:4], epoch)
        
        return avg_loss, avg_mse, avg_mae
    
    def _log_predictions(self, input_seq, target_seq, pred_seq, epoch):
        """Log sample predictions to tensorboard"""
        if self.writer is None:
            return
        
        # Take first channel and middle frame
        input_frame = input_seq[0, -1, 0].cpu().numpy()
        target_frame = target_seq[0, -1, 0].cpu().numpy()
        pred_frame = pred_seq[0, -1, 0].cpu().numpy()
        
        # Normalize for visualization
        input_frame = (input_frame - input_frame.min()) / (input_frame.max() - input_frame.min() + 1e-8)
        target_frame = (target_frame - target_frame.min()) / (target_frame.max() - target_frame.min() + 1e-8)
        pred_frame = (pred_frame - pred_frame.min()) / (pred_frame.max() - pred_frame.min() + 1e-8)
        
        # Stack horizontally
        comparison = np.hstack([input_frame, target_frame, pred_frame])
        
        self.writer.add_image('Predictions/Input-Target-Pred', comparison, epoch, dataformats='HW')
    
    def save_checkpoint(self, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_g_state_dict': self.optimizer_g.state_dict(),
            'optimizer_d_state_dict': self.optimizer_d.state_dict(),
            'scheduler_g_state_dict': self.scheduler_g.state_dict(),
            'scheduler_d_state_dict': self.scheduler_d.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        
        # Save regular checkpoint
        checkpoint_path = self.save_dir / f'checkpoint_epoch_{self.epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")
        
        # Save best model
        if is_best:
            best_path = self.save_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"Saved best model: {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str = None):
        """Load model checkpoint"""
        if checkpoint_path is None:
            checkpoint_path = self.save_dir / 'best_model.pth'
        
        if not Path(checkpoint_path).exists():
            print(f"Checkpoint not found: {checkpoint_path}")
            return
        
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
        self.optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
        self.scheduler_g.load_state_dict(checkpoint['scheduler_g_state_dict'])
        self.scheduler_d.load_state_dict(checkpoint['scheduler_d_state_dict'])
        self.epoch = checkpoint['epoch']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Loaded checkpoint from epoch {self.epoch}")
    
    def train(self, train_loader, val_loader):
        """Main training loop"""
        num_epochs = self.config['training']['epochs']
        save_frequency = self.config['training']['save_frequency']
        
        print(f"Starting training for {num_epochs} epochs...")
        
        for epoch in range(self.epoch, num_epochs):
            self.epoch = epoch
            
            # Train
            train_g_loss, train_d_loss, train_d_acc = self.train_epoch(train_loader, epoch)
            
            # Validate
            val_loss, val_mse, val_mae = self.validate(val_loader, epoch)
            
            # Update schedulers
            self.scheduler_g.step(val_loss)
            self.scheduler_d.step(val_loss)
            
            # Print statistics
            print(f"\nEpoch {epoch}/{num_epochs}")
            print(f"Train - G_loss: {train_g_loss:.4f}, D_loss: {train_d_loss:.4f}, D_acc: {train_d_acc:.3f}")
            print(f"Val - Loss: {val_loss:.4f}, MSE: {val_mse:.4f}, MAE: {val_mae:.4f}")
            
            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
            
            if (epoch + 1) % save_frequency == 0 or is_best:
                self.save_checkpoint(is_best)
        
        print("Training completed!")
        
        if self.writer:
            self.writer.close()


def main():
    parser = argparse.ArgumentParser(description='Train ConvLSTM-GAN')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config file')
    parser.add_argument('--resume', action='store_true', help='Resume from checkpoint')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Create dataloaders
    data_path = Path(config['data']['processed_dir']) / 'processed_data.npy'
    
    if not data_path.exists():
        print(f"Processed data not found at {data_path}")
        print("Please run data download and preprocessing first")
        return
    
    train_loader, val_loader, test_loader = create_dataloaders(str(data_path), config)
    
    # Create trainer
    trainer = Trainer(config, resume=args.resume)
    
    # Train
    trainer.train(train_loader, val_loader)


if __name__ == '__main__':
    main()
