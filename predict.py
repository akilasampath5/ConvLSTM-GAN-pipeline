"""
Prediction and inference script for ConvLSTM-GAN
"""
import torch
import yaml
import argparse
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import xarray as xr
from datetime import datetime, timedelta
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.gan import ConvLSTMGAN


class Predictor:
    """Prediction pipeline for trained ConvLSTM-GAN"""
    
    def __init__(self, config: dict, checkpoint_path: str):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Using device: {self.device}")
        
        # Load model
        self.model = ConvLSTMGAN(
            input_channels=config['model']['input_channels'],
            output_channels=config['model']['input_channels'],
            hidden_dims=config['model']['hidden_channels'],
            discriminator_channels=config['model']['discriminator_channels'],
            use_perceptual_loss=False  # Not needed for inference
        ).to(self.device)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Loaded model from {checkpoint_path}")
        
        # Load statistics for denormalization
        stats_path = Path(config['data']['processed_dir']) / 'statistics.npy'
        if stats_path.exists():
            self.stats = np.load(stats_path, allow_pickle=True).item()
        else:
            self.stats = None
            print("Warning: Statistics file not found. Using raw predictions.")
        
        # Create output directory
        self.output_dir = Path(config['prediction']['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def predict(self, input_data: np.ndarray, num_steps: int = None) -> np.ndarray:
        """
        Generate predictions
        
        Args:
            input_data: Input sequence [T_in, C, H, W]
            num_steps: Number of future timesteps to predict
        
        Returns:
            Predictions [T_out, C, H, W]
        """
        if num_steps is None:
            num_steps = self.config['model']['output_length']
        
        # Convert to tensor
        input_tensor = torch.from_numpy(input_data).float().unsqueeze(0).to(self.device)
        
        # Generate predictions
        with torch.no_grad():
            predictions = self.model.generate(input_tensor, num_steps)
        
        # Convert back to numpy
        predictions = predictions.squeeze(0).cpu().numpy()
        
        return predictions
    
    def denormalize(self, data: np.ndarray) -> np.ndarray:
        """Denormalize data using saved statistics"""
        if self.stats is None:
            return data
        
        denormalized = np.zeros_like(data)
        
        for c in range(data.shape[1]):
            channel_stats = self.stats[f'channel_{c}']
            mean = channel_stats['mean']
            std = channel_stats['std']
            
            denormalized[:, c, :, :] = data[:, c, :, :] * std + mean
        
        return denormalized
    
    def visualize_predictions(
        self,
        input_seq: np.ndarray,
        predictions: np.ndarray,
        target_seq: np.ndarray = None,
        save_path: str = None
    ):
        """
        Visualize input, predictions, and optionally targets
        
        Args:
            input_seq: Input sequence [T_in, C, H, W]
            predictions: Predicted sequence [T_out, C, H, W]
            target_seq: Ground truth (optional) [T_out, C, H, W]
            save_path: Path to save figure
        """
        num_channels = input_seq.shape[1]
        num_pred_steps = predictions.shape[0]
        
        # Create figure
        if target_seq is not None:
            fig, axes = plt.subplots(num_channels, num_pred_steps + 2, figsize=(4 * num_pred_steps, 4 * num_channels))
        else:
            fig, axes = plt.subplots(num_channels, num_pred_steps + 1, figsize=(4 * num_pred_steps, 4 * num_channels))
        
        if num_channels == 1:
            axes = axes.reshape(1, -1)
        
        for c in range(num_channels):
            # Plot last input frame
            ax = axes[c, 0]
            im = ax.imshow(input_seq[-1, c], cmap='viridis')
            ax.set_title(f'Input (t=0)\nChannel {c}')
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046)
            
            # Plot predictions
            for t in range(num_pred_steps):
                ax = axes[c, t + 1]
                im = ax.imshow(predictions[t, c], cmap='viridis')
                ax.set_title(f'Prediction (t={t+1})\nChannel {c}')
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046)
            
            # Plot target if available
            if target_seq is not None:
                # Show error map for last timestep
                ax = axes[c, -1]
                error = np.abs(predictions[-1, c] - target_seq[-1, c])
                im = ax.imshow(error, cmap='hot')
                ax.set_title(f'Error (t={num_pred_steps})\nChannel {c}')
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def save_to_netcdf(
        self,
        predictions: np.ndarray,
        start_time: datetime,
        output_path: str,
        coords: dict = None
    ):
        """
        Save predictions to NetCDF file
        
        Args:
            predictions: Predictions [T, C, H, W]
            start_time: Starting datetime
            output_path: Output file path
            coords: Dictionary with coordinate arrays (lat, lon)
        """
        num_steps, num_channels, height, width = predictions.shape
        
        # Create time coordinate
        times = [start_time + timedelta(hours=6*i) for i in range(num_steps)]
        
        # Create spatial coordinates if not provided
        if coords is None:
            lat = np.linspace(-90, 90, height)
            lon = np.linspace(-180, 180, width)
        else:
            lat = coords['lat']
            lon = coords['lon']
        
        # Channel names
        variable_names = self.config['data'].get('variables', [f'var_{i}' for i in range(num_channels)])
        
        # Create xarray Dataset
        data_vars = {}
        for i, var_name in enumerate(variable_names[:num_channels]):
            data_vars[var_name] = (
                ['time', 'lat', 'lon'],
                predictions[:, i, :, :]
            )
        
        ds = xr.Dataset(
            data_vars=data_vars,
            coords={
                'time': times,
                'lat': lat,
                'lon': lon
            }
        )
        
        # Add metadata
        ds.attrs['description'] = 'ConvLSTM-GAN predictions'
        ds.attrs['creation_date'] = datetime.now().isoformat()
        ds.attrs['model'] = 'ConvLSTM-GAN'
        
        # Save to NetCDF
        ds.to_netcdf(output_path)
        print(f"Saved predictions to {output_path}")
    
    def evaluate_metrics(self, predictions: np.ndarray, targets: np.ndarray) -> dict:
        """
        Compute evaluation metrics
        
        Args:
            predictions: Predicted sequence [T, C, H, W]
            targets: Ground truth sequence [T, C, H, W]
        
        Returns:
            Dictionary of metrics
        """
        mse = np.mean((predictions - targets) ** 2)
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(mse)
        
        # Per-timestep metrics
        timestep_mse = np.mean((predictions - targets) ** 2, axis=(1, 2, 3))
        timestep_mae = np.mean(np.abs(predictions - targets), axis=(1, 2, 3))
        
        # Per-channel metrics
        channel_mse = np.mean((predictions - targets) ** 2, axis=(0, 2, 3))
        channel_mae = np.mean(np.abs(predictions - targets), axis=(0, 2, 3))
        
        metrics = {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'timestep_mse': timestep_mse.tolist(),
            'timestep_mae': timestep_mae.tolist(),
            'channel_mse': channel_mse.tolist(),
            'channel_mae': channel_mae.tolist()
        }
        
        return metrics


def main():
    parser = argparse.ArgumentParser(description='Generate predictions with ConvLSTM-GAN')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config file')
    parser.add_argument('--checkpoint', type=str, default=None, help='Path to checkpoint file')
    parser.add_argument('--input', type=str, required=True, help='Path to input data')
    parser.add_argument('--steps', type=int, default=None, help='Number of steps to predict')
    parser.add_argument('--visualize', action='store_true', help='Generate visualizations')
    parser.add_argument('--save-netcdf', action='store_true', help='Save predictions as NetCDF')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    # Get checkpoint path
    if args.checkpoint is None:
        checkpoint_path = Path(config['training']['save_dir']) / 'best_model.pth'
    else:
        checkpoint_path = args.checkpoint
    
    # Create predictor
    predictor = Predictor(config, checkpoint_path)
    
    # Load input data
    input_data = np.load(args.input)
    print(f"Loaded input data: {input_data.shape}")
    
    # Make sure we have enough timesteps
    input_length = config['model']['input_length']
    if len(input_data) < input_length:
        raise ValueError(f"Input data has {len(input_data)} timesteps, but model requires {input_length}")
    
    # Use last input_length timesteps
    input_seq = input_data[-input_length:]
    
    # Generate predictions
    print("Generating predictions...")
    predictions = predictor.predict(input_seq, num_steps=args.steps)
    print(f"Generated predictions: {predictions.shape}")
    
    # Denormalize
    predictions_denorm = predictor.denormalize(predictions)
    
    # Save predictions
    output_path = predictor.output_dir / 'predictions.npy'
    np.save(output_path, predictions_denorm)
    print(f"Saved predictions to {output_path}")
    
    # Visualize
    if args.visualize or config['prediction']['generate_plots']:
        print("Generating visualizations...")
        viz_path = predictor.output_dir / 'predictions.png'
        predictor.visualize_predictions(
            input_seq,
            predictions_denorm,
            save_path=str(viz_path)
        )
    
    # Save as NetCDF
    if args.save_netcdf or config['prediction']['save_netcdf']:
        print("Saving as NetCDF...")
        netcdf_path = predictor.output_dir / 'predictions.nc'
        predictor.save_to_netcdf(
            predictions_denorm,
            start_time=datetime.now(),
            output_path=str(netcdf_path)
        )
    
    print("Prediction completed!")


if __name__ == '__main__':
    main()
