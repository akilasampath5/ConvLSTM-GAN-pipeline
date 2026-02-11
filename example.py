"""
Simple example demonstrating ConvLSTM-GAN on synthetic data
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent))

from models.gan import ConvLSTMGAN


def generate_synthetic_data(num_timesteps=100, height=64, width=64):
    """Generate synthetic spatial-temporal data"""
    print("Generating synthetic data...")
    
    data = np.zeros((num_timesteps, 2, height, width))
    
    for t in range(num_timesteps):
        x = np.linspace(0, 4*np.pi, width)
        y = np.linspace(0, 4*np.pi, height)
        X, Y = np.meshgrid(x, y)
        
        # Moving wave pattern
        data[t, 0] = np.sin(X + t*0.1) * np.cos(Y + t*0.1)
        
        # Expanding circles
        r = np.sqrt((X - 2*np.pi)**2 + (Y - 2*np.pi)**2)
        data[t, 1] = np.sin(r - t*0.1)
    
    # Normalize
    for c in range(2):
        mean = data[:, c].mean()
        std = data[:, c].std()
        data[:, c] = (data[:, c] - mean) / std
    
    return data.astype(np.float32)


def main():
    print("=" * 60)
    print("ConvLSTM-GAN Simple Example")
    print("=" * 60)
    
    # Setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}")
    
    # Generate data
    data = generate_synthetic_data(num_timesteps=50)
    print(f"Data shape: {data.shape}")
    
    # Create sequences
    input_length = 10
    output_length = 5
    
    input_seq = data[:input_length]
    target_seq = data[input_length:input_length + output_length]
    
    # Convert to tensors
    input_tensor = torch.from_numpy(input_seq).unsqueeze(0).to(device)
    target_tensor = torch.from_numpy(target_seq).unsqueeze(0).to(device)
    
    print(f"\nInput sequence shape: {input_tensor.shape}")
    print(f"Target sequence shape: {target_tensor.shape}")
    
    # Initialize model
    print("\nInitializing model...")
    model = ConvLSTMGAN(
        input_channels=2,
        output_channels=2,
        hidden_dims=[32, 64, 32],
        discriminator_channels=[16, 32, 64],
        use_perceptual_loss=False  # Disable for quick demo
    ).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # Generate predictions (untrained model)
    print("\nGenerating predictions (untrained model)...")
    model.eval()
    with torch.no_grad():
        predictions = model.generate(input_tensor, target_len=output_length)
    
    print(f"Predictions shape: {predictions.shape}")
    
    # Convert to numpy
    input_np = input_tensor.squeeze(0).cpu().numpy()
    pred_np = predictions.squeeze(0).cpu().numpy()
    target_np = target_tensor.squeeze(0).cpu().numpy()
    
    # Compute metrics
    mse = np.mean((pred_np - target_np) ** 2)
    mae = np.mean(np.abs(pred_np - target_np))
    
    print(f"\nMetrics (untrained model):")
    print(f"  MSE: {mse:.4f}")
    print(f"  MAE: {mae:.4f}")
    print(f"  RMSE: {np.sqrt(mse):.4f}")
    
    # Visualize
    print("\nGenerating visualization...")
    fig, axes = plt.subplots(3, output_length, figsize=(3*output_length, 9))
    
    for t in range(output_length):
        # Last input frame (shown only once)
        if t == 0:
            axes[0, t].imshow(input_np[-1, 0], cmap='viridis')
            axes[0, t].set_ylabel('Input\n(t=0)', fontsize=10)
        else:
            axes[0, t].axis('off')
        axes[0, t].set_title(f't={t+1}')
        
        # Prediction
        axes[1, t].imshow(pred_np[t, 0], cmap='viridis')
        if t == 0:
            axes[1, t].set_ylabel('Prediction\n(untrained)', fontsize=10)
        
        # Target
        axes[2, t].imshow(target_np[t, 0], cmap='viridis')
        if t == 0:
            axes[2, t].set_ylabel('Ground Truth', fontsize=10)
    
    for ax in axes.flat:
        ax.axis('off')
    
    plt.suptitle('ConvLSTM-GAN Predictions (Untrained Model)', fontsize=14, y=0.98)
    plt.tight_layout()
    
    # Save figure
    output_dir = Path('outputs')
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / 'example_predictions.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Saved visualization to {output_path}")
    
    print("\n" + "=" * 60)
    print("Example completed!")
    print("=" * 60)
    print("\nNote: This was an untrained model for demonstration.")
    print("To train the model properly, run: python train.py")
    print("=" * 60)


if __name__ == '__main__':
    main()
