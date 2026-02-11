"""
Dataset class for spatial-temporal data
"""
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
from typing import Tuple, Optional


class SpatialTemporalDataset(Dataset):
    """Dataset for spatial-temporal sequences"""
    
    def __init__(
        self,
        data_path: str,
        input_length: int = 10,
        output_length: int = 5,
        stride: int = 1,
        transform: Optional[callable] = None
    ):
        """
        Args:
            data_path: Path to processed data (.npy file)
            input_length: Number of input timesteps
            output_length: Number of output timesteps to predict
            stride: Stride for creating sequences
            transform: Optional transform to apply
        """
        self.data = np.load(data_path)  # Shape: [T, C, H, W]
        self.input_length = input_length
        self.output_length = output_length
        self.stride = stride
        self.transform = transform
        
        # Calculate valid sequence indices
        self.total_length = input_length + output_length
        self.num_sequences = (len(self.data) - self.total_length) // stride + 1
        
        print(f"Dataset loaded: {self.data.shape}")
        print(f"Number of sequences: {self.num_sequences}")
    
    def __len__(self):
        return self.num_sequences
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get a sequence pair
        
        Returns:
            input_seq: [input_length, C, H, W]
            target_seq: [output_length, C, H, W]
        """
        start_idx = idx * self.stride
        end_idx = start_idx + self.total_length
        
        # Extract sequence
        sequence = self.data[start_idx:end_idx]
        
        # Split into input and target
        input_seq = sequence[:self.input_length]
        target_seq = sequence[self.input_length:]
        
        # Convert to tensors
        input_seq = torch.from_numpy(input_seq).float()
        target_seq = torch.from_numpy(target_seq).float()
        
        # Apply transforms
        if self.transform:
            input_seq = self.transform(input_seq)
            target_seq = self.transform(target_seq)
        
        return input_seq, target_seq


class DataAugmentation:
    """Data augmentation for spatial data"""
    
    def __init__(self, flip_prob: float = 0.5, rotate_prob: float = 0.3):
        self.flip_prob = flip_prob
        self.rotate_prob = rotate_prob
    
    def __call__(self, sequence: torch.Tensor) -> torch.Tensor:
        """
        Apply augmentation to sequence
        
        Args:
            sequence: [T, C, H, W]
        
        Returns:
            Augmented sequence
        """
        # Horizontal flip
        if torch.rand(1).item() < self.flip_prob:
            sequence = torch.flip(sequence, dims=[-1])
        
        # Vertical flip
        if torch.rand(1).item() < self.flip_prob:
            sequence = torch.flip(sequence, dims=[-2])
        
        # Rotation (90, 180, 270 degrees)
        if torch.rand(1).item() < self.rotate_prob:
            k = torch.randint(1, 4, (1,)).item()
            sequence = torch.rot90(sequence, k, dims=[-2, -1])
        
        return sequence


def create_dataloaders(
    data_path: str,
    config: dict,
    train_split: float = 0.8,
    val_split: float = 0.1
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders
    
    Args:
        data_path: Path to processed data
        config: Configuration dictionary
        train_split: Fraction of data for training
        val_split: Fraction of data for validation
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Load data to get size
    data = np.load(data_path)
    total_timesteps = len(data)
    
    # Calculate split indices
    train_end = int(total_timesteps * train_split)
    val_end = int(total_timesteps * (train_split + val_split))
    
    # Split data
    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]
    
    # Save splits
    data_dir = Path(data_path).parent
    np.save(data_dir / 'train_data.npy', train_data)
    np.save(data_dir / 'val_data.npy', val_data)
    np.save(data_dir / 'test_data.npy', test_data)
    
    # Create datasets
    input_length = config['model']['input_length']
    output_length = config['model']['output_length']
    batch_size = config['training']['batch_size']
    
    # Training dataset with augmentation
    train_dataset = SpatialTemporalDataset(
        data_path=str(data_dir / 'train_data.npy'),
        input_length=input_length,
        output_length=output_length,
        stride=1,
        transform=DataAugmentation()
    )
    
    # Validation dataset (no augmentation)
    val_dataset = SpatialTemporalDataset(
        data_path=str(data_dir / 'val_data.npy'),
        input_length=input_length,
        output_length=output_length,
        stride=output_length  # No overlap
    )
    
    # Test dataset (no augmentation)
    test_dataset = SpatialTemporalDataset(
        data_path=str(data_dir / 'test_data.npy'),
        input_length=input_length,
        output_length=output_length,
        stride=output_length  # No overlap
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    import yaml
    
    # Load config
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Create dummy data for testing
    dummy_data = np.random.randn(1000, 2, 64, 64).astype(np.float32)
    data_dir = Path('data/processed')
    data_dir.mkdir(parents=True, exist_ok=True)
    np.save(data_dir / 'processed_data.npy', dummy_data)
    
    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        str(data_dir / 'processed_data.npy'),
        config
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test batch
    for input_seq, target_seq in train_loader:
        print(f"Input shape: {input_seq.shape}")
        print(f"Target shape: {target_seq.shape}")
        break
