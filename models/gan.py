"""
GAN architecture combining ConvLSTM for spatial-temporal prediction
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
from models.convlstm import ConvLSTMEncoder, ConvLSTMDecoder


class ConvLSTMGenerator(nn.Module):
    """Generator using ConvLSTM for spatial-temporal prediction"""
    
    def __init__(
        self,
        input_channels: int,
        hidden_dims: List[int],
        output_channels: int,
        kernel_size: int = 3,
        num_layers: int = 3
    ):
        super(ConvLSTMGenerator, self).__init__()
        
        self.encoder = ConvLSTMEncoder(
            input_channels=input_channels,
            hidden_dims=hidden_dims,
            kernel_size=kernel_size,
            num_layers=num_layers
        )
        
        self.decoder = ConvLSTMDecoder(
            hidden_dims=hidden_dims,
            output_channels=output_channels,
            kernel_size=kernel_size,
            num_layers=num_layers
        )
    
    def forward(
        self,
        x: torch.Tensor,
        target_len: int,
        teacher_forcing_input: torch.Tensor = None,
        teacher_forcing_ratio: float = 0.0
    ):
        """
        Args:
            x: Input sequence [B, T_in, C, H, W]
            target_len: Number of future timesteps to predict
            teacher_forcing_input: Ground truth for teacher forcing
            teacher_forcing_ratio: Probability of using teacher forcing
        
        Returns:
            Predicted sequence [B, T_out, C, H, W]
        """
        # Encode input sequence
        encoded_state = self.encoder(x)
        
        # Decode to generate predictions
        predictions = self.decoder(
            initial_state=encoded_state,
            target_len=target_len,
            teacher_forcing_input=teacher_forcing_input,
            teacher_forcing_ratio=teacher_forcing_ratio
        )
        
        return predictions


class SpatialTemporalDiscriminator(nn.Module):
    """Discriminator for spatial-temporal sequences"""
    
    def __init__(
        self,
        input_channels: int,
        hidden_channels: List[int] = [32, 64, 128],
        kernel_size: int = 3
    ):
        """
        Args:
            input_channels: Number of input channels
            hidden_channels: List of channel dimensions for each conv layer
            kernel_size: Convolutional kernel size
        """
        super(SpatialTemporalDiscriminator, self).__init__()
        
        self.input_channels = input_channels
        
        # 3D convolutions to process spatial-temporal data
        layers = []
        in_channels = input_channels
        
        for out_channels in hidden_channels:
            layers.extend([
                nn.Conv3d(
                    in_channels,
                    out_channels,
                    kernel_size=(3, kernel_size, kernel_size),
                    stride=(1, 2, 2),
                    padding=(1, kernel_size // 2, kernel_size // 2)
                ),
                nn.LeakyReLU(0.2, inplace=True),
                nn.BatchNorm3d(out_channels)
            ])
            in_channels = out_channels
        
        self.conv_layers = nn.Sequential(*layers)
        
        # Global pooling and final classification
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.fc = nn.Linear(hidden_channels[-1], 1)
    
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: Input sequence [B, T, C, H, W]
        
        Returns:
            Discriminator score [B, 1]
        """
        # Reshape to [B, C, T, H, W] for Conv3D
        b, t, c, h, w = x.shape
        x = x.permute(0, 2, 1, 3, 4)
        
        # Apply convolutions
        features = self.conv_layers(x)
        
        # Global pooling
        pooled = self.global_pool(features)
        pooled = pooled.view(b, -1)
        
        # Classification
        out = self.fc(pooled)
        
        return out


class PatchDiscriminator(nn.Module):
    """PatchGAN discriminator for better spatial detail"""
    
    def __init__(
        self,
        input_channels: int,
        hidden_channels: List[int] = [64, 128, 256, 512]
    ):
        super(PatchDiscriminator, self).__init__()
        
        layers = []
        in_channels = input_channels
        
        for i, out_channels in enumerate(hidden_channels):
            layers.extend([
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=2 if i < len(hidden_channels) - 1 else 1,
                    padding=1
                ),
                nn.LeakyReLU(0.2, inplace=True)
            ])
            
            if i > 0:
                layers.append(nn.BatchNorm2d(out_channels))
            
            in_channels = out_channels
        
        # Final layer
        layers.append(nn.Conv2d(hidden_channels[-1], 1, kernel_size=4, padding=1))
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: Single frame [B, C, H, W] or sequence [B, T, C, H, W]
        
        Returns:
            Patch scores
        """
        if x.dim() == 5:
            # Average over time dimension
            x = x.mean(dim=1)
        
        return self.model(x)


class PerceptualLoss(nn.Module):
    """Perceptual loss using VGG features"""
    
    def __init__(self):
        super(PerceptualLoss, self).__init__()
        
        # Use VGG16 features
        try:
            from torchvision.models import vgg16, VGG16_Weights
            vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        except:
            from torchvision.models import vgg16
            vgg = vgg16(pretrained=True)
        
        # Extract features from multiple layers
        self.feature_extractor = nn.Sequential(*list(vgg.features)[:16]).eval()
        
        # Freeze parameters
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor):
        """
        Args:
            pred: Predicted sequence [B, T, C, H, W]
            target: Ground truth sequence [B, T, C, H, W]
        
        Returns:
            Perceptual loss
        """
        b, t, c, h, w = pred.shape
        
        # Reshape to process all frames
        pred_frames = pred.view(b * t, c, h, w)
        target_frames = target.view(b * t, c, h, w)
        
        # Convert to 3-channel if needed
        if c == 1:
            pred_frames = pred_frames.repeat(1, 3, 1, 1)
            target_frames = target_frames.repeat(1, 3, 1, 1)
        elif c == 2:
            # Duplicate one channel
            pred_frames = torch.cat([pred_frames, pred_frames[:, :1, :, :]], dim=1)
            target_frames = torch.cat([target_frames, target_frames[:, :1, :, :]], dim=1)
        
        # Extract features
        pred_features = self.feature_extractor(pred_frames)
        target_features = self.feature_extractor(target_frames)
        
        # Compute L1 loss in feature space
        loss = F.l1_loss(pred_features, target_features)
        
        return loss


class ConvLSTMGAN(nn.Module):
    """Complete GAN model with ConvLSTM generator"""
    
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        hidden_dims: List[int] = [64, 128, 64],
        discriminator_channels: List[int] = [32, 64, 128],
        use_perceptual_loss: bool = True
    ):
        super(ConvLSTMGAN, self).__init__()
        
        self.generator = ConvLSTMGenerator(
            input_channels=input_channels,
            hidden_dims=hidden_dims,
            output_channels=output_channels,
            num_layers=len(hidden_dims)
        )
        
        self.discriminator = SpatialTemporalDiscriminator(
            input_channels=output_channels,
            hidden_channels=discriminator_channels
        )
        
        self.use_perceptual_loss = use_perceptual_loss
        if use_perceptual_loss:
            self.perceptual_loss = PerceptualLoss()
    
    def generate(self, x: torch.Tensor, target_len: int):
        """Generate predictions"""
        return self.generator(x, target_len)
    
    def discriminate(self, x: torch.Tensor):
        """Discriminate real vs fake sequences"""
        return self.discriminator(x)
    
    def compute_generator_loss(
        self,
        real_sequences: torch.Tensor,
        fake_sequences: torch.Tensor,
        adversarial_weight: float = 0.1,
        reconstruction_weight: float = 1.0,
        perceptual_weight: float = 0.5
    ):
        """
        Compute generator loss
        
        Args:
            real_sequences: Ground truth [B, T, C, H, W]
            fake_sequences: Generated sequences [B, T, C, H, W]
            adversarial_weight: Weight for adversarial loss
            reconstruction_weight: Weight for reconstruction loss
            perceptual_weight: Weight for perceptual loss
        
        Returns:
            Total generator loss and loss components
        """
        # Adversarial loss (fool discriminator)
        fake_scores = self.discriminate(fake_sequences)
        adversarial_loss = F.binary_cross_entropy_with_logits(
            fake_scores,
            torch.ones_like(fake_scores)
        )
        
        # Reconstruction loss (L1)
        reconstruction_loss = F.l1_loss(fake_sequences, real_sequences)
        
        # Perceptual loss
        if self.use_perceptual_loss:
            perceptual_loss = self.perceptual_loss(fake_sequences, real_sequences)
        else:
            perceptual_loss = torch.tensor(0.0, device=fake_sequences.device)
        
        # Total loss
        total_loss = (
            adversarial_weight * adversarial_loss +
            reconstruction_weight * reconstruction_loss +
            perceptual_weight * perceptual_loss
        )
        
        return total_loss, {
            'adversarial': adversarial_loss.item(),
            'reconstruction': reconstruction_loss.item(),
            'perceptual': perceptual_loss.item() if self.use_perceptual_loss else 0.0
        }
    
    def compute_discriminator_loss(
        self,
        real_sequences: torch.Tensor,
        fake_sequences: torch.Tensor
    ):
        """
        Compute discriminator loss
        
        Args:
            real_sequences: Ground truth [B, T, C, H, W]
            fake_sequences: Generated sequences [B, T, C, H, W]
        
        Returns:
            Discriminator loss and accuracy
        """
        # Real sequences
        real_scores = self.discriminate(real_sequences)
        real_loss = F.binary_cross_entropy_with_logits(
            real_scores,
            torch.ones_like(real_scores)
        )
        
        # Fake sequences
        fake_scores = self.discriminate(fake_sequences.detach())
        fake_loss = F.binary_cross_entropy_with_logits(
            fake_scores,
            torch.zeros_like(fake_scores)
        )
        
        # Total discriminator loss
        d_loss = (real_loss + fake_loss) / 2
        
        # Compute accuracy
        real_acc = (torch.sigmoid(real_scores) > 0.5).float().mean()
        fake_acc = (torch.sigmoid(fake_scores) < 0.5).float().mean()
        accuracy = (real_acc + fake_acc) / 2
        
        return d_loss, accuracy.item()


if __name__ == '__main__':
    # Test GAN
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = ConvLSTMGAN(
        input_channels=2,
        output_channels=2,
        hidden_dims=[64, 128, 64],
        discriminator_channels=[32, 64, 128]
    ).to(device)
    
    # Test data
    input_seq = torch.randn(4, 10, 2, 64, 64).to(device)
    target_seq = torch.randn(4, 5, 2, 64, 64).to(device)
    
    # Generate
    fake_seq = model.generate(input_seq, target_len=5)
    print(f"Generated sequence shape: {fake_seq.shape}")
    
    # Compute losses
    g_loss, g_components = model.compute_generator_loss(target_seq, fake_seq)
    d_loss, d_acc = model.compute_discriminator_loss(target_seq, fake_seq)
    
    print(f"Generator loss: {g_loss.item():.4f}")
    print(f"Discriminator loss: {d_loss.item():.4f}, Accuracy: {d_acc:.4f}")
