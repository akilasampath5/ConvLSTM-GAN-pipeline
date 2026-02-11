"""
ConvLSTM implementation for spatial-temporal modeling
"""
import torch
import torch.nn as nn
from typing import Tuple, List


class ConvLSTMCell(nn.Module):
    """Convolutional LSTM cell"""
    
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: int, bias: bool = True):
        """
        Args:
            input_dim: Number of input channels
            hidden_dim: Number of hidden channels
            kernel_size: Size of convolutional kernel
            bias: Whether to use bias
        """
        super(ConvLSTMCell, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        self.bias = bias
        
        # Convolutional gates: input, forget, cell, output
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=self.padding,
            bias=bias
        )
    
    def forward(self, input_tensor: torch.Tensor, cur_state: Tuple[torch.Tensor, torch.Tensor]):
        """
        Args:
            input_tensor: [B, C, H, W]
            cur_state: Tuple of (h, c) where each is [B, hidden_dim, H, W]
        
        Returns:
            h_next, c_next: Next hidden and cell states
        """
        h_cur, c_cur = cur_state
        
        # Concatenate input and hidden state
        combined = torch.cat([input_tensor, h_cur], dim=1)
        
        # Compute gates
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        
        i = torch.sigmoid(cc_i)  # Input gate
        f = torch.sigmoid(cc_f)  # Forget gate
        o = torch.sigmoid(cc_o)  # Output gate
        g = torch.tanh(cc_g)     # Cell gate
        
        # Update cell state
        c_next = f * c_cur + i * g
        
        # Update hidden state
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next
    
    def init_hidden(self, batch_size: int, image_size: Tuple[int, int], device: torch.device):
        """Initialize hidden and cell states"""
        height, width = image_size
        return (
            torch.zeros(batch_size, self.hidden_dim, height, width, device=device),
            torch.zeros(batch_size, self.hidden_dim, height, width, device=device)
        )


class ConvLSTM(nn.Module):
    """Multi-layer ConvLSTM"""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        kernel_size: int,
        num_layers: int,
        batch_first: bool = True,
        bias: bool = True,
        return_all_layers: bool = False
    ):
        """
        Args:
            input_dim: Number of input channels
            hidden_dims: List of hidden dimensions for each layer
            kernel_size: Convolutional kernel size
            num_layers: Number of LSTM layers
            batch_first: Whether batch is first dimension
            bias: Whether to use bias
            return_all_layers: Whether to return outputs from all layers
        """
        super(ConvLSTM, self).__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        self.bias = bias
        self.return_all_layers = return_all_layers
        
        # Create LSTM cells
        cell_list = []
        for i in range(num_layers):
            cur_input_dim = input_dim if i == 0 else hidden_dims[i - 1]
            cell_list.append(
                ConvLSTMCell(
                    input_dim=cur_input_dim,
                    hidden_dim=hidden_dims[i],
                    kernel_size=kernel_size,
                    bias=bias
                )
            )
        
        self.cell_list = nn.ModuleList(cell_list)
    
    def forward(
        self,
        input_tensor: torch.Tensor,
        hidden_state: List[Tuple[torch.Tensor, torch.Tensor]] = None
    ):
        """
        Args:
            input_tensor: [B, T, C, H, W] or [T, B, C, H, W]
            hidden_state: List of (h, c) tuples for each layer
        
        Returns:
            layer_output_list: List of outputs from each layer
            last_state_list: List of final (h, c) states for each layer
        """
        if not self.batch_first:
            # Convert to batch first: [T, B, C, H, W] -> [B, T, C, H, W]
            input_tensor = input_tensor.permute(1, 0, 2, 3, 4)
        
        b, seq_len, _, h, w = input_tensor.size()
        
        # Initialize hidden states if not provided
        if hidden_state is None:
            hidden_state = self._init_hidden(batch_size=b, image_size=(h, w), device=input_tensor.device)
        
        layer_output_list = []
        last_state_list = []
        
        cur_layer_input = input_tensor
        
        for layer_idx in range(self.num_layers):
            h, c = hidden_state[layer_idx]
            output_inner = []
            
            for t in range(seq_len):
                h, c = self.cell_list[layer_idx](
                    input_tensor=cur_layer_input[:, t, :, :, :],
                    cur_state=[h, c]
                )
                output_inner.append(h)
            
            layer_output = torch.stack(output_inner, dim=1)
            cur_layer_input = layer_output
            
            layer_output_list.append(layer_output)
            last_state_list.append((h, c))
        
        if not self.return_all_layers:
            layer_output_list = layer_output_list[-1:]
            last_state_list = last_state_list[-1:]
        
        return layer_output_list, last_state_list
    
    def _init_hidden(self, batch_size: int, image_size: Tuple[int, int], device: torch.device):
        """Initialize hidden states for all layers"""
        init_states = []
        for i in range(self.num_layers):
            init_states.append(
                self.cell_list[i].init_hidden(batch_size, image_size, device)
            )
        return init_states


class ConvLSTMEncoder(nn.Module):
    """ConvLSTM Encoder for sequence encoding"""
    
    def __init__(
        self,
        input_channels: int,
        hidden_dims: List[int],
        kernel_size: int = 3,
        num_layers: int = 3
    ):
        super(ConvLSTMEncoder, self).__init__()
        
        self.convlstm = ConvLSTM(
            input_dim=input_channels,
            hidden_dims=hidden_dims,
            kernel_size=kernel_size,
            num_layers=num_layers,
            batch_first=True,
            return_all_layers=False
        )
    
    def forward(self, x: torch.Tensor):
        """
        Args:
            x: [B, T, C, H, W]
        
        Returns:
            Final hidden state for generation
        """
        _, last_states = self.convlstm(x)
        return last_states


class ConvLSTMDecoder(nn.Module):
    """ConvLSTM Decoder for sequence generation"""
    
    def __init__(
        self,
        hidden_dims: List[int],
        output_channels: int,
        kernel_size: int = 3,
        num_layers: int = 3
    ):
        super(ConvLSTMDecoder, self).__init__()
        
        self.hidden_dims = hidden_dims
        self.output_channels = output_channels
        
        # ConvLSTM for decoding
        self.convlstm = ConvLSTM(
            input_dim=output_channels,  # Will use own output as input
            hidden_dims=hidden_dims,
            kernel_size=kernel_size,
            num_layers=num_layers,
            batch_first=True,
            return_all_layers=False
        )
        
        # Output projection
        self.output_conv = nn.Conv2d(
            hidden_dims[-1],
            output_channels,
            kernel_size=1
        )
    
    def forward(
        self,
        initial_state: List[Tuple[torch.Tensor, torch.Tensor]],
        target_len: int,
        teacher_forcing_input: torch.Tensor = None,
        teacher_forcing_ratio: float = 0.0
    ):
        """
        Args:
            initial_state: Initial hidden states from encoder
            target_len: Number of timesteps to generate
            teacher_forcing_input: Ground truth for teacher forcing [B, T, C, H, W]
            teacher_forcing_ratio: Probability of using teacher forcing
        
        Returns:
            Generated sequence [B, T, C, H, W]
        """
        b, _, h, w = initial_state[0][0].shape
        
        # Initialize with zeros
        current_input = torch.zeros(b, 1, self.output_channels, h, w, device=initial_state[0][0].device)
        
        outputs = []
        hidden_state = initial_state
        
        for t in range(target_len):
            # Use teacher forcing?
            if teacher_forcing_input is not None and torch.rand(1).item() < teacher_forcing_ratio:
                current_input = teacher_forcing_input[:, t:t+1, :, :, :]
            
            # Generate next frame
            output, hidden_state = self.convlstm(current_input, hidden_state)
            output = output[0]  # Get output from last layer
            
            # Project to output channels
            frame = self.output_conv(output[:, -1, :, :, :])  # [B, C, H, W]
            outputs.append(frame)
            
            # Use generated frame as next input
            current_input = frame.unsqueeze(1)  # [B, 1, C, H, W]
        
        # Stack outputs
        output_sequence = torch.stack(outputs, dim=1)  # [B, T, C, H, W]
        
        return output_sequence


if __name__ == '__main__':
    # Test ConvLSTM
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Create encoder
    encoder = ConvLSTMEncoder(
        input_channels=2,
        hidden_dims=[64, 128, 64],
        num_layers=3
    ).to(device)
    
    # Create decoder
    decoder = ConvLSTMDecoder(
        hidden_dims=[64, 128, 64],
        output_channels=2,
        num_layers=3
    ).to(device)
    
    # Test input
    x = torch.randn(4, 10, 2, 64, 64).to(device)  # [B, T, C, H, W]
    
    # Encode
    encoded_state = encoder(x)
    print(f"Encoded state: {[s[0].shape for s in encoded_state]}")
    
    # Decode
    output = decoder(encoded_state, target_len=5)
    print(f"Output shape: {output.shape}")  # Should be [4, 5, 2, 64, 64]
