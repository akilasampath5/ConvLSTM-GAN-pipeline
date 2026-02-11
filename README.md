# ConvLSTM-GAN Pipeline for Spatial-Temporal Prediction

A comprehensive pipeline for downloading spatial NetCDF data and using ConvLSTM-GAN to make predictions on spatial-temporal sequences.

## Features

- **Automated Data Download**: Support for ERA5, NOAA, NASA, and custom NetCDF sources
- **Advanced Architecture**: ConvLSTM-GAN combining recurrent spatial modeling with adversarial training
- **Complete Pipeline**: End-to-end workflow from data download to prediction
- **Automation**: Scheduled data updates, training, and prediction generation
- **Visualization**: Built-in plotting and NetCDF output support
- **Flexible Configuration**: YAML-based configuration for easy customization

## Architecture

### ConvLSTM-GAN

The model combines:
- **Generator**: ConvLSTM encoder-decoder for spatial-temporal sequence prediction
- **Discriminator**: 3D CNN to distinguish real vs generated sequences
- **Loss Functions**:
  - Adversarial loss (fool the discriminator)
  - Reconstruction loss (L1)
  - Perceptual loss (VGG features)

### Model Components

```
Input Sequence → ConvLSTM Encoder → Hidden State → ConvLSTM Decoder → Predictions
                                                          ↓
                                                   Discriminator
                                                          ↓
                                              Real/Fake Classification
```

## Installation

### Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- At least 16GB RAM

### Setup

```bash
# Clone or navigate to project directory
cd convlstm_gan_pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### CDS API Setup (for ERA5 data)

1. Register at https://cds.climate.copernicus.eu
2. Install API key:
```bash
# Create ~/.cdsapirc
cat > ~/.cdsapirc << EOF
url: https://cds.climate.copernicus.eu/api/v2
key: YOUR_UID:YOUR_API_KEY
EOF
```

## Configuration

Edit `configs/config.yaml` to customize:

### Data Configuration
```yaml
data:
  source: 'era5'  # Options: era5, noaa, nasa, custom
  variables:
    - '2m_temperature'
    - 'total_precipitation'
  area: [60, -10, 35, 30]  # [north, west, south, east]
  start_date: '2020-01-01'
  end_date: '2023-12-31'
```

### Model Configuration
```yaml
model:
  input_channels: 2
  hidden_channels: [64, 128, 64]
  input_length: 10   # Timesteps for input
  output_length: 5   # Timesteps to predict
  adversarial_weight: 0.1
  reconstruction_weight: 1.0
  perceptual_weight: 0.5
```

### Training Configuration
```yaml
training:
  batch_size: 8
  epochs: 100
  learning_rate_g: 0.0002
  learning_rate_d: 0.0002
  warmup_epochs: 5  # Train without adversarial loss
```

## Usage

### 1. Download and Preprocess Data

```bash
# Download NetCDF data
python utils/data_loader.py

# This will:
# - Download data based on config
# - Preprocess and normalize
# - Save to data/processed/processed_data.npy
```

### 2. Train the Model

```bash
# Train from scratch
python train.py

# Resume training from checkpoint
python train.py --resume

# Use custom config
python train.py --config configs/my_config.yaml
```

Training includes:
- Warmup phase (reconstruction only)
- GAN training phase (adversarial + reconstruction + perceptual)
- Automatic checkpointing
- TensorBoard logging

Monitor training:
```bash
tensorboard --logdir logs
```

### 3. Generate Predictions

```bash
# Generate predictions
python predict.py --input data/processed/processed_data.npy --visualize --save-netcdf

# Predict specific number of steps
python predict.py --input data/processed/processed_data.npy --steps 10

# Use specific checkpoint
python predict.py --input data/processed/processed_data.npy --checkpoint models/checkpoints/best_model.pth
```

Outputs:
- `outputs/predictions/predictions.npy` - Raw predictions
- `outputs/predictions/predictions.png` - Visualizations
- `outputs/predictions/predictions.nc` - NetCDF format

### 4. Automated Pipeline

```bash
# Run full pipeline once
python automate.py --mode once --task full

# Run specific task
python automate.py --mode once --task download
python automate.py --mode once --task train
python automate.py --mode once --task predict

# Run on schedule (continuous)
python automate.py --mode schedule
```

Schedule configuration in `config.yaml`:
```yaml
automation:
  enabled: true
  schedule: 'daily'  # daily, weekly, monthly
  download_time: '02:00'
  train_time: '03:00'
  predict_time: '06:00'
```

## Project Structure

```
convlstm_gan_pipeline/
├── configs/
│   └── config.yaml              # Main configuration
├── data/
│   ├── raw/                     # Downloaded NetCDF files
│   └── processed/               # Processed numpy arrays
├── models/
│   ├── convlstm.py             # ConvLSTM implementation
│   ├── gan.py                  # GAN architecture
│   └── checkpoints/            # Model checkpoints
├── utils/
│   ├── data_loader.py          # Data download and preprocessing
│   └── dataset.py              # PyTorch dataset
├── logs/                        # Training logs and TensorBoard
├── outputs/
│   └── predictions/            # Prediction outputs
├── notebooks/                   # Jupyter notebooks for analysis
├── train.py                    # Training script
├── predict.py                  # Prediction script
├── automate.py                 # Automation scheduler
├── requirements.txt
└── README.md
```

## Model Details

### ConvLSTM Architecture

**Encoder:**
- Input: [Batch, Time, Channels, Height, Width]
- Multiple ConvLSTM layers with increasing hidden dimensions
- Captures spatial-temporal patterns

**Decoder:**
- Initialized with encoder's final state
- Generates future timesteps autoregressively
- Output projection to match input channels

### GAN Training Strategy

1. **Warmup Phase** (first N epochs):
   - Train only with reconstruction loss
   - Stabilize generator before adversarial training

2. **GAN Phase**:
   - Alternate discriminator and generator updates
   - Multiple loss components weighted by config

3. **Loss Components**:
   - **Adversarial**: Fool discriminator to think predictions are real
   - **Reconstruction**: L1 loss between predictions and ground truth
   - **Perceptual**: Feature matching using VGG network

## Data Sources

### ERA5 (Recommended)
- High-quality reanalysis data
- Global coverage
- Hourly resolution
- Variables: temperature, precipitation, wind, pressure, etc.

### NOAA
- Various datasets (NCEP, GFS, etc.)
- Good for US-focused applications

### NASA
- MODIS, GPM, MERRA-2
- Specialized products (vegetation, precipitation, etc.)

### Custom
- Provide URL or local path
- Must be in NetCDF format

## Tips and Best Practices

### Data Preparation
- Use consistent spatial resolution (resize in config)
- Normalize data for stable training
- Ensure sufficient temporal coverage (>1000 timesteps recommended)

### Training
- Start with warmup to stabilize generator
- Monitor discriminator accuracy (should be ~50-70%)
- Adjust learning rates if training is unstable
- Use gradient clipping if necessary

### Hyperparameters
- Increase `hidden_channels` for more complex patterns
- Adjust `input_length` based on temporal dependencies
- Balance loss weights (adversarial should be small ~0.1)

### GPU Memory
- Reduce `batch_size` if OOM errors occur
- Reduce `hidden_channels` for smaller models
- Use mixed precision training (add to code if needed)

## Troubleshooting

### Out of Memory
```python
# Reduce batch size in config
batch_size: 4  # or 2

# Or reduce model size
hidden_channels: [32, 64, 32]
```

### Training Instability
```python
# Increase warmup epochs
warmup_epochs: 10

# Reduce adversarial weight
adversarial_weight: 0.05

# Reduce learning rates
learning_rate_g: 0.0001
learning_rate_d: 0.0001
```

### Poor Predictions
- Check if data is properly normalized
- Increase model capacity (more layers/channels)
- Train for more epochs
- Ensure sufficient input length for temporal context

## Evaluation Metrics

The pipeline computes:
- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error
- **RMSE**: Root Mean Squared Error
- **Per-timestep metrics**: Error at each prediction step
- **Per-channel metrics**: Error for each variable

## Citation

If you use this pipeline, please cite:

```bibtex
@software{convlstm_gan_pipeline,
  title={ConvLSTM-GAN Pipeline for Spatial-Temporal Prediction},
  year={2024},
  author={Your Name},
  url={https://github.com/yourusername/convlstm-gan-pipeline}
}
```

## References

- ConvLSTM: [Shi et al. 2015](https://arxiv.org/abs/1506.04214)
- GAN: [Goodfellow et al. 2014](https://arxiv.org/abs/1406.2661)
- Perceptual Loss: [Johnson et al. 2016](https://arxiv.org/abs/1603.08155)

## License

MIT License - feel free to use and modify for your research!

## Support

For issues or questions:
1. Check the troubleshooting section
2. Review configuration settings
3. Check logs in `logs/` directory
4. Open an issue on GitHub

## Future Enhancements

- [ ] Multi-GPU training support
- [ ] Mixed precision training
- [ ] Additional data sources
- [ ] More sophisticated discriminator architectures
- [ ] Ensemble predictions
- [ ] Uncertainty quantification
- [ ] Interactive visualization dashboard
- [ ] Model compression for deployment

## Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

**Happy Predicting! 🌍📊🤖**
