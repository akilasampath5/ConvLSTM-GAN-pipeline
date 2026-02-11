# ConvLSTM-GAN Pipeline - Project Overview

## What This Pipeline Does

This is a complete end-to-end pipeline for spatial-temporal prediction using deep learning. It combines:

1. **Automated Data Download** from various NetCDF sources (ERA5, NOAA, NASA, custom)
2. **ConvLSTM-GAN Model** for generating realistic future predictions
3. **Training Pipeline** with proper GAN training strategies
4. **Prediction & Evaluation** with multiple output formats
5. **Automation** for scheduled operations

## Key Features

### 🌍 Data Sources
- **ERA5**: Global reanalysis data (recommended)
- **NOAA**: Various atmospheric/oceanic datasets
- **NASA**: Satellite products (MODIS, GPM, etc.)
- **Custom**: Any NetCDF file or URL

### 🧠 Model Architecture

**ConvLSTM-GAN** combines:
- **ConvLSTM** for spatial-temporal encoding
- **GAN** for realistic generation
- **Multiple loss functions** (adversarial, reconstruction, perceptual)

**Why GAN + ConvLSTM?**
- ConvLSTM alone: Good at pattern continuation, but can be blurry
- Adding GAN: Generates sharper, more realistic spatial patterns
- Perceptual loss: Maintains semantic features

### 📊 Applications

Perfect for:
- Weather forecasting
- Climate prediction
- Ocean dynamics
- Satellite imagery prediction
- Environmental monitoring
- Any spatial-temporal sequence prediction

## Project Structure Explained

```
convlstm_gan_pipeline/
│
├── configs/
│   └── config.yaml              # All configuration in one place
│
├── data/
│   ├── raw/                     # Downloaded NetCDF files
│   └── processed/               # Preprocessed numpy arrays
│
├── models/
│   ├── convlstm.py             # ConvLSTM cell and layers
│   ├── gan.py                  # Complete GAN architecture
│   └── checkpoints/            # Saved model weights
│
├── utils/
│   ├── data_loader.py          # Download & preprocess data
│   └── dataset.py              # PyTorch dataset with augmentation
│
├── train.py                    # Training script
├── predict.py                  # Prediction/inference script
├── automate.py                 # Automation scheduler
├── example.py                  # Quick demo script
│
├── notebooks/
│   └── quickstart.ipynb        # Interactive tutorial
│
└── outputs/
    └── predictions/            # Generated predictions
```

## Quick Start Guide

### Option 1: Run Example (No Data Download)
```bash
# Install dependencies
pip install -r requirements.txt

# Run quick example with synthetic data
python example.py
```

### Option 2: Full Pipeline with Real Data
```bash
# 1. Setup
./setup.sh

# 2. Configure (edit configs/config.yaml)
#    - Set data source (ERA5, NOAA, etc.)
#    - Set variables to download
#    - Set spatial extent and time range

# 3. Download & process data
python utils/data_loader.py

# 4. Train model
python train.py

# 5. Generate predictions
python predict.py --input data/processed/processed_data.npy --visualize
```

### Option 3: Jupyter Notebook
```bash
jupyter notebook notebooks/quickstart.ipynb
```

## Configuration Highlights

### Data Configuration
```yaml
data:
  source: 'era5'                 # Data source
  variables:                     # Variables to download
    - '2m_temperature'
    - 'total_precipitation'
  area: [60, -10, 35, 30]       # [N, W, S, E]
  start_date: '2020-01-01'
  end_date: '2023-12-31'
```

### Model Configuration
```yaml
model:
  input_length: 10              # Input timesteps
  output_length: 5              # Predict timesteps
  hidden_channels: [64, 128, 64]  # ConvLSTM layers
  adversarial_weight: 0.1       # GAN loss weight
  reconstruction_weight: 1.0    # L1 loss weight
  perceptual_weight: 0.5        # VGG loss weight
```

### Training Strategy
```yaml
training:
  epochs: 100
  warmup_epochs: 5              # Train without GAN first
  learning_rate_g: 0.0002
  learning_rate_d: 0.0002
```

## Training Process

### Phase 1: Warmup (First 5 epochs)
- Train generator with reconstruction loss only
- Stabilize before adding adversarial training
- Learn basic patterns

### Phase 2: GAN Training
- Alternate discriminator and generator updates
- Discriminator learns to identify fake predictions
- Generator learns to fool discriminator
- Both improve together

### Loss Components
1. **Adversarial Loss**: Generator vs Discriminator game
2. **Reconstruction Loss**: Pixel-wise accuracy
3. **Perceptual Loss**: Feature-level similarity

## Output Formats

The pipeline generates:
1. **NumPy arrays** (.npy) - For further processing
2. **Visualizations** (.png) - Side-by-side comparisons
3. **NetCDF files** (.nc) - Standard geospatial format

## Automation Features

Schedule automatic runs:
```yaml
automation:
  enabled: true
  schedule: 'daily'      # or 'weekly', 'monthly'
  download_time: '02:00'
  train_time: '03:00'
  predict_time: '06:00'
```

Run scheduler:
```bash
python automate.py --mode schedule
```

## Performance Tips

### GPU Memory
- Default config uses ~8GB GPU memory
- Reduce `batch_size` if OOM errors occur
- Reduce `hidden_channels` for smaller model

### Training Speed
- Use GPU for ~10x speedup
- Enable AMP (mixed precision) for 2x speedup
- Use larger batch size if memory allows

### Prediction Quality
- More training epochs = better results
- Larger model = more capacity
- More input timesteps = better context

## Evaluation Metrics

The pipeline computes:
- **MSE**: Mean Squared Error
- **MAE**: Mean Absolute Error (primary metric)
- **RMSE**: Root Mean Squared Error
- **Per-timestep errors**: How error grows over time
- **Per-channel errors**: Error for each variable

## Common Use Cases

### Weather Forecasting
```yaml
data:
  variables:
    - '2m_temperature'
    - 'total_precipitation'
    - 'mean_sea_level_pressure'
model:
  input_length: 24    # 24 hours of history
  output_length: 12   # Predict 12 hours ahead
```

### Sea Surface Temperature
```yaml
data:
  source: 'noaa'
  variables: ['sst']
  area: [60, -180, -60, 180]  # Global ocean
model:
  input_length: 7     # 1 week
  output_length: 7    # Predict 1 week ahead
```

### Satellite Imagery
```yaml
data:
  source: 'nasa'
  variables: ['NDVI', 'LST']  # Vegetation, temperature
model:
  input_length: 12    # 1 year monthly
  output_length: 3    # Predict 3 months
```

## Troubleshooting

### Data Download Fails
- Check internet connection
- Verify CDS API credentials (for ERA5)
- Check data availability for date range

### Training Crashes
- Reduce batch_size
- Reduce model size
- Check data preprocessing

### Poor Predictions
- Train for more epochs
- Increase model capacity
- Check data quality and normalization

## Advanced Features

### Multi-GPU Training
```python
# In train.py, wrap model:
model = nn.DataParallel(model)
```

### Custom Data Source
```yaml
data:
  source: 'custom'
  custom_url: 'https://example.com/data.nc'
```

### Transfer Learning
```python
# Load pretrained weights
checkpoint = torch.load('pretrained.pth')
model.load_state_dict(checkpoint, strict=False)
```

## Extending the Pipeline

### Add New Data Source
1. Add method to `NetCDFDownloader` class
2. Implement download logic
3. Update config schema

### Add New Loss Function
1. Implement in `models/gan.py`
2. Add to `compute_generator_loss`
3. Add weight to config

### Add New Architecture
1. Create new model file in `models/`
2. Import in `train.py`
3. Update config

## Best Practices

1. **Start Small**: Test with small spatial extent and short time range
2. **Validate Often**: Check predictions during training
3. **Save Checkpoints**: Don't lose progress
4. **Monitor Metrics**: Use TensorBoard
5. **Document Changes**: Keep notes on experiments

## Resources

- [ConvLSTM Paper](https://arxiv.org/abs/1506.04214)
- [GAN Paper](https://arxiv.org/abs/1406.2661)
- [ERA5 Documentation](https://cds.climate.copernicus.eu)
- [PyTorch Documentation](https://pytorch.org/docs)

## Citation

If you use this pipeline in your research:

```bibtex
@software{convlstm_gan_pipeline,
  title={ConvLSTM-GAN Pipeline for Spatial-Temporal Prediction},
  year={2024},
  url={https://github.com/yourusername/convlstm-gan-pipeline}
}
```

## Support & Contributing

- **Issues**: Report bugs or request features
- **Pull Requests**: Contributions welcome
- **Discussions**: Share results and ask questions

## License

MIT License - Use freely for research and applications!

---

**Ready to predict the future? 🚀**
