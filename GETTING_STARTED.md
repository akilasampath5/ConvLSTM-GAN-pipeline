# Getting Started with ConvLSTM-GAN Pipeline

Welcome! This guide will get you up and running with the ConvLSTM-GAN pipeline in minutes.

## What You'll Build

A deep learning pipeline that:
- Downloads spatial NetCDF data automatically
- Trains a ConvLSTM-GAN model for spatial-temporal prediction
- Generates future predictions with visualizations
- Can run on a schedule for continuous updates

## Prerequisites

- Python 3.8 or higher
- (Optional) NVIDIA GPU with CUDA for faster training
- (Optional) CDS API account for ERA5 data

## Installation

### Step 1: Extract and Navigate

```bash
# Extract the pipeline
cd convlstm_gan_pipeline

# Or if you cloned from git
git clone <repository-url>
cd convlstm_gan_pipeline
```

### Step 2: Run Setup Script

```bash
# Make setup script executable
chmod +x setup.sh

# Run setup (creates venv, installs packages)
./setup.sh
```

Or manually:
```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 3: Verify Installation

```bash
# Run verification script
python verify_installation.py
```

This checks:
- All packages are installed
- PyTorch is working
- CUDA is available (if GPU present)
- All model components work
- Directory structure is correct

## Quick Start Options

### Option 1: Run Example (Fastest - No Data Download)

```bash
# Activate environment
source venv/bin/activate

# Run example with synthetic data
python example.py
```

This will:
- Generate synthetic spatial-temporal data
- Initialize the ConvLSTM-GAN model
- Make predictions (with untrained model)
- Save visualizations to `outputs/example_predictions.png`

**Time: ~1 minute**

### Option 2: Interactive Notebook

```bash
# Install Jupyter if not already installed
pip install jupyter

# Start Jupyter
jupyter notebook notebooks/quickstart.ipynb
```

This notebook walks through:
- Creating dummy data
- Building the model
- Training a mini-version
- Making predictions
- Visualizing results

**Time: ~10-15 minutes**

### Option 3: Full Pipeline with Real Data

#### A. Configure the Pipeline

Edit `configs/config.yaml`:

```yaml
# Choose your data source
data:
  source: 'era5'  # Options: era5, noaa, nasa, custom
  
  # Variables to download (for ERA5)
  variables:
    - '2m_temperature'
    - 'total_precipitation'
  
  # Spatial area [north, west, south, east]
  area: [60, -10, 35, 30]  # Europe example
  
  # Time range
  start_date: '2022-01-01'
  end_date: '2023-12-31'
```

#### B. Setup CDS API (for ERA5)

1. Register at https://cds.climate.copernicus.eu
2. Get your API key from account page
3. Create credentials file:

```bash
cat > ~/.cdsapirc << EOF
url: https://cds.climate.copernicus.eu/api/v2
key: YOUR_UID:YOUR_API_KEY
EOF
```

Replace `YOUR_UID` and `YOUR_API_KEY` with your credentials.

#### C. Download and Process Data

```bash
python utils/data_loader.py
```

This will:
- Download NetCDF files to `data/raw/`
- Process and normalize data
- Save to `data/processed/processed_data.npy`

**Time: Varies (15 mins - several hours depending on data size)**

#### D. Train the Model

```bash
# Train from scratch
python train.py

# Monitor training (in another terminal)
tensorboard --logdir logs
```

Training includes:
- Warmup phase (first 5 epochs)
- GAN training phase
- Automatic checkpointing
- Validation after each epoch

**Time: Several hours (depends on data size and GPU)**

Tips:
- Start with fewer epochs for testing: edit `training.epochs` in config
- Reduce `batch_size` if you get out-of-memory errors
- Use `--resume` flag to continue interrupted training

#### E. Generate Predictions

```bash
python predict.py \
  --input data/processed/processed_data.npy \
  --visualize \
  --save-netcdf
```

Outputs:
- `outputs/predictions/predictions.npy` - Raw predictions
- `outputs/predictions/predictions.png` - Visualizations
- `outputs/predictions/predictions.nc` - NetCDF format

**Time: ~1-5 minutes**

## Common Workflows

### Development Workflow

1. **Test with small dataset**
   ```bash
   # Reduce data in config
   start_date: '2023-11-01'
   end_date: '2023-11-30'  # Just 1 month
   
   # Train quickly
   epochs: 10
   ```

2. **Validate approach**
   - Check if predictions look reasonable
   - Verify metrics are improving
   - Adjust hyperparameters

3. **Scale up**
   - Use full dataset
   - Train for more epochs
   - Fine-tune based on validation results

### Production Workflow

1. **Setup automation**
   ```yaml
   # In config.yaml
   automation:
     enabled: true
     schedule: 'daily'
     download_time: '02:00'
     train_time: '03:00'
     predict_time: '06:00'
   ```

2. **Run scheduler**
   ```bash
   python automate.py --mode schedule
   ```

3. **Monitor outputs**
   - Check `logs/automation.log`
   - Review predictions in `outputs/predictions/`

## Troubleshooting

### "ModuleNotFoundError"
```bash
# Make sure venv is activated
source venv/bin/activate

# Reinstall packages
pip install -r requirements.txt
```

### "CUDA out of memory"
Edit `configs/config.yaml`:
```yaml
training:
  batch_size: 4  # Reduce from 8
```

### "CDS API error"
- Check credentials in `~/.cdsapirc`
- Verify you accepted terms on CDS website
- Check data availability for your date range

### Poor predictions
- Train for more epochs
- Increase model size: `hidden_channels: [128, 256, 128]`
- Use more input timesteps: `input_length: 20`
- Check data quality and normalization

### Training is slow
- Verify GPU is being used: check CUDA availability
- Reduce data size for initial testing
- Use smaller model for quick iterations

## What's Next?

### Experiment with Hyperparameters

Key parameters to tune:
- `input_length`: How much history to use
- `output_length`: How far to predict
- `hidden_channels`: Model capacity
- `adversarial_weight`: GAN vs reconstruction balance
- `learning_rate_g/d`: Training speed

### Try Different Data

The pipeline supports:
- **Weather**: Temperature, precipitation, wind
- **Ocean**: SST, currents, waves
- **Satellite**: NDVI, LST, cloud cover
- **Custom**: Any spatial-temporal NetCDF data

### Customize the Model

- Add more ConvLSTM layers
- Change discriminator architecture
- Implement new loss functions
- Add attention mechanisms

### Deploy Predictions

- Create API endpoint
- Integrate with visualization dashboard
- Export to other formats
- Ensemble multiple models

## Resources

- **README.md**: Comprehensive documentation
- **PROJECT_OVERVIEW.md**: Detailed feature explanation
- **notebooks/quickstart.ipynb**: Interactive tutorial
- **example.py**: Simple working example

## Getting Help

1. Run `python verify_installation.py` to check setup
2. Check logs in `logs/` directory
3. Review error messages carefully
4. See troubleshooting section above
5. Refer to documentation files

## Best Practices

1. **Start Simple**: Use example.py or notebook first
2. **Test Small**: Begin with limited data/short training
3. **Save Often**: Enable checkpointing
4. **Monitor Always**: Use TensorBoard
5. **Document Everything**: Keep notes on experiments

## Quick Reference

```bash
# Verify installation
python verify_installation.py

# Run quick example
python example.py

# Download data
python utils/data_loader.py

# Train model
python train.py [--resume]

# Generate predictions
python predict.py --input data/processed/processed_data.npy --visualize

# Automate pipeline
python automate.py --mode once --task full
python automate.py --mode schedule

# Monitor training
tensorboard --logdir logs
```

---

**Ready to start predicting? Pick an option above and dive in! 🚀**

For more details, see README.md and PROJECT_OVERVIEW.md
