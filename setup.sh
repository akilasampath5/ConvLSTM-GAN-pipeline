#!/bin/bash

# ConvLSTM-GAN Pipeline Setup Script

echo "================================================"
echo "ConvLSTM-GAN Pipeline Setup"
echo "================================================"

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python3 -m venv venv

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install requirements
echo ""
echo "Installing requirements..."
pip install -r requirements.txt

# Create necessary directories
echo ""
echo "Creating directories..."
mkdir -p data/raw
mkdir -p data/processed
mkdir -p models/checkpoints
mkdir -p logs
mkdir -p outputs/predictions
mkdir -p notebooks

echo ""
echo "================================================"
echo "Setup complete!"
echo "================================================"
echo ""
echo "Next steps:"
echo "1. Activate the virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. (Optional) Setup CDS API for ERA5 data:"
echo "   - Register at https://cds.climate.copernicus.eu"
echo "   - Create ~/.cdsapirc with your credentials"
echo ""
echo "3. Configure the pipeline:"
echo "   - Edit configs/config.yaml"
echo ""
echo "4. Download and process data:"
echo "   python utils/data_loader.py"
echo ""
echo "5. Train the model:"
echo "   python train.py"
echo ""
echo "6. Generate predictions:"
echo "   python predict.py --input data/processed/processed_data.npy --visualize"
echo ""
echo "Or run the full pipeline:"
echo "   python automate.py --mode once --task full"
echo ""
echo "See README.md for detailed documentation!"
echo "================================================"
