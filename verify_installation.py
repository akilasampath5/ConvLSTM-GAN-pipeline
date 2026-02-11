"""
Verification script to test all components of the pipeline
Run this to ensure everything is installed and working correctly
"""
import sys
from pathlib import Path

def print_header(title):
    """Print formatted header"""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def test_imports():
    """Test if all required packages can be imported"""
    print_header("Testing Package Imports")
    
    packages = [
        'torch',
        'numpy',
        'xarray',
        'scipy',
        'matplotlib',
        'pandas',
        'sklearn',
        'tqdm',
        'yaml',
    ]
    
    failed = []
    for package in packages:
        try:
            __import__(package)
            print(f"✓ {package:20s} OK")
        except ImportError as e:
            print(f"✗ {package:20s} FAILED: {e}")
            failed.append(package)
    
    if failed:
        print(f"\n⚠ {len(failed)} package(s) failed to import")
        return False
    else:
        print(f"\n✓ All {len(packages)} packages imported successfully")
        return True

def test_torch():
    """Test PyTorch installation and CUDA availability"""
    print_header("Testing PyTorch")
    
    import torch
    
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"GPU name: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠ CUDA not available - will use CPU (slower)")
    
    # Test basic operations
    try:
        x = torch.randn(5, 5)
        y = torch.randn(5, 5)
        z = torch.matmul(x, y)
        print("\n✓ Basic tensor operations work")
        return True
    except Exception as e:
        print(f"\n✗ Tensor operations failed: {e}")
        return False

def test_models():
    """Test if model classes can be imported and instantiated"""
    print_header("Testing Model Classes")
    
    try:
        sys.path.append(str(Path(__file__).parent))
        
        from models.convlstm import ConvLSTMCell, ConvLSTM, ConvLSTMEncoder, ConvLSTMDecoder
        from models.gan import ConvLSTMGenerator, SpatialTemporalDiscriminator, ConvLSTMGAN
        
        print("✓ All model classes imported successfully")
        
        # Test instantiation
        import torch
        device = torch.device('cpu')  # Use CPU for testing
        
        # Test ConvLSTM cell
        cell = ConvLSTMCell(input_dim=2, hidden_dim=16, kernel_size=3).to(device)
        print("✓ ConvLSTMCell instantiated")
        
        # Test full model
        model = ConvLSTMGAN(
            input_channels=2,
            output_channels=2,
            hidden_dims=[16, 32, 16],
            discriminator_channels=[8, 16, 32],
            use_perceptual_loss=False
        ).to(device)
        print("✓ ConvLSTMGAN instantiated")
        
        # Test forward pass
        x = torch.randn(2, 5, 2, 32, 32).to(device)
        with torch.no_grad():
            pred = model.generate(x, target_len=3)
        
        assert pred.shape == (2, 3, 2, 32, 32), f"Expected shape (2, 3, 2, 32, 32), got {pred.shape}"
        print("✓ Forward pass successful")
        
        return True
        
    except Exception as e:
        print(f"✗ Model testing failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_data_loader():
    """Test data loading utilities"""
    print_header("Testing Data Loader")
    
    try:
        sys.path.append(str(Path(__file__).parent))
        
        from utils.dataset import SpatialTemporalDataset, DataAugmentation
        import numpy as np
        
        print("✓ Dataset classes imported")
        
        # Create dummy data
        dummy_data = np.random.randn(100, 2, 32, 32).astype(np.float32)
        test_file = Path('data/processed/test_data.npy')
        test_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(test_file, dummy_data)
        
        print("✓ Created dummy data file")
        
        # Test dataset
        dataset = SpatialTemporalDataset(
            data_path=str(test_file),
            input_length=5,
            output_length=3,
            stride=1
        )
        
        print(f"✓ Dataset created with {len(dataset)} samples")
        
        # Test getting item
        input_seq, target_seq = dataset[0]
        assert input_seq.shape == (5, 2, 32, 32)
        assert target_seq.shape == (3, 2, 32, 32)
        print("✓ Dataset indexing works")
        
        # Clean up
        test_file.unlink()
        
        return True
        
    except Exception as e:
        print(f"✗ Data loader testing failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_config():
    """Test configuration file"""
    print_header("Testing Configuration")
    
    try:
        import yaml
        
        config_path = Path('configs/config.yaml')
        if not config_path.exists():
            print(f"✗ Config file not found: {config_path}")
            return False
        
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        print("✓ Config file loaded")
        
        # Check required sections
        required_sections = ['data', 'model', 'training', 'prediction']
        for section in required_sections:
            if section not in config:
                print(f"✗ Missing section in config: {section}")
                return False
            print(f"✓ Config section '{section}' present")
        
        return True
        
    except Exception as e:
        print(f"✗ Config testing failed: {e}")
        return False

def test_directories():
    """Check if all required directories exist"""
    print_header("Testing Directory Structure")
    
    required_dirs = [
        'configs',
        'data/raw',
        'data/processed',
        'models',
        'models/checkpoints',
        'utils',
        'logs',
        'outputs',
        'outputs/predictions',
        'notebooks'
    ]
    
    missing = []
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"✓ {dir_path}")
        else:
            print(f"✗ {dir_path} (missing)")
            missing.append(dir_path)
            # Create missing directory
            path.mkdir(parents=True, exist_ok=True)
            print(f"  Created: {dir_path}")
    
    if missing:
        print(f"\n⚠ {len(missing)} directories were missing (now created)")
    else:
        print(f"\n✓ All directories present")
    
    return True

def run_all_tests():
    """Run all verification tests"""
    print("\n" + "=" * 60)
    print("  ConvLSTM-GAN Pipeline Verification")
    print("=" * 60)
    
    results = {}
    
    # Run tests
    results['imports'] = test_imports()
    results['torch'] = test_torch()
    results['directories'] = test_directories()
    results['config'] = test_config()
    results['models'] = test_models()
    results['data_loader'] = test_data_loader()
    
    # Print summary
    print_header("Verification Summary")
    
    for test_name, passed in results.items():
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:20s} {status}")
    
    total = len(results)
    passed = sum(results.values())
    
    print("\n" + "-" * 60)
    print(f"Total: {passed}/{total} tests passed")
    print("-" * 60)
    
    if passed == total:
        print("\n🎉 All tests passed! The pipeline is ready to use.")
        print("\nNext steps:")
        print("1. Configure the pipeline: edit configs/config.yaml")
        print("2. Download data: python utils/data_loader.py")
        print("3. Train model: python train.py")
        print("4. Generate predictions: python predict.py")
        print("\nOr run the quick example: python example.py")
    else:
        print(f"\n⚠ {total - passed} test(s) failed.")
        print("Please fix the issues above before proceeding.")
        print("\nFor help, see README.md or PROJECT_OVERVIEW.md")
    
    print("=" * 60 + "\n")

if __name__ == '__main__':
    run_all_tests()
