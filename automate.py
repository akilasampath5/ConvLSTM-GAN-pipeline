"""
Automation scheduler for the ConvLSTM-GAN pipeline
Automatically downloads data, trains model, and generates predictions
"""
import schedule
import time
import yaml
import subprocess
import logging
from datetime import datetime
from pathlib import Path
import sys
import os

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/automation.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class PipelineAutomation:
    """Automated pipeline for data download, training, and prediction"""
    
    def __init__(self, config_path: str):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.automation_config = self.config['automation']
        
        # Create logs directory
        Path('logs').mkdir(exist_ok=True)
    
    def download_data(self):
        """Download latest NetCDF data"""
        logger.info("=" * 50)
        logger.info("Starting data download...")
        logger.info("=" * 50)
        
        try:
            # Run data download script
            result = subprocess.run(
                ['python', 'utils/data_loader.py'],
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            
            if result.returncode == 0:
                logger.info("Data download completed successfully")
                logger.info(result.stdout)
                return True
            else:
                logger.error(f"Data download failed with code {result.returncode}")
                logger.error(result.stderr)
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("Data download timed out")
            return False
        except Exception as e:
            logger.error(f"Error during data download: {e}")
            return False
    
    def train_model(self, resume: bool = True):
        """Train or continue training the model"""
        logger.info("=" * 50)
        logger.info("Starting model training...")
        logger.info("=" * 50)
        
        try:
            # Run training script
            cmd = ['python', 'train.py']
            if resume:
                cmd.append('--resume')
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=86400  # 24 hour timeout
            )
            
            if result.returncode == 0:
                logger.info("Training completed successfully")
                logger.info(result.stdout)
                return True
            else:
                logger.error(f"Training failed with code {result.returncode}")
                logger.error(result.stderr)
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("Training timed out")
            return False
        except Exception as e:
            logger.error(f"Error during training: {e}")
            return False
    
    def generate_predictions(self):
        """Generate predictions using the trained model"""
        logger.info("=" * 50)
        logger.info("Starting prediction generation...")
        logger.info("=" * 50)
        
        try:
            # Find the latest processed data
            processed_dir = Path(self.config['data']['processed_dir'])
            input_file = processed_dir / 'processed_data.npy'
            
            if not input_file.exists():
                logger.error(f"Input file not found: {input_file}")
                return False
            
            # Run prediction script
            result = subprocess.run(
                [
                    'python', 'predict.py',
                    '--input', str(input_file),
                    '--visualize',
                    '--save-netcdf'
                ],
                capture_output=True,
                text=True,
                timeout=3600  # 1 hour timeout
            )
            
            if result.returncode == 0:
                logger.info("Prediction generation completed successfully")
                logger.info(result.stdout)
                return True
            else:
                logger.error(f"Prediction failed with code {result.returncode}")
                logger.error(result.stderr)
                return False
                
        except subprocess.TimeoutExpired:
            logger.error("Prediction timed out")
            return False
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            return False
    
    def run_full_pipeline(self):
        """Run the complete pipeline"""
        logger.info("=" * 80)
        logger.info(f"STARTING FULL PIPELINE - {datetime.now()}")
        logger.info("=" * 80)
        
        # Step 1: Download data
        if self.download_data():
            logger.info("✓ Data download successful")
        else:
            logger.error("✗ Data download failed - stopping pipeline")
            return
        
        # Step 2: Train model
        if self.train_model():
            logger.info("✓ Model training successful")
        else:
            logger.error("✗ Model training failed - continuing to prediction")
        
        # Step 3: Generate predictions
        if self.generate_predictions():
            logger.info("✓ Prediction generation successful")
        else:
            logger.error("✗ Prediction generation failed")
        
        logger.info("=" * 80)
        logger.info(f"PIPELINE COMPLETED - {datetime.now()}")
        logger.info("=" * 80)
    
    def schedule_jobs(self):
        """Schedule automated jobs"""
        if not self.automation_config['enabled']:
            logger.info("Automation is disabled in config")
            return
        
        schedule_type = self.automation_config['schedule']
        download_time = self.automation_config['download_time']
        train_time = self.automation_config['train_time']
        predict_time = self.automation_config['predict_time']
        
        logger.info(f"Setting up {schedule_type} schedule...")
        
        if schedule_type == 'daily':
            schedule.every().day.at(download_time).do(self.download_data)
            schedule.every().day.at(train_time).do(self.train_model)
            schedule.every().day.at(predict_time).do(self.generate_predictions)
            
        elif schedule_type == 'weekly':
            schedule.every().monday.at(download_time).do(self.download_data)
            schedule.every().monday.at(train_time).do(self.train_model)
            schedule.every().monday.at(predict_time).do(self.generate_predictions)
            
        elif schedule_type == 'monthly':
            # Run on first day of month
            schedule.every().day.at(download_time).do(self._check_and_run_monthly, self.download_data)
            schedule.every().day.at(train_time).do(self._check_and_run_monthly, self.train_model)
            schedule.every().day.at(predict_time).do(self._check_and_run_monthly, self.generate_predictions)
        
        logger.info("Schedule configured:")
        logger.info(f"  - Data download: {download_time}")
        logger.info(f"  - Model training: {train_time}")
        logger.info(f"  - Prediction: {predict_time}")
        
        # Run scheduler
        logger.info("Starting scheduler... Press Ctrl+C to stop")
        
        try:
            while True:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
        except KeyboardInterrupt:
            logger.info("Scheduler stopped by user")
    
    def _check_and_run_monthly(self, job_func):
        """Helper to run jobs only on first day of month"""
        if datetime.now().day == 1:
            job_func()


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Pipeline Automation')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config file')
    parser.add_argument('--mode', type=str, choices=['schedule', 'once'], default='once',
                       help='Run mode: schedule (continuous) or once (single run)')
    parser.add_argument('--task', type=str, choices=['download', 'train', 'predict', 'full'],
                       default='full', help='Task to run (only for once mode)')
    args = parser.parse_args()
    
    # Create automation instance
    automation = PipelineAutomation(args.config)
    
    if args.mode == 'schedule':
        # Run in scheduled mode
        automation.schedule_jobs()
    else:
        # Run once
        if args.task == 'download':
            automation.download_data()
        elif args.task == 'train':
            automation.train_model()
        elif args.task == 'predict':
            automation.generate_predictions()
        else:  # full
            automation.run_full_pipeline()


if __name__ == '__main__':
    main()
