"""
Data downloader for various NetCDF sources
"""
import os
import xarray as xr
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import requests
from typing import List, Tuple, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class NetCDFDownloader:
    """Download spatial NetCDF data from various sources"""
    
    def __init__(self, config: dict):
        self.config = config
        self.source = config['data']['source']
        self.download_dir = Path(config['data']['download_dir'])
        self.download_dir.mkdir(parents=True, exist_ok=True)
        
    def download(self) -> List[Path]:
        """Download data based on configured source"""
        if self.source == 'era5':
            return self._download_era5()
        elif self.source == 'noaa':
            return self._download_noaa()
        elif self.source == 'nasa':
            return self._download_nasa()
        else:
            return self._download_custom()
    
    def _download_era5(self) -> List[Path]:
        """Download ERA5 data using CDS API"""
        logger.info("Downloading ERA5 data...")
        
        try:
            import cdsapi
        except ImportError:
            logger.error("cdsapi not installed. Run: pip install cdsapi")
            logger.info("Also setup ~/.cdsapirc with your CDS credentials")
            return []
        
        c = cdsapi.Client()
        
        variables = self.config['data']['variables']
        area = self.config['data']['area']  # [N, W, S, E]
        start_date = datetime.strptime(self.config['data']['start_date'], '%Y-%m-%d')
        end_date = datetime.strptime(self.config['data']['end_date'], '%Y-%m-%d')
        
        downloaded_files = []
        
        # Download in yearly chunks
        current_date = start_date
        while current_date <= end_date:
            year = current_date.year
            next_year = datetime(year + 1, 1, 1)
            chunk_end = min(next_year - timedelta(days=1), end_date)
            
            output_file = self.download_dir / f'era5_{year}.nc'
            
            if output_file.exists():
                logger.info(f"File {output_file} already exists, skipping...")
                downloaded_files.append(output_file)
                current_date = next_year
                continue
            
            logger.info(f"Downloading year {year}...")
            
            request = {
                'product_type': 'reanalysis',
                'variable': variables,
                'year': str(year),
                'month': [f'{m:02d}' for m in range(1, 13)],
                'day': [f'{d:02d}' for d in range(1, 32)],
                'time': [f'{h:02d}:00' for h in range(0, 24, 6)],  # Every 6 hours
                'area': area,
                'format': 'netcdf',
            }
            
            try:
                c.retrieve('reanalysis-era5-single-levels', request, str(output_file))
                downloaded_files.append(output_file)
                logger.info(f"Successfully downloaded {output_file}")
            except Exception as e:
                logger.error(f"Error downloading year {year}: {e}")
            
            current_date = next_year
        
        return downloaded_files
    
    def _download_noaa(self) -> List[Path]:
        """Download NOAA data"""
        logger.info("Downloading NOAA data...")
        
        # Example: NCEP Reanalysis
        base_url = "https://psl.noaa.gov/thredds/fileServer/Datasets/ncep.reanalysis.dailyavgs/surface/"
        
        variables = self.config['data'].get('noaa_variables', ['air.2m', 'prate'])
        downloaded_files = []
        
        for var in variables:
            url = f"{base_url}{var}.gauss.*.nc"
            output_file = self.download_dir / f"noaa_{var}.nc"
            
            if output_file.exists():
                logger.info(f"File {output_file} already exists")
                downloaded_files.append(output_file)
                continue
            
            # Note: This is a simplified example
            # Actual implementation would need proper year/date handling
            logger.info(f"NOAA download URL pattern: {url}")
            logger.info("Note: Implement specific NOAA dataset download logic")
            
        return downloaded_files
    
    def _download_nasa(self) -> List[Path]:
        """Download NASA data (e.g., MODIS, GPM)"""
        logger.info("Downloading NASA data...")
        logger.info("Note: Implement NASA Earthdata login and download logic")
        logger.info("Common sources: MODIS, GPM, MERRA-2")
        return []
    
    def _download_custom(self) -> List[Path]:
        """Download from custom URL or local source"""
        logger.info("Using custom data source...")
        
        custom_url = self.config['data'].get('custom_url', None)
        if custom_url:
            output_file = self.download_dir / 'custom_data.nc'
            
            if not output_file.exists():
                logger.info(f"Downloading from {custom_url}")
                response = requests.get(custom_url, stream=True)
                response.raise_for_status()
                
                with open(output_file, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                
                logger.info(f"Downloaded to {output_file}")
            
            return [output_file]
        
        return []


class NetCDFPreprocessor:
    """Preprocess NetCDF data for model training"""
    
    def __init__(self, config: dict):
        self.config = config
        self.normalize = config['data']['normalize']
        self.resize = config['data']['resize']
        self.processed_dir = Path(config['data']['processed_dir'])
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        
    def process(self, file_paths: List[Path]) -> Tuple[np.ndarray, dict]:
        """Process downloaded NetCDF files"""
        logger.info("Processing NetCDF files...")
        
        # Load all files
        datasets = []
        for fp in file_paths:
            ds = xr.open_dataset(fp)
            datasets.append(ds)
        
        # Concatenate along time dimension
        combined = xr.concat(datasets, dim='time')
        
        # Extract variables
        variables = self.config['data']['variables']
        data_arrays = []
        
        for var in variables:
            # Get the variable (handle different naming conventions)
            if var in combined.variables:
                da = combined[var]
            else:
                # Try common aliases
                aliases = self._get_variable_aliases(var)
                da = None
                for alias in aliases:
                    if alias in combined.variables:
                        da = combined[alias]
                        break
                
                if da is None:
                    raise ValueError(f"Variable {var} not found in dataset")
            
            # Convert to numpy array
            arr = da.values
            
            # Handle different dimension orders
            arr = self._standardize_dimensions(arr, da.dims)
            
            data_arrays.append(arr)
        
        # Stack variables
        data = np.stack(data_arrays, axis=1)  # Shape: [T, C, H, W]
        
        # Resize if needed
        if self.resize:
            data = self._resize_spatial(data, self.resize)
        
        # Normalize
        stats = {}
        if self.normalize:
            data, stats = self._normalize_data(data)
        
        # Save processed data
        output_file = self.processed_dir / 'processed_data.npy'
        np.save(output_file, data)
        logger.info(f"Saved processed data to {output_file}")
        
        # Save statistics
        stats_file = self.processed_dir / 'statistics.npy'
        np.save(stats_file, stats)
        
        return data, stats
    
    def _get_variable_aliases(self, var: str) -> List[str]:
        """Get common aliases for variable names"""
        aliases = {
            '2m_temperature': ['t2m', 'air', 'temperature', 'temp'],
            'total_precipitation': ['tp', 'precip', 'precipitation', 'prate'],
        }
        return aliases.get(var, [var])
    
    def _standardize_dimensions(self, arr: np.ndarray, dims: tuple) -> np.ndarray:
        """Standardize array to [T, H, W] format"""
        # Common dimension names
        time_dims = ['time', 't']
        lat_dims = ['latitude', 'lat', 'y']
        lon_dims = ['longitude', 'lon', 'x']
        
        dim_names = [str(d).lower() for d in dims]
        
        # Find dimension positions
        time_idx = next((i for i, d in enumerate(dim_names) if d in time_dims), 0)
        lat_idx = next((i for i, d in enumerate(dim_names) if d in lat_dims), 1)
        lon_idx = next((i for i, d in enumerate(dim_names) if d in lon_dims), 2)
        
        # Transpose to [T, H, W]
        perm = [time_idx, lat_idx, lon_idx]
        arr = np.transpose(arr, perm)
        
        return arr
    
    def _resize_spatial(self, data: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """Resize spatial dimensions"""
        from scipy.ndimage import zoom
        
        T, C, H, W = data.shape
        target_h, target_w = target_size
        
        zoom_factors = [1, 1, target_h / H, target_w / W]
        resized = zoom(data, zoom_factors, order=1)
        
        return resized
    
    def _normalize_data(self, data: np.ndarray) -> Tuple[np.ndarray, dict]:
        """Normalize data to [-1, 1] or [0, 1] range"""
        T, C, H, W = data.shape
        
        stats = {}
        normalized = np.zeros_like(data)
        
        for c in range(C):
            channel_data = data[:, c, :, :]
            
            # Calculate statistics
            mean = np.mean(channel_data)
            std = np.std(channel_data)
            min_val = np.min(channel_data)
            max_val = np.max(channel_data)
            
            stats[f'channel_{c}'] = {
                'mean': mean,
                'std': std,
                'min': min_val,
                'max': max_val
            }
            
            # Standardize (zero mean, unit variance)
            normalized[:, c, :, :] = (channel_data - mean) / (std + 1e-8)
        
        return normalized, stats


if __name__ == '__main__':
    import yaml
    
    # Load config
    with open('configs/config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    # Download data
    downloader = NetCDFDownloader(config)
    files = downloader.download()
    
    # Process data
    if files:
        preprocessor = NetCDFPreprocessor(config)
        data, stats = preprocessor.process(files)
        print(f"Processed data shape: {data.shape}")
