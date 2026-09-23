"""
Script to merge and align all market data CSV files.
Organizes data by date with columns for each ticker's price data in alphabetical order.
Adds placeholder values (-999) for missing data to maintain consistent dimensions.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import logging

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("market_data_merger")

# Placeholder value for missing data
PLACEHOLDER_VALUE = -999.0

def read_and_prepare_csv(file_path):
    """Read a single CSV file and prepare it for merging."""
    try:
        # Read CSV file
        df = pd.read_csv(file_path)
        
        # Convert column names to lowercase
        df.columns = df.columns.str.lower()
        
        # Convert date column to datetime
        df['date'] = pd.to_datetime(df['date'])
        
        # Filter data from 1993 onwards (when SPY data starts)
        df = df[df['date'] >= '2000-01-01']
        
        if len(df) == 0:
            logger.warning(f"No data after 1993 for {file_path.stem}")
            return None
        
        # Get ticker name from filename
        ticker = file_path.stem
        
        # Rename columns to include ticker
        price_columns = ['open', 'high', 'low', 'close', 'adjusted_close', 'volume']
        rename_dict = {col: f"{ticker}_{col}" for col in price_columns}
        df = df.rename(columns=rename_dict)
        
        # Set date as index
        df = df.set_index('date')
        
        return df
    except Exception as e:
        logger.error(f"Error processing {file_path}: {e}")
        return None

def add_placeholder_values(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add placeholder values (-999) for missing data to maintain consistent dimensions.
    """
    logger.info("Adding placeholder values for missing data...")
    
    # Get all unique tickers
    tickers = sorted(set(col.split('_')[0] for col in merged_df.columns))
    
    # Create new columns for missing data
    price_types = ['open', 'high', 'low', 'close', 'adjusted_close', 'volume']
    new_columns = []
    
    for ticker in tickers:
        for price_type in price_types:
            col_name = f"{ticker}_{price_type}"
            if col_name not in merged_df.columns:
                # Add missing column with placeholder values
                merged_df[col_name] = PLACEHOLDER_VALUE
                logger.debug(f"Added missing column: {col_name}")
    
    # Fill missing values in existing columns with placeholder values
    logger.info("Filling missing values with placeholder values...")
    merged_df = merged_df.fillna(PLACEHOLDER_VALUE)
    
    # Sort columns by ticker and price type
    logger.info("Sorting columns...")
    new_columns = []
    for ticker in tickers:
        for price_type in price_types:
            col_name = f"{ticker}_{price_type}"
            if col_name in merged_df.columns:
                new_columns.append(col_name)
    
    # Reorder columns
    merged_df = merged_df[new_columns]
    
    return merged_df

def normalize_sequence_individually(sequence: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Normalize each sequence using its OWN statistics (much better for financial data).
    """
    normalized_sequence = sequence.copy()
    
    for col in range(sequence.shape[1]):
        col_data = sequence[:, col]
        col_mask = mask[:, col]
        
        # Get real values for THIS sequence only
        real_values = col_data[col_mask == 1.0]
        
        if len(real_values) > 1:  # Need at least 2 values
            mean = np.mean(real_values)
            std = np.std(real_values)
            
            if std > 1e-8:  # Avoid division by zero
                # Normalize using THIS sequence's statistics
                normalized_values = (real_values - mean) / std
                normalized_sequence[col_mask == 1.0, col] = normalized_values
                
        # Masked values stay 0
        normalized_sequence[col_mask == 0.0, col] = 0.0
    
    return normalized_sequence

def merge_market_data():
    """Merge all market data CSV files into a single aligned dataset."""
    # Paths relative to the repo root (three levels up from this file)
    base_dir = Path(__file__).resolve().parents[3]
    raw_dir = base_dir / "data/raw"
    processed_dir = base_dir / "data/processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all CSV files
    csv_files = list(raw_dir.glob("*.csv"))
    logger.info(f"Found {len(csv_files)} CSV files to process")
    
    # Read and prepare all dataframes
    dfs = []
    for file_path in tqdm(csv_files, desc="Reading CSV files"):
        df = read_and_prepare_csv(file_path)
        if df is not None:
            dfs.append(df)
    
    if not dfs:
        logger.error("No valid dataframes to merge")
        return False
    
    # Merge all dataframes
    logger.info("Merging dataframes...")
    merged_df = pd.concat(dfs, axis=1)
    
    # Add placeholder values for missing data
    merged_df = add_placeholder_values(merged_df)
    
    # Sort index (dates)
    merged_df = merged_df.sort_index()
    
    # Save merged data
    output_file = processed_dir / "merged_market_data.csv"
    logger.info(f"Saving merged data to {output_file}")
    merged_df.to_csv(output_file)
    
    # Save metadata
    metadata = {
        'num_tickers': len(set(col.split('_')[0] for col in merged_df.columns)),
        'date_range': {
            'start': merged_df.index.min().strftime('%Y-%m-%d'),
            'end': merged_df.index.max().strftime('%Y-%m-%d')
        },
        'num_dates': len(merged_df),
        'price_types': ['open', 'high', 'low', 'close', 'adjusted_close', 'volume'],
        'tickers': sorted(set(col.split('_')[0] for col in merged_df.columns)),
        'placeholder_value': PLACEHOLDER_VALUE
    }
    
    # Save metadata as JSON
    import json
    with open(processed_dir / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)
    
    logger.info("Data merging completed successfully")
    logger.info(f"Number of tickers: {metadata['num_tickers']}")
    logger.info(f"Date range: {metadata['date_range']['start']} to {metadata['date_range']['end']}")
    logger.info(f"Number of trading days: {len(merged_df)}")
    logger.info(f"Placeholder value: {PLACEHOLDER_VALUE}")
    
    return True

if __name__ == "__main__":
    success = merge_market_data()
    exit(0 if success else 1) 