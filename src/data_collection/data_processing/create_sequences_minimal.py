#!/usr/bin/env python3
"""
Minimal sequence creation that saves sequences in compact numpy format.
This approach saves sequences as separate files instead of one huge CSV.
"""

import os
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
import logging
import pickle

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("minimal_sequence_creator")

PLACEHOLDER_VALUE = -999.0

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Create minimal sequences from market data")
    parser.add_argument("--input", type=str, required=True, help="Input CSV file path")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for sequence files")
    parser.add_argument("--window", type=int, default=90, help="Window size (default: 90)")
    parser.add_argument("--stride", type=int, default=5, help="Stride (default: 5 for speed)")
    parser.add_argument("--test", action="store_true", help="Test mode - create only first 10 sequences")
    return parser.parse_args()

def create_sequences_minimal(df: pd.DataFrame, window_size: int, stride: int, 
                           output_dir: Path, test_mode: bool = False) -> dict:
    """
    Create sequences and save them as individual numpy files.
    This is much more memory efficient than creating one giant DataFrame.
    """
    # Find SPY adjusted close column for target (use adjusted close for consistency)
    spy_close_col = 'SPY.US_adjusted_close'
    if spy_close_col not in df.columns:
        logger.error(f"{spy_close_col} column not found")
        return {}
    
    # Convert to numpy for speed
    data_array = df.values.astype(np.float32)
    dates = df.index.values
    columns = df.columns.values
    spy_close_idx = list(df.columns).index(spy_close_col)
    
    # Calculate sequences
    total_sequences = (len(data_array) - window_size) // stride + 1
    if test_mode:
        total_sequences = min(total_sequences, 10)
    
    logger.info(f"Creating {total_sequences} sequences as individual files...")
    
    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metadata = {
        'total_sequences': 0,
        'window_size': window_size,
        'stride': stride,
        'n_features': len(columns),
        'feature_names': columns.tolist(),
        'dates': [],
        'targets': []
    }
    
    for seq_idx in tqdm(range(total_sequences), desc="Creating sequences"):
        start_idx = seq_idx * stride
        end_idx = start_idx + window_size
        
        if end_idx >= len(data_array):
            break
        
        # Extract window data: shape (window_size, n_features)
        window_data = data_array[start_idx:end_idx]
        
        # Get target as log return (next-day price / current-day price)
        target_idx = end_idx
        current_price = data_array[end_idx-1, spy_close_idx]  # Last price in sequence
        next_price = data_array[target_idx, spy_close_idx] if target_idx < len(data_array) else PLACEHOLDER_VALUE
        
        if next_price != PLACEHOLDER_VALUE and current_price != PLACEHOLDER_VALUE and current_price > 0:
            # Compute log return: log(next_price / current_price)
            target_value = np.log(next_price / current_price)
        else:
            target_value = PLACEHOLDER_VALUE
        
        # Create mask: 1 for real data, 0 for placeholder/NaN
        mask = ((window_data != PLACEHOLDER_VALUE) & ~np.isnan(window_data)).astype(np.float32)
        
        # Replace placeholders and NaN with 0
        clean_data = np.where((window_data == PLACEHOLDER_VALUE) | np.isnan(window_data), 0.0, window_data)
        
        # Save sequence as numpy file
        sequence_file = output_dir / f"seq_{seq_idx:06d}.npz"
        np.savez_compressed(
            sequence_file,
            data=clean_data,
            mask=mask,
            target=target_value,
            start_date=dates[start_idx],
            end_date=dates[end_idx-1]
        )
        
        # Update metadata
        metadata['dates'].append({
            'seq_id': seq_idx,
            'start_date': str(dates[start_idx]),
            'end_date': str(dates[end_idx-1])
        })
        metadata['targets'].append(float(target_value))
        metadata['total_sequences'] += 1
    
    # Save metadata
    with open(output_dir / 'metadata.pkl', 'wb') as f:
        pickle.dump(metadata, f)
    
    # Save feature names for reference
    pd.DataFrame({'feature_names': columns}).to_csv(output_dir / 'features.csv', index=False)
    
    logger.info(f"Saved {metadata['total_sequences']} sequences to {output_dir}")
    return metadata

def load_sequence(sequence_file: Path) -> dict:
    """
    Load a single sequence from file.
    """
    data = np.load(sequence_file)
    return {
        'data': data['data'],      # Shape: (window_size, n_features)
        'mask': data['mask'],      # Shape: (window_size, n_features)
        'target': float(data['target']),
        'start_date': str(data['start_date']),
        'end_date': str(data['end_date'])
    }

def create_sample_dataloader_demo(output_dir: Path):
    """
    Create a demo showing how to load sequences for training.
    """
    demo_file = output_dir / 'dataloader_demo.py'
    
    demo_code = '''#!/usr/bin/env python3
"""
Demo: How to load sequences for model training.
"""

import numpy as np
import pickle
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

class SequenceDataset(Dataset):
    """PyTorch Dataset for loading sequences."""
    
    def __init__(self, sequence_dir):
        self.sequence_dir = Path(sequence_dir)
        
        # Load metadata
        with open(self.sequence_dir / 'metadata.pkl', 'rb') as f:
            self.metadata = pickle.load(f)
        
        self.sequence_files = list(self.sequence_dir.glob('seq_*.npz'))
        self.sequence_files.sort()
        
        print(f"Found {len(self.sequence_files)} sequences")
        print(f"Window size: {self.metadata['window_size']}")
        print(f"Features: {self.metadata['n_features']}")
    
    def __len__(self):
        return len(self.sequence_files)
    
    def __getitem__(self, idx):
        # Load sequence
        data = np.load(self.sequence_files[idx])
        
        # Extract data
        sequence = data['data']      # (window_size, n_features)
        mask = data['mask']          # (window_size, n_features)
        target = float(data['target'])
        
        # Convert to tensors
        sequence_tensor = torch.FloatTensor(sequence)
        mask_tensor = torch.FloatTensor(mask)
        target_tensor = torch.FloatTensor([target])
        
        return {
            'sequence': sequence_tensor,
            'mask': mask_tensor,
            'target': target_tensor
        }

# Example usage:
if __name__ == "__main__":
    # Create dataset
    dataset = SequenceDataset('.')
    
    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # Example training loop
    for batch_idx, batch in enumerate(dataloader):
        sequences = batch['sequence']    # Shape: (batch_size, window_size, n_features)
        masks = batch['mask']           # Shape: (batch_size, window_size, n_features)
        targets = batch['target']       # Shape: (batch_size, 1)
        
        print(f"Batch {batch_idx}: sequences={sequences.shape}, targets={targets.shape}")
        
        if batch_idx >= 2:  # Just show first few batches
            break
'''
    
    with open(demo_file, 'w') as f:
        f.write(demo_code)
    
    logger.info(f"Created dataloader demo at {demo_file}")

def main():
    """Main function for minimal sequence creation."""
    args = parse_args()
    
    try:
        input_file = Path(args.input)
        output_dir = Path(args.output_dir)
        window_size = args.window
        stride = args.stride
        test_mode = args.test
        
        logger.info(f"Minimal processing: window={window_size}, stride={stride}")
        if test_mode:
            logger.info("Test mode - creating first 10 sequences only")
        
        # Read data
        logger.info("Reading input file...")
        df = pd.read_csv(input_file, parse_dates=['date'], index_col='date')
        logger.info(f"Loaded {len(df)} rows and {len(df.columns)} columns")
        
        # Create sequences
        metadata = create_sequences_minimal(df, window_size, stride, output_dir, test_mode)
        
        if metadata['total_sequences'] > 0:
            logger.info(f"Successfully created {metadata['total_sequences']} sequences")
            logger.info(f"Each sequence: {window_size} steps × {metadata['n_features']} features")
            logger.info(f"Output directory: {output_dir}")
            
            # Create demo dataloader
            create_sample_dataloader_demo(output_dir)
            
            # Show example of loading a sequence
            if test_mode and metadata['total_sequences'] > 0:
                logger.info("\\nExample sequence:")
                seq_file = output_dir / "seq_000000.npz"
                if seq_file.exists():
                    example = load_sequence(seq_file)
                    logger.info(f"  Data shape: {example['data'].shape}")
                    logger.info(f"  Mask shape: {example['mask'].shape}")
                    logger.info(f"  Target: {example['target']}")
                    logger.info(f"  Date range: {example['start_date']} to {example['end_date']}")
        else:
            logger.warning("No sequences were created")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to create sequences: {e}")
        return False

if __name__ == "__main__":
    exit(0 if main() else 1) 