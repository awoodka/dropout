#!/usr/bin/env python3
"""
Create PyTorch DataLoaders for normalized and split sequences.
"""

import numpy as np
import pickle
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import argparse
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger("dataloaders")

class SequenceDataset(Dataset):
    """PyTorch Dataset for loading normalized sequences."""
    
    def __init__(self, sequences_dir: Path, include_original_targets: bool = True):
        """
        Initialize dataset.
        
        Args:
            sequences_dir: Directory containing sequence files
            include_original_targets: Whether to include original (unnormalized) targets
        """
        self.sequences_dir = Path(sequences_dir)
        self.include_original_targets = include_original_targets
        
        # Load metadata
        with open(self.sequences_dir / 'metadata.pkl', 'rb') as f:
            self.metadata = pickle.load(f)
        
        # Get sequence files
        self.sequence_files = list(self.sequences_dir.glob('seq_*.npz'))
        self.sequence_files.sort()
        
        if len(self.sequence_files) != self.metadata['total_sequences']:
            logger.warning(f"File count mismatch: {len(self.sequence_files)} files vs {self.metadata['total_sequences']} in metadata")
        
        logger.info(f"Loaded {len(self.sequence_files)} sequences from {sequences_dir.name}")
        logger.info(f"Normalization applied: {self.metadata.get('normalization_applied', False)}")
        logger.info(f"Targets normalized: {self.metadata.get('targets_normalized', False)}")
    
    def __len__(self):
        return len(self.sequence_files)
    
    def __getitem__(self, idx):
        """Get a single sequence."""
        # Load sequence data
        data = np.load(self.sequence_files[idx])
        
        # Extract arrays
        sequence = data['data']      # (window_size, n_features)
        mask = data['mask']          # (window_size, n_features)
        target = float(data['target'])
        
        # Convert to tensors
        sequence_tensor = torch.FloatTensor(sequence)
        mask_tensor = torch.FloatTensor(mask)
        target_tensor = torch.FloatTensor([target])
        
        result = {
            'sequence': sequence_tensor,
            'mask': mask_tensor,
            'target': target_tensor,
            'seq_id': idx
        }
        
        # Include original target if available and requested
        if self.include_original_targets and 'original_target' in data:
            original_target = float(data['original_target'])
            result['original_target'] = torch.FloatTensor([original_target])
        
        # Include dates for debugging/analysis
        if 'start_date' in data and 'end_date' in data:
            result['start_date'] = str(data['start_date'])
            result['end_date'] = str(data['end_date'])
        
        return result

def create_dataloaders(data_dir: Path, batch_size: int = 32, num_workers: int = 4, 
                      pin_memory: bool = True, include_original_targets: bool = True):
    """
    Create DataLoaders for train, validation, and test sets.
    
    Args:
        data_dir: Directory containing train/val/test subdirectories
        batch_size: Batch size for DataLoaders
        num_workers: Number of worker processes for data loading
        pin_memory: Whether to pin memory for faster GPU transfer
        include_original_targets: Whether to include original targets in batches
    
    Returns:
        Dictionary with train, val, test DataLoaders
    """
    
    dataloaders = {}
    datasets = {}
    
    for split in ['train', 'val', 'test']:
        split_dir = data_dir / split
        
        if not split_dir.exists():
            logger.warning(f"Split directory not found: {split_dir}")
            continue
        
        # Create dataset
        dataset = SequenceDataset(split_dir, include_original_targets)
        datasets[split] = dataset
        
        # Create dataloader
        # Use shuffle=True for training, False for val/test for reproducibility
        shuffle = (split == 'train')
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=(split == 'train')  # Drop last incomplete batch for training
        )
        
        dataloaders[split] = dataloader
        
        logger.info(f"{split.capitalize()} DataLoader: {len(dataset)} sequences, "
                   f"{len(dataloader)} batches (batch_size={batch_size})")
    
    return dataloaders, datasets

def test_dataloaders(dataloaders: dict, max_batches: int = 2):
    """Test DataLoaders by loading a few batches."""
    
    logger.info("Testing DataLoaders...")
    
    for split_name, dataloader in dataloaders.items():
        logger.info(f"\n--- Testing {split_name.upper()} DataLoader ---")
        
        for batch_idx, batch in enumerate(dataloader):
            sequences = batch['sequence']    # (batch_size, window_size, n_features)
            masks = batch['mask']           # (batch_size, window_size, n_features)
            targets = batch['target']       # (batch_size, 1)
            
            logger.info(f"Batch {batch_idx}:")
            logger.info(f"  Sequences: {sequences.shape}")
            logger.info(f"  Masks: {masks.shape}")
            logger.info(f"  Targets: {targets.shape}")
            logger.info(f"  Target range: {targets.min():.3f} to {targets.max():.3f}")
            logger.info(f"  Real data ratio: {masks.mean():.1%}")
            
            # Check for issues
            if torch.isnan(sequences).any():
                logger.error("Found NaN values in sequences!")
            
            if torch.isinf(sequences).any():
                logger.error("Found Inf values in sequences!")
            
            if batch_idx >= max_batches - 1:
                break
    
    logger.info("DataLoader testing complete!")

def save_dataloader_demo(output_dir: Path, data_dir: Path):
    """Save a demo script showing how to use the DataLoaders."""
    
    demo_code = f'''#!/usr/bin/env python3
"""
Demo: How to use the normalized and split DataLoaders for training.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
from pathlib import Path

# Add the data processing directory to path
sys.path.append(str(Path(__file__).parent.parent / "src" / "data_collection" / "data_processing"))
from create_dataloaders import create_dataloaders

def main():
    """Demo of using DataLoaders for training."""
    
    # Configuration
    data_dir = Path("{data_dir}")
    batch_size = 32
    num_workers = 4
    
    print("Creating DataLoaders...")
    dataloaders, datasets = create_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )
    
    print(f"\\nDataset sizes:")
    for split, dataset in datasets.items():
        print(f"  {{split.capitalize()}}: {{len(dataset):,}} sequences")
    
    # Example training loop structure
    print("\\n--- Example Training Loop ---")
    
    train_loader = dataloaders['train']
    val_loader = dataloaders['val']
    
    for epoch in range(2):  # Just 2 epochs for demo
        print(f"\\nEpoch {{epoch + 1}}")
        
        # Training phase
        for batch_idx, batch in enumerate(train_loader):
            sequences = batch['sequence']  # (batch_size, 90, 27702)
            masks = batch['mask']         # (batch_size, 90, 27702)
            targets = batch['target']     # (batch_size, 1)
            
            # Your model training code would go here
            # model_output = model(sequences, masks)
            # loss = criterion(model_output, targets)
            # etc...
            
            if batch_idx == 0:  # Just show first batch info
                print(f"  Training batch shape: {{sequences.shape}}")
                print(f"  Target range: {{targets.min():.3f}} to {{targets.max():.3f}}")
            
            if batch_idx >= 2:  # Limit demo
                break
        
        # Validation phase
        print("  Validation...")
        with torch.no_grad():
            for batch_idx, batch in enumerate(val_loader):
                sequences = batch['sequence']
                targets = batch['target']
                
                # Your validation code would go here
                # model_output = model(sequences, batch['mask'])
                # val_loss = criterion(model_output, targets)
                # etc...
                
                if batch_idx >= 1:  # Limit demo
                    break
    
    print("\\nDemo complete!")
    print("\\nKey points for training:")
    print("• Use the mask tensor to handle missing data in your model")
    print("• Original targets are available if you normalized them")
    print("• Sequences are already normalized and ready for training")
    print("• Consider using gradient accumulation for larger effective batch sizes")

if __name__ == "__main__":
    main()
'''
    
    demo_file = output_dir / 'dataloader_training_demo.py'
    with open(demo_file, 'w') as f:
        f.write(demo_code)
    
    logger.info(f"Training demo saved to: {{demo_file}}")

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Create and test DataLoaders")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with train/val/test splits")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--num-workers", type=int, default=4, help="Number of worker processes (default: 4)")
    parser.add_argument("--test-only", action="store_true", help="Only test DataLoaders, don't save demo")
    return parser.parse_args()

def main():
    """Main function."""
    args = parse_args()
    
    try:
        data_dir = Path(args.data_dir)
        
        logger.info(f"Creating DataLoaders from: {{data_dir}}")
        logger.info(f"Batch size: {{args.batch_size}}")
        logger.info(f"Workers: {{args.num_workers}}")
        
        # Create DataLoaders
        dataloaders, datasets = create_dataloaders(
            data_dir=data_dir,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            pin_memory=torch.cuda.is_available()
        )
        
        # Test DataLoaders
        test_dataloaders(dataloaders)
        
        # Save demo (unless test-only)
        if not args.test_only:
            save_dataloader_demo(data_dir, data_dir)
        
        logger.info("✅ DataLoaders ready for training!")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to create DataLoaders: {{e}}")
        return False

if __name__ == "__main__":
    exit(0 if main() else 1) 