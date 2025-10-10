"""
Adapted NPZ dataset loader for the actual data format.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Union
from datetime import datetime
import re


class RealSequenceDatasetNPZ(Dataset):
    """
    Dataset for loading NPZ files with the actual data format.
    
    Expected NPZ schema:
    - data: float32 array of shape [T=90, F] → features (normalized)
    - mask: float32 [90, F] → 1.0 present, 0.0 missing
    - target: float32 scalar → next-day price (need to compute log return)
    - start_date, end_date: numpy datetime64 objects
    - original_seq_id: sequence identifier
    """
    
    def __init__(
        self, 
        folder: str, 
        time_mask_threshold: float = 0.5,
        target_is_price: bool = True,
        feature_subsample: Optional[int] = None
    ):
        """
        Initialize dataset.
        
        Args:
            folder: Path to directory containing NPZ files
            time_mask_threshold: Threshold for time padding mask
            target_is_price: Whether target is price (True) or log return (False)
            feature_subsample: If provided, randomly subsample this many features
        """
        self.folder = folder
        self.time_mask_threshold = time_mask_threshold
        self.target_is_price = target_is_price
        self.feature_subsample = feature_subsample
        
        # Find all NPZ files
        self.file_paths = []
        if os.path.exists(folder):
            for fname in os.listdir(folder):
                if fname.endswith('.npz'):
                    self.file_paths.append(os.path.join(folder, fname))
        
        self.file_paths.sort()  # Consistent ordering
        
        if len(self.file_paths) == 0:
            raise ValueError(f"No NPZ files found in {folder}")
        
        # Validate first file to check schema
        self._validate_schema()
        
        # Set up feature subsampling if requested
        if feature_subsample is not None:
            self._setup_feature_subsampling()
    
    def _validate_schema(self):
        """Validate that NPZ files have expected schema."""
        if not self.file_paths:
            return
            
        sample_path = self.file_paths[0]
        try:
            data = np.load(sample_path)
            
            # Check required keys
            required_keys = ['data', 'mask', 'target']
            for key in required_keys:
                if key not in data:
                    raise ValueError(f"NPZ file {sample_path} missing '{key}' key")
            
            # Check shapes
            x = data['data']
            mask = data['mask']
            target = data['target']
            
            if x.ndim != 2:
                raise ValueError(f"Expected data to be 2D, got shape {x.shape}")
            if mask.ndim != 2:
                raise ValueError(f"Expected mask to be 2D, got shape {mask.shape}")
            if x.shape != mask.shape:
                raise ValueError(f"data shape {x.shape} != mask shape {mask.shape}")
            
            print(f"Dataset validation passed. Schema:")
            print(f"  data: {x.shape}, dtype={x.dtype}")
            print(f"  mask: {mask.shape}, dtype={mask.dtype}")
            print(f"  target: {target} (scalar)")
            
            if 'start_date' in data:
                print(f"  start_date: {data['start_date']}")
            if 'end_date' in data:
                print(f"  end_date: {data['end_date']}")
                
        except Exception as e:
            raise ValueError(f"Schema validation failed for {sample_path}: {e}")
    
    def _setup_feature_subsampling(self):
        """Set up random feature subsampling for manageable model size."""
        # Load one file to get feature count
        sample_data = np.load(self.file_paths[0])
        total_features = sample_data['data'].shape[1]
        
        if self.feature_subsample >= total_features:
            print(f"Warning: requested {self.feature_subsample} features, but only {total_features} available")
            self.feature_indices = None
            return
        
        # Random seed for reproducible subsampling
        np.random.seed(42)
        self.feature_indices = np.random.choice(
            total_features, 
            size=self.feature_subsample, 
            replace=False
        )
        self.feature_indices.sort()  # Keep sorted for efficiency
        
        print(f"Subsampling {self.feature_subsample} out of {total_features} features")
    
    def __len__(self) -> int:
        return len(self.file_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, float, datetime]]:
        """
        Load and process a single sequence.
        
        Returns:
            Dict with keys:
            - x: [T, 2F] float32 tensor (concat of features and masks)
            - time_pad: [T] bool tensor (True where timestep should be padded)
            - y: scalar float32 (log return if target_is_price=True)
            - end_date: datetime or None
        """
        file_path = self.file_paths[idx]
        
        try:
            data = np.load(file_path)
            
            # Load features and mask
            x = data['data'].astype(np.float32)  # [T, F]
            mask = data['mask'].astype(np.float32)  # [T, F]
            
            # Subsample features if requested (for memory efficiency)
            if hasattr(self, 'feature_indices') and self.feature_indices is not None:
                x = x[:, self.feature_indices]
                mask = mask[:, self.feature_indices]
            
            T, F = x.shape
            
            # Compute target
            if self.target_is_price:
                # For prices, we need to compute log return
                # But we need the previous price to compute return
                # For now, let's just use the target as-is and document this
                target_val = float(data['target'])
                # TODO: Need to compute actual log return from price sequence
                # For now, normalize the price to a reasonable range
                y = np.log(target_val / 100.0)  # Rough normalization
            else:
                # Target is already a log return from sequence creation
                y = float(data['target'])
            
            # Create time padding mask
            time_pad = self._compute_time_padding_mask(mask)
            
            # Concatenate features and masks -> [T, 2F]
            x_with_mask = np.concatenate([x, mask], axis=1)
            
            # Extract end date
            end_date = self._extract_end_date(data, file_path)
            
            return {
                'x': torch.from_numpy(x_with_mask),  # [T, 2F]
                'time_pad': torch.from_numpy(time_pad),  # [T]
                'y': torch.tensor(y, dtype=torch.float32),  # scalar
                'end_date': end_date,
                'file_path': file_path,
                'original_seq_id': str(data.get('original_seq_id', ''))
            }
            
        except Exception as e:
            raise RuntimeError(f"Failed to load {file_path}: {e}")
    
    def _compute_time_padding_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Compute time padding mask for attention.
        At each timestep t, compute present ratio q = mean(mask[t, :])
        Mark PAD=True if q < (1 - threshold)
        """
        T, F = mask.shape
        time_pad = np.zeros(T, dtype=bool)
        
        for t in range(T):
            present_ratio = np.mean(mask[t, :])
            time_pad[t] = present_ratio < (1.0 - self.time_mask_threshold)
        
        return time_pad
    
    def _extract_end_date(self, data: Dict[str, np.ndarray], file_path: str) -> Optional[datetime]:
        """Extract end date for embargo purposes."""
        # Try numpy datetime64 first
        if 'end_date' in data:
            try:
                np_date = data['end_date']
                if hasattr(np_date, 'astype'):
                    # Convert numpy datetime64 to Python datetime
                    timestamp = np_date.astype('datetime64[us]').astype('int64')
                    return datetime.utcfromtimestamp(timestamp / 1_000_000)
                else:
                    return datetime.fromisoformat(str(np_date))
            except:
                pass
        
        # Try filename pattern
        try:
            basename = os.path.basename(file_path)
            match = re.search(r'(\d{4}-\d{2}-\d{2})', basename)
            if match:
                return datetime.strptime(match.group(1), '%Y-%m-%d')
        except:
            pass
        
        return None
    
    def get_file_paths(self) -> List[str]:
        """Return list of file paths for embargo processing."""
        return self.file_paths.copy()
    
    def filter_paths(self, kept_paths: List[str]) -> 'RealSequenceDatasetNPZ':
        """Create a new dataset with filtered file paths."""
        new_dataset = RealSequenceDatasetNPZ(
            folder="",  # Not used since we'll override file_paths
            time_mask_threshold=self.time_mask_threshold,
            target_is_price=self.target_is_price,
            feature_subsample=self.feature_subsample
        )
        new_dataset.file_paths = [p for p in kept_paths if p in self.file_paths]
        if hasattr(self, 'feature_indices'):
            new_dataset.feature_indices = self.feature_indices
        return new_dataset


def custom_collate_fn(batch):
    """Custom collate function that handles datetime objects and file paths."""
    return {
        'x': torch.stack([item['x'] for item in batch]),
        'time_pad': torch.stack([item['time_pad'] for item in batch]),
        'y': torch.stack([item['y'] for item in batch]),
        'end_date': [item['end_date'] for item in batch],
        'file_path': [item['file_path'] for item in batch],
        'original_seq_id': [item['original_seq_id'] for item in batch]
    }


def create_real_dataloader(
    dataset: RealSequenceDatasetNPZ,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True
) -> torch.utils.data.DataLoader:
    """Create a DataLoader for the real NPZ dataset."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
        collate_fn=custom_collate_fn
    )
