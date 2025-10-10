"""
NPZ dataset loader for sequence data with proper leakage prevention.
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import Dict, List, Optional, Union
from datetime import datetime
import re


class SequenceDatasetNPZ(Dataset):
    """
    Dataset for loading NPZ files with sequence data.
    
    Expected NPZ schema:
    - x: float32 array of shape [T=90, F] → features
    - mask: float32/uint8 [90, F] → 1.0 present, 0.0 missing
    - One of:
        - y: float32 scalar → next-day log return of SPY
        - spx_t: float (today's close), spx_t1: float (next-day close)
    - Optional: start_date, end_date as ISO strings
    """
    
    def __init__(
        self, 
        folder: str, 
        already_normalized: bool = True,
        time_mask_threshold: float = 0.5,
        compute_return_from: str = "auto"
    ):
        """
        Initialize dataset.
        
        Args:
            folder: Path to directory containing NPZ files
            already_normalized: Whether data is pre-normalized
            time_mask_threshold: Threshold for time padding mask (0.5 = PAD if <50% present)
            compute_return_from: How to compute returns ('y', 'spx_pair', 'auto')
        """
        self.folder = folder
        self.already_normalized = already_normalized
        self.time_mask_threshold = time_mask_threshold
        self.compute_return_from = compute_return_from
        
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
    
    def _validate_schema(self):
        """Validate that NPZ files have expected schema."""
        if not self.file_paths:
            return
            
        sample_path = self.file_paths[0]
        try:
            data = np.load(sample_path)
            
            # Check required keys
            if 'x' not in data:
                raise ValueError(f"NPZ file {sample_path} missing 'x' key")
            if 'mask' not in data:
                raise ValueError(f"NPZ file {sample_path} missing 'mask' key")
            
            # Check shapes
            x = data['x']
            mask = data['mask']
            
            if x.ndim != 2:
                raise ValueError(f"Expected x to be 2D, got shape {x.shape}")
            if mask.ndim != 2:
                raise ValueError(f"Expected mask to be 2D, got shape {mask.shape}")
            if x.shape != mask.shape:
                raise ValueError(f"x shape {x.shape} != mask shape {mask.shape}")
            
            # Check target availability
            has_y = 'y' in data
            has_spx_pair = 'spx_t' in data and 'spx_t1' in data
            
            if not has_y and not has_spx_pair:
                raise ValueError(
                    f"NPZ file {sample_path} must have either 'y' or ('spx_t', 'spx_t1')"
                )
            
            print(f"Dataset validation passed. Schema: x{x.shape}, mask{mask.shape}")
            if has_y:
                print(f"  Target: y (direct log return)")
            if has_spx_pair:
                print(f"  Target: spx_t/spx_t1 pair")
                
        except Exception as e:
            raise ValueError(f"Schema validation failed for {sample_path}: {e}")
    
    def __len__(self) -> int:
        return len(self.file_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, float, datetime]]:
        """
        Load and process a single sequence.
        
        Returns:
            Dict with keys:
            - x: [T, 2F] float32 tensor (concat of features and masks)
            - time_pad: [T] bool tensor (True where timestep should be padded)
            - y: scalar float32 (next-day log return)
            - end_date: datetime or None
        """
        file_path = self.file_paths[idx]
        
        try:
            data = np.load(file_path)
            
            # Load features and mask
            x = data['x'].astype(np.float32)  # [T, F]
            mask = data['mask'].astype(np.float32)  # [T, F]
            
            T, F = x.shape
            
            # Normalize if needed (causal z-score, features only)
            if not self.already_normalized:
                x = self._causal_normalize(x)
            
            # Compute target (CRITICAL: no leakage)
            y = self._compute_target(data)
            
            # Create time padding mask
            time_pad = self._compute_time_padding_mask(mask)
            
            # Concatenate features and masks -> [T, 2F]
            x_with_mask = np.concatenate([x, mask], axis=1)
            
            # Extract end date if available
            end_date = self._extract_end_date(data, file_path)
            
            return {
                'x': torch.from_numpy(x_with_mask),  # [T, 2F]
                'time_pad': torch.from_numpy(time_pad),  # [T]
                'y': torch.tensor(y, dtype=torch.float32),  # scalar
                'end_date': end_date,
                'file_path': file_path  # For debugging
            }
            
        except Exception as e:
            raise RuntimeError(f"Failed to load {file_path}: {e}")
    
    def _causal_normalize(self, x: np.ndarray) -> np.ndarray:
        """
        Perform causal z-score normalization over time dimension.
        Only normalizes features, never masks.
        
        Args:
            x: [T, F] feature array
            
        Returns:
            Normalized features [T, F]
        """
        T, F = x.shape
        x_norm = np.zeros_like(x)
        
        for t in range(T):
            if t == 0:
                # First timestep: just zero-mean
                x_norm[t] = x[t] - x[t]  # zeros
            else:
                # Use history up to (but not including) current timestep
                hist = x[:t]  # [0:t]
                
                if hist.size > 0:
                    mean = np.mean(hist, axis=0)  # [F]
                    std = np.std(hist, axis=0)  # [F]
                    std = np.where(std < 1e-8, 1.0, std)  # Avoid division by zero
                    
                    x_norm[t] = (x[t] - mean) / std
                else:
                    x_norm[t] = x[t]
        
        return x_norm
    
    def _compute_target(self, data: Dict[str, np.ndarray]) -> float:
        """
        Compute next-day log return target.
        CRITICAL: Never use spx_t1 in inputs or normalization.
        """
        if self.compute_return_from == "y" or (
            self.compute_return_from == "auto" and "y" in data
        ):
            return float(data['y'])
        
        elif self.compute_return_from == "spx_pair" or (
            self.compute_return_from == "auto" and "spx_t" in data and "spx_t1" in data
        ):
            spx_t = float(data['spx_t'])
            spx_t1 = float(data['spx_t1'])
            
            if spx_t <= 0 or spx_t1 <= 0:
                raise ValueError(f"Invalid SPX prices: spx_t={spx_t}, spx_t1={spx_t1}")
            
            return np.log(spx_t1) - np.log(spx_t)
        
        else:
            raise ValueError(
                f"Cannot compute target with compute_return_from='{self.compute_return_from}'"
            )
    
    def _compute_time_padding_mask(self, mask: np.ndarray) -> np.ndarray:
        """
        Compute time padding mask for attention.
        At each timestep t, compute present ratio q = mean(mask[t, :])
        Mark PAD=True if q < (1 - threshold)
        
        Args:
            mask: [T, F] mask array
            
        Returns:
            time_pad: [T] boolean array (True = should be padded)
        """
        T, F = mask.shape
        time_pad = np.zeros(T, dtype=bool)
        
        for t in range(T):
            present_ratio = np.mean(mask[t, :])
            time_pad[t] = present_ratio < (1.0 - self.time_mask_threshold)
        
        return time_pad
    
    def _extract_end_date(self, data: Dict[str, np.ndarray], file_path: str) -> Optional[datetime]:
        """
        Extract end date for embargo purposes.
        Priority: NPZ key > dates array > filename regex.
        """
        # Try NPZ keys first
        if 'end_date' in data:
            try:
                date_str = str(data['end_date'])
                return datetime.fromisoformat(date_str.replace('Z', '+00:00'))
            except:
                pass
        
        # Try dates array (use last element)
        if 'dates' in data:
            try:
                dates = data['dates']
                if len(dates) > 0:
                    date_str = str(dates[-1])
                    return datetime.fromisoformat(date_str.replace('Z', '+00:00'))
            except:
                pass
        
        # Try filename regex
        try:
            basename = os.path.basename(file_path)
            # Look for YYYY-MM-DD pattern
            match = re.search(r'(\d{4}-\d{2}-\d{2})', basename)
            if match:
                return datetime.strptime(match.group(1), '%Y-%m-%d')
        except:
            pass
        
        return None
    
    def get_file_paths(self) -> List[str]:
        """Return list of file paths for embargo processing."""
        return self.file_paths.copy()
    
    def filter_paths(self, kept_paths: List[str]) -> 'SequenceDatasetNPZ':
        """
        Create a new dataset with filtered file paths.
        Used after embargo processing.
        """
        new_dataset = SequenceDatasetNPZ(
            folder="",  # Not used since we'll override file_paths
            already_normalized=self.already_normalized,
            time_mask_threshold=self.time_mask_threshold,
            compute_return_from=self.compute_return_from
        )
        new_dataset.file_paths = [p for p in kept_paths if p in self.file_paths]
        return new_dataset


def create_dataloader(
    dataset: SequenceDatasetNPZ,
    batch_size: int,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = True
) -> torch.utils.data.DataLoader:
    """Create a DataLoader for the NPZ dataset."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )


def custom_collate_fn(batch):
    """Custom collate function that handles datetime objects and file paths."""
    return {
        'x': torch.stack([item['x'] for item in batch]),
        'time_pad': torch.stack([item['time_pad'] for item in batch]),
        'y': torch.stack([item['y'] for item in batch]),
        'end_date': [item['end_date'] for item in batch],
        'file_path': [item['file_path'] for item in batch]
    }
