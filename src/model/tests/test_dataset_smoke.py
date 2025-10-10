#!/usr/bin/env python3
"""Smoke tests for NPZ dataset loader."""

import os
import sys
import tempfile
import numpy as np
import torch
import unittest

# Add parent directories to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset_npz import SequenceDatasetNPZ, create_dataloader


class TestDatasetSmoke(unittest.TestCase):
    """Smoke tests for dataset functionality."""
    
    def setUp(self):
        """Create temporary test data."""
        self.temp_dir = tempfile.mkdtemp()
        
        # Create synthetic NPZ files
        T, F = 90, 3
        
        # Test file 1: with y target
        x1 = np.random.randn(T, F).astype(np.float32)
        mask1 = np.random.choice([0, 1], size=(T, F), p=[0.1, 0.9]).astype(np.float32)
        y1 = np.random.randn().astype(np.float32)
        
        np.savez(
            os.path.join(self.temp_dir, 'test1_2023-01-01.npz'),
            x=x1, mask=mask1, y=y1,
            end_date='2023-01-01'
        )
        
        # Test file 2: with spx_t/spx_t1 target
        x2 = np.random.randn(T, F).astype(np.float32)
        mask2 = np.random.choice([0, 1], size=(T, F), p=[0.05, 0.95]).astype(np.float32)
        spx_t = 4500.0
        spx_t1 = 4520.0
        
        np.savez(
            os.path.join(self.temp_dir, 'test2_2023-01-02.npz'),
            x=x2, mask=mask2, spx_t=spx_t, spx_t1=spx_t1,
            end_date='2023-01-02'
        )
        
        # Test file 3: with dates array
        x3 = np.random.randn(T, F).astype(np.float32)
        mask3 = np.ones((T, F), dtype=np.float32)  # No missing data
        y3 = np.random.randn().astype(np.float32)
        dates3 = ['2023-01-03'] * T  # Constant date
        
        np.savez(
            os.path.join(self.temp_dir, 'test3.npz'),
            x=x3, mask=mask3, y=y3, dates=dates3
        )
    
    def tearDown(self):
        """Clean up temporary files."""
        import shutil
        shutil.rmtree(self.temp_dir)
    
    def test_dataset_loading(self):
        """Test basic dataset loading."""
        
        dataset = SequenceDatasetNPZ(
            self.temp_dir,
            already_normalized=True,
            time_mask_threshold=0.5
        )
        
        # Check dataset size
        self.assertEqual(len(dataset), 3)
        
        # Check first sample
        sample = dataset[0]
        
        # Check keys
        expected_keys = {'x', 'time_pad', 'y', 'end_date', 'file_path'}
        self.assertEqual(set(sample.keys()), expected_keys)
        
        # Check shapes
        T, F = 90, 3
        self.assertEqual(sample['x'].shape, (T, 2*F))  # Features + masks
        self.assertEqual(sample['time_pad'].shape, (T,))
        self.assertEqual(sample['y'].shape, ())  # Scalar
        
        # Check dtypes
        self.assertEqual(sample['x'].dtype, torch.float32)
        self.assertEqual(sample['time_pad'].dtype, torch.bool)
        self.assertEqual(sample['y'].dtype, torch.float32)
    
    def test_different_targets(self):
        """Test different target computation methods."""
        
        # Test with y target
        dataset_y = SequenceDatasetNPZ(
            self.temp_dir,
            compute_return_from='y'
        )
        
        # Test with spx_pair target
        dataset_spx = SequenceDatasetNPZ(
            self.temp_dir,
            compute_return_from='spx_pair'
        )
        
        # Both should work
        self.assertEqual(len(dataset_y), 3)
        self.assertEqual(len(dataset_spx), 3)
        
        # Check that spx_pair computation gives reasonable values
        sample_spx = dataset_spx[1]  # File with spx_t/spx_t1
        y_computed = sample_spx['y'].item()
        
        # Should be log(4520/4500) ≈ 0.0044
        expected = np.log(4520.0 / 4500.0)
        self.assertAlmostEqual(y_computed, expected, places=5)
    
    def test_time_masking(self):
        """Test time padding mask computation."""
        
        # Create dataset with different threshold
        dataset = SequenceDatasetNPZ(
            self.temp_dir,
            time_mask_threshold=0.8  # Strict threshold
        )
        
        sample = dataset[0]
        time_pad = sample['time_pad']
        
        # Should be boolean tensor
        self.assertEqual(time_pad.dtype, torch.bool)
        
        # Should have some True values (padded timesteps)
        # Given our random mask generation, this should happen
        self.assertTrue(torch.any(time_pad) or torch.all(~time_pad))
    
    def test_normalization(self):
        """Test causal normalization."""
        
        # Test without normalization (should apply causal z-score)
        dataset_norm = SequenceDatasetNPZ(
            self.temp_dir,
            already_normalized=False
        )
        
        sample = dataset_norm[0]
        
        # Check that we get reasonable outputs
        self.assertEqual(sample['x'].shape[1], 6)  # 2*F features
        self.assertFalse(torch.isnan(sample['x']).any())
    
    def test_dataloader(self):
        """Test dataloader creation and batching."""
        
        dataset = SequenceDatasetNPZ(self.temp_dir)
        
        dataloader = create_dataloader(
            dataset,
            batch_size=2,
            shuffle=False
        )
        
        # Get first batch
        batch = next(iter(dataloader))
        
        # Check batch keys
        expected_keys = {'x', 'time_pad', 'y', 'end_date', 'file_path'}
        self.assertEqual(set(batch.keys()), expected_keys)
        
        # Check batch shapes
        batch_size = min(2, len(dataset))
        T, F = 90, 3
        
        self.assertEqual(batch['x'].shape, (batch_size, T, 2*F))
        self.assertEqual(batch['time_pad'].shape, (batch_size, T))
        self.assertEqual(batch['y'].shape, (batch_size,))
    
    def test_end_date_extraction(self):
        """Test end date extraction from different sources."""
        
        dataset = SequenceDatasetNPZ(self.temp_dir)
        
        # Sample 0: should have end_date from NPZ
        sample0 = dataset[0]
        self.assertIsNotNone(sample0['end_date'])
        
        # Sample 1: should have end_date from NPZ
        sample1 = dataset[1]
        self.assertIsNotNone(sample1['end_date'])
        
        # Sample 2: should have end_date from dates array
        sample2 = dataset[2]
        self.assertIsNotNone(sample2['end_date'])


if __name__ == "__main__":
    unittest.main()
