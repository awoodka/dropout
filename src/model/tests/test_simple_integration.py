#!/usr/bin/env python3
"""Simple integration test for the complete pipeline."""

import os
import sys
import tempfile
import numpy as np
import torch

# Add parent directories to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.translstm import TransLSTM
from data.dataset_npz import SequenceDatasetNPZ, create_dataloader


def test_end_to_end_integration():
    """Test the complete pipeline from data loading to model prediction."""
    
    print("🧪 Running end-to-end integration test...")
    
    # Create temporary test data
    temp_dir = tempfile.mkdtemp()
    
    try:
        # Create synthetic NPZ files
        T, F = 90, 3
        
        for i in range(3):
            # Generate realistic-looking time series data
            x = np.random.randn(T, F).astype(np.float32) * 0.02  # Small returns-like values
            mask = np.random.choice([0, 1], size=(T, F), p=[0.05, 0.95]).astype(np.float32)
            y = np.random.randn() * 0.01  # Small target return
            
            # Create file with both target types
            if i == 0:
                # Direct y target
                np.savez(
                    os.path.join(temp_dir, f'test_{i}_2023-01-0{i+1}.npz'),
                    x=x, mask=mask, y=y, end_date=f'2023-01-0{i+1}'
                )
            else:
                # SPX price pair target
                spx_t = 4500.0 + np.random.randn() * 100
                spx_t1 = spx_t * np.exp(y)  # Apply log return
                np.savez(
                    os.path.join(temp_dir, f'test_{i}_2023-01-0{i+1}.npz'),
                    x=x, mask=mask, spx_t=spx_t, spx_t1=spx_t1, end_date=f'2023-01-0{i+1}'
                )
        
        print(f"✅ Created {len(os.listdir(temp_dir))} test NPZ files")
        
        # Test dataset loading
        dataset = SequenceDatasetNPZ(
            temp_dir,
            already_normalized=True,
            time_mask_threshold=0.5,
            compute_return_from='auto'
        )
        
        print(f"✅ Dataset loaded: {len(dataset)} samples")
        
        # Test dataloader
        dataloader = create_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(dataloader))
        
        print(f"✅ Dataloader working: batch shape {batch['x'].shape}")
        
        # Test model creation
        input_dim = batch['x'].shape[-1]  # Should be 2*F = 6
        model = TransLSTM(
            in_dim=input_dim,
            d_model=32,  # Small for testing
            nhead=2,
            enc_layers=1,
            lstm_hidden=32,
            lstm_layers=1,
            dropout=0.1
        )
        
        print(f"✅ Model created: {sum(p.numel() for p in model.parameters())} parameters")
        
        # Test forward pass
        model.eval()
        with torch.no_grad():
            predictions = model(batch['x'], batch['time_pad'])
        
        print(f"✅ Forward pass successful: predictions shape {predictions.shape}")
        print(f"   Predictions: {predictions.tolist()}")
        print(f"   Targets: {batch['y'].tolist()}")
        
        # Test that predictions are reasonable (finite values)
        assert torch.isfinite(predictions).all(), "Predictions contain NaN/Inf"
        assert predictions.shape[0] == batch['x'].shape[0], "Batch size mismatch"
        
        # Test gradient computation
        model.train()
        predictions = model(batch['x'], batch['time_pad'])
        loss = torch.nn.functional.mse_loss(predictions, batch['y'])
        loss.backward()
        
        # Check gradients exist and are finite
        grad_count = 0
        for param in model.parameters():
            if param.grad is not None:
                grad_count += 1
                assert torch.isfinite(param.grad).all(), "Gradients contain NaN/Inf"
        
        print(f"✅ Gradient computation successful: {grad_count} parameters with gradients")
        
        print("🎉 End-to-end integration test PASSED!")
        
    except Exception as e:
        print(f"❌ Integration test FAILED: {e}")
        raise
    finally:
        # Clean up
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


def test_different_target_types():
    """Test that both y and spx_pair targets work correctly."""
    
    print("🧪 Testing different target types...")
    
    temp_dir = tempfile.mkdtemp()
    
    try:
        T, F = 90, 3
        x = np.random.randn(T, F).astype(np.float32)
        mask = np.ones((T, F), dtype=np.float32)
        
        # Test with y target
        y_true = 0.015
        np.savez(
            os.path.join(temp_dir, 'test_y.npz'),
            x=x, mask=mask, y=y_true
        )
        
        # Test with spx_pair target
        spx_t = 4500.0
        spx_t1 = spx_t * np.exp(0.015)  # Should give same log return
        np.savez(
            os.path.join(temp_dir, 'test_spx.npz'),
            x=x, mask=mask, spx_t=spx_t, spx_t1=spx_t1
        )
        
        # Test y target loading
        dataset_y = SequenceDatasetNPZ(temp_dir, compute_return_from='y')
        sample_y = dataset_y[0]
        
        # Test spx_pair target loading
        dataset_spx = SequenceDatasetNPZ(temp_dir, compute_return_from='spx_pair')
        sample_spx = dataset_spx[1]
        
        print(f"✅ Y target: {sample_y['y'].item():.6f}")
        print(f"✅ SPX target: {sample_spx['y'].item():.6f}")
        
        # They should be approximately equal
        assert abs(sample_y['y'].item() - 0.015) < 1e-5, "Y target incorrect"
        assert abs(sample_spx['y'].item() - 0.015) < 1e-4, "SPX target incorrect"
        
        print("🎉 Target type test PASSED!")
        
    finally:
        import shutil
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    test_end_to_end_integration()
    test_different_target_types()
    print("\n🚀 All integration tests passed! The pipeline is working correctly.")
