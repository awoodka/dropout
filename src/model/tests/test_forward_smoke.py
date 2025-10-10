#!/usr/bin/env python3
"""Smoke tests for model forward pass."""

import os
import sys
import torch
import unittest

# Add parent directories to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.translstm import TransLSTM
from models.posenc import PositionalEncoding


class TestModelSmoke(unittest.TestCase):
    """Smoke tests for model functionality."""
    
    def setUp(self):
        """Set up test parameters."""
        self.batch_size = 4
        self.seq_len = 90
        self.feature_dim = 6  # 2 * 3 features (features + masks)
        self.device = torch.device('cpu')
    
    def test_positional_encoding(self):
        """Test positional encoding module."""
        
        d_model = 128
        pos_enc = PositionalEncoding(d_model, dropout=0.1)
        
        # Test input
        x = torch.randn(self.batch_size, self.seq_len, d_model)
        
        # Forward pass
        output = pos_enc(x)
        
        # Check output shape
        self.assertEqual(output.shape, x.shape)
        
        # Check that output is different from input (due to positional encoding)
        self.assertFalse(torch.allclose(output, x))
    
    def test_translstm_forward(self):
        """Test TransLSTM forward pass."""
        
        model = TransLSTM(
            in_dim=self.feature_dim,
            d_model=64,
            nhead=4,
            enc_layers=2,
            lstm_hidden=64,
            lstm_layers=1,
            dropout=0.1
        )
        
        model.eval()
        
        # Create test inputs
        x = torch.randn(self.batch_size, self.seq_len, self.feature_dim)
        time_pad = torch.zeros(self.batch_size, self.seq_len, dtype=torch.bool)
        
        # Add some padding
        time_pad[:, -5:] = True  # Last 5 timesteps are padded
        
        # Forward pass
        with torch.no_grad():
            predictions = model(x, time_pad)
        
        # Check output shape
        self.assertEqual(predictions.shape, (self.batch_size,))
        
        # Check output is finite
        self.assertTrue(torch.isfinite(predictions).all())
    
    def test_translstm_without_padding(self):
        """Test TransLSTM without time padding mask."""
        
        model = TransLSTM(
            in_dim=self.feature_dim,
            d_model=32,
            nhead=2,
            enc_layers=1,
            lstm_hidden=32,
            lstm_layers=1,
            dropout=0.0
        )
        
        model.eval()
        
        # Create test inputs (no padding mask)
        x = torch.randn(self.batch_size, self.seq_len, self.feature_dim)
        
        # Forward pass without time_pad
        with torch.no_grad():
            predictions = model(x, None)
        
        # Check output shape
        self.assertEqual(predictions.shape, (self.batch_size,))
        
        # Check output is finite
        self.assertTrue(torch.isfinite(predictions).all())
    
    def test_different_architectures(self):
        """Test different model configurations."""
        
        configs = [
            # Small model
            {
                'in_dim': self.feature_dim,
                'd_model': 32,
                'nhead': 2,
                'enc_layers': 1,
                'lstm_hidden': 32,
                'lstm_layers': 1
            },
            # Medium model
            {
                'in_dim': self.feature_dim,
                'd_model': 128,
                'nhead': 4,
                'enc_layers': 2,
                'lstm_hidden': 64,
                'lstm_layers': 2
            }
        ]
        
        for config in configs:
            with self.subTest(config=config):
                model = TransLSTM(**config)
                model.eval()
                
                x = torch.randn(2, self.seq_len, self.feature_dim)
                
                with torch.no_grad():
                    predictions = model(x)
                
                self.assertEqual(predictions.shape, (2,))
                self.assertTrue(torch.isfinite(predictions).all())
    
    def test_gradient_flow(self):
        """Test that gradients flow properly."""
        
        model = TransLSTM(
            in_dim=self.feature_dim,
            d_model=32,
            nhead=2,
            enc_layers=1,
            lstm_hidden=32,
            lstm_layers=1,
            dropout=0.1
        )
        
        # Create inputs and targets
        x = torch.randn(2, self.seq_len, self.feature_dim)
        targets = torch.randn(2)
        
        # Forward pass
        predictions = model(x)
        
        # Compute loss
        loss = torch.nn.functional.mse_loss(predictions, targets)
        
        # Backward pass
        loss.backward()
        
        # Check that gradients exist and are finite
        has_gradients = False
        for param in model.parameters():
            if param.grad is not None:
                has_gradients = True
                self.assertTrue(torch.isfinite(param.grad).all())
        
        self.assertTrue(has_gradients)
    
    def test_batch_sizes(self):
        """Test different batch sizes."""
        
        model = TransLSTM(
            in_dim=self.feature_dim,
            d_model=32,
            nhead=2,
            enc_layers=1,
            lstm_hidden=32,
            lstm_layers=1
        )
        
        model.eval()
        
        batch_sizes = [1, 3, 8, 16]
        
        for bs in batch_sizes:
            with self.subTest(batch_size=bs):
                x = torch.randn(bs, self.seq_len, self.feature_dim)
                
                with torch.no_grad():
                    predictions = model(x)
                
                self.assertEqual(predictions.shape, (bs,))
                self.assertTrue(torch.isfinite(predictions).all())
    
    def test_sequence_lengths(self):
        """Test different sequence lengths."""
        
        model = TransLSTM(
            in_dim=self.feature_dim,
            d_model=32,
            nhead=2,
            enc_layers=1,
            lstm_hidden=32,
            lstm_layers=1
        )
        
        model.eval()
        
        seq_lengths = [10, 30, 90, 150]
        
        for seq_len in seq_lengths:
            with self.subTest(seq_len=seq_len):
                x = torch.randn(2, seq_len, self.feature_dim)
                
                with torch.no_grad():
                    predictions = model(x)
                
                self.assertEqual(predictions.shape, (2,))
                self.assertTrue(torch.isfinite(predictions).all())
    
    def test_device_compatibility(self):
        """Test CPU compatibility (GPU would need CUDA available)."""
        
        model = TransLSTM(
            in_dim=self.feature_dim,
            d_model=32,
            nhead=2,
            enc_layers=1,
            lstm_hidden=32,
            lstm_layers=1
        )
        
        # Test on CPU
        model = model.to('cpu')
        x = torch.randn(2, self.seq_len, self.feature_dim).to('cpu')
        
        model.eval()
        with torch.no_grad():
            predictions = model(x)
        
        self.assertEqual(predictions.device.type, 'cpu')
        self.assertEqual(predictions.shape, (2,))


if __name__ == "__main__":
    unittest.main()
