#!/usr/bin/env python3
"""
Calculate expected number of sequences with rolling window strategy.
"""

def calculate_sequences():
    """Calculate sequences with different stride values."""
    
    # Our dataset parameters
    total_rows = 8170  # from our market_data_with_indicators.csv
    window_size = 90
    
    print("ROLLING WINDOW SEQUENCE CALCULATION")
    print("=" * 40)
    print(f"Dataset rows: {total_rows:,}")
    print(f"Window size: {window_size}")
    print()
    
    print("Rolling window formula:")
    print("  sequences = (total_rows - window_size) // stride + 1")
    print()
    
    # Calculate for different strides
    print("Expected sequences by stride:")
    print("-" * 30)
    
    stride_options = [1, 5, 10, 20, 30]
    
    for stride in stride_options:
        sequences = (total_rows - window_size) // stride + 1
        
        # Calculate storage estimates (based on our test: ~2.6MB per sequence)
        storage_gb = sequences * 2.6 / 1024  # MB to GB
        
        # Calculate processing time (based on our test: ~7 sequences/second)
        time_minutes = sequences / 7 / 60
        
        print(f"Stride {stride:2d}: {sequences:5,} sequences")
        print(f"         Storage: ~{storage_gb:.1f} GB")
        print(f"         Time: ~{time_minutes:.0f} minutes")
        print()
    
    # Verify against your 8000 estimate
    print("COMPARISON WITH YOUR ESTIMATE:")
    print("-" * 30)
    target_sequences = 8000
    
    # Find what stride would give ~8000 sequences
    required_stride = (total_rows - window_size) / (target_sequences - 1)
    
    print(f"Your estimate: {target_sequences:,} sequences")
    print(f"This would require stride ≈ {required_stride:.1f}")
    print()
    
    # Check stride=1 (maximum sequences)
    max_sequences = (total_rows - window_size) + 1
    print(f"Maximum possible (stride=1): {max_sequences:,} sequences")
    print(f"Our current (stride=5): {(total_rows - window_size) // 5 + 1:,} sequences")
    
    return True

if __name__ == "__main__":
    calculate_sequences() 