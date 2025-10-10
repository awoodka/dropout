#!/usr/bin/env python3
"""
Optimized normalization and splitting script with automatic disk cleanup.
Deletes original files after successful normalization to prevent disk space issues.
"""

import numpy as np
import pickle
import argparse
from pathlib import Path
from tqdm import tqdm
import logging
import json
import shutil
import time
import gc
import psutil
import os

# Setup logging
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('normalize_processing.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("normalize_with_cleanup")

# Memory management constants
MAX_MEMORY_USAGE_PERCENT = 80
MEMORY_CHECK_INTERVAL = 100
GC_INTERVAL = 500

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Normalize sequences with automatic disk cleanup")
    parser.add_argument("--input-dir", type=str, required=True, help="Input sequences directory")
    parser.add_argument("--output-dir", type=str, required=True, help="Output directory for processed sequences")
    parser.add_argument("--train-ratio", type=float, default=0.7, help="Training set ratio (default: 0.7)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation set ratio (default: 0.15)")
    parser.add_argument("--test-ratio", type=float, default=0.15, help="Test set ratio (default: 0.15)")
    parser.add_argument("--batch-size", type=int, default=50, help="Batch size for processing")
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint")
    parser.add_argument("--memory-limit-gb", type=float, default=6.0, help="Memory limit in GB")
    parser.add_argument("--keep-originals", action="store_true", default=True, help="Keep original files (uses more disk space)")
    return parser.parse_args()

def get_memory_usage():
    """Get current memory usage information."""
    process = psutil.Process(os.getpid())
    memory_info = process.memory_info()
    memory_percent = process.memory_percent()
    
    return {
        'memory_mb': memory_info.rss / (1024 * 1024),
        'memory_percent': memory_percent,
        'available_mb': psutil.virtual_memory().available / (1024 * 1024)
    }

def check_memory_usage(max_memory_gb=6.0):
    """Check if memory usage is within limits."""
    memory_info = get_memory_usage()
    memory_gb = memory_info['memory_mb'] / 1024
    
    if memory_gb > max_memory_gb:
        logger.warning(f"Memory usage ({memory_gb:.2f}GB) exceeds limit ({max_memory_gb}GB)")
        return False
    
    if memory_info['memory_percent'] > MAX_MEMORY_USAGE_PERCENT:
        logger.warning(f"Memory usage ({memory_info['memory_percent']:.1f}%) exceeds threshold ({MAX_MEMORY_USAGE_PERCENT}%)")
        return False
    
    return True

def get_disk_usage_gb(path):
    """Get disk usage in GB for a path."""
    try:
        total, used, free = shutil.disk_usage(path)
        return {
            'total_gb': total / (1024**3),
            'used_gb': used / (1024**3), 
            'free_gb': free / (1024**3),
            'used_percent': (used / total) * 100
        }
    except Exception as e:
        logger.error(f"Error getting disk usage: {e}")
        return {'total_gb': 0, 'used_gb': 0, 'free_gb': 0, 'used_percent': 100}

def normalize_sequence_individually(sequence: np.ndarray, mask: np.ndarray, placeholder_value: float = -999.0) -> np.ndarray:
    """
    Normalize each sequence using its OWN statistics with proper missing data handling.
    
    Args:
        sequence: Input sequence data (timesteps, features)
        mask: Mask indicating valid data (1.0 = present, 0.0 = missing)
        placeholder_value: Value used for missing data (default: -999.0)
    
    Returns:
        Normalized sequence with missing data preserved as placeholder_value
    """
    try:
        normalized_sequence = np.full_like(sequence, placeholder_value, dtype=np.float32)
        
        for col in range(sequence.shape[1]):
            col_data = sequence[:, col]
            col_mask = mask[:, col]
            real_mask = col_mask == 1.0
            
            # Only normalize if we have at least 2 real values
            if np.sum(real_mask) > 1:
                real_values = col_data[real_mask]
                mean = np.mean(real_values)
                std = np.std(real_values)
                
                # Only normalize if std is not too small (avoid division by zero)
                if std > 1e-8:
                    # Normalize only the real values, keep missing as placeholder
                    normalized_sequence[real_mask, col] = (real_values - mean) / std
                else:
                    # If std is too small, center around zero
                    normalized_sequence[real_mask, col] = real_values - mean
            elif np.sum(real_mask) == 1:
                # Single value: center it
                normalized_sequence[real_mask, col] = 0.0
            # If no real values, keep as placeholder_value (already set)
        
        return normalized_sequence
        
    except Exception as e:
        logger.error(f"Error in normalization: {e}")
        return sequence.astype(np.float32)

def process_single_sequence(seq_file_path, output_file_path, delete_original=True):
    """Process a single sequence file with error handling and optional deletion."""
    try:
        # Load data
        data = np.load(seq_file_path)
        sequence = data['data']
        mask = data['mask']
        target = float(data['target'])
        
        # Normalize with proper missing data handling
        normalized_sequence = normalize_sequence_individually(sequence, mask, placeholder_value=-999.0)
        
        # Save with compression
        np.savez_compressed(
            output_file_path,
            data=normalized_sequence,
            mask=mask.astype(np.float32),
            target=np.float32(target),
            start_date=data['start_date'],
            end_date=data['end_date'],
            original_seq_id=data.get('original_seq_id', seq_file_path.stem)
        )
        
        # Verify and delete original
        if output_file_path.exists() and output_file_path.stat().st_size > 0:
            if delete_original:
                try:
                    seq_file_path.unlink()
                    logger.debug(f"Deleted original: {seq_file_path.name}")
                except Exception as delete_error:
                    logger.warning(f"Could not delete {seq_file_path}: {delete_error}")
        else:
            logger.error(f"Failed to verify output: {output_file_path}")
            return {'success': False, 'error': 'Output verification failed'}
        
        return {
            'target': float(target),
            'start_date': str(data['start_date']),
            'end_date': str(data['end_date']),
            'success': True,
            'original_deleted': delete_original
        }
        
    except Exception as e:
        logger.error(f"Error processing {seq_file_path}: {e}")
        return {'success': False, 'error': str(e)}
    finally:
        # Cleanup
        for var in ['data', 'sequence', 'mask', 'normalized_sequence']:
            if var in locals():
                del locals()[var]
        gc.collect()

def save_checkpoint(checkpoint_path, split_name, processed_count, metadata_list):
    """Save checkpoint data."""
    try:
        checkpoint_data = {
            'split_name': split_name,
            'processed_count': processed_count,
            'metadata_list': metadata_list,
            'timestamp': time.time()
        }
        
        temp_path = checkpoint_path.with_suffix('.tmp')
        with open(temp_path, 'wb') as f:
            pickle.dump(checkpoint_data, f)
        temp_path.replace(checkpoint_path)
        
        logger.info(f"Checkpoint: {split_name} - {processed_count} sequences")
        
    except Exception as e:
        logger.error(f"Error saving checkpoint: {e}")

def load_checkpoint(checkpoint_path):
    """Load checkpoint data."""
    try:
        if checkpoint_path.exists():
            with open(checkpoint_path, 'rb') as f:
                return pickle.load(f)
    except Exception as e:
        logger.error(f"Error loading checkpoint: {e}")
    return None

def create_chronological_splits(total_sequences: int, train_ratio: float, val_ratio: float, test_ratio: float, 
                                embargo_days: int = 91):
    """
    Create chronological splits with temporal embargo to prevent data leakage.
    
    Args:
        total_sequences: Total number of sequences
        train_ratio: Training set ratio
        val_ratio: Validation set ratio  
        test_ratio: Test set ratio
        embargo_days: Days of embargo between splits (default: 91 = 90-day window + 1 buffer)
    
    Returns:
        Dictionary with train/val/test sequence indices
    """
    
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Ratios must sum to 1.0")
    
    # Calculate embargo in sequence units (assuming stride=5, embargo_days/5 sequences)
    embargo_sequences = max(1, embargo_days // 5)  # Ensure at least 1 sequence embargo
    
    # Calculate available sequences after embargo periods
    total_embargo_sequences = 2 * embargo_sequences  # One embargo between train-val, one between val-test
    available_sequences = total_sequences - total_embargo_sequences
    
    if available_sequences <= 0:
        raise ValueError(f"Not enough sequences for splits with embargo. "
                        f"Total: {total_sequences}, Required embargo: {total_embargo_sequences}")
    
    # Calculate split sizes based on available sequences
    train_size = int(available_sequences * train_ratio)
    val_size = int(available_sequences * val_ratio)
    test_size = available_sequences - train_size - val_size
    
    # Create splits with embargo periods
    splits = {
        'train': list(range(0, train_size)),
        'val': list(range(train_size + embargo_sequences, train_size + embargo_sequences + val_size)),
        'test': list(range(train_size + embargo_sequences + val_size + embargo_sequences, 
                          train_size + embargo_sequences + val_size + embargo_sequences + test_size))
    }
    
    # Verify no overlap and embargo periods
    train_end = max(splits['train'])
    val_start = min(splits['val'])
    val_end = max(splits['val'])
    test_start = min(splits['test'])
    
    embargo_train_val = val_start - train_end - 1
    embargo_val_test = test_start - val_end - 1
    
    logger.info(f"Chronological splits with {embargo_days}-day embargo:")
    logger.info(f"  Train: {len(splits['train']):,} sequences ({len(splits['train'])/total_sequences:.1%}) - indices 0 to {train_end}")
    logger.info(f"  Embargo: {embargo_sequences} sequences ({embargo_train_val} gap) between train and val")
    logger.info(f"  Val: {len(splits['val']):,} sequences ({len(splits['val'])/total_sequences:.1%}) - indices {val_start} to {val_end}")
    logger.info(f"  Embargo: {embargo_sequences} sequences ({embargo_val_test} gap) between val and test")
    logger.info(f"  Test: {len(splits['test']):,} sequences ({len(splits['test'])/total_sequences:.1%}) - indices {test_start} to {max(splits['test'])}")
    
    return splits

def process_split(split_name, indices, input_files, split_dir, original_metadata, 
                  batch_size, resume=False, memory_limit_gb=6.0, delete_originals=True):
    """Process a split with disk cleanup."""
    
    checkpoint_path = split_dir.parent / f"checkpoint_{split_name}.pkl"
    
    # Check for checkpoint
    processed_count = 0
    all_metadata = []
    
    if resume:
        checkpoint = load_checkpoint(checkpoint_path)
        if checkpoint and checkpoint['split_name'] == split_name:
            processed_count = checkpoint['processed_count']
            all_metadata = checkpoint['metadata_list']
            logger.info(f"Resuming {split_name}: {processed_count}/{len(indices)} done")
    
    # Create directory
    split_dir.mkdir(parents=True, exist_ok=True)
    
    # Process remaining sequences
    remaining_indices = indices[processed_count:]
    logger.info(f"Processing {split_name}: {len(remaining_indices)} remaining sequences")
    
    failed_count = 0
    deleted_count = 0
    
    for i, seq_idx in enumerate(tqdm(remaining_indices, desc=f"Processing {split_name}")):
        try:
            # Memory and disk checks
            if i % MEMORY_CHECK_INTERVAL == 0:
                if not check_memory_usage(memory_limit_gb):
                    logger.warning("High memory usage, forcing GC")
                    gc.collect()
                
                disk_info = get_disk_usage_gb(split_dir)
                if disk_info['free_gb'] < 0.5:
                    logger.error(f"Low disk space: {disk_info['free_gb']:.1f}GB free. Stopping.")
                    break
            
            # Periodic GC
            if i % GC_INTERVAL == 0 and i > 0:
                gc.collect()
                memory_info = get_memory_usage()
                logger.info(f"Memory: {memory_info['memory_mb']:.1f}MB ({memory_info['memory_percent']:.1f}%)")
            
            # Process sequence
            input_file = input_files[seq_idx]
            output_seq_idx = processed_count + i
            output_file = split_dir / f"seq_{output_seq_idx:06d}.npz"
            
            result = process_single_sequence(input_file, output_file, delete_original=delete_originals)
            
            if result['success']:
                metadata_entry = {
                    'seq_id': output_seq_idx,
                    'original_seq_id': seq_idx,
                    'target': result['target'],
                    'start_date': result['start_date'],
                    'end_date': result['end_date']
                }
                all_metadata.append(metadata_entry)
                processed_count += 1
                
                if result.get('original_deleted', False):
                    deleted_count += 1
                
                # Checkpoint every batch
                if len(all_metadata) % batch_size == 0:
                    save_checkpoint(checkpoint_path, split_name, processed_count, all_metadata)
                    if delete_originals:
                        logger.info(f"Freed space by deleting {deleted_count} original files")
                    
            else:
                failed_count += 1
                logger.warning(f"Failed sequence {seq_idx}: {result.get('error', 'Unknown')}")
                
                if failed_count > 100:
                    logger.error("Too many failures. Stopping.")
                    break
            
        except Exception as e:
            logger.error(f"Error processing sequence {seq_idx}: {e}")
            failed_count += 1
            continue
    
    # Final save
    save_checkpoint(checkpoint_path, split_name, processed_count, all_metadata)
    
    split_metadata = {
        'total_sequences': len(all_metadata),
        'normalization_method': 'z_score_per_sequence',
        'original_metadata': original_metadata,
        'sequences': all_metadata,
        'failed_sequences': failed_count,
        'originals_deleted': deleted_count
    }
    
    with open(split_dir / 'metadata.pkl', 'wb') as f:
        pickle.dump(split_metadata, f)
    
    # Cleanup checkpoint
    if checkpoint_path.exists():
        checkpoint_path.unlink()
    
    logger.info(f"Completed {split_name}: {len(all_metadata)} processed, {failed_count} failed, {deleted_count} originals deleted")
    
    return len(all_metadata)

def main():
    """Main function with disk cleanup."""
    args = parse_args()
    
    try:
        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        
        # System checks
        memory_info = get_memory_usage()
        disk_info = get_disk_usage_gb(output_dir.parent)
        
        logger.info(f"System status:")
        logger.info(f"  Memory: {memory_info['memory_mb']:.1f}MB ({memory_info['memory_percent']:.1f}%)")
        logger.info(f"  Disk: {disk_info['free_gb']:.1f}GB free")
        logger.info(f"  Delete originals: {not args.keep_originals}")
        
        if disk_info['free_gb'] < 2.0:
            logger.warning("Low disk space - cleanup mode essential!")
        
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load metadata
        with open(input_dir / 'metadata.pkl', 'rb') as f:
            original_metadata = pickle.load(f)
        
        total_sequences = original_metadata['total_sequences']
        logger.info(f"Total sequences: {total_sequences:,}")
        
        # Get input files
        input_files = list(input_dir.glob('seq_*.npz'))
        input_files.sort()
        
        if len(input_files) != total_sequences:
            logger.warning(f"File count mismatch: expected {total_sequences}, found {len(input_files)}")
            total_sequences = len(input_files)
        
        # Create splits with 91-day embargo
        splits = create_chronological_splits(total_sequences, args.train_ratio, 
                                           args.val_ratio, args.test_ratio, embargo_days=91)
        
        # Process each split
        results = {}
        for split_name, indices in splits.items():
            split_dir = output_dir / split_name
            
            logger.info(f"\n{'='*50}")
            logger.info(f"Starting {split_name.upper()} split")
            logger.info(f"{'='*50}")
            
            gc.collect()
            
            processed_count = process_split(
                split_name, indices, input_files, split_dir, original_metadata,
                args.batch_size, args.resume, args.memory_limit_gb, 
                delete_originals=False  # Always keep originals now
            )
            
            results[split_name] = processed_count
            
            # Status after split
            memory_info = get_memory_usage()
            disk_info = get_disk_usage_gb(output_dir)
            logger.info(f"After {split_name}:")
            logger.info(f"  Memory: {memory_info['memory_mb']:.1f}MB")
            logger.info(f"  Disk: {disk_info['free_gb']:.1f}GB free")
        
        # Save processing metadata
        processing_metadata = {
            'input_dir': str(input_dir),
            'total_sequences': total_sequences,
            'normalization_method': 'z_score_per_sequence',
            'splits': results,
            'chronological_order_preserved': True,
            'originals_deleted': not args.keep_originals,
            'processing_config': {
                'batch_size': args.batch_size,
                'memory_limit_gb': args.memory_limit_gb,
                'disk_cleanup_enabled': not args.keep_originals
            }
        }
        
        with open(output_dir / 'processing_metadata.json', 'w') as f:
            json.dump(processing_metadata, f, indent=2)
        
        # Copy features
        if (input_dir / 'features.csv').exists():
            shutil.copy2(input_dir / 'features.csv', output_dir / 'features.csv')
        
        gc.collect()
        
        logger.info("\n" + "="*50)
        logger.info("✅ PROCESSING COMPLETE!")
        logger.info("="*50)
        logger.info(f"📊 Processed: {sum(results.values()):,} sequences")
        logger.info(f"📁 Output: {output_dir}")
        logger.info(f"🗑️ Disk cleanup: {'enabled' if not args.keep_originals else 'disabled'}")
        logger.info(f"🚀 Ready for training!")
        
        return True
        
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        import traceback
        logger.error(f"Traceback: {traceback.format_exc()}")
        return False

if __name__ == "__main__":
    exit(0 if main() else 1)
