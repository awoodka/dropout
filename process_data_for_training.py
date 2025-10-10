#!/usr/bin/env python3

import os
import subprocess
import sys
from pathlib import Path

def run_command(cmd, description):
    """Run a command and handle errors."""
    print(f"\n🔄 {description}")
    print(f"Running: {' '.join(cmd)}")
    
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed:")
        print(f"Error: {e}")
        if e.stdout:
            print(f"Stdout: {e.stdout}")
        if e.stderr:
            print(f"Stderr: {e.stderr}")
        return False

def main():
    """Run the complete data processing pipeline."""
    
    print("🚀 Starting complete data processing pipeline...")
    
    # Get base directory
    BASE_DIR = Path(__file__).parent
    os.chdir(BASE_DIR)
    
    # Activate virtual environment
    venv_python = BASE_DIR / "venv" / "bin" / "python"
    if not venv_python.exists():
        print("❌ Virtual environment not found. Please create it first.")
        return False
    
    # Step 1: Normalize and split sequences
    cmd = [
        str(venv_python),
        "src/data_collection/data_processing/normalize_and_split_with_cleanup.py",
        "--input-dir", "data/sequences_full",
        "--output-dir", "data/normalized_sequences_70_15_15",
        "--train-ratio", "0.7",
        "--val-ratio", "0.15", 
        "--test-ratio", "0.15",
        "--keep-originals"
    ]
    
    if not run_command(cmd, "Normalizing sequences and creating train/val/test splits"):
        return False
    
    # Step 2: Test the training pipeline
    cmd = [str(venv_python), "test_training_pipeline.py"]
    
    if not run_command(cmd, "Testing training pipeline"):
        print("⚠️  Pipeline test failed, but continuing...")
    
    print("\n🎉 Data processing pipeline completed!")
    print("📁 Generated files:")
    
    # List generated files
    output_dir = BASE_DIR / "data" / "normalized_sequences_70_15_15"
    if output_dir.exists():
        for split in ["train", "val", "test"]:
            split_dir = output_dir / split
            if split_dir.exists():
                npz_files = list(split_dir.glob("*.npz"))
                print(f"   {split}: {len(npz_files)} sequences")
    
    print("\n🚀 Ready for training!")
    print("Run: python train_optimized_model.py")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
