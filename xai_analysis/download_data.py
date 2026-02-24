"""
Step 1: Download Chest X-Ray Pneumonia Dataset from Kaggle

This script downloads the dataset using Kaggle API.
Make sure you have ~/.kaggle/kaggle.json configured.
"""

import os
import zipfile
from pathlib import Path

def download_dataset():
    """Download and extract the chest X-ray pneumonia dataset."""
    
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    
    print("📥 Downloading dataset from Kaggle...")
    print("Dataset: chest-xray-pneumonia by Paul Mooney")
    
    # Check if dataset already exists
    if (data_dir / "chest_xray").exists():
        print("✓ Dataset already exists in data/chest_xray/")
        print("  If you want to re-download, delete the data/chest_xray folder first.")
        return
    
    # Download using kaggle API
    os.system("kaggle datasets download -d paultimothymooney/chest-xray-pneumonia -p data/")
    
    # Extract the zip file
    zip_path = data_dir / "chest-xray-pneumonia.zip"
    if zip_path.exists():
        print("\n📦 Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        
        # Remove zip file to save space
        zip_path.unlink()
        print("✓ Dataset extracted successfully!")
    else:
        print("❌ Download failed. Please check your Kaggle API credentials.")
        print("   Setup: https://github.com/Kaggle/kaggle-api#api-credentials")
        return
    
    # Display dataset structure
    chest_xray_dir = data_dir / "chest_xray"
    if chest_xray_dir.exists():
        print(f"\n✓ Dataset ready at: {chest_xray_dir.absolute()}")
        print("\nDataset structure:")
        for split in ["train", "test", "val"]:
            split_dir = chest_xray_dir / split
            if split_dir.exists():
                normal_count = len(list((split_dir / "NORMAL").glob("*.jpeg")))
                pneumonia_count = len(list((split_dir / "PNEUMONIA").glob("*.jpeg")))
                print(f"  {split:5s}: Normal={normal_count:4d}, Pneumonia={pneumonia_count:4d}")

if __name__ == "__main__":
    download_dataset()
