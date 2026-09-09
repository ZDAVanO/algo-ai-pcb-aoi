import os
import cv2
import numpy as np
import config as cfg
from datasets import DeepPCBDataset
from tqdm import tqdm

def main():
    print(f"Starting precomputation for dataset in {cfg.DeepPCB_DIR}")
    print(f"Target cache directory: {cfg.CACHE_DIR}")
    print(f"Image size: {cfg.IMAGE_SIZE}")

    # Create dataset
    dataset = DeepPCBDataset(root_dir=cfg.DeepPCB_DIR)
    
    # We don't need transforms for precomputation
    dataset.transform = None

    if len(dataset) == 0:
        print("No samples found. Check DeepPCB_DIR in config.py")
        return

    os.makedirs(cfg.CACHE_DIR, exist_ok=True)

    # Process all samples
    # DeepPCBDataset.__getitem__ already handles saving to cache if USE_CACHE is True
    # So we just need to iterate through it.
    
    count_saved = 0
    count_skipped = 0

    for i in tqdm(range(len(dataset))):
        sample = dataset.samples[i]
        sample_id = sample['id']
        cache_filename = f"{sample_id}_{cfg.IMAGE_SIZE[0]}x{cfg.IMAGE_SIZE[1]}_{cfg.ACTIVE_EXPERIMENT}_v{cfg.CACHE_VERSION}.npy"
        cache_path = os.path.join(cfg.CACHE_DIR, cache_filename)

        if os.path.exists(cache_path):
            count_skipped += 1
            continue
        
        # This will trigger calculation and saving
        _ = dataset[i]
        count_saved += 1

    print(f"\nDone!")
    print(f"Saved: {count_saved}")
    print(f"Skipped (already exists): {count_skipped}")

if __name__ == "__main__":
    main()
