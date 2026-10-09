import os
import glob
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import config as cfg
from image_processing.input_builder import prepare_multichannel_input


# MARK: DeepPCBDataset
class DeepPCBDataset(Dataset):
    def __init__(self, root_dir=None, samples=None, transform=None, stage='train',
                 experiment_name: str = None, channel_names: list[str] = None):
        self.transform = transform
        self.stage = stage
        self.samples = []
        self.experiment_name = experiment_name or cfg.ACTIVE_EXPERIMENT
        self.channel_names = channel_names or cfg.ACTIVE_CHANNELS

        if samples is not None:
            self.samples = samples
        elif root_dir is not None:
            self.root_dir = root_dir
            self._scan_directory(root_dir)
        

    def _scan_directory(self, root_dir):
        ext = cfg.DATASET_IMAGE_EXTENSION
        
        # 1. Search for all files
        test_paths = sorted(glob.glob(os.path.join(root_dir, "**", f"*_test.{ext}"), recursive=True))
        temp_paths = sorted(glob.glob(os.path.join(root_dir, "**", f"*_temp.{ext}"), recursive=True))
        mask_paths = sorted(glob.glob(os.path.join(root_dir, "**", "*_mask.png"), recursive=True))
        ann_paths = sorted(glob.glob(os.path.join(root_dir, "**", "*.txt"), recursive=True))

        def get_base(path, suffix): 
            return os.path.basename(path).replace(suffix, "")
        
        test_dict = {get_base(p, f"_test.{ext}"): p for p in test_paths}
        temp_dict = {get_base(p, f"_temp.{ext}"): p for p in temp_paths}
        mask_dict = {get_base(p, "_mask.png"): p for p in mask_paths}
        ann_dict = {get_base(p, ".txt"): p for p in ann_paths}

        # 2. Find common keys (Test + Template are required)
        common_keys = set(test_dict.keys()) & set(temp_dict.keys())

        # If training stage, ground-truth masks are required
        if self.stage == 'train':
            common_keys = common_keys & set(mask_dict.keys())
        
        self.samples = []
        for k in sorted(common_keys):
            sample = {
                'id': k,
                'test_path': test_dict[k],
                'temp_path': temp_dict[k],
                'mask_path': mask_dict.get(k, None), # Can be None for inference
                'annotation_path': ann_dict.get(k, None)
            }
            self.samples.append(sample)

        if len(self.samples) == 0: 
            print(f"WARNING: No valid samples found in {root_dir} for stage {self.stage}.")


    def __len__(self): 
        return len(self.samples)


    def __getitem__(self, idx):
        sample = self.samples[idx]
        sample_id = sample['id']
        
        # Unique cache path based on sample ID, size, active experiment preset and version
        cache_filename = f"{sample_id}_{cfg.IMAGE_SIZE[0]}x{cfg.IMAGE_SIZE[1]}_{self.experiment_name}_v{cfg.CACHE_VERSION}.npy"
        cache_path = os.path.join(cfg.CACHE_DIR, cache_filename)

        combined_np = None

        # Try to load from cache
        if cfg.USE_CACHE and os.path.exists(cache_path):
            try:
                # Load as uint8 and convert back to float32 [0..1]
                data_uint8 = np.load(cache_path)
                combined_np = data_uint8.astype(np.float32) / 255.0
            except Exception as e:
                print(f"Error loading cache for {sample_id}: {e}")
                combined_np = None

        if combined_np is None:
            # Not in cache or error loading - compute on the fly
            test_img = cv2.imread(sample['test_path'], cv2.IMREAD_GRAYSCALE)
            ref_img = cv2.imread(sample['temp_path'], cv2.IMREAD_GRAYSCALE)
            
            # Prepare multichannel input according to active experiment preset
            combined_np = prepare_multichannel_input(
                test_img, 
                ref_img, 
                size=cfg.IMAGE_SIZE,
                channel_names=self.channel_names,
            )
            
            # Save to cache if enabled
            if cfg.USE_CACHE:
                os.makedirs(cfg.CACHE_DIR, exist_ok=True)
                try:
                    # Convert to uint8 [0..255] to save 4x disk space
                    data_to_save = (combined_np * 255).astype(np.uint8)
                    np.save(cache_path, data_to_save)
                except Exception as e:
                    print(f"Error saving cache for {sample_id}: {e}")

        # --- VALIDATION: Check if channel count matches config ---
        actual_channels = combined_np.shape[-1]
        if actual_channels != cfg.IN_CHANNELS:
            raise ValueError(
                f"\n[!] CHANNEL MISMATCH ERROR:\n"
                f"Input produced {actual_channels} channels, but active experiment '{cfg.ACTIVE_EXPERIMENT}' "
                f"expects {cfg.IN_CHANNELS} channels: {cfg.ACTIVE_CHANNELS}.\n"
            )

        mask_img = None
        if sample['mask_path'] and os.path.exists(sample['mask_path']):
            mask_img = cv2.imread(sample['mask_path'], cv2.IMREAD_GRAYSCALE)
            mask_img = cv2.resize(mask_img, cfg.IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
        else:
            # If mask is missing, create empty zeros mask (for code compatibility)
            mask_img = torch.zeros(cfg.IMAGE_SIZE, dtype=torch.long).numpy()

        # Augmentation (always apply on loaded data)
        if self.transform:
            augmented = self.transform(image=combined_np, mask=mask_img)
            combined_np = augmented['image']
            mask_img = augmented['mask']

        image_tensor = torch.from_numpy(combined_np).float().permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_img).long()

        return image_tensor, mask_tensor
    















