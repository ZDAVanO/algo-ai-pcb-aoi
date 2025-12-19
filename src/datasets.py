import os
import glob
import cv2
import torch
from torch.utils.data import Dataset
import config as cfg
from image_processing.input_builder import prepare_multichannel_input


# MARK: DeepPCBDataset
class DeepPCBDataset(Dataset):
    def __init__(self, root_dir=None, samples=None, transform=None, stage='train'):

        self.transform = transform
        self.stage = stage
        self.samples = []

        if samples is not None:
            self.samples = samples
        elif root_dir is not None:
            self.root_dir = root_dir
            self._scan_directory(root_dir)
        

    def _scan_directory(self, root_dir):
        ext = cfg.DATASET_IMAGE_EXTENSION
        
        # 1. Шукаємо всі файли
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

        # 2. Знаходимо спільні ключі (Test + Template обов'язкові)
        common_keys = set(test_dict.keys()) & set(temp_dict.keys())

        # Якщо це тренування, нам обов'язково треба маски
        if self.stage == 'train':
            common_keys = common_keys & set(mask_dict.keys())
        
        self.samples = []
        for k in sorted(common_keys):
            sample = {
                'id': k,
                'test_path': test_dict[k],
                'temp_path': temp_dict[k],
                'mask_path': mask_dict.get(k, None), # Може бути None для inference
                'annotation_path': ann_dict.get(k, None)
            }
            self.samples.append(sample)

        if len(self.samples) == 0: 
            print(f"WARNING: No valid samples found in {root_dir} for stage {self.stage}.")


    def __len__(self): 
        return len(self.samples)


    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        test_img = cv2.imread(sample['test_path'], cv2.IMREAD_GRAYSCALE)
        ref_img = cv2.imread(sample['temp_path'], cv2.IMREAD_GRAYSCALE)
        
        # Підготовка входу
        combined_np = prepare_multichannel_input(test_img, 
                                                 ref_img, 
                                                 size=cfg.IMAGE_SIZE)
        
        mask_img = None
        if sample['mask_path'] and os.path.exists(sample['mask_path']):
            mask_img = cv2.imread(sample['mask_path'], cv2.IMREAD_GRAYSCALE)
            mask_img = cv2.resize(mask_img, cfg.IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
        else:
            # Якщо маски немає, створюємо пусту (для сумісності коду)
            mask_img = torch.zeros(cfg.IMAGE_SIZE, dtype=torch.long).numpy()

        # Аугментація
        if self.transform:
            augmented = self.transform(image=combined_np, mask=mask_img)
            combined_np = augmented['image']
            mask_img = augmented['mask']

        image_tensor = torch.from_numpy(combined_np).float().permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_img).long()

        return image_tensor, mask_tensor
    















