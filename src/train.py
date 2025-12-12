import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
import datetime
import matplotlib.pyplot as plt
import random

# from ImageUtils import ImageUtils as iu
from input_prep import prepare_multichannel_input

import config as cfg


# --- НАЛАШТУВАННЯ ---
DATA_ROOT_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData"
BATCH_SIZE = 4
EPOCHS = 5
LR = 0.0001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# MARK: PCBDataset
class PCBDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir

        ext = cfg.DATASET_IMAGE_EXTENSION
        test_paths = sorted(glob.glob(os.path.join(root_dir, "**", f"*_test.{ext}"), recursive=True))
        temp_paths = sorted(glob.glob(os.path.join(root_dir, "**", f"*_temp.{ext}"), recursive=True))
        # ЗМІНА: Шукаємо .png маски (якщо ви перегенерували їх як png)
        mask_paths = sorted(glob.glob(os.path.join(root_dir, "**", "*_mask.png"), recursive=True))
        
        # Підтримку jpg прибрано для уникнення артефактів компресії на класах

        def get_base(path, suffix):
            return os.path.basename(path).replace(suffix, "")

        test_dict = {get_base(p, f"_test.{ext}"): p for p in test_paths}
        temp_dict = {get_base(p, f"_temp.{ext}"): p for p in temp_paths}
        # Врахуйте зміну розширення тут
        mask_suffix = "_mask.png"
        mask_dict = {get_base(p, mask_suffix): p for p in mask_paths}

        # Залишаємо лише ті, що є у всіх трьох
        common_keys = set(test_dict) & set(temp_dict) & set(mask_dict)
        if len(common_keys) < len(test_dict):
            print(f"Only {len(common_keys)} out of {len(test_dict)} test samples will be used (all three files present).")

        self.samples = []
        for k in sorted(common_keys):
            self.samples.append((
                test_dict[k],
                temp_dict[k],
                mask_dict[k]
            ))

        if len(self.samples) == 0:
            print(f"ERROR: No valid samples found in {root_dir}. Check the path!")


    # MARK: __len__
    def __len__(self):
        # return len(self.test_paths)
        return len(self.samples)


    # MARK: __getitem__
    def __getitem__(self, idx):
        test_path, temp_path, mask_path = self.samples[idx]
        test_img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
        ref_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
        # Маску читаємо без змін (0-6)
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        combined_np = prepare_multichannel_input(test_img, ref_img, size=cfg.IMAGE_SIZE)
        image_tensor = torch.from_numpy(combined_np).float().permute(2, 0, 1)

        # ЗМІНА: Resize маски методом NEAREST, щоб зберегти цілі числа класів
        mask_img = cv2.resize(mask_img, cfg.IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
        
        # ЗМІНА: Тензор маски має бути типу Long (int64) для класифікації
        # Shape: (H, W) - без каналу, значення пікселів 0..6
        mask_tensor = torch.from_numpy(mask_img).long()

        return image_tensor, mask_tensor



# MARK: train()
def train():
    print(f"Using device: {DEVICE}")
    
    # Ініціалізація даних
    dataset = PCBDataset(root_dir=DATA_ROOT_DIR)
    print(f"Dataset size: {len(dataset)} images")
    
    if len(dataset) == 0:
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Ініціалізація моделі
    # in_channels=6
    # ЗМІНА: classes=7 (0 - фон + 6 типів дефектів)
    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None, 
        in_channels=6,        
        classes=7,            
        activation=None       
    )
    model.to(DEVICE)

    # Функція втрат і оптимізатор
    # ЗМІНА: mode='multiclass'
    loss_fn = smp.losses.DiceLoss(mode='multiclass', from_logits=True)
    # Або можна спробувати CrossEntropyLoss, якщо Dice погано вчитиметься
    # loss_fn = torch.nn.CrossEntropyLoss() 
    
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Цикл навчання
    print("Starting training...")
    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        
        for i, (images, masks) in enumerate(dataloader):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            # Forward
            outputs = model(images)
            loss = loss_fn(outputs, masks)

            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
        
        avg_loss = epoch_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}")

    # Збереження з унікальним іменем та кількістю епох
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    model_path = f"poc_model_weights_{EPOCHS}ep_{timestamp}.pth"
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")


def show_random_samples(dataset, num_samples=5):
    indices = random.sample(range(len(dataset)), min(num_samples, len(dataset)))
    fig, axs = plt.subplots(len(indices), 3, figsize=(10, 3 * len(indices)))
    if len(indices) == 1:
        axs = [axs]
    for row, idx in enumerate(indices):
        image_tensor, mask_tensor = dataset[idx]
        # image_tensor: (6, H, W)
        # mask_tensor: (1, H, W)
        # Відображаємо test (0), ref (1), mask
        test_img = image_tensor[0].cpu().numpy()
        ref_img = image_tensor[1].cpu().numpy()
        mask_img = mask_tensor[0].cpu().numpy()
        axs[row][0].imshow(test_img, cmap='gray')
        axs[row][0].set_title(f"Test [{idx}] (idx={idx})")
        axs[row][1].imshow(ref_img, cmap='gray')
        axs[row][1].set_title(f"Reference (idx={idx})")
        axs[row][2].imshow(mask_img, cmap='gray')
        axs[row][2].set_title(f"Mask (idx={idx})")
        for ax in axs[row]:
            ax.axis('off')
    plt.tight_layout()
    plt.show()


# MARK: MAIN
if __name__ == "__main__":

    # dataset = PCBDataset(root_dir=DATA_ROOT_DIR)
    # show_random_samples(dataset, num_samples=4)

    train()