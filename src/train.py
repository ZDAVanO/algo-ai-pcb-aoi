import os
import glob
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp

from ImageUtils import ImageUtils as iu

# --- НАЛАШТУВАННЯ ---
DATA_ROOT_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData"
BATCH_SIZE = 4
EPOCHS = 5
LR = 0.0001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- 2. КЛАС DATASET ---
class PCBDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        
        # УВАГА: Тут треба правильно знайти ваші файли.
        # Підлаштуйте ці патерни під реальну структуру папок DeepPCB.
        # Часто там структура типу: group00001/00001_test.jpg
        self.test_paths = sorted(glob.glob(os.path.join(root_dir, "**", "*_test.jpg"), recursive=True))
        self.temp_paths = sorted(glob.glob(os.path.join(root_dir, "**", "*_temp.jpg"), recursive=True))
        # Маска дефектів (Ground Truth)
        self.mask_paths = sorted(glob.glob(os.path.join(root_dir, "**", "*_mask.jpg"), recursive=True)) # або _defect.jpg
        
        # Перевірка, чи знайшли файли
        if len(self.test_paths) == 0:
            print(f"ПОМИЛКА: Не знайдено файлів у {root_dir}. Перевірте шлях!")
        if len(self.test_paths) != len(self.temp_paths) or len(self.test_paths) != len(self.mask_paths):
            print("ПОМИЛКА: Кількість test, temp та mask файлів не співпадає!")

    def __len__(self):
        return len(self.test_paths)

    def __getitem__(self, idx):
        # Читаємо картинки (в градаціях сірого)
        test_img = cv2.imread(self.test_paths[idx], cv2.IMREAD_GRAYSCALE)
        ref_img = cv2.imread(self.temp_paths[idx], cv2.IMREAD_GRAYSCALE)
        mask_img = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)

        # Ресайз для швидкості та однаковості (можна прибрати, якщо всі однакові)
        H, W = 256, 256 # Або 512, 512
        test_img = cv2.resize(test_img, (W, H))
        ref_img = cv2.resize(ref_img, (W, H))
        mask_img = cv2.resize(mask_img, (W, H))

        # --- ГЕНЕРАЦІЯ КАНАЛІВ ---
        # 1. Оригінал (бінарний 0-1)
        bin_test = iu.binarize(test_img)
        c1_test = (bin_test > 0).astype(np.float32)
        
        # 2. Референс (бінарний 0-1)
        bin_ref = iu.binarize(ref_img)
        c2_ref = (bin_ref > 0).astype(np.float32)
        
        # 3. Скелет (бінарний 0-1)
        # process_pcb_skeleton повертає словник, беремо 'skeleton' (boolean)
        skel_res = iu.process_pcb_skeleton(test_img)
        c3_skel = skel_res['skeleton'].astype(np.float32)

        # 3.1 Скелет референсу (бінарний 0-1)
        skel_ref_res = iu.process_pcb_skeleton(ref_img)
        c3_skel_ref = skel_ref_res['skeleton'].astype(np.float32)
        
        # 4 & 5. Різниця (бінарна 0-1)
        # compare_binary_images повертає (positive, negative) як uint8 (0/1)
        # img1=ref, img2=test -> pos=зайве (short), neg=відсутнє (open)
        pos_diff, neg_diff = iu.compare_binary_images(ref_img, test_img)
        c4_diff_p = pos_diff.astype(np.float32)
        c5_diff_n = neg_diff.astype(np.float32)

        # Збираємо в купу: (256, 256, 6)
        combined = np.stack([c1_test, c2_ref, c3_skel, c3_skel_ref, c4_diff_p, c5_diff_n], axis=-1)

        # Конвертуємо в PyTorch тензори
        # Картинка: (Channel, Height, Width)
        image_tensor = torch.from_numpy(combined).float().permute(2, 0, 1)
        # Маска: (1, Height, Width) - бінаризуємо маску (>0 стає 1)
        mask_tensor = torch.from_numpy((mask_img > 127).astype(np.float32)).unsqueeze(0)

        return image_tensor, mask_tensor

# --- 3. ФУНКЦІЯ НАВЧАННЯ ---
def train():
    print(f"Using device: {DEVICE}")
    
    # Ініціалізація даних
    dataset = PCBDataset(root_dir=DATA_ROOT_DIR)
    print(f"Dataset size: {len(dataset)} images")
    
    if len(dataset) == 0:
        return

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    # Ініціалізація моделі
    # in_channels=6, тому що у нас 6 шарів: test, ref, skel_test, skel_ref, diff_pos, diff_neg
    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None, # Ваги скинуті, бо вхід не стандартний RGB
        in_channels=6,        
        classes=1,
        activation=None       # Логіти на виході (для Loss з from_logits=True)
    )
    model.to(DEVICE)

    # Функція втрат і оптимізатор
    # Комбінація Binary Cross Entropy і Dice Loss - стандарт для сегментації
    loss_fn = smp.losses.DiceLoss(mode='binary', from_logits=True)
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

    # Збереження
    torch.save(model.state_dict(), "poc_model_weights.pth")
    print("Model saved to poc_model_weights.pth")

if __name__ == "__main__":
    train()