import os
import glob
import cv2
# import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import segmentation_models_pytorch as smp
# import datetime

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
import torchmetrics

from input_prep import prepare_multichannel_input
import config as cfg


# --- НАЛАШТУВАННЯ ---
DATA_ROOT_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData"
BATCH_SIZE = 8
EPOCHS = 6
MAX_EPOCHS = 50
LR = 0.0001



class PCBDataset(Dataset):
    def __init__(self, root_dir):

        self.root_dir = root_dir

        ext = cfg.DATASET_IMAGE_EXTENSION
        test_paths = sorted(glob.glob(os.path.join(root_dir, "**", f"*_test.{ext}"), recursive=True))
        temp_paths = sorted(glob.glob(os.path.join(root_dir, "**", f"*_temp.{ext}"), recursive=True))
        mask_paths = sorted(glob.glob(os.path.join(root_dir, "**", "*_mask.png"), recursive=True))
        
        def get_base(path, suffix): 
            return os.path.basename(path).replace(suffix, "")
        
        test_dict = {get_base(p, f"_test.{ext}"): p for p in test_paths}
        temp_dict = {get_base(p, f"_temp.{ext}"): p for p in temp_paths}
        mask_dict = {get_base(p, "_mask.png"): p for p in mask_paths}

        common_keys = set(test_dict) & set(temp_dict) & set(mask_dict)

        self.samples = []
        for k in sorted(common_keys):
            self.samples.append((
                test_dict[k],
                temp_dict[k],
                mask_dict[k]
            ))

        if len(self.samples) == 0: 
            print(f"ERROR: No valid samples found in {root_dir}.")


    def __len__(self): 
        return len(self.samples)


    def __getitem__(self, idx):
        test_path, temp_path, mask_path = self.samples[idx]

        test_img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
        ref_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        combined_np = prepare_multichannel_input(test_img, 
                                                 ref_img, 
                                                 size=cfg.IMAGE_SIZE)
        image_tensor = torch.from_numpy(combined_np).float().permute(2, 0, 1)
        
        # Resize маски методом NEAREST, щоб зберегти цілі числа класів
        mask_img = cv2.resize(mask_img, cfg.IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
        
        # Тензор маски має бути типу Long (int64) для класифікації
        # Shape: (H, W) - без каналу, значення пікселів 0..6
        mask_tensor = torch.from_numpy(mask_img).long()

        return image_tensor, mask_tensor


# --- Огортаємо логіку в LightningModule ---
class PCBModel(L.LightningModule):
    def __init__(self):
        super().__init__()
        # Ініціалізація моделі
        self.model = smp.Unet(
            encoder_name="resnet18",
            encoder_weights=None, 
            in_channels=5,
            classes=7,            
            activation=None       
        )
        # Функція втрат
        self.loss_fn = smp.losses.DiceLoss(mode='multiclass', from_logits=True)

        # Метрика IoU (Jaccard Index)
        # Вона показує якість перекриття масок (0 - погано, 1 - ідеально)
        self.train_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=7)

    def forward(self, x):
        return self.model(x)

    # Ця функція замінює весь цикл for batch in dataloader
    def training_step(self, batch, batch_idx):
        images, masks = batch
        
        # Не треба робити .to(device), Lightning робить це сам!
        outputs = self(images)
        loss = self.loss_fn(outputs, masks)

        # Рахуємо метрику (точність)
        # outputs - це логіти, тому беремо argmax, щоб отримати класи
        preds = torch.argmax(outputs, dim=1)
        iou = self.train_iou(preds, masks)

        # Логування: prog_bar=True виведе loss прямо в консоль під час навчання
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_iou", iou, prog_bar=True, on_step=False, on_epoch=True)

        return loss

    # Налаштування оптимізатора
    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=LR)

    # Налаштування завантажувача даних
    def train_dataloader(self):
        dataset = PCBDataset(root_dir=DATA_ROOT_DIR)
        print(f"Dataset size: {len(dataset)} images")
        # num_workers краще ставити > 0 для швидкості (на Windows інколи краще 0, якщо помилки)
        return DataLoader(dataset, 
                          batch_size=BATCH_SIZE, 
                          shuffle=True, 
                          num_workers=4, 
                          persistent_workers=True,
                          )


# --- ЗАПУСК ---
if __name__ == "__main__":

    torch.set_float32_matmul_precision('medium') # Оптимізація точності матричних множень


    # 1. Створюємо модуль
    model = PCBModel()

    # 2. Налаштовуємо чекпоінти (авто-збереження)
    # Зберігатиме модель з найкращим (найменшим) loss
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints",
        filename="pcb-unet-{epoch:02d}-{train_loss:.2f}",
        save_top_k=1,
        monitor="train_loss",
        mode="min"
    )

    # 2. Early Stopping: зупиняє навчання, якщо прогресу немає
    early_stop_callback = EarlyStopping(
        monitor="train_loss",
        min_delta=0.001,     # Мінімальне покращення, яке рахується
        patience=3,         # Скільки епох чекати, якщо покращення немає
        verbose=True,
        mode="min"
    )


    # 3. Ініціалізуємо Тренера (Trainer)
    # accelerator="auto" сам знайде CUDA (або CPU)
    trainer = L.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto", 
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        # log_every_n_steps=1 # Розкоментуй, якщо dataset малий, щоб бачити логи частіше
        precision="16-mixed",  # Використовує змішану точність для швидшого навчання на сумісних GPU
    )

    print("Starting training with PyTorch Lightning...")
    
    # 4. Запускаємо навчання однією командою
    trainer.fit(model) 
    
    print(f"Training finished. Best model saved in: {checkpoint_callback.best_model_path}")