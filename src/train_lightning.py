import os
import glob
import cv2
# import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp
# import datetime

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
import torchmetrics

from input_prep import prepare_multichannel_input
import config as cfg

import albumentations as A
from albumentations.pytorch import ToTensorV2

import matplotlib.pyplot as plt  # Додано для візуалізації аугментацій



# --- НАЛАШТУВАННЯ ---
DATA_ROOT_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData"
BATCH_SIZE = 7
EPOCHS = 6
MAX_EPOCHS = 300
LR = 0.0001

MAX_SAMPLES = 150


# MARK: DeepPCBDataset
class DeepPCBDataset(Dataset):
    def __init__(self, root_dir=None, samples=None, transform=None):

        self.transform = transform

        if samples is not None:
            self.samples = samples
        else:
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

    # MARK: __getitem__
    def __getitem__(self, idx):
        test_path, temp_path, mask_path = self.samples[idx]

        test_img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
        ref_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        combined_np = prepare_multichannel_input(test_img, 
                                                 ref_img, 
                                                 size=cfg.IMAGE_SIZE)
        
        # Resize маски методом NEAREST, щоб зберегти цілі числа класів
        mask_img = cv2.resize(mask_img, cfg.IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)

        # Аугментація (якщо задана)
        if self.transform:
            # Albumentations приймає і повертає numpy масиви
            augmented = self.transform(image=combined_np, mask=mask_img)
            combined_np = augmented['image']
            mask_img = augmented['mask']

        image_tensor = torch.from_numpy(combined_np).float().permute(2, 0, 1)
        
        # Тензор маски має бути типу Long (int64) для класифікації
        # Shape: (H, W) - без каналу, значення пікселів 0..4
        mask_tensor = torch.from_numpy(mask_img).long()

        return image_tensor, mask_tensor


# MARK: create_unet_model
def create_unet_model():
    model = smp.Unet(
    # self.model = smp.UnetPlusPlus(
        encoder_name="resnet18",
        encoder_weights=None, 
        # encoder_weights="imagenet",
        in_channels=cfg.IN_CHANNELS, 
        classes=len(cfg.DEFECT_CLASSES), 
        activation=None, 
        # decoder_dropout=0.2,
        decoder_attention_type='scse',
    )

    return model



# MARK: PCBModel
class PCBModel(L.LightningModule):
    def __init__(self, data_dir, batch_size):
        super().__init__()

        self.data_dir = data_dir
        self.batch_size = batch_size
        
        self.num_classes = len(cfg.DEFECT_CLASSES)

        # Ініціалізація моделі
        self.model = create_unet_model()

        # Функція втрат
        self.loss_fn = smp.losses.DiceLoss(mode='multiclass', from_logits=True)

        # # DiceLoss + CrossEntropyLoss часто дає кращий результат
        # dice_loss = smp.losses.DiceLoss(mode='multiclass', from_logits=True)
        # ce_loss = torch.nn.CrossEntropyLoss()

        # def loss_fn(outputs, masks):
        #     return dice_loss(outputs, masks) + ce_loss(outputs, masks)

        # self.loss_fn = loss_fn



        # Метрика IoU (Jaccard Index)
        # Вона показує якість перекриття масок (0 - погано, 1 - ідеально)
        self.train_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)

        self.val_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)


    def forward(self, x):
        return self.model(x)


    # MARK: training_step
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

        # Логування поточного learning rate
        current_lr = self.trainer.optimizers[0].param_groups[0]['lr']
        self.log("lr", current_lr, prog_bar=False, on_step=False, on_epoch=True)

        return loss

    # MARK: validation_step
    def validation_step(self, batch, batch_idx):
        images, masks = batch
        outputs = self(images)
        loss = self.loss_fn(outputs, masks)
        
        preds = torch.argmax(outputs, dim=1)
        self.val_iou(preds, masks)
        
        # Важливо: логуємо з префіксом 'val_'
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_iou", self.val_iou, on_step=False, on_epoch=True, prog_bar=True)


    # Налаштування оптимізатора
    # def configure_optimizers(self):
    #     return torch.optim.Adam(self.parameters(), lr=LR)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=LR, weight_decay=1e-4)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='max', 
            factor=0.5, 
            patience=4,
        )

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_iou",
                "interval": "epoch",
                "frequency": 1
            }
        }

    # MARK: setup
    def setup(self, stage=None):

        # Визначаємо аугментації для тренування
        train_transform = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(translate_percent=0.0625, scale=(0.9, 1.1), rotate=(-45, 45), p=0.5),
            A.OneOf([
                A.GridDistortion(num_steps=5, distort_limit=0.05, p=1.0),
                A.ElasticTransform(alpha=1, sigma=50, p=1.0)
            ], p=0.2),
        ], mask_interpolation=cv2.INTER_NEAREST)

        # Скануємо папку один раз, щоб отримати повний список файлів
        temp_dataset = DeepPCBDataset(root_dir=self.data_dir)
        all_samples = temp_dataset.samples
        

        # Рахуємо розміри: 80% на навчання, 20% на тест
        # train_size = int(0.8 * len(all_samples))
        # val_size = len(all_samples) - train_size
        train_size = min(MAX_SAMPLES, len(all_samples))
        val_size = len(all_samples) - train_size
        

        # Генеруємо випадкові індекси для розбиття
        generator = torch.Generator().manual_seed(42)
        train_subset, val_subset = random_split(range(len(all_samples)), 
                                                [train_size, val_size], 
                                                generator=generator)
        
        # Витягуємо семпли за індексами
        train_samples = [all_samples[i] for i in train_subset.indices]
        val_samples = [all_samples[i] for i in val_subset.indices]

        # Створюємо окремі датасети: тренувальний з аугментацією, валідаційний без
        self.train_ds = DeepPCBDataset(samples=train_samples, transform=train_transform)
        self.val_ds = DeepPCBDataset(samples=val_samples, transform=None)
        
        print(f"Train samples: {len(self.train_ds)}, Validation samples: {len(self.val_ds)}")


    def train_dataloader(self):
        return DataLoader(self.train_ds, 
                          batch_size=self.batch_size, 
                          shuffle=True, 
                          num_workers=4, 
                          persistent_workers=True)


    def val_dataloader(self):
        # Важливо: shuffle=False для валідації (не треба мішати)
        return DataLoader(self.val_ds, 
                          batch_size=self.batch_size, 
                          shuffle=False, 
                          num_workers=3, 
                          persistent_workers=True)


    # # Налаштування завантажувача даних
    # def train_dataloader(self):
    #     dataset = DeepPCBDataset(root_dir=DATA_ROOT_DIR)
    #     print(f"Dataset size: {len(dataset)} images")
    #     # num_workers краще ставити > 0 для швидкості (на Windows інколи краще 0, якщо помилки)
    #     return DataLoader(dataset, 
    #                       batch_size=BATCH_SIZE, 
    #                       shuffle=True, 
    #                       num_workers=4, 
    #                       persistent_workers=True,
    #                       )


# MARK: visualize_augmentations
def visualize_augmentations(dataset, num_samples=3):
    plt.figure(figsize=(15, 5 * num_samples))
    
    for i in range(num_samples):
        # Беремо випадковий індекс
        idx = torch.randint(0, len(dataset), (1,)).item()

    # seed=42
    # # Фіксуємо seed для відтворюваності
    # torch.manual_seed(seed)
    # # Вибираємо перші num_samples індексів (або всі, якщо їх менше)
    # indices = list(range(min(num_samples, len(dataset))))
    # for i, idx in enumerate(indices):
        
        image, mask = dataset[idx]
        
        # Конвертуємо тензор назад для відображення (C, H, W) -> (H, W, C)
        # Оскільки у вас multichannel input, візьмемо перші 3 канали для візуалізації
        img_np = image.permute(1, 2, 0).numpy()
        mask_np = mask.numpy()
        
        # Відображаємо тестове зображення (1-й канал вашого входу)
        plt.subplot(num_samples, 2, i*2 + 1)
        plt.imshow(img_np[:, :, 0], cmap='gray')
        plt.title(f"Sample {idx} - Augmented Image")
        plt.axis('off')
        
        # Відображаємо маску
        plt.subplot(num_samples, 2, i*2 + 2)
        plt.imshow(mask_np, cmap='jet') # 'jet' гарно підсвічує різні класи дефектів
        plt.title(f"Sample {idx} - Augmented Mask")
        plt.axis('off')
        
    plt.tight_layout()
    plt.show()


# MARK: Main
if __name__ == "__main__":

    torch.set_float32_matmul_precision('medium') # Оптимізація точності матричних множень


    # 1. Створюємо модуль
    model = PCBModel(data_dir=DATA_ROOT_DIR, batch_size=BATCH_SIZE)

    # візуалізація аугментацій
    # model.setup()
    # visualize_augmentations(model.train_ds)

    EXPERIMENT_NAME = f"Unet_Resnet18_ic{cfg.IN_CHANNELS}_bs{BATCH_SIZE}_LR{LR}_aug"

    pcb_logger = TensorBoardLogger(
        save_dir="lightning_logs",
        name=EXPERIMENT_NAME,
        # version=os.path.basename(DATA_ROOT_DIR),
    )


    # 2. Налаштовуємо чекпоінти (авто-збереження)
    # Зберігатиме модель з найкращим (найменшим) loss
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints",
        filename=f"pcb-unet-{{epoch:02d}}-{{val_iou:.3f}}-ds{MAX_SAMPLES}_ic{cfg.IN_CHANNELS}_aug",
        save_top_k=1,
        monitor="val_iou",
        mode="max"
    )

    # 2. Early Stopping: зупиняє навчання, якщо прогресу немає
    early_stop_callback = EarlyStopping(
        monitor="val_iou",
        min_delta=0.001,     # Мінімальне покращення, яке рахується
        patience=10,         # Скільки епох чекати, якщо покращення немає
        # verbose=True,
        verbose=False,
        mode="max"
    )


    # 3. Ініціалізуємо Тренера (Trainer)
    # accelerator="auto" сам знайде CUDA (або CPU)
    trainer = L.Trainer(
        max_epochs=MAX_EPOCHS,
        accelerator="auto", 
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        precision="16-mixed",  # Використовує змішану точність для швидшого навчання на сумісних GPU
        
        logger=pcb_logger,
        # log_every_n_steps=1 # Розкоментуй, якщо dataset малий, щоб бачити логи частіше
    )

    print("Starting training with PyTorch Lightning...")

    # 4. Запускаємо навчання однією командою
    trainer.fit(model)
    # trainer.fit(model, ckpt_path="checkpoints/pcb-unet-epoch=01-val_iou=0.61.ckpt")
    
    print(f"Training finished. Best model saved in: {checkpoint_callback.best_model_path}")