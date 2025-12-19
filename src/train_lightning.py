import torch
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping
from lightning.pytorch.loggers import TensorBoardLogger
import torchmetrics

import config as cfg
from datasets import DeepPCBDataset
from model_setup import create_unet_model, get_train_augmentations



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
    #     return torch.optim.Adam(self.parameters(), lr=cfg.LR)

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=cfg.LR, weight_decay=1e-4)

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
        train_transform = get_train_augmentations()

        # Скануємо папку один раз, щоб отримати повний список файлів
        # stage='train' гарантує, що ми беремо тільки ті, де є маски
        temp_dataset = DeepPCBDataset(root_dir=self.data_dir, stage='train')
        all_samples = temp_dataset.samples
        







        # # Рахуємо розміри: 80% на навчання, 20% на тест
        # train_size = int(0.1005 * len(all_samples)) # 0.1005
        # val_size = len(all_samples) - train_size
        # # train_size = min(cfg.MAX_SAMPLES, len(all_samples))
        # # val_size = len(all_samples) - train_size
        

        # # Генеруємо випадкові індекси для розбиття
        # generator = torch.Generator().manual_seed(42)
        # train_subset, val_subset = random_split(range(len(all_samples)), 
        #                                         [train_size, val_size], 
        #                                         generator=generator)
        
        # # Витягуємо семпли за індексами
        # train_samples = [all_samples[i] for i in train_subset.indices]
        # val_samples = [all_samples[i] for i in val_subset.indices]

        # # Створюємо окремі датасети: тренувальний з аугментацією, валідаційний без
        # self.train_ds = DeepPCBDataset(samples=train_samples, transform=train_transform, stage='train')
        # self.val_ds = DeepPCBDataset(samples=val_samples, transform=None, stage='train')
        




        # Явно задаємо розміри підмножин
        train_size = 150
        val_size = 300

        # Перевіряємо, щоб не вийти за межі кількості зразків
        total_needed = train_size + val_size
        if total_needed > len(all_samples):
            raise ValueError(f"Requested {total_needed} samples, but only {len(all_samples)} available.")

        # Генеруємо випадкові індекси для розбиття
        generator = torch.Generator().manual_seed(42)
        indices = torch.randperm(len(all_samples), generator=generator).tolist()
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size+val_size]

        train_samples = [all_samples[i] for i in train_indices]
        val_samples = [all_samples[i] for i in val_indices]

        # Створюємо окремі датасети: тренувальний з аугментацією, валідаційний без
        self.train_ds = DeepPCBDataset(samples=train_samples, transform=train_transform, stage='train')
        self.val_ds = DeepPCBDataset(samples=val_samples, transform=None, stage='train')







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
                          num_workers=4, 
                          persistent_workers=True)


# MARK: train
def train():

    torch.set_float32_matmul_precision('medium') # Оптимізація точності матричних множень

    # 1. Створюємо модуль
    model = PCBModel(data_dir=cfg.DeepPCB_DIR, batch_size=cfg.BATCH_SIZE)

    pcb_logger = TensorBoardLogger(
        save_dir="lightning_logs",
        name=cfg.get_experiment_name(),
        # version=os.path.basename(cfg.DeepPCB_DIR),
    )

    # 2. Налаштовуємо чекпоінти (авто-збереження)
    checkpoint_callback = ModelCheckpoint(
        dirpath=cfg.CHECKPOINTS_DIR,
        filename=(
            f"{cfg.get_experiment_name()}"
            f"-{{epoch:02d}}-{{val_iou:.3f}}"
        ),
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
    trainer = L.Trainer(
        max_epochs=cfg.MAX_EPOCHS,
        accelerator="auto", # "auto" сам знайде CUDA (або CPU)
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


# MARK: Main
if __name__ == "__main__":
    train()




