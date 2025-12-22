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

        # Model initialization
        self.model = create_unet_model()


        # Loss function
        self.loss_fn = smp.losses.DiceLoss(mode='multiclass', from_logits=True)

        # # DiceLoss + CrossEntropyLoss often gives better results
        # dice_loss = smp.losses.DiceLoss(mode='multiclass', from_logits=True)
        # ce_loss = torch.nn.CrossEntropyLoss()

        # def loss_fn(outputs, masks):
        #     return dice_loss(outputs, masks) + ce_loss(outputs, masks)

        # self.loss_fn = loss_fn


        # IoU Metric (Jaccard Index)
        # It shows the quality of mask overlap (0 - poor, 1 - perfect)
        self.train_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)

        self.val_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)


    def forward(self, x):
        return self.model(x)


    # MARK: training_step
    def training_step(self, batch, batch_idx):
        images, masks = batch
        
        # No need to do .to(device), Lightning handles it automatically!
        outputs = self(images)
        loss = self.loss_fn(outputs, masks)

        # Calculate metric (accuracy)
        # outputs are logits, so we take argmax to get the classes
        preds = torch.argmax(outputs, dim=1)
        iou = self.train_iou(preds, masks)

        # Logging: prog_bar=True will display loss directly in the console during training
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_iou", iou, prog_bar=True, on_step=False, on_epoch=True)

        # Log the current learning rate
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
        
        # Important: log with the prefix 'val_'
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_iou", self.val_iou, on_step=False, on_epoch=True, prog_bar=True)


    # Optimizer configuration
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

        # Define augmentations for training
        train_transform = get_train_augmentations()

        # Scan the folder once to get the full list of files
        # stage='train' ensures we only take those with masks
        temp_dataset = DeepPCBDataset(root_dir=self.data_dir, stage='train')
        all_samples = temp_dataset.samples
        







        # Calculate sizes: 80% for training, 20% for validation
        train_size = int(0.1005 * len(all_samples)) # 0.1005 0.8
        val_size = len(all_samples) - train_size
        # train_size = min(cfg.MAX_SAMPLES, len(all_samples))
        # val_size = len(all_samples) - train_size
        

        # Generate random indices for splitting
        generator = torch.Generator().manual_seed(42)
        train_subset, val_subset = random_split(range(len(all_samples)), 
                                                [train_size, val_size], 
                                                generator=generator)
        
        # Extract samples by indices
        train_samples = [all_samples[i] for i in train_subset.indices]
        val_samples = [all_samples[i] for i in val_subset.indices]



        # # Explicitly set subset sizes
        # train_size = 150
        # val_size = 300

        # # Ensure we don't exceed the number of available samples
        # total_needed = train_size + val_size
        # if total_needed > len(all_samples):
        #     raise ValueError(f"Requested {total_needed} samples, but only {len(all_samples)} available.")

        # # Generate random indices for splitting
        # generator = torch.Generator().manual_seed(42)
        # indices = torch.randperm(len(all_samples), generator=generator).tolist()
        # train_indices = indices[:train_size]
        # val_indices = indices[train_size:train_size+val_size]

        # train_samples = [all_samples[i] for i in train_indices]
        # val_samples = [all_samples[i] for i in val_indices]





        # Create separate datasets: training with augmentation, validation without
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
        # Important: shuffle=False for validation (no need to shuffle)
        return DataLoader(self.val_ds, 
                          batch_size=self.batch_size, 
                          shuffle=False, 
                          num_workers=4, 
                          persistent_workers=True)


# MARK: train
def train():

    torch.set_float32_matmul_precision('medium') # Optimize matrix multiplication precision

    # 1. Create the module
    model = PCBModel(data_dir=cfg.DeepPCB_DIR, batch_size=cfg.BATCH_SIZE)

    pcb_logger = TensorBoardLogger(
        save_dir="lightning_logs",
        name=cfg.get_experiment_name(),
        # version=os.path.basename(cfg.DeepPCB_DIR),
    )

    # 2. Configure checkpoints (auto-saving)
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

    # 2. Early Stopping: stops training if no progress is made
    early_stop_callback = EarlyStopping(
        monitor="val_iou",
        min_delta=0.001,     # Minimum improvement to be considered
        patience=10,         # How many epochs to wait if no improvement
        verbose=False,
        mode="max"
    )

    # 3. Initialize the Trainer
    trainer = L.Trainer(
        max_epochs=cfg.MAX_EPOCHS,
        accelerator="auto", # "auto" will automatically find CUDA (or CPU)
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback],
        precision="16-mixed",  # Use mixed precision for faster training on compatible GPUs
        
        logger=pcb_logger,
        # log_every_n_steps=1 # Uncomment if the dataset is small to see logs more frequently
    )

    print("Starting training with PyTorch Lightning...")

    # 4. Start training with a single command
    trainer.fit(model)
    # trainer.fit(model, ckpt_path="checkpoints/pcb-unet-epoch=01-val_iou=0.61.ckpt")
    
    print(f"Training finished. Best model saved in: {checkpoint_callback.best_model_path}")


# MARK: Main
if __name__ == "__main__":
    train()




