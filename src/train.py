import os
import shutil
import torch
from torch.utils.data import Dataset, DataLoader, random_split
import segmentation_models_pytorch as smp

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, TQDMProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
import torchmetrics

import config as cfg
from datasets import DeepPCBDataset
from model_setup import create_unet_model, get_train_augmentations
from resource_monitor import ResourceMonitorCallback
from metrics import InstanceDefectEvaluator




# MARK: PCBModel
class PCBModel(L.LightningModule):
    def __init__(self, data_dir, batch_size):
        super().__init__()

        self.data_dir = data_dir
        self.batch_size = batch_size
        
        self.num_classes = len(cfg.DEFECT_CLASSES)

        # Model initialization
        self.model = create_unet_model()

        # Loss function: Dice
        self.loss_fn = smp.losses.DiceLoss(mode='multiclass', from_logits=True)

        # # Loss function: Dice + CrossEntropy
        # # CrossEntropy допомагає швидше стартувати, а Dice краще працює з межами об'єктів
        # self.dice_loss = smp.losses.DiceLoss(mode='multiclass', from_logits=True)
        # self.ce_loss = torch.nn.CrossEntropyLoss()

        # def combined_loss(outputs, masks):
        #     return self.dice_loss(outputs, masks) + self.ce_loss(outputs, masks)

        # self.loss_fn = combined_loss


        # IoU Metric (Jaccard Index)
        # It shows the quality of mask overlap (0 - poor, 1 - perfect)
        self.train_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)

        self.val_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)

        # Instance-level defect evaluator (Recall, Precision, F1 for defect spots)
        self.val_instance_evaluator = InstanceDefectEvaluator(min_area=5, overlap_ratio=0.1)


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

    def on_validation_epoch_start(self):
        self.val_instance_evaluator.reset()

    # MARK: validation_step
    def validation_step(self, batch, batch_idx):
        images, masks = batch
        outputs = self(images)
        loss = self.loss_fn(outputs, masks)
        
        preds = torch.argmax(outputs, dim=1)
        self.val_iou(preds, masks)
        self.val_instance_evaluator.update(preds, masks)
        
        # Important: log with the prefix 'val_'
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_iou", self.val_iou, on_step=False, on_epoch=True, prog_bar=True)

    def on_validation_epoch_end(self):
        instance_metrics = self.val_instance_evaluator.compute()
        self.log("val_defect_recall", instance_metrics["defect_recall"], on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_defect_precision", instance_metrics["defect_precision"], on_step=False, on_epoch=True, prog_bar=False)
        self.log("val_defect_f1", instance_metrics["defect_f1"], on_step=False, on_epoch=True, prog_bar=True)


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
        







        # Explicitly set subset sizes from config
        train_size = min(cfg.TRAIN_SAMPLES, len(all_samples))
        val_size = min(cfg.VAL_SAMPLES, len(all_samples) - train_size)

        # Ensure we have enough samples
        total_needed = train_size + val_size
        if total_needed > len(all_samples):
            raise ValueError(f"Requested {total_needed} samples (train={train_size}, val={val_size}), but only {len(all_samples)} available.")

        # Generate random indices for splitting
        generator = torch.Generator().manual_seed(42)
        indices = torch.randperm(len(all_samples), generator=generator).tolist()
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size+val_size]

        train_samples = [all_samples[i] for i in train_indices]
        val_samples = [all_samples[i] for i in val_indices]





        # Create separate datasets: training with augmentation, validation without
        self.train_ds = DeepPCBDataset(
            samples=train_samples, 
            transform=train_transform, 
            stage='train',
            experiment_name=cfg.ACTIVE_EXPERIMENT,
            channel_names=cfg.ACTIVE_CHANNELS,
        )
        self.val_ds = DeepPCBDataset(
            samples=val_samples, 
            transform=None, 
            stage='train',
            experiment_name=cfg.ACTIVE_EXPERIMENT,
            channel_names=cfg.ACTIVE_CHANNELS,
        )
        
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


# MARK: CompactProgressBar
class CompactProgressBar(TQDMProgressBar):
    """
    Compact progress bar for clean terminal display:
    - Removes internal 'v_num'
    - Uses short aliases for metrics in the progress bar
    - Avoids duplicate loss outputs
    - Preserves full metric names in TensorBoard and checkpointing
    """
    def get_metrics(self, trainer, pl_module):
        items = super().get_metrics(trainer, pl_module)
        items.pop("v_num", None)
        items.pop("gpu_allocated_gb", None)
        items.pop("gpu_reserved_gb", None)

        # Mapping full logged names to short, concise terminal labels
        name_map = {
            "train_loss_step": "loss",
            "train_loss_epoch": "tr_loss",
            "train_iou": "tr_iou",
            "val_loss": "val_loss",
            "val_iou": "val_iou",
            "val_defect_recall": "d_rec",
            "val_defect_precision": "d_prec",
            "val_defect_f1": "d_f1",
            "epoch_time_sec": "t_ep",
        }

        # If both step loss and epoch loss exist, keep step loss as 'loss' and drop train_loss_epoch from prog bar
        if "train_loss_step" in items and "train_loss_epoch" in items:
            items.pop("train_loss_epoch", None)

        renamed = {}
        for k, v in items.items():
            short_name = name_map.get(k, k)
            renamed[short_name] = v

        return renamed


# MARK: train
def train():
    # Clear cache if requested in config
    if cfg.CLEAR_CACHE_ON_START and os.path.exists(cfg.CACHE_DIR):
        print(f"Clearing cache directory: {cfg.CACHE_DIR}...")
        try:
            shutil.rmtree(cfg.CACHE_DIR)
            print("Cache cleared successfully.")
        except Exception as e:
            print(f"Error clearing cache: {e}")

    torch.set_float32_matmul_precision('medium') # Optimize matrix multiplication precision

    # 1. Create the module
    model = PCBModel(data_dir=cfg.DeepPCB_DIR, batch_size=cfg.BATCH_SIZE)

    pcb_logger = TensorBoardLogger(
        save_dir="lightning_logs",
        name=cfg.ACTIVE_EXPERIMENT,
        version=cfg.get_experiment_name(),
    )

    # 2. Configure checkpoints (auto-saving into experiment subfolder)
    exp_checkpoints_dir = os.path.join(cfg.CHECKPOINTS_DIR, cfg.ACTIVE_EXPERIMENT)
    os.makedirs(exp_checkpoints_dir, exist_ok=True)
    checkpoint_callback = ModelCheckpoint(
        dirpath=exp_checkpoints_dir,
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

    # 3. Resource & Performance Monitor
    os.makedirs("experiments", exist_ok=True)
    resource_monitor = ResourceMonitorCallback(
        output_file=os.path.join("experiments", f"metrics_{cfg.ACTIVE_EXPERIMENT}.json")
    )

    # 4. Compact terminal progress bar
    progress_bar = CompactProgressBar()

    # 5. Initialize the Trainer
    trainer = L.Trainer(
        max_epochs=cfg.MAX_EPOCHS,
        accelerator="auto", # "auto" will automatically find CUDA (or CPU)
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback, resource_monitor, progress_bar],
        precision="16-mixed",  # Use mixed precision for faster training on compatible GPUs
        
        logger=pcb_logger,
        log_every_n_steps=10,  # 32 batches per epoch, log 3 times per epoch
    )

    print(f"Starting training for '{cfg.ACTIVE_EXPERIMENT}' ({cfg.IN_CHANNELS} channels: {cfg.ACTIVE_CHANNELS})...")

    # 4. Start training with a single command
    try:
        trainer.fit(model)
    except KeyboardInterrupt:
        print("\n[!] Training manually stopped by user (Ctrl+C).")
        # Save metrics for completed epochs
        resource_monitor.on_train_end(trainer, model)

    if checkpoint_callback.best_model_path:
        print(f"Best model checkpoint saved in: {checkpoint_callback.best_model_path}")
    else:
        print("No checkpoint was saved (training stopped before first epoch completed).")


# MARK: Main
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train PCB defect segmentation model")
    parser.add_argument(
        "--experiment",
        type=str,
        default=None,
        choices=list(cfg.EXPERIMENT_PRESETS.keys()),
        help=f"Experiment preset to run. Choices: {list(cfg.EXPERIMENT_PRESETS.keys())}",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility across runs",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    args = parser.parse_args()

    if args.experiment:
        cfg.set_active_experiment(args.experiment)
        os.environ["PCB_ACTIVE_EXPERIMENT"] = args.experiment
    if args.epochs is not None:
        cfg.MAX_EPOCHS = args.epochs
    if args.seed is not None:
        cfg.set_seed(args.seed)
        L.seed_everything(args.seed, workers=True)

    train()





