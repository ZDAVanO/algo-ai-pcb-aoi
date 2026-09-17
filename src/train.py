import os
import sys
import shutil
import datetime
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
    def __init__(self, data_dir, batch_size, lr_patience: int = 30):
        super().__init__()

        self.data_dir = data_dir
        self.batch_size = batch_size
        self.lr_patience = lr_patience
        
        self.num_classes = len(cfg.DEFECT_CLASSES)

        # Model initialization
        self.model = create_unet_model()

        # Loss function: Dice
        self.loss_fn = smp.losses.DiceLoss(mode='multiclass', from_logits=True)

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

        self.log("val_class_recall", instance_metrics["class_recall"], on_step=False, on_epoch=True, prog_bar=False)
        self.log("val_class_precision", instance_metrics["class_precision"], on_step=False, on_epoch=True, prog_bar=False)
        self.log("val_class_f1", instance_metrics["class_f1"], on_step=False, on_epoch=True, prog_bar=True)


    # Optimizer configuration
    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=cfg.LR, weight_decay=1e-4)

        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='max', 
            factor=0.5, 
            patience=self.lr_patience,
            min_lr=1e-6,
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
        # Keep validation set aligned with benchmark: indices 250..500
        val_offset = max(250, train_size)
        val_size = min(cfg.VAL_SAMPLES, len(all_samples) - val_offset)

        # Fallback if dataset is smaller than needed
        if val_offset + val_size > len(all_samples):
            val_offset = train_size
            val_size = min(cfg.VAL_SAMPLES, len(all_samples) - val_offset)

        # Generate random indices for splitting
        generator = torch.Generator().manual_seed(42)
        indices = torch.randperm(len(all_samples), generator=generator).tolist()
        train_indices = indices[:train_size]
        val_indices = indices[val_offset:val_offset+val_size]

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
            "val_class_f1": "c_f1",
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


# MARK: EpochLoggingCallback
class EpochLoggingCallback(L.Callback):
    """Logs clean per-epoch summary lines to a designated log file without progress bar spam."""
    def __init__(self, log_file: str):
        super().__init__()
        self.log_file = log_file
        os.makedirs(os.path.dirname(self.log_file) or ".", exist_ok=True)
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*70}\n")
            f.write(f"Experiment: {cfg.get_experiment_name()}\n")
            f.write(f"Started at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*70}\n")

    def on_train_epoch_end(self, trainer, pl_module):
        m = trainer.callback_metrics
        epoch = trainer.current_epoch
        val_iou = m.get("val_iou")
        val_loss = m.get("val_loss")
        tr_loss = m.get("train_loss_epoch") or m.get("train_loss_step")
        tr_iou = m.get("train_iou")
        d_rec = m.get("val_defect_recall")
        d_f1 = m.get("val_defect_f1")
        c_f1 = m.get("val_class_f1")
        t_ep = m.get("epoch_time_sec")

        parts = [f"Epoch {epoch:03d}"]
        if tr_loss is not None:
            parts.append(f"tr_loss={tr_loss:.4f}")
        if tr_iou is not None:
            parts.append(f"tr_iou={tr_iou:.4f}")
        if val_loss is not None:
            parts.append(f"val_loss={val_loss:.4f}")
        if val_iou is not None:
            parts.append(f"val_iou={val_iou:.4f}")
        if d_rec is not None:
            parts.append(f"d_rec={d_rec:.4f}")
        if d_f1 is not None:
            parts.append(f"d_f1={d_f1:.4f}")
        if c_f1 is not None:
            parts.append(f"c_f1={c_f1:.4f}")
        if t_ep is not None:
            parts.append(f"t_ep={t_ep:.1f}s")

        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(" | ".join(parts) + "\n")

    def on_train_end(self, trainer, pl_module):
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write(f"--- Training finished at {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---\n\n")


# MARK: train
def train(
    metrics_file: str = None,
    checkpoints_dir: str = None,
    logs_dir: str = None,
    log_file: str = None,
    lr_patience: int = 30,
    early_stop_patience: int = 60,
):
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
    model = PCBModel(data_dir=cfg.DeepPCB_DIR, batch_size=cfg.BATCH_SIZE, lr_patience=lr_patience)

    log_save_dir = logs_dir if logs_dir else "lightning_logs"
    pcb_logger = TensorBoardLogger(
        save_dir=log_save_dir,
        name=cfg.ACTIVE_EXPERIMENT,
        version=cfg.get_experiment_name(),
    )

    # 2. Configure checkpoints (auto-saving into experiment subfolder)
    base_ckpt_dir = checkpoints_dir if checkpoints_dir else cfg.CHECKPOINTS_DIR
    exp_checkpoints_dir = os.path.join(base_ckpt_dir, cfg.ACTIVE_EXPERIMENT)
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
        patience=early_stop_patience,
        verbose=False,
        mode="max"
    )

    # 3. Resource & Performance Monitor
    if metrics_file:
        out_metrics = metrics_file
    else:
        out_metrics = os.path.join("experiments", f"metrics_{cfg.ACTIVE_EXPERIMENT}.json")
    os.makedirs(os.path.dirname(out_metrics) or ".", exist_ok=True)
    resource_monitor = ResourceMonitorCallback(
        output_file=out_metrics
    )

    # 4. Compact terminal progress bar
    progress_bar = CompactProgressBar()

    # Dynamic log interval to avoid warning when batches per epoch < 10
    num_train_batches = max(1, (cfg.TRAIN_SAMPLES + cfg.BATCH_SIZE - 1) // cfg.BATCH_SIZE)
    log_steps = max(1, min(10, num_train_batches))

    callbacks_list = [checkpoint_callback, early_stop_callback, resource_monitor, progress_bar]
    if log_file:
        callbacks_list.append(EpochLoggingCallback(log_file=log_file))

    # 5. Initialize the Trainer
    trainer = L.Trainer(
        max_epochs=cfg.MAX_EPOCHS,
        accelerator="auto", # "auto" will automatically find CUDA (or CPU)
        devices=1,
        callbacks=callbacks_list,
        precision="16-mixed",  # Use mixed precision for faster training on compatible GPUs
        logger=pcb_logger,
        log_every_n_steps=log_steps,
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
    parser.add_argument(
        "--train-samples", "-ts",
        type=int,
        default=None,
        help="Number of training samples (e.g. 25, 50, 250)",
    )
    parser.add_argument(
        "--val-samples", "-vs",
        type=int,
        default=None,
        help="Number of validation samples (default 250)",
    )
    parser.add_argument(
        "--metrics-file",
        type=str,
        default=None,
        help="Custom path to save metrics JSON",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=str,
        default=None,
        help="Custom base directory for saving checkpoints",
    )
    parser.add_argument(
        "--logs-dir",
        type=str,
        default=None,
        help="Custom base directory for TensorBoard logs",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="Custom text file to log clean epoch metrics",
    )
    parser.add_argument(
        "--lr-patience",
        type=int,
        default=30,
        help="Patience epochs for ReduceLROnPlateau scheduler (default: 30)",
    )
    parser.add_argument(
        "--early-stop-patience",
        type=int,
        default=60,
        help="Patience epochs for EarlyStopping (default: 60)",
    )
    args = parser.parse_args()

    if args.experiment:
        cfg.set_active_experiment(args.experiment)
        os.environ["PCB_ACTIVE_EXPERIMENT"] = args.experiment
    if args.train_samples is not None:
        cfg.TRAIN_SAMPLES = args.train_samples
    if args.val_samples is not None:
        cfg.VAL_SAMPLES = args.val_samples
    if args.epochs is not None:
        cfg.MAX_EPOCHS = args.epochs
    if args.seed is not None:
        cfg.set_seed(args.seed)
        L.seed_everything(args.seed, workers=True)

    train(
        metrics_file=args.metrics_file,
        checkpoints_dir=args.checkpoints_dir,
        logs_dir=args.logs_dir,
        log_file=args.log_file,
        lr_patience=args.lr_patience,
        early_stop_patience=args.early_stop_patience,
    )





