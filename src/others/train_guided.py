import os
import sys
import shutil
import datetime
import argparse
import torch
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, TQDMProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
import torchmetrics

import config as cfg
from datasets import DeepPCBDataset
from model_setup import create_unet_model, get_train_augmentations
from others.attention_gated_unet import AttentionGatedUNet
from others.guided_losses import HeuristicGuidedCombinedLoss
from resource_monitor import ResourceMonitorCallback
from metrics import InstanceDefectEvaluator


class GuidedPCBModel(L.LightningModule):
    """
    Lightning Module supporting:
    1. mode='attention': Attention Gated U-Net on skip connections + standard DiceLoss
    2. mode='loss_weight': Standard 2-channel U-Net + Heuristic Guided Loss
    3. mode='both': Attention Gated U-Net + Heuristic Guided Loss
    4. mode='baseline': Standard U-Net (Early Fusion)
    """
    def __init__(
        self, 
        data_dir: str, 
        batch_size: int, 
        mode: str = "attention",
        loss_beta: float = 3.0,
        lr_patience: int = 30
    ):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.mode = mode
        self.loss_beta = loss_beta
        self.lr_patience = lr_patience
        self.num_classes = len(cfg.DEFECT_CLASSES)

        # Model instantiation based on mode
        if self.mode in ("attention", "both"):
            self.model = AttentionGatedUNet(
                in_channels=cfg.IN_CHANNELS,
                num_classes=self.num_classes
            )
        elif self.mode == "loss_weight":
            # For loss_weight alone, the network receives only 2 visual channels (test, ref)
            self.model = smp.Unet(
                encoder_name=cfg.ENCODER_NAME,
                encoder_weights=None,
                in_channels=2,
                classes=self.num_classes,
                activation=None
            )
        else:  # baseline early fusion
            self.model = create_unet_model(
                in_channels=cfg.IN_CHANNELS, 
                encoder_name=cfg.ENCODER_NAME
            )

        # Loss function instantiation
        if self.mode in ("loss_weight", "both"):
            self.loss_fn = HeuristicGuidedCombinedLoss(
                beta=self.loss_beta, 
                gamma=2.0, 
                focal_weight=1.0, 
                dice_weight=1.0
            )
        else:
            self.loss_fn = smp.losses.DiceLoss(mode="multiclass", from_logits=True)

        # Metrics
        self.train_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)
        self.val_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)
        self.val_instance_evaluator = InstanceDefectEvaluator(min_area=5, overlap_ratio=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == "loss_weight":
            # Only feed the first 2 visual channels (test, ref) to the model
            return self.model(x[:, :2, :, :])
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, masks = batch

        outputs = self(images)

        # Compute loss
        if self.mode in ("loss_weight", "both") and images.shape[1] > 2:
            aux_map = images[:, 2:, :, :]
            loss = self.loss_fn(outputs, masks, heuristic_map=aux_map)
        else:
            loss = self.loss_fn(outputs, masks)

        preds = torch.argmax(outputs, dim=1)
        iou = self.train_iou(preds, masks)

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_iou", iou, prog_bar=True, on_step=False, on_epoch=True)

        current_lr = self.trainer.optimizers[0].param_groups[0]["lr"]
        self.log("lr", current_lr, prog_bar=False, on_step=False, on_epoch=True)

        return loss

    def on_validation_epoch_start(self):
        self.val_instance_evaluator.reset()

    def validation_step(self, batch, batch_idx):
        images, masks = batch
        outputs = self(images)

        if self.mode in ("loss_weight", "both") and images.shape[1] > 2:
            aux_map = images[:, 2:, :, :]
            loss = self.loss_fn(outputs, masks, heuristic_map=aux_map)
        else:
            loss = self.loss_fn(outputs, masks)

        preds = torch.argmax(outputs, dim=1)
        self.val_iou(preds, masks)
        self.val_instance_evaluator.update(preds, masks)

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

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(self.parameters(), lr=cfg.LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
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
                "frequency": 1,
            }
        }

    def setup(self, stage=None):
        train_transform = get_train_augmentations()
        temp_dataset = DeepPCBDataset(root_dir=self.data_dir, stage="train")
        all_samples = temp_dataset.samples

        train_size = min(cfg.TRAIN_SAMPLES, len(all_samples))
        val_offset = max(250, train_size)
        val_size = min(cfg.VAL_SAMPLES, len(all_samples) - val_offset)

        if val_offset + val_size > len(all_samples):
            val_offset = train_size
            val_size = min(cfg.VAL_SAMPLES, len(all_samples) - val_offset)

        generator = torch.Generator().manual_seed(42)
        indices = torch.randperm(len(all_samples), generator=generator).tolist()
        train_indices = indices[:train_size]
        val_indices = indices[val_offset:val_offset + val_size]

        train_samples = [all_samples[i] for i in train_indices]
        val_samples = [all_samples[i] for i in val_indices]

        self.train_ds = DeepPCBDataset(
            samples=train_samples,
            transform=train_transform,
            stage="train",
            experiment_name=cfg.ACTIVE_EXPERIMENT,
            channel_names=cfg.ACTIVE_CHANNELS,
        )
        self.val_ds = DeepPCBDataset(
            samples=val_samples,
            transform=None,
            stage="train",
            experiment_name=cfg.ACTIVE_EXPERIMENT,
            channel_names=cfg.ACTIVE_CHANNELS,
        )
        print(f"[{self.mode.upper()}] Train samples: {len(self.train_ds)}, Val samples: {len(self.val_ds)}")

    def train_dataloader(self):
        return DataLoader(self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=2, persistent_workers=True)

    def val_dataloader(self):
        return DataLoader(self.val_ds, batch_size=self.batch_size, shuffle=False, num_workers=2, persistent_workers=True)


def train_guided(
    mode: str = "attention",
    loss_beta: float = 3.0,
    metrics_file: str = None,
    checkpoints_dir: str = None,
    logs_dir: str = None,
    lr_patience: int = 30,
    early_stop_patience: int = 60,
):
    torch.set_float32_matmul_precision("medium")

    model = GuidedPCBModel(
        data_dir=cfg.DeepPCB_DIR,
        batch_size=cfg.BATCH_SIZE,
        mode=mode,
        loss_beta=loss_beta,
        lr_patience=lr_patience
    )

    exp_tag = f"{cfg.ACTIVE_EXPERIMENT}_{mode}"
    now_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
    run_name = f"{exp_tag}_ts={cfg.TRAIN_SAMPLES}_b={loss_beta}_{now_str}"

    log_save_dir = logs_dir if logs_dir else "lightning_logs"
    pcb_logger = TensorBoardLogger(
        save_dir=log_save_dir,
        name=exp_tag,
        version=run_name,
    )

    base_ckpt_dir = checkpoints_dir if checkpoints_dir else cfg.CHECKPOINTS_DIR
    exp_checkpoints_dir = os.path.join(base_ckpt_dir, exp_tag)
    os.makedirs(exp_checkpoints_dir, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=exp_checkpoints_dir,
        filename=f"{run_name}-{{epoch:02d}}-{{val_iou:.3f}}",
        save_top_k=1,
        monitor="val_iou",
        mode="max"
    )

    early_stop_callback = EarlyStopping(
        monitor="val_iou",
        min_delta=0.001,
        patience=early_stop_patience,
        verbose=False,
        mode="max"
    )

    if metrics_file:
        out_metrics = metrics_file
    else:
        out_metrics = os.path.join("experiments", f"metrics_{exp_tag}.json")
    os.makedirs(os.path.dirname(out_metrics) or ".", exist_ok=True)

    resource_monitor = ResourceMonitorCallback(output_file=out_metrics)

    num_train_batches = max(1, (cfg.TRAIN_SAMPLES + cfg.BATCH_SIZE - 1) // cfg.BATCH_SIZE)
    log_steps = max(1, min(10, num_train_batches))

    trainer = L.Trainer(
        max_epochs=cfg.MAX_EPOCHS,
        accelerator="auto",
        devices=1,
        callbacks=[checkpoint_callback, early_stop_callback, resource_monitor],
        precision="16-mixed",
        logger=pcb_logger,
        log_every_n_steps=log_steps,
    )

    print(f"\n{'='*60}")
    print(f"Starting Guided Training [MODE: {mode.upper()}]")
    print(f"Preset: '{cfg.ACTIVE_EXPERIMENT}' ({cfg.IN_CHANNELS} channels: {cfg.ACTIVE_CHANNELS})")
    print(f"Train samples: {cfg.TRAIN_SAMPLES}, Loss beta: {loss_beta}")
    print(f"{'='*60}\n")

    try:
        trainer.fit(model)
    except KeyboardInterrupt:
        print("\n[!] Training manually stopped by user (Ctrl+C).")
        resource_monitor.on_train_end(trainer, model)

    if checkpoint_callback.best_model_path:
        print(f"Best model checkpoint: {checkpoint_callback.best_model_path}")
    return model, trainer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PCB defect segmentation with Attention Gating or Heuristic Loss")
    parser.add_argument(
        "--mode",
        type=str,
        default="attention",
        choices=["attention", "loss_weight", "both", "baseline"],
        help="Training mode: attention, loss_weight, both, baseline (default: attention)",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default="exp_3ch_diff_lca",
        choices=list(cfg.EXPERIMENT_PRESETS.keys()),
        help=f"Experiment preset to run. Default: exp_3ch_diff_lca",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=3.0,
        help="Loss weighting factor beta for suspicious regions (default: 3.0)",
    )
    parser.add_argument(
        "--train-samples", "-ts",
        type=int,
        default=None,
        help="Number of training samples (e.g. 50, 250)",
    )
    parser.add_argument(
        "--val-samples", "-vs",
        type=int,
        default=None,
        help="Number of validation samples (default: 250)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )

    args = parser.parse_args()

    cfg.set_active_experiment(args.preset)
    os.environ["PCB_ACTIVE_EXPERIMENT"] = args.preset

    if args.train_samples is not None:
        cfg.TRAIN_SAMPLES = args.train_samples
    if args.val_samples is not None:
        cfg.VAL_SAMPLES = args.val_samples
    if args.epochs is not None:
        cfg.MAX_EPOCHS = args.epochs
    if args.seed is not None:
        cfg.set_seed(args.seed)
        L.seed_everything(args.seed, workers=True)

    train_guided(
        mode=args.mode,
        loss_beta=args.beta,
    )
