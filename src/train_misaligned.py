import os
import sys
import argparse
import datetime
import random
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, EarlyStopping, TQDMProgressBar
from lightning.pytorch.loggers import TensorBoardLogger
import segmentation_models_pytorch as smp
import torchmetrics

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import config as cfg
from model_setup import create_unet_model, get_train_augmentations
from image_processing.input_builder import prepare_multichannel_input
from image_processing.misalignment_utils import apply_misalignment
from datasets import DeepPCBDataset


# MARK: Cache Worker Function
def _process_cache_task(task_args: tuple) -> None:
    """
    Computes a single multichannel input tensor and corresponding mask under misalignment,
    saving both to disk as compact uint8 .npy arrays.
    """
    img_path, mask_path, sample, channel_names, dx, dy, angle_deg, lca_search_range = task_args
    if os.path.exists(img_path) and os.path.exists(mask_path):
        return

    test_img = cv2.imread(sample["test_path"], cv2.IMREAD_GRAYSCALE)
    ref_img = cv2.imread(sample["temp_path"], cv2.IMREAD_GRAYSCALE)

    if sample.get("mask_path") and os.path.exists(sample["mask_path"]):
        mask_img = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
        mask_img = cv2.resize(mask_img, cfg.IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)
    else:
        mask_img = np.zeros(cfg.IMAGE_SIZE, dtype=np.uint8)

    test_img = cv2.resize(test_img, cfg.IMAGE_SIZE)
    ref_img = cv2.resize(ref_img, cfg.IMAGE_SIZE)

    # Apply relative misalignment if specified
    if dx != 0.0 or dy != 0.0 or angle_deg != 0.0:
        test_img, mask_img = apply_misalignment(
            test_img,
            mask=mask_img,
            dx=dx,
            dy=dy,
            angle_deg=angle_deg,
            img_interpolation=cv2.INTER_NEAREST,
        )

    # Compute multichannel tensor for target preset
    combined_np = prepare_multichannel_input(
        test_img,
        ref_img,
        size=cfg.IMAGE_SIZE,
        channel_names=channel_names,
        lca_search_range=lca_search_range,
    )

    # Convert to uint8 to save 4x disk space and ensure blazing-fast reading
    img_uint8 = (np.clip(combined_np, 0.0, 1.0) * 255.0).astype(np.uint8)
    mask_uint8 = mask_img.astype(np.uint8)

    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    np.save(img_path, img_uint8)
    np.save(mask_path, mask_uint8)


# MARK: Cache Precomputation
def ensure_misaligned_cache(
    tr_samples: list[dict],
    va_samples: list[dict],
    channel_names: list[str],
    cache_dir: Path,
    max_shift: float = 2.5,
    max_rot: float = 0.5,
    num_variants: int = 3,
    seed: int = 42,
    num_threads: int = 8,
) -> None:
    """
    Precomputes and verifies the disk cache for train and dual-validation sets.
    Subsequent runs or resumed training load instantly in sub-milliseconds.
    """
    os.makedirs(cache_dir, exist_ok=True)
    tasks = []
    rng = random.Random(seed)

    # 1. Train tasks (num_variants per sample: variant 0 is aligned baseline, others are stochastic shifts)
    for idx, s in enumerate(tr_samples):
        for v in range(num_variants):
            img_path = str(cache_dir / f"train_{idx:05d}_v{v}_img.npy")
            mask_path = str(cache_dir / f"train_{idx:05d}_v{v}_mask.npy")
            if v == 0:
                dx, dy, angle = 0.0, 0.0, 0.0
            else:
                dx = rng.uniform(-max_shift, max_shift)
                dy = rng.uniform(-max_shift, max_shift)
                angle = rng.uniform(-max_rot, max_rot)
            tasks.append((img_path, mask_path, s, channel_names, dx, dy, angle, 2))

    # 2. Validation aligned tasks (dx=0, dy=0, angle=0)
    for idx, s in enumerate(va_samples):
        img_path = str(cache_dir / f"val_aligned_{idx:05d}_img.npy")
        mask_path = str(cache_dir / f"val_aligned_{idx:05d}_mask.npy")
        tasks.append((img_path, mask_path, s, channel_names, 0.0, 0.0, 0.0, 2))

    # 3. Validation misaligned tasks (deterministic conveyor shift)
    for idx, s in enumerate(va_samples):
        img_path = str(cache_dir / f"val_misaligned_{idx:05d}_img.npy")
        mask_path = str(cache_dir / f"val_misaligned_{idx:05d}_mask.npy")
        dx = max_shift * 0.8
        dy = max_shift * 0.4
        angle = 0.3
        tasks.append((img_path, mask_path, s, channel_names, dx, dy, angle, 2))

    missing_tasks = [t for t in tasks if not (os.path.exists(t[0]) and os.path.exists(t[1]))]

    if missing_tasks:
        threads = min(num_threads, os.cpu_count() or 4)
        print(f"[*] Precomputing {len(missing_tasks)} / {len(tasks)} feature tensors using {threads} threads...")
        with ThreadPoolExecutor(max_workers=threads) as executor:
            list(tqdm(executor.map(_process_cache_task, missing_tasks), total=len(missing_tasks), desc="Precomputing cache"))
        print(f"[OK] Cache ready: {len(tasks)} tensors cached in '{cache_dir}'.")
    else:
        print(f"[OK] Cache verified: all {len(tasks)} tensors already exist in '{cache_dir}'. Skipping generation.")


# MARK: MisalignedDeepPCBDataset
class MisalignedDeepPCBDataset(Dataset):
    """
    Fast dataset loader backed by precomputed .npy tensor cache.
    Applies on-the-fly geometric augmentations (flips, rotations, scaling) on top of cached features.
    """
    def __init__(
        self,
        samples: list[dict],
        channel_names: list[str],
        stage: str = "train",
        cache_dir: Path = None,
        num_variants: int = 3,
        transform=None,
    ):
        self.samples = samples
        self.channel_names = channel_names
        self.stage = stage
        self.cache_dir = cache_dir
        self.num_variants = num_variants
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self.stage == "train":
            v = random.randint(0, self.num_variants - 1)
            img_path = self.cache_dir / f"train_{idx:05d}_v{v}_img.npy"
            mask_path = self.cache_dir / f"train_{idx:05d}_v{v}_mask.npy"
        elif self.stage == "val_aligned":
            img_path = self.cache_dir / f"val_aligned_{idx:05d}_img.npy"
            mask_path = self.cache_dir / f"val_aligned_{idx:05d}_mask.npy"
        elif self.stage == "val_misaligned":
            img_path = self.cache_dir / f"val_misaligned_{idx:05d}_img.npy"
            mask_path = self.cache_dir / f"val_misaligned_{idx:05d}_mask.npy"
        else:
            raise ValueError(f"Unsupported dataset stage: {self.stage}")

        # Fast loading from disk (<1ms)
        data_uint8 = np.load(img_path)
        combined_np = data_uint8.astype(np.float32) / 255.0
        mask_img = np.load(mask_path)

        # Apply spatial augmentations (train only)
        if self.transform:
            augmented = self.transform(image=combined_np, mask=mask_img)
            combined_np = augmented["image"]
            mask_img = augmented["mask"]

        image_tensor = torch.from_numpy(combined_np).float().permute(2, 0, 1)
        mask_tensor = torch.from_numpy(mask_img).long()

        return image_tensor, mask_tensor


# MARK: MisalignedProgressBar
class MisalignedProgressBar(TQDMProgressBar):
    """Compact progress bar showing dual validation metrics side-by-side."""
    def get_metrics(self, trainer, pl_module):
        items = super().get_metrics(trainer, pl_module)
        items.pop("v_num", None)
        items.pop("gpu_allocated_gb", None)
        items.pop("gpu_reserved_gb", None)

        name_map = {
            "train_loss_step": "loss",
            "train_loss_epoch": "tr_loss",
            "train_iou": "tr_iou",
            "val_aligned": "v_align",
            "val_misaligned": "v_mis",
            "val_gap": "gap",
            "val_composite": "v_comp",
        }

        if "train_loss_step" in items and "train_loss_epoch" in items:
            items.pop("train_loss_epoch", None)

        renamed = {}
        for k, v in items.items():
            short = name_map.get(k, k)
            renamed[short] = v
        return renamed


# MARK: MisalignedPCBModel
class MisalignedPCBModel(L.LightningModule):
    """
    Lightning module for training and dual-validation (aligned vs misaligned) evaluation.
    """
    def __init__(
        self,
        experiment_name: str,
        channel_names: list[str],
        encoder_name: str = "resnet18",
        lr: float = 1e-4,
        lr_patience: int = 25,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.experiment_name = experiment_name
        self.channel_names = channel_names
        self.in_channels = len(channel_names)
        self.encoder_name = encoder_name
        self.lr = lr
        self.lr_patience = lr_patience
        self.num_classes = len(cfg.DEFECT_CLASSES)

        self.model = create_unet_model(in_channels=self.in_channels, encoder_name=self.encoder_name)
        self.loss_fn = smp.losses.DiceLoss(mode="multiclass", from_logits=True)

        self.train_iou = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)
        self.val_iou_aligned = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)
        self.val_iou_misaligned = torchmetrics.JaccardIndex(task="multiclass", num_classes=self.num_classes)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        images, masks = batch
        outputs = self(images)
        loss = self.loss_fn(outputs, masks)

        preds = torch.argmax(outputs, dim=1)
        iou = self.train_iou(preds, masks)

        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        self.log("train_iou", iou, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def on_validation_epoch_start(self):
        self.val_iou_aligned.reset()
        self.val_iou_misaligned.reset()

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        images, masks = batch
        outputs = self(images)
        loss = self.loss_fn(outputs, masks)
        preds = torch.argmax(outputs, dim=1)

        if dataloader_idx == 0:
            self.val_iou_aligned.update(preds, masks)
            self.log("val_loss_aligned", loss, on_step=False, on_epoch=True)
        else:
            self.val_iou_misaligned.update(preds, masks)
            self.log("val_loss_misaligned", loss, on_step=False, on_epoch=True)

    def on_validation_epoch_end(self):
        aligned_score = self.val_iou_aligned.compute()
        misaligned_score = self.val_iou_misaligned.compute()
        gap = aligned_score - misaligned_score
        composite_score = (aligned_score + misaligned_score) / 2.0

        self.log("val_aligned", aligned_score, prog_bar=True)
        self.log("val_misaligned", misaligned_score, prog_bar=True)
        self.log("val_gap", gap, prog_bar=True)
        self.log("val_composite", composite_score, prog_bar=True)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=self.lr_patience, min_lr=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_composite",
            },
        }


# MARK: Train Function
def train_misaligned(
    experiment: str = "exp_4ch_lca_diff",
    train_samples: int = 250,
    val_samples: int = 100,
    max_shift: float = 2.5,
    max_rot: float = 0.5,
    num_shift_variants: int = 3,
    epochs: int = 100,
    batch_size: int = 8,
    lr: float = 1e-4,
    encoder_name: str = "resnet18",
    seed: int = 42,
    num_workers: int = 4,
    num_cache_threads: int = 8,
):
    # Set seeds
    L.seed_everything(seed, workers=True)
    torch.set_float32_matmul_precision("medium")

    channel_names = cfg.EXPERIMENT_PRESETS.get(experiment)
    if channel_names is None:
        raise ValueError(f"Unknown experiment preset '{experiment}'. Available: {list(cfg.EXPERIMENT_PRESETS.keys())}")

    print("=" * 75)
    print(f"[*] MISALIGNMENT ROBUSTNESS TRAINING: '{experiment}'")
    print(f"Channels ({len(channel_names)}): {channel_names}")
    print(f"Encoder: {encoder_name} | Max Shift: +/-{max_shift}px | Max Rot: +/-{max_rot} deg")
    print(f"Shift Variants: {num_shift_variants} | Train: {train_samples}, Val: {val_samples} | Epochs: {epochs} | Batch: {batch_size}")
    print("=" * 75)

    # 1. Discover dataset samples
    full_ds = DeepPCBDataset(root_dir=cfg.DeepPCB_DIR, stage="train")
    all_samples = full_ds.samples

    if len(all_samples) < (train_samples + val_samples):
        raise ValueError(f"Requested {train_samples + val_samples} samples, but dataset only has {len(all_samples)}.")

    # Deterministic split
    rng = random.Random(seed)
    shuffled_samples = list(all_samples)
    rng.shuffle(shuffled_samples)

    tr_samples = shuffled_samples[:train_samples]
    va_samples = shuffled_samples[train_samples : train_samples + val_samples]

    # 2. Ensure precomputed cache on disk
    cache_dir = Path(cfg.CACHE_DIR) / "misaligned" / f"{experiment}_shift{max_shift}_rot{max_rot}_s{seed}"
    ensure_misaligned_cache(
        tr_samples=tr_samples,
        va_samples=va_samples,
        channel_names=channel_names,
        cache_dir=cache_dir,
        max_shift=max_shift,
        max_rot=max_rot,
        num_variants=num_shift_variants,
        seed=seed,
        num_threads=num_cache_threads,
    )

    # 3. Build fast cached datasets
    train_transform = get_train_augmentations()

    ds_train = MisalignedDeepPCBDataset(
        samples=tr_samples,
        channel_names=channel_names,
        stage="train",
        cache_dir=cache_dir,
        num_variants=num_shift_variants,
        transform=train_transform,
    )

    ds_val_aligned = MisalignedDeepPCBDataset(
        samples=va_samples,
        channel_names=channel_names,
        stage="val_aligned",
        cache_dir=cache_dir,
        transform=None,
    )

    ds_val_misaligned = MisalignedDeepPCBDataset(
        samples=va_samples,
        channel_names=channel_names,
        stage="val_misaligned",
        cache_dir=cache_dir,
        transform=None,
    )

    loader_train = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    loader_val_aligned = DataLoader(
        ds_val_aligned,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    loader_val_misaligned = DataLoader(
        ds_val_misaligned,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    # 4. Setup Model & Output Directories
    model = MisalignedPCBModel(
        experiment_name=experiment,
        channel_names=channel_names,
        encoder_name=encoder_name,
        lr=lr,
    )

    now_str = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M")
    exp_version = (
        f"misaligned-{now_str}-{experiment}"
        f"_seed={seed}-shift={max_shift}px"
        f"-enc={encoder_name}"
        f"_ic={len(channel_names)}"
        f"_bs={batch_size}"
        f"_lr={lr}"
        f"_ts={train_samples}"
    )

    ckpt_dir = os.path.join("checkpoints", "misaligned", experiment)
    os.makedirs(ckpt_dir, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename=(
            f"{exp_version}"
            f"-epoch={{epoch:02d}}-align={{val_aligned:.3f}}-mis={{val_misaligned:.3f}}"
        ),
        save_top_k=1,
        monitor="val_composite",
        mode="max",
    )

    early_stop_callback = EarlyStopping(
        monitor="val_composite",
        min_delta=0.001,
        patience=40,
        mode="max",
    )

    tb_logger = TensorBoardLogger(
        save_dir="lightning_logs",
        name=f"misaligned_{experiment}",
        version=exp_version,
    )

    progress_bar = MisalignedProgressBar()

    trainer = L.Trainer(
        max_epochs=epochs,
        accelerator="auto",
        devices=1,
        precision="16-mixed",
        logger=tb_logger,
        callbacks=[checkpoint_callback, early_stop_callback, progress_bar],
        log_every_n_steps=max(1, min(10, len(loader_train))),
    )

    print(f"Starting training. Best checkpoint will be saved in: {ckpt_dir}")
    trainer.fit(model, train_dataloaders=loader_train, val_dataloaders=[loader_val_aligned, loader_val_misaligned])

    if checkpoint_callback.best_model_path:
        print(f"\n[OK] Training completed! Best checkpoint: {checkpoint_callback.best_model_path}")
        print(f"Best Composite Validation IoU: {checkpoint_callback.best_model_score:.4f}")
    return checkpoint_callback.best_model_path


# MARK: CLI Entrypoint
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PCB defect segmentation with relative misalignment augmentation.")
    parser.add_argument("--experiment", type=str, default="exp_4ch_lca_diff", choices=list(cfg.EXPERIMENT_PRESETS.keys()),
                        help="Experiment preset to train (e.g. exp_2ch_baseline, exp_4ch_lca_diff, exp_3ch_diff_lca)")
    parser.add_argument("--train_samples", type=int, default=250, help="Number of training samples")
    parser.add_argument("--val_samples", type=int, default=100, help="Number of validation samples")
    parser.add_argument("--max_shift", type=float, default=2.5, help="Maximum translation shift in pixels (e.g. 2.5)")
    parser.add_argument("--max_rot", type=float, default=0.5, help="Maximum rotation in degrees (e.g. 0.5)")
    parser.add_argument("--num_shift_variants", type=int, default=3, help="Number of random shift variants per training sample")
    parser.add_argument("--epochs", type=int, default=100, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--encoder", type=str, default="resnet18", help="Backbone encoder")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_workers", type=int, default=4, help="DataLoader num_workers")
    parser.add_argument("--num_cache_threads", type=int, default=8, help="Worker threads for precomputing feature cache")

    args = parser.parse_args()

    train_misaligned(
        experiment=args.experiment,
        train_samples=args.train_samples,
        val_samples=args.val_samples,
        max_shift=args.max_shift,
        max_rot=args.max_rot,
        num_shift_variants=args.num_shift_variants,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        encoder_name=args.encoder,
        seed=args.seed,
        num_workers=args.num_workers,
        num_cache_threads=args.num_cache_threads,
    )
