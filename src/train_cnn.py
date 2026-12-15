import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2
from tqdm import tqdm


class DeepfakeManifestDataset(Dataset):
    """Loads cropped face images and binary labels (0=real, 1=fake) from manifest."""

    def __init__(self, df: pd.DataFrame, transform=None) -> None:
        clean_df = df.reset_index(drop=True)
        self.paths = clean_df["img_path"].tolist()
        self.labels = clean_df["label"].astype("float32").tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        with Image.open(self.paths[idx]) as raw:
            img = raw.convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, label


class RandomDownscaleUpscale(nn.Module):
    """Simulate low-resolution webcam/social-media faces via random downscale then upscale."""

    def __init__(
        self,
        min_size: int = 64,
        max_size: int = 160,
        out_size: int = 224,
        p: float = 0.40,
    ) -> None:
        super().__init__()
        self.min_size = min_size
        self.max_size = max_size
        self.out_size = out_size
        self.p = p

    def forward(self, img):
        if random.random() >= self.p:
            return img
        s = random.randint(self.min_size, self.max_size)
        down = v2.functional.resize(
            img, [s, s], interpolation=v2.InterpolationMode.BILINEAR, antialias=True
        )
        return v2.functional.resize(
            down,
            [self.out_size, self.out_size],
            interpolation=v2.InterpolationMode.BILINEAR,
            antialias=True,
        )


def resolve_model_norm(model: nn.Module) -> tuple[list[float], list[float]]:
    """Read exact expected input mean and std from a timm model's pretrained config."""
    cfg = timm.data.resolve_model_data_config(model)
    return [float(x) for x in cfg["mean"]], [float(x) for x in cfg["std"]]


def build_transforms(
    is_train: bool,
    mean: tuple[float, ...] | list[float] = (0.485, 0.456, 0.406),
    std: tuple[float, ...] | list[float] = (0.229, 0.224, 0.225),
) -> v2.Compose:
    """Build v2 transforms dynamically matching the target backbone normalization."""
    steps: list = [v2.ToImage(), v2.Resize((224, 224), antialias=True)]
    if is_train:
        steps.extend([
            v2.RandomApply(
                [
                    v2.RandomResizedCrop(
                        (224, 224),
                        scale=(0.82, 1.0),
                        ratio=(0.95, 1.05),
                        antialias=True,
                    )
                ],
                p=0.50,
            ),
            RandomDownscaleUpscale(min_size=64, max_size=160, out_size=224, p=0.40),
            v2.RandomHorizontalFlip(p=0.50),
            v2.RandomApply([v2.JPEG(quality=(40, 95))], p=0.45),
            v2.RandomApply(
                [
                    v2.RandomChoice([
                        v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
                        v2.GaussianBlur(kernel_size=5, sigma=(0.5, 2.0)),
                    ])
                ],
                p=0.30,
            ),
            v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        ])
    steps.extend([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=list(mean), std=list(std)),
    ])
    return v2.Compose(steps)


def build_domain_sampler(train_df: pd.DataFrame) -> WeightedRandomSampler:
    """Balance sampling 1:1 Real/Fake inside each available dataset source."""
    preferred_source_shares = {
        "ff_c23": 0.42,
        "stylegan_140k": 0.30,
        "wild_deepfake": 0.14,
        "openfake": 0.14,
    }
    present_sources = sorted(train_df["source"].astype(str).unique())
    raw_shares = {
        src: preferred_source_shares.get(src, 1.0 / max(1, len(present_sources)))
        for src in present_sources
    }
    total_share = sum(raw_shares.values())
    norm_source_shares = {k: v / total_share for k, v in raw_shares.items()}

    counts = train_df.groupby(["source", "label"]).size().to_dict()
    target_bucket_shares: dict[tuple[str, int], float] = {}
    for src in present_sources:
        present_labels = [lbl for lbl in (0, 1) if (src, lbl) in counts]
        per_cls_share = norm_source_shares[src] / len(present_labels)
        for lbl in present_labels:
            target_bucket_shares[(src, lbl)] = per_cls_share

    weights = [
        target_bucket_shares[(str(src), int(lbl))] / counts[(str(src), int(lbl))]
        for src, lbl in zip(train_df["source"], train_df["label"])
    ]
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(train_df),
        replacement=True,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze backbone while keeping classifier trainable, or unfreeze everything."""
    for param in model.parameters():
        param.requires_grad = trainable
    if not trainable:
        for param in model.get_classifier().parameters():
            param.requires_grad = True


def compute_optimal_threshold(
    y_true: list[float] | np.ndarray,
    y_prob: list[float] | np.ndarray,
) -> tuple[float, float]:
    """Find Youden's-J optimal cutoff (TPR - FPR) strictly on validation probabilities."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    if len(np.unique(yt)) < 2:
        return 0.50, 0.0

    best_th = 0.50
    best_j = -1.0
    pos = yt == 1
    neg = yt == 0
    for th in np.linspace(0.15, 0.85, 71):
        pred = yp >= th
        tpr = float(pred[pos].mean())
        fpr = float(pred[neg].mean())
        j = tpr - fpr
        if (j > best_j + 1e-6) or (abs(j - best_j) <= 1e-6 and abs(th - 0.50) < abs(best_th - 0.50)):
            best_j = j
            best_th = float(th)
    return round(best_th, 3), round(best_j, 4)


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    label_smoothing: float = 0.05,
    return_preds: bool = False,
):
    """Run one train/val pass with optional label smoothing while computing hard-label metrics."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_probs: list[float] = []
    all_labels: list[float] = []

    with torch.set_grad_enabled(is_train):
        for imgs, lbls in tqdm(loader, desc="Train" if is_train else "Val  ", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)
            targets = (
                lbls * (1.0 - 2.0 * label_smoothing) + label_smoothing
                if is_train and label_smoothing > 0.0
                else lbls
            )

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs).squeeze(1)
                loss = criterion(logits, targets)

            if is_train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            probs = torch.sigmoid(logits.detach()).float().cpu().tolist()
            all_probs.extend(probs)
            all_labels.extend(lbls.cpu().tolist())

    avg_loss = float(total_loss / len(loader.dataset))
    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    acc = float(accuracy_score(all_labels, preds))
    auc = float(roc_auc_score(all_labels, all_probs)) if len(set(all_labels)) > 1 else 0.0
    if return_preds:
        return avg_loss, acc, auc, all_probs, all_labels
    return avg_loss, acc, auc


def train_detector(
    manifest_path: str | Path = "data/processed_v2/manifest_v2.csv",
    checkpoint_path: str | Path = "weights/convnext_tiny_deepfake_v2.pt",
    history_path: str | Path = "reports/cnn_v2_training_history.csv",
    model_name: str = "convnext_tiny.in12k_ft_in1k",
    batch_size: int = 64,
    num_workers: int = 4,
    warmup_epochs: int = 1,
    finetune_epochs: int = 6,
    warmup_lr: float = 1e-3,
    finetune_lr: float = 1e-4,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
    seed: int = 42,
) -> Path:
    """Two-stage deepfake fine-tuning for ConvNeXt or ViT backbones with val calibration."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    gpu_info = f" ({torch.cuda.get_device_name(0)})" if use_cuda else ""
    print(f"Using device: {device}{gpu_info} | backbone: {model_name}")

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError(f"Expected non-empty train and val splits in {manifest_path}")

    print(f"Loaded manifest | Train: {len(train_df):,} crops | Val: {len(val_df):,} crops")

    model = timm.create_model(model_name, pretrained=True, num_classes=1).to(device)
    mean, std = resolve_model_norm(model)
    print(f"Resolved normalization -> mean={mean}, std={std}")

    train_ds = DeepfakeManifestDataset(
        train_df, transform=build_transforms(is_train=True, mean=mean, std=std)
    )
    val_ds = DeepfakeManifestDataset(
        val_df, transform=build_transforms(is_train=False, mean=mean, std=std)
    )
    sampler = build_domain_sampler(train_df)

    persist = num_workers > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=persist,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_cuda,
        persistent_workers=persist,
    )

    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    history_path = Path(history_path)
    history_path.parent.mkdir(parents=True, exist_ok=True)

    total_epochs = warmup_epochs + finetune_epochs
    best_val_auc = -1.0
    history: list[dict[str, float | int | str]] = []
    global_epoch = 0

    stages = [
        ("warmup", warmup_epochs, warmup_lr, False),
        ("finetune", finetune_epochs, finetune_lr, True),
    ]

    for stage_name, stage_epochs, lr, unfreeze_backbone in stages:
        if stage_epochs <= 0:
            continue
        set_backbone_trainable(model, trainable=unfreeze_backbone)
        params = [p for p in model.parameters() if p.requires_grad]
        trainable_count = sum(p.numel() for p in params)
        print(
            f"\n--- Stage: {stage_name} | epochs={stage_epochs} | lr={lr:.1e} "
            f"| trainable_params={trainable_count:,} ---"
        )
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=stage_epochs, eta_min=1e-6
            )
            if unfreeze_backbone
            else None
        )

        for _ in range(stage_epochs):
            global_epoch += 1
            epoch_start = time.perf_counter()
            current_lr = optimizer.param_groups[0]["lr"]

            train_loss, train_acc, train_auc = run_one_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer=optimizer,
                scaler=scaler,
                label_smoothing=label_smoothing,
            )
            val_loss, val_acc, val_auc = run_one_epoch(
                model, val_loader, criterion, device, label_smoothing=0.0
            )
            if scheduler is not None:
                scheduler.step()

            elapsed = time.perf_counter() - epoch_start
            is_best = val_auc > best_val_auc
            if is_best:
                best_val_auc = val_auc
                torch.save(
                    {
                        "model_name": model_name,
                        "model_state_dict": model.state_dict(),
                        "mean": mean,
                        "std": std,
                        "label_smoothing": label_smoothing,
                        "val_auc": val_auc,
                        "val_acc": val_acc,
                        "val_loss": val_loss,
                        "epoch": global_epoch,
                        "stage": stage_name,
                        "seed": seed,
                    },
                    checkpoint_path,
                )

            history.append(
                {
                    "epoch": global_epoch,
                    "stage": stage_name,
                    "lr": current_lr,
                    "train_loss": round(train_loss, 5),
                    "train_acc": round(train_acc, 5),
                    "train_auc": round(train_auc, 5),
                    "val_loss": round(val_loss, 5),
                    "val_acc": round(val_acc, 5),
                    "val_auc": round(val_auc, 5),
                    "elapsed_sec": round(elapsed, 2),
                }
            )
            pd.DataFrame(history).to_csv(history_path, index=False)

            best_tag = "  <-- BEST SAVED" if is_best else ""
            print(
                f"Epoch {global_epoch}/{total_epochs} [{stage_name}] "
                f"lr={current_lr:.2e} | "
                f"Train loss={train_loss:.4f} acc={train_acc:.4f} auc={train_auc:.4f} | "
                f"Val loss={val_loss:.4f} acc={val_acc:.4f} auc={val_auc:.4f} | "
                f"{elapsed:.1f}s{best_tag}"
            )

    # Calibrate Youden's-J decision threshold strictly on best checkpoint's val predictions
    best_ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])
    _, _, _, val_probs, val_labels = run_one_epoch(
        model, val_loader, criterion, device, label_smoothing=0.0, return_preds=True
    )
    opt_th, best_j = compute_optimal_threshold(val_labels, val_probs)
    best_ckpt["optimal_threshold"] = opt_th
    best_ckpt["val_youden_j"] = best_j
    torch.save(best_ckpt, checkpoint_path)

    print(
        f"\nTraining complete! Best Val AUC: {best_val_auc:.4f} "
        f"| Val-calibrated threshold: {opt_th:.3f} (J={best_j:.4f}) -> {checkpoint_path}"
    )
    return checkpoint_path


def train_convnext(**kwargs) -> Path:
    return train_detector(**kwargs)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train deepfake detector backbone on Dataset v2")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed_v2/manifest_v2.csv"))
    parser.add_argument("--model-name", type=str, default="convnext_tiny.in12k_ft_in1k")
    parser.add_argument("--checkpoint-out", type=Path, default=Path("weights/convnext_tiny_deepfake_v2.pt"))
    parser.add_argument("--history-out", type=Path, default=Path("reports/cnn_v2_training_history.csv"))
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--finetune-epochs", type=int, default=6)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_detector(
        manifest_path=args.manifest,
        checkpoint_path=args.checkpoint_out,
        history_path=args.history_out,
        model_name=args.model_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        warmup_epochs=args.warmup_epochs,
        finetune_epochs=args.finetune_epochs,
        label_smoothing=args.label_smoothing,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
