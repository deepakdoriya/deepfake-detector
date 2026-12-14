import timm
import time
import torch
import random
import pandas as pd
import torch.nn as nn

from PIL import Image
from tqdm import tqdm
from pathlib import Path
from torchvision.transforms import v2
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler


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
        img = Image.open(self.paths[idx]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return img, label


def build_transforms(is_train: bool) -> v2.Compose:
    """Build v2 transforms; JPEG runs on uint8 image before float32 scaling."""
    steps = [v2.ToImage()]
    if is_train:
        steps.extend([
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([v2.JPEG(quality=(55, 95))], p=0.35),
            v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.25),
            v2.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
        ])
    steps.extend([
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return v2.Compose(steps)


def build_domain_sampler(train_df: pd.DataFrame) -> WeightedRandomSampler:
    """Balance sampling shares across FF++ (66%) and StyleGAN-140k (34%) real/fake."""
    target_shares = {
        ("ff_c23", 0): 0.33,
        ("ff_c23", 1): 0.33,
        ("stylegan_140k", 0): 0.17,
        ("stylegan_140k", 1): 0.17,
    }
    counts = train_df.groupby(["source", "label"]).size().to_dict()
    weights = [
        target_shares[(src, int(lbl))] / counts[(src, int(lbl))]
        for src, lbl in zip(train_df["source"], train_df["label"])
    ]
    return WeightedRandomSampler(
        weights=weights,
        num_samples=len(train_df),
        replacement=True,
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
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


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> tuple[float, float, float]:
    """Run one train or validation pass and return (avg_loss, accuracy, roc_auc)."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_probs: list[float] = []
    all_labels: list[float] = []

    with torch.set_grad_enabled(is_train):
        for imgs, lbls in tqdm(loader, desc="Train" if is_train else "Val  ", leave=False):
            imgs = imgs.to(device, non_blocking=True)
            lbls = lbls.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                logits = model(imgs).squeeze(1)
                loss = criterion(logits, lbls)

            if is_train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * imgs.size(0)
            probs = torch.sigmoid(logits.detach()).cpu().tolist()
            all_probs.extend(probs)
            all_labels.extend(lbls.cpu().tolist())

    avg_loss = total_loss / len(loader.dataset)
    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    acc = accuracy_score(all_labels, preds)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else 0.0
    return avg_loss, acc, auc


def train_convnext(
    manifest_path: str | Path = "data/processed/manifest.csv",
    checkpoint_path: str | Path = "weights/convnext_tiny_deepfake.pt",
    history_path: str | Path = "reports/cnn_training_history.csv",
    model_name: str = "convnext_tiny",
    batch_size: int = 64,
    num_workers: int = 4,
    warmup_epochs: int = 1,
    finetune_epochs: int = 6,
    warmup_lr: float = 1e-3,
    finetune_lr: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
) -> Path:
    """Two-stage ConvNeXt fine-tuning: frozen-backbone head warmup -> full Cosine fine-tune."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    gpu_info = f" ({torch.cuda.get_device_name(0)})" if use_cuda else ""
    print(f"Using device: {device}{gpu_info}")

    df = pd.read_csv(manifest_path)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    if train_df.empty or val_df.empty:
        raise ValueError(f"Expected non-empty train and val splits in {manifest_path}")

    print(f"Loaded manifest | Train: {len(train_df):,} crops | Val: {len(val_df):,} crops")

    train_ds = DeepfakeManifestDataset(train_df, transform=build_transforms(is_train=True))
    val_ds = DeepfakeManifestDataset(val_df, transform=build_transforms(is_train=False))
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

    model = timm.create_model(model_name, pretrained=True, num_classes=1).to(device)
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
                model, train_loader, criterion, device, optimizer=optimizer, scaler=scaler
            )
            val_loss, val_acc, val_auc = run_one_epoch(
                model, val_loader, criterion, device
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

    print(f"\nTraining complete! Best Val AUC: {best_val_auc:.4f} -> {checkpoint_path}")
    return checkpoint_path


if __name__ == "__main__":
    train_convnext()