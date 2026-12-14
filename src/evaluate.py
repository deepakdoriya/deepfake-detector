import argparse
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tqdm import tqdm

from src.face_extractor import FaceExtractor
from src.models.cnn_detector import CNNDeepfakeDetector
from src.models.vit_detector import ViTDeepfakeDetector
from src.video_analyzer import PoolingMode, pool_frame_scores


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute binary classification metrics (1=Fake, 0=Real)."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    auc = (
        float(roc_auc_score(y_true_arr, y_prob_arr))
        if len(np.unique(y_true_arr)) > 1
        else float("nan")
    )
    return {
        "n_samples": int(len(y_true_arr)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "roc_auc": auc,
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def _reencode_jpeg_rgb(rgb: np.ndarray, quality: int | None) -> np.ndarray:
    if quality is None:
        return rgb
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def score_image_paths(
    paths: list[str],
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector,
    chunk_size: int = 128,
    jpeg_quality: int | None = None,
    desc: str = "Scoring crops",
) -> tuple[np.ndarray, np.ndarray]:
    """Stream RGB images from disk and score with both CNN and ViT."""
    cnn_scores: list[float] = []
    vit_scores: list[float] = []

    for start in tqdm(range(0, len(paths), chunk_size), desc=desc, leave=False):
        batch_paths = paths[start : start + chunk_size]
        crops: list[np.ndarray] = []
        for p in batch_paths:
            with Image.open(p) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            crops.append(_reencode_jpeg_rgb(rgb, jpeg_quality))

        cnn_preds = cnn_detector.predict_batch(crops, batch_size=32)
        vit_preds = vit_detector.predict_batch(crops, batch_size=16)
        cnn_scores.extend(p.fake_prob for p in cnn_preds)
        vit_scores.extend(p.fake_prob for p in vit_preds)

    return np.asarray(cnn_scores, dtype=float), np.asarray(vit_scores, dtype=float)


def evaluate_manifest_test(
    manifest_path: Path,
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector,
    cnn_weight: float = 0.65,
    max_samples: int | None = None,
    seed: int = 42,
) -> tuple[dict, pd.DataFrame]:
    """Benchmark CNN, ViT, and Ensemble on the held-out manifest test split."""
    df = pd.read_csv(manifest_path)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    if max_samples is not None and max_samples < len(test_df):
        test_df = (
            test_df.groupby(["source", "label"], group_keys=False)
            .sample(
                frac=max_samples / len(test_df),
                random_state=seed,
            )
            .reset_index(drop=True)
        )

    cnn_probs, vit_probs = score_image_paths(
        test_df["img_path"].tolist(),
        cnn_detector=cnn_detector,
        vit_detector=vit_detector,
        desc="Test split",
    )
    ens_probs = cnn_weight * cnn_probs + (1.0 - cnn_weight) * vit_probs

    out_df = test_df.copy()
    out_df["cnn_fake"] = cnn_probs
    out_df["vit_fake"] = vit_probs
    out_df["ensemble_fake"] = ens_probs

    y_true = out_df["label"].to_numpy(dtype=int)
    results: dict = {
        "overall": {
            "cnn": compute_binary_metrics(y_true, cnn_probs),
            "vit": compute_binary_metrics(y_true, vit_probs),
            "ensemble": compute_binary_metrics(y_true, ens_probs),
        },
        "by_source": {},
        "by_method": {},
    }

    for source, grp in out_df.groupby("source"):
        gy = grp["label"].to_numpy(dtype=int)
        results["by_source"][str(source)] = {
            "cnn": compute_binary_metrics(gy, grp["cnn_fake"].to_numpy()),
            "vit": compute_binary_metrics(gy, grp["vit_fake"].to_numpy()),
            "ensemble": compute_binary_metrics(gy, grp["ensemble_fake"].to_numpy()),
        }

    for method, grp in out_df.groupby("method"):
        gy = grp["label"].to_numpy(dtype=int)
        true_lbl = int(gy[0])
        results["by_method"][str(method)] = {
            "true_label": "Fake" if true_lbl == 1 else "Real",
            "n_samples": int(len(grp)),
            "cnn_acc": float(accuracy_score(gy, (grp["cnn_fake"] >= 0.5).astype(int))),
            "vit_acc": float(accuracy_score(gy, (grp["vit_fake"] >= 0.5).astype(int))),
            "ensemble_acc": float(
                accuracy_score(gy, (grp["ensemble_fake"] >= 0.5).astype(int))
            ),
            "cnn_mean_fake": float(grp["cnn_fake"].mean()),
            "vit_mean_fake": float(grp["vit_fake"].mean()),
            "ensemble_mean_fake": float(grp["ensemble_fake"].mean()),
        }

    return results, out_df


def load_celebdf_test_list(celeb_root: Path) -> list[tuple[Path, int, str]]:
    """Parse List_of_testing_videos.txt and invert raw label (1=Real -> 0=Real, 0=Fake -> 1=Fake)."""
    list_path = celeb_root / "List_of_testing_videos.txt"
    if not list_path.exists():
        raise FileNotFoundError(list_path)

    items: list[tuple[Path, int, str]] = []
    for line in list_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        raw_lbl_str, rel_path = line.split(maxsplit=1)
        # Celeb-DF uses 1 for Real and 0 for Fake; our models use 1 for Fake and 0 for Real
        true_label = 1 - int(raw_lbl_str)
        if "synthesis" in rel_path.lower():
            assert true_label == 1, f"Unexpected label inversion on {line}"
        items.append((celeb_root / rel_path, true_label, rel_path))
    return items


def evaluate_celebdf(
    celeb_root: Path,
    extractor: FaceExtractor,
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector,
    cnn_weight: float = 0.65,
    max_videos: int | None = None,
    seed: int = 42,
) -> tuple[dict, pd.DataFrame]:
    """Evaluate unseen Celeb-DF v2 videos across CNN, ViT, Ensemble, and pooling strategies."""
    items = load_celebdf_test_list(celeb_root)
    if max_videos is not None and max_videos < len(items):
        rng = np.random.default_rng(seed)
        reals = [x for x in items if x[1] == 0]
        fakes = [x for x in items if x[1] == 1]
        half = max_videos // 2
        r_idx = rng.choice(len(reals), size=min(half, len(reals)), replace=False)
        f_idx = rng.choice(len(fakes), size=min(max_videos - len(r_idx), len(fakes)), replace=False)
        items = [reals[i] for i in r_idx] + [fakes[i] for i in f_idx]

    rows: list[dict] = []
    skipped_no_face = 0

    for vid_path, true_label, rel_path in tqdm(items, desc="Celeb-DF v2", leave=False):
        vid = extractor.extract_from_video(vid_path)
        if not vid.faces:
            skipped_no_face += 1
            continue

        crops = [f.crop_rgb for f in vid.faces]
        cnn_preds = cnn_detector.predict_batch(crops, batch_size=32)
        vit_preds = vit_detector.predict_batch(crops, batch_size=16)

        by_frame: dict[int, tuple[list[float], list[float], list[float]]] = defaultdict(
            lambda: ([], [], [])
        )
        for face, cp, vp in zip(vid.faces, cnn_preds, vit_preds):
            f_idx = face.frame_idx if face.frame_idx is not None else -1
            ens = cnn_weight * cp.fake_prob + (1.0 - cnn_weight) * vp.fake_prob
            by_frame[f_idx][0].append(cp.fake_prob)
            by_frame[f_idx][1].append(vp.fake_prob)
            by_frame[f_idx][2].append(ens)

        frame_cnn = [max(v[0]) for v in by_frame.values()]
        frame_vit = [max(v[1]) for v in by_frame.values()]
        frame_ens = [max(v[2]) for v in by_frame.values()]

        row: dict = {
            "rel_path": rel_path,
            "true_label": int(true_label),
            "frames_with_faces": int(vid.frames_with_faces),
            "total_frames_sampled": int(vid.total_frames_sampled),
        }
        pool_modes: tuple[PoolingMode, ...] = ("top_k_mean", "mean", "max")
        for pool in pool_modes:
            row[f"cnn_{pool}"] = pool_frame_scores(frame_cnn, pooling=pool)
            row[f"vit_{pool}"] = pool_frame_scores(frame_vit, pooling=pool)
            row[f"ensemble_{pool}"] = pool_frame_scores(frame_ens, pooling=pool)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    summary: dict = {
        "total_listed": len(items),
        "evaluated_videos": len(out_df),
        "skipped_no_face": skipped_no_face,
        "by_pooling": {},
    }
    if not out_df.empty:
        y_true = out_df["true_label"].to_numpy(dtype=int)
        for pool in ("top_k_mean", "mean", "max"):
            summary["by_pooling"][pool] = {
                "cnn": compute_binary_metrics(y_true, out_df[f"cnn_{pool}"].to_numpy()),
                "vit": compute_binary_metrics(y_true, out_df[f"vit_{pool}"].to_numpy()),
                "ensemble": compute_binary_metrics(y_true, out_df[f"ensemble_{pool}"].to_numpy()),
            }
    return summary, out_df


def evaluate_jpeg_stress(
    test_df: pd.DataFrame,
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector,
    cnn_weight: float = 0.65,
    n_samples: int = 1000,
    qualities: tuple[int | None, ...] = (None, 85, 65, 45),
    seed: int = 42,
) -> dict[str, dict]:
    """Measure robustness drop across increasing JPEG compression levels."""
    if n_samples < len(test_df):
        sample_df = (
            test_df.groupby(["source", "label"], group_keys=False)
            .sample(frac=n_samples / len(test_df), random_state=seed)
            .reset_index(drop=True)
        )
    else:
        sample_df = test_df.reset_index(drop=True)

    paths = sample_df["img_path"].tolist()
    y_true = sample_df["label"].to_numpy(dtype=int)
    stress: dict[str, dict] = {}

    for q in qualities:
        label = "raw_png" if q is None else f"jpeg_q{q}"
        cnn_probs, vit_probs = score_image_paths(
            paths,
            cnn_detector=cnn_detector,
            vit_detector=vit_detector,
            jpeg_quality=q,
            desc=f"Stress ({label})",
        )
        ens_probs = cnn_weight * cnn_probs + (1.0 - cnn_weight) * vit_probs
        stress[label] = {
            "cnn": compute_binary_metrics(y_true, cnn_probs),
            "vit": compute_binary_metrics(y_true, vit_probs),
            "ensemble": compute_binary_metrics(y_true, ens_probs),
        }
    return stress


def format_markdown_report(summary: dict) -> str:
    lines = ["# Deepfake Detector Evaluation Report", ""]
    lines.append(f"- **Ensemble Weight:** `CNN={summary['cnn_weight']:.2f}`, `ViT={1 - summary['cnn_weight']:.2f}`")
    lines.append("")

    # 1. Manifest Test Split Overall & By Source
    mt = summary["manifest_test"]
    lines.append("## 1. Held-Out Manifest Test Split (FF++ & StyleGAN-140k)")
    lines.append("| Subset | Model | Samples | Accuracy | ROC-AUC | F1 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for name, block in [("Overall Test", mt["overall"]), *[(f"Source: {k}", v) for k, v in mt["by_source"].items()]]:
        for m in ("cnn", "vit", "ensemble"):
            d = block[m]
            lines.append(
                f"| {name} | {m.upper()} | {d['n_samples']} | {d['accuracy']:.4f} | {d['roc_auc']:.4f} | {d['f1']:.4f} |"
            )
    lines.append("")

    # 2. Per-method breakdown
    lines.append("## 2. Per-Method Accuracy on Test Split")
    lines.append("| Method | Class | Samples | CNN Acc | ViT Acc | Ensemble Acc |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for method, d in mt["by_method"].items():
        lines.append(
            f"| {method} | {d['true_label']} | {d['n_samples']} | {d['cnn_acc']:.4f} | {d['vit_acc']:.4f} | {d['ensemble_acc']:.4f} |"
        )
    lines.append("")

    # 3. Celeb-DF v2 unseen cross-dataset benchmark
    cd = summary["celeb_df_v2"]
    lines.append("## 3. Unseen Cross-Dataset Benchmark: Celeb-DF v2")
    lines.append(
        f"- **Evaluated:** `{cd['evaluated_videos']}/{cd['total_listed']}` videos "
        f"(`{cd['skipped_no_face']}` skipped with 0 detected faces)"
    )
    if cd["by_pooling"]:
        lines.append("| Pooling | Model | Accuracy | ROC-AUC | F1 | Precision | Recall |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for pool, block in cd["by_pooling"].items():
            for m in ("cnn", "vit", "ensemble"):
                d = block[m]
                lines.append(
                    f"| {pool} | {m.upper()} | {d['accuracy']:.4f} | {d['roc_auc']:.4f} | "
                    f"{d['f1']:.4f} | {d['precision']:.4f} | {d['recall']:.4f} |"
                )
    lines.append("")

    # 4. JPEG compression stress test
    st = summary["jpeg_stress"]
    lines.append("## 4. Social-Media Compression Stress Test (Stratified Test Sample)")
    lines.append("| Compression | Model | Samples | Accuracy | ROC-AUC | F1 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for level, block in st.items():
        for m in ("cnn", "vit", "ensemble"):
            d = block[m]
            lines.append(
                f"| {level} | {m.upper()} | {d['n_samples']} | {d['accuracy']:.4f} | {d['roc_auc']:.4f} | {d['f1']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Deepfake CNN, ViT, and Ensemble")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed/manifest.csv"))
    parser.add_argument("--celeb-root", type=Path, default=Path("data/celeb_df/celeb-df-v2"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--cnn-weight", type=float, default=0.65)
    parser.add_argument("--max-test-crops", type=int, default=None)
    parser.add_argument("--max-celeb-videos", type=int, default=None)
    parser.add_argument("--stress-samples", type=int, default=1000)
    args = parser.parse_args()

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    cnn_detector = CNNDeepfakeDetector()
    vit_detector = ViTDeepfakeDetector()
    extractor = FaceExtractor(max_faces=1)

    try:
        manifest_metrics, test_pred_df = evaluate_manifest_test(
            args.manifest,
            cnn_detector=cnn_detector,
            vit_detector=vit_detector,
            cnn_weight=args.cnn_weight,
            max_samples=args.max_test_crops,
        )
        test_pred_df.to_csv(args.reports_dir / "test_crop_predictions.csv", index=False)

        celeb_metrics, celeb_df = evaluate_celebdf(
            args.celeb_root,
            extractor=extractor,
            cnn_detector=cnn_detector,
            vit_detector=vit_detector,
            cnn_weight=args.cnn_weight,
            max_videos=args.max_celeb_videos,
        )
        celeb_df.to_csv(args.reports_dir / "celebdf_video_predictions.csv", index=False)

        raw_test_df = pd.read_csv(args.manifest)
        raw_test_df = raw_test_df[raw_test_df["split"] == "test"].reset_index(drop=True)
        stress_metrics = evaluate_jpeg_stress(
            raw_test_df,
            cnn_detector=cnn_detector,
            vit_detector=vit_detector,
            cnn_weight=args.cnn_weight,
            n_samples=args.stress_samples,
        )

        summary = {
            "cnn_weight": args.cnn_weight,
            "manifest_test": manifest_metrics,
            "celeb_df_v2": celeb_metrics,
            "jpeg_stress": stress_metrics,
        }
        (args.reports_dir / "evaluation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        md_report = format_markdown_report(summary)
        (args.reports_dir / "evaluation_report.md").write_text(md_report, encoding="utf-8")
        print("\n" + md_report)
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
