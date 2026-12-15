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
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "roc_auc": auc,
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else float("nan"),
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
        return np.array(im.convert("RGB"), dtype=np.uint8, copy=True)


def score_image_paths(
    paths: list[str],
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector | None,
    chunk_size: int = 128,
    jpeg_quality: int | None = None,
    desc: str = "Scoring crops",
) -> tuple[np.ndarray, np.ndarray | None]:
    """Stream RGB images from disk and score with CNN and optional ViT."""
    cnn_scores: list[float] = []
    vit_scores: list[float] = []

    for start in tqdm(range(0, len(paths), chunk_size), desc=desc, leave=False):
        batch_paths = paths[start : start + chunk_size]
        crops: list[np.ndarray] = []
        for p in batch_paths:
            with Image.open(p) as im:
                rgb = np.array(im.convert("RGB"), dtype=np.uint8, copy=True)
            crops.append(_reencode_jpeg_rgb(rgb, jpeg_quality))

        cnn_preds = cnn_detector.predict_batch(crops, batch_size=32)
        cnn_scores.extend(p.fake_prob for p in cnn_preds)

        if vit_detector is not None:
            vit_preds = vit_detector.predict_batch(crops, batch_size=16)
            vit_scores.extend(p.fake_prob for p in vit_preds)

    cnn_arr = np.asarray(cnn_scores, dtype=float)
    vit_arr = np.asarray(vit_scores, dtype=float) if vit_detector is not None else None
    return cnn_arr, vit_arr


def _score_models_dict(
    y_true: np.ndarray,
    cnn_probs: np.ndarray,
    vit_probs: np.ndarray | None,
    ens_probs: np.ndarray | None,
    thresholds: dict[str, float],
) -> dict:
    out: dict = {"cnn": compute_binary_metrics(y_true, cnn_probs, threshold=thresholds["cnn"])}
    if vit_probs is not None:
        out["vit"] = compute_binary_metrics(y_true, vit_probs, threshold=thresholds["vit"])
    if ens_probs is not None:
        out["ensemble"] = compute_binary_metrics(
            y_true, ens_probs, threshold=thresholds["ensemble"]
        )
    return out


def evaluate_manifest_test(
    manifest_path: Path,
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector | None,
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
            .sample(frac=max_samples / len(test_df), random_state=seed)
            .reset_index(drop=True)
        )

    cnn_probs, vit_probs = score_image_paths(
        test_df["img_path"].tolist(),
        cnn_detector=cnn_detector,
        vit_detector=vit_detector,
        desc="Test split",
    )
    ens_probs = (
        cnn_weight * cnn_probs + (1.0 - cnn_weight) * vit_probs
        if vit_probs is not None
        else None
    )

    out_df = test_df.copy()
    out_df["cnn_fake"] = cnn_probs
    if vit_probs is not None:
        out_df["vit_fake"] = vit_probs
    if ens_probs is not None:
        out_df["ensemble_fake"] = ens_probs

    cal_th = {
        "cnn": cnn_detector.default_threshold,
        "vit": vit_detector.default_threshold if vit_detector is not None else 0.50,
        "ensemble": (
            cnn_weight * cnn_detector.default_threshold
            + (1.0 - cnn_weight) * vit_detector.default_threshold
            if vit_detector is not None
            else cnn_detector.default_threshold
        ),
    }
    fixed_th = {"cnn": 0.50, "vit": 0.50, "ensemble": 0.50}

    y_true = out_df["label"].to_numpy(dtype=int)
    results: dict = {
        "thresholds": {"fixed": fixed_th, "calibrated": cal_th},
        "overall_fixed_0.5": _score_models_dict(y_true, cnn_probs, vit_probs, ens_probs, fixed_th),
        "overall_calibrated": _score_models_dict(y_true, cnn_probs, vit_probs, ens_probs, cal_th),
        "by_source_calibrated": {},
        "by_method_calibrated": {},
        "wilddeepfake_clip_level": {},
    }

    for source, grp in out_df.groupby("source"):
        gy = grp["label"].to_numpy(dtype=int)
        results["by_source_calibrated"][str(source)] = _score_models_dict(
            gy,
            grp["cnn_fake"].to_numpy(),
            grp["vit_fake"].to_numpy() if "vit_fake" in grp else None,
            grp["ensemble_fake"].to_numpy() if "ensemble_fake" in grp else None,
            cal_th,
        )

    for method, grp in out_df.groupby("method"):
        gy = grp["label"].to_numpy(dtype=int)
        true_lbl = int(gy[0])
        row_info = {
            "true_label": "Fake" if true_lbl == 1 else "Real",
            "n_samples": int(len(grp)),
            "cnn_acc": float(accuracy_score(gy, (grp["cnn_fake"] >= cal_th["cnn"]).astype(int))),
            "cnn_mean_fake": float(grp["cnn_fake"].mean()),
        }
        if "vit_fake" in grp:
            row_info["vit_acc"] = float(
                accuracy_score(gy, (grp["vit_fake"] >= cal_th["vit"]).astype(int))
            )
            row_info["vit_mean_fake"] = float(grp["vit_fake"].mean())
        if "ensemble_fake" in grp:
            row_info["ensemble_acc"] = float(
                accuracy_score(gy, (grp["ensemble_fake"] >= cal_th["ensemble"]).astype(int))
            )
            row_info["ensemble_mean_fake"] = float(grp["ensemble_fake"].mean())
        results["by_method_calibrated"][str(method)] = row_info

    # Clip-level aggregation for WildDeepfake test clips
    wd_df = out_df[out_df["source"] == "wild_deepfake"]
    if not wd_df.empty:
        agg_dict: dict = {"label": "first", "cnn_fake": "mean"}
        if "vit_fake" in wd_df:
            agg_dict["vit_fake"] = "mean"
        if "ensemble_fake" in wd_df:
            agg_dict["ensemble_fake"] = "mean"
        clip_df = wd_df.groupby("group_id", as_index=False).agg(agg_dict)
        cy = clip_df["label"].to_numpy(dtype=int)
        results["wilddeepfake_clip_level"] = {
            "fixed_0.5": _score_models_dict(
                cy,
                clip_df["cnn_fake"].to_numpy(),
                clip_df["vit_fake"].to_numpy() if "vit_fake" in clip_df else None,
                clip_df["ensemble_fake"].to_numpy() if "ensemble_fake" in clip_df else None,
                fixed_th,
            ),
            "calibrated": _score_models_dict(
                cy,
                clip_df["cnn_fake"].to_numpy(),
                clip_df["vit_fake"].to_numpy() if "vit_fake" in clip_df else None,
                clip_df["ensemble_fake"].to_numpy() if "ensemble_fake" in clip_df else None,
                cal_th,
            ),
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
        true_label = 1 - int(raw_lbl_str)
        if "synthesis" in rel_path.lower():
            assert true_label == 1, f"Unexpected label inversion on {line}"
        items.append((celeb_root / rel_path, true_label, rel_path))
    return items


def evaluate_celebdf(
    celeb_root: Path,
    extractor: FaceExtractor,
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector | None,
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
        vit_preds = (
            vit_detector.predict_batch(crops, batch_size=16) if vit_detector is not None else None
        )

        by_frame: dict[int, tuple[list[float], list[float], list[float]]] = defaultdict(
            lambda: ([], [], [])
        )
        for idx_crop, (face, cp) in enumerate(zip(vid.faces, cnn_preds)):
            f_idx = face.frame_idx if face.frame_idx is not None else -1
            by_frame[f_idx][0].append(cp.fake_prob)
            if vit_preds is not None:
                vp_prob = vit_preds[idx_crop].fake_prob
                by_frame[f_idx][1].append(vp_prob)
                by_frame[f_idx][2].append(
                    cnn_weight * cp.fake_prob + (1.0 - cnn_weight) * vp_prob
                )

        frame_cnn = [max(v[0]) for v in by_frame.values()]
        frame_vit = [max(v[1]) for v in by_frame.values()] if vit_preds is not None else None
        frame_ens = [max(v[2]) for v in by_frame.values()] if vit_preds is not None else None

        row: dict = {
            "rel_path": rel_path,
            "true_label": int(true_label),
            "frames_with_faces": int(vid.frames_with_faces),
            "total_frames_sampled": int(vid.total_frames_sampled),
        }
        pool_modes: tuple[PoolingMode, ...] = ("mean", "top_k_mean", "max")
        for pool in pool_modes:
            row[f"cnn_{pool}"] = pool_frame_scores(frame_cnn, pooling=pool)
            if frame_vit is not None and frame_ens is not None:
                row[f"vit_{pool}"] = pool_frame_scores(frame_vit, pooling=pool)
                row[f"ensemble_{pool}"] = pool_frame_scores(frame_ens, pooling=pool)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    cal_th = {
        "cnn": cnn_detector.default_threshold,
        "vit": vit_detector.default_threshold if vit_detector is not None else 0.50,
        "ensemble": (
            cnn_weight * cnn_detector.default_threshold
            + (1.0 - cnn_weight) * vit_detector.default_threshold
            if vit_detector is not None
            else cnn_detector.default_threshold
        ),
    }
    fixed_th = {"cnn": 0.50, "vit": 0.50, "ensemble": 0.50}

    summary: dict = {
        "total_listed": len(items),
        "evaluated_videos": len(out_df),
        "skipped_no_face": skipped_no_face,
        "by_pooling_fixed_0.5": {},
        "by_pooling_calibrated": {},
    }
    if not out_df.empty:
        y_true = out_df["true_label"].to_numpy(dtype=int)
        for pool in ("mean", "top_k_mean", "max"):
            c_arr = out_df[f"cnn_{pool}"].to_numpy()
            v_arr = out_df[f"vit_{pool}"].to_numpy() if f"vit_{pool}" in out_df else None
            e_arr = out_df[f"ensemble_{pool}"].to_numpy() if f"ensemble_{pool}" in out_df else None
            summary["by_pooling_fixed_0.5"][pool] = _score_models_dict(
                y_true, c_arr, v_arr, e_arr, fixed_th
            )
            summary["by_pooling_calibrated"][pool] = _score_models_dict(
                y_true, c_arr, v_arr, e_arr, cal_th
            )
    return summary, out_df


def evaluate_jpeg_stress(
    test_df: pd.DataFrame,
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector | None,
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
    cal_th = {
        "cnn": cnn_detector.default_threshold,
        "vit": vit_detector.default_threshold if vit_detector is not None else 0.50,
        "ensemble": (
            cnn_weight * cnn_detector.default_threshold
            + (1.0 - cnn_weight) * vit_detector.default_threshold
            if vit_detector is not None
            else cnn_detector.default_threshold
        ),
    }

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
        ens_probs = (
            cnn_weight * cnn_probs + (1.0 - cnn_weight) * vit_probs
            if vit_probs is not None
            else None
        )
        stress[label] = _score_models_dict(y_true, cnn_probs, vit_probs, ens_probs, cal_th)
    return stress


def evaluate_dfd_ood_recall(
    dfd_dir: Path,
    extractor: FaceExtractor,
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector | None,
    cnn_weight: float = 0.65,
    max_videos: int = 100,
    seed: int = 42,
) -> dict:
    """Measure zero-shot fake recall on FF++ DeepFakeDetection (excluded from training)."""
    if not dfd_dir.exists():
        return {}
    mp4s = sorted(dfd_dir.glob("*.mp4"))
    if not mp4s:
        return {}
    if max_videos < len(mp4s):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(mp4s), size=max_videos, replace=False)
        mp4s = [mp4s[int(i)] for i in sorted(idx)]

    cnn_vids, vit_vids, ens_vids = [], [], []
    for p in tqdm(mp4s, desc="OOD DFD recall", leave=False):
        vid = extractor.extract_from_video(p, n_min=8, n_max=8)
        if not vid.faces:
            continue
        crops = [f.crop_rgb for f in vid.faces]
        c_probs = [pr.fake_prob for pr in cnn_detector.predict_batch(crops, batch_size=32)]
        c_mean = float(sum(c_probs) / len(c_probs))
        cnn_vids.append(c_mean)
        if vit_detector is not None:
            v_probs = [pr.fake_prob for pr in vit_detector.predict_batch(crops, batch_size=16)]
            v_mean = float(sum(v_probs) / len(v_probs))
            vit_vids.append(v_mean)
            ens_vids.append(cnn_weight * c_mean + (1.0 - cnn_weight) * v_mean)

    res: dict = {
        "n_videos": len(cnn_vids),
        "cnn_recall_cal": float(np.mean(np.array(cnn_vids) >= cnn_detector.default_threshold))
        if cnn_vids
        else float("nan"),
        "cnn_mean_fake": float(np.mean(cnn_vids)) if cnn_vids else float("nan"),
    }
    if vit_detector is not None and vit_vids:
        ens_th = (
            cnn_weight * cnn_detector.default_threshold
            + (1.0 - cnn_weight) * vit_detector.default_threshold
        )
        res["vit_recall_cal"] = float(np.mean(np.array(vit_vids) >= vit_detector.default_threshold))
        res["vit_mean_fake"] = float(np.mean(vit_vids))
        res["ensemble_recall_cal"] = float(np.mean(np.array(ens_vids) >= ens_th))
    return res


def evaluate_scratch_cases(
    extractor: FaceExtractor,
    cnn_detector: CNNDeepfakeDetector,
    vit_detector: ViTDeepfakeDetector | None,
    cnn_weight: float = 0.65,
) -> list[dict]:
    cases = [
        ("scratch/test_ai.jpg", "StyleGAN portrait (Fake)", None),
        ("scratch/test_ai.jpg", "StyleGAN portrait (Fake, m=0.60)", 0.60),
        ("scratch/crop_0.jpg", "Real selfie clean (Real)", None),
        ("scratch/crop_1.jpg", "Real small/blurred selfie (Real)", None),
    ]
    out: list[dict] = []
    for rel, desc, margin in cases:
        p = Path(rel)
        if not p.exists():
            continue
        faces = extractor.extract_from_image(p, margin=margin)
        if not faces:
            out.append({"sample": desc, "detected": 0})
            continue
        crop = [faces[0].crop_rgb]
        c_p = cnn_detector.predict_batch(crop)[0].fake_prob
        row: dict = {"sample": desc, "detected": len(faces), "cnn_fake": round(c_p, 4)}
        if vit_detector is not None:
            v_p = vit_detector.predict_batch(crop)[0].fake_prob
            row["vit_fake"] = round(v_p, 4)
            row["ensemble_fake"] = round(cnn_weight * c_p + (1.0 - cnn_weight) * v_p, 4)
        out.append(row)
    return out


def format_markdown_report(summary: dict) -> str:
    lines = ["# Deepfake Detector v2 Evaluation Report", ""]
    lines.append(
        f"- **CNN:** `{summary['models']['cnn_name']}` (cal th=`{summary['models']['cnn_th']:.3f}`)"
    )
    if "vit_name" in summary["models"]:
        lines.append(
            f"- **ViT:** `{summary['models']['vit_name']}` (cal th=`{summary['models']['vit_th']:.3f}`) "
            f"| **Ensemble Weight:** `CNN={summary['cnn_weight']:.2f}`, `ViT={1 - summary['cnn_weight']:.2f}`"
        )
    lines.append("")

    mt = summary["manifest_test"]
    lines.append("## 1. Held-Out Manifest Test Split (Calibrated Thresholds)")
    lines.append("| Subset | Model | Samples | Accuracy | ROC-AUC | F1 | Specificity (Real) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    blocks = [("Overall (cal)", mt["overall_calibrated"]), ("Overall (0.50)", mt["overall_fixed_0.5"])]
    blocks.extend([(f"Source: {k}", v) for k, v in mt["by_source_calibrated"].items()])
    for name, block in blocks:
        for m in ("cnn", "vit", "ensemble"):
            if m not in block:
                continue
            d = block[m]
            lines.append(
                f"| {name} | {m.upper()} | {d['n_samples']} | {d['accuracy']:.4f} | "
                f"{d['roc_auc']:.4f} | {d['f1']:.4f} | {d['specificity']:.4f} |"
            )
    lines.append("")

    if mt.get("wilddeepfake_clip_level"):
        lines.append("## 2. WildDeepfake Official Test — Clip Level")
        lines.append("| Threshold Mode | Model | Clips | Accuracy | ROC-AUC | F1 | Specificity (Real) |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for mode_name, block in mt["wilddeepfake_clip_level"].items():
            for m in ("cnn", "vit", "ensemble"):
                if m not in block:
                    continue
                d = block[m]
                lines.append(
                    f"| {mode_name} | {m.upper()} | {d['n_samples']} | {d['accuracy']:.4f} | "
                    f"{d['roc_auc']:.4f} | {d['f1']:.4f} | {d['specificity']:.4f} |"
                )
        lines.append("")

    lines.append("## 3. Per-Method Accuracy on Test Split (Calibrated)")
    has_vit = any("vit_acc" in v for v in mt["by_method_calibrated"].values())
    if has_vit:
        lines.append("| Method | Class | Samples | CNN Acc | ViT Acc | Ensemble Acc |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for method, d in sorted(mt["by_method_calibrated"].items()):
            lines.append(
                f"| {method} | {d['true_label']} | {d['n_samples']} | {d['cnn_acc']:.4f} | "
                f"{d.get('vit_acc', float('nan')):.4f} | {d.get('ensemble_acc', float('nan')):.4f} |"
            )
    else:
        lines.append("| Method | Class | Samples | CNN Acc | Mean Fake |")
        lines.append("|---|---|---:|---:|---:|")
        for method, d in sorted(mt["by_method_calibrated"].items()):
            lines.append(
                f"| {method} | {d['true_label']} | {d['n_samples']} | {d['cnn_acc']:.4f} | {d['cnn_mean_fake']:.4f} |"
            )
    lines.append("")

    cd = summary["celeb_df_v2"]
    lines.append("## 4. Blind Benchmark: Celeb-DF v2")
    lines.append(f"- **Evaluated:** `{cd['evaluated_videos']}/{cd['total_listed']}` videos (`{cd['skipped_no_face']}` skipped)")
    for label_block, block_key in [("Calibrated Threshold", "by_pooling_calibrated"), ("Fixed 0.50 Threshold", "by_pooling_fixed_0.5")]:
        if cd[block_key]:
            lines.append(f"\n### Celeb-DF v2 ({label_block})")
            lines.append("| Pooling | Model | Accuracy | ROC-AUC | F1 | Real Specificity | Fake Recall |")
            lines.append("|---|---|---:|---:|---:|---:|---:|")
            for pool, block in cd[block_key].items():
                for m in ("cnn", "vit", "ensemble"):
                    if m not in block:
                        continue
                    d = block[m]
                    lines.append(
                        f"| {pool} | {m.upper()} | {d['accuracy']:.4f} | {d['roc_auc']:.4f} | "
                        f"{d['f1']:.4f} | {d['specificity']:.4f} | {d['recall']:.4f} |"
                    )
    lines.append("")

    if summary.get("dfd_ood_recall"):
        dfd = summary["dfd_ood_recall"]
        lines.append("## 5. Zero-Shot OOD Fake Recall: FF++ DeepFakeDetection (Excluded From Train/Val)")
        lines.append(
            f"- `n={dfd.get('n_videos', 0)}` videos | CNN recall={dfd.get('cnn_recall_cal', float('nan')):.4f} "
            f"(mean fake={dfd.get('cnn_mean_fake', float('nan')):.4f})"
            + (
                f" | ViT recall={dfd['vit_recall_cal']:.4f} | Ensemble recall={dfd['ensemble_recall_cal']:.4f}"
                if "vit_recall_cal" in dfd
                else ""
            )
        )
        lines.append("")

    st = summary["jpeg_stress"]
    lines.append("## 6. Social-Media Compression Stress Test (Calibrated)")
    lines.append("| Compression | Model | Samples | Accuracy | ROC-AUC | F1 |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for level, block in st.items():
        for m in ("cnn", "vit", "ensemble"):
            if m not in block:
                continue
            d = block[m]
            lines.append(
                f"| {level} | {m.upper()} | {d['n_samples']} | {d['accuracy']:.4f} | {d['roc_auc']:.4f} | {d['f1']:.4f} |"
            )
    lines.append("")

    if summary.get("scratch_cases"):
        lines.append("## 7. Manual Scratch Portrait Check")
        lines.append("| Sample | Detected Faces | CNN Fake | ViT Fake | Ensemble Fake |")
        lines.append("|---|---:|---:|---:|---:|")
        for s in summary["scratch_cases"]:
            lines.append(
                f"| {s['sample']} | {s['detected']} | {s.get('cnn_fake', 'n/a')} | "
                f"{s.get('vit_fake', 'n/a')} | {s.get('ensemble_fake', 'n/a')} |"
            )
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Deepfake CNN, ViT-Small, and Ensemble")
    parser.add_argument("--manifest", type=Path, default=Path("data/processed_v2/manifest_v2.csv"))
    parser.add_argument("--celeb-root", type=Path, default=Path("data/celeb_df/celeb-df-v2"))
    parser.add_argument("--dfd-dir", type=Path, default=Path("data/ff_c23/ff-c23/FaceForensics++_C23/DeepFakeDetection"))
    parser.add_argument("--cnn-checkpoint", type=Path, default=None)
    parser.add_argument("--vit-checkpoint", type=Path, default=None)
    parser.add_argument("--skip-vit", action="store_true")
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    parser.add_argument("--cnn-weight", type=float, default=0.65)
    parser.add_argument("--max-test-crops", type=int, default=None)
    parser.add_argument("--max-celeb-videos", type=int, default=None)
    parser.add_argument("--max-dfd-videos", type=int, default=100)
    parser.add_argument("--stress-samples", type=int, default=1000)
    args = parser.parse_args()

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    cnn_detector = CNNDeepfakeDetector(checkpoint_path=args.cnn_checkpoint)
    vit_detector = (
        None
        if args.skip_vit
        else ViTDeepfakeDetector(checkpoint_path=args.vit_checkpoint)
    )
    extractor = FaceExtractor(max_faces=1)

    try:
        manifest_metrics, test_pred_df = evaluate_manifest_test(
            args.manifest,
            cnn_detector=cnn_detector,
            vit_detector=vit_detector,
            cnn_weight=args.cnn_weight,
            max_samples=args.max_test_crops,
        )
        test_pred_df.to_csv(args.reports_dir / "test_crop_predictions_v2.csv", index=False)

        celeb_metrics, celeb_df = evaluate_celebdf(
            args.celeb_root,
            extractor=extractor,
            cnn_detector=cnn_detector,
            vit_detector=vit_detector,
            cnn_weight=args.cnn_weight,
            max_videos=args.max_celeb_videos,
        )
        celeb_df.to_csv(args.reports_dir / "celebdf_video_predictions_v2.csv", index=False)

        raw_test_df = pd.read_csv(args.manifest)
        raw_test_df = raw_test_df[raw_test_df["split"] == "test"].reset_index(drop=True)
        stress_metrics = evaluate_jpeg_stress(
            raw_test_df,
            cnn_detector=cnn_detector,
            vit_detector=vit_detector,
            cnn_weight=args.cnn_weight,
            n_samples=args.stress_samples,
        )

        dfd_metrics = evaluate_dfd_ood_recall(
            args.dfd_dir,
            extractor=extractor,
            cnn_detector=cnn_detector,
            vit_detector=vit_detector,
            cnn_weight=args.cnn_weight,
            max_videos=args.max_dfd_videos,
        )
        scratch_cases = evaluate_scratch_cases(
            extractor=extractor,
            cnn_detector=cnn_detector,
            vit_detector=vit_detector,
            cnn_weight=args.cnn_weight,
        )

        models_info = {
            "cnn_name": cnn_detector.model_name,
            "cnn_th": cnn_detector.default_threshold,
        }
        if vit_detector is not None:
            models_info["vit_name"] = vit_detector.model_name
            models_info["vit_th"] = vit_detector.default_threshold

        summary = {
            "cnn_weight": args.cnn_weight,
            "models": models_info,
            "manifest_test": manifest_metrics,
            "celeb_df_v2": celeb_metrics,
            "dfd_ood_recall": dfd_metrics,
            "jpeg_stress": stress_metrics,
            "scratch_cases": scratch_cases,
        }
        (args.reports_dir / "evaluation_summary_v2.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        md_report = format_markdown_report(summary)
        (args.reports_dir / "evaluation_report_v2.md").write_text(md_report, encoding="utf-8")
        print("\n" + md_report)
    finally:
        extractor.close()


if __name__ == "__main__":
    main()
