import argparse
import hashlib
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.face_extractor import FaceExtractor


@dataclass
class VideoRecord:
    video_path: str | Path
    label: int
    method: str
    group_id: str
    split: str | None = None


@dataclass
class FaceExtract:
    img_path: str | Path
    label: int
    method: str
    group_id: str
    source: str | None = None
    split: str | None = None
    margin_used: float | None = None
    orig_w: int | None = None
    orig_h: int | None = None


def deterministic_wide_margin(key_str: str, wide_fraction: float = 0.15) -> float:
    """Deterministically assign 15% wider portrait crops (0.60) vs standard (0.30)."""
    digest = hashlib.md5(key_str.encode("utf-8")).hexdigest()
    bucket = (int(digest[:8], 16) % 1000) / 1000.0
    return 0.60 if bucket < wide_fraction else 0.30


def build_ff_split_plan(
    ff_root: Path = Path("data/ff_c23/ff-c23/FaceForensics++_C23"),
    seed: int = 42,
) -> list[VideoRecord]:
    """Split paired FF++ C23 actors 70/15/15 without DeepFakeDetection."""
    ff_folders = {
        "original": 0,
        "Deepfakes": 1,
        "Face2Face": 1,
        "FaceShifter": 1,
        "FaceSwap": 1,
        "NeuralTextures": 1,
    }
    records: list[VideoRecord] = []

    for folder_name, label in ff_folders.items():
        folder_path = ff_root / folder_name
        if not folder_path.exists():
            raise FileNotFoundError(folder_path)
        for mp4 in sorted(folder_path.glob("*.mp4")):
            group_id = "ff_" + mp4.stem.split("_")[0]
            records.append(
                VideoRecord(
                    video_path=str(mp4),
                    label=label,
                    method=folder_name,
                    group_id=group_id,
                )
            )

    unique_groups = sorted({r.group_id for r in records})
    train_groups, temp_groups = train_test_split(
        unique_groups, test_size=0.30, random_state=seed
    )
    val_groups, test_groups = train_test_split(
        temp_groups, test_size=0.50, random_state=seed
    )

    train_set = set(train_groups)
    val_set = set(val_groups)
    test_set = set(test_groups)

    for r in records:
        if r.group_id in train_set:
            r.split = "train"
        elif r.group_id in val_set:
            r.split = "val"
        else:
            r.split = "test"

    assert train_set.isdisjoint(val_set), "Leakage between train and val!"
    assert val_set.isdisjoint(test_set), "Leakage between val and test!"
    assert train_set.isdisjoint(test_set), "Leakage between train and test!"

    print(
        f"FF++ group split: train={len(train_set)}, val={len(val_set)}, test={len(test_set)}"
    )
    return records


def extract_ff_crops(
    records: list[VideoRecord],
    processed_root: Path = Path("data/processed_v2"),
    orig_frames_per_video: int = 15,
    fake_frames_per_video: int = 3,
) -> list[FaceExtract]:
    """Extract 1:1 balanced crops from FF++ (15 frames/real vs 3 frames/fake method)."""
    skipped = 0
    extractor = FaceExtractor(max_faces=1)
    manifest_rows: list[FaceExtract] = []
    source = "ff_c23"

    try:
        for rec in tqdm(records, desc="Extracting FF++ v2"):
            assert rec.split is not None
            stem = Path(rec.video_path).stem
            video_dir = processed_root / "crops" / "ff_c23" / rec.split / rec.method / stem
            done_marker = video_dir / ".done"
            n_frames = orig_frames_per_video if rec.label == 0 else fake_frames_per_video

            if done_marker.exists():
                for crop_path in sorted(video_dir.glob("*.png")):
                    manifest_rows.append(
                        FaceExtract(
                            img_path=crop_path.as_posix(),
                            label=rec.label,
                            method=rec.method,
                            group_id=rec.group_id,
                            source=source,
                            split=rec.split,
                            margin_used=0.30,
                        )
                    )
                continue

            try:
                cap = cv2.VideoCapture(str(rec.video_path))
                vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if cap.isOpened() else None
                vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if cap.isOpened() else None
                cap.release()

                video_dir.mkdir(parents=True, exist_ok=True)
                vid_res = extractor.extract_from_video(
                    video_path=rec.video_path, n_min=n_frames, n_max=n_frames
                )
                for face in vid_res.faces:
                    out_path = video_dir / f"frame_{face.frame_idx}.png"
                    bgr = cv2.cvtColor(face.crop_rgb, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(out_path), bgr)
                    manifest_rows.append(
                        FaceExtract(
                            img_path=out_path.as_posix(),
                            label=rec.label,
                            method=rec.method,
                            group_id=rec.group_id,
                            source=source,
                            split=rec.split,
                            margin_used=0.30,
                            orig_w=vid_w,
                            orig_h=vid_h,
                        )
                    )
                done_marker.touch()
            except Exception as e:
                print(f"Skipped {rec.video_path}: {e}")
                skipped += 1
    finally:
        extractor.close()

    print(f"FF++ v2 crops: {len(manifest_rows):,} | skipped videos: {skipped}")
    return manifest_rows


def collect_stylegan_crops(
    counts_per_class: dict[str, int],
    processed_root: Path = Path("data/processed_v2"),
    stylegan_root: Path = Path(
        "data/stylegan_140k/140k-real-and-fake-faces/real_vs_fake/real-vs-fake"
    ),
    seed: int = 67,
    wide_fraction: float = 0.15,
) -> list[FaceExtract]:
    """Extract StyleGAN-140k (FFHQ real vs StyleGAN fake) through FaceExtractor v2."""
    mappings = {"real": 0, "fake": 1}
    rng = random.Random(seed)
    splits = [("train", "train"), ("valid", "val"), ("test", "test")]
    skipped = 0
    manifest: list[FaceExtract] = []
    extractor = FaceExtractor(max_faces=1)

    try:
        for src_split, target_split in splits:
            for cls in ("real", "fake"):
                out_dir = processed_root / "crops" / "stylegan_140k" / target_split / cls
                done_marker = out_dir / ".done"
                method = "FFHQ" if cls == "real" else "StyleGAN"

                if done_marker.exists():
                    for path in tqdm(
                        sorted(out_dir.glob("*.png")), desc=f"StyleGAN v2 {target_split}/{cls}"
                    ):
                        m_used = deterministic_wide_margin(path.stem, wide_fraction=wide_fraction)
                        manifest.append(
                            FaceExtract(
                                img_path=path.as_posix(),
                                label=mappings[cls],
                                method=method,
                                group_id=f"sg_{path.stem}",
                                source="stylegan_140k",
                                split=target_split,
                                margin_used=m_used,
                                orig_w=256,
                                orig_h=256,
                            )
                        )
                    continue

                paths = sorted((stylegan_root / src_split / cls).glob("*.jpg"))
                sampled = rng.sample(paths, k=min(counts_per_class[target_split], len(paths)))
                out_dir.mkdir(parents=True, exist_ok=True)

                for path in tqdm(sampled, desc=f"StyleGAN v2 {target_split}/{cls}"):
                    m_used = deterministic_wide_margin(path.stem, wide_fraction=wide_fraction)
                    bgr = cv2.imread(str(path))
                    if bgr is None:
                        skipped += 1
                        continue
                    oh, ow = bgr.shape[:2]
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    faces = extractor.extract_from_rgb(rgb, margin=m_used)
                    if not faces:
                        skipped += 1
                        continue

                    out_path = out_dir / f"{path.stem}.png"
                    cv2.imwrite(str(out_path), cv2.cvtColor(faces[0].crop_rgb, cv2.COLOR_RGB2BGR))
                    manifest.append(
                        FaceExtract(
                            img_path=out_path.as_posix(),
                            label=mappings[cls],
                            method=method,
                            group_id=f"sg_{path.stem}",
                            source="stylegan_140k",
                            split=target_split,
                            margin_used=m_used,
                            orig_w=ow,
                            orig_h=oh,
                        )
                    )
                done_marker.touch()
    finally:
        extractor.close()

    print(f"StyleGAN v2 crops: {len(manifest):,} | missed/skipped: {skipped}")
    return manifest


def collect_wilddeepfake_crops(
    raw_root: Path = Path("data/raw_v2/wild_deepfake"),
) -> list[FaceExtract]:
    """Register unpacked WildDeepfake 224x224 face crops without redundant re-cropping."""
    if not raw_root.exists():
        print(f"WildDeepfake folder not found at {raw_root}; skipping.")
        return []

    rows: list[FaceExtract] = []
    for split in ("train", "val", "test"):
        for cls, lbl in (("real", 0), ("fake", 1)):
            cls_dir = raw_root / split / cls
            if not cls_dir.exists():
                continue
            for clip_dir in sorted(p for p in cls_dir.iterdir() if p.is_dir()):
                for png in sorted(clip_dir.glob("*.png")):
                    rows.append(
                        FaceExtract(
                            img_path=png.as_posix(),
                            label=lbl,
                            method=f"wild_{cls}",
                            group_id=f"{split}_{clip_dir.name}",
                            source="wild_deepfake",
                            split=split,
                            margin_used=0.0,
                            orig_w=224,
                            orig_h=224,
                        )
                    )
    print(f"WildDeepfake crops registered: {len(rows):,}")
    return rows


def extract_openfake_crops(
    raw_root: Path = Path("data/raw_v2/openfake"),
    processed_root: Path = Path("data/processed_v2"),
    min_confidence: float = 0.65,
    wide_fraction: float = 0.15,
) -> list[FaceExtract]:
    """Extract face crops from pre-normalized OpenFake portraits using FaceExtractor v2."""
    meta_csv = raw_root / "metadata.csv"
    if not meta_csv.exists():
        print(f"OpenFake metadata not found at {meta_csv}; skipping.")
        return []

    meta_df = pd.read_csv(meta_csv)
    # Remove any SHA appearing in multiple splits so train/val/test stay strictly disjoint
    split_counts = meta_df.groupby("group_id")["split"].nunique()
    leaked_ids = set(split_counts[split_counts > 1].index)
    if leaked_ids:
        meta_df = meta_df[~meta_df["group_id"].isin(leaked_ids)].reset_index(drop=True)
    meta_df = meta_df.drop_duplicates(subset=["group_id"]).reset_index(drop=True)

    extractor = FaceExtractor(min_confidence=min_confidence, max_faces=1)
    rows: list[FaceExtract] = []
    skipped_no_face = 0

    try:
        for split in ("train", "val", "test"):
            sub_df = meta_df[meta_df["split"] == split]
            if sub_df.empty:
                continue
            out_dir_base = processed_root / "crops" / "openfake" / split
            done_marker = out_dir_base / ".done"

            if done_marker.exists():
                for rec in sub_df.itertuples(index=False):
                    cls = "real" if int(rec.label) == 0 else "fake"
                    crop_path = out_dir_base / cls / f"{rec.group_id}.png"
                    if crop_path.exists():
                        m_used = deterministic_wide_margin(str(rec.group_id), wide_fraction=wide_fraction)
                        rows.append(
                            FaceExtract(
                                img_path=crop_path.as_posix(),
                                label=int(rec.label),
                                method=str(rec.method),
                                group_id=str(rec.group_id),
                                source="openfake",
                                split=split,
                                margin_used=m_used,
                                orig_w=int(rec.orig_w),
                                orig_h=int(rec.orig_h),
                            )
                        )
                continue

            for rec in tqdm(sub_df.itertuples(index=False), total=len(sub_df), desc=f"OpenFake {split}"):
                cls = "real" if int(rec.label) == 0 else "fake"
                raw_path = Path(str(rec.raw_path))
                if not raw_path.exists():
                    continue
                bgr = cv2.imread(str(raw_path))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                m_used = deterministic_wide_margin(str(rec.group_id), wide_fraction=wide_fraction)
                faces = extractor.extract_from_rgb(rgb, margin=m_used)
                if not faces:
                    skipped_no_face += 1
                    continue

                out_dir = out_dir_base / cls
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / f"{rec.group_id}.png"
                cv2.imwrite(str(out_path), cv2.cvtColor(faces[0].crop_rgb, cv2.COLOR_RGB2BGR))
                rows.append(
                    FaceExtract(
                        img_path=out_path.as_posix(),
                        label=int(rec.label),
                        method=str(rec.method),
                        group_id=str(rec.group_id),
                        source="openfake",
                        split=split,
                        margin_used=m_used,
                        orig_w=int(rec.orig_w),
                        orig_h=int(rec.orig_h),
                    )
                )
            out_dir_base.mkdir(parents=True, exist_ok=True)
            done_marker.touch()
    finally:
        extractor.close()

    print(f"OpenFake v2 face crops: {len(rows):,} | skipped (no face >= {min_confidence}): {skipped_no_face:,}")
    return rows


def _laplacian_variance(path: str) -> float:
    gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return float("nan")
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def run_sanity_audit(
    df: pd.DataFrame,
    audit_path: Path = Path("reports/dataset_v2_sanity_audit.md"),
    lap_sample_per_bucket: int = 400,
    seed: int = 42,
) -> str:
    """Verify zero split leakage, class balance, sharpness parity, and resolution stats."""
    if df.empty:
        raise ValueError("Cannot audit an empty manifest!")

    split_groups = {
        s: set(g["group_id"].astype(str)) for s, g in df.groupby("split")
    }
    splits = sorted(split_groups.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            s1, s2 = splits[i], splits[j]
            overlap = split_groups[s1] & split_groups[s2]
            assert not overlap, f"Leakage between {s1} and {s2}: {len(overlap)} group_ids ({list(overlap)[:5]})"

    lines = ["# Dataset v2 Pre-Training Sanity Audit", ""]
    lines.append(f"- **Total crops:** `{len(df):,}` | **Split overlap check:** **PASSED (0 leaked `group_id`s)**")
    lines.append("")

    # 1. Per-split, per-source class balance
    lines.append("## 1. Split & Class Balance")
    lines.append("| Split | Source | Real (0) | Fake (1) | Fake Ratio | Wide-Margin (0.60) % |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for (split, source), grp in df.groupby(["split", "source"]):
        n_real = int((grp["label"] == 0).sum())
        n_fake = int((grp["label"] == 1).sum())
        fake_pct = n_fake / len(grp) if len(grp) else 0.0
        wide_pct = float((grp["margin_used"].fillna(0.30) >= 0.59).mean())
        lines.append(
            f"| {split} | {source} | {n_real:,} | {n_fake:,} | {fake_pct:.1%} | {wide_pct:.1%} |"
        )
    lines.append("")

    # 2. Sharpness (Laplacian variance) parity & pre-crop resolution on train split
    train_df = df[df["split"] == "train"]
    rng = np.random.default_rng(seed)
    lines.append("## 2. Train Sharpness (Laplacian Var) & Pre-Crop Resolution Parity")
    lines.append("| Source | Label | Crops | Sampled Lap Med (p10..p90) | Median Orig Size |")
    lines.append("|---|---|---:|---|---|")
    for (source, label), grp in train_df.groupby(["source", "label"]):
        sample_n = min(lap_sample_per_bucket, len(grp))
        idx = rng.choice(len(grp), size=sample_n, replace=False)
        paths = grp.iloc[idx]["img_path"].tolist()
        laps = [v for v in (_laplacian_variance(p) for p in paths) if np.isfinite(v)]
        p10, med, p90 = np.percentile(laps, [10, 50, 90]) if laps else (0.0, 0.0, 0.0)
        valid_res = grp.dropna(subset=["orig_w", "orig_h"])
        res_str = (
            f"{int(valid_res['orig_w'].median())}x{int(valid_res['orig_h'].median())}"
            if not valid_res.empty
            else "n/a"
        )
        cls_name = "Real (0)" if int(label) == 0 else "Fake (1)"
        lines.append(
            f"| {source} | {cls_name} | {len(grp):,} | {med:.1f} ({p10:.1f}..{p90:.1f}) | {res_str} |"
        )
    lines.append("")

    report_md = "\n".join(lines)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(report_md, encoding="utf-8")
    print("\n" + report_md)
    return report_md


def save_manifest(
    all_rows: list[FaceExtract],
    out_csv: Path = Path("data/processed_v2/manifest_v2.csv"),
) -> pd.DataFrame:
    df = pd.DataFrame([asdict(obj) for obj in all_rows])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {len(df):,} manifest rows -> {out_csv}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Dataset v2 manifest and run pre-training sanity audit")
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed_v2"))
    parser.add_argument("--raw-v2-root", type=Path, default=Path("data/raw_v2"))
    parser.add_argument("--out-csv", type=Path, default=Path("data/processed_v2/manifest_v2.csv"))
    parser.add_argument("--audit-out", type=Path, default=Path("reports/dataset_v2_sanity_audit.md"))
    parser.add_argument("--ff-orig-frames", type=int, default=15)
    parser.add_argument("--ff-fake-frames", type=int, default=3)
    parser.add_argument("--stylegan-train", type=int, default=8000)
    parser.add_argument("--stylegan-eval", type=int, default=1500)
    parser.add_argument("--skip-wild", action="store_true")
    parser.add_argument("--skip-openfake", action="store_true")
    args = parser.parse_args()

    records = build_ff_split_plan()
    ff_rows = extract_ff_crops(
        records,
        processed_root=args.processed_root,
        orig_frames_per_video=args.ff_orig_frames,
        fake_frames_per_video=args.ff_fake_frames,
    )
    sg_rows = collect_stylegan_crops(
        counts_per_class={
            "train": args.stylegan_train,
            "val": args.stylegan_eval,
            "test": args.stylegan_eval,
        },
        processed_root=args.processed_root,
    )
    wd_rows = (
        []
        if args.skip_wild
        else collect_wilddeepfake_crops(raw_root=args.raw_v2_root / "wild_deepfake")
    )
    of_rows = (
        []
        if args.skip_openfake
        else extract_openfake_crops(
            raw_root=args.raw_v2_root / "openfake",
            processed_root=args.processed_root,
        )
    )

    df = save_manifest(ff_rows + sg_rows + wd_rows + of_rows, out_csv=args.out_csv)
    run_sanity_audit(df, audit_path=args.audit_out)


if __name__ == "__main__":
    main()
