import argparse
import hashlib
import io
import tarfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps
from tqdm import tqdm

WILD_REPO_ID = "xingjunm/WildDeepfake"
OPENFAKE_REPO_ID = "ComplexDataLab/OpenFake"

OPENFAKE_EXCLUDED_SUBSTRINGS = (
    "animagine",
    "anime",
    "ghibli",
    "noobai",
    "illustrious",
    "pony",
    "anima-preview",
    "cartoon",
)

DEFAULT_OPENFAKE_SHARDS: dict[str, list[str]] = {
    "train": [
        "core/train-00000-of-00032-00000.parquet",
        "core/train-00000-of-00032-00001.parquet",
        "core/train-00000-of-00032-00002.parquet",
        "core/train-00000-of-00032-00003.parquet",
    ],
    "val": ["core/validation-00000-of-00015.parquet"],
    "test": ["core/test-00000-of-00013.parquet"],
}


def is_photorealistic_openfake(label: str, model: str | None, img_type: str | None) -> bool:
    """Filter out anime/illustration/watermarked entries from OpenFake."""
    if img_type and "watermarked" in str(img_type).lower():
        return False
    if str(label).lower() == "real":
        return True
    model_low = str(model or "").lower()
    return not any(tok in model_low for tok in OPENFAKE_EXCLUDED_SUBSTRINGS)


def prenormalize_openfake_image(
    img_bytes: bytes,
    key_str: str,
    max_dim: int = 1024,
    min_dim: int = 128,
) -> tuple[Image.Image, int, int, int] | None:
    """Normalize resolution (<=1024px) and assign balanced JPEG quality (75..95)."""
    with Image.open(io.BytesIO(img_bytes)) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
        orig_w, orig_h = im.size
        if min(orig_w, orig_h) < min_dim:
            return None
        if max(orig_w, orig_h) > max_dim:
            im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
        digest = hashlib.md5(key_str.encode("utf-8")).hexdigest()
        jpeg_q = 75 + (int(digest[:8], 16) % 21)
        return im.copy(), orig_w, orig_h, jpeg_q


def _natural_tar_key(rel_path: str) -> tuple[int, str]:
    stem = Path(Path(rel_path).stem).stem
    return (int(stem), rel_path) if stem.isdigit() else (10**9, rel_path)


def _open_tar_any(tar_path: Path) -> tarfile.TarFile:
    # WildDeepfake .tar.gz archives are actually uncompressed .tar streams on HF
    try:
        return tarfile.open(tar_path, mode="r:")
    except tarfile.ReadError:
        return tarfile.open(tar_path, mode="r:gz")


def _process_wild_tar(
    repo_rel_path: str,
    split: str,
    cls: str,
    out_root: Path,
    frames_per_clip: int,
) -> dict:
    clip_id = Path(Path(repo_rel_path).stem).stem
    clip_dir = out_root / split / cls / f"wd_{cls}_{clip_id}"
    done_marker = clip_dir / ".done"
    if done_marker.exists():
        saved = len(list(clip_dir.glob("*.png")))
        return {"clip": f"wd_{cls}_{clip_id}", "saved": saved, "skipped": 0, "cached": True}

    local_tar = Path(
        hf_hub_download(repo_id=WILD_REPO_ID, repo_type="dataset", filename=repo_rel_path)
    )
    clip_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    with _open_tar_any(local_tar) as tf:
        members = sorted(
            [m for m in tf.getmembers() if m.isfile() and m.name.lower().endswith((".png", ".jpg", ".jpeg"))],
            key=lambda m: m.name,
        )
        if not members:
            done_marker.touch()
            return {"clip": f"wd_{cls}_{clip_id}", "saved": 0, "skipped": 1, "cached": False}
        k = min(frames_per_clip, len(members))
        idxs = np.linspace(0, len(members) - 1, k, dtype=int)
        for frame_num, idx in enumerate(idxs):
            f_obj = tf.extractfile(members[int(idx)])
            if f_obj is None:
                continue
            raw_bytes = f_obj.read()
            out_path = clip_dir / f"f{frame_num:03d}.png"
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.convert("RGB").save(out_path, format="PNG")
            saved += 1
    done_marker.touch()
    return {"clip": f"wd_{cls}_{clip_id}", "saved": saved, "skipped": 0, "cached": False}


def download_wilddeepfake(
    out_root: Path,
    train_tars_per_class: int = 70,
    val_ratio: float = 0.143,
    frames_per_clip: int = 20,
    workers: int = 4,
) -> None:
    print(f"\n=== Listing {WILD_REPO_ID} ===")
    api = HfApi()
    all_files = [
        f for f in api.list_repo_files(WILD_REPO_ID, repo_type="dataset") if f.endswith(".tar.gz")
    ]
    buckets: dict[str, list[str]] = {
        "real_train": sorted([f for f in all_files if "/real_train/" in f], key=_natural_tar_key),
        "fake_train": sorted([f for f in all_files if "/fake_train/" in f], key=_natural_tar_key),
        "real_test": sorted([f for f in all_files if "/real_test/" in f], key=_natural_tar_key),
        "fake_test": sorted([f for f in all_files if "/fake_test/" in f], key=_natural_tar_key),
    }

    tasks: list[tuple[str, str, str]] = []
    for cls in ("real", "fake"):
        selected = buckets[f"{cls}_train"][:train_tars_per_class]
        val_count = max(1, int(round(len(selected) * val_ratio)))
        for tar_rel in selected[:-val_count]:
            tasks.append((tar_rel, "train", cls))
        for tar_rel in selected[-val_count:]:
            tasks.append((tar_rel, "val", cls))
        for tar_rel in buckets[f"{cls}_test"]:
            tasks.append((tar_rel, "test", cls))

    print(
        f"WildDeepfake queued: {len(tasks)} tar clips "
        f"(train+val={2 * train_tars_per_class}, test={len(buckets['real_test']) + len(buckets['fake_test'])})"
    )
    total_saved = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [
            pool.submit(_process_wild_tar, tar_rel, split, cls, out_root, frames_per_clip)
            for tar_rel, split, cls in tasks
        ]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="WildDeepfake clips"):
            res = fut.result()
            total_saved += res["saved"]
    print(f"WildDeepfake ready: {total_saved:,} PNG crops under {out_root}")


def download_openfake(
    out_root: Path,
    shards_by_split: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    shards = shards_by_split or DEFAULT_OPENFAKE_SHARDS
    out_root.mkdir(parents=True, exist_ok=True)
    meta_csv = out_root / "metadata.csv"

    all_records: list[dict] = []
    if meta_csv.exists():
        existing_df = pd.read_csv(meta_csv)
    else:
        existing_df = pd.DataFrame()

    for split, shard_list in shards.items():
        for shard_rel in shard_list:
            shard_stem = Path(shard_rel).stem
            done_marker = out_root / f".done_{split}_{shard_stem}"
            if done_marker.exists() and not existing_df.empty:
                subset = existing_df[
                    (existing_df["split"] == split) & (existing_df["shard"] == shard_stem)
                ]
                all_records.extend(subset.to_dict(orient="records"))
                print(f"OpenFake [{split}] {shard_stem}: cached ({len(subset)} images)")
                continue

            print(f"\nDownloading OpenFake [{split}]: {shard_rel}")
            local_pq = Path(
                hf_hub_download(repo_id=OPENFAKE_REPO_ID, repo_type="dataset", filename=shard_rel)
            )
            pf = pq.ParquetFile(local_pq)
            kept = 0
            excluded_models: dict[str, int] = {}

            for rg_idx in tqdm(range(pf.num_row_groups), desc=f"Unpacking {shard_stem}"):
                tbl = pf.read_row_group(
                    rg_idx,
                    columns=["image", "label", "model", "type", "row_id", "image_sha256"],
                )
                for row in tbl.to_pylist():
                    lbl_str = str(row["label"]).lower()
                    if lbl_str not in ("real", "fake"):
                        continue
                    model_name = str(row.get("model") or "unknown")
                    img_type = row.get("type")
                    if not is_photorealistic_openfake(lbl_str, model_name, img_type):
                        excluded_models[model_name] = excluded_models.get(model_name, 0) + 1
                        continue

                    img_obj = row.get("image")
                    if not isinstance(img_obj, dict) or not img_obj.get("bytes"):
                        continue
                    sha = str(row.get("image_sha256") or row.get("row_id") or f"{shard_stem}_{rg_idx}_{kept}")
                    norm_res = prenormalize_openfake_image(img_obj["bytes"], key_str=sha)
                    if norm_res is None:
                        continue
                    norm_img, orig_w, orig_h, jpeg_q = norm_res

                    out_dir = out_root / split / lbl_str
                    out_dir.mkdir(parents=True, exist_ok=True)
                    out_path = out_dir / f"of_{sha[:16]}.jpg"
                    norm_img.save(out_path, format="JPEG", quality=jpeg_q)

                    all_records.append(
                        {
                            "raw_path": out_path.as_posix(),
                            "label": 0 if lbl_str == "real" else 1,
                            "method": model_name,
                            "group_id": f"of_{sha[:16]}",
                            "source": "openfake",
                            "split": split,
                            "shard": shard_stem,
                            "orig_w": orig_w,
                            "orig_h": orig_h,
                        }
                    )
                    kept += 1

            done_marker.touch()
            print(
                f"OpenFake [{split}] {shard_stem}: kept {kept:,} images | "
                f"filtered non-photoreal={sum(excluded_models.values())} ({len(excluded_models)} models)"
            )
            pd.DataFrame(all_records).to_csv(meta_csv, index=False)

    meta_df = pd.DataFrame(all_records)
    meta_df.to_csv(meta_csv, index=False)
    print(f"\nOpenFake metadata saved: {len(meta_df):,} images -> {meta_csv}")
    return meta_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & unpack Dataset v2 sources (WildDeepfake + OpenFake)")
    parser.add_argument("--out-root", type=Path, default=Path("data/raw_v2"))
    parser.add_argument("--wild-train-tars", type=int, default=70)
    parser.add_argument("--wild-frames-per-clip", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--openfake-train-shards", type=int, default=4)
    parser.add_argument("--skip-wild", action="store_true")
    parser.add_argument("--skip-openfake", action="store_true")
    args = parser.parse_args()

    if not args.skip_wild:
        download_wilddeepfake(
            out_root=args.out_root / "wild_deepfake",
            train_tars_per_class=args.wild_train_tars,
            frames_per_clip=args.wild_frames_per_clip,
            workers=args.workers,
        )

    if not args.skip_openfake:
        shards = {
            "train": DEFAULT_OPENFAKE_SHARDS["train"][: args.openfake_train_shards],
            "val": DEFAULT_OPENFAKE_SHARDS["val"],
            "test": DEFAULT_OPENFAKE_SHARDS["test"],
        }
        download_openfake(out_root=args.out_root / "openfake", shards_by_split=shards)


if __name__ == "__main__":
    main()
