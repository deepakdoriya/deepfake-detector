import cv2
import random
import pandas as pd

from tqdm import tqdm
from pathlib import Path
from dataclasses import dataclass, asdict
from src.face_extractor import FaceExtractor
from sklearn.model_selection import train_test_split

@dataclass
class VideoRecord:
    video_path : str | Path
    label : int
    method : str
    group_id : str
    split : str | None = None

@dataclass
class FaceExtract:
    img_path : str | Path
    label : int
    method : str
    group_id : str
    source : str | None = None
    split : str | None = None


def build_ff_split_plan(
        ff_root: Path = Path("data/ff_c23/ff-c23/FaceForensics++_C23"),
        seed: int = 42
    ) -> list[VideoRecord]:
    FF_FOLDERS = {
        "original" : 0,
        "DeepFakeDetection" : 1,
        "Deepfakes" : 1,
        "Face2Face" : 1,
        "FaceShifter" : 1,
        "FaceSwap" : 1,
        "NeuralTextures" : 1
    }
    records = []

    for folder_name, label in FF_FOLDERS.items():
        folder_path = ff_root / folder_name
        if not folder_path.exists():
            raise FileNotFoundError(folder_path)
        for mp4 in sorted(folder_path.glob("*.mp4")):
            if folder_name == "DeepFakeDetection":
                group_id = ("dfd_" + mp4.stem.split("__")[0])
            else:
                group_id = ("ff_" + mp4.stem.split("_")[0])

            records.append(VideoRecord(
                video_path = str(mp4),
                label = label,
                method = folder_name,
                group_id = group_id 
            ))

    unique_groups = sorted({r.group_id for r in records})

    train_groups, temp_groups = train_test_split(
        unique_groups,
        test_size=0.30,
        random_state=seed,
        stratify=[g.split("_")[0] for g in unique_groups]
    )

    val_groups, test_groups= train_test_split(
        temp_groups,
        test_size=0.50,
        random_state=seed,
        stratify=[g.split("_")[0] for g in temp_groups]
    )

    train_set = set(train_groups)
    val_set = set(val_groups)

    for r in records:
        if r.group_id in train_set:
            r.split = "train"
        elif r.group_id in val_set:
            r.split = "val"
        else:
            r.split = "test"

    assert train_set.isdisjoint(val_groups), "Leakage between train and val!"
    assert val_set.isdisjoint(test_groups), "Leakage between val and test!"
    assert train_set.isdisjoint(test_groups), "Leakage between train and test"

    # Counts of real vs fake
    train_fake, train_real = 0, 0
    val_fake, val_real = 0, 0
    test_fake, test_real = 0, 0

    for r in records:
        if r.split == "train":
            train_real += (r.label==0)
            train_fake += (r.label!=0)
        elif r.split == "val":
            val_real += (r.label==0)
            val_fake += (r.label!=0)
        else:
            test_real += (r.label==0)
            test_fake += (r.label!=0)
        
    print("Split (Real, Fake):")
    print("Train Counts",train_real, train_fake)
    print("Val Counts  ",val_real, val_fake)
    print("Test Counts ",test_real, test_fake)

    return records


def extract_ff_crops(
        records: list[VideoRecord],
        processed_root: Path = Path("data/processed"),
        frames_per_video: int = 8
) -> list[FaceExtract]:

    skipped = 0
    extractor = FaceExtractor(max_faces=1)
    manifest_rows = []
    source = "ff_c23"

    try:
        for rec in tqdm(records, desc="Extracting FF+ crops"):
            stem = Path(rec.video_path).stem
            video_dir = processed_root / "crops" / "ff_c23" / rec.split / rec.method / stem
            done_marker = video_dir / ".done"

            if done_marker.exists():
                crops = sorted(video_dir.glob("*.png"))
                for crop_path in crops:
                    manifest_rows.append(FaceExtract(
                        img_path = crop_path.as_posix(),
                        label = rec.label,
                        split = rec.split,
                        source = source,
                        method = rec.method,
                        group_id = rec.group_id
                    ))
                continue
            
            try:
                video_dir.mkdir(parents=True, exist_ok=True)
                vid_res = extractor.extract_from_video(video_path=rec.video_path, n_min=frames_per_video, n_max=frames_per_video)

                for face in vid_res.faces:
                    out_path = video_dir / f"frame_{face.frame_idx}.png"
                    bgr = cv2.cvtColor(face.crop_rgb, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(out_path), bgr)
                    manifest_rows.append(FaceExtract(
                        img_path = out_path.as_posix(),
                        label = rec.label,
                        split = rec.split,
                        source = source,
                        method = rec.method,
                        group_id = rec.group_id
                    ))
                done_marker.touch()

            except Exception as e:
                print(f"Skipped {rec.video_path}: {e}")
                skipped+=1
                continue
                

    finally:
        extractor.close()

    print(f"Total crops collected: {len(manifest_rows)}")
    print(f"Total images skipped : {skipped}")
    
    return manifest_rows


def collect_stylegan_crops(
        counts_per_class: dict[str,int],
        processed_root: Path = Path("data/processed"),
        stylegan_root: Path = Path("data/stylegan_140k/140k-real-and-fake-faces/real_vs_fake/real-vs-fake"),
        seed: int = 67
) -> list[FaceExtract]:
    
    Mappings = {
        "real"  : 0,
        "fake"  : 1
    }

    rng = random.Random(seed)
    splits = [("train", "train"), ("valid", "val"), ("test", "test")]

    skipped = 0
    manifest: list[FaceExtract] = []

    for src_split, target_split in splits:
        for cls in ("real", "fake"):
            out_dir = processed_root / "crops" / "stylegan_140k" / target_split / cls
            done_marker = out_dir / ".done"
            method = "FFHQ" if cls == "real" else "StyleGAN"
            
            
            if done_marker.exists():
                for path in tqdm(sorted(out_dir.glob("*.png")), desc=f"StyleGAN {target_split}/{cls}"):
                    manifest.append(FaceExtract(
                        img_path= path.as_posix(),
                        label = Mappings[cls],
                        method = method,
                        group_id = f"sg_{path.stem}",
                        source = "stylegan_140k",
                        split = target_split,
                    ))
                continue
            
            try:
                paths = sorted((stylegan_root / src_split / cls).glob("*.jpg"))
                sampled = rng.sample(paths, k=min(counts_per_class[target_split], len(paths)))
                
                out_dir.mkdir(parents=True, exist_ok=True)
                for path in tqdm(sampled, desc=f"StyleGAN {target_split}/{cls}"):
                    img_path = out_dir / f"{path.stem}.png"
                    image = cv2.imread(str(path))
                    if image is not None:
                        resized = cv2.resize(image, (224,224), interpolation=cv2.INTER_AREA)
                        cv2.imwrite(str(img_path), resized)
                        manifest.append(FaceExtract(
                                                img_path= img_path.as_posix(),
                                                label = Mappings[cls],
                                                method = method,
                                                group_id = f"sg_{path.stem}",
                                                source = "stylegan_140k",
                                                split = target_split,
                                            ))
                    else:
                        skipped+=1
                        continue
                done_marker.touch()

            except Exception as e:
                print(f"Skipped {target_split}/{cls}: {e}")
                skipped+=1
                continue

    print(len(manifest))
            
    return manifest


def save_manifest(
        all_rows: list[FaceExtract],
        out_csv: Path = Path("data/processed/manifest.csv")
) -> pd.DataFrame:

    df_list = [asdict(obj) for obj in all_rows]
    df = pd.DataFrame(df_list)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    if df.empty: return df
    print(df.groupby(["split", "source", "method", "label"]).size())

    return df




if __name__ == "__main__":
    counts_per_class = {
        "train": 10000,
        "test" : 2000,
        "val"  : 2000
    }
    records = build_ff_split_plan()
    rows_1 = extract_ff_crops(records, Path("data/processed"))
    rows_2 = collect_stylegan_crops(counts_per_class=counts_per_class)
    all_rows = rows_1 + rows_2

    save_manifest(all_rows=all_rows)
