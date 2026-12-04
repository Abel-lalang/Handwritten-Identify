"""Modul pemuatan dataset tanda tangan (Train/Test) beserta validasi path."""

from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image

CLASSES = ["PersonA", "PersonB", "PersonC", "PersonD", "PersonE"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}


def resolve_image_path(img_dir: Path, image_name: str) -> Path:
    """Cari file gambar berdasarkan nama di CSV, termasuk fallback prefix 'Copy of '."""
    direct_path = img_dir / image_name
    if direct_path.is_file():
        return direct_path

    prefixed_path = img_dir / f"Copy of {image_name}"
    if prefixed_path.is_file():
        return prefixed_path

    raise FileNotFoundError(
        f"Gambar '{image_name}' (maupun 'Copy of {image_name}') tidak ditemukan di {img_dir}"
    )


def load_split_metadata(
    dataset_dir: str | Path = "dataset",
    split: str = "Train",
    only_real: bool = True,
) -> pd.DataFrame:
    """Muat metadata citra dari CSV untuk split 'Train' atau 'Test'."""
    if split not in {"Train", "Test"}:
        raise ValueError(f"split harus 'Train' atau 'Test', bukan '{split}'")

    base_dir = Path(dataset_dir)
    csv_dir = base_dir / "CSV files" / split
    records = []

    for person in CLASSES:
        person_lower = person[0].lower() + person[1:]
        csv_candidates = [
            csv_dir / f"Copy of {person_lower}_SigVerification{split}Labels.csv",
            csv_dir / f"{person_lower}_SigVerification{split}Labels.csv",
        ]
        csv_path = next((p for p in csv_candidates if p.is_file()), None)
        if csv_path is None:
            raise FileNotFoundError(f"File CSV label untuk {person} ({split}) tidak ditemukan di {csv_dir}")

        df_csv = pd.read_csv(csv_path, encoding="utf-8-sig")
        img_dir = base_dir / split / person

        for _, row in df_csv.iterrows():
            auth = str(row["label"]).strip().lower()
            if only_real and auth != "real":
                continue

            image_name = str(row["image_name"]).strip()
            img_path = resolve_image_path(img_dir, image_name)

            with Image.open(img_path) as im:
                width, height = im.size
                mode = im.mode

            records.append(
                {
                    "split": split,
                    "person": person,
                    "label_id": CLASS_TO_IDX[person],
                    "authenticity": auth,
                    "image_name": image_name,
                    "image_path": str(img_path),
                    "width": width,
                    "height": height,
                    "aspect_ratio": round(width / height, 4),
                    "mode": mode,
                }
            )

    return pd.DataFrame(records)


def load_image_rgb(image_path: str | Path) -> np.ndarray:
    """Muat satu citra sebagai array RGB uint8."""
    with Image.open(image_path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


if __name__ == "__main__":
    df_train = load_split_metadata(split="Train", only_real=True)
    df_test = load_split_metadata(split="Test", only_real=True)

    print(f"Train real: {len(df_train)} citra")
    print(df_train["person"].value_counts().sort_index().to_dict())
    print(f"Test real : {len(df_test)} citra")
    print(df_test["person"].value_counts().sort_index().to_dict())
