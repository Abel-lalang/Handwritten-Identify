from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

CLASSES = ["PersonA", "PersonB", "PersonC", "PersonD", "PersonE"]


def load_metadata(dataset_dir: str | Path = "dataset", split: str = "Train") -> pd.DataFrame:
    if split not in {"Train", "Test"}:
        raise ValueError(f"Invalid split: {split}")

    root = Path(dataset_dir)
    rows = []
    for label_id, person in enumerate(CLASSES):
        slug = person[0].lower() + person[1:]
        csv_dir = root / "CSV files" / split
        csv_path = next(
            p for p in (
                csv_dir / f"Copy of {slug}_SigVerification{split}Labels.csv",
                csv_dir / f"{slug}_SigVerification{split}Labels.csv",
            ) if p.is_file()
        )
        df = pd.read_csv(csv_path, encoding="utf-8-sig")
        img_dir = root / split / person

        for _, r in df.iterrows():
            if str(r["label"]).strip().lower() != "real":
                continue
            name = str(r["image_name"]).strip()
            path = img_dir / name if (img_dir / name).is_file() else img_dir / f"Copy of {name}"
            if not path.is_file():
                raise FileNotFoundError(f"Missing image: {path}")

            with Image.open(path) as im:
                w, h = im.size
                mode = im.mode

            rows.append({
                "split": split,
                "person": person,
                "label": label_id,
                "image": name,
                "path": str(path),
                "width": w,
                "height": h,
                "ratio": round(w / h, 4),
                "mode": mode,
            })

    return pd.DataFrame(rows)


def read_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.array(im.convert("RGB"), dtype=np.uint8)


if __name__ == "__main__":
    train_df = load_metadata(split="Train")
    test_df = load_metadata(split="Test")
    assert len(train_df) == 100 and len(test_df) == 20
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")
