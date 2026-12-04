"""Preprocessing dan augmentasi citra tanda tangan."""

from pathlib import Path
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

TARGET_SIZE = (128, 96)  # (width, height), kelipatan 8 untuk HOG


def preprocess_image(img_rgb: np.ndarray, size: tuple[int, int] = TARGET_SIZE) -> np.ndarray:
    """Konversi grayscale, crop margin kosong bebas noise, resize, dan normalisasi [0, 1]."""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY) if img_rgb.ndim == 3 else img_rgb.copy()

    # Otsu + morphological open untuk mengabaikan titik debu kecil di margin
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    coords = cv2.findNonZero(clean if cv2.countNonZero(clean) > 0 else mask)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 4
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(gray.shape[1], x + w + pad), min(gray.shape[0], y + h + pad)
        gray = gray[y0:y1, x0:x1]

    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = float(resized.min()), float(resized.max())
    if hi > lo:
        return (resized - lo) / (hi - lo)
    return np.zeros_like(resized, dtype=np.float32)


def augment_image(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Augmentasi citra latih [0, 1]: rotasi, skala, geser, dan kecerahan."""
    h, w = img.shape
    angle = float(rng.uniform(-8.0, 8.0))
    scale = float(rng.uniform(0.92, 1.08))
    tx = float(rng.uniform(-0.05, 0.05) * w)
    ty = float(rng.uniform(-0.05, 0.05) * h)

    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty

    warped = cv2.warpAffine(
        img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0
    )
    brightness = float(rng.uniform(-0.08, 0.08))
    return np.clip(warped + brightness, 0.0, 1.0).astype(np.float32)


def save_preprocessing_figure(out_path: Path = Path("reports/figures/preprocessing_before_after.png")) -> None:
    """Simpan contoh before-after preprocessing dan augmentasi untuk dokumentasi."""
    from src.data_loader import load_image_rgb, load_split_metadata

    df = load_split_metadata(split="Train", only_real=True)
    samples = df.groupby("person", as_index=False).first().head(3)
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(len(samples), 3, figsize=(9, 7))
    titles = ["Asli (RGB)", f"Preprocessed ({TARGET_SIZE[0]}x{TARGET_SIZE[1]})", "Augmented (Train)"]
    for r, (_, row) in enumerate(samples.iterrows()):
        raw = load_image_rgb(row["image_path"])
        proc = preprocess_image(raw)
        aug = augment_image(proc, rng)
        for c, (img, cmap) in enumerate([(raw, None), (proc, "gray"), (aug, "gray")]):
            ax = axes[r, c]
            ax.imshow(img, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(titles[c], fontsize=10, fontweight="bold")
            if c == 0:
                ax.set_ylabel(row["person"], fontsize=10, fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    from src.data_loader import load_image_rgb, load_split_metadata

    df = load_split_metadata(split="Train", only_real=True)
    sample = load_image_rgb(df.iloc[0]["image_path"])
    proc = preprocess_image(sample)
    aug = augment_image(proc, np.random.default_rng(42))

    assert proc.shape == (TARGET_SIZE[1], TARGET_SIZE[0]) and proc.dtype == np.float32
    assert 0.0 <= float(proc.min()) <= float(proc.max()) <= 1.0
    assert aug.shape == proc.shape and 0.0 <= float(aug.min()) <= float(aug.max()) <= 1.0

    out = Path("reports/figures/preprocessing_before_after.png")
    save_preprocessing_figure(out)
    assert out.is_file() and out.stat().st_size > 0
    print(f"Preprocessing OK: shape={proc.shape}, figure={out}")
