from pathlib import Path
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

IMG_SIZE = (128, 96)  # (width, height), kelipatan 8 untuk HOG


def is_signature_like(img: np.ndarray) -> tuple[bool, str]:
    """Cek kasar apakah gambar terlihat seperti tanda tangan di kertas putih."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV) if img.ndim == 3 else None

    white = float((gray > 200).mean())
    dark = float((gray < 100).mean())
    colored = float((hsv[:, :, 1] > 80).mean()) if hsv is not None else 0.0

    if white < 0.60:
        return False, "Latar gambar tidak didominasi kertas putih."
    if colored > 0.10:
        return False, "Gambar berwarna, bukan tanda tangan hitam di atas putih."
    if dark > 0.30:
        return False, "Terlalu banyak area gelap untuk sebuah tanda tangan."
    return True, ""


def preprocess(img: np.ndarray, size: tuple[int, int] = IMG_SIZE) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img.copy()

    # Otsu + open untuk mengabaikan titik debu di margin kosong
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    coords = cv2.findNonZero(clean if cv2.countNonZero(clean) > 0 else mask)

    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        pad = 4
        gray = gray[max(0, y - pad):min(gray.shape[0], y + h + pad),
                    max(0, x - pad):min(gray.shape[1], x + w + pad)]

    resized = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    lo, hi = float(resized.min()), float(resized.max())
    return (resized - lo) / (hi - lo) if hi > lo else np.zeros_like(resized, dtype=np.float32)


def augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(rng.uniform(-8, 8)), float(rng.uniform(0.92, 1.08)))
    mat[0, 2] += float(rng.uniform(-0.05, 0.05) * w)
    mat[1, 2] += float(rng.uniform(-0.05, 0.05) * h)
    warped = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=1.0)
    return np.clip(warped + float(rng.uniform(-0.08, 0.08)), 0.0, 1.0).astype(np.float32)


if __name__ == "__main__":
    from src.data_loader import load_metadata, read_rgb

    df = load_metadata(split="Train")
    samples = df.groupby("person", as_index=False).first().head(3)
    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(len(samples), 3, figsize=(9, 7))
    titles = ["Asli (RGB)", f"Preprocessed ({IMG_SIZE[0]}x{IMG_SIZE[1]})", "Augmented (Train)"]
    for r, (_, row) in enumerate(samples.iterrows()):
        raw = read_rgb(row["path"])
        proc = preprocess(raw)
        aug = augment(proc, rng)
        assert proc.shape == (IMG_SIZE[1], IMG_SIZE[0]) and 0.0 <= proc.min() <= proc.max() <= 1.0
        for c, (im, cmap) in enumerate([(raw, None), (proc, "gray"), (aug, "gray")]):
            axes[r, c].imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=1 if cmap else None)
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(titles[c], fontsize=10, fontweight="bold")
            if c == 0:
                axes[r, c].set_ylabel(row["person"], fontsize=10, fontweight="bold")

    out = Path("reports/figures/preprocessing_before_after.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    assert out.stat().st_size > 0
    print(f"Preprocessing OK: shape={proc.shape}, saved={out}")
