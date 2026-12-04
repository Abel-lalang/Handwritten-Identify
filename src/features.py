"""Ekstraksi fitur HOG dan standardisasi fitur."""

import numpy as np
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler

HOG_PARAMS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "feature_vector": True,
}


def extract_hog(image: np.ndarray) -> np.ndarray:
    """Ekstrak vektor fitur HOG dari satu citra grayscale [0, 1]."""
    return hog(image, **HOG_PARAMS).astype(np.float32)


def extract_hog_batch(images: np.ndarray) -> np.ndarray:
    """Ekstrak fitur HOG untuk sekumpulan citra (N, H, W) menjadi matriks (N, D)."""
    return np.vstack([extract_hog(img) for img in images])


def fit_transform_scaler(X_train: np.ndarray) -> tuple[StandardScaler, np.ndarray]:
    """Fit StandardScaler hanya pada data latih lalu transformasikan."""
    scaler = StandardScaler()
    return scaler, scaler.fit_transform(X_train)


if __name__ == "__main__":
    from src.preprocessing import TARGET_SIZE

    w, h = TARGET_SIZE
    expected_dim = (w // 8 - 1) * (h // 8 - 1) * 36
    dummy = np.zeros((4, h, w), dtype=np.float32)
    feats = extract_hog_batch(dummy)
    scaler, scaled = fit_transform_scaler(feats)

    assert feats.shape == (4, expected_dim), f"Expected {(4, expected_dim)}, got {feats.shape}"
    assert scaled.shape == feats.shape
    print(f"HOG OK: shape={feats.shape}, expected_dim={expected_dim}")
