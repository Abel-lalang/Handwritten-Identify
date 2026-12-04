import numpy as np
from skimage.feature import hog

HOG_OPTS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "block_norm": "L2-Hys",
    "feature_vector": True,
}


def hog_features(images: np.ndarray) -> np.ndarray:
    return np.vstack([hog(img, **HOG_OPTS).astype(np.float32) for img in images])


if __name__ == "__main__":
    from src.preprocessing import IMG_SIZE

    w, h = IMG_SIZE
    expected = (w // 8 - 1) * (h // 8 - 1) * 36
    feats = hog_features(np.zeros((4, h, w), dtype=np.float32))
    assert feats.shape == (4, expected)
    print(f"HOG OK: shape={feats.shape}")
