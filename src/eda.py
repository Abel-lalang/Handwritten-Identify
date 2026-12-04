"""Visualisasi Exploratory Data Analysis (EDA) untuk dataset tanda tangan."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_loader import CLASSES, load_image_rgb, load_split_metadata

FIGURES_DIR = Path("reports/figures")


def plot_sample_signatures(df_train: pd.DataFrame, out_path: Path, n_samples: int = 3) -> None:
    """Simpan grid contoh citra tanda tangan asli untuk setiap kelas."""
    fig, axes = plt.subplots(len(CLASSES), n_samples, figsize=(9, 10))
    for row_idx, person in enumerate(CLASSES):
        subset = df_train[df_train["person"] == person].head(n_samples)
        for col_idx, (_, row) in enumerate(subset.iterrows()):
            ax = axes[row_idx, col_idx]
            ax.imshow(load_image_rgb(row["image_path"]))
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(person, fontsize=11, fontweight="bold")
            ax.set_title(f"{row['width']}x{row['height']}", fontsize=9)

    fig.suptitle("Contoh Citra Tanda Tangan Asli (Data Latih)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_distributions(df_all: pd.DataFrame, out_path: Path) -> None:
    """Simpan visualisasi keseimbangan kelas, boxplot lebar, dan sebaran dimensi."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    sns.countplot(data=df_all, x="person", hue="split", order=CLASSES, ax=axes[0])
    axes[0].set_title("Distribusi Jumlah Citra Real per Kelas")
    axes[0].set_xlabel("Pemilik")
    axes[0].set_ylabel("Jumlah Citra")

    sns.boxplot(data=df_all, x="person", y="width", order=CLASSES, ax=axes[1])
    axes[1].set_title("Sebaran Lebar Citra (px) per Kelas")
    axes[1].set_xlabel("Pemilik")
    axes[1].set_ylabel("Lebar (px)")

    sns.scatterplot(
        data=df_all, x="width", y="height", hue="person", style="split", hue_order=CLASSES, ax=axes[2]
    )
    axes[2].set_title("Korelasi Lebar vs Tinggi Citra")
    axes[2].set_xlabel("Lebar (px)")
    axes[2].set_ylabel("Tinggi (px)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_eda() -> None:
    """Jalankan EDA, cetak statistik deskriptif, dan simpan grafik ke reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_train = load_split_metadata(split="Train", only_real=True)
    df_test = load_split_metadata(split="Test", only_real=True)
    df_all = pd.concat([df_train, df_test], ignore_index=True)

    summary = df_all.groupby("person")[["width", "height", "aspect_ratio"]].agg(["mean", "min", "max"])
    print("=== Statistik Dimensi Citra Real (Train + Test) ===")
    print(summary.round(2))

    samples_path = FIGURES_DIR / "eda_samples_per_class.png"
    dist_path = FIGURES_DIR / "eda_class_and_dimensions.png"
    plot_sample_signatures(df_train, samples_path)
    plot_distributions(df_all, dist_path)

    assert samples_path.is_file() and samples_path.stat().st_size > 0
    assert dist_path.is_file() and dist_path.stat().st_size > 0
    print(f"Grafik EDA tersimpan di: {samples_path} & {dist_path}")


if __name__ == "__main__":
    run_eda()
