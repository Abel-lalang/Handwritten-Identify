from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_loader import CLASSES, load_metadata, read_rgb

FIGURES = Path("reports/figures")


def run_eda() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    train_df = load_metadata(split="Train")
    test_df = load_metadata(split="Test")
    df = pd.concat([train_df, test_df], ignore_index=True)

    print(df.groupby("person")[["width", "height", "ratio"]].agg(["mean", "min", "max"]).round(2))

    # Grid sampel citra per kelas
    fig, axes = plt.subplots(len(CLASSES), 3, figsize=(9, 10))
    for r, person in enumerate(CLASSES):
        for c, (_, row) in enumerate(train_df[train_df["person"] == person].head(3).iterrows()):
            ax = axes[r, c]
            ax.imshow(read_rgb(row["path"]))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(person, fontsize=11, fontweight="bold")
            ax.set_title(f"{row['width']}x{row['height']}", fontsize=9)
    fig.suptitle("Contoh Citra Tanda Tangan Asli (Data Latih)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    samples_out = FIGURES / "eda_samples_per_class.png"
    fig.savefig(samples_out, dpi=150)
    plt.close(fig)

    # Distribusi kelas & dimensi
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.countplot(data=df, x="person", hue="split", order=CLASSES, ax=axes[0])
    axes[0].set(title="Distribusi Citra Real", xlabel="Pemilik", ylabel="Jumlah")

    sns.boxplot(data=df, x="person", y="width", order=CLASSES, ax=axes[1])
    axes[1].set(title="Lebar Citra per Kelas", xlabel="Pemilik", ylabel="Lebar (px)")

    sns.scatterplot(data=df, x="width", y="height", hue="person", style="split", hue_order=CLASSES, ax=axes[2])
    axes[2].set(title="Lebar vs Tinggi", xlabel="Lebar (px)", ylabel="Tinggi (px)")

    fig.tight_layout()
    dist_out = FIGURES / "eda_class_and_dimensions.png"
    fig.savefig(dist_out, dpi=150)
    plt.close(fig)

    assert samples_out.stat().st_size > 0 and dist_out.stat().st_size > 0
    print(f"Saved: {samples_out}, {dist_out}")


if __name__ == "__main__":
    run_eda()
