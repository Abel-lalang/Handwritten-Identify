# Identifikasi Pemilik Tanda Tangan Berbasis Citra Menggunakan Ekstraksi Fitur HOG dan Algoritma Support Vector Machine

Tugas Akhir Mata Kuliah `[IT6043] Machine Learning`, Grup A.

## 1. Ringkasan

Proyek ini mengklasifikasikan tanda tangan real ke dalam lima pemilik, `PersonA` sampai `PersonE`. Pipeline memakai metode machine learning klasik:

1. Preprocessing citra: grayscale, Otsu, crop, resize `128x96`, normalisasi `[0, 1]`.
2. Augmentasi affine pada data latih saja.
3. Ekstraksi fitur Histogram of Oriented Gradients, 5940 dimensi.
4. Standardisasi fitur dengan `StandardScaler`.
5. Klasifikasi SVM kernel RBF, skema One-vs-Rest.
6. Perbandingan dengan RandomForest dan KNN.
7. Aplikasi demo Streamlit untuk prediksi satu citra.

Target proposal: accuracy dan macro F1 minimal `0.80` pada data uji.

## 2. Anggota Kelompok

| NIM | Nama | Peran |
|---|---|---|
| 71241091 | Abel Lalang Buana | EDA, preprocessing, integrasi notebook |
| 71241101 | Joachim Akwila Marc Uly | CV, tuning SVM, evaluasi dalam notebook |
| 71241161 | Moses Putra Nidji Ardiansyah | Aplikasi Streamlit, demo, laporan, slide |

## 3. Status Pekerjaan

| Langkah | File | Status | Keterangan |
|---|---|---|---|
| 1. Data loader | `src/data_loader.py` | Selesai | 100 citra latih, 20 citra uji |
| 1b. EDA | `notebooks/identifikasi_pemilik_tanda_tangan.ipynb` | Selesai | Statistik, visualisasi, contoh preprocessing |
| 2. Preprocessing | `src/preprocessing.py` | Selesai | Crop, resize, normalisasi, augmentasi |
| 3. Ekstraksi fitur | `src/features.py` | Selesai | HOG, 5940 dimensi |
| 4. Training dan CV | `notebooks/identifikasi_pemilik_tanda_tangan.ipynb` | Selesai | Tuning SVM, model pembanding, artefak model |
| 5. Evaluasi uji | `notebooks/identifikasi_pemilik_tanda_tangan.ipynb` | Selesai | Metrik, classification report, confusion matrix |
| 6. Client Streamlit | `app/streamlit_app.py` | Selesai | Upload citra, prediksi kelas, dan confidence |
| 7. Laporan dan slide | `Laporan Akhir ML.docx` | Perlu diperbarui | Masukkan angka hasil notebook |

## 4. Struktur Direktori

```text
.
├── archive.zip                         # Dataset sumber dari Kaggle
├── dataset/                            # Hasil ekstraksi, tidak di-commit
│   ├── CSV files/{Train,Test}/         # Label image_name dan label
│   └── {Train,Test}/Person{A..E}/      # Citra PNG
├── notebooks/
│   └── identifikasi_pemilik_tanda_tangan.ipynb  # EDA, training, evaluasi
├── src/
│   ├── data_loader.py                  # load_metadata, read_rgb
│   ├── eda.py                          # Fungsi run_eda
│   ├── features.py                     # hog_features
│   └── preprocessing.py                # preprocess, augment
├── app/                                # Aplikasi Streamlit
├── models/
│   └── svm_hog.joblib                  # Artefak model, hasil notebook
├── reports/
│   ├── cv_results.csv                  # Tabel hasil cross validation
│   └── figures/                        # Grafik EDA, preprocessing, confusion matrix
├── requirements.txt
├── HANDOVER.md
└── README.md
```

## 5. Cara Menjalankan

### 5.1 Lingkungan

Jalankan semua perintah dari root repo.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install jupyter
unzip -q -o archive.zip -d dataset
```

### 5.2 Notebook tunggal

```bash
jupyter notebook
```

Buka `notebooks/identifikasi_pemilik_tanda_tangan.ipynb`, lalu jalankan sel dari atas ke bawah. Notebook ini berdiri sendiri. Semua fungsi ditulis di dalam notebook. Tidak ada import dari folder src. Urutan bagian mengikuti file Word dan rubrik penilaian. Notebook ini menghasilkan:

- `reports/figures/eda_samples_per_class.png`
- `reports/figures/eda_class_and_dimensions.png`
- `reports/figures/preprocessing_before_after.png`
- `reports/cv_results.csv`
- `models/svm_hog.joblib`
- `reports/figures/confusion_matrix.png`

Notebook mengakhiri proses dengan `assert acc >= 0.80 and f1 >= 0.80`. Jika assert gagal, periksa dulu CV, distribusi kelas, dan confusion matrix. Jangan langsung mengubah hyperparameter.

### 5.3 Pemeriksaan cepat tanpa Jupyter

Modul lama masih bisa dijalankan langsung:

```bash
python -m src.data_loader
python -m src.eda
python -m src.preprocessing
python -m src.features
```

## 6. Aturan Anti Data Leakage

Aturan ini wajib dipatuhi saat mengubah notebook.

1. `augment()` berjalan di dalam loop fold, hanya pada data latih fold.
2. `StandardScaler.fit()` hanya menerima fitur dari data latih fold.
3. Data uji tidak diaugmentasi.
4. Hyperparameter ditetapkan dari hasil CV, bukan dari data uji.
5. Data uji dipakai sekali untuk evaluasi akhir.

Pelanggaran aturan ini membuat skor CV naik tetapi hasil uji tidak dapat dipertanggungjawabkan.

## 7. Detail Metodologi

### Dataset

Sumber: Kaggle, `Signature Verification and Identification`. URL: https://www.kaggle.com/datasets/omgits0mar/signature-verification-and-identification. File: `archive.zip`.

| Split | Real per kelas | Forged per kelas | Total real |
|---|---:|---:|---:|
| Train | 20 | 20 | 100 |
| Test | 4 | 4 | 20 |

Notebook hanya memakai citra `real`. Citra `forged` tidak dipakai karena target adalah identitas pemilik, bukan deteksi pemalsuan.

### Preprocessing

- Konversi RGB ke grayscale.
- Threshold Otsu dan morphological open untuk membuang debu.
- Crop bounding box dengan margin 4 px.
- Resize ke `128x96`.
- Normalisasi min-max ke `[0, 1]`.

### Fitur

`skimage.feature.hog` dengan `orientations=9`, `pixels_per_cell=(8, 8)`, `cells_per_block=(2, 2)`, `block_norm="L2-Hys"`. Dimensi hasil: `(128/8 - 1) * (96/8 - 1) * 4 * 9 = 5940`.

### Cross Validation

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- Augmentasi 3 variasi per citra di dalam fold latih.
- Grid SVM: `C` pada `[0.1, 1, 10, 50]`, `gamma` pada `["scale", 0.001, 0.0001]`.
- Model pembanding: RandomForest 100 pohon dan KNN `k=3`.
- Metrik: accuracy dan macro F1.

### Model Final

SVM RBF dengan `decision_function_shape="ovr"` dan `probability=True`. Latih ulang pada seluruh 100 citra latih plus 4 variasi augmentasi per citra. Artefak disimpan sebagai dictionary:

```python
{"model": best_svm, "scaler": scaler, "classes": CLASSES}
```

### Evaluasi

Metrik yang dicetak: accuracy, macro precision, macro recall, macro F1, classification report per kelas, dan confusion matrix.

Dengan 20 citra uji, satu kesalahan bernilai `0.05` accuracy. Target `0.80` berarti maksimal empat kesalahan.

## 8. Deployment Streamlit

Vercel tidak mendukung aplikasi Streamlit. Streamlit membutuhkan proses Python yang terus berjalan dan koneksi WebSocket. Gunakan Streamlit Community Cloud.

### Langkah deploy

1. Pastikan `models/svm_hog.joblib` sudah di-commit.
2. Pastikan `requirements.txt` berisi semua dependensi.
3. Gunakan `app/streamlit_app.py` yang sudah ada.
4. Buka `https://share.streamlit.io`.
5. Hubungkan akun GitHub.
6. Pilih repo `Abel-lalang/Handwritten-Identify`, branch `main`, main file path `app/streamlit_app.py`.
7. Deploy, lalu bagikan URL publik kepada teman dan dosen.

Aplikasi gratis Streamlit Cloud berhenti setelah sekitar 12 jam tanpa pengunjung. Kunjungan pertama setelah itu membutuhkan waktu bangun. Untuk aplikasi yang selalu aktif, gunakan Render, Railway, Fly.io, atau Hugging Face Spaces.

### Isi minimal `app/streamlit_app.py`

- `@st.cache_resource` untuk memuat model.
- `st.file_uploader` dengan tipe `png`, `jpg`, `jpeg`.
- Tampilkan citra asli dan hasil `preprocess()` berdampingan.
- Prediksi kelas dan probabilitas lima kelas.
- Jangan melatih model di dalam aplikasi.

## 9. Alur Git

```bash
git pull origin main
git checkout -b feat/nama-pekerjaan
git add file-yang-diubah
git commit -m "feat: deskripsi singkat"
git push origin feat/nama-pekerjaan
```

Jangan commit `.venv/`, `dataset/`, `Laporan Akhir ML.docx`, atau `Rubrik_ML.pdf`. Semua sudah ditangani `.gitignore`.

Format commit: `feat:`, `fix:`, `docs:`, atau `chore:`.

## 10. Pemetaan Rubrik

| Kriteria | Bobot | Bukti di repo |
|---|---:|---|
| Dataset | 4 | `README.md` bagian 7, `archive.zip`, tabel jumlah citra |
| EDA | 5 | `notebooks/identifikasi_pemilik_tanda_tangan.ipynb`, tiga grafik di `reports/figures/` |
| Preprocessing | 5 | `src/preprocessing.py`, `preprocessing_before_after.png` |
| Training dan Testing | 6 | `notebooks/identifikasi_pemilik_tanda_tangan.ipynb`, `cv_results.csv`, `confusion_matrix.png` |
| Laporan dan Presentasi | 5 | Laporan akhir, slide, demo Streamlit |

## 11. Troubleshooting

| Masalah | Solusi |
|---|---|
| `ModuleNotFoundError: src` | Jalankan notebook dari root repo, atau biarkan baris `sys.path.insert` di sel pertama bekerja |
| File CSV tidak ketemu | Ulangi `unzip -q -o archive.zip -d dataset` |
| `assert` target gagal | Periksa `cv_results.csv` dan confusion matrix sebelum mengubah parameter |
| Model tidak termuat di Streamlit | Pastikan `models/svm_hog.joblib` masuk Git |
| Jupyter tidak ada | Jalankan `pip install jupyter` di dalam virtual environment |
