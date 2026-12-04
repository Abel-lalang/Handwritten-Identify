# Panduan Lanjutan Proyek: Handwritten-Identify

Dokumen ini berisi daftar instalasi, status modul yang sudah selesai, serta panduan lengkap bagi anggota kelompok untuk menyelesaikan **Langkah 4, 5, dan 6** hingga presentasi akhir.

---

## 1. Repository & Tools yang Harus Diinstall

### A. Tools Sistem
- **Git**: untuk clone dan kolaborasi branch/commit
- **Python**: versi 3.10 ke atas (diuji pada Python 3.14.10) dengan dukungan `venv`
- **unzip**: untuk mengekstrak `archive.zip`

### B. Repository Proyek
```bash
git clone https://github.com/Abel-lalang/Handwritten-Identify.git
cd Handwritten-Identify
```

### C. Python Virtual Environment & Library (`requirements.txt`)
Buat virtual environment lalu install seluruh library berikut:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Daftar package di `requirements.txt`:
- `numpy` — operasi array numerik citra dan vektor fitur
- `pandas` — pembacaan CSV label dan rekap metadata
- `scikit-learn` — `StandardScaler`, `SVC` (SVM RBF), model pembanding, `StratifiedKFold`, metrik evaluasi
- `scikit-image` — ekstraksi fitur `hog`
- `opencv-python-headless` — konversi grayscale, Otsu thresholding, morfologi, crop, resize, dan augmentasi affine
- `Pillow` — pembacaan citra RGB
- `matplotlib` & `seaborn` — grafik EDA, before-after preprocessing, dan confusion matrix
- `joblib` — penyimpanan dan pemuatan model terlatih
- `streamlit` — antarmuka web client

### D. Ekstraksi Dataset & Verifikasi Awal
```bash
unzip -q -o archive.zip -d dataset
python -m src.data_loader
python -m src.eda
python -m src.preprocessing
python -m src.features
```
Semua perintah di atas harus berjalan tanpa error sebelum mengerjakan Langkah 4.

---

## 2. Status Pekerjaan Saat Ini (Selesai & Teruji)

| Langkah | File | Fungsi Utama | Output / Hasil Uji |
|---|---|---|---|
| 1. Data Loader | `src/data_loader.py` | `load_metadata`, `read_rgb` | 100 citra Train real, 20 citra Test real, otomatis tangani prefix `Copy of ` |
| 1b. EDA | `src/eda.py` | `run_eda` | `reports/figures/eda_samples_per_class.png` dan `eda_class_and_dimensions.png` |
| 2. Preprocessing | `src/preprocessing.py` | `preprocess`, `augment` | Citra grayscale ter-crop bebas noise, resize `(128, 96)`, normalisasi `[0, 1]`, plus `preprocessing_before_after.png` |
| 3. Ekstraksi Fitur | `src/features.py` | `hog_features` | Vektor HOG `5940` dimensi (`8x8` sel, `2x2` blok, `9` bin orientasi) |

---

## 3. Sisa Tugas untuk Anggota Kelompok

### Langkah 4 — Pelatihan Model & Cross-Validation (`src/train.py`)
**Tujuan:** Melatih SVM (RBF, One-vs-Rest), tuning hyperparameter, dan membandingkan dengan model lain tanpa kebocoran data.

**Spesifikasi teknis:**
1. Muat metadata Train (`load_metadata(split="Train")`) dan ubah setiap gambar menjadi citra siap pakai via `read_rgb` lalu `preprocess`.
2. Gunakan `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` pada 100 data latih asli:
   - **Penting (Anti Data Leakage):** Jalankan `augment(img, rng)` **hanya di dalam fold training** (misal 3 sampai 5 variasi per citra train), jangan augmentasi data sebelum split CV.
   - Ekstrak fitur dengan `hog_features`, lalu `fit` `StandardScaler` **hanya pada fitur fold training** dan `transform` fold validasi.
3. Lakukan tuning hyperparameter SVM (`SVC(kernel="rbf", decision_function_shape="ovr", probability=True, random_state=42)`):
   - Uji kombinasi `C` (`[0.1, 1, 10, 50]`) dan `gamma` (`["scale", 0.001, 0.0001]`).
   - Catat skor rata-rata CV (`accuracy` dan `f1_macro`).
4. Latih minimal 2 model pembanding pada skema CV yang sama:
   - Contoh: `RandomForestClassifier`, `KNeighborsClassifier`, atau `LogisticRegression`.
   - Simpan tabel perbandingan skor CV ke `reports/cv_results.csv`.
5. Latih ulang model terbaik (SVM RBF dengan `C` dan `gamma` terbaik) pada seluruh 100 citra latih (+ augmentasi) beserta `StandardScaler`.
6. Simpan artefak ke `models/svm_hog.joblib` berisi dictionary:
   ```python
   {"model": best_svm, "scaler": scaler, "classes": CLASSES}
   ```

**Verifikasi selesai:**
- Jalankan `python -m src.train` dan pastikan file `models/svm_hog.joblib` serta `reports/cv_results.csv` terbentuk.

---

### Langkah 5 — Evaluasi Akhir Data Uji (`src/evaluate.py`)
**Tujuan:** Menguji model final pada 20 citra Test (`real`) dan memastikan memenuhi target proposal (**Accuracy & Macro F1 >= 0.80**).

**Spesifikasi teknis:**
1. Muat `models/svm_hog.joblib`.
2. Muat data Test (`load_metadata(split="Test")`), proses dengan `read_rgb` dan `preprocess` (**tanpa augmentasi**).
3. Ekstrak `hog_features` dan transformasikan dengan `scaler.transform(...)`.
4. Hitung dan cetak di terminal:
   - `accuracy_score`
   - `precision_score(..., average="macro")`
   - `recall_score(..., average="macro")`
   - `f1_score(..., average="macro")`
   - `classification_report` per kelas (`PersonA`–`PersonE`)
5. Buat dan simpan grafik **Confusion Matrix** ke `reports/figures/confusion_matrix.png`.
6. Tambahkan `assert accuracy >= 0.80 and f1_macro >= 0.80` sebagai pemeriksaan target proposal.

---

### Langkah 6 — Aplikasi Client Streamlit (`app/streamlit_app.py`)
**Tujuan:** Memenuhi rancangan client program di proposal dan aspek **Deployment** pada rubrik penilaian.

**Spesifikasi teknis:**
1. Muat `models/svm_hog.joblib` menggunakan `@st.cache_resource` (jangan melatih ulang model di dalam app).
2. Sediakan widget `st.file_uploader` (format `png`, `jpg`, `jpeg`).
3. Ketika gambar diunggah:
   - Tampilkan **citra asli** dan **citra hasil `preprocess(img)`** berdampingan (`st.columns(2)`).
   - Ekstrak `hog_features`, lakukan `scaler.transform`, lalu prediksi kelas (`PersonA`–`PersonE`) dan probabilitas (`predict_proba`).
   - Tampilkan nama pemilik hasil prediksi beserta nilai confidence (%) dan grafik batang probabilitas 5 kelas.
4. Uji coba jalankan secara lokal:
   ```bash
   streamlit run app/streamlit_app.py
   ```
   Uji dengan beberapa file dari `dataset/Test/PersonA` sampai `PersonE`.

---

## 4. Pembagian Peran Kelompok & Aturan Git

### Pembagian Peran (3 Anggota)
- **Anggota 1 (71241091 — Abel Lalang Buana):** Setup repo, data loader, EDA, preprocessing, dan koordinasi integrasi pipeline.
- **Anggota 2 (71241101 — Joachim Akwila Marc Uly):** Langkah 4 (`src/train.py` — CV bebas leakage, tuning SVM, model pembanding) dan Langkah 5 (`src/evaluate.py` — metrik & confusion matrix).
- **Anggota 3 (71241161 — Moses Putra Nidji Ardiansyah):** Langkah 6 (`app/streamlit_app.py`), pengujian demo end-to-end, serta penyusunan hasil & kesimpulan di laporan akhir dan slide presentasi.

### Aturan Git Saat Kolaborasi
1. Selalu `git pull origin main` sebelum mulai coding.
2. Jangan pernah commit folder `.venv/`, `dataset/`, file `*.docx`, atau `*.pdf` (sudah ditangani oleh `.gitignore`).
3. Gunakan format **Conventional Commits** yang ringkas:
   - `feat: add SVM training and CV comparison`
   - `feat: add test set evaluation and confusion matrix`
   - `feat: add Streamlit signature prediction app`
   - `docs: update README with model results`
