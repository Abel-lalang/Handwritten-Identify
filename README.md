# Identifikasi Pemilik Tanda Tangan Berbasis Citra Menggunakan HOG dan SVM

Tugas Akhir Mata Kuliah **[IT6043] Machine Learning — Grup A**

## Anggota Kelompok
1. **71241091** — Abel Lalang Buana
2. **71241101** — Joachim Akwila Marc Uly
3. **71241161** — Moses Putra Nidji Ardiansyah

## Ringkasan Proyek
Proyek ini membangun sistem klasifikasi 5 kelas pemilik tanda tangan (`PersonA`–`PersonE`) berbasis citra tanda tangan asli (`real`) menggunakan pendekatan Machine Learning klasik:
- **Preprocessing & Augmentasi:** Konversi grayscale, cropping margin kosong, resize, normalisasi kontras, serta augmentasi khusus data latih.
- **Ekstraksi Fitur:** Histogram of Oriented Gradients (HOG) + `StandardScaler` (fit hanya pada data latih).
- **Klasifikasi:** Support Vector Machine (kernel RBF, skema One-vs-Rest) beserta model pembanding.
- **Client App:** Aplikasi web interaktif berbasis **Streamlit**.

## Struktur Direktori
```text
.
├── archive.zip             # Dataset asli (Kaggle: Signature Verification and Identification)
├── requirements.txt        # Daftar dependensi Python
├── src/                    # Modul pipeline ML (loader, EDA, preprocessing, HOG, train, evaluate)
├── app/                    # Aplikasi client Streamlit
├── models/                 # Artefak model terlatih (.joblib)
└── reports/figures/        # Visualisasi EDA, preprocessing, dan evaluasi
```

## Cara Menjalankan (Lokal)
1. Buat dan aktifkan virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Ekstrak dataset:
   ```bash
   unzip -q -o archive.zip -d dataset
   ```
