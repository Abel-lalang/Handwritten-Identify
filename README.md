# Identifikasi Pemilik Tanda Tangan

Proyek akhir mata kuliah Machine Learning. Tanda tangan dikenali ke salah satu
dari lima pemilik (PersonA sampai PersonE) memakai fitur HOG dan classifier SVM.

## Anggota Kelompok

| NIM | Nama |
|---|---|
| 71241091 | Abel Lalang Buana |
| 71241101 | Joachim Akwila Marc Uly |
| 71241161 | Moses Putra Nidji Ardiansyah |

## Dataset

Sumber: [Signature Verification and Identification](https://www.kaggle.com/datasets/omgits0mar/signature-verification-and-identification) di Kaggle.

Yang dipakai hanya tanda tangan asli, 100 citra latih dan 20 citra uji, terbagi
rata untuk lima orang. Notebook mengunduh dataset otomatis lewat `kagglehub`.

## Cara Kerja

1. Citra diubah ke grayscale, di-crop, lalu di-resize ke 128x96.
2. Fitur HOG diambil dari setiap citra.
3. Fitur distandarkan, lalu diklasifikasikan dengan SVM kernel RBF.
4. Sebagai pembanding, dicoba juga RandomForest dan KNN.

## Struktur Folder

```text
.
├── app.py                  # Aplikasi Streamlit
├── notebooks/
│   └── tanda_tangan.ipynb  # EDA, training, dan evaluasi
├── src/
│   ├── data_loader.py      # Membaca metadata dan citra
│   ├── preprocessing.py    # Preprocessing dan augmentasi
│   └── features.py         # Ekstraksi fitur HOG
├── models/
│   └── svm_hog.joblib      # Model hasil training
├── reports/
│   ├── cv_results.csv      # Hasil cross validation
│   └── figures/            # Grafik EDA dan evaluasi
├── requirements.txt
└── README.md
```

## Menjalankan

Pasang dependensi:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Jalankan notebook (butuh Jupyter):

```bash
pip install jupyter
jupyter notebook notebooks/tanda_tangan.ipynb
```

Jalankan aplikasi:

```bash
streamlit run app.py
```

## Hasil

- Cross validation 5-fold, macro F1 rata-rata: **0.9898**
- Data uji 20 citra: **20/20 benar** (accuracy 1.0)

Model terbaik memakai SVM RBF dengan `C=1` dan `gamma=0.0001`.

## Deploy

Aplikasi bisa dijalankan gratis di [Streamlit Community Cloud](https://share.streamlit.io).
Pilih repo ini, branch `main`, lalu isi main file path dengan `app.py`.
