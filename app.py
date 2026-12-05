import sys
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import hog_features
from src.preprocessing import is_signature_like, preprocess

MODEL_PATH = ROOT / "models" / "svm_hog.joblib"

st.set_page_config(page_title="Identifikasi Pemilik Tanda Tangan", layout="centered")


@st.cache_resource
def load_artifact(path: str):
    return joblib.load(path)


st.title("Identifikasi Pemilik Tanda Tangan")
st.caption("Ekstraksi fitur HOG dan SVM RBF. Lima kelas: PersonA sampai PersonE.")

if not MODEL_PATH.is_file():
    st.error(f"Model tidak ditemukan: {MODEL_PATH}")
    st.info("Jalankan notebook training atau letakkan svm_hog.joblib di folder models.")
    st.stop()

try:
    artifact = load_artifact(str(MODEL_PATH))
except Exception as exc:
    st.error(f"Model gagal dimuat: {exc}")
    st.stop()

model = artifact["model"]
scaler = artifact["scaler"]
classes = artifact["classes"]

uploaded = st.file_uploader("Unggah citra tanda tangan", type=["png", "jpg", "jpeg", "bmp"])
if uploaded is None:
    st.info("Unggah citra untuk memulai prediksi.")
    st.stop()

try:
    image = Image.open(uploaded).convert("RGB")
except Exception as exc:
    st.error(f"Citra tidak bisa dibaca: {exc}")
    st.stop()

img = np.array(image, dtype=np.uint8)
signature_like, reason = is_signature_like(img)
if not signature_like:
    st.error("Gambar ini sepertinya bukan tanda tangan.")
    st.caption(f"{reason} Unggah foto tanda tangan dengan latar putih.")
    st.stop()

processed = preprocess(img)
features = hog_features(np.stack([processed]))
scaled = scaler.transform(features)

pred = int(model.predict(scaled)[0])
proba = model.predict_proba(scaled)[0]

left, right = st.columns(2)
with left:
    st.image(image, caption="Citra asli", width="stretch")
with right:
    st.image(processed, caption="Preprocessing 128 x 96", clamp=True,
             channels="GRAY", width="stretch")

st.subheader("Hasil Prediksi")
st.success(f"Pemilik: {classes[pred]}")
st.metric("Confidence", f"{proba[pred] * 100:.1f}%")

if proba[pred] < 0.5:
    st.warning("Confidence rendah. Hasil kurang yakin.")

top = np.argsort(proba)[::-1][:3]
st.table({
    "Kelas": [classes[i] for i in top],
    "Probabilitas": [f"{proba[i] * 100:.1f}%" for i in top],
})

with st.expander("Detail model"):
    st.write("Dimensi fitur HOG:", features.shape[1])
    st.write("Kelas:", ", ".join(classes))
    st.write("Classifier:", type(model).__name__)
    st.write("Model:", MODEL_PATH.relative_to(ROOT))

st.caption("Model hanya berlaku untuk lima pemilik pada dataset ini.")