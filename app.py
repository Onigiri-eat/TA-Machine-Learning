import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Prediksi Harga Rumah Jakarta", page_icon="🏠", layout="centered")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


def format_rupiah(x):
    if x >= 1e9:
        return f"Rp {x/1e9:,.2f} Miliar".replace(",", "X").replace(".", ",").replace("X", ".")
    return f"Rp {x/1e6:,.0f} Juta".replace(",", ".")


try:
    bundle = load_model()
except FileNotFoundError:
    st.error("File model.joblib belum ada. Jalankan dulu: python train.py")
    st.stop()

model = bundle["model"]
kawasan_per_kota = bundle["kawasan_per_kota"]

st.title("🏠 Prediksi Harga Rumah Jakarta")
st.write("Masukkan spesifikasi rumah, lalu klik tombol untuk melihat estimasi harganya.")

col1, col2 = st.columns(2)
with col1:
    kota = st.selectbox("Kota", sorted(kawasan_per_kota.keys()))
with col2:
    kawasan = st.selectbox("Kawasan", kawasan_per_kota[kota])

col3, col4, col5 = st.columns(3)
with col3:
    kamar_tidur = st.number_input("Kamar tidur", 0, 10, 3)
with col4:
    kamar_mandi = st.number_input("Kamar mandi", 0, 10, 2)
with col5:
    carport = st.number_input("Carport", 0, 10, 1)

col6, col7 = st.columns(2)
with col6:
    luas_tanah = st.number_input("Luas tanah (m²)", 10, 5000, 150, step=10)
with col7:
    luas_bangunan = st.number_input("Luas bangunan (m²)", 10, 5000, 180, step=10)

if st.button("Prediksi Harga", type="primary"):
    data = pd.DataFrame([{
        "city": kota, "district": kawasan, "bed_rooms": kamar_tidur, "bath_rooms": kamar_mandi,
        "carport": carport, "land_area": luas_tanah, "building_area": luas_bangunan,
    }])
    # Prediksi utama + rentang (persentil 10-90 dari seluruh pohon Random Forest)
    Xt = model.named_steps["prep"].transform(data)
    semua = np.expm1(np.array([t.predict(Xt)[0] for t in model.named_steps["rf"].estimators_]))
    estimasi = float(np.expm1(model.predict(data)[0]))
    bawah, atas = np.percentile(semua, [10, 90])

    st.success(f"Estimasi harga: **{format_rupiah(estimasi)}**")
    st.write(f"Perkiraan rentang: {format_rupiah(bawah)} sampai {format_rupiah(atas)}")
    st.caption("Ini hanya estimasi dari model machine learning, bukan penilaian resmi appraisal.")

with st.expander("Tentang model"):
    m = bundle["metrik"]
    st.write(f"Algoritma: Random Forest Regressor, dilatih dengan {bundle['jumlah_data']:,} data rumah.")
    st.write(f"R² data uji: {m['r2']:.2f}  |  Median error: {m['median_error_pct']:.1f}%")
