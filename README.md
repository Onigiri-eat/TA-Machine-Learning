# Prediksi Harga Rumah Jakarta

Aplikasi web (Streamlit) untuk memprediksi harga rumah di Jakarta berdasarkan lokasi, jumlah kamar, carport, luas tanah, dan luas bangunan. Model machine learning dilatih di Google Colab, lalu disimpan ke `model.joblib` dan dipakai oleh aplikasi.

## Fitur
- Input: kota, kawasan, kamar tidur, kamar mandi, carport, luas tanah, luas bangunan
- Output: estimasi harga (Rupiah) dan perkiraan rentang harga
- Halaman "Tentang model" berisi algoritma dan metrik evaluasi

## Struktur Proyek
```
.
├── app.py                 # Aplikasi Streamlit (User Interface)
├── model.joblib           # Model hasil training dari Google Colab
├── requirements.txt       # Daftar library
├── jakarta_house.csv      # Dataset (sumber: Kaggle)
└── train.py               # training tidak perlu dijalankan karena model sudah ada (preprocessing, tuning, evaluasi) atau kalo mau mengambil model kembali bisa akses https://colab.research.google.com/drive/1YsbxMgDGDeAh87fxBtT0SF88ok27GrwH?usp=sharing
```

## Cara Menjalankan
```bash
# 1. Buat dan aktifkan virtual environment (Windows)
python -m venv venv
venv\Scripts\activate

# 2. Install library
pip install -r requirements.txt

# 3. Jalankan aplikasi
streamlit run app.py
```
Aplikasi terbuka di `http://localhost:8501`.

## Model
- Dataset: Jakarta House Price Dataset (Kaggle), 10.000 data
- Algoritma yang dibandingkan: Ridge Regression, Decision Tree, Random Forest, Gradient Boosting
- Tuning: RandomizedSearchCV dengan cross-validation
- Model terpilih: [isi nama model dari notebook]
- Hasil uji: R² (skala log) [isi], median error [isi]%

## Catatan
Hasil prediksi hanya estimasi dari model machine learning, bukan penilaian resmi appraisal.

## Penulis
[Muhammad Rusdy Muharram], [202343501418], [Machine Learning]
