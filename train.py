"""Training model prediksi harga rumah Jakarta (CRISP-DM: Data Preparation, Modeling, Evaluation)."""
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# 1. Load data
df = pd.read_csv("jakarta_house.csv")
print("Data awal:", df.shape)

# 2. Cleaning
df = df.drop(columns=["index"]).dropna().drop_duplicates()
df = df[
    df["price"].between(2e8, 1e11)
    & (df["bed_rooms"] <= 10)
    & (df["bath_rooms"] <= 10)
    & (df["carport"] <= 10)
    & (df["land_area"] <= 5000)
    & (df["building_area"] <= 5000)
]
print("Data setelah cleaning:", df.shape)

# 3. Fitur dan target (target di-log agar distribusi lebih seimbang)
FITUR_KAT = ["city", "district"]
FITUR_NUM = ["bed_rooms", "bath_rooms", "carport", "land_area", "building_area"]
X = df[FITUR_KAT + FITUR_NUM]
y = np.log1p(df["price"])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Pipeline: one-hot encoding + Random Forest
prep = ColumnTransformer(
    [("kat", OneHotEncoder(handle_unknown="ignore"), FITUR_KAT)],
    remainder="passthrough",
)
model = Pipeline([
    ("prep", prep),
    ("rf", RandomForestRegressor(n_estimators=150, min_samples_leaf=2, n_jobs=-1, random_state=42)),
])
model.fit(X_train, y_train)

# 5. Evaluasi (kembalikan ke Rupiah)
pred = np.expm1(model.predict(X_test))
aktual = np.expm1(y_test)
r2 = r2_score(y_test, np.log1p(pred))  # R2 pada skala log (skala yang dilatih)
r2_rp = r2_score(aktual, pred)
mae = mean_absolute_error(aktual, pred)
med_err = float(np.median(np.abs(pred - aktual) / aktual) * 100)
print(f"R2 (skala log)    : {r2:.3f}")
print(f"R2 (skala Rupiah) : {r2_rp:.3f}")
print(f"MAE               : Rp {mae/1e9:.2f} miliar")
print(f"Median error (%)  : {med_err:.1f}%")

# 6. Simpan model + info pendukung untuk aplikasi
kawasan_per_kota = {k: sorted(g["district"].unique().tolist()) for k, g in df.groupby("city")}
joblib.dump(
    {"model": model, "kawasan_per_kota": kawasan_per_kota,
     "metrik": {"r2": r2, "mae": mae, "median_error_pct": med_err}, "jumlah_data": len(df)},
    "model.joblib", compress=3,
)
print("Model tersimpan: model.joblib")
