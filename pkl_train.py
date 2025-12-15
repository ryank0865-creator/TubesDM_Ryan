# pkl_train.py
# SCRIPT INI HANYA PERLU DIJALANKAN SEKALI UNTUK MENYIMPAN MODEL

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
import joblib
import math

FILE_NAME = "dataset_regresi_4000_baris.csv"

try:
    df = pd.read_csv(FILE_NAME)
except Exception as e:
    print(f"ERROR: Gagal memuat data. Pastikan file CSV ada. Error: {e}")
    exit()

# --- Definisikan Fitur dan Target ---
FEATURE_COLUMNS = ['usia', 'pengalaman_kerja_tahun', 'jam_kerja_per_minggu', 'pendidikan_tahun', 'jumlah_pelatihan']
X = df[FEATURE_COLUMNS]
y_reg = df['gaji_bulanan_juta']

# --- Klasifikasi Setup (Binning) ---
target_column = 'gaji_bulanan_juta'
try:
    df['kategori_gaji'] = pd.qcut(df[target_column], q=3, labels=['Rendah', 'Sedang', 'Tinggi'])
except Exception:
    bins = df[target_column].quantile([0, 1/3, 2/3, 1]).tolist()
    bins[0] = bins[0] - 1
    bins[-1] = bins[-1] + 1
    df['kategori_gaji'] = pd.cut(df[target_column], bins=bins, labels=['Rendah', 'Sedang', 'Tinggi'], include_lowest=True)
y_cls = df['kategori_gaji']


# --- Pelatihan dan Penyimpanan Model ---

# 1. Regresi
X_reg_train, _, y_reg_train, _ = train_test_split(X, y_reg, test_size=0.3, random_state=42)
model_regresi = LinearRegression()
model_regresi.fit(X_reg_train, y_reg_train)
joblib.dump(model_regresi, 'linear_regression_model.pkl')
print("Model Regresi Linier berhasil disimpan: linear_regression_model.pkl")

# 2. Klasifikasi
X_cls_train, _, y_cls_train, _ = train_test_split(X, y_cls, test_size=0.3, random_state=42, stratify=y_cls)
model_klasifikasi = RandomForestClassifier(n_estimators=100, random_state=42)
model_klasifikasi.fit(X_cls_train, y_cls_train)
joblib.dump(model_klasifikasi, 'random_forest_model.pkl')
print("Model Klasifikasi Random Forest berhasil disimpan: random_forest_model.pkl")