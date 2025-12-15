import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import joblib 
import numpy as np

# --- Konfigurasi Halaman Streamlit ---
st.set_page_config(
    page_title="Aplikasi Prediksi Gaji",
    layout="wide"
)

# --- Nama File Data dan Model ---
FILE_NAME = "dataset_regresi_4000_baris.csv"
REGRESSION_MODEL_FILE = 'linear_regression_model.pkl'
CLASSIFICATION_MODEL_FILE = 'random_forest_model.pkl'


# --- 1. Fungsi Pemuatan Data dan Model dari File .pkl ---
@st.cache_resource
def load_resources():
    """Memuat data untuk slider dan model dari file .pkl."""
    
    # 1. Load Model dari file .pkl
    try:
        model_regresi = joblib.load(REGRESSION_MODEL_FILE)
        model_klasifikasi = joblib.load(CLASSIFICATION_MODEL_FILE)
    except FileNotFoundError:
        st.error(f"File model (.pkl) tidak ditemukan. Mohon jalankan 'pkl_train.py' terlebih dahulu.")
        return None, None, None, None
        
    # 2. Muat Data Asli (Hanya untuk rentang slider dan perhitungan R2)
    try:
        df = pd.read_csv(FILE_NAME)
    except Exception as e:
        st.error(f"Gagal memuat data asli '{FILE_NAME}'. Error: {e}")
        return None, None, None, None

    # 3. Siapkan Data Test untuk Perhitungan R2 (Harus sama seperti saat pelatihan)
    FEATURE_COLUMNS = ['usia', 'pengalaman_kerja_tahun', 'jam_kerja_per_minggu', 'pendidikan_tahun', 'jumlah_pelatihan']
    X = df[FEATURE_COLUMNS]
    y_reg = df['gaji_bulanan_juta']
    
    # Split data test untuk validasi R2
    _, X_reg_test, _, y_reg_test = train_test_split(
        X, y_reg, test_size=0.3, random_state=42
    )
    r2_test_set = (X_reg_test, y_reg_test)

    return model_regresi, model_klasifikasi, df, r2_test_set

# Muat model dan sumber daya
model_regresi, model_klasifikasi, df_data, r2_test_set = load_resources()

if model_regresi is None:
    st.stop()


# --- Judul dan Informasi ---
st.title("💰 Aplikasi Prediksi Gaji Karyawan")
st.markdown("Model dimuat dari file `.pkl`. Anda dapat memprediksi nilai gaji dan kategori gaji.")
st.divider()


# --- 2. Input dari Pengguna (Sidebar) ---
st.sidebar.header("Input Fitur Karyawan")

# Ambil range nilai dari data asli untuk Slider
usia_min, usia_max = int(df_data['usia'].min()), int(df_data['usia'].max())
pengalaman_min, pengalaman_max = int(df_data['pengalaman_kerja_tahun'].min()), int(df_data['pengalaman_kerja_tahun'].max())
jam_kerja_min, jam_kerja_max = int(df_data['jam_kerja_per_minggu'].min()), int(df_data['jam_kerja_per_minggu'].max())
pendidikan_min, pendidikan_max = int(df_data['pendidikan_tahun'].min()), int(df_data['pendidikan_tahun'].max())
pelatihan_min, pelatihan_max = int(df_data['jumlah_pelatihan'].min()), int(df_data['jumlah_pelatihan'].max())

usia = st.sidebar.slider("Usia", usia_min, usia_max, 35)
pengalaman_kerja_tahun = st.sidebar.slider("Pengalaman Kerja (Tahun)", pengalaman_min, pengalaman_max, 10)
jam_kerja_per_minggu = st.sidebar.slider("Jam Kerja per Minggu", jam_kerja_min, jam_kerja_max, 40)
pendidikan_tahun = st.sidebar.slider("Lama Pendidikan (Tahun)", pendidikan_min, pendidikan_max, 12)
jumlah_pelatihan = st.sidebar.slider("Jumlah Pelatihan yang Diikuti", pelatihan_min, pelatihan_max, 5)

# Buat dataframe input untuk prediksi
input_data = pd.DataFrame(
    [[usia, pengalaman_kerja_tahun, jam_kerja_per_minggu, pendidikan_tahun, jumlah_pelatihan]], 
    columns=['usia', 'pengalaman_kerja_tahun', 'jam_kerja_per_minggu', 'pendidikan_tahun', 'jumlah_pelatihan']
)


# --- 3. Tampilan Hasil Prediksi ---

st.header("Hasil Prediksi")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Prediksi Regresi (Nilai Gaji)")
    
    # Hitung R2 menggunakan data test yang disimpan dari fungsi cache
    X_test_r2, y_test_r2 = r2_test_set
    r2 = r2_score(y_test_r2, model_regresi.predict(X_test_r2))
    
    prediksi_regresi = model_regresi.predict(input_data)[0]
    
    st.metric(
        label="Gaji Bulanan Diprediksi (Juta Rp)", 
        value=f"Rp {prediksi_regresi:,.2f}",
        delta=f"R2 Model: {r2:.3f}"
    )
    st.caption("Prediksi menggunakan Linear Regression (dimuat dari .pkl).")

with col2:
    st.subheader("2. Prediksi Klasifikasi (Kategori Gaji)")
    
    # Prediksi model klasifikasi yang sudah dimuat dari .pkl
    prediksi_klasifikasi = model_klasifikasi.predict(input_data)[0]
    
    st.markdown("Kategori Gaji diprediksi:")
    if prediksi_klasifikasi == 'Tinggi':
        st.success(f"## **{prediksi_klasifikasi}** (Gaji di atas rata-rata)")
    elif prediksi_klasifikasi == 'Rendah':
        st.warning(f"## **{prediksi_klasifikasi}** (Gaji di bawah rata-rata)")
    else:
        st.info(f"## **{prediksi_klasifikasi}** (Gaji di sekitar rata-rata)")
        
    st.caption("Prediksi menggunakan Random Forest Classifier (dimuat dari .pkl).")


# --- 4. Tampilan Data Input ---
st.subheader("Input Data Saat Ini")
st.dataframe(input_data, use_container_width=True)