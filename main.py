import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import numpy as np

# --- 1. Load Data ---
file_name = "dataset_regresi_4000_baris.csv"
df = pd.read_csv(file_name)

# --- 2. Feature Engineering (Mengubah Regresi menjadi Klasifikasi) ---
target_column = 'gaji_bulanan_juta'

# Menggunakan quantiles (qcut) untuk membagi gaji menjadi 3 kategori
# Kategori akan diberi label: Rendah, Sedang, Tinggi
try:
    df['kategori_gaji'] = pd.qcut(
        df[target_column], 
        q=3, 
        labels=['Rendah', 'Sedang', 'Tinggi']
    )
except ValueError:
    # Solusi cadangan jika qcut gagal
    bins = df[target_column].quantile([0, 1/3, 2/3, 1]).tolist()
    bins[0] = bins[0] - 1
    bins[-1] = bins[-1] + 1
    df['kategori_gaji'] = pd.cut(
        df[target_column],
        bins=bins,
        labels=['Rendah', 'Sedang', 'Tinggi'],
        include_lowest=True
    )

# --- 3. Feature/Target Split ---
# X = Fitur (selain kolom gaji asli dan kategori)
X = df.drop([target_column, 'kategori_gaji'], axis=1)
# y = Target baru
y = df['kategori_gaji']

# --- 4. Data Splitting (Train and Test) ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y # stratify memastikan kelas terdistribusi merata
)

# --- 5. Model Training (Random Forest Classifier) ---
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# --- 6. Evaluation ---
y_pred = model.predict(X_test)

# Menampilkan Classification Report
report = classification_report(y_test, y_pred)
print("Classification Report:")
print(report)