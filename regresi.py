import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# Tentukan nama file
file_name = "dataset_regresi_4000_baris.csv"

# 1. Load Data
df = pd.read_csv(file_name) # Sudah terbukti bisa dibaca dengan pengaturan default

# 2. Definisikan Feature (X) dan Target (y)
target_column = 'gaji_bulanan_juta'

# X = Semua kolom selain gaji bulanan
X = df.drop(target_column, axis=1)
# y = Gaji bulanan
y = df[target_column]

# 3. Data Splitting
# Pisahkan data menjadi Training (70%) dan Testing (30%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# 4. Model Training (Linear Regression)
model = LinearRegression()
model.fit(X_train, y_train)

# 5. Prediction
y_pred = model.predict(X_test)

# 6. Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nHasil Evaluasi Model Linear Regression:")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R-squared (R2): {r2:.4f}")

# Tampilkan 5 prediksi pertama
results = pd.DataFrame({'Aktual (Juta)': y_test, 'Prediksi (Juta)': y_pred})
print("\nContoh 5 Prediksi:")
print(results.head().round(2))

# Tampilkan Koefisien Model
print("\nKoefisien Model (Pengaruh terhadap Gaji):")
coefficients = pd.Series(model.coef_, index=X.columns).sort_values(ascending=False)
print(coefficients.round(4))