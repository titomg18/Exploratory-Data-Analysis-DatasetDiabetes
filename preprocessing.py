import pandas as pd
import numpy as np

# Baca data
df = pd.read_csv('data/diabetes.csv')

# 1. Hapus duplikasi jika ada
df.drop_duplicates(inplace=True)

# 2. Identifikasi kolom yang tidak boleh 0
kolom_tidak_boleh_nol = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

# Ganti 0 dengan NaN pada kolom tersebut
for col in kolom_tidak_boleh_nol:
    df[col] = df[col].replace(0, np.nan)

# 3. Isi missing value dengan rata-rata masing-masing kolom
for col in kolom_tidak_boleh_nol:
    mean_val = df[col].mean()
    df[col].fillna(mean_val, inplace=True)

# (Opsional) Periksa kembali apakah masih ada missing
print(df.isnull().sum())

# Simpan hasil preprocessing
df.to_csv('diabetes_bersih.csv', index=False)
print("Preprocessing selesai. File disimpan sebagai 'diabetes_bersih.csv'")
