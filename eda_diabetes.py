# Import library
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set style visualisasi
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

# Baca data hasil preprocessing
df = pd.read_csv('data/diabetes_bersih.csv')  # sesuaikan path jika perlu

# Tampilkan 5 baris pertama
print("5 data teratas:")
print(df.head())

# Informasi umum dataset
print("\nInformasi dataset:")
print(df.info())

# Statistik deskriptif
print("\nStatistik deskriptif:")
print(df.describe())

# Cek missing value (seharusnya sudah tidak ada)
print("\nJumlah missing value per kolom:")
print(df.isnull().sum())

# 1. Distribusi Target (Outcome)
plt.figure(figsize=(6,4))
sns.countplot(x='Outcome', data=df, palette='Set2')
plt.title('Distribusi Diabetes (Outcome)')
plt.xlabel('Outcome (0 = Tidak Diabetes, 1 = Diabetes)')
plt.ylabel('Jumlah')
plt.show()

# 2. Histogram semua fitur numerik
df.hist(bins=20, figsize=(15, 12), color='steelblue', edgecolor='black')
plt.suptitle('Histogram Distribusi Fitur', size=16)
plt.tight_layout()
plt.show()

# 3. Boxplot untuk melihat outlier
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.ravel()
fitur = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 
         'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']
for i, col in enumerate(fitur):
    sns.boxplot(y=df[col], ax=axes[i], color='lightblue')
    axes[i].set_title(col)
plt.tight_layout()
plt.show()

# 4. Korelasi antar fitur (heatmap)
plt.figure(figsize=(10,8))
corr = df.corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', square=True)
plt.title('Matriks Korelasi Antar Fitur')
plt.show()

# 5. Pairplot (hubungan antar fitur) dibedakan berdasarkan Outcome
sns.pairplot(df, hue='Outcome', vars=fitur, diag_kind='hist', palette='Set1')
plt.suptitle('Pairplot Fitur dengan Warna Outcome', y=1.02)
plt.show()

# 6. Perbandingan distribusi fitur antara Outcome 0 dan 1
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
axes = axes.ravel()
for i, col in enumerate(fitur):
    sns.boxplot(x='Outcome', y=col, data=df, ax=axes[i], palette='Set3')
    axes[i].set_title(f'Distribusi {col} berdasarkan Outcome')
plt.tight_layout()
plt.show()

# 7. Rata-rata setiap fitur berdasarkan Outcome
mean_by_outcome = df.groupby('Outcome').mean()
print("\nRata-rata fitur berdasarkan Outcome:")
print(mean_by_outcome)