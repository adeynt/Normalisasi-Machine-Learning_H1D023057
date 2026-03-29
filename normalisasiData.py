import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

id_pasien = ["P-001", "P-002", "P-003", "P-004", "P-005"]

usia = np.array([[22], [35], [48], [61], [74]])
td_sistolik = np.array([[115], [128], [140], [155], [170]])
berat_badan = np.array([[52], [68], [75], [82], [90]])

minmax_scaler = MinMaxScaler()

usia_mm = minmax_scaler.fit_transform(usia)
td_mm = minmax_scaler.fit_transform(td_sistolik)
berat_mm = minmax_scaler.fit_transform(berat_badan)

print("Min-Max Normalization")
for i in range(len(id_pasien)):
    print(id_pasien[i], "-> Usia:", round(usia_mm[i][0], 3),
          ", TD Sistolik:", round(td_mm[i][0], 3),
          ", Berat Badan:", round(berat_mm[i][0], 3))

print()

z_scaler = StandardScaler()
berat_z = z_scaler.fit_transform(berat_badan)

mu = z_scaler.mean_[0]
varian = z_scaler.var_[0]
sigma = np.sqrt(varian)

print("Rata-rata (μ) =", round(mu, 2))
print("Varians =", round(varian, 2))
print("Standar Deviasi (σ) =", round(sigma, 2))
print()

print("Z-Score Berat Badan")
for i in range(len(id_pasien)):
    print(id_pasien[i], "->", round(berat_z[i][0], 3))