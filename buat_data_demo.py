"""Membuat DATA DEMO 100% ARTIFISIAL agar notebook bisa dijalankan tanpa data prodi.

Data ini dibangkitkan secara acak (nama, NIM, dan dosen PA fiktif). Ia hanya meniru
STRUKTUR dan pola kasar data asli, sehingga hasil modelnya TIDAK mewakili data prodi.

Pemakaian:
    python buat_data_demo.py

Keluaran (di folder yang sama; ikut diabaikan oleh .gitignore):
    data_ds_demo_18-22_v4.xlsx   angkatan 2018-2022
    data_ds_demo_23-26_v4.xlsx   angkatan 2023-2026
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)

JUMLAH = {2018: 69, 2019: 87, 2020: 108, 2021: 98, 2022: 149,
          2023: 78, 2024: 82, 2025: 105, 2026: 98}
DAERAH = ["Kab. Bombana", "Kab. Buton", "Kab. Buton Selatan", "Kab. Buton Tengah", "Kab. Buton Utara",
          "Kab. Kolaka", "Kab. Kolaka Timur", "Kab. Kolaka Utara", "Kab. Konawe", "Kab. Konawe Kepulauan",
          "Kab. Konawe Selatan", "Kab. Konawe Utara", "Kab. Muna", "Kab. Muna Barat", "Kab. Wakatobi",
          "Kota Baubau", "Kota Kendari"]
DOSEN = [f"Dosen PA {i:02d}" for i in range(1, 19)]
MK = [("nilai_algoritma_pemrograman", 1), ("nilai_teknologi_informasi", 1),
      ("nilai_basis_data", 2), ("nilai_pemrograman_dasar", 2),
      ("nilai_kecerdasan_buatan", 3), ("nilai_pemrograman_berorientasi_objek", 3),
      ("nilai_pembelajaran_mesin", 4), ("nilai_struktur_data", 4)]
KOLOM = (["NIM", "Nama", "pembimbing_akademik", "angkatan", "jenis_kelamin", "asal_daerah",
          "jalur_masuk", "golongan_ukt", "status_akhir"] +
         [f"status_sem{i}" for i in range(1, 5)] + [f"ips_sem{i}" for i in range(1, 5)] +
         ["ipk_sem4", "sks_kumulatif_sem4"] + [m for m, _ in MK] + ["jml_mk_mengulang"])


def buat_angkatan(angkatan, n):
    tidak = np.zeros(n, dtype=int)
    tidak[rng.choice(n, round(0.2 * n), replace=False)] = 1       # sekitar 20% berisiko
    z = rng.normal(size=n)
    ipk = np.clip(3.5 + 0.3 * z - 0.2 * tidak, 1.6, 3.99)

    cuti_sem = np.zeros(n, dtype=int)                             # 0 = tidak cuti
    ada_cuti = (tidak == 1) & (rng.random(n) < 0.45)              # cuti hanya pada kelompok berisiko
    cuti_sem[ada_cuti] = rng.integers(1, 5, ada_cuti.sum())

    df = pd.DataFrame({
        "NIM": [f"E1E1{angkatan % 100:02d}{i:03d}" for i in range(1, n + 1)],
        "Nama": [f"Mahasiswa {angkatan}-{i:03d}" for i in range(1, n + 1)],
        "angkatan": angkatan,
        "jenis_kelamin": rng.choice(["L", "P"], n),
        "asal_daerah": rng.choice(DAERAH, n),
        "jalur_masuk": rng.choice(["SNBP", "SNBT", "SMM"], n, p=[0.3, 0.4, 0.3]),
        "golongan_ukt": rng.choice([f"UKT-{k}" for k in range(1, 9)], n),
        "status_akhir": np.where(tidak == 1, "TIDAK", "LULUS"),
    })
    pa_kosong = rng.random(n) < (0.05 if angkatan in (2023, 2024) else 0.6)
    df["pembimbing_akademik"] = np.where(pa_kosong, None, rng.choice(DOSEN, n))

    for s in range(1, 5):
        cuti = cuti_sem == s
        df[f"status_sem{s}"] = np.where(cuti, "cuti", "aktif")
        ips = np.clip(ipk + rng.normal(0, 0.25, n), 0.8, 4.0).round(2)
        df[f"ips_sem{s}"] = np.where(cuti, np.nan, ips)
    for nama, s in MK:
        nilai = np.clip(rng.normal(70 + 10 * (ipk - 3.0), 8), 35, 96).round(1)
        df[nama] = np.where(cuti_sem == s, np.nan, nilai)

    df["ipk_sem4"] = ipk.round(2)
    sks = 91 - 20 * (cuti_sem > 0) - rng.poisson(1 + 2 * tidak)
    df["sks_kumulatif_sem4"] = np.clip(sks, 39, 91)
    df["jml_mk_mengulang"] = rng.poisson(0.15 + 0.35 * tidak)
    return df[KOLOM]


semua = pd.concat([buat_angkatan(a, n) for a, n in JUMLAH.items()], ignore_index=True)
assert semua["NIM"].is_unique and list(semua.columns) == KOLOM

for nama_file, kondisi in [("data_ds_demo_18-22_v4.xlsx", semua.angkatan <= 2022),
                           ("data_ds_demo_23-26_v4.xlsx", semua.angkatan >= 2023)]:
    with pd.ExcelWriter(nama_file) as w:
        semua[kondisi].to_excel(w, sheet_name="data_contoh", index=False)
    print("Dibuat:", nama_file, "|", int(kondisi.sum()), "baris")
