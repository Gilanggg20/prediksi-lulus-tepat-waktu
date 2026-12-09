# Prediksi Lulus Tepat Waktu: Sistem Peringatan Dini untuk Dosen PA

Proyek 2 mata kuliah Data Science (EEA65052), Program Studi Teknik Informatika, Universitas Halu Oleo.

Sistem ini menandai mahasiswa yang berisiko **lulus lebih dari 8 semester** sejak akhir semester 4, supaya dosen Pembimbing Akademik (PA) sempat mendampingi. Hasil prediksi dipakai untuk **menawarkan pendampingan, bukan untuk sanksi**, dan keputusan akhir tetap di tangan dosen PA dan Ketua Program Studi.

> **Data tidak disertakan.** Dataset berisi data mahasiswa dan dosen (sintetis, mengikuti struktur data prodi) dan tidak boleh diunggah ke repositori publik. Lihat bagian [Data](#data) dan [Etika dan privasi](#etika-dan-privasi).

## Daftar isi

- [Ringkasan metode](#ringkasan-metode)
- [Pembagian data](#pembagian-data)
- [Fitur](#fitur)
- [Struktur repositori](#struktur-repositori)
- [Library yang dipakai](#library-yang-dipakai)
- [Instalasi](#instalasi)
- [Cara menggunakan](#cara-menggunakan)
- [Data](#data)
- [Menjalankan tanpa data asli (data demo)](#menjalankan-tanpa-data-asli-data-demo)
- [Isi notebook](#isi-notebook)
- [Keluaran](#keluaran)
- [Melihat hasil MLflow](#melihat-hasil-mlflow)
- [Parameter yang dapat diubah](#parameter-yang-dapat-diubah)
- [Hasil](#hasil)
- [Keterbatasan](#keterbatasan)
- [Etika dan privasi](#etika-dan-privasi)
- [Pemecahan masalah](#pemecahan-masalah)

## Ringkasan metode

| Aspek | Keterangan |
|---|---|
| Target | `LULUS` (≤ 8 semester) = 1, `TIDAK` (> 8 semester) = 0. Kelas yang dideteksi adalah kelas berisiko (0) |
| Model | DummyClassifier (baseline), Logistic Regression, Random Forest, Gradient Boosting |
| Ketidakseimbangan kelas | SMOTENC di dalam pipeline, hanya pada data latih tiap fold |
| Validasi | Validasi temporal (latih angkatan lama, uji angkatan terbaru) dan Stratified 5-Fold pada data latih |
| Pemilihan model | Berdasarkan F1 kelas TIDAK pada validasi silang. Logistic Regression dipilih bila tertinggal paling banyak 0,02 dari yang terbaik |
| Kalibrasi | Sigmoid (`CalibratedClassifierCV`), agar skor menjadi peluang yang wajar |
| Ambang | Ditentukan dari kapasitas pendampingan dosen PA, memakai prediksi out-of-fold data latih |
| Evaluasi | Recall, precision, dan F1 kelas TIDAK, ROC-AUC, confusion matrix |
| Interpretasi | Permutation importance (global) dan tiga faktor terbesar per mahasiswa |
| Keadilan | Recall dan persentase ditandai per jenis kelamin, kelompok asal daerah (Kepulauan dan Bukan Kepulauan), dan jalur masuk |
| Pelacakan eksperimen | MLflow (parameter, metrik, tabel, gambar, dan model) |
| Anonimisasi | NIM diubah menjadi ID anonim dengan SHA-256 dan salt rahasia; nama dihapus |

## Pembagian data

| Kelompok | Angkatan | Jumlah | Peran |
|---|---|---|---|
| Data latih | 2018–2021 | 362 | Melatih model, validasi silang, memilih model dan ambang |
| Data uji temporal | 2022 | 149 | Evaluasi akhir, dipakai sekali |
| Data prediksi | 2023–2024 | 160 | Riwayat semester 1–4 lengkap; `status_akhir` dibuang; dihitung risikonya |
| Tidak dipakai | 2025–2026 | 203 | Nilai sampai semester 4 belum lengkap |

## Fitur

22 fitur, semuanya diketahui paling lambat di akhir semester 4.

- **Numerik (15):** `ips_sem1`–`ips_sem4`, `ipk_sem4`, `sks_kumulatif_sem4`, `jml_mk_mengulang`, dan delapan nilai MK kunci (`nilai_algoritma_pemrograman`, `nilai_teknologi_informasi`, `nilai_basis_data`, `nilai_pemrograman_dasar`, `nilai_kecerdasan_buatan`, `nilai_pemrograman_berorientasi_objek`, `nilai_pembelajaran_mesin`, `nilai_struktur_data`).
- **Kategorikal (7):** `asal_daerah`, `jalur_masuk`, `golongan_ukt`, `status_sem1`–`status_sem4` (`aktif` atau `cuti`).

Tidak dipakai sebagai fitur: `NIM`, `Nama`, `angkatan`, `pembimbing_akademik`, `jenis_kelamin` (tetap diaudit pada bagian keadilan), dan semua yang baru diketahui setelah semester 4 (lama studi, IPK akhir, tanggal lulus, status TA) untuk mencegah kebocoran target.

**Catatan nilai kosong:** nilai IPS dan nilai MK yang kosong berarti mahasiswa **cuti** pada semester itu, bukan data hilang. Baris tersebut tidak dihapus; nilainya diimputasi dengan median di dalam pipeline.

## Struktur repositori

```
prediksi-lulus-tepat-waktu/
├── Prediksi_Lulus_Tepat_Waktu.ipynb   # notebook utama (seluruh alur)
├── buat_data_demo.py                  # membuat data demo artifisial (tanpa data asli)
├── requirements.txt                   # daftar library
├── README.md
├── .gitignore                         # mencegah data dan hasil berisi identitas ikut ter-commit
│
│   # Dibuat otomatis saat notebook dijalankan (tidak ikut di-commit):
├── kunci_id_PRIVAT.csv                # kunci NIM <-> ID anonim
├── hasil_prediksi_INTERNAL.csv        # hasil prediksi dengan NIM dan nama
├── hasil_prediksi_publik.csv          # hasil prediksi tanpa NIM dan nama
├── model_lulus_tepat_waktu.joblib     # model, ambang, daftar fitur
├── mlflow.db, mlruns/                 # pelacakan MLflow
└── artefak/                           # tabel dan gambar agregat (tanpa identitas)
```

## Library yang dipakai

Python 3.10 atau lebih baru. Dikembangkan dan diuji dengan Python 3.12.

| Library | Fungsi | Diuji dengan |
|---|---|---|
| pandas, numpy | Pengolahan data | 3.0, 2.5 |
| scikit-learn | Pipeline, model, validasi silang, kalibrasi, metrik, permutation importance | 1.9 |
| imbalanced-learn | SMOTENC dan pipeline yang mendukung oversampling | 0.14 |
| mlflow | Pelacakan eksperimen dan model | 3.18 |
| matplotlib, seaborn | Visualisasi | 3.11, 0.13 |
| openpyxl | Membaca file Excel (`.xlsx`) | 3.1 |
| joblib | Menyimpan model | 1.6 |
| jupyter | Menjalankan notebook | |

Versi minimum ada di `requirements.txt`.

## Instalasi

```bash
git clone https://github.com/<username>/prediksi-lulus-tepat-waktu.git
cd prediksi-lulus-tepat-waktu

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Cara menggunakan

### Opsi A: Google Colab

1. Unggah `Prediksi_Lulus_Tepat_Waktu.ipynb` ke Colab.
2. Jalankan sel instalasi (`%pip install ...`) di bagian awal.
3. Jalankan sel pembacaan data. Saat diminta, unggah dua file data:
   `data_ds_terisi_18-22_v4.xlsx` dan `data_ds_terisi_23-26_v4.xlsx`.
4. Jalankan sel berikutnya secara berurutan (*Run all*). Di sel anonimisasi, masukkan salt rahasia pada kotak yang muncul.
5. Sebelum sesi berakhir, **unduh** hasil yang dibutuhkan (`hasil_prediksi_INTERNAL.csv`, `mlflow.db`, folder `mlruns`, folder `artefak`), karena file di Colab hilang saat sesi berakhir.

### Opsi B: Lokal

1. Salin kedua file data ke folder yang sama dengan notebook.
2. Jalankan:

   ```bash
   jupyter notebook Prediksi_Lulus_Tepat_Waktu.ipynb
   ```
3. Pilih *Run all*, lalu masukkan salt rahasia saat diminta.

Untuk menjalankan tanpa kotak input (misalnya di server), atur salt lewat variabel lingkungan sebelum membuka notebook:

```bash
export SALT_NIM="isi-salt-anda"      # Windows (PowerShell): $env:SALT_NIM="isi-salt-anda"
```

> Simpan salt Anda. Salt yang berbeda menghasilkan ID anonim yang berbeda, sehingga hasil tidak dapat dicocokkan dengan hasil sebelumnya.

## Data

Notebook membaca sheet `data_contoh` dari dua file Excel:

| File | Isi |
|---|---|
| `data_ds_terisi_18-22_v4.xlsx` | Angkatan 2018–2022 (data latih dan uji) |
| `data_ds_terisi_23-26_v4.xlsx` | Angkatan 2023–2026 (data prediksi dan angkatan yang tidak dipakai) |

Kolom yang diharapkan (28 kolom): `NIM`, `Nama`, `pembimbing_akademik`, `angkatan`, `jenis_kelamin`, `asal_daerah`, `jalur_masuk`, `golongan_ukt`, `status_akhir`, `status_sem1`–`status_sem4`, `ips_sem1`–`ips_sem4`, `ipk_sem4`, `sks_kumulatif_sem4`, delapan kolom `nilai_*` MK kunci, dan `jml_mk_mengulang`. Sel yang tidak tersedia dikosongkan, bukan diisi 0.

File data **tidak ada di repositori ini**. Mintalah dari dosen pengampu atau admin prodi, atau gunakan [data demo](#menjalankan-tanpa-data-asli-data-demo).

## Menjalankan tanpa data asli (data demo)

Data asli tidak ada di repositori. Supaya penguji atau siapa pun tetap dapat menjalankan notebook, tersedia `buat_data_demo.py` yang membuat **data 100% artifisial** dengan struktur yang sama (28 kolom, angkatan 2018–2026, nama dan dosen PA fiktif):

```bash
python buat_data_demo.py
```

Perintah ini membuat dua file di folder yang sama:

- `data_ds_demo_18-22_v4.xlsx`
- `data_ds_demo_23-26_v4.xlsx`

Lalu jalankan notebook seperti biasa. Notebook mengenali file berdasarkan pola nama (`18-22`, `23-26`, dan `v4`), sehingga file demo terbaca otomatis.

Hal yang perlu diingat:

- **Hasilnya tidak mewakili data prodi.** Angka dan model terpilih akan berbeda dari bagian [Hasil](#hasil); itu wajar.
- **Jangan menaruh data asli dan data demo bersamaan** di folder yang sama. Notebook memakai file bernama sesuai pola yang paling baru diubah.
- File demo ikut diabaikan oleh `.gitignore`, jadi tidak ter-commit; yang di-commit hanya skripnya.

Untuk menjalankan dengan **data asli**, minta kedua file `data_ds_terisi_*_v4.xlsx` dari dosen pengampu atau admin prodi lewat jalur yang diizinkan (folder prodi, bukan GitHub).

## Isi notebook

| Bagian | Isi |
|---|---|
| 1 | Membaca data, anonimisasi SHA-256, membentuk target, membagi data menurut angkatan |
| 2 | EDA hanya pada data latih: distribusi target, bukti bahwa nilai kosong berarti cuti, hubungan fitur dengan target, korelasi |
| 3 | Menentukan 22 fitur (dengan pengecekan fitur terlarang) dan membangun pipeline |
| 4 | Stratified 5-Fold untuk empat model; hasilnya dicatat di MLflow |
| 5 | Memilih model, kalibrasi, analisis ambang, dan ambang sesuai kapasitas dosen PA |
| 6 | Evaluasi pada data uji 2022, permutation importance, audit keadilan |
| 7 | Mencatat model final ke MLflow |
| 8 | Prediksi angkatan 2023–2024, tiga faktor terbesar per mahasiswa, ringkasan per dosen PA, ekspor |

## Keluaran

| Berkas | Isi | Boleh dipublikasikan? |
|---|---|---|
| `hasil_prediksi_INTERNAL.csv` | NIM, nama, dosen PA, peluang risiko, status, tiga faktor | **Tidak** |
| `kunci_id_PRIVAT.csv` | Kunci NIM dan nama ke ID anonim | **Tidak** |
| `hasil_prediksi_publik.csv` | ID anonim, kode PA, peluang risiko, status, tiga faktor | Hanya bila diizinkan dosen pengampu |
| `model_lulus_tepat_waktu.joblib` | Model terkalibrasi, ambang, daftar fitur, nilai acuan | Sebaiknya tidak |
| `artefak/` | Tabel CV, analisis ambang, evaluasi uji, importance, keadilan, dan gambar | Agregat, tanpa identitas |

Kolom hasil prediksi: `peluang_risiko` (0–1), `status` (`Perlu Pendampingan` atau `Belum Perlu`), dan `faktor_1`–`faktor_3`. Tiga faktor dihitung dengan mengganti satu fitur mahasiswa dengan nilai tipikal mahasiswa yang lulus tepat waktu, lalu melihat seberapa turun peluang risikonya. Ini penjelasan model, bukan bukti sebab-akibat.

### Memuat model yang tersimpan

```python
import joblib
paket = joblib.load("model_lulus_tepat_waktu.joblib")
model, ambang, fitur = paket["model"], paket["ambang"], paket["fitur"]

# X_baru: DataFrame dengan 22 kolom fitur yang sama (nama kolom harus identik)
risiko = model.predict_proba(X_baru[fitur])[:, 0]   # peluang TIDAK lulus tepat waktu
perlu_pendampingan = risiko >= ambang
```

> Berkas `.joblib` dapat menjalankan kode saat dimuat. Muat hanya berkas yang Anda buat sendiri atau yang berasal dari sumber tepercaya.

## Melihat hasil MLflow

Jalankan di folder yang sama dengan notebook:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Buka `http://localhost:5000`, lalu pilih eksperimen **Prediksi Risiko Kelulusan Mahasiswa**. Di sana terdapat empat run validasi silang (`CV - <model>`) dan satu run `<model> - Final Model` yang memuat parameter, metrik uji, hasil keadilan, tabel, gambar, dan model.

## Parameter yang dapat diubah

Di sel setup (bagian 1.1):

| Parameter | Default | Fungsi |
|---|---|---|
| `RANDOM_STATE` | 42 | Keterulangan hasil |
| `KAPASITAS_PER_DOSEN` | 2 | Jumlah mahasiswa yang sanggup didampingi tiap dosen PA. **Ini asumsi**; sesuaikan dengan kondisi prodi |
| `AMBANG_MANUAL` | `None` | Isi angka 0–1 untuk menimpa ambang otomatis |

## Hasil

Hasil pada data uji angkatan 2022 (30 mahasiswa berisiko dari 149), dengan model Logistic Regression terkalibrasi dan ambang dari kapasitas 2 mahasiswa per dosen PA:

| Metrik | Nilai |
|---|---|
| Recall TIDAK | 0,83 |
| Precision TIDAK | 0,53 |
| F1 TIDAK | 0,65 |
| ROC-AUC | 0,85 |
| Akurasi | 0,82 |

Pada validasi silang data latih, Logistic Regression unggul dari Random Forest dan Gradient Boosting (F1 TIDAK 0,70 dibanding 0,67 dan 0,63). Pada angkatan 2023–2024, 41 dari 160 mahasiswa ditandai perlu pendampingan.

Angka dapat berbeda sedikit antar-lingkungan karena versi library. **Perbarui tabel ini dengan hasil yang Anda peroleh** (lihat `artefak/evaluasi_testing.csv`).

Dari audit keadilan, recall antar-kelompok jalur masuk berbeda cukup jauh (SNBP lebih rendah dibanding SMM dan SNBT) dengan jumlah mahasiswa berisiko per kelompok yang kecil (9–11), sehingga perlu dipantau. Selisih antara Kepulauan dan Bukan Kepulauan sangat kecil.

## Keterbatasan

- **Data sintetis.** Pola pada data sintetis tidak otomatis berlaku pada data asli.
- **Mahasiswa yang cuti selalu berstatus `TIDAK`** di data ini, kemungkinan akibat cara data dibuat. Fitur cuti jadi sangat kuat dan hasilnya perlu dibaca hati-hati.
- **Data kecil.** Data latih hanya 362 mahasiswa (73 berisiko), sehingga metrik pada data uji (30 mahasiswa berisiko) tidak stabil.
- **Dosen PA banyak yang kosong** pada data latih dan uji, sehingga audit per dosen belum dapat dilakukan.
- **Kapasitas dosen PA adalah asumsi**, bukan data prodi.
- **Tiga faktor terbesar** adalah penjelasan model, bukan penyebab.

## Etika dan privasi

Data mahasiswa dan dosen adalah data pribadi (UU No. 27 Tahun 2022 tentang Pelindungan Data Pribadi). Proyek ini mengikuti aturan berikut:

- NIM dan nama dianonimkan; tabel kunci tidak dibagikan.
- Data dan hasil yang berisi identitas **tidak diunggah** ke repositori publik, chatbot AI, atau layanan pihak ketiga (dijaga oleh `.gitignore`). Periksa `git status` sebelum `git push`.
- Daftar mahasiswa berisiko hanya bahan pertimbangan dosen PA dan Ketua Program Studi, bukan dasar sanksi.
- Kinerja model dilaporkan per kelompok (jenis kelamin, asal daerah, jalur masuk) agar tidak ada kelompok yang dirugikan.

## Pemecahan masalah

| Masalah | Penyebab dan solusi |
|---|---|
| `Unggah kedua file data_ds_terisi...` | File `.xlsx` tidak ada di folder notebook, atau namanya tidak memuat `18-22`, `23-26`, dan `v4`. Tanpa data asli, jalankan `python buat_data_demo.py` |
| `Ada NIM ganda` | Dua file berisi NIM yang sama; periksa file sumber |
| `ModuleNotFoundError: google.colab` | Notebook dijalankan di luar Colab tanpa file data. Letakkan kedua file `.xlsx` di folder notebook |
| Kotak input salt tidak muncul | Atur variabel lingkungan `SALT_NIM` sebelum membuka notebook |
| `TypeError` pada `mlflow.sklearn.log_model` | Versi MLflow lama; notebook sudah menyediakan cadangan, atau jalankan `pip install -U mlflow` |
| Hasil berbeda dari tabel di atas | Versi library atau data berbeda; gunakan hasil di `artefak/` |

## Penulis

Nama, NIM, dan kelompok: *(isi sendiri)*

Mata kuliah Data Science (EEA65052), Program Studi Teknik Informatika, Universitas Halu Oleo.
