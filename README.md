# Klasifikasi Penyakit Tanaman Kedelai Menggunakan Naïve Bayes dan Decision Tree

Repositori ini dibuat untuk memenuhi tugas **Ujian Akhir Semester (UAS) Mata Kuliah Kecerdasan Buatan**. Proyek ini berfokus pada implementasi algoritma _Machine Learning_ menggunakan pendekatan **Naïve Bayes** dan **Decision Tree** untuk mendeteksi dan mengklasifikasikan berbagai jenis penyakit pada tanaman kedelai (_Glycine max_).

---

## Arsitektur & Struktur Direktori Repositori

Penataan folder dan berkas di dalam repositori ini disusun secara sistematis sebagai berikut:

| Nama Berkas / Folder | Jenis | Keterangan |
|---|---|---|
| `data/` | Folder | Direktori penyimpanan data dan referensi proyek |
| ├── `dataset/` | Folder | Folder tempat menyimpan berkas data penyakit kedelai |
| └── `Jurnal/` | Folder | Folder tempat menyimpan file PDF referensi ilmiah (minimal 5 jurnal) |
| `Laporan_uas.md` | Berkas | Laporan komprehensif tertulis yang mencakup analisis Poin 1 sampai Poin 10 |
| `README.md` | Berkas | Dokumen panduan utama repositori & penjelasan langkah pengerjaan (berkas ini) |
| `uas_model.ipynb` | Berkas | Notebook Jupyter berisi seluruh kode eksperimen, EDA, training, dan evaluasi |

---

## Alur dan Langkah Pengerjaan Proyek

Proses eksperimen dan pengembangan model dilakukan melalui tahapan sistematis berikut:

| Tahapan Pengerjaan | Deskripsi Aktivitas | Output / Hasil yang Diharapkan |
|---|---|---|
| **Business & Data Understanding** | Menentukan problem utama kegagalan panen akibat penyakit tanaman kedelai dan merumuskan batas minimal akurasi model. | Identifikasi karakteristik awal dataset penyakit kedelai dari UCI Machine Learning Repository. |
| **Exploratory Data Analysis (EDA)** | Menganalisis sebaran jumlah sampel kelas menggunakan bar chart serta mengekstraksi statistik fitur kategorikal. | Deteksi dini isu _imbalanced data_ serta peta sebaran karakteristik awal gejala penyakit. |
| **Data Preparation** | Melakukan pembersihan data (_missing values_, duplikat), _encoding_ (Label Encoder & One-Hot Encoding), _standardisasi_, dan pembagian dataset dengan rasio 80:20. | Dataset siap latih yang bersih dilengkapi dengan fitur numerik dan target terenkode. |
| **Modeling** | Mengintegrasikan algoritma **Naïve Bayes (GaussianNB)** dan **Decision Tree** dengan _hyperparameter_ dasar. | Dua model klasifikasi terlatih yang siap diuji pada data uji secara objektif. |
| **Evaluation** | Menguji performa model pada _Test Set_, menggambar grafik _Confusion Matrix_, serta membandingkan metrik performa utama. | Tabel komparasi performa final berdasarkan nilai _Accuracy_, _Precision_, _Recall_, dan _F1-Score_. |

---

## Ringkasan Proyek & Model Pembanding

Proyek ini membandingkan dua algoritma _Machine Learning_ untuk klasifikasi penyakit kedelai:

| Model Pembanding | Alasan Pemilihan Arsitektur | Target Implementasi |
|---|---|---|
| **Naïve Bayes** | Sederhana, cepat, dan efektif untuk data kategorikal dengan asumsi independensi fitur. | Akurasi maksimal pada dataset dengan fitur kategorikal. |
| **Decision Tree** | Interpretabilitas tinggi, dapat divisualisasikan, dan tidak memerlukan asumsi distribusi data. | Pemasangan pada sistem pendukung keputusan untuk petani dan penyuluh pertanian. |

### Informasi Tambahan

- **Sumber Dataset**: UCI Machine Learning Repository - [Soybean (Large) Dataset](https://archive-beta.ics.uci.edu/dataset/90/soybean+large)
- **Referensi Ilmiah**: Minimal 5 berkas jurnal pendukung utama telah diunggah ke dalam folder `data/Jurnal/` dengan sitasi bergaya APA (_APA style_).

---

## Penjelasan Langkah Pengerjaan Proyek

1. **Business & Data Understanding**: Menentukan problem utama kegagalan panen akibat penyakit kedelai, merumuskan tujuan performa akurasi model, serta mendefinisikan karakteristik dataset dari UCI Machine Learning Repository yang berisi 307 data dengan 35 fitur kategorikal dan 19 kelas penyakit.

2. **Exploratory Data Analysis (EDA)**:
   - Menganalisis sebaran jumlah sampel tiap kelas penyakit (bar chart) untuk mendeteksi indikasi data tidak seimbang (_imbalanced data_).
   - Melakukan visualisasi distribusi fitur penting seperti `severity`, `plant-growth`, `leaves`, `stem`, `roots`, dan `fruit-pods`.

3. **Data Preparation**:
   - Melakukan penanganan _missing values_ (simbol `?`) dengan modus dan mengeliminasi data duplikat.
   - Melakukan **Label Encoding** pada target dan **One-Hot Encoding** pada fitur.
   - Membagi data secara proporsional menggunakan _Stratified Train-Test Split_ (rasio 80:20) agar sebaran kelas tetap adil.
   - Melakukan **StandardScaler** untuk menyesuaikan skala fitur numerik.

4. **Modeling**: Menerapkan algoritma **Naïve Bayes (GaussianNB)** dan **Decision Tree** dengan _hyperparameter_ `max_depth=10` dan `min_samples_split=5` pada Decision Tree.

5. **Evaluation**: Menguji kedua model terlatih menggunakan data uji (_Test Set_), mengekstrak grafik _Confusion Matrix_, serta membandingkan performa metrik _Accuracy_, _Precision_, _Recall_, dan _F1-Score_.

---

## Ringkasan Proyek & Model Pembanding

- **Naïve Bayes**: Dipilih karena kesederhanaannya, kecepatan komputasi, dan efektivitasnya pada data kategorikal dengan asumsi independensi fitur.
- **Decision Tree**: Dipilih sebagai algoritma pembanding karena interpretabilitasnya yang tinggi dengan struktur pohon keputusan yang dapat divisualisasikan, menjadikannya model yang ideal untuk sistem pendukung keputusan bagi petani di lapangan.
- **Sumber Dataset**: UCI Machine Learning Repository - Soybean (Large) Dataset.
- **Referensi Ilmiah**: Minimal 5 berkas jurnal pendukung utama telah diunggah ke dalam folder `data/Jurnal/` dengan sitasi bergaya APA (_APA style_).

---

## Anggota Kelompok

- **Najwa Sofwatul Ilmi** - 2406120
- **Ghina Nataresmi Shofuro** -2406116

---
