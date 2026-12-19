# Peramalan Frekuensi Insiden Serangan Siber Harian Menggunakan Metode Holt-Winters Exponential Smoothing (m = 7)

Repositori ini berisi seluruh berkas reproduksibilitas penelitian meliputi kode program, dataset, dan instrumen penelitian untuk **UAS Analisis Statistik Terapan Bidang Informatika** (Topik: Analisis Deret Waktu / *Time Series*).

## 1. Isi Repositori
* **`01_preprocessing.py` s.d. `04_evaluasi_peramalan.py` & `main.py`** — Kode program modular untuk pra-pemrosesan data, uji stasioneritas (ADF & KPSS), **seleksi 6 kandidat model Holt-Winters Exponential Smoothing ($m = 7$) dengan pemilihan otomatis berdasarkan AIC terendah**, uji diagnostik residual *Ljung-Box*, dan peramalan 14 hari ke depan.
* **`dataset_serangan_siber.xlsx` & `dataset_serangan_siber.csv`** — Dataset bersih frekuensi insiden serangan siber harian sebanyak 100 titik waktu (1 Januari 2023 – 10 April 2023).
* **`cybersecurity_attacks.csv`** — Dataset mentah sumber sebelum diagregasi harian.
* **`instrumen_penelitian_uas.pdf`** — Dokumentasi instrumen penelitian (deskripsi sumber data, periode pengamatan, interval waktu, dan definisi variabel).
* **`output_grafik/`** — Kumpulan grafik hasil visualisasi dan evaluasi model (300 DPI).
* **`requirements.txt`** — Daftar dependensi pustaka Python yang diperlukan.

## 2. Cara Menjalankan Program

Pastikan **Python** sudah terpasang di komputer Anda, lalu ikuti langkah-langkah berikut melalui terminal atau VS Code:

1. **Unduh atau *clone* repositori ini** dan masuk ke dalam folder proyek:
   ```bash
   git clone https://github.com/EndarkoFajri/uas-timeseries-serangan-siber.git
   cd uas-timeseries-serangan-siber
   ```
   *(Atau klik tombol **Code → Download ZIP**, ekstrak, lalu buka foldernya di VS Code).*

2. **Instal seluruh pustaka (*library*) yang dibutuhkan:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Jalankan keseluruhan pipeline analisis:**
   ```bash
   python main.py
   ```

Setelah selesai dijalankan, seluruh tabel hasil evaluasi statistik akan tampil di terminal dan grafik hasil visualisasi otomatis tersimpan di dalam folder `output_grafik/`. Program tidak membuka jendela interaktif (`show_plots=False` secara default), sehingga `python main.py` bisa dijalankan ulang tanpa perlu menutup grafik.

## 3. Ringkasan Instrumen Penelitian
* **Sumber Data Sekunder:** *Cyber Security Attacks Dataset* (Kaggle — `teamincribo/cyber-security-attacks`), diagregasi menjadi data deret waktu univariat harian.
* **Periode Pengamatan:** 1 Januari 2023 s.d. 10 April 2023 ($N = 100$ titik waktu berurutan tanpa *missing date*, total 2.840 insiden).
* **Pembagian Data (*Train–Test Split*):** 80% Data Latih (`2023-01-01` s.d. `2023-03-21`) dan 20% Data Uji (`2023-03-22` s.d. `2023-04-10`).
* **Interval Pengamatan & Musiman:** Harian (*daily*) dengan siklus musiman mingguan $m = 7$.
* **Horizon Peramalan:** 14 hari ke depan (`2023-04-11` s.d. `2023-04-24`).