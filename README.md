# SOCO SENTIMENT ANALYTICS

Dashboard analisis data mining bernuansa pink SOCO by Sociolla untuk penelitian:

> *"Analisis Sentimen Berbasis Aspek pada Ulasan Pengguna Aplikasi SOCO Menggunakan Latent Dirichlet Allocation dan Support Vector Machine (SVM)"*

---

## Menu & Alur Aplikasi

Sidebar kiri memiliki tiga menu utama:

1. **Dashboard** — Header penelitian, unggah dataset hasil scraping (`.csv`, `.xlsx`, `.xls`), ringkasan struktur dataset (Jumlah Baris, Jumlah Kolom, Missing Value, Data Duplikat, Baris Kosong), identifikasi kolom, preview seluruh baris dan kolom dataset secara scrollable, serta tombol **Lanjut ke EDA →**.
2. **EDA** — Analisis Struktur Data beserta tabel tipe data, Analisis Data Rating, Analisis Data Waktu per Tahun (jika kolom tanggal tersedia), dan Analisis Panjang Teks Ulasan.
3. **Modelling** — Halaman persiapan untuk fase pengembangan berikutnya (Text Preprocessing, LDA, SVM, dan Aspect-Based Sentiment Analysis).

---

## Struktur Folder Project

```text
SOCO-SENTIMENT-ANALYSIS/
├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── raw/
│   └── processed/
├── pages/
│   ├── 1_Data_Upload.py
│   ├── 2_Exploratory_Data_Analysis.py
│   └── 3_Modelling.py
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   └── exploration.py
└── assets/
    └── style.css
```

---

## Cara Menjalankan di VS Code

1. Buka folder `SOCO-SENTIMENT-ANALYSIS` di **Visual Studio Code**.
2. Buka Terminal di VS Code, lalu jalankan perintah:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Jika belum menginstal dependensi di lingkungan baru:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```
