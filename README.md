# Sistem Analisis Sentimen Ulasan Pengguna SATUSEHAT Mobile

Aplikasi web berbasis **Streamlit** untuk mendemonstrasikan implementasi model **IndoBERT (`indobenchmark/indobert-base-p1`)** yang telah di-*fine-tune* dengan metode **Class Weight** dan **Optimasi Hyperparameter** (LR `2e-5`, Batch Size `16`, Epoch `3`, Weight Decay `0.01`, `max_length = 64`).

---

## Struktur Proyek

```text
Interface_(SISTEM)/
├── app.py                   # Aplikasi utama Streamlit (UI, navigasi, 3 halaman)
├── config.py                # Konfigurasi path model, auto-deteksi model_terbaik, label & warna tema
├── requirements.txt         # Daftar dependensi Python
├── run_app.bat              # Launcher sekali klik (otomatis memakai .venv lokal di Drive D)
├── README.md                # Panduan instalasi dan penggunaan
├── .hf_cache/               # Cache lokal Hugging Face (hemat ruang Drive C)
├── .venv/                   # Virtual environment lokal proyek di Drive D
└── utils/
    ├── __init__.py
    ├── preprocessing.py     # Pipeline pembersihan teks identik eksperimen + kamus slang opsional
    ├── predictor.py         # Loader model/tokenizer (@st.cache_resource) & inferensi tunggal/mini-batch
    └── visualizations.py    # Grafik interaktif Plotly & WordCloud opsional
```

---

## Fitur Utama

1. **Analisis Teks Tunggal (`Single Text`)**
   - Input teks ulasan + 3 tombol **Contoh Ulasan Cepat** (Negatif, Netral, Positif).
   - Validasi input (*black-box testing*) untuk input kosong atau kurang dari 2 kata setelah preprocessing.
   - Card hasil prediksi dengan warna semantik, 3 metric card probabilitas, horizontal bar chart distribusi confidence, dan **Panel Transparansi Preprocessing** (*Teks Asli* vs *Teks Bersih* + daftar normalisasi slang).
2. **Analisis Massal (`Upload .csv / .txt`)**
   - Dukungan upload `.csv` (deteksi otomatis kolom `content`/`ulasan`/`review`/`text`, fallback encoding `latin-1`, serta opsi kolom label aktual) dan `.txt` (satu ulasan per baris).
   - Inferensi mini-batch (`batch_size=32`) disertai progress bar real-time.
   - 4 KPI Summary Cards, tabel pratinjau terbatas **7 baris pertama** dengan filter kategori + badge warna, serta tombol **Unduh Semua Hasil Prediksi (.csv)**.
   - Visualisasi distribusi sentimen (Bar Chart & Donut Chart), distribusi confidence per kelas, Top 10 Kata Paling Sering Muncul + WordCloud per sentimen, serta Confusion Matrix & Classification Report otomatis jika kolom label aktual tersedia.
3. **Info & Evaluasi Model**
   - Menampilkan ringkasan metrik evaluasi Test Set (`hasil_test_cw_tuned.csv`) dan grafik/tabel perbandingan seluruh trial Hyperparameter Tuning (`hasil_tuning_class_weight.csv`).

---

## Panduan Instalasi (Virtual Environment `.venv` di Drive D)

Pastikan seluruh instalasi dilakukan **hanya di dalam `.venv`** agar lingkungan Python global di Drive `C:` tetap bersih dan hemat ruang:

1. Masuk ke folder proyek:
   ```powershell
   cd "D:\TUYGAS\TUGAS AKHIR\All About Projek\Interface_(SISTEM)"
   ```

2. Buat virtual environment lokal (jika belum ada):
   ```powershell
   python -m venv .venv
   ```

3. Instal PyTorch sesuai perangkat keras:
   - **Jika memiliki GPU NVIDIA (CUDA)** *(disarankan jika `nvidia-smi` terdeteksi)*:
     ```powershell
     .venv\Scripts\python.exe -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
     ```
   - **Jika tidak ada GPU NVIDIA (CPU-only, ~200 MB)**:
     ```powershell
     .venv\Scripts\python.exe -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
     ```

4. Instal seluruh dependensi lainnya menggunakan `--no-cache-dir`:
   ```powershell
   .venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
   ```

---

## Cara Menjalankan Aplikasi

### Opsi 1 — Klik Ganda `run_app.bat` (Paling Praktis)
Klik ganda file `run_app.bat` di folder proyek. Script akan otomatis menggunakan `.venv\Scripts\streamlit.exe` dan mengarahkan `HF_HOME` ke `./.hf_cache`.

### Opsi 2 — Melalui Terminal PowerShell / CMD
```powershell
cd "D:\TUYGAS\TUGAS AKHIR\All About Projek\Interface_(SISTEM)"
.venv\Scripts\streamlit.exe run app.py
```

Aplikasi akan otomatis terbuka di browser pada alamat default `http://localhost:8501`.
