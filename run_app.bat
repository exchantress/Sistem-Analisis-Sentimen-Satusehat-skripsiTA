@echo off
setlocal
cd /d "%~dp0"

set "HF_HOME=%~dp0.hf_cache"
set "HF_HUB_CACHE=%~dp0.hf_cache\hub"

if not exist ".venv\Scripts\streamlit.exe" (
    echo [ERROR] Virtual environment .venv tidak ditemukan atau Streamlit belum terinstal.
    echo Jalankan perintah berikut di folder proyek:
    echo   python -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install --no-cache-dir -r requirements.txt
    pause
    exit /b 1
)

echo ================================================================
echo  Sistem Analisis Sentimen Ulasan SATUSEHAT Mobile (IndoBERT)
echo  Menjalankan Streamlit menggunakan .venv lokal di Drive D...
echo ================================================================
".venv\Scripts\streamlit.exe" run app.py
endlocal
