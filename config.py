"""Konfigurasi utama Sistem Analisis Sentimen Ulasan SATUSEHAT Mobile."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Direktori proyek & cache lokal (tetap di Drive D, hemat Drive C)
PROJECT_DIR: Path = Path(__file__).resolve().parent
HF_CACHE_DIR: Path = PROJECT_DIR / ".hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
MPL_CACHE_DIR: Path = PROJECT_DIR / ".mpl_cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Set HF_HOME & MPLCONFIGDIR sebelum transformers/matplotlib diimpor
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

# Lokasi direktori hasil eksperimen & artefak pendukung
EXPERIMENT_DIR: Path = Path(
    r"D:\TUYGAS\TUGAS AKHIR\All About Projek\hasil_tuning_class_weight"
)
MODEL_SUBDIR_NAME: str = "model_terbaik"

TEST_EVAL_CSV: Path = EXPERIMENT_DIR / "hasil_test_cw_tuned.csv"
TUNING_RESULTS_CSV: Path = EXPERIMENT_DIR / "hasil_tuning_class_weight.csv"

SLANG_CANDIDATE_PATHS: List[Path] = [
    Path(r"D:\TUYGAS\TUGAS AKHIR\All About Projek\slang_indo_cleaned.csv"),
    PROJECT_DIR.parent / "slang_indo_cleaned.csv",
    PROJECT_DIR / "slang_indo_cleaned.csv",
]

LOGO_CANDIDATE_PATHS: List[Path] = [
    Path(r"D:\TUYGAS\TUGAS AKHIR\All About Projek\Download-Logo-SatuSehat-PNG.png"),
    PROJECT_DIR.parent / "Download-Logo-SatuSehat-PNG.png",
    PROJECT_DIR / "assets" / "logo_satusehat.png",
]

# Konstanta Model & Inferensi (identik dengan eksperimen training)
BASE_MODEL_NAME: str = "indobenchmark/indobert-base-p1"
MAX_LEN: int = 64
DEFAULT_BATCH_SIZE: int = 32
MIN_WORDS_REQUIRED: int = 2
PREVIEW_ROW_LIMIT: int = 7

# Pemetaan Label
ID2LABEL: Dict[int, str] = {
    0: "Negative",
    1: "Neutral",
    2: "Positive",
}

ID2LABEL_ID: Dict[int, str] = {
    0: "Negatif",
    1: "Netral",
    2: "Positif",
}

LABEL_EN_TO_ID: Dict[str, str] = {
    "Negative": "Negatif",
    "Neutral": "Netral",
    "Positive": "Positif",
}

LABEL_ID_TO_EN: Dict[str, str] = {
    "Negatif": "Negative",
    "Netral": "Neutral",
    "Positif": "Positive",
}

SENTIMENT_ORDER_ID: List[str] = ["Positif", "Netral", "Negatif"]
SENTIMENT_ORDER_INDEX: List[int] = [0, 1, 2]

# Palet Warna Konsisten di Seluruh Komponen UI & Visualisasi
SENTIMENT_COLORS: Dict[str, str] = {
    "Positif": "#22C55E",
    "Netral": "#F59E0B",
    "Negatif": "#EF4444",
    "Positive": "#22C55E",
    "Neutral": "#F59E0B",
    "Negative": "#EF4444",
}

SENTIMENT_STYLE: Dict[str, Dict[str, str]] = {
    "Positif": {
        "color": "#22C55E",
        "bg": "#ECFDF5",
        "border": "#86EFAC",
        "text": "#166534",
        "badge_bg": "#DCFCE7",
        "icon": "😊",
    },
    "Netral": {
        "color": "#F59E0B",
        "bg": "#FFFBEB",
        "border": "#FCD34D",
        "text": "#92400E",
        "badge_bg": "#FEF3C7",
        "icon": "😐",
    },
    "Negatif": {
        "color": "#EF4444",
        "bg": "#FEF2F2",
        "border": "#FCA5A5",
        "text": "#991B1B",
        "badge_bg": "#FEE2E2",
        "icon": "😠",
    },
}

PRIMARY_BRAND_COLOR: str = "#0D9488"

# Konfigurasi Model Terbaik (untuk Sidebar & Halaman Info Model)
BEST_MODEL_CONFIG: Dict[str, str] = {
    "Base Model": BASE_MODEL_NAME,
    "Metode Penanganan Imbalance": "Class Weight + Hyperparameter Tuning",
    "Learning Rate": "2e-5",
    "Batch Size": "16",
    "Epoch": "3",
    "Weight Decay": "0.01",
    "Max Sequence Length": str(MAX_LEN),
}

# Nilai Fallback Evaluasi Test Set (digunakan jika CSV evaluasi tidak tersedia)
FALLBACK_TEST_SUMMARY: Dict[str, float] = {
    "Accuracy": 75.26,
    "Weighted F1": 77.48,
    "Macro F1": 63.78,
    "F1 Neutral": 27.53,
    "Total Support": 12388,
}

FALLBACK_TEST_PER_CLASS: List[Dict[str, object]] = [
    {"Kelas": "Negative", "Precision": 0.8648, "Recall": 0.7993, "F1": 0.8308, "Support": 7276},
    {"Kelas": "Neutral", "Precision": 0.2087, "Recall": 0.4041, "F1": 0.2753, "Support": 1079},
    {"Kelas": "Positive", "Precision": 0.8593, "Recall": 0.7615, "F1": 0.8074, "Support": 4033},
]

# Contoh Ulasan Cepat untuk Demo Sidang Skripsi
QUICK_EXAMPLE_REVIEWS: Dict[str, str] = {
    "Negatif": (
        "Aplikasi sangat buruk, selalu error dan keluar sendiri setiap kali mau login, "
        "benar-benar mengecewakan dan tidak bisa dipakai sama sekali."
    ),
    "Netral": (
        "Ada beberapa fitur yang berjalan dengan baik namun ada juga bagian yang "
        "masih perlu penyesuaian lebih lanjut."
    ),
    "Positif": (
        "Aplikasinya sangat membantu untuk mengecek riwayat imunisasi dan hasil pemeriksaan "
        "kesehatan, sekarang jauh lebih cepat dan mudah digunakan."
    ),
}

# Nama kolom teks otomatis yang dideteksi pada upload CSV
AUTO_DETECT_TEXT_COLUMNS: List[str] = [
    "content",
    "ulasan",
    "review",
    "text",
    "komentar",
    "comment",
    "isi_ulasan",
    "cleaned_text",
]

# Stopword Bahasa Indonesia KHUSUS untuk Visualisasi Top Kata / WordCloud
# (TIDAK digunakan untuk input model IndoBERT!)
INDONESIAN_STOPWORDS: set[str] = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk", "pada",
    "tidak", "tak", "nggak", "gak", "ga", "enggak", "tdk", "bukan", "juga",
    "saya", "aku", "kami", "kita", "kamu", "anda", "mereka", "dia", "nya",
    "ada", "adalah", "atau", "karena", "karna", "krn", "sebagai", "agar",
    "supaya", "jika", "kalau", "kalo", "bila", "saat", "ketika", "waktu",
    "sudah", "udah", "dah", "belum", "blm", "masih", "sedang", "akan", "mau",
    "bisa", "dapat", "harus", "perlu", "boleh", "ingin", "lagi", "saja", "aja",
    "hanya", "cuma", "cuman", "pun", "lah", "kah", "dong", "deh", "nih", "sih",
    "kok", "kan", "ya", "yah", "iya", "oke", "ok", "yg", "dg", "dgn", "utk",
    "buat", "bagi", "oleh", "tentang", "dalam", "luar", "atas", "bawah",
    "antara", "sampai", "hingga", "sejak", "selama", "sebelum", "sesudah",
    "setelah", "sambil", "serta", "tetapi", "tapi", "namun", "melainkan",
    "sedangkan", "padahal", "walaupun", "meskipun", "seperti", "bagai",
    "sama", "lebih", "kurang", "paling", "sangat", "sekali", "banget", "bgt",
    "amat", "terlalu", "cukup", "agak", "lumayan", "semua", "seluruh",
    "setiap", "tiap", "banyak", "sedikit", "beberapa", "lain", "lainnya",
    "sendiri", "diri", "orang", "hal", "cara", "kali", "hari", "bulan",
    "tahun", "sekarang", "skrg", "tadi", "kemarin", "besok", "nanti", "terus",
    "trs", "lalu", "kemudian", "jadi", "jd", "biar", "pas", "emang", "memang",
    "kalopun", "gitu", "gini", "begitu", "begini", "apa", "siapa", "mana",
    "kapan", "mengapa", "kenapa", "bagaimana", "gimana", "berapa", "bgtu",
    "aplikasi", "apk", "app", "apps", "satusehat", "satu", "sehat", "mobile",
    "pedulilindungi", "peduli", "lindungi", "tolong", "mohon", "min", "admin",
    "nya", "tp", "sy", "sdh", "udh", "bs", "jg", "dr", "klo", "kl", "d", "k",
    "ko", "ku", "mu", "tu", "ni", "si", "pake", "pakai", "malah", "cuma",
    "baru", "lama", "tetap", "tetep", "selalu", "sering", "pernah", "tanpa",
    "lewat", "melalui", "terhadap", "secara", "mungkin", "pasti", "tentu",
    "baik", "kurang", "sangat", "bgt", "banget", "dong", "deh", "aja",
}


def resolve_model_dir(base_dir: Path = EXPERIMENT_DIR) -> Tuple[Optional[Path], str]:
    """Otomatis mendeteksi lokasi folder bobot model IndoBERT.

    Mengecek urutan:
    1. `<base_dir>/model_terbaik/config.json`
    2. `<base_dir>/config.json`

    Returns:
        Tuple (path_model_atau_None, pesan_status).
    """
    if not base_dir.exists():
        return (
            None,
            f"Direktori utama model tidak ditemukan: `{base_dir}`. "
            "Pastikan path folder `hasil_tuning_class_weight` sudah benar.",
        )

    sub_dir = base_dir / MODEL_SUBDIR_NAME
    if (sub_dir / "config.json").is_file():
        return sub_dir, f"Model terdeteksi di subfolder `{MODEL_SUBDIR_NAME}`."

    if (base_dir / "config.json").is_file():
        return base_dir, "Model terdeteksi langsung di folder utama eksperimen."

    return (
        None,
        f"File `config.json` tidak ditemukan baik di `{sub_dir}` maupun di `{base_dir}`. "
        "Pastikan hasil penyimpanan Hugging Face Trainer tersedia secara lengkap.",
    )


def resolve_slang_path() -> Optional[Path]:
    """Mencari file kamus slang `slang_indo_cleaned.csv` jika tersedia."""
    for candidate in SLANG_CANDIDATE_PATHS:
        if candidate.is_file():
            return candidate
    return None


def resolve_logo_path() -> Optional[Path]:
    """Mencari file logo SATUSEHAT jika tersedia."""
    for candidate in LOGO_CANDIDATE_PATHS:
        if candidate.is_file():
            return candidate
    return None
