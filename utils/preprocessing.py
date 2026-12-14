"""Modul preprocessing teks yang konsisten dengan notebook eksperimen training."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

from config import MIN_WORDS_REQUIRED, resolve_slang_path

# Pola regex terkompilasi agar pemrosesan batch cepat
_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_DIGIT_PATTERN = re.compile(r"\d+")
_NON_ALPHA_PATTERN = re.compile(r"[^a-zA-Z\s]")
_REPEAT_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
_MULTISPACE_PATTERN = re.compile(r"\s+")

_POSSIBLE_SLANG_HEADERS = {
    "slang",
    "informal",
    "kata_slang",
    "kata",
    "original",
    "alay",
    "word",
    "from",
}


def load_slang_dict(
    slang_path: Optional[Path] = None,
) -> Tuple[Dict[str, str], Optional[Path]]:
    """Memuat kamus normalisasi slang bahasa Indonesia secara opsional.

    Mendukung CSV dengan ataupun tanpa baris header (seperti `slang_indo_cleaned.csv`)
    serta fallback encoding `latin-1`. Jika file tidak ditemukan, mengembalikan
    dictionary kosong tanpa error.
    """
    target_path = slang_path if slang_path is not None else resolve_slang_path()
    if target_path is None or not Path(target_path).is_file():
        return {}, None

    target_path = Path(target_path)
    slang_map: Dict[str, str] = {}

    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with target_path.open("r", encoding=encoding, newline="") as f:
                reader = csv.reader(f)
                for idx, row in enumerate(reader):
                    if len(row) < 2:
                        continue
                    raw_key = row[0].strip().lower()
                    raw_val = row[1].strip().lower()
                    if not raw_key or not raw_val:
                        continue
                    # Lewati baris pertama hanya jika benar-benar berupa header
                    if idx == 0 and raw_key in _POSSIBLE_SLANG_HEADERS:
                        continue
                    slang_map[raw_key] = raw_val
            return slang_map, target_path
        except UnicodeDecodeError:
            slang_map.clear()
            continue
        except OSError:
            return {}, None

    return {}, None


def preprocess_text(
    text: object,
    slang_dict: Optional[Dict[str, str]] = None,
) -> str:
    """Membersihkan teks ulasan persis sesuai pipeline eksperimen training.

    Tahapan:
    1. Konversi ke string & casefolding (lowercase).
    2. Hapus URL (https?://\\S+|www\\.\\S+).
    3. Hapus angka (\\d+).
    4. Ganti tanda hubung (-) dengan spasi.
    5. Hapus tanda baca/karakter non-alfabet ([^a-zA-Z\\s]).
    6. Normalisasi huruf berulang >= 3 kali menjadi 1 huruf ((.)\\1{2,} -> \\1).
    7. Rapikan spasi berlebih (\\s+ -> ' ') dan .strip().
    8. Normalisasi slang token-per-token jika `slang_dict` tersedia.
    9. TANPA stopword removal dan TANPA stemming untuk input ke IndoBERT.
    """
    if text is None:
        return ""
    try:
        if pd.isna(text):
            return ""
    except (TypeError, ValueError):
        pass

    cleaned = str(text).lower()
    cleaned = _URL_PATTERN.sub(" ", cleaned)
    cleaned = _DIGIT_PATTERN.sub(" ", cleaned)
    cleaned = cleaned.replace("-", " ")
    cleaned = _NON_ALPHA_PATTERN.sub(" ", cleaned)
    cleaned = _REPEAT_CHAR_PATTERN.sub(r"\1", cleaned)
    cleaned = _MULTISPACE_PATTERN.sub(" ", cleaned).strip()

    if slang_dict and cleaned:
        tokens = [slang_dict.get(tok, tok) for tok in cleaned.split()]
        cleaned = _MULTISPACE_PATTERN.sub(" ", " ".join(tokens)).strip()

    return cleaned


def preprocess_with_details(
    text: object,
    slang_dict: Optional[Dict[str, str]] = None,
) -> Dict[str, object]:
    """Menjalankan preprocessing sambil mencatat detail perubahan untuk panel transparansi."""
    raw_text = "" if text is None else str(text)
    step_text = raw_text.lower()
    step_text = _URL_PATTERN.sub(" ", step_text)
    step_text = _DIGIT_PATTERN.sub(" ", step_text)
    step_text = step_text.replace("-", " ")
    step_text = _NON_ALPHA_PATTERN.sub(" ", step_text)
    step_text = _REPEAT_CHAR_PATTERN.sub(r"\1", step_text)
    before_slang = _MULTISPACE_PATTERN.sub(" ", step_text).strip()

    slang_replacements: List[Tuple[str, str]] = []
    if slang_dict and before_slang:
        normalized_tokens: List[str] = []
        for tok in before_slang.split():
            replacement = slang_dict.get(tok, tok)
            if replacement != tok:
                slang_replacements.append((tok, replacement))
            normalized_tokens.append(replacement)
        final_text = _MULTISPACE_PATTERN.sub(" ", " ".join(normalized_tokens)).strip()
    else:
        final_text = before_slang

    words = final_text.split() if final_text else []
    return {
        "raw_text": raw_text,
        "before_slang": before_slang,
        "cleaned_text": final_text,
        "word_count": len(words),
        "slang_replacements": slang_replacements,
    }


def validate_single_input(
    raw_text: Optional[str],
    slang_dict: Optional[Dict[str, str]] = None,
    min_words: int = MIN_WORDS_REQUIRED,
) -> Tuple[bool, str, Dict[str, object]]:
    """Validasi input teks tunggal untuk black-box testing & kualitas inferensi."""
    if raw_text is None or not str(raw_text).strip():
        return (
            False,
            "Input ulasan masih kosong. Silakan masukkan teks ulasan aplikasi SATUSEHAT terlebih dahulu.",
            {
                "raw_text": "",
                "before_slang": "",
                "cleaned_text": "",
                "word_count": 0,
                "slang_replacements": [],
            },
        )

    details = preprocess_with_details(raw_text, slang_dict=slang_dict)
    word_count = int(details["word_count"])

    if word_count < min_words:
        return (
            False,
            (
                f"Teks ulasan terlalu singkat setelah preprocessing (hanya {word_count} kata alfabet). "
                f"Masukkan minimal {min_words} kata bermakna agar model IndoBERT dapat memprediksi sentimen secara akurat."
            ),
            details,
        )

    return True, "", details
