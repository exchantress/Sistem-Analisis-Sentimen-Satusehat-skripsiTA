"""Modul pemuatan model IndoBERT & inferensi sentimen (tunggal dan mini-batch)."""

from __future__ import annotations

# Penting: impor config terlebih dahulu agar HF_HOME diarahkan ke ./.hf_cache di Drive D
import config  # noqa: F401
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from config import (
    BASE_MODEL_NAME,
    DEFAULT_BATCH_SIZE,
    HF_CACHE_DIR,
    ID2LABEL,
    ID2LABEL_ID,
    LABEL_EN_TO_ID,
    MAX_LEN,
)
from utils.preprocessing import load_slang_dict, preprocess_text


@st.cache_resource(show_spinner=False)
def get_slang_dictionary() -> Tuple[Dict[str, str], Optional[str]]:
    """Memuat kamus slang satu kali ke cache memori Streamlit."""
    slang_map, path = load_slang_dict()
    return slang_map, str(path) if path is not None else None


@st.cache_resource(show_spinner=False)
def load_model_and_tokenizer(model_dir_str: str) -> Dict[str, object]:
    """Memuat model IndoBERT (lokal wajib) dan tokenizer (lokal dengan fallback aman).

    Model selalu dimuat dengan `local_files_only=True`.
    Tokenizer memprioritaskan folder lokal (mendukung `tokenizer.json` maupun `vocab.txt`),
    dan otomatis fallback ke `indobenchmark/indobert-base-p1` (tersimpan di `./.hf_cache`)
    apabila file tokenizer lokal tidak lengkap.
    """
    model_path = Path(model_dir_str)
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise FileNotFoundError(
            f"Folder model valid dengan `config.json` tidak ditemukan di: {model_path}"
        )

    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        gpu_name = torch.cuda.get_device_name(0)
        device_label = f"GPU CUDA ({gpu_name})"
    else:
        device_label = "CPU"

    # 1. Muat model secara lokal (wajib local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_path),
        local_files_only=True,
    )
    model.to(device)
    model.eval()

    # 2. Muat tokenizer: prioritaskan lokal, fallback aman ke base model
    tokenizer = None
    tokenizer_source = "Lokal (folder model)"
    local_tok_error: Optional[Exception] = None

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            local_files_only=True,
        )
    except Exception as exc:
        local_tok_error = exc
        tokenizer = None

    if tokenizer is None:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                BASE_MODEL_NAME,
                cache_dir=str(HF_CACHE_DIR),
            )
            tokenizer_source = f"Fallback ({BASE_MODEL_NAME})"
        except Exception as fallback_exc:
            raise RuntimeError(
                "Gagal memuat tokenizer lokal maupun fallback dari Hugging Face Hub. "
                f"Detail lokal: {local_tok_error} | Detail fallback: {fallback_exc}"
            ) from fallback_exc

    # Sinkronkan id2label dari config model dengan pemetaan baku
    resolved_id2label: Dict[int, str] = {}
    raw_id2label = getattr(model.config, "id2label", None) or {}
    for idx in (0, 1, 2):
        lbl = raw_id2label.get(idx, raw_id2label.get(str(idx), ID2LABEL[idx]))
        resolved_id2label[idx] = str(lbl)

    return {
        "model": model,
        "tokenizer": tokenizer,
        "device": device,
        "device_label": device_label,
        "is_cuda": use_cuda,
        "model_dir": str(model_path),
        "tokenizer_source": tokenizer_source,
        "id2label": resolved_id2label,
    }


def _probs_to_result(
    probs: np.ndarray,
    id2label: Dict[int, str],
) -> Dict[str, object]:
    """Konversi vektor probabilitas 3 kelas menjadi struktur hasil prediksi."""
    pred_id = int(np.argmax(probs))
    label_en = id2label.get(pred_id, ID2LABEL[pred_id])
    label_id = LABEL_EN_TO_ID.get(label_en, ID2LABEL_ID[pred_id])
    confidence = float(probs[pred_id] * 100.0)

    prob_dict_id = {
        "Negatif": float(probs[0] * 100.0),
        "Netral": float(probs[1] * 100.0),
        "Positif": float(probs[2] * 100.0),
    }

    return {
        "pred_id": pred_id,
        "label_en": label_en,
        "label_id": label_id,
        "confidence": confidence,
        "probabilities": prob_dict_id,
    }


def predict_single(
    text: str,
    model_bundle: Dict[str, object],
    slang_dict: Optional[Dict[str, str]] = None,
    is_preprocessed: bool = False,
) -> Dict[str, object]:
    """Melakukan inferensi sentimen untuk satu teks ulasan."""
    cleaned_text = text if is_preprocessed else preprocess_text(text, slang_dict=slang_dict)

    tokenizer = model_bundle["tokenizer"]
    model = model_bundle["model"]
    device = model_bundle["device"]
    id2label = model_bundle["id2label"]

    encoded = tokenizer(
        cleaned_text,
        truncation=True,
        padding=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)
        probs = torch.softmax(outputs.logits, dim=-1)[0].detach().cpu().numpy()

    result = _probs_to_result(probs, id2label)
    result["cleaned_text"] = cleaned_text
    return result


def predict_batch(
    texts: Sequence[object],
    model_bundle: Dict[str, object],
    slang_dict: Optional[Dict[str, str]] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """Melakukan inferensi sentimen secara mini-batch untuk analisis massal.

    Args:
        texts: Daftar teks ulasan mentah.
        model_bundle: Hasil `load_model_and_tokenizer`.
        slang_dict: Kamus slang opsional.
        batch_size: Ukuran mini-batch inferensi (default 32).
        progress_callback: Callback opsional `fn(processed_count, total_count)`.

    Returns:
        DataFrame hasil klasifikasi lengkap dengan probabilitas setiap kelas.
    """
    raw_list: List[str] = ["" if t is None else str(t) for t in texts]
    total = len(raw_list)
    if total == 0:
        return pd.DataFrame(
            columns=[
                "Ulasan",
                "Teks Bersih",
                "Label Sentimen",
                "Label (EN)",
                "Confidence (%)",
                "Prob. Negatif (%)",
                "Prob. Netral (%)",
                "Prob. Positif (%)",
            ]
        )

    cleaned_list: List[str] = [
        preprocess_text(t, slang_dict=slang_dict) for t in raw_list
    ]

    tokenizer = model_bundle["tokenizer"]
    model = model_bundle["model"]
    device = model_bundle["device"]
    id2label = model_bundle["id2label"]

    all_probs: List[np.ndarray] = []
    safe_batch = max(1, int(batch_size))

    for start_idx in range(0, total, safe_batch):
        end_idx = min(start_idx + safe_batch, total)
        batch_texts = cleaned_list[start_idx:end_idx]

        # Pastikan string kosong tetap aman ditokenisasi (fallback ke spasi tunggal)
        safe_batch_texts = [t if t.strip() else " " for t in batch_texts]

        encoded = tokenizer(
            safe_batch_texts,
            truncation=True,
            padding=True,
            max_length=MAX_LEN,
            return_tensors="pt",
        )
        encoded = {k: v.to(device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)
            batch_probs = torch.softmax(outputs.logits, dim=-1).detach().cpu().numpy()

        all_probs.append(batch_probs)

        if progress_callback is not None:
            progress_callback(end_idx, total)

    probs_matrix = np.vstack(all_probs)
    pred_ids = np.argmax(probs_matrix, axis=1)

    labels_en = [id2label.get(int(pid), ID2LABEL[int(pid)]) for pid in pred_ids]
    labels_id = [
        LABEL_EN_TO_ID.get(lbl_en, ID2LABEL_ID[int(pid)])
        for lbl_en, pid in zip(labels_en, pred_ids)
    ]
    confidences = probs_matrix[np.arange(total), pred_ids] * 100.0

    df_results = pd.DataFrame(
        {
            "Ulasan": raw_list,
            "Teks Bersih": cleaned_list,
            "Label Sentimen": labels_id,
            "Label (EN)": labels_en,
            "Confidence (%)": np.round(confidences, 2),
            "Prob. Negatif (%)": np.round(probs_matrix[:, 0] * 100.0, 2),
            "Prob. Netral (%)": np.round(probs_matrix[:, 1] * 100.0, 2),
            "Prob. Positif (%)": np.round(probs_matrix[:, 2] * 100.0, 2),
        }
    )

    return df_results
