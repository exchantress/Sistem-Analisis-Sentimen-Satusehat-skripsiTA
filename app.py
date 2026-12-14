"""Aplikasi Web Streamlit — Sistem Analisis Sentimen Ulasan SATUSEHAT Mobile.

Implementasi model fine-tuned IndoBERT (indobenchmark/indobert-base-p1)
dengan penanganan data tidak seimbang menggunakan Class Weight dan
Optimasi Hyperparameter.
"""

from __future__ import annotations

# Penting: impor config paling awal agar HF_HOME mengarah ke ./.hf_cache (Drive D)
import config  # noqa: F401
import io
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from config import (
    AUTO_DETECT_TEXT_COLUMNS,
    BEST_MODEL_CONFIG,
    DEFAULT_BATCH_SIZE,
    FALLBACK_TEST_PER_CLASS,
    FALLBACK_TEST_SUMMARY,
    PREVIEW_ROW_LIMIT,
    QUICK_EXAMPLE_REVIEWS,
    SENTIMENT_COLORS,
    SENTIMENT_STYLE,
    TEST_EVAL_CSV,
    resolve_logo_path,
    resolve_model_dir,
)
from utils.predictor import (
    get_slang_dictionary,
    load_model_and_tokenizer,
    predict_batch,
    predict_single,
)
from utils.preprocessing import validate_single_input
from utils.visualizations import (
    create_confusion_matrix_chart,
    create_per_class_metrics_chart,
    create_sentiment_bar_chart,
    create_sentiment_donut_chart,
    create_single_confidence_chart,
)

# ==============================================================================
# KONFIGURASI HALAMAN & CUSTOM CSS
# ==============================================================================
st.set_page_config(
    page_title="Analisis Sentimen SATUSEHAT Mobile",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    """Menyuntikkan CSS ringan untuk card, badge sentimen, dan tata letak bersih."""
    st.markdown(
        """
        <style>
        /* Tata letak kontainer utama */
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }

        /* Header halaman */
        .hero-header {
            background: linear-gradient(135deg, #0F766E 0%, #0D9488 55%, #14B8A6 100%);
            padding: 1.35rem 1.75rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 14px rgba(13, 148, 136, 0.18);
        }
        .hero-header h1 {
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0 0 0.25rem 0;
            color: #FFFFFF !important;
        }
        .hero-header p {
            font-size: 0.94rem;
            margin: 0;
            color: #ECFEFF !important;
            opacity: 0.96;
        }

        /* Card hasil prediksi utama */
        .prediction-card {
            border-radius: 14px;
            padding: 1.35rem 1.6rem;
            border: 1.5px solid;
            margin-top: 0.75rem;
            margin-bottom: 1rem;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.06);
        }
        .prediction-card-label {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            opacity: 0.85;
            margin-bottom: 0.25rem;
        }
        .prediction-card-value {
            font-size: 2rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0;
        }
        .prediction-card-conf {
            font-size: 1.05rem;
            font-weight: 600;
            margin-top: 0.35rem;
        }

        /* Metric card probabilitas & KPI */
        .kpi-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #0D9488;
            border-radius: 12px;
            padding: 1rem 1.15rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
            height: 100%;
        }
        .kpi-title {
            font-size: 0.82rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.3rem;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.2;
        }
        .kpi-sub {
            font-size: 0.85rem;
            color: #475569;
            margin-top: 0.25rem;
        }

        /* Progress bar kustom */
        .prob-bar-track {
            width: 100%;
            height: 8px;
            background-color: #E2E8F0;
            border-radius: 999px;
            overflow: hidden;
            margin-top: 0.55rem;
        }
        .prob-bar-fill {
            height: 100%;
            border-radius: 999px;
        }

        /* Kartu info sidebar */
        .sidebar-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.85rem 0.95rem;
            margin-top: 0.6rem;
            margin-bottom: 0.75rem;
            color: #1E293B;
            font-size: 0.84rem;
        }
        .sidebar-card-title {
            font-weight: 700;
            color: #0F172A;
            font-size: 0.88rem;
            margin-bottom: 0.45rem;
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.35rem;
        }
        .sidebar-kv {
            display: flex;
            justify-content: space-between;
            gap: 0.5rem;
            padding: 0.18rem 0;
            line-height: 1.35;
        }
        .sidebar-k {
            color: #64748B;
            font-weight: 500;
        }
        .sidebar-v {
            color: #0F172A;
            font-weight: 600;
            text-align: right;
        }

        /* Status badge sidebar */
        .status-pill-ok {
            background-color: #ECFDF5;
            border: 1px solid #86EFAC;
            color: #166534;
            padding: 0.5rem 0.75rem;
            border-radius: 10px;
            font-weight: 600;
            font-size: 0.86rem;
            margin-bottom: 0.45rem;
        }
        .status-pill-err {
            background-color: #FEF2F2;
            border: 1px solid #FCA5A5;
            color: #991B1B;
            padding: 0.5rem 0.75rem;
            border-radius: 10px;
            font-weight: 600;
            font-size: 0.86rem;
            margin-bottom: 0.45rem;
        }

        /* Panel perbandingan teks preprocessing */
        .text-compare-box {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.85rem 1rem;
            font-size: 0.92rem;
            color: #0F172A;
            line-height: 1.55;
            min-height: 74px;
            word-wrap: break-word;
        }
        .section-title {
            font-size: 1.12rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 1.1rem;
            margin-bottom: 0.55rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# HELPER PEMBACAAN FILE UPLOAD & EVALUASI
# ==============================================================================
def read_uploaded_csv(uploaded_file) -> Tuple[Optional[pd.DataFrame], str]:
    """Membaca file CSV unggahan dengan fallback encoding UTF-8 -> Latin-1."""
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes or len(raw_bytes.strip()) == 0:
        return None, "File CSV kosong. Pastikan file berisi header dan minimal satu baris ulasan."

    last_err = ""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            if df.empty or len(df.columns) == 0:
                return None, "File CSV tidak memiliki baris data yang dapat diproses."
            return df, f"Berhasil memuat {len(df):,} baris (encoding: `{encoding}`)."
        except UnicodeDecodeError as exc:
            last_err = str(exc)
            continue
        except pd.errors.EmptyDataError:
            return None, "File CSV kosong atau tidak memiliki kolom yang valid."
        except pd.errors.ParserError as exc:
            return (
                None,
                f"Format CSV rusak atau pemisah kolom tidak konsisten. Detail: {exc}",
            )
        except Exception as exc:
            return None, f"Gagal membaca file CSV: {exc}"

    return None, f"Gagal mendekode file CSV dengan UTF-8 maupun Latin-1. Detail: {last_err}"


def read_uploaded_txt(uploaded_file) -> Tuple[Optional[List[str]], str]:
    """Membaca file TXT unggahan baris per baris (UTF-8 dengan fallback Latin-1)."""
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes or len(raw_bytes.strip()) == 0:
        return None, "File TXT kosong. Masukkan minimal satu baris ulasan."

    text_content: Optional[str] = None
    used_encoding = "utf-8"
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text_content = raw_bytes.decode(encoding)
            used_encoding = encoding
            break
        except UnicodeDecodeError:
            continue

    if text_content is None:
        return None, "Gagal mendekode file TXT. Pastikan file berupa teks biasa."

    lines = [line.strip() for line in text_content.splitlines() if line.strip()]
    if not lines:
        return None, "Tidak ditemukan baris teks tidak kosong di dalam file TXT."

    return lines, f"Berhasil memuat {len(lines):,} baris ulasan (encoding: `{used_encoding}`)."


def detect_default_text_column(columns: List[str]) -> int:
    """Mendeteksi indeks kolom teks default (`content`, `ulasan`, `review`, `text`)."""
    lower_map = {col.strip().lower(): idx for idx, col in enumerate(columns)}
    for candidate in AUTO_DETECT_TEXT_COLUMNS:
        if candidate in lower_map:
            return lower_map[candidate]
    # Fallback: cari kolom yang mengandung salah satu kata kunci
    for idx, col in enumerate(columns):
        col_low = col.strip().lower()
        if any(k in col_low for k in ("content", "ulasan", "review", "text")):
            return idx
    return 0


def normalize_actual_label(value: object) -> Optional[str]:
    """Memetakan variasi format label aktual (0/1/2, EN, ID) ke label ID standar."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass

    text = str(value).strip().lower()
    if text in {"0", "0.0", "negative", "negatif", "neg", "-1"}:
        return "Negatif"
    if text in {"1", "1.0", "neutral", "netral", "neu"}:
        return "Netral"
    if text in {"2", "2.0", "positive", "positif", "pos"}:
        return "Positif"
    return None


def style_preview_dataframe(df_preview: pd.DataFrame):
    """Memberikan pewarnaan badge/highlight halus pada kolom Label Sentimen."""

    def _color_sentiment(val: str) -> str:
        style = SENTIMENT_STYLE.get(str(val))
        if not style:
            return ""
        return (
            f"background-color: {style['badge_bg']}; "
            f"color: {style['text']}; "
            "font-weight: 700; "
            "border-radius: 6px;"
        )

    styler = df_preview.style.map(_color_sentiment, subset=["Label Sentimen"])
    styler = styler.format({"Confidence (%)": "{:.2f}%"})
    return styler


@st.cache_data(show_spinner=False)
def load_experiment_artifacts() -> Tuple[Dict[str, float], pd.DataFrame, str]:
    """Membaca file evaluasi test set dari folder `hasil_tuning_class_weight`.

    Jika CSV tidak tersedia, otomatis menggunakan metrik fallback eksperimen terbaik.
    """
    summary = dict(FALLBACK_TEST_SUMMARY)
    df_per_class = pd.DataFrame(FALLBACK_TEST_PER_CLASS)
    source_note = "Nilai fallback evaluasi test set eksperimen terbaik"

    if TEST_EVAL_CSV.is_file():
        try:
            df_test = pd.read_csv(TEST_EVAL_CSV)
            class_rows = df_test[
                df_test["Kelas"].isin(["Negative", "Neutral", "Positive"])
            ].copy()
            if not class_rows.empty:
                df_per_class = class_rows[["Kelas", "Precision", "Recall", "F1", "Support"]].reset_index(drop=True)
                total_support = float(class_rows["Support"].sum())
                if total_support > 0:
                    weighted_f1 = float((class_rows["F1"] * class_rows["Support"]).sum() / total_support)
                    summary["Weighted F1"] = round(weighted_f1 * 100.0, 2)
                    summary["Total Support"] = int(total_support)

                neutral_row = class_rows[class_rows["Kelas"] == "Neutral"]
                if not neutral_row.empty:
                    summary["F1 Neutral"] = round(float(neutral_row["F1"].iloc[0]) * 100.0, 2)

            macro_row = df_test[df_test["Kelas"].str.lower() == "macro avg"]
            if not macro_row.empty:
                summary["Macro F1"] = round(float(macro_row["F1"].iloc[0]) * 100.0, 2)

            acc_row = df_test[df_test["Kelas"].str.lower() == "accuracy"]
            if not acc_row.empty:
                summary["Accuracy"] = round(float(acc_row["F1"].iloc[0]) * 100.0, 2)

            source_note = f"Dimuat otomatis dari `{TEST_EVAL_CSV.name}`"
        except Exception:
            pass

    return summary, df_per_class, source_note


# ==============================================================================
# KOMPONEN SIDEBAR
# ==============================================================================
def render_sidebar(
    model_bundle: Optional[Dict[str, object]],
    model_error: Optional[str],
) -> str:
    """Merender sidebar navigasi, status model, dan konfigurasi model terbaik."""
    with st.sidebar:
        logo_path = resolve_logo_path()
        if logo_path is not None:
            st.image(str(logo_path), width=190)

        st.markdown("### 🩺 Analisis Sentimen SATUSEHAT")
        st.caption("Implementasi Skripsi — Fine-Tuned IndoBERT")

        page = st.radio(
            "Navigasi Halaman",
            options=[
                "Analisis Teks Tunggal",
                "Analisis File (CSV/TXT)",
                "Info & Evaluasi Model",
            ],
            index=0,
            format_func=lambda x: {
                "Analisis Teks Tunggal": "🔍 Analisis Teks Tunggal",
                "Analisis File (CSV/TXT)": "📂 Analisis File (CSV/TXT)",
                "Info & Evaluasi Model": "📊 Info & Evaluasi Model",
            }[x],
        )

        st.divider()

        # Status kesiapan model
        if model_bundle is not None:
            st.markdown(
                '<div class="status-pill-ok">Model IndoBERT Aktif ✅</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="status-pill-err">Model Belum Siap ❌</div>',
                unsafe_allow_html=True,
            )
            if model_error:
                st.error(model_error)

        # Kartu ringkas Konfigurasi Model Terbaik
        config_rows_html = "".join(
            f'<div class="sidebar-kv"><span class="sidebar-k">{k}</span><span class="sidebar-v">{v}</span></div>'
            for k, v in BEST_MODEL_CONFIG.items()
        )
        st.markdown(
            f"""
            <div class="sidebar-card">
                <div class="sidebar-card-title">⚙️ Konfigurasi Model Terbaik</div>
                {config_rows_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    return page


# ==============================================================================
# HALAMAN 1 — ANALISIS TEKS TUNGGAL
# ==============================================================================
def _set_example_text(sentiment_key: str) -> None:
    """Callback untuk mengisi textarea dengan contoh ulasan cepat."""
    st.session_state["single_review_input"] = QUICK_EXAMPLE_REVIEWS[sentiment_key]
    st.session_state["single_trigger_auto"] = False


def _clear_single_input() -> None:
    """Callback untuk mereset input dan hasil analisis tunggal."""
    st.session_state["single_review_input"] = ""
    st.session_state.pop("single_last_result", None)
    st.session_state.pop("single_last_details", None)


def render_single_text_page(
    model_bundle: Optional[Dict[str, object]],
    slang_dict: Dict[str, str],
) -> None:
    """Merender halaman Klasifikasi Sentimen Teks Tunggal."""
    st.markdown(
        """
        <div class="hero-header">
            <h1>🔍 Analisis Sentimen Ulasan Teks Tunggal</h1>
            <p>Uji klasifikasi sentimen satu ulasan pengguna aplikasi SATUSEHAT Mobile secara real-time menggunakan model IndoBERT terbaik.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model_bundle is None:
        st.error(
            "Model IndoBERT tidak berhasil dimuat. Periksa status error pada sidebar sebelum melakukan prediksi."
        )
        return

    if "single_review_input" not in st.session_state:
        st.session_state["single_review_input"] = ""

    # Tombol Contoh Ulasan Cepat
    st.markdown("**Contoh Ulasan Cepat (Klik untuk mengisi otomatis):**")
    ex_col1, ex_col2, ex_col3, ex_col4 = st.columns([1, 1, 1, 1.4])
    with ex_col1:
        st.button(
            "🔴 Contoh Negatif",
            width="stretch",
            on_click=_set_example_text,
            args=("Negatif",),
        )
    with ex_col2:
        st.button(
            "🟡 Contoh Netral",
            width="stretch",
            on_click=_set_example_text,
            args=("Netral",),
        )
    with ex_col3:
        st.button(
            "🟢 Contoh Positif",
            width="stretch",
            on_click=_set_example_text,
            args=("Positif",),
        )
    with ex_col4:
        st.button(
            "🧹 Bersihkan Input",
            width="stretch",
            on_click=_clear_single_input,
        )

    user_text = st.text_area(
        "Masukkan Ulasan Pengguna Aplikasi SATUSEHAT Mobile:",
        key="single_review_input",
        height=135,
        placeholder="Contoh: Aplikasinya sangat membantu untuk melihat sertifikat vaksin dan rekam medis secara cepat...",
    )

    btn_col, info_col = st.columns([1.2, 3.8])
    with btn_col:
        analyze_clicked = st.button(
            "🚀 Analisis Sentimen",
            type="primary",
            width="stretch",
        )
    with info_col:
        st.caption(
            "Validasi input aktif: ulasan minimal harus memiliki 2 kata alfabet setelah preprocessing "
        )

    if analyze_clicked:
        is_valid, err_msg, prep_details = validate_single_input(
            user_text,
            slang_dict=slang_dict,
        )
        if not is_valid:
            st.warning(f"⚠️ {err_msg}")
            st.session_state.pop("single_last_result", None)
            st.session_state["single_last_details"] = prep_details
        else:
            with st.spinner("Menjalankan inferensi IndoBERT..."):
                start_t = time.perf_counter()
                result = predict_single(
                    str(prep_details["cleaned_text"]),
                    model_bundle=model_bundle,
                    slang_dict=slang_dict,
                    is_preprocessed=True,
                )
                elapsed_ms = (time.perf_counter() - start_t) * 1000.0
                result["latency_ms"] = elapsed_ms

            st.session_state["single_last_result"] = result
            st.session_state["single_last_details"] = prep_details

    # Tampilkan hasil prediksi jika tersedia
    result = st.session_state.get("single_last_result")
    details = st.session_state.get("single_last_details")

    if result is not None and details is not None:
        label_id = str(result["label_id"])
        label_en = str(result["label_en"])
        confidence = float(result["confidence"])
        probs: Dict[str, float] = result["probabilities"]
        latency_ms = float(result.get("latency_ms", 0.0))
        style = SENTIMENT_STYLE[label_id]

        # 1. Card Hasil Prediksi Utama
        st.markdown(
            f"""
            <div class="prediction-card" style="background-color:{style['bg']}; border-color:{style['border']}; color:{style['text']};">
                <div class="prediction-card-label">Hasil Klasifikasi Sentimen IndoBERT</div>
                <div class="prediction-card-value">{style['icon']} {label_id} <span style="font-size:1.1rem; font-weight:600; opacity:0.8;">({label_en})</span></div>
                <div class="prediction-card-conf">
                    Tingkat Keyakinan (Confidence Score): <b>{confidence:.2f}%</b>
                    <span style="font-size:0.85rem; font-weight:500; margin-left:0.75rem; opacity:0.8;">
                        • Waktu inferensi: {latency_ms:.1f} ms
                    </span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 2. 3 Metric Cards Detail Probabilitas
        m_col1, m_col2, m_col3 = st.columns(3)
        metric_specs = [
            (m_col1, "Negatif", "Negative"),
            (m_col2, "Netral", "Neutral"),
            (m_col3, "Positif", "Positive"),
        ]
        for col, lbl_id, lbl_en in metric_specs:
            val = float(probs.get(lbl_id, 0.0))
            st_cfg = SENTIMENT_STYLE[lbl_id]
            is_top = lbl_id == label_id
            badge_note = "Kelas Terprediksi" if is_top else "Probabilitas Kelas"
            with col:
                st.markdown(
                    f"""
                    <div class="kpi-card" style="border-top-color:{st_cfg['color']};">
                        <div class="kpi-title">{st_cfg['icon']} {lbl_id} ({lbl_en})</div>
                        <div class="kpi-value" style="color:{st_cfg['text']};">{val:.2f}%</div>
                        <div class="kpi-sub">{badge_note}</div>
                        <div class="prob-bar-track">
                            <div class="prob-bar-fill" style="width:{min(max(val, 0.0), 100.0):.2f}%; background-color:{st_cfg['color']};"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # 3. Horizontal Bar Chart Distribusi Confidence
        st.markdown("")
        fig_conf = create_single_confidence_chart(probs)
        st.plotly_chart(fig_conf, width="stretch")

        # 4. Panel Transparansi Preprocessing
        with st.expander("🔎 Panel Transparansi Preprocessing Teks", expanded=True):
            c_raw, c_clean = st.columns(2)
            with c_raw:
                st.markdown("**Teks Asli (Input Pengguna):**")
                st.markdown(
                    f'<div class="text-compare-box">{details["raw_text"]}</div>',
                    unsafe_allow_html=True,
                )
            with c_clean:
                st.markdown(
                    f"**Teks Hasil Preprocessing ({details['word_count']} kata):**"
                )
                st.markdown(
                    f'<div class="text-compare-box">{details["cleaned_text"]}</div>',
                    unsafe_allow_html=True,
                )

            slang_repl = details.get("slang_replacements") or []
            if slang_repl:
                repl_str = ", ".join(f"`{src}` → `{dst}`" for src, dst in slang_repl)
                st.info(f"**Normalisasi Slang Terdeteksi ({len(slang_repl)} token):** {repl_str}")
            else:
                st.caption(
                    "Tahapan yang dijalankan: casefolding → hapus URL → hapus angka → ganti `-` dengan spasi → "
                    "hapus karakter non-alfabet → normalisasi huruf berulang ≥ 3× → rapikan spasi → normalisasi slang. "
                    "**Stopword removal dan stemming tidak diterapkan** agar konteks kalimat tetap utuh bagi IndoBERT."
                )


# ==============================================================================
# HALAMAN 2 — ANALISIS File (CSV / TXT)
# ==============================================================================
def render_batch_analysis_page(
    model_bundle: Optional[Dict[str, object]],
    slang_dict: Dict[str, str],
) -> None:
    """Merender halaman Analisis File untuk file unggahan .csv atau .txt."""
    st.markdown(
        """
        <div class="hero-header">
            <h1>📂 Analisis Sentimen File (File CSV / TXT)</h1>
            <p>Unggah kumpulan ulasan pengguna SATUSEHAT dalam format <b>.csv</b> atau <b>.txt</b> untuk klasifikasi mini-batch, ringkasan KPI, visualisasi distribusi, dan ekspor hasil.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model_bundle is None:
        st.error(
            "Model IndoBERT tidak berhasil dimuat. Periksa status error pada sidebar sebelum menjalankan analisis File."
        )
        return

    uploaded_file = st.file_uploader(
        "Unggah File Ulasan (.csv atau .txt)",
        type=["csv", "txt"],
        help="Untuk CSV, pilih kolom teks ulasan yang akan dianalisis. Untuk TXT, setiap baris tidak kosong dihitung sebagai satu ulasan.",
    )

    texts_to_process: Optional[List[str]] = None
    actual_labels_raw: Optional[List[object]] = None
    source_filename = ""

    if uploaded_file is not None:
        source_filename = uploaded_file.name
        ext = Path(source_filename).suffix.lower()

        if ext == ".csv":
            df_up, status_msg = read_uploaded_csv(uploaded_file)
            if df_up is None:
                st.error(f"❌ {status_msg}")
                return

            st.success(f"✅ {status_msg}")

            col_cfg1, col_cfg2 = st.columns(2)
            columns_list = list(df_up.columns)
            default_idx = detect_default_text_column(columns_list)

            with col_cfg1:
                selected_text_col = st.selectbox(
                    "Pilih Kolom Teks Ulasan:",
                    options=columns_list,
                    index=default_idx,
                    help="Otomatis mendeteksi kolom bernama content, ulasan, review, atau text jika tersedia.",
                )

            with col_cfg2:
                optional_label_options = ["-- Tidak Ada --"] + [
                    c for c in columns_list if c != selected_text_col
                ]
                selected_label_col = st.selectbox(
                    "Kolom Label Aktual (Opsional, untuk Evaluasi):",
                    options=optional_label_options,
                    index=0,
                    help="Pilih jika file CSV memiliki label ground-truth (0/1/2, Negative/Neutral/Positive, atau Negatif/Netral/Positif).",
                )

            # Filter baris teks kosong / NaN
            series_text = df_up[selected_text_col]
            valid_mask = series_text.notna() & (series_text.astype(str).str.strip() != "")
            valid_count = int(valid_mask.sum())
            dropped_count = len(df_up) - valid_count

            if valid_count == 0:
                st.warning(
                    f"⚠️ Kolom `{selected_text_col}` tidak memiliki teks ulasan yang valid (semua kosong)."
                )
                return

            info_note = f"Siap menganalisis **{valid_count:,}** ulasan dari kolom `{selected_text_col}`."
            if dropped_count > 0:
                info_note += f" ({dropped_count:,} baris kosong dilewati otomatis.)"
            st.info(info_note)

            texts_to_process = df_up.loc[valid_mask, selected_text_col].astype(str).tolist()
            if selected_label_col != "-- Tidak Ada --":
                actual_labels_raw = df_up.loc[valid_mask, selected_label_col].tolist()

        elif ext == ".txt":
            lines, status_msg = read_uploaded_txt(uploaded_file)
            if lines is None:
                st.error(f"❌ {status_msg}")
                return

            st.success(f"✅ {status_msg}")
            st.info(f"Siap menganalisis **{len(lines):,}** baris ulasan dari `{source_filename}`.")
            texts_to_process = lines
        else:
            st.error("❌ Format file tidak didukung. Harap unggah file `.csv` atau `.txt`.")
            return

        # Tombol eksekusi analisis File
        if st.button("🚀 Jalankan Analisis File", type="primary"):
            progress_bar = st.progress(0.0)
            status_placeholder = st.empty()
            total_items = len(texts_to_process)
            start_t = time.perf_counter()

            def _on_progress(done: int, total: int) -> None:
                ratio = min(done / max(total, 1), 1.0)
                progress_bar.progress(ratio)
                status_placeholder.caption(
                    f"Memproses inferensi mini-batch IndoBERT: **{done:,} / {total:,}** ulasan ({ratio * 100:.1f}%)..."
                )

            status_placeholder.caption(f"Memulai preprocessing & inferensi {total_items:,} ulasan...")
            df_results = predict_batch(
                texts_to_process,
                model_bundle=model_bundle,
                slang_dict=slang_dict,
                batch_size=DEFAULT_BATCH_SIZE,
                progress_callback=_on_progress,
            )
            elapsed_s = time.perf_counter() - start_t
            progress_bar.progress(1.0)
            status_placeholder.success(
                f"✅ Selesai menganalisis **{total_items:,}** ulasan dalam **{elapsed_s:.2f} detik**."
            )

            if actual_labels_raw is not None and len(actual_labels_raw) == len(df_results):
                df_results["Label Aktual"] = [
                    normalize_actual_label(v) for v in actual_labels_raw
                ]

            st.session_state["batch_results_df"] = df_results
            st.session_state["batch_source_name"] = Path(source_filename).stem
            st.session_state["batch_elapsed_s"] = elapsed_s

    # Tampilkan hasil analisis File jika sudah pernah dijalankan
    df_res: Optional[pd.DataFrame] = st.session_state.get("batch_results_df")
    if df_res is None or df_res.empty:
        st.caption(
            "Unggah file `.csv` atau `.txt` di atas lalu klik **Jalankan Analisis File** untuk melihat ringkasan hasil, "
            "dan visualisasi sentimen."
        )
        return

    st.divider()

    # ------------------------------------------------------------------
    # 1. 4 KPI SUMMARY CARDS
    # ------------------------------------------------------------------
    total_n = len(df_res)
    avg_conf = float(df_res["Confidence (%)"].mean())
    counts = df_res["Label Sentimen"].value_counts()

    pos_n = int(counts.get("Positif", 0))
    neu_n = int(counts.get("Netral", 0))
    neg_n = int(counts.get("Negatif", 0))

    pos_pct = pos_n / total_n * 100.0
    neu_pct = neu_n / total_n * 100.0
    neg_pct = neg_n / total_n * 100.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color:#0D9488;">
                <div class="kpi-title">📊 Total Ulasan Diproses</div>
                <div class="kpi-value">{total_n:,}</div>
                <div class="kpi-sub">Rata-rata Confidence: <b>{avg_conf:.2f}%</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color:{SENTIMENT_COLORS['Positif']};">
                <div class="kpi-title">😊 Sentimen Positif</div>
                <div class="kpi-value" style="color:#166534;">{pos_n:,}</div>
                <div class="kpi-sub"><b>{pos_pct:.2f}%</b> dari total ulasan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color:{SENTIMENT_COLORS['Netral']};">
                <div class="kpi-title">😐 Sentimen Netral</div>
                <div class="kpi-value" style="color:#92400E;">{neu_n:,}</div>
                <div class="kpi-sub"><b>{neu_pct:.2f}%</b> dari total ulasan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color:{SENTIMENT_COLORS['Negatif']};">
                <div class="kpi-title">😠 Sentimen Negatif</div>
                <div class="kpi-value" style="color:#991B1B;">{neg_n:,}</div>
                <div class="kpi-sub"><b>{neg_pct:.2f}%</b> dari total ulasan</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ------------------------------------------------------------------
    # 2. PREVIEW TABEL TERBATAS (MAKSIMAL 7 BARIS PERTAMA) + DOWNLOAD CSV
    # ------------------------------------------------------------------
    st.markdown(
        '<div class="section-title">📋 Pratinjau Hasil Prediksi (Dibatasi 7 Baris Pertama)</div>',
        unsafe_allow_html=True,
    )

    f_col1, f_col2 = st.columns([2.5, 1.5])
    with f_col1:
        selected_filter = st.radio(
            "Filter Cepat Sampel Pratinjau:",
            options=["Semua", "Positif", "Netral", "Negatif"],
            horizontal=True,
        )
    with f_col2:
        csv_bytes = df_res.to_csv(index=False).encode("utf-8-sig")
        base_name = st.session_state.get("batch_source_name", "satusehat")
        st.download_button(
            label=f"⬇️ Unduh Semua Hasil Prediksi (.csv) — {total_n:,} baris",
            data=csv_bytes,
            file_name=f"hasil_sentimen_{base_name}.csv",
            mime="text/csv",
            type="primary",
            width="stretch",
        )

    if selected_filter == "Semua":
        df_filtered = df_res
    else:
        df_filtered = df_res[df_res["Label Sentimen"] == selected_filter]

    if df_filtered.empty:
        st.info(f"Tidak ada ulasan yang terklasifikasi sebagai **{selected_filter}**.")
    else:
        df_preview = (
            df_filtered[["Ulasan", "Label Sentimen", "Confidence (%)"]]
            .head(PREVIEW_ROW_LIMIT)
            .reset_index(drop=True)
        )
        df_preview.index = np.arange(1, len(df_preview) + 1)

        st.dataframe(
            style_preview_dataframe(df_preview),
            width="stretch",
            column_config={
                "Ulasan": st.column_config.TextColumn("Ulasan", width="large"),
                "Label Sentimen": st.column_config.TextColumn("Label Sentimen", width="small"),
                "Confidence (%)": st.column_config.NumberColumn("Confidence (%)", width="small"),
            },
        )
        st.caption(
            f"Menampilkan **{len(df_preview)}** sampel teratas dari **{len(df_filtered):,}** ulasan "
            f"(kategori: **{selected_filter}**). Seluruh **{total_n:,}** baris tersedia melalui tombol unduh CSV di atas."
        )

    # ------------------------------------------------------------------
    # 3. GRAFIK DISTRIBUSI SENTIMEN (BAR & DONUT BERDAMPINGAN)
    # ------------------------------------------------------------------
    st.markdown(
        '<div class="section-title">📈 Distribusi Sentimen Keseluruhan Data</div>',
        unsafe_allow_html=True,
    )
    ch_col1, ch_col2 = st.columns(2)
    with ch_col1:
        st.plotly_chart(create_sentiment_bar_chart(df_res), width="stretch")
    with ch_col2:
        st.plotly_chart(create_sentiment_donut_chart(df_res), width="stretch")

    # ------------------------------------------------------------------
    # 4. OPSIONAL OTOMATIS: CONFUSION MATRIX & CLASSIFICATION REPORT
    # ------------------------------------------------------------------
    if "Label Aktual" in df_res.columns:
        valid_eval = df_res[df_res["Label Aktual"].notna()].copy()
        if not valid_eval.empty:
            st.divider()
            st.markdown(
                '<div class="section-title">🎯 Evaluasi Otomatis terhadap Label Aktual</div>',
                unsafe_allow_html=True,
            )
            eval_labels = ["Negatif", "Netral", "Positif"]
            y_true = valid_eval["Label Aktual"].tolist()
            y_pred = valid_eval["Label Sentimen"].tolist()

            acc = accuracy_score(y_true, y_pred) * 100.0
            f1_macro = f1_score(y_true, y_pred, labels=eval_labels, average="macro", zero_division=0) * 100.0
            f1_weighted = f1_score(y_true, y_pred, labels=eval_labels, average="weighted", zero_division=0) * 100.0

            ec1, ec2, ec3, ec4 = st.columns(4)
            ec1.metric("Sampel Dievaluasi", f"{len(valid_eval):,}")
            ec2.metric("Accuracy", f"{acc:.2f}%")
            ec3.metric("Weighted F1-Score", f"{f1_weighted:.2f}%")
            ec4.metric("Macro F1-Score", f"{f1_macro:.2f}%")

            cm = confusion_matrix(y_true, y_pred, labels=eval_labels)
            rep_dict = classification_report(
                y_true,
                y_pred,
                labels=eval_labels,
                output_dict=True,
                zero_division=0,
            )

            rep_rows = []
            for lbl in eval_labels + ["macro avg", "weighted avg"]:
                if lbl in rep_dict:
                    entry = rep_dict[lbl]
                    rep_rows.append(
                        {
                            "Kelas": lbl.title() if "avg" in lbl else lbl,
                            "Precision (%)": round(entry["precision"] * 100.0, 2),
                            "Recall (%)": round(entry["recall"] * 100.0, 2),
                            "F1-Score (%)": round(entry["f1-score"] * 100.0, 2),
                            "Support": int(entry["support"]),
                        }
                    )

            cm_col, rep_col = st.columns([1.1, 1])
            with cm_col:
                st.plotly_chart(
                    create_confusion_matrix_chart(cm, eval_labels),
                    width="stretch",
                )
            with rep_col:
                st.markdown("**Classification Report**")
                st.dataframe(
                    pd.DataFrame(rep_rows),
                    width="stretch",
                    hide_index=True,
                )
        else:
            st.warning(
                "⚠️ Kolom label aktual yang dipilih tidak memiliki nilai yang cocok dengan format label sentimen "
                "(`0/1/2`, `Negative/Neutral/Positive`, atau `Negatif/Netral/Positif`)."
            )


# ==============================================================================
# HALAMAN 3 — INFO & EVALUASI MODEL
# ==============================================================================
def render_model_info_page() -> None:
    """Merender halaman Info & Evaluasi Model (Ringkasan Evaluasi Test Set)."""
    st.markdown(
        """
        <div class="hero-header">
            <h1>📊 Info & Evaluasi Model</h1>
            <p>Ringkasan performa evaluasi model terbaik IndoBERT (Class Weight + Hyperparameter Tuning) pada data uji (Test Set).</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    test_summary, df_per_class, source_note = load_experiment_artifacts()

    # 1. KPI Evaluasi Test Set Terbaik
    st.markdown(
        '<div class="section-title">🏆 Ringkasan Evaluasi Test Set (Model Terbaik)</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Sumber data evaluasi: {source_note} • Total data uji: **{int(test_summary.get('Total Support', 12388)):,}** ulasan."
    )

    m1, m2, m3, m4 = st.columns(4)
    kpi_specs = [
        (m1, "Accuracy", f"{test_summary['Accuracy']:.2f}%", "#0D9488", "Ketepatan klasifikasi keseluruhan"),
        (m2, "Weighted F1-Score", f"{test_summary['Weighted F1']:.2f}%", "#2563EB", "F1 berbobot proporsi tiap kelas"),
        (m3, "Macro F1-Score", f"{test_summary['Macro F1']:.2f}%", "#7C3AED", "Rata-rata F1 setara antar 3 kelas"),
        (m4, "F1-Score Neutral", f"{test_summary['F1 Neutral']:.2f}%", "#F59E0B", "Performa kelas minoritas (Netral)"),
    ]
    for col, title, val, accent, sub in kpi_specs:
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top-color:{accent};">
                    <div class="kpi-title">{title}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 2. Detail Evaluasi Per Kelas
    st.markdown("")
    ev_col1, ev_col2 = st.columns([1.35, 1])
    with ev_col1:
        st.plotly_chart(
            create_per_class_metrics_chart(df_per_class),
            width="stretch",
        )
    with ev_col2:
        st.markdown("**Tabel Metrik Test Set per Kelas**")
        df_disp = df_per_class.copy()
        for c in ("Precision", "Recall", "F1"):
            if c in df_disp.columns:
                df_disp[f"{c} (%)"] = (df_disp[c].astype(float) * 100.0).round(2)
        show_cols = [c for c in ("Kelas", "Precision (%)", "Recall (%)", "F1 (%)", "Support") if c in df_disp.columns]
        st.dataframe(df_disp[show_cols], width="stretch", hide_index=True)

        st.info(
            "**Catatan Penelitian:** Penggunaan metode **Class Weight** secara khusus membantu meningkatkan "
            "sensitivitas model (Recall) pada kelas minoritas **Neutral** sebesar **40,41%** tanpa mengorbankan "
            "stabilitas kelas mayoritas **Negative (F1 83,08%)** dan **Positive (F1 80,74%)**."
        )


# ==============================================================================
# ENTRY POINT APLIKASI
# ==============================================================================
def main() -> None:
    inject_custom_css()

    # Deteksi otomatis folder model & muat model IndoBERT (cached)
    model_dir, dir_msg = resolve_model_dir()
    model_bundle: Optional[Dict[str, object]] = None
    model_error: Optional[str] = None

    if model_dir is None:
        model_error = dir_msg
    else:
        try:
            with st.spinner("Memuat model IndoBERT ke memori..."):
                model_bundle = load_model_and_tokenizer(str(model_dir))
        except Exception as exc:
            model_error = f"Gagal memuat model IndoBERT: {exc}"

    # Muat kamus slang opsional (cached)
    slang_dict, _ = get_slang_dictionary()

    # Render sidebar & dapatkan halaman terpilih
    active_page = render_sidebar(
        model_bundle=model_bundle,
        model_error=model_error,
    )

    if active_page == "Analisis Teks Tunggal":
        render_single_text_page(model_bundle=model_bundle, slang_dict=slang_dict)
    elif active_page == "Analisis File (CSV/TXT)":
        render_batch_analysis_page(model_bundle=model_bundle, slang_dict=slang_dict)
    else:
        render_model_info_page()


if __name__ == "__main__":
    main()
