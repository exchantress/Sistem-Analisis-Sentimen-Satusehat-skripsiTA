"""Modul visualisasi interaktif (Plotly & WordCloud opsional) untuk hasil sentimen."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import INDONESIAN_STOPWORDS, SENTIMENT_COLORS, SENTIMENT_ORDER_ID

try:
    from wordcloud import WordCloud

    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False


_BASE_LAYOUT = dict(
    font=dict(family="Inter, Segoe UI, sans-serif", size=13, color="#1E293B"),
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    margin=dict(l=20, r=20, t=48, b=20),
)


def create_single_confidence_chart(probabilities: Dict[str, float]) -> go.Figure:
    """Horizontal bar chart distribusi probabilitas confidence untuk 3 kelas sentimen."""
    labels = ["Positif", "Netral", "Negatif"]
    values = [float(probabilities.get(lbl, 0.0)) for lbl in labels]
    colors = [SENTIMENT_COLORS[lbl] for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(
                color=colors,
                line=dict(width=0),
                cornerradius=6,
            ),
            text=[f"<b>{v:.2f}%</b>" for v in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Probabilitas: %{x:.2f}%<extra></extra>",
        )
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(
            text="Distribusi Probabilitas (Confidence) per Kelas",
            font=dict(size=15, color="#0F172A"),
            x=0,
        ),
        xaxis=dict(
            range=[0, 114],
            title="Probabilitas (%)",
            gridcolor="#E2E8F0",
            zeroline=False,
            ticksuffix="%",
        ),
        yaxis=dict(
            autorange="reversed",
            title="",
            showgrid=False,
        ),
        height=240,
        showlegend=False,
    )
    return fig


def create_sentiment_bar_chart(df_results: pd.DataFrame) -> go.Figure:
    """Bar chart jumlah ulasan per kategori sentimen dengan anotasi angka & persen."""
    total = max(len(df_results), 1)
    counts_series = df_results["Label Sentimen"].value_counts()

    labels = list(SENTIMENT_ORDER_ID)
    counts = [int(counts_series.get(lbl, 0)) for lbl in labels]
    pcts = [c / total * 100.0 for c in counts]
    colors = [SENTIMENT_COLORS[lbl] for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=counts,
            marker=dict(color=colors, cornerradius=8),
            text=[f"<b>{c:,}</b><br>({p:.1f}%)" for c, p in zip(counts, pcts)],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=(
                "<b>%{x}</b><br>Jumlah: %{y:,} ulasan"
                "<br>Proporsi: %{customdata:.2f}%<extra></extra>"
            ),
            customdata=pcts,
        )
    )

    max_count = max(counts) if counts else 1
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(
            text="Distribusi Jumlah Ulasan per Sentimen",
            font=dict(size=15, color="#0F172A"),
            x=0,
        ),
        xaxis=dict(title="", showgrid=False),
        yaxis=dict(
            title="Jumlah Ulasan",
            range=[0, max_count * 1.24 + 1],
            gridcolor="#E2E8F0",
            zeroline=False,
        ),
        height=370,
        showlegend=False,
    )
    return fig


def create_sentiment_donut_chart(df_results: pd.DataFrame) -> go.Figure:
    """Donut chart persentase sentimen dengan total ulasan di tengah."""
    total = len(df_results)
    counts_series = df_results["Label Sentimen"].value_counts()

    labels = list(SENTIMENT_ORDER_ID)
    counts = [int(counts_series.get(lbl, 0)) for lbl in labels]
    colors = [SENTIMENT_COLORS[lbl] for lbl in labels]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=counts,
            hole=0.56,
            sort=False,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
            textinfo="label+percent",
            textposition="outside",
            hovertemplate=(
                "<b>%{label}</b><br>Jumlah: %{value:,} ulasan"
                "<br>Persentase: %{percent}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(
            text="Proporsi Persentase Sentimen",
            font=dict(size=15, color="#0F172A"),
            x=0,
        ),
        height=370,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.12,
            xanchor="center",
            x=0.5,
        ),
        annotations=[
            dict(
                text=f"<b>{total:,}</b><br><span style='font-size:12px;color:#64748B'>Total Ulasan</span>",
                x=0.5,
                y=0.5,
                font=dict(size=18, color="#0F172A"),
                showarrow=False,
            )
        ],
    )
    return fig


def create_confidence_by_sentiment_chart(df_results: pd.DataFrame) -> go.Figure:
    """Box plot distribusi & rata-rata confidence score untuk setiap kelas sentimen."""
    fig = go.Figure()

    for lbl in SENTIMENT_ORDER_ID:
        subset = df_results.loc[df_results["Label Sentimen"] == lbl, "Confidence (%)"]
        if subset.empty:
            continue
        mean_val = float(subset.mean())
        fig.add_trace(
            go.Box(
                y=subset,
                name=f"{lbl} (Rata-rata: {mean_val:.1f}%)",
                marker_color=SENTIMENT_COLORS[lbl],
                boxmean=True,
                boxpoints="outliers",
                jitter=0.25,
                hovertemplate=(
                    f"<b>{lbl}</b><br>Confidence: %{{y:.2f}}%<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(
            text="Distribusi & Rata-rata Confidence Score per Kelas Sentimen",
            font=dict(size=15, color="#0F172A"),
            x=0,
        ),
        xaxis=dict(title="", showgrid=False),
        yaxis=dict(
            title="Confidence Score (%)",
            range=[0, 105],
            gridcolor="#E2E8F0",
            ticksuffix="%",
            zeroline=False,
        ),
        height=360,
        showlegend=False,
    )
    return fig


def extract_top_words(
    cleaned_texts: Sequence[str],
    top_n: int = 10,
) -> List[Tuple[str, int]]:
    """Menghitung Top-N kata tersering (filter stopword khusus visualisasi)."""
    counter: Counter[str] = Counter()
    for text in cleaned_texts:
        if not text:
            continue
        for token in str(text).split():
            if len(token) <= 2:
                continue
            if token in INDONESIAN_STOPWORDS:
                continue
            counter[token] += 1
    return counter.most_common(top_n)


def create_top_words_chart(
    cleaned_texts: Sequence[str],
    sentiment_label: str = "Semua",
    top_n: int = 10,
) -> Optional[go.Figure]:
    """Horizontal bar chart Top-N kata kunci per kategori sentimen."""
    top_words = extract_top_words(cleaned_texts, top_n=top_n)
    if not top_words:
        return None

    words = [w for w, _ in top_words]
    freqs = [c for _, c in top_words]
    bar_color = SENTIMENT_COLORS.get(sentiment_label, "#0D9488")

    fig = go.Figure(
        go.Bar(
            x=freqs,
            y=words,
            orientation="h",
            marker=dict(color=bar_color, cornerradius=6),
            text=[f"<b>{f:,}</b>" for f in freqs],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Frekuensi: %{x:,} kali<extra></extra>",
        )
    )

    max_freq = max(freqs) if freqs else 1
    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(
            text=f"Top {len(words)} Kata Paling Sering Muncul — {sentiment_label}",
            font=dict(size=15, color="#0F172A"),
            x=0,
        ),
        xaxis=dict(
            title="Frekuensi Kemunculan",
            range=[0, max_freq * 1.18 + 1],
            gridcolor="#E2E8F0",
            zeroline=False,
        ),
        yaxis=dict(
            autorange="reversed",
            title="",
            showgrid=False,
        ),
        height=360,
        showlegend=False,
    )
    return fig


def create_wordcloud_image(
    cleaned_texts: Sequence[str],
    sentiment_label: str = "Semua",
):
    """Menghasilkan gambar WordCloud (PIL Image) jika library `wordcloud` tersedia."""
    if not WORDCLOUD_AVAILABLE:
        return None

    freqs = dict(extract_top_words(cleaned_texts, top_n=80))
    if not freqs:
        return None

    colormap_map = {
        "Positif": "Greens",
        "Netral": "YlOrBr",
        "Negatif": "Reds",
        "Semua": "Teal",
    }
    cmap = colormap_map.get(sentiment_label, "viridis")
    # Pastikan colormap valid di matplotlib
    if cmap == "Teal":
        cmap = "GnBu"

    wc = WordCloud(
        width=760,
        height=420,
        background_color="white",
        colormap=cmap,
        max_words=80,
        prefer_horizontal=0.85,
        collocations=False,
        random_state=42,
    ).generate_from_frequencies(freqs)

    return wc.to_image()


def create_confusion_matrix_chart(
    cm: np.ndarray,
    labels: Sequence[str],
) -> go.Figure:
    """Heatmap interaktif Confusion Matrix dengan jumlah absolut dan persentase baris."""
    row_sums = cm.sum(axis=1, keepdims=True)
    pct_matrix = np.divide(
        cm,
        np.where(row_sums == 0, 1, row_sums),
    ) * 100.0

    text_annotations = [
        [
            f"<b>{int(cm[i, j]):,}</b><br>({pct_matrix[i, j]:.1f}%)"
            for j in range(len(labels))
        ]
        for i in range(len(labels))
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=list(labels),
            y=list(labels),
            text=text_annotations,
            texttemplate="%{text}",
            textfont=dict(size=13),
            colorscale="Teal",
            showscale=True,
            hovertemplate=(
                "Aktual: <b>%{y}</b><br>Prediksi: <b>%{x}</b>"
                "<br>Jumlah: %{z:,}<extra></extra>"
            ),
        )
    )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(
            text="Confusion Matrix (Label Aktual vs Prediksi Model)",
            font=dict(size=15, color="#0F172A"),
            x=0,
        ),
        xaxis=dict(title="Label Prediksi", side="bottom"),
        yaxis=dict(title="Label Aktual", autorange="reversed"),
        height=380,
    )
    return fig


def create_per_class_metrics_chart(df_per_class: pd.DataFrame) -> go.Figure:
    """Grouped bar chart Precision, Recall, dan F1-Score per kelas pada test set."""
    metrics = ["Precision", "Recall", "F1"]
    metric_colors = {
        "Precision": "#0EA5E9",
        "Recall": "#8B5CF6",
        "F1": "#0D9488",
    }

    fig = go.Figure()
    for metric in metrics:
        if metric not in df_per_class.columns:
            continue
        vals = df_per_class[metric].astype(float) * 100.0
        fig.add_trace(
            go.Bar(
                name=metric,
                x=df_per_class["Kelas"],
                y=vals,
                marker=dict(color=metric_colors[metric], cornerradius=6),
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                hovertemplate=f"<b>%{{x}}</b><br>{metric}: %{{y:.2f}}%<extra></extra>",
            )
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        barmode="group",
        title=dict(
            text="Evaluasi Test Set: Precision, Recall, dan F1-Score per Kelas",
            font=dict(size=15, color="#0F172A"),
            x=0,
        ),
        xaxis=dict(title="", showgrid=False),
        yaxis=dict(
            title="Skor (%)",
            range=[0, 108],
            gridcolor="#E2E8F0",
            ticksuffix="%",
            zeroline=False,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=370,
    )
    return fig


def create_tuning_comparison_chart(df_tuning: pd.DataFrame) -> go.Figure:
    """Grafik perbandingan metrik antar trial Hyperparameter Tuning."""
    df_plot = df_tuning.copy()
    if "Trial" in df_plot.columns:
        df_plot["Label Trial"] = df_plot.apply(
            lambda r: (
                f"Trial {int(r['Trial'])} "
                f"(LR={r['Learning Rate']}, BS={int(r['Batch Size'])}, Ep={int(r['Epochs'])})"
            ),
            axis=1,
        )
    else:
        df_plot["Label Trial"] = [f"Trial {i + 1}" for i in range(len(df_plot))]

    metric_specs = [
        ("F1 Macro", "#0D9488"),
        ("F1 Weighted", "#3B82F6"),
        ("Accuracy", "#6366F1"),
        ("F1 Neutral", "#F59E0B"),
    ]

    fig = go.Figure()
    for col, color in metric_specs:
        if col not in df_plot.columns:
            continue
        vals = df_plot[col].astype(float) * 100.0
        fig.add_trace(
            go.Scatter(
                x=df_plot["Label Trial"],
                y=vals,
                mode="lines+markers",
                name=col,
                line=dict(color=color, width=2.5),
                marker=dict(size=8),
                hovertemplate=f"<b>%{{x}}</b><br>{col}: %{{y:.2f}}%<extra></extra>",
            )
        )

    fig.update_layout(
        **_BASE_LAYOUT,
        title=dict(
            text="Perbandingan Performa Seluruh Trial Hyperparameter Tuning (Validation Set)",
            font=dict(size=15, color="#0F172A"),
            x=0,
        ),
        xaxis=dict(title="", tickangle=-22, showgrid=False),
        yaxis=dict(
            title="Skor (%)",
            gridcolor="#E2E8F0",
            ticksuffix="%",
            zeroline=False,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=400,
    )
    return fig
