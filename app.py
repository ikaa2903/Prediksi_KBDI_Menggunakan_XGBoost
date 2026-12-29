import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from xgboost import XGBRegressor

st.set_page_config(page_title="Prediksi KBDI Kubu Raya", page_icon="🔥", layout="wide")

# ------------------------------------------------------------
# KONSTANTA
# ------------------------------------------------------------
DATA = Path(__file__).parent / "data"
TARGETS = ["y_h1", "y_h3", "y_h7"]
HORIZON = {"y_h1": "H+1", "y_h3": "H+3", "y_h7": "H+7"}
MODELS = ["Persistence", "XGBoost", "XGBoost (tanpa musiman)"]
WARNA_MODEL = {
    "Persistence": "#9CA3AF",
    "XGBoost": "#E8590C",
    "XGBoost (tanpa musiman)": "#2B8A9E",
}
WARNA_SPLIT = {"train": "#94A3B8", "val": "#F59E0B", "test": "#2B8A9E"}
NAMA_SPLIT = {"train": "Data latih", "val": "Data validasi", "test": "Data uji"}
BULAN = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "Mei",
    "Jun",
    "Jul",
    "Agu",
    "Sep",
    "Okt",
    "Nov",
    "Des",
]

# kategori KBDI (kelas menurut Massuro dkk.)
KATEGORI = [
    (100, "Rendah", "#2F9E44", "0 - 99"),
    (150, "Sedang", "#F59F00", "100 - 149"),
    (175, "Tinggi", "#E8590C", "150 - 174"),
    (999, "Ekstrem", "#C92A2A", "175 - 203"),
]


def kategori(nilai):
    for batas, nama, warna, _ in KATEGORI:
        if nilai < batas:
            return nama, warna


# ------------------------------------------------------------
# GAYA TAMPILAN
# ------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 1.6rem; max-width: 1240px;}
h1, h2, h3 {letter-spacing: -0.01em;}

/* tab seperti tombol pil (selector baru dan lama) */
[role="tablist"], div[data-baseweb="tab-list"] {gap: 8px; border-bottom: 1px solid #E5E7EB; padding-bottom: 12px;}
.react-aria-SelectionIndicator, div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {display: none !important;}
[data-testid="stTab"], button[data-baseweb="tab"] {border-radius: 999px; padding: 8px 22px; height: auto; background: #F3F4F6;}
[data-testid="stTab"] p, button[data-baseweb="tab"] p {font-size: 0.95rem; font-weight: 600; color: #4B5563;}
[data-testid="stTab"][aria-selected="true"], button[data-baseweb="tab"][aria-selected="true"] {background: #E8590C;}
[data-testid="stTab"][aria-selected="true"] p, button[data-baseweb="tab"][aria-selected="true"] p {color: #FFFFFF;}

/* kepala halaman */
.hero {background: linear-gradient(120deg, #7C2D12 0%, #C2410C 55%, #EA580C 100%); border-radius: 20px;
       padding: 28px 34px; margin-bottom: 18px; color: #FFFFFF;}
.hero h1 {font-size: 1.75rem; margin: 0 0 8px 0; color: #FFFFFF;}
.hero p {margin: 0; line-height: 1.6; color: #FFEDD5; max-width: 880px;}
.hero .chip {display: inline-block; background: rgba(255,255,255,0.16); border-radius: 999px;
             padding: 3px 14px; font-size: 0.8rem; margin: 12px 8px 0 0; color: #FFFFFF;}

/* judul bagian */
.bagian {margin: 26px 0 12px 0; padding-left: 12px; border-left: 4px solid #E8590C;}
.bagian .j {font-size: 1.15rem; font-weight: 700; color: #111827;}
.bagian .s {font-size: 0.88rem; color: #6B7280; margin-top: 2px;}

/* kartu angka */
.stat {background: #FFFFFF; border: 1px solid #E5E7EB; border-radius: 16px; padding: 16px 20px;
       box-shadow: 0 1px 2px rgba(16,24,40,0.04); height: 100%;}
.stat .l {color: #6B7280; font-size: 0.84rem;}
.stat .n {font-size: 1.9rem; font-weight: 700; color: #111827; line-height: 1.3;}
.stat .n small {font-size: 0.9rem; font-weight: 500; color: #6B7280;}
.stat .d {color: #6B7280; font-size: 0.8rem; min-height: 1.1rem;}
.stat.oranye {border-top: 4px solid #E8590C;}
.stat.biru {border-top: 4px solid #2B8A9E;}
.stat.abu {border-top: 4px solid #9CA3AF;}

/* kartu hasil prediksi */
.kartu {border: 1px solid #E5E7EB; border-radius: 18px; padding: 20px; text-align: center; background: #FFFFFF;
        box-shadow: 0 1px 3px rgba(16,24,40,0.06);}
.kartu .judul {color: #6B7280; font-size: 0.85rem;}
.kartu .angka {font-size: 2.4rem; font-weight: 800; margin: 4px 0; color: #111827;}
.kartu .badge {display: inline-block; color: #FFFFFF; border-radius: 999px; padding: 3px 16px; font-size: 0.82rem; font-weight: 600;}
.chip-kat {display: inline-block; color: #FFFFFF; border-radius: 999px; padding: 2px 12px; font-size: 0.78rem; margin: 2px 4px 2px 0;}
.catatan {color: #6B7280; font-size: 0.85rem;}
div[data-testid="stDataFrame"] {border-radius: 12px;}
</style>
""",
    unsafe_allow_html=True,
)


def bagian(judul, sub=""):
    st.markdown(
        f'<div class="bagian"><div class="j">{judul}</div>'
        + (f'<div class="s">{sub}</div>' if sub else "")
        + "</div>",
        unsafe_allow_html=True,
    )


def stat(kolom, label, nilai, sub="", warna="oranye", satuan=""):
    kolom.markdown(
        f'<div class="stat {warna}"><div class="l">{label}</div>'
        f'<div class="n">{nilai} <small>{satuan}</small></div><div class="d">{sub}</div></div>',
        unsafe_allow_html=True,
    )


def pilihan(label, opsi, key, format_func=str):
    """Tombol pilihan horizontal (satu pilihan selalu terpilih)."""
    hasil = st.segmented_control(
        label,
        opsi,
        default=opsi[0],
        key=key,
        format_func=format_func,
        label_visibility="collapsed",
    )
    return hasil if hasil is not None else opsi[0]


def rapikan(fig, tinggi=380, legenda=True):
    fig.update_layout(
        template="plotly_white",
        height=tinggi,
        margin=dict(l=10, r=10, t=90 if legenda else 56, b=10),
        title=dict(y=0.96, x=0, yanchor="top", font=dict(size=16)),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, title_text=""
        ),
        font=dict(size=13),
        hovermode="x unified",
        showlegend=legenda,
    )
    return fig


# ------------------------------------------------------------
# MEMUAT DATA DAN MODEL
# ------------------------------------------------------------
BERKAS = [
    "dataset_model_normalisasi.csv",
    "scaler_minmax.joblib",
    "konfigurasi.json",
    "ringkasan_dataset.csv",
    "hasil_evaluasi_test.csv",
    "hasil_evaluasi_kbdi_tinggi.csv",
    "hasil_tuning_xgboost_validation.csv",
    "prediksi_test.csv",
    "feature_importance_xgboost.csv",
    "xgboost_y_h1.json",
    "xgboost_y_h3.json",
    "xgboost_y_h7.json",
]

hilang = [b for b in BERKAS if not (DATA / b).exists()]
if hilang:
    st.title("Prediksi KBDI Kabupaten Kubu Raya")
    st.error("Berkas hasil training belum ada di folder `data/`.")
    st.write(
        "Salin semua berkas dari folder `hasil_training_kbdi_xgboost` (hasil notebook) ke folder `data/`. "
        "Berkas gambar (.png) tidak wajib. Berkas yang belum ditemukan:"
    )
    st.code("\n".join(hilang))
    st.stop()


@st.cache_data
def muat_data():
    norm = pd.read_csv(DATA / "dataset_model_normalisasi.csv", parse_dates=["date"])
    config = json.load(open(DATA / "konfigurasi.json", encoding="utf-8"))
    fitur = config["fitur"]
    # kembalikan fitur ke satuan asli (mm, derajat C) memakai parameter scaler
    scaler = joblib.load(DATA / "scaler_minmax.joblib")
    data_min, data_max = scaler.data_min_, scaler.data_max_
    asli = norm.copy()
    asli[fitur] = norm[fitur].to_numpy() * (data_max - data_min) + data_min
    return norm, asli, config, data_min, data_max


@st.cache_resource
def muat_model():
    hasil = {}
    for t in TARGETS:
        m = XGBRegressor()
        m.load_model(str(DATA / f"xgboost_{t}.json"))
        hasil[t] = m
    return hasil


norm, data, config, DATA_MIN, DATA_MAX = muat_data()
FITUR = config["fitur"]
model_xgb = muat_model()
evaluasi = pd.read_csv(DATA / "hasil_evaluasi_test.csv")
evaluasi_tinggi = pd.read_csv(DATA / "hasil_evaluasi_kbdi_tinggi.csv")
tuning = pd.read_csv(DATA / "hasil_tuning_xgboost_validation.csv")
prediksi = pd.read_csv(DATA / "prediksi_test.csv", parse_dates=["date"])
importance = pd.read_csv(DATA / "feature_importance_xgboost.csv", index_col=0)
JUMLAH = {s: int((data["split"] == s).sum()) for s in ["train", "val", "test"]}


def angka(n):
    return f"{int(n):,}".replace(",", ".")


def periode(s):
    d = data[data["split"] == s]["date"]
    return f"{d.min():%d %b %Y} - {d.max():%d %b %Y}"


def ambil(model, target, kolom):
    return evaluasi[(evaluasi["Model"] == model) & (evaluasi["Target"] == target)].iloc[
        0
    ][kolom]


# ------------------------------------------------------------
# SIDEBAR
# ------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🔥 KBDI Kubu Raya")
    st.caption("Prediksi multihorizon Keetch-Byram Drought Index dengan XGBoost.")
    st.markdown("**Kategori KBDI**")
    st.markdown(
        "".join(
            f'<span class="chip-kat" style="background:{w}">{n} · {r}</span>'
            for _, n, w, r in KATEGORI
        ),
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("**Ringkasan model**")
    st.caption(
        "• Strategi *direct*: 1 model per horizon\n\n• Fitur: 23 (7 hari KBDI, Tmax, hujan + musiman)\n\n"
        "• Pembanding: Persistence\n\n• Data: ERA5-Land 1991 - 2024"
    )

# ------------------------------------------------------------
# KEPALA HALAMAN
# ------------------------------------------------------------
st.markdown(
    """
<div class="hero">
<h1>🔥 Prediksi Multihorizon KBDI di Kabupaten Kubu Raya</h1>
<p>Dashboard hasil penelitian: memprediksi Keetch-Byram Drought Index (KBDI) harian untuk 1, 3, dan 7 hari ke depan
menggunakan XGBoost sebagai indikator kekeringan, dibandingkan dengan model Persistence.</p>
<span class="chip">Regresi deret waktu</span><span class="chip">XGBoost</span><span class="chip">H+1 · H+3 · H+7</span>
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📁 Dataset", "📊 EDA", "⚙️ Pelatihan", "🎯 Evaluasi", "🔮 Prediksi"]
)

# ============================================================
# TAB 1 - DATASET
# ============================================================
with tab1:
    bagian(
        "Ringkasan dataset",
        "Satu baris mewakili satu hari (t). Fitur berasal dari hari t sampai t-6.",
    )
    c = st.columns(4)
    stat(c[0], "Jumlah baris", angka(len(data)), "dataset model")
    stat(c[1], "Jumlah fitur", len(FITUR), "21 lag + 2 musiman", "biru")
    stat(c[2], "Target", "3", "y_h1, y_h3, y_h7", "biru")
    stat(
        c[3],
        "Periode",
        f"{data['date'].min().year} - {data['date'].max().year}",
        "ERA5-Land harian",
        "abu",
    )

    bagian(
        "Pembagian data",
        "Dibagi menurut urutan waktu (bukan acak). Antar bagian ada jarak minimal 7 hari.",
    )
    c = st.columns(3)
    for k, s, w in zip(c, ["train", "val", "test"], ["oranye", "biru", "abu"]):
        stat(k, NAMA_SPLIT[s], angka(JUMLAH[s]), periode(s), w, "baris")
    fig = go.Figure()
    for s in ["train", "val", "test"]:
        fig.add_trace(
            go.Bar(
                y=["Proporsi"],
                x=[JUMLAH[s]],
                orientation="h",
                name=NAMA_SPLIT[s],
                marker_color=WARNA_SPLIT[s],
                text=f"{JUMLAH[s] / len(data) * 100:.1f}%",
                textposition="inside",
            )
        )
    fig.update_layout(
        barmode="stack",
        hovermode="closest",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    st.plotly_chart(
        rapikan(fig, 150).update_layout(legend_traceorder="normal"), width="stretch"
    )

    bagian("Struktur kolom")
    struktur = pd.DataFrame(
        {
            "Kolom": [
                "date, split",
                "kbdi_lag0 ... kbdi_lag6",
                "tmax_c_lag0 ... tmax_c_lag6",
                "precip_mm_lag0 ... precip_mm_lag6",
                "doy_sin, doy_cos",
                "y_h1, y_h3, y_h7",
            ],
            "Jumlah": [2, 7, 7, 7, 2, 3],
            "Keterangan": [
                "Tanggal dan penanda bagian data (train, val, test)",
                "KBDI hari t sampai t-6 (mm)",
                "Suhu maksimum hari t sampai t-6 (°C)",
                "Curah hujan hari t sampai t-6 (mm)",
                "Fitur musiman dari hari dalam tahun",
                "Target: KBDI pada hari t+1, t+3, dan t+7 (mm)",
            ],
        }
    )
    st.dataframe(struktur, hide_index=True, width="stretch")

    bagian("Pratinjau data")
    c1, c2 = st.columns([3, 2])
    with c1:
        jenis = pilihan(
            "Jenis data",
            ["Data asli (mm, °C)", "Data ternormalisasi (0 - 1)"],
            "jenis_data",
        )
    with c2:
        bagian_data = st.selectbox(
            "Bagian data",
            ["Semua", "train", "val", "test"],
            label_visibility="collapsed",
        )
    sumber = data if jenis.startswith("Data asli") else norm
    if bagian_data != "Semua":
        sumber = sumber[sumber["split"] == bagian_data]
    pratinjau = sumber.head(200).copy()
    angka_kol = pratinjau.select_dtypes("number").columns
    pratinjau[angka_kol] = pratinjau[angka_kol].round(4)
    pratinjau["date"] = pratinjau["date"].dt.strftime("%Y-%m-%d")
    st.dataframe(pratinjau, hide_index=True, width="stretch", height=300)
    st.download_button(
        "⬇️ Unduh dataset ternormalisasi (CSV)",
        norm.to_csv(index=False).encode("utf-8"),
        file_name="dataset_model_normalisasi.csv",
        mime="text/csv",
    )

    bagian("Statistik deskriptif")
    desk = data[["kbdi_lag0", "tmax_c_lag0", "precip_mm_lag0"]].describe().T.round(2)
    desk.index = ["KBDI (mm)", "Tmax (°C)", "Hujan (mm)"]
    desk.columns = ["Jumlah", "Rata-rata", "Std", "Min", "25%", "Median", "75%", "Maks"]
    st.dataframe(desk, width="stretch")

    bagian(
        "Kualitas data (cleansing)",
        "Pemeriksaan dihitung langsung dari dataset yang dimuat.",
    )
    batas = pd.DataFrame(
        {
            "Variabel": ["KBDI", "Tmax (°C)", "Hujan (mm)"],
            "Kolom": ["kbdi_lag0", "tmax_c_lag0", "precip_mm_lag0"],
            "Batas bawah": [0, 20, 0],
            "Batas atas": [203, 40, 400],
        }
    )
    batas["Min"] = [data[k].min() for k in batas["Kolom"]]
    batas["Maks"] = [data[k].max() for k in batas["Kolom"]]
    batas["Di luar batas"] = [
        int(((data[k] < b) | (data[k] > a)).sum())
        for k, b, a in zip(batas["Kolom"], batas["Batas bawah"], batas["Batas atas"])
    ]
    c = st.columns(4)
    stat(c[0], "Nilai kosong", int(data.isnull().sum().sum()), "harus 0", "biru")
    stat(c[1], "Baris duplikat", int(data.duplicated().sum()), "harus 0", "biru")
    stat(
        c[2],
        "Tanggal duplikat",
        int(data["date"].duplicated().sum()),
        "harus 0",
        "biru",
    )
    stat(
        c[3],
        "Tanggal berurutan",
        "Ya" if data["date"].is_monotonic_increasing else "Tidak",
        "harus Ya",
        "biru",
    )
    st.write("")
    st.dataframe(batas.round(2), hide_index=True, width="stretch")

# ============================================================
# TAB 2 - EDA
# ============================================================
with tab2:
    tahun_min, tahun_maks = int(data["date"].dt.year.min()), int(
        data["date"].dt.year.max()
    )
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        bag = pilihan(
            "Tampilan",
            ["Deret waktu", "Pola musiman", "Distribusi", "Korelasi"],
            "eda_bag",
        )
    with c2:
        rentang = st.slider(
            "Rentang tahun",
            tahun_min,
            tahun_maks,
            (tahun_min, tahun_maks),
            label_visibility="collapsed",
        )
    d = data[
        (data["date"].dt.year >= rentang[0]) & (data["date"].dt.year <= rentang[1])
    ]

    if bag == "Deret waktu":
        bagian(
            "KBDI harian dan pembagian data",
            "Garis putus-putus menandai batas kategori KBDI.",
        )
        fig = go.Figure()
        for s in ["train", "val", "test"]:
            ds = d[d["split"] == s]
            fig.add_trace(
                go.Scattergl(
                    x=ds["date"],
                    y=ds["kbdi_lag0"],
                    mode="lines",
                    name=NAMA_SPLIT[s],
                    line=dict(width=1, color=WARNA_SPLIT[s]),
                )
            )
        for b, n, w, r in KATEGORI[:-1]:
            fig.add_hline(
                y=b,
                line_dash="dot",
                line_color="#CBD5E1",
                annotation_text=f"{b} mm",
                annotation_font_size=10,
                annotation_position="top right",
            )
        fig.update_layout(yaxis_title="KBDI (mm)")
        st.plotly_chart(rapikan(fig, 400), width="stretch")

        bagian("Suhu maksimum dan curah hujan")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig = px.line(d, x="date", y="tmax_c_lag0", title="Suhu maksimum harian")
            fig.update_traces(line=dict(width=1, color="#C92A2A"))
            fig.update_layout(yaxis_title="Tmax (°C)", xaxis_title=None)
            st.plotly_chart(rapikan(fig, 320, False), width="stretch")
        with c2:
            fig = px.line(d, x="date", y="precip_mm_lag0", title="Curah hujan harian")
            fig.update_traces(line=dict(width=1, color="#1C7ED6"))
            fig.update_layout(yaxis_title="Hujan (mm)", xaxis_title=None)
            st.plotly_chart(rapikan(fig, 320, False), width="stretch")

    elif bag == "Pola musiman":
        bagian("Pola KBDI per bulan dan per tahun")
        c1, c2 = st.columns(2, gap="large")
        pola = d.groupby(d["date"].dt.month)["kbdi_lag0"].agg(["mean", "max"])
        with c1:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=BULAN,
                    y=pola["mean"],
                    name="Rata-rata",
                    mode="lines+markers",
                    line=dict(color="#2B8A9E"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=BULAN,
                    y=pola["max"],
                    name="Maksimum",
                    mode="lines+markers",
                    line=dict(color="#E8590C"),
                )
            )
            fig.update_layout(title="Pola bulanan KBDI", yaxis_title="KBDI (mm)")
            st.plotly_chart(rapikan(fig, 360), width="stretch")
        with c2:
            maks = d.groupby(d["date"].dt.year)["kbdi_lag0"].max().reset_index()
            maks.columns = ["Tahun", "KBDI maksimum"]
            fig = px.bar(
                maks, x="Tahun", y="KBDI maksimum", title="KBDI maksimum per tahun"
            )
            fig.update_traces(marker_color="#E8590C")
            fig.update_layout(yaxis_title="KBDI (mm)", hovermode="closest")
            st.plotly_chart(rapikan(fig, 360, False), width="stretch")
        st.info(
            f"Rata-rata KBDI tertinggi terjadi pada bulan **{BULAN[pola['mean'].idxmax() - 1]}** "
            f"({pola['mean'].max():.1f} mm) pada rentang tahun yang dipilih."
        )

    elif bag == "Distribusi":
        bagian("Sebaran nilai KBDI, suhu maksimum, dan curah hujan")
        c = st.columns(3, gap="large")
        for k, (kol, judul, warna) in zip(
            c,
            [
                ("kbdi_lag0", "KBDI (mm)", "#E8590C"),
                ("tmax_c_lag0", "Tmax (°C)", "#C92A2A"),
                ("precip_mm_lag0", "Hujan harian (mm)", "#1C7ED6"),
            ],
        ):
            with k:
                fig = px.histogram(d, x=kol, nbins=40, title=judul)
                fig.update_traces(marker_color=warna)
                fig.update_layout(
                    xaxis_title=None, yaxis_title="Jumlah hari", hovermode="closest"
                )
                st.plotly_chart(rapikan(fig, 320, False), width="stretch")
        stat_ = st.columns(3)
        for k, (kol, judul) in zip(
            stat_,
            [
                ("kbdi_lag0", "KBDI"),
                ("tmax_c_lag0", "Tmax"),
                ("precip_mm_lag0", "Hujan"),
            ],
        ):
            stat(
                k,
                f"Rata-rata {judul}",
                f"{d[kol].mean():.1f}",
                f"median {d[kol].median():.1f}",
                "abu",
            )

    else:
        bagian(
            "Korelasi antarvariabel",
            "Menunjukkan hubungan KBDI hari ini, suhu, hujan, dan target prediksi.",
        )
        kolom_kor = [
            "kbdi_lag0",
            "tmax_c_lag0",
            "precip_mm_lag0",
            "y_h1",
            "y_h3",
            "y_h7",
        ]
        kor = d[kolom_kor].corr().round(2)
        fig = px.imshow(
            kor, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1
        )
        fig.update_layout(hovermode="closest", coloraxis_colorbar=dict(title=""))
        st.plotly_chart(rapikan(fig, 480, False), width="stretch")

# ============================================================
# TAB 3 - PELATIHAN
# ============================================================
with tab3:
    tetap = config["parameter_tetap"]
    bagian(
        "Strategi pelatihan",
        "Satu model XGBoost dilatih untuk setiap horizon (strategi direct).",
    )
    c = st.columns(4)
    stat(c[0], "Jumlah model", "3", "H+1, H+3, H+7")
    stat(c[1], "Fitur masukan", len(FITUR), "sudah dinormalisasi Min-Max", "biru")
    stat(
        c[2],
        "Kombinasi grid search",
        int(tuning.groupby("Target").size().iloc[0]),
        "per horizon",
        "biru",
    )
    stat(
        c[3],
        "Early stopping",
        tetap["early_stopping_rounds"],
        "putaran (data validasi)",
        "abu",
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        bagian("Parameter yang dicoba (grid search)")
        grid = pd.DataFrame(
            {
                "Parameter": ["max_depth", "learning_rate", "min_child_weight"],
                "Nilai yang dicoba": [
                    ", ".join(str(v) for v in sorted(tuning["max_depth"].unique())),
                    ", ".join(str(v) for v in sorted(tuning["learning_rate"].unique())),
                    ", ".join(
                        str(v) for v in sorted(tuning["min_child_weight"].unique())
                    ),
                ],
            }
        )
        st.dataframe(grid, hide_index=True, width="stretch")
    with c2:
        bagian("Parameter tetap")
        st.dataframe(
            pd.DataFrame(
                {
                    "Parameter": [
                        "subsample",
                        "colsample_bytree",
                        "n_estimators (maks)",
                        "random_state",
                    ],
                    "Nilai": [
                        str(tetap["subsample"]),
                        str(tetap["colsample_bytree"]),
                        str(tetap["n_estimators_maks"]),
                        str(tetap["random_state"]),
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )

    bagian("Konfigurasi terbaik", "Dipilih dari RMSE data validasi terkecil.")
    rows = []
    for t in TARGETS:
        k = config["konfigurasi_xgboost_terbaik"][t]
        rows.append(
            {
                "Horizon": HORIZON[t],
                "max_depth": int(k["max_depth"]),
                "learning_rate": k["learning_rate"],
                "min_child_weight": int(k["min_child_weight"]),
                "Jumlah pohon": int(k["jumlah_pohon"]),
                "RMSE validasi (mm)": round(k["RMSE_validasi"], 4),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    bagian("Hasil grid search", "Batang oranye adalah kombinasi terbaik.")
    h = pilihan("Horizon", TARGETS, "gs_h", lambda t: HORIZON[t])
    g = (
        tuning[tuning["Target"] == h]
        .sort_values("RMSE_validasi")
        .reset_index(drop=True)
    )
    g["label"] = (
        "depth "
        + g["max_depth"].astype(str)
        + " · lr "
        + g["learning_rate"].astype(str)
        + " · mcw "
        + g["min_child_weight"].astype(str)
    )
    fig = go.Figure(
        go.Bar(
            x=g["RMSE_validasi"],
            y=g["label"],
            orientation="h",
            marker_color=["#E8590C"] + ["#CBD5E1"] * (len(g) - 1),
            text=[f"{v:.3f}" for v in g["RMSE_validasi"]],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"RMSE validasi tiap kombinasi - {HORIZON[h]}",
        xaxis_title="RMSE validasi (mm)",
        hovermode="closest",
        yaxis=dict(autorange="reversed"),
        xaxis=dict(
            range=[g["RMSE_validasi"].min() * 0.9, g["RMSE_validasi"].max() * 1.08]
        ),
    )
    st.plotly_chart(rapikan(fig, 440, False), width="stretch")
    with st.expander("Lihat tabel lengkap"):
        st.dataframe(g.drop(columns="label").round(4), hide_index=True, width="stretch")

    gambar = sorted(DATA.glob("g09*.png"))
    if gambar:
        bagian("Kurva belajar", "Garis putus-putus menandai jumlah pohon terbaik.")
        st.image(str(gambar[0]), width="stretch")

    bagian(
        "Fitur terpenting",
        "Seberapa besar tiap fitur mengurangi galat model (importance tipe gain).",
    )
    c1, c2 = st.columns([2, 3])
    with c1:
        h2 = pilihan("Horizon fitur", TARGETS, "fi_h", lambda t: HORIZON[t])
    with c2:
        jumlah = st.slider(
            "Jumlah fitur teratas", 5, len(importance), 10, label_visibility="collapsed"
        )
    teratas = importance[h2].sort_values(ascending=False).head(jumlah)[::-1]
    fig = go.Figure(
        go.Bar(
            x=teratas.values * 100,
            y=teratas.index,
            orientation="h",
            marker_color="#E8590C",
            text=[f"{v * 100:.1f}%" for v in teratas.values],
            textposition="outside",
        )
    )
    fig.update_layout(
        title=f"{jumlah} fitur terpenting - {HORIZON[h2]}",
        xaxis_title="Importance (%)",
        hovermode="closest",
        xaxis=dict(range=[0, teratas.max() * 100 * 1.15]),
    )
    st.plotly_chart(rapikan(fig, max(320, 28 * jumlah + 100), False), width="stretch")

    kelompok = {
        "KBDI (7 hari)": [f for f in FITUR if f.startswith("kbdi_lag")],
        "Tmax (7 hari)": [f for f in FITUR if f.startswith("tmax_c_lag")],
        "Hujan (7 hari)": [f for f in FITUR if f.startswith("precip_mm_lag")],
        "Musiman (sin, cos)": [f for f in FITUR if f.startswith("doy_")],
    }
    kontribusi = (
        pd.DataFrame({n: importance.loc[k].sum() for n, k in kelompok.items()}).T * 100
    )
    kontribusi.columns = [HORIZON[c] for c in kontribusi.columns]
    long = kontribusi.reset_index().melt(
        id_vars="index", var_name="Horizon", value_name="Kontribusi (%)"
    )
    long.columns = ["Kelompok", "Horizon", "Kontribusi (%)"]
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        fig = px.bar(
            long,
            x="Horizon",
            y="Kontribusi (%)",
            color="Kelompok",
            barmode="stack",
            title="Kontribusi per kelompok fitur",
            color_discrete_sequence=["#E8590C", "#C92A2A", "#1C7ED6", "#2B8A9E"],
        )
        fig.update_layout(hovermode="closest")
        st.plotly_chart(rapikan(fig, 360), width="stretch")
    with c2:
        st.write("")
        st.write("")
        st.dataframe(kontribusi.round(2), width="stretch")

# ============================================================
# TAB 4 - EVALUASI
# ============================================================
with tab4:
    bagian(
        "Ukuran kinerja pada data uji",
        f"Data uji: {periode('test')}. Semakin kecil MAE dan RMSE serta semakin besar R², semakin baik.",
    )
    pilih = pilihan("Horizon prediksi", TARGETS, "ev_h", lambda t: HORIZON[t])

    c = st.columns(4)
    stat(
        c[0],
        "MAE (XGBoost)",
        f"{ambil('XGBoost', pilih, 'MAE'):.2f}",
        f"Persistence: {ambil('Persistence', pilih, 'MAE'):.2f}",
        "oranye",
        "mm",
    )
    stat(
        c[1],
        "RMSE (XGBoost)",
        f"{ambil('XGBoost', pilih, 'RMSE'):.2f}",
        f"Persistence: {ambil('Persistence', pilih, 'RMSE'):.2f}",
        "oranye",
        "mm",
    )
    stat(
        c[2],
        "R² (XGBoost)",
        f"{ambil('XGBoost', pilih, 'R2'):.3f}",
        f"Persistence: {ambil('Persistence', pilih, 'R2'):.3f}",
        "oranye",
    )
    stat(
        c[3],
        "Perbaikan RMSE",
        f"{ambil('XGBoost', pilih, 'Perbaikan_RMSE_%'):.1f}%",
        "dibanding Persistence",
        "biru",
    )

    bagian("Perbandingan semua model", "Tiga ukuran kinerja pada setiap horizon.")
    c = st.columns(3, gap="large")
    for k, (kol, judul) in zip(
        c, [("MAE", "MAE (mm)"), ("RMSE", "RMSE (mm)"), ("R2", "R²")]
    ):
        with k:
            fig = px.bar(
                evaluasi,
                x="Target",
                y=kol,
                color="Model",
                barmode="group",
                color_discrete_map=WARNA_MODEL,
                title=judul,
            )
            fig.update_xaxes(
                tickvals=TARGETS, ticktext=[HORIZON[t] for t in TARGETS], title=None
            )
            fig.update_layout(yaxis_title=None, hovermode="closest")
            st.plotly_chart(rapikan(fig, 340, legenda=(kol == "MAE")), width="stretch")
    tabel = evaluasi[evaluasi["Target"] == pilih][
        ["Model", "MAE", "RMSE", "R2", "Perbaikan_RMSE_%"]
    ].copy()
    tabel.columns = ["Model", "MAE (mm)", "RMSE (mm)", "R²", "Perbaikan RMSE (%)"]
    st.dataframe(tabel.round(4), hide_index=True, width="stretch")

    bagian("KBDI aktual dan prediksi", f"Horizon {HORIZON[pilih]} pada data uji.")
    model_tampil = st.multiselect(
        "Model yang ditampilkan", MODELS, default=["Persistence", "XGBoost"]
    )
    t_min, t_maks = prediksi["date"].min().date(), prediksi["date"].max().date()
    tgl = st.slider(
        "Rentang tanggal", t_min, t_maks, (t_min, t_maks), key="rentang_uji"
    )
    p = prediksi[
        (prediksi["date"].dt.date >= tgl[0]) & (prediksi["date"].dt.date <= tgl[1])
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=p["date"],
            y=p[f"aktual_{pilih}"],
            name="Aktual",
            line=dict(color="#111827", width=2),
        )
    )
    for m in model_tampil:
        fig.add_trace(
            go.Scatter(
                x=p["date"],
                y=p[f"{m}_{pilih}"],
                name=m,
                line=dict(
                    color=WARNA_MODEL[m],
                    width=1.5,
                    dash="dot" if m == "Persistence" else "solid",
                ),
            )
        )
    fig.update_layout(yaxis_title="KBDI (mm)")
    st.plotly_chart(rapikan(fig, 380), width="stretch")

    bagian("Ketepatan dan sebaran galat")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        fig = go.Figure()
        fig.add_trace(
            go.Scattergl(
                x=prediksi[f"aktual_{pilih}"],
                y=prediksi[f"XGBoost_{pilih}"],
                mode="markers",
                marker=dict(size=5, opacity=0.4, color="#E8590C"),
                name="XGBoost",
            )
        )
        lim = [
            0,
            max(prediksi[f"aktual_{pilih}"].max(), prediksi[f"XGBoost_{pilih}"].max()),
        ]
        fig.add_trace(
            go.Scatter(
                x=lim,
                y=lim,
                mode="lines",
                line=dict(color="#111827", dash="dash"),
                name="Prediksi sempurna",
            )
        )
        fig.update_layout(
            title="Aktual vs prediksi (XGBoost)",
            xaxis_title="Aktual (mm)",
            yaxis_title="Prediksi (mm)",
            hovermode="closest",
        )
        st.plotly_chart(rapikan(fig, 380), width="stretch")
    with c2:
        galat = pd.concat(
            [
                pd.DataFrame(
                    {
                        "Model": m,
                        "Galat": prediksi[f"{m}_{pilih}"] - prediksi[f"aktual_{pilih}"],
                    }
                )
                for m in ["Persistence", "XGBoost"]
            ]
        )
        fig = px.box(
            galat,
            x="Model",
            y="Galat",
            color="Model",
            color_discrete_map=WARNA_MODEL,
            title="Sebaran galat (prediksi - aktual)",
            points=False,
        )
        fig.update_layout(
            yaxis_title="Galat (mm)", xaxis_title=None, hovermode="closest"
        )
        st.plotly_chart(rapikan(fig, 380, False), width="stretch")

    bagian(
        "Galat per bulan",
        f"MAE {HORIZON[pilih]} dihitung untuk tiap bulan pada data uji.",
    )
    bulan = prediksi["date"].dt.month
    mae_bulan = pd.DataFrame(
        {
            m: (prediksi[f"{m}_{pilih}"] - prediksi[f"aktual_{pilih}"])
            .abs()
            .groupby(bulan)
            .mean()
            for m in ["Persistence", "XGBoost"]
        }
    )
    fig = go.Figure()
    for m in ["Persistence", "XGBoost"]:
        fig.add_trace(
            go.Bar(
                x=[BULAN[i - 1] for i in mae_bulan.index],
                y=mae_bulan[m],
                name=m,
                marker_color=WARNA_MODEL[m],
            )
        )
    fig.update_layout(barmode="group", yaxis_title="MAE (mm)", hovermode="x unified")
    st.plotly_chart(rapikan(fig, 340), width="stretch")

    bagian(
        "Saat KBDI awal tinggi",
        f"Hari uji dengan KBDI hari ini di atas persentil ke-90 data latih ({config['batas_kbdi_tinggi_persentil90_train']:.1f} mm).",
    )
    tinggi = evaluasi_tinggi[evaluasi_tinggi["Target"] == pilih][
        ["Model", "RMSE_KBDI_tinggi", "Perbaikan_%"]
    ].copy()
    tinggi.columns = ["Model", "RMSE (mm)", "Perbaikan (%)"]
    st.dataframe(tinggi.round(3), hide_index=True, width="stretch")

# ============================================================
# TAB 5 - PREDIKSI
# ============================================================
with tab5:
    bagian(
        "Coba prediksi KBDI",
        "Pilih cara memasukkan data, lalu lihat prediksi untuk 1, 3, dan 7 hari ke depan.",
    )
    cara = pilihan(
        "Sumber data",
        ["Pilih tanggal dari data uji", "Input manual 7 hari terakhir"],
        "cara_prediksi",
    )

    def prediksi_dari_tabel(tabel, tanggal):
        """tabel: 7 baris (hari t sampai t-6) berisi kolom KBDI, Tmax, Hujan."""
        baris = {}
        for k in range(7):
            baris[f"kbdi_lag{k}"] = tabel["KBDI (mm)"].iloc[k]
            baris[f"tmax_c_lag{k}"] = tabel["Tmax (°C)"].iloc[k]
            baris[f"precip_mm_lag{k}"] = tabel["Hujan (mm)"].iloc[k]
        doy = pd.Timestamp(tanggal).dayofyear
        baris["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
        baris["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        x = pd.DataFrame([baris])[FITUR]
        x_skala = (x - DATA_MIN) / (
            DATA_MAX - DATA_MIN
        )  # normalisasi Min-Max seperti saat training
        return {
            t: float(np.clip(model_xgb[t].predict(x_skala)[0], 0, 203)) for t in TARGETS
        }

    hasil, aktual, tanggal_acuan, tabel = None, None, None, None

    if cara == "Pilih tanggal dari data uji":
        uji = data[data["split"] == "test"].reset_index(drop=True)
        tanggal_acuan = st.date_input(
            "Tanggal t (hari ini)",
            value=uji["date"].iloc[len(uji) // 2].date(),
            min_value=uji["date"].min().date(),
            max_value=uji["date"].max().date(),
        )
        baris = uji[uji["date"].dt.date == tanggal_acuan]
        if baris.empty:
            st.warning(
                "Tanggal itu tidak ada di data uji (ada jeda 7 hari di akhir data). Pilih tanggal lain."
            )
        else:
            b = baris.iloc[0]
            tabel = pd.DataFrame(
                {
                    "KBDI (mm)": [b[f"kbdi_lag{k}"] for k in range(7)],
                    "Tmax (°C)": [b[f"tmax_c_lag{k}"] for k in range(7)],
                    "Hujan (mm)": [b[f"precip_mm_lag{k}"] for k in range(7)],
                }
            )
            hasil = prediksi_dari_tabel(tabel, tanggal_acuan)
            aktual = {t: float(b[t]) for t in TARGETS}
    else:
        st.markdown(
            '<p class="catatan">Isi KBDI, suhu maksimum, dan curah hujan untuk hari ini (t) sampai 6 hari sebelumnya. '
            "Nilai awal diambil dari hari terakhir pada data.</p>",
            unsafe_allow_html=True,
        )
        terakhir = data.iloc[-1]
        awal = pd.DataFrame(
            {
                "Hari": ["t (hari ini)"] + [f"t-{k}" for k in range(1, 7)],
                "KBDI (mm)": [
                    round(float(terakhir[f"kbdi_lag{k}"]), 1) for k in range(7)
                ],
                "Tmax (°C)": [
                    round(float(terakhir[f"tmax_c_lag{k}"]), 1) for k in range(7)
                ],
                "Hujan (mm)": [
                    round(float(terakhir[f"precip_mm_lag{k}"]), 1) for k in range(7)
                ],
            }
        )
        c1, c2 = st.columns([3, 1], gap="large")
        with c1:
            tabel_isi = st.data_editor(
                awal,
                hide_index=True,
                disabled=["Hari"],
                width="stretch",
                column_config={
                    "KBDI (mm)": st.column_config.NumberColumn(
                        min_value=0.0, max_value=203.0, format="%.1f"
                    ),
                    "Tmax (°C)": st.column_config.NumberColumn(
                        min_value=15.0, max_value=45.0, format="%.1f"
                    ),
                    "Hujan (mm)": st.column_config.NumberColumn(
                        min_value=0.0, max_value=400.0, format="%.1f"
                    ),
                },
            )
        with c2:
            tanggal_acuan = st.date_input("Tanggal t", value=terakhir["date"].date())
            st.markdown(
                '<p class="catatan">Tanggal dipakai untuk fitur musiman.</p>',
                unsafe_allow_html=True,
            )
            jalan = st.button("Prediksi", type="primary", width="stretch")
        if jalan:
            tabel = tabel_isi.reset_index(drop=True)
            hasil = prediksi_dari_tabel(tabel, tanggal_acuan)

    if hasil:
        bagian("Hasil prediksi")
        kbdi_hari_ini = float(tabel["KBDI (mm)"].iloc[0])
        kolom = st.columns(3, gap="large")
        for k, t in zip(kolom, TARGETS):
            nama, warna = kategori(hasil[t])
            tgl_target = pd.Timestamp(tanggal_acuan) + pd.Timedelta(days=int(t[-1]))
            selisih = hasil[t] - kbdi_hari_ini
            sisipan = (
                f"<br><span class='catatan'>Aktual: {aktual[t]:.1f} mm</span>"
                if aktual
                else ""
            )
            k.markdown(
                f"""<div class="kartu"><div class="judul">KBDI {HORIZON[t]} · {tgl_target:%d %b %Y}</div>
<div class="angka">{hasil[t]:.1f} <span style="font-size:1rem;color:#6B7280">mm</span></div>
<span class="badge" style="background:{warna}">{nama}</span>
<br><span class="catatan">{selisih:+.1f} mm dari hari ini</span>{sisipan}</div>""",
                unsafe_allow_html=True,
            )

        st.write("")
        tgl0 = pd.Timestamp(tanggal_acuan)
        riwayat = pd.DataFrame(
            {
                "tanggal": [tgl0 - pd.Timedelta(days=k) for k in range(6, -1, -1)],
                "kbdi": tabel["KBDI (mm)"].iloc[::-1].to_numpy(),
            }
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=riwayat["tanggal"],
                y=riwayat["kbdi"],
                name="7 hari terakhir",
                mode="lines+markers",
                line=dict(color="#111827"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[tgl0] + [tgl0 + pd.Timedelta(days=int(t[-1])) for t in TARGETS],
                y=[kbdi_hari_ini] + [hasil[t] for t in TARGETS],
                name="Prediksi XGBoost",
                mode="lines+markers",
                line=dict(color="#E8590C", dash="dot"),
            )
        )
        if aktual:
            fig.add_trace(
                go.Scatter(
                    x=[tgl0 + pd.Timedelta(days=int(t[-1])) for t in TARGETS],
                    y=[aktual[t] for t in TARGETS],
                    name="Aktual",
                    mode="markers",
                    marker=dict(size=10, color="#2B8A9E", symbol="diamond"),
                )
            )
        fig.update_layout(
            yaxis_range=[0, 203],
            yaxis_title="KBDI (mm)",
            title="KBDI 7 hari terakhir dan prediksi",
        )
        st.plotly_chart(rapikan(fig, 360), width="stretch")

        # ---------- kesimpulan hasil prediksi (bahasa sederhana) ----------
        bagian("Kesimpulan prediksi")
        nama_hari_ini, _ = kategori(kbdi_hari_ini)
        kat_h7, _ = kategori(hasil["y_h7"])
        d7 = hasil["y_h7"] - kbdi_hari_ini
        hujan = tabel["Hujan (mm)"].to_numpy(dtype=float)
        total_hujan = hujan.sum()
        hari_hujan = int((hujan >= 5.1).sum())  # hujan >= 5,1 mm dianggap hujan berarti
        tertinggi = max(hasil.values())
        kat_max, _ = kategori(tertinggi)

        if d7 > 2:
            gerak = "naik" if d7 >= 5 else "naik sedikit"
        elif d7 < -2:
            gerak = "turun" if d7 <= -5 else "turun sedikit"
        else:
            gerak = "hampir tidak berubah"
        # KBDI bisa naik dulu lalu turun (atau sebaliknya), jadi H+1 dan H+3 ikut dicek
        if max(hasil["y_h1"], hasil["y_h3"]) - max(kbdi_hari_ini, hasil["y_h7"]) > 2:
            gerak = f"naik dulu sampai {max(hasil['y_h1'], hasil['y_h3']):.1f} mm, lalu pada hari ke-7 {gerak} dibanding hari ini"
        elif min(kbdi_hari_ini, hasil["y_h7"]) - min(hasil["y_h1"], hasil["y_h3"]) > 2:
            gerak = f"turun dulu sampai {min(hasil['y_h1'], hasil['y_h3']):.1f} mm, lalu pada hari ke-7 {gerak} dibanding hari ini"
        kalimat = [
            f"Dalam 7 hari ke depan, KBDI di Kubu Raya diprediksi **{gerak}**, dari {kbdi_hari_ini:.1f} mm hari ini "
            f"menjadi {hasil['y_h7']:.1f} mm."
        ]
        if kat_h7 == nama_hari_ini:
            kalimat.append(f"Kategorinya tetap **{nama_hari_ini}**.")
        else:
            kalimat.append(
                f"Kategorinya berubah dari **{nama_hari_ini}** menjadi **{kat_h7}**."
            )

        arti = {
            "Rendah": "Tanah masih cukup basah, jadi risiko kebakaran lahan rendah.",
            "Sedang": "Tanah mulai kering, jadi mulai perlu waspada kalau beberapa hari tidak hujan.",
            "Tinggi": "Tanah sudah kering, jadi risiko kebakaran lahan meningkat dan perlu lebih waspada.",
            "Ekstrem": "Tanah sangat kering, jadi risiko kebakaran lahan sangat tinggi dan perlu kewaspadaan penuh.",
        }
        kalimat.append(arti[kat_max])

        # kondisi 7 hari terakhir dijelaskan terpisah dari arah prediksi
        d_lalu = kbdi_hari_ini - float(tabel["KBDI (mm)"].iloc[-1])
        tren_lalu = "naik" if d_lalu > 2 else "turun" if d_lalu < -2 else "relatif tetap"
        kalimat.append(
            f"Sebagai gambaran, dalam 7 hari terakhir KBDI {tren_lalu}, dengan total hujan {total_hujan:.1f} mm "
            f"dan {hari_hujan} hari hujan berarti."
        )

        rmse7 = float(ambil("XGBoost", "y_h7", "RMSE"))
        kalimat.append(
            f"Perlu diingat prediksi ini bukan nilai pasti. Untuk 7 hari ke depan, kesalahan rata-rata model pada data uji sekitar {rmse7:.1f} mm."
        )

        if aktual:
            beda = [abs(hasil[t] - aktual[t]) for t in TARGETS]
            if max(beda) < 10:
                penilaian = "prediksi cukup dekat dengan nilai aktual"
            elif max(beda) < 30:
                penilaian = "ada prediksi yang agak meleset dari nilai aktual"
            else:
                penilaian = "prediksi meleset jauh dari nilai aktual, sehingga kesimpulan di atas tidak sesuai dengan yang benar-benar terjadi"
            kalimat.append(
                f"Karena tanggal ini ada di data uji, hasilnya bisa dicek: {penilaian} (selisih paling besar {max(beda):.1f} mm)."
            )

        with st.container(border=True):
            st.markdown(
                re.sub(r"(?<=\d)\.(?=\d)", ",", " ".join(kalimat))
            )  # titik desimal -> koma

        st.markdown("**Arti kategori KBDI**")
        st.markdown(
            "".join(
                f'<span class="chip-kat" style="background:{w}">{n} · {r} mm</span>'
                for _, n, w, r in KATEGORI
            ),
            unsafe_allow_html=True,
        )
        st.markdown(
            '<p class="catatan">Prediksi adalah estimasi dari data reanalisis ERA5-Land, bukan pengukuran stasiun, '
            "dan tidak memakai prakiraan cuaca sehingga akurasi menurun pada horizon yang lebih jauh.</p>",
            unsafe_allow_html=True,
        )
