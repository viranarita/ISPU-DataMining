"""
Aplikasi Streamlit: Klasifikasi Kategori ISPU DKI Jakarta (Final Project Data Mining)

Cara menjalankan:
    pip install -r requirements.txt
    streamlit run app.py

Struktur folder:
    app.py
    requirements.txt
    hasil/              <- isi hasil_fp.zip (keluaran notebook, bagian 6)
        metrik.json, model_final.joblib, data_bersih.csv, dan file CSV hasil lainnya

Aplikasi hanya membaca isi folder hasil/, sehingga angka di aplikasi, laporan, dan
notebook selalu konsisten. Jika notebook dijalankan ulang, ganti isi folder hasil/.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# Konfigurasi & Tema Visual (GitHub Dark Palette)
# ---------------------------------------------------------------------------
JUDUL = "Klasifikasi Kategori ISPU DKI Jakarta"
SUBJUDUL = "Perbandingan algoritma klasifikasi pada data Stasiun Pemantau Kualitas Udara (SPKU)"
KELOMPOK = ""  # contoh: "Kelompok 5, Kelas B". Kosongkan bila tidak ingin ditampilkan.

HASIL = Path(__file__).resolve().parent / "hasil"

FITUR = ["pm_sepuluh", "pm_duakomalima", "sulfur_dioksida",
         "karbon_monoksida", "ozon", "nitrogen_dioksida"]
NAMA = {"pm_sepuluh": "PM10", "pm_duakomalima": "PM2.5", "sulfur_dioksida": "SO2",
        "karbon_monoksida": "CO", "ozon": "O3", "nitrogen_dioksida": "NO2"}
ALIAS_KOLOM = {**{k.upper(): k for k in FITUR}, **{v.upper(): k for k, v in NAMA.items()}}

KELAS = ["BAIK", "SEDANG", "TIDAK SEHAT"]

# Permukaan & Teks
BG_CANVAS = "#0D1117"
BG_SURFACE = "#161B22"
BG_ELEVATED = "#21262D"
TEXT_PRIMARY = "#E6EDF3"
TEXT_MUTED = "#8B949E"
BORDER_COLOR = "#30363D"

# Palet Semantik & Visualisasi Data
WARNA = {
    "BAIK": "#3FB950",               # Crisp Emerald Green
    "SEDANG": "#58A6FF",             # Luminous Sky Blue
    "TIDAK SEHAT": "#D29922",        # Balanced Amber Gold
    "SANGAT TIDAK SEHAT": "#F85149", # Coral Crimson Red
    "BERBAHAYA": "#BC8CFF",          # Soft Violet
}
PALET_GRAFIK = ["#58A6FF", "#3FB950", "#D29922", "#F85149", "#BC8CFF", "#39C5CF"]
WARNA_UTAMA = "#58A6FF"
WARNA_BIRU_BTN = "#1F6FEB"
WARNA_SEKUNDER = "#3FB950"
WARNA_AKSEN = "#BC8CFF"
WARNA_BAHAYA = "#F85149"

HIJAU = f"background-color: rgba(63, 185, 80, 0.22); color: {TEXT_PRIMARY}; font-weight: 600;"
MERAH = f"background-color: rgba(248, 81, 73, 0.22); color: {TEXT_PRIMARY};"

# Koordinat resmi 5 Stasiun Pemantau Kualitas Udara (SPKU) DKI Jakarta
KOORDINAT_STASIUN = {
    "DKI1": {"nama": "DKI1 (Bundaran HI)", "lat": -6.1947, "lon": 106.8230, "wilayah": "Jakarta Pusat"},
    "DKI2": {"nama": "DKI2 (Kelapa Gading)", "lat": -6.1536, "lon": 106.9108, "wilayah": "Jakarta Utara"},
    "DKI3": {"nama": "DKI3 (Jagakarsa)", "lat": -6.3569, "lon": 106.8037, "wilayah": "Jakarta Selatan"},
    "DKI4": {"nama": "DKI4 (Lubang Buaya)", "lat": -6.2889, "lon": 106.9092, "wilayah": "Jakarta Timur"},
    "DKI5": {"nama": "DKI5 (Kebon Jeruk)", "lat": -6.2074, "lon": 106.7531, "wilayah": "Jakarta Barat"},
}

BERKAS_WAJIB = [
    "metrik.json", "model_final.joblib", "data_bersih.csv", "tipe_atribut.csv", "outlier.csv",
    "ringkasan_preprocessing.csv", "seleksi_fitur.csv", "korelasi_pearson.csv",
    "korelasi_spearman.csv", "holdout_awal.csv", "overfit_holdout.csv", "cv_mean.csv",
    "overfit_cv.csv", "hold_out_vs_cv.csv", "tuning.csv", "strategi_imbalance.csv",
    "hasil_uji.csv", "permutation_importance.csv", "ablasi.csv", "per_stasiun.csv",
    "kriteria_keberhasilan.csv",
]


def terapkan_gaya() -> None:
    """Menerapkan CSS Dark Mode menyeluruh dengan radio button normal."""
    st.markdown(
        f"""
        <style>
        :root {{
            --primary-color: {WARNA_UTAMA};
            accent-color: {WARNA_UTAMA};
        }}

        /* Kanvas Utama & Header */
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {{
            background-color: {BG_CANVAS};
            color: {TEXT_PRIMARY};
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {BG_SURFACE};
            border-right: 1px solid {BORDER_COLOR};
        }}
        section[data-testid="stSidebar"] * {{
            color: {TEXT_PRIMARY};
        }}

        .block-container {{
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
        }}
        h1, h2, h3, h4, p, label, .stMarkdown {{
            color: {TEXT_PRIMARY};
        }}
        .stCaption, [data-testid="stCaptionContainer"] * {{
            color: {TEXT_MUTED} !important;
        }}
        hr {{
            border-color: {BORDER_COLOR} !important;
        }}

        /* Kartu Metrik (KPI) */
        div[data-testid="stMetric"] {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_COLOR};
            border-radius: 12px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.3);
        }}
        div[data-testid="stMetricLabel"] * {{
            font-weight: 600;
            color: {TEXT_MUTED} !important;
        }}
        div[data-testid="stMetricValue"] * {{
            color: {TEXT_PRIMARY} !important;
        }}

        /* Container Berbingkai (termasuk pembungkus Peta & Filter) */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_COLOR} !important;
            border-radius: 14px;
        }}

        /* Tabs — Hanya 1 garis indikator biru bersih, tanpa double border */
        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.45rem;
            border-bottom: 1px solid {BORDER_COLOR};
            background-color: transparent;
        }}
        .stTabs [data-baseweb="tab"] {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_COLOR};
            border-bottom: none !important;
            border-radius: 8px 8px 0 0;
            padding: 0.52rem 1.05rem;
            font-weight: 500;
            color: {TEXT_MUTED};
            transition: all 0.15s ease;
        }}
        .stTabs [data-baseweb="tab"]:hover {{
            color: {TEXT_PRIMARY};
            background-color: {BG_ELEVATED};
        }}
        .stTabs [aria-selected="true"] {{
            color: {WARNA_UTAMA} !important;
            background-color: {BG_CANVAS} !important;
            font-weight: 600 !important;
            border-bottom: none !important;
        }}
        /* Garis indikator aktif bawaan BaseWeb diubah jadi Biru */
        .stTabs [data-baseweb="tab-highlight"] {{
            background-color: {WARNA_UTAMA} !important;
            height: 3px !important;
        }}
        .stTabs [data-baseweb="tab-border"] {{
            background-color: {BORDER_COLOR} !important;
        }}

        /* Slider — Ubah aksen oranye/merah jadi Biru */
        div[data-testid="stSlider"] [role="slider"] {{
            background-color: {WARNA_UTAMA} !important;
            border-color: {WARNA_UTAMA} !important;
        }}
        div[data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {{
            background-color: {WARNA_UTAMA} !important;
        }}
        div[data-testid="stSlider"] [data-testid="stThumbValue"] {{
            color: {WARNA_UTAMA} !important;
            background-color: transparent !important;
        }}

        /* Selectbox / Dropdown & Popover Menu */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-testid="stNumberInput"] > div {{
            background-color: {BG_CANVAS} !important;
            border: 1px solid {BORDER_COLOR} !important;
            color: {TEXT_PRIMARY} !important;
            border-radius: 8px !important;
        }}
        div[data-baseweb="select"] > div:focus-within,
        div[data-baseweb="input"] > div:focus-within {{
            border-color: {WARNA_UTAMA} !important;
            box-shadow: 0 0 0 1px {WARNA_UTAMA} !important;
        }}
        div[data-baseweb="select"] svg,
        div[data-testid="stNumberInput"] button {{
            color: {TEXT_MUTED} !important;
            background-color: {BG_SURFACE} !important;
        }}
        div[data-baseweb="popover"],
        ul[data-baseweb="menu"] {{
            background-color: {BG_SURFACE} !important;
            border: 1px solid {BORDER_COLOR} !important;
        }}
        ul[data-baseweb="menu"] li {{
            color: {TEXT_PRIMARY} !important;
            background-color: {BG_SURFACE} !important;
        }}
        ul[data-baseweb="menu"] li:hover,
        ul[data-baseweb="menu"] li[aria-selected="true"] {{
            background-color: {BG_ELEVATED} !important;
            color: {WARNA_UTAMA} !important;
        }}

        /* Tombol Primary & Secondary (Biru, bukan merah/oranye) */
        button[kind="primary"],
        div[data-testid="stFormSubmitButton"] button {{
            background-color: {WARNA_BIRU_BTN} !important;
            border: 1px solid {WARNA_UTAMA} !important;
            color: #FFFFFF !important;
            font-weight: 600 !important;
            border-radius: 8px !important;
        }}
        button[kind="primary"]:hover {{
            background-color: {WARNA_UTAMA} !important;
            color: {BG_CANVAS} !important;
        }}
        button[kind="secondary"],
        div[data-testid="stDownloadButton"] button {{
            background-color: {BG_ELEVATED} !important;
            border: 1px solid {BORDER_COLOR} !important;
            color: {TEXT_PRIMARY} !important;
            border-radius: 8px !important;
        }}
        button[kind="secondary"]:hover,
        div[data-testid="stDownloadButton"] button:hover {{
            border-color: {WARNA_UTAMA} !important;
            color: {WARNA_UTAMA} !important;
        }}

        /* File Uploader & Expander */
        section[data-testid="stFileUploaderDropzone"] {{
            background-color: {BG_SURFACE} !important;
            border: 1px dashed {BORDER_COLOR} !important;
            border-radius: 10px !important;
        }}
        details[data-testid="stExpander"] {{
            background-color: {BG_SURFACE} !important;
            border: 1px solid {BORDER_COLOR} !important;
            border-radius: 10px !important;
        }}
        details[data-testid="stExpander"] summary {{
            color: {TEXT_PRIMARY} !important;
        }}

        /* Alert / Info Box */
        div[data-testid="stAlert"] {{
            background-color: {BG_SURFACE} !important;
            border: 1px solid {BORDER_COLOR} !important;
            border-left: 4px solid {WARNA_UTAMA} !important;
            color: {TEXT_PRIMARY} !important;
            border-radius: 10px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def ekstrak_kode_stasiun(nama_stasiun: str) -> str:
    """Mencocokkan label stasiun di dataset ke kode DKI1..DKI5."""
    teks = str(nama_stasiun).upper()
    for kode in KOORDINAT_STASIUN:
        if kode in teks:
            return kode
    pemetaan_nama = {
        "BUNDARAN": "DKI1",
        "KELAPA GADING": "DKI2",
        "JAGAKARSA": "DKI3",
        "LUBANG BUAYA": "DKI4",
        "KEBON JERUK": "DKI5",
    }
    for kata, kode in pemetaan_nama.items():
        if kata in teks:
            return kode
    return ""


# ---------------------------------------------------------------------------
# Pemuatan data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def baca_csv(nama: str, index_col=None) -> pd.DataFrame:
    return pd.read_csv(HASIL / nama, index_col=index_col)


@st.cache_data(show_spinner=False)
def baca_metrik() -> dict:
    with open(HASIL / "metrik.json", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def baca_data() -> pd.DataFrame:
    d = pd.read_csv(HASIL / "data_bersih.csv")
    d["tanggal_lengkap"] = pd.to_datetime(d["tanggal_lengkap"])
    d["bulan_label"] = d["tanggal_lengkap"].dt.to_period("M").astype(str)
    return d


@st.cache_resource(show_spinner=False)
def baca_model():
    """Memuat model final. Mengembalikan (model, pesan_error)."""
    try:
        return joblib.load(HASIL / "model_final.joblib"), None
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------
# Fungsi bantu tampilan
# ---------------------------------------------------------------------------
def _lebar(fungsi) -> dict:
    if "width" in inspect.signature(fungsi).parameters:
        return {"width": "stretch"}
    return {"use_container_width": True}


LEBAR_PLOT = _lebar(st.plotly_chart)
LEBAR_TABEL = _lebar(st.dataframe)


def gaya_plot(fig):
    """Menyeragamkan tipografi dan warna plot sesuai token Dark Mode."""
    fig.update_layout(
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", size=12, color=TEXT_PRIMARY),
        title_font=dict(size=15, color=TEXT_PRIMARY),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=BG_SURFACE,
        legend=dict(font=dict(color=TEXT_PRIMARY)),
    )
    fig.update_xaxes(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR, tickfont=dict(color=TEXT_MUTED))
    fig.update_yaxes(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR, tickfont=dict(color=TEXT_MUTED))
    return fig


def tampil_plot(fig) -> None:
    st.plotly_chart(gaya_plot(fig), **LEBAR_PLOT)


def tampil_tabel(df, **kw) -> None:
    st.dataframe(df, **LEBAR_TABEL, **kw)


def tabel(df: pd.DataFrame, desimal: int = 4, maks=None, kolom_int=None, sorot_baris=None) -> None:
    """Tampilkan DataFrame dengan format angka seragam dan sorotan nilai tertinggi."""
    kolom_int = [c for c in (kolom_int or []) if c in df.columns]
    fmt = {c: f"{{:.{desimal}f}}" for c in df.select_dtypes("number").columns}
    fmt.update({c: "{:.0f}" for c in kolom_int})
    sty = df.style.format(fmt)
    maks = [c for c in (maks or []) if c in df.columns]
    if maks:
        sty = sty.highlight_max(subset=maks, axis=0, props=HIJAU)
    if sorot_baris is not None and sorot_baris in df.index:
        sty = sty.apply(lambda r: [HIJAU if r.name == sorot_baris else ""] * len(r), axis=1)
    tampil_tabel(sty, hide_index=isinstance(df.index, pd.RangeIndex))


def gambar_cm(cm, kelas, normalisasi=False, judul=""):
    cm = np.array(cm, dtype=float)
    if normalisasi:
        jumlah = cm.sum(axis=1, keepdims=True)
        z = np.divide(cm, jumlah, out=np.zeros_like(cm), where=jumlah > 0)
        teks = ".2f"
    else:
        z, teks = cm, ".0f"
    fig = px.imshow(z, x=kelas, y=kelas, text_auto=teks, color_continuous_scale="Tealgrn",
                    labels=dict(x="Prediksi", y="Aktual", color="Nilai"), aspect="auto")
    fig.update_layout(title=judul, coloraxis_showscale=False, margin=dict(t=50, b=10, l=10, r=10),
                      height=360)
    fig.update_xaxes(side="bottom")
    return fig


def bar_metrik(df: pd.DataFrame, kolom: list[str], judul: str, horizontal=False):
    d = (df[kolom].rename_axis("Model").reset_index()
         .melt(id_vars="Model", var_name="Metrik", value_name="Nilai"))
    urutan = list(df.index)
    if horizontal:
        fig = px.bar(d, y="Model", x="Nilai", color="Metrik", barmode="group", text_auto=".3f",
                     category_orders={"Model": urutan}, orientation="h",
                     color_discrete_sequence=PALET_GRAFIK)
        fig.update_yaxes(autorange="reversed", title="")
        fig.update_xaxes(range=[0, 1.08])
    else:
        fig = px.bar(d, x="Model", y="Nilai", color="Metrik", barmode="group", text_auto=".3f",
                     category_orders={"Model": urutan},
                     color_discrete_sequence=PALET_GRAFIK)
        fig.update_yaxes(range=[0, 1.08])
        fig.update_xaxes(title="")
    fig.update_layout(title=judul, height=420, legend_title_text="", margin=dict(t=60, b=10))
    return fig


def aturan_ispu(v: float) -> str:
    if v <= 50:
        return "BAIK"
    if v <= 100:
        return "SEDANG"
    if v <= 200:
        return "TIDAK SEHAT"
    if v <= 300:
        return "SANGAT TIDAK SEHAT"
    return "BERBAHAYA"


def kunci_final(metrik: dict) -> str:
    return next(k for k in metrik["uji"] if "[MODEL FINAL]" in k)


def laporan_ke_df(laporan: dict) -> tuple[pd.DataFrame, float | None]:
    baris = {k: v for k, v in laporan.items() if isinstance(v, dict)}
    akurasi = laporan.get("accuracy")
    df = pd.DataFrame(baris).T.rename(columns={"precision": "Precision", "recall": "Recall",
                                               "f1-score": "F1-score", "support": "Support"})
    return df, (float(akurasi) if isinstance(akurasi, (int, float)) else None)


def ringkas_kesalahan(cm, kelas: list[str]) -> str:
    cm = np.array(cm)
    total, salah = int(cm.sum()), int(cm.sum() - np.trace(cm))
    jauh = int(cm[0, -1] + cm[-1, 0])
    return (f"Dari {total} data uji terdapat {salah} salah prediksi ({salah / total:.1%}). "
            f"Sebanyak {salah - jauh} terjadi antar kelas yang bersebelahan dan {jauh} terjadi antara "
            f"{kelas[0].title()} dan {kelas[-1].title()}.")


# ---------------------------------------------------------------------------
# Peta Geospasial Stasiun SPKU DKI Jakarta (Ditampilkan Setelah Modeling)
# ---------------------------------------------------------------------------
def bagian_peta_spku() -> None:
    """Menampilkan peta interaktif 5 stasiun SPKU DKI Jakarta berdasarkan tanggal/rentang."""
    data = baca_data()
    model, _ = baca_model()

    st.subheader("Sebaran Geospasial & Evaluasi per Stasiun SPKU")
    st.caption("Pantau nilai sub-indeks polutan serta perbandingan kategori aktual vs prediksi model final di tiap titik stasiun.")

    with st.container(border=True):
        f1, f2 = st.columns([1, 2])
        opsi_stasiun = ["Semua Stasiun", *sorted(data["stasiun"].unique())]
        stasiun_terpilih = f1.selectbox(
            "Filter Stasiun (Dropdown)",
            options=opsi_stasiun,
            index=0,
            key="eval_peta_stasiun",
        )
        tmin = data["tanggal_lengkap"].min().date()
        tmax = data["tanggal_lengkap"].max().date()
        rentang_tanggal = f2.slider(
            "Filter Rentang Waktu (Slider)",
            min_value=tmin,
            max_value=tmax,
            value=(tmin, tmax),
            format="DD MMM YYYY",
            key="eval_peta_rentang",
        )

        daftar_tanggal = sorted(data["tanggal_lengkap"].dt.date.unique())
        t_awal, t_akhir = rentang_tanggal
        tanggal_dalam_rentang = [t for t in daftar_tanggal if t_awal <= t <= t_akhir]
        if not tanggal_dalam_rentang:
            tanggal_dalam_rentang = daftar_tanggal

        c_mode, c_tgl, c_pol = st.columns([1.1, 1.6, 1.1])
        mode_peta = c_mode.selectbox(
            "Mode Tampilan Peta",
            ["Tanggal spesifik (harian)", "Rata-rata rentang waktu"],
            key="eval_peta_mode",
        )

        if mode_peta == "Tanggal spesifik (harian)":
            if len(tanggal_dalam_rentang) > 1:
                tgl_pilih = c_tgl.select_slider(
                    "Pilih Tanggal Pengamatan",
                    options=tanggal_dalam_rentang,
                    value=tanggal_dalam_rentang[-1],
                    format_func=lambda d: d.strftime("%d %b %Y"),
                    key="eval_peta_slider_tgl",
                )
            else:
                tgl_pilih = tanggal_dalam_rentang[0]
                c_tgl.info(f"Tanggal aktif: **{tgl_pilih.strftime('%d %b %Y')}**")
            sub = data[data["tanggal_lengkap"].dt.date == tgl_pilih].copy()
            ket_waktu = f"Tanggal {tgl_pilih.strftime('%d %B %Y')}"
        else:
            c_tgl.markdown(
                f"**Periode agregasi:** `{t_awal.strftime('%d %b %Y')}` s.d. `{t_akhir.strftime('%d %b %Y')}`"
            )
            c_tgl.caption("Geser slider rentang waktu di atas untuk memperbarui periode.")
            sub = data[data["tanggal_lengkap"].dt.date.between(t_awal, t_akhir)].copy()
            ket_waktu = f"Rata-rata {t_awal.strftime('%d %b %Y')} – {t_akhir.strftime('%d %b %Y')}"

        polutan_peta = c_pol.selectbox(
            "Metrik Angka di Peta",
            ["Nilai Maksimum (ISPU)", *list(NAMA.values())],
            key="eval_peta_polutan",
        )

    baris_peta = []
    peta_rev_nama = {v: k for k, v in NAMA.items()}
    daftar_stasiun_data = sorted(data["stasiun"].unique())

    for st_nama in daftar_stasiun_data:
        if stasiun_terpilih != "Semua Stasiun" and st_nama != stasiun_terpilih:
            continue
        kode = ekstrak_kode_stasiun(st_nama)
        if kode not in KOORDINAT_STASIUN:
            continue
        info_geo = KOORDINAT_STASIUN[kode]
        df_st = sub[sub["stasiun"] == st_nama]

        if df_st.empty:
            nilai_tampil = np.nan
            kategori_aktual = "TIDAK ADA DATA"
            kategori_pred = "-"
            detail_polutan = "Tidak ada pengamatan pada tanggal/filter ini"
        else:
            rata_fitur = df_st[FITUR].mean()
            nilai_maks_ispu = float(rata_fitur.max()) if not rata_fitur.isna().all() else np.nan
            if polutan_peta == "Nilai Maksimum (ISPU)":
                nilai_tampil = nilai_maks_ispu
            else:
                kol_f = peta_rev_nama[polutan_peta]
                nilai_tampil = float(rata_fitur[kol_f])

            if mode_peta == "Tanggal spesifik (harian)" and "kategori" in df_st.columns:
                kategori_aktual = str(df_st["kategori"].iloc[0])
            else:
                kategori_aktual = (
                    aturan_ispu(nilai_maks_ispu) if not np.isnan(nilai_maks_ispu) else "TIDAK ADA DATA"
                )

            if model is not None and not rata_fitur.isna().all():
                X_st = pd.DataFrame([rata_fitur.values], columns=FITUR)
                kategori_pred = KELAS[int(model.predict(X_st)[0])]
            else:
                kategori_pred = "-"

            detail_polutan = " | ".join(
                f"{NAMA[f]}: {rata_fitur[f]:.0f}" if pd.notna(rata_fitur[f]) else f"{NAMA[f]}: -"
                for f in FITUR
            )

        label_angka = f"{nilai_tampil:.0f}" if pd.notna(nilai_tampil) else "-"
        baris_peta.append({
            "Stasiun": st_nama,
            "Wilayah": info_geo["wilayah"],
            "lat": info_geo["lat"],
            "lon": info_geo["lon"],
            "Nilai": nilai_tampil if pd.notna(nilai_tampil) else 0.0,
            "Angka": label_angka,
            "Label Peta": f"{kode} ({label_angka})",
            "Kategori": kategori_aktual,
            "Prediksi Model": kategori_pred,
            "Rincian Sub-Indeks": detail_polutan,
            "Ukuran": max(float(nilai_tampil), 30.0) if pd.notna(nilai_tampil) else 24.0,
        })

    df_peta = pd.DataFrame(baris_peta)
    if df_peta.empty:
        st.warning("Koordinat stasiun tidak ditemukan untuk filter yang dipilih.")
        return

    warna_peta = {**WARNA, "TIDAK ADA DATA": TEXT_MUTED}
    map_theme = "carto-darkmatter"

    fungsi_map = getattr(px, "scatter_map", None) or px.scatter_mapbox
    kw_style = {"map_style": map_theme} if hasattr(px, "scatter_map") else {"mapbox_style": map_theme}

    fig_map = fungsi_map(
        df_peta,
        lat="lat",
        lon="lon",
        color="Kategori",
        size="Ukuran",
        size_max=34,
        text="Label Peta",
        color_discrete_map=warna_peta,
        category_orders={"Kategori": [*KELAS, "SANGAT TIDAK SEHAT", "BERBAHAYA", "TIDAK ADA DATA"]},
        hover_name="Stasiun",
        hover_data={
            "Wilayah": True,
            "Kategori": True,
            "Prediksi Model": True,
            "Angka": True,
            "Rincian Sub-Indeks": True,
            "lat": False,
            "lon": False,
            "Ukuran": False,
            "Label Peta": False,
        },
        zoom=10.2,
        center={"lat": -6.245, "lon": 106.845},
        title=f"Sebaran {polutan_peta} — {ket_waktu}",
        **kw_style,
    )
    fig_map.update_traces(
        textposition="top center",
        textfont=dict(size=12, color=TEXT_PRIMARY),
    )
    fig_map.update_layout(
        height=470,
        margin=dict(t=55, b=36, l=12, r=12),
        legend_title_text="Kategori ISPU",
    )

    with st.container(border=True):
        tampil_plot(fig_map)

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    cols_st = st.columns(len(df_peta))
    for col_box, (_, r) in zip(cols_st, df_peta.iterrows()):
        col_box.metric(
            label=f"{r['Stasiun']} · {r['Wilayah']}",
            value=f"{r['Angka']}",
            delta=r["Kategori"],
            delta_color="off",
        )


# ---------------------------------------------------------------------------
# Halaman 1: Ringkasan
# ---------------------------------------------------------------------------
def halaman_ringkasan():
    metrik, data = baca_metrik(), baca_data()
    final = kunci_final(metrik)
    m = metrik["uji"][final]
    recall_ts = m["laporan"]["TIDAK SEHAT"]["recall"]

    st.title(JUDUL)
    st.caption(SUBJUDUL + (f" | {KELOMPOK}" if KELOMPOK else ""))

    st.markdown(
        "Proyek ini membangun dan membandingkan model klasifikasi yang memetakan nilai sub-indeks enam "
        "polutan (PM10, PM2.5, SO2, CO, O3, NO2) ke kategori **Indeks Standar Pencemar Udara (ISPU)**. "
        "Kerangka kerja yang dipakai adalah **CRISP-DM** sampai tahap Evaluation. Gunakan menu di "
        "sebelah kiri untuk menelusuri setiap tahap, atau buka halaman **Prediksi** untuk mencoba model."
    )

    # Baris 1: [ Model final ] [ Periode ]
    r1_c1, r1_c2 = st.columns(2)
    r1_c1.metric("Model final", metrik["model_final"])
    r1_c2.metric("Periode", f"{data['tanggal_lengkap'].min():%b %Y} - {data['tanggal_lengkap'].max():%b %Y}")

    # Baris 2: [ Dataset latih ] [ Dataset uji ]
    r2_c1, r2_c2 = st.columns(2)
    r2_c1.metric("Dataset latih", f"{metrik['ukuran_latih']:,} baris".replace(",", "."))
    r2_c2.metric("Dataset uji", f"{metrik['ukuran_uji']:,} baris".replace(",", "."))

    # Baris 3: [ F1 macro (data uji) ] [ Akurasi (data uji) ] [ Recall Tidak Sehat ] [ Data bersih ]
    r3_c1, r3_c2, r3_c3, r3_c4 = st.columns(4)
    r3_c1.metric("F1 macro (data uji)", f"{m['metrik']['F1-Score (macro)']:.4f}")
    r3_c2.metric("Akurasi (data uji)", f"{m['metrik']['Accuracy']:.4f}")
    r3_c3.metric("Recall Tidak Sehat", f"{recall_ts:.4f}")
    r3_c4.metric("Data bersih", f"{len(data):,} baris".replace(",", "."))

    st.subheader("Kriteria keberhasilan")
    kr = baca_csv("kriteria_keberhasilan.csv")
    kr["Terpenuhi"] = kr["Terpenuhi"].map({True: "✅ Terpenuhi", False: "❌ Belum terpenuhi"})
    tampil_tabel(kr, hide_index=True)

    kiri, kanan = st.columns([1, 1])
    with kiri:
        st.subheader("Kategori ISPU")
        tampil_tabel(pd.DataFrame({
            "Rentang ISPU": ["1 sampai 50", "51 sampai 100", "101 sampai 200", "201 sampai 300", "301 ke atas"],
            "Kategori": ["Baik", "Sedang", "Tidak Sehat", "Sangat Tidak Sehat", "Berbahaya"],
            "Dipelajari model": ["Ya", "Ya", "Ya", "Tidak", "Tidak"]}), hide_index=True)
        st.caption("Rujukan ketentuan: Permen LHK No. 14 Tahun 2020. Nilai ISPU ditentukan oleh sub-indeks "
                   "polutan yang tertinggi.")
    with kanan:
        st.subheader("Hal yang perlu dibaca bersama hasil")
        st.info(
            "**Label dibentuk dari aturan ambang batas.** Kategori diturunkan dari nilai `max` "
            "(sub-indeks tertinggi), sehingga `max` dan `parameter_pencemar_kritis` tidak dipakai sebagai "
            "fitur (data leakage). Akurasi tinggi berarti model menemukan kembali aturan ISPU, bukan "
            "temuan yang mengejutkan.\n\n"
            "**Hanya tiga kelas.** Kelas Sangat Tidak Sehat hanya 1 baris sehingga dikeluarkan, dan "
            "Berbahaya tidak ada contohnya."
        )


# ---------------------------------------------------------------------------
# Halaman 2: Eksplorasi data (Data Understanding)
# ---------------------------------------------------------------------------
def halaman_eksplorasi():
    st.title("Eksplorasi Data")
    st.caption("Data Understanding. Grafik di halaman ini dihitung dari data bersih (`data_bersih.csv`).")
    data = baca_data()

    with st.container(border=True):
        c1, c2 = st.columns([1, 2])
        opsi_stasiun = ["Semua Stasiun", *sorted(data["stasiun"].unique())]
        stasiun_pilih = c1.selectbox(
            "Filter Stasiun SPKU",
            options=opsi_stasiun,
            index=0,
            key="filter_stasiun_dropdown",
        )
        tmin = data["tanggal_lengkap"].min().date()
        tmax = data["tanggal_lengkap"].max().date()
        rentang = c2.slider(
            "Filter Rentang Waktu Pengamatan",
            min_value=tmin,
            max_value=tmax,
            value=(tmin, tmax),
            format="DD MMM YYYY",
            key="filter_rentang_slider",
        )
        st.caption("Filter memengaruhi grafik yang dihitung dari data. Tabel dari file hasil "
                   "(tipe atribut, outlier) selalu memakai seluruh data.")

    if stasiun_pilih == "Semua Stasiun":
        df = data[data["tanggal_lengkap"].between(pd.Timestamp(rentang[0]), pd.Timestamp(rentang[1]))]
    else:
        df = data[(data["stasiun"] == stasiun_pilih)
                  & data["tanggal_lengkap"].between(pd.Timestamp(rentang[0]), pd.Timestamp(rentang[1]))]

    if df.empty:
        st.warning("Tidak ada data pada filter yang dipilih.")
        return
    st.caption(f"Menampilkan **{len(df):,}** baris data sesuai filter.".replace(",", "."))

    t1, t2, t3, t4, t5 = st.tabs([
        "Atribut dan statistik", "Distribusi",
        "Hubungan antar atribut", "Tren waktu", "Outlier"
    ])

    with t1:
        st.subheader("Tipe atribut")
        tampil_tabel(baca_csv("tipe_atribut.csv"), hide_index=True)

        st.subheader("Statistik deskriptif polutan")
        desk = df[FITUR].describe().T.rename(index=NAMA)
        desk.insert(8, "skewness", df[FITUR].skew().rename(index=NAMA))
        desk.insert(9, "missing", df[FITUR].isna().sum().rename(index=NAMA))
        desk.insert(10, "missing (%)", df[FITUR].isna().mean().mul(100).rename(index=NAMA))
        tabel(desk, desimal=2, kolom_int=["count", "missing"])

        st.subheader("Statistik atribut kategorikal")
        c1, c2 = st.columns(2)
        for kolom, box in (("kategori", c1), ("stasiun", c2)):
            vc = df[kolom].value_counts()
            box.dataframe(pd.DataFrame({"jumlah": vc, "persen": (vc / vc.sum() * 100).round(2)}))

        with st.expander("Lihat data bersih"):
            tampil_tabel(df.drop(columns=["bulan_label"]).head(500), hide_index=True)
            st.download_button("Unduh data (sesuai filter)", df.drop(columns=["bulan_label"])
                               .to_csv(index=False).encode("utf-8"), "data_ispu_filter.csv", "text/csv")

    with t2:
        c1, c2 = st.columns(2)
        jml = df["kategori"].value_counts().reindex(KELAS).fillna(0).reset_index()
        jml.columns = ["Kategori", "Jumlah"]
        fig = px.bar(jml, x="Kategori", y="Jumlah", color="Kategori", color_discrete_map=WARNA,
                     text_auto=True, title="Distribusi kategori ISPU")
        fig.update_layout(showlegend=False, height=380)
        with c1:
            tampil_plot(fig)
        pj = df["stasiun"].value_counts().reset_index()
        pj.columns = ["Stasiun", "Jumlah"]
        fig = px.bar(pj, x="Stasiun", y="Jumlah", text_auto=True, title="Jumlah data per stasiun",
                     color_discrete_sequence=[WARNA_SEKUNDER])
        fig.update_layout(height=380)
        with c2:
            tampil_plot(fig)

        long = df[FITUR].rename(columns=NAMA).melt(var_name="Polutan", value_name="Nilai").dropna()
        fig = px.histogram(long, x="Nilai", facet_col="Polutan", facet_col_wrap=3, nbins=40,
                           category_orders={"Polutan": list(NAMA.values())},
                           color_discrete_sequence=[WARNA_UTAMA], title="Distribusi nilai sub-indeks per polutan")
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.update_xaxes(matches=None, title="")
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_layout(height=520)
        tampil_plot(fig)

    with t3:
        c1, c2 = st.columns(2)
        prop = (pd.crosstab(df["stasiun"], df["kategori"], normalize="index")
                .reindex(columns=KELAS, fill_value=0).mul(100).reset_index()
                .melt(id_vars="stasiun", var_name="Kategori", value_name="Persen"))
        fig = px.bar(prop, x="stasiun", y="Persen", color="Kategori", color_discrete_map=WARNA,
                     category_orders={"Kategori": KELAS}, title="Proporsi kategori per stasiun (%)")
        fig.update_layout(height=400, xaxis_title="")
        with c1:
            tampil_plot(fig)
        prop = (pd.crosstab(df["bulan_label"], df["kategori"], normalize="index")
                .reindex(columns=KELAS, fill_value=0).mul(100).reset_index()
                .melt(id_vars="bulan_label", var_name="Kategori", value_name="Persen"))
        fig = px.bar(prop, x="bulan_label", y="Persen", color="Kategori", color_discrete_map=WARNA,
                     category_orders={"Kategori": KELAS}, title="Proporsi kategori per bulan (%)")
        fig.update_layout(height=400, xaxis_title="")
        with c2:
            tampil_plot(fig)

        long = (df[FITUR + ["kategori"]].rename(columns=NAMA)
                .melt(id_vars="kategori", var_name="Polutan", value_name="Nilai").dropna())
        fig = px.box(long, x="kategori", y="Nilai", color="kategori", facet_col="Polutan", facet_col_wrap=3,
                     category_orders={"kategori": KELAS, "Polutan": list(NAMA.values())},
                     color_discrete_map=WARNA, title="Nilai polutan menurut kategori ISPU")
        fig.update_yaxes(matches=None, showticklabels=True)
        fig.update_xaxes(title="", showticklabels=False)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        fig.update_layout(height=560, legend_title_text="")
        tampil_plot(fig)

        c1, c2 = st.columns(2)
        for (x, y), box in ((("pm_sepuluh", "pm_duakomalima"), c1), (("nitrogen_dioksida", "ozon"), c2)):
            fig = px.scatter(df, x=x, y=y, color="kategori", color_discrete_map=WARNA,
                             category_orders={"kategori": KELAS}, opacity=0.72,
                             labels={x: NAMA[x], y: NAMA[y], "kategori": "Kategori"},
                             hover_data=["stasiun", "tanggal_lengkap"],
                             title=f"{NAMA[x]} vs {NAMA[y]}")
            fig.update_layout(height=420)
            with box:
                tampil_plot(fig)

    with t4:
        pilih_polutan = st.selectbox(
            "Pilih polutan untuk grafik tren bulanan",
            options=["Semua Polutan", *list(NAMA.values())],
            index=0,
            key="tren_dropdown_polutan",
        )
        pilih = list(NAMA.values()) if pilih_polutan == "Semua Polutan" else [pilih_polutan]
        bln = (df.groupby("bulan_label")[FITUR].mean().rename(columns=NAMA)[pilih]
               .reset_index().melt(id_vars="bulan_label", var_name="Polutan", value_name="Rata-rata"))
        fig = px.line(bln, x="bulan_label", y="Rata-rata", color="Polutan", markers=True,
                      color_discrete_sequence=PALET_GRAFIK,
                      title="Rata-rata bulanan sub-indeks polutan")
        fig.update_layout(height=420, xaxis_title="")
        tampil_plot(fig)

        harian = (df.groupby(["tanggal_lengkap", "kategori"]).size().reset_index(name="Jumlah"))
        fig = px.bar(harian, x="tanggal_lengkap", y="Jumlah", color="kategori", color_discrete_map=WARNA,
                     category_orders={"kategori": KELAS}, title="Jumlah pengamatan per hari menurut kategori")
        fig.update_layout(height=380, xaxis_title="")
        tampil_plot(fig)

    with t5:
        st.subheader("Deteksi outlier (IQR dan Z-score)")
        out = baca_csv("outlier.csv", index_col=0)
        tabel(out, desimal=2, kolom_int=["Jumlah data", "Outlier IQR", "Outlier Z-score (|z| > 3)"])
        st.caption("Outlier dipertahankan karena nilai sub-indeks yang tinggi adalah kejadian pencemaran "
                   "nyata dan membawa informasi tentang kelas yang paling penting.")
        long = df[FITUR].rename(columns=NAMA).melt(var_name="Polutan", value_name="Nilai").dropna()
        fig = px.box(long, x="Polutan", y="Nilai", color="Polutan", title="Boxplot sub-indeks per polutan",
                     color_discrete_sequence=PALET_GRAFIK,
                     category_orders={"Polutan": list(NAMA.values())})
        fig.update_layout(showlegend=False, height=420, xaxis_title="")
        tampil_plot(fig)


# ---------------------------------------------------------------------------
# Halaman 3: Persiapan data (Data Preparation)
# ---------------------------------------------------------------------------
def halaman_persiapan():
    st.title("Persiapan Data")
    st.caption("Data Preparation: pembersihan, korelasi, seleksi fitur, dan pembagian data.")
    metrik, data = baca_metrik(), baca_data()

    t1, t2, t3, t4 = st.tabs(["Pembersihan data", "Korelasi", "Seleksi fitur", "Pembagian data"])

    with t1:
        rp = baca_csv("ringkasan_preprocessing.csv")
        rp["Baris dibuang"] = (rp["Jumlah baris sesudah"].shift(1) - rp["Jumlah baris sesudah"]).fillna(0)
        awal, akhir = int(rp["Jumlah baris sesudah"].iloc[0]), int(rp["Jumlah baris sesudah"].iloc[-1])
        c1, c2, c3 = st.columns(3)
        c1.metric("Data mentah", f"{awal} baris")
        c2.metric("Data bersih", f"{akhir} baris")
        c3.metric("Total dibuang", f"{awal - akhir} baris ({(awal - akhir) / awal:.1%})")
        tabel(rp, kolom_int=["Jumlah baris sesudah", "Baris dibuang"])
        dibuang = rp[rp["Baris dibuang"] > 0]
        if not dibuang.empty:
            fig = px.bar(dibuang, y="Langkah", x="Baris dibuang", orientation="h", text_auto=True,
                         title="Baris yang dibuang pada tiap langkah", color_discrete_sequence=[WARNA_BAHAYA])
            fig.update_yaxes(autorange="reversed", title="")
            fig.update_layout(height=340)
            tampil_plot(fig)
        st.markdown(
            "**Penanganan lain:** nama stasiun distandarkan berdasarkan kode DKI1 sampai DKI5. "
            "*Missing value* pada enam polutan tidak dihapus, tetapi diimputasi median di dalam Pipeline "
            "(dipelajari dari data latih saja). Outlier dipertahankan."
        )

    with t2:
        c1, c2 = st.columns(2)
        for berkas, judul, box in (("korelasi_pearson.csv", "Korelasi Pearson antar polutan", c1),
                                   ("korelasi_spearman.csv", "Korelasi Spearman polutan dan kategori", c2)):
            kor = baca_csv(berkas, index_col=0)
            fig = px.imshow(kor, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                            aspect="auto", title=judul)
            fig.update_layout(height=460, coloraxis_showscale=False, margin=dict(t=50, b=10))
            with box:
                tampil_plot(fig)
        sp = baca_csv("korelasi_spearman.csv", index_col=0)["Kategori (ordinal)"].drop("Kategori (ordinal)")
        sp = sp.sort_values(ascending=False).rename("rho").to_frame()
        st.markdown("**Korelasi Spearman tiap polutan terhadap kategori**")
        tabel(sp, desimal=3)
        st.caption("Korelasi menunjukkan keterkaitan, bukan sebab-akibat, dan bukan satu-satunya dasar "
                   "pemilihan fitur.")

    with t3:
        tampil_tabel(baca_csv("seleksi_fitur.csv"), hide_index=True)

    with t4:
        c1, c2, c3 = st.columns(3)
        c1.metric("Data latih (70%)", metrik["ukuran_latih"])
        c2.metric("Data uji (30%)", metrik["ukuran_uji"])
        c3.metric("Imbalance ratio", f"{metrik['imbalance_ratio']:.2f}")
        uji = {k: int(v["support"]) for k, v in metrik["uji"][kunci_final(metrik)]["laporan"].items()
               if k in metrik["kelas"]}
        total = data["kategori"].value_counts()
        dist = pd.DataFrame({"Total": [int(total.get(k, 0)) for k in metrik["kelas"]],
                             "Uji": [uji[k] for k in metrik["kelas"]]}, index=metrik["kelas"])
        dist["Latih"] = dist["Total"] - dist["Uji"]
        dist = dist[["Total", "Latih", "Uji"]]
        tabel(dist, kolom_int=list(dist.columns))
        prop = (dist.div(dist.sum()).mul(100).rename_axis("Kategori").reset_index()
                .melt(id_vars="Kategori", var_name="Data", value_name="Persen"))
        fig = px.bar(prop, x="Data", y="Persen", color="Kategori", color_discrete_map=WARNA,
                     category_orders={"Kategori": metrik["kelas"], "Data": ["Total", "Latih", "Uji"]},
                     text_auto=".1f", title="Proporsi kelas pada data asli, latih, dan uji (%)")
        fig.update_layout(height=400, xaxis_title="")
        tampil_plot(fig)
        st.caption("Pembagian memakai `stratify`, sehingga proporsi kelas pada data latih dan uji mirip "
                   "dengan data asli. Pembagian dilakukan sebelum imputasi dan scaling untuk mencegah "
                   "data leakage.")


# ---------------------------------------------------------------------------
# Halaman 4: Pemodelan (Modeling)
# ---------------------------------------------------------------------------
def halaman_pemodelan():
    st.title("Pemodelan")
    st.caption("Modeling: enam model dibandingkan dengan dataset, fitur, praproses, dan pembagian data yang sama.")
    metrik = baca_metrik()
    kelas = metrik["kelas"]

    t1, t2, t3, t4, t5 = st.tabs(["Hold-out 70:30", "Cross-validation", "Overfitting",
                                  "Tuning", "Kelas timpang"])

    with t1:
        ho = baca_csv("holdout_awal.csv", index_col=0)
        st.markdown("Parameter bawaan, dilatih pada 70% data dan diuji pada 30% data.")
        tabel(ho, maks=list(ho.columns))
        tampil_plot(bar_metrik(ho, ["Accuracy", "F1-Score (macro)", "ROC-AUC (ovr, macro)"],
                               "Perbandingan model pada data uji (hold-out)"))
        pilih = st.selectbox("Confusion matrix model", list(metrik["holdout_awal"]), index=1, key="cm_ho")
        c1, c2 = st.columns(2)
        cm = metrik["holdout_awal"][pilih]["confusion_matrix"]
        with c1:
            tampil_plot(gambar_cm(cm, kelas, False, "Jumlah"))
        with c2:
            tampil_plot(gambar_cm(cm, kelas, True, "Dinormalisasi per kelas asli"))

    with t2:
        cv = baca_csv("cv_mean.csv", index_col=0)
        st.markdown("Stratified 5-Fold Cross-Validation pada seluruh data bersih, parameter bawaan.")
        tabel(cv, maks=[c for c in cv.columns if c != "Std F1 (macro)"])
        d = cv[["Mean F1 (macro)", "Std F1 (macro)"]].rename_axis("Model").reset_index()
        fig = px.bar(d, x="Model", y="Mean F1 (macro)", error_y="Std F1 (macro)", text_auto=".3f",
                     title="F1 macro rata-rata per fold (batang galat = simpangan baku)",
                     color_discrete_sequence=[WARNA_UTAMA], category_orders={"Model": list(cv.index)})
        fig.update_layout(height=400, xaxis_title="")
        fig.update_yaxes(range=[0, 1.08])
        tampil_plot(fig)

        st.markdown("**Perbandingan hold-out dan cross-validation**")
        hv = baca_csv("hold_out_vs_cv.csv", index_col=0)
        tabel(hv)
        tampil_plot(bar_metrik(hv, ["Hold-out F1 (macro)", "CV Mean F1 (macro)"],
                               "F1 macro: hold-out vs cross-validation"))

        pilih = st.selectbox("Confusion matrix gabungan (out-of-fold)", list(metrik["cv_oof"]), index=1,
                             key="cm_cv")
        cm = metrik["cv_oof"][pilih]["confusion_matrix"]
        c1, c2 = st.columns(2)
        with c1:
            tampil_plot(gambar_cm(cm, kelas, False, "Jumlah"))
        with c2:
            tampil_plot(gambar_cm(cm, kelas, True, "Dinormalisasi per kelas asli"))

    with t3:
        st.caption("Heuristik sederhana (bukan standar universal): skor latih di bawah 0.70 dianggap "
                   "underfitting, dan selisih skor latih dengan uji lebih dari 0.05 dianggap overfitting. "
                   "Baseline memang sengaja sederhana, sehingga wajar bila ditandai underfitting.")
        for berkas, judul, kl, ku in (
                ("overfit_holdout.csv", "Hold-out: data latih vs data uji", "Train F1 (macro)", "Test F1 (macro)"),
                ("overfit_cv.csv", "Cross-validation: data latih vs validasi", "Mean Train F1 (macro)",
                 "Mean Validation F1 (macro)")):
            st.subheader(judul)
            of = baca_csv(berkas, index_col=0)
            tabel(of)
            tampil_plot(bar_metrik(of, [kl, ku], judul))

    with t4:
        st.markdown("GridSearchCV dengan skor F1 macro, **hanya pada data latih**.")
        tn = baca_csv("tuning.csv")
        tabel(tn, kolom_int=[])
        fig = px.bar(tn, x="F1 macro CV (tuned)", y="Model", orientation="h", text_auto=".4f",
                     color_discrete_sequence=[WARNA_AKSEN], title="F1 macro validasi silang setelah tuning")
        fig.update_yaxes(autorange="reversed", title="")
        fig.update_xaxes(range=[0, 1.08])
        fig.update_layout(height=340)
        tampil_plot(fig)
        st.success(f"Model terbaik berdasarkan validasi silang pada data latih: **{metrik['model_terbaik']}** "
                   f"dengan parameter {metrik['parameter_terbaik']}.")

    with t5:
        c1, c2 = st.columns(2)
        c1.metric("Imbalance ratio (terbanyak : tersedikit)", f"{metrik['imbalance_ratio']:.2f}")
        c2.metric("Strategi terpilih", metrik["strategi_terpilih"])
        si = baca_csv("strategi_imbalance.csv").set_index("Strategi")
        tabel(si, maks=list(si.columns))
        tampil_plot(bar_metrik(si, ["Akurasi", "F1 macro", "Recall Tidak Sehat"],
                               f"Strategi penanganan kelas timpang pada {metrik['model_terbaik']}"))
        seri = si["F1 macro"]
        sama = seri[seri == seri.max()].index.tolist()
        if len(sama) > 1:
            st.caption("F1 macro tertinggi sama pada beberapa strategi (" + ", ".join(sama) + "). "
                       "Notebook memilih strategi pertama pada urutan tersebut.")
        st.caption("Resampling hanya diterapkan pada data latih di tiap fold (di dalam Pipeline), tidak pada "
                   "data validasi maupun data uji.")


# ---------------------------------------------------------------------------
# Halaman 5: Evaluasi (Dilengkapi Peta SPKU Setelah Modeling)
# ---------------------------------------------------------------------------
def halaman_evaluasi():
    st.title("Evaluasi")
    st.caption("Evaluation: semua model hasil tuning dan model final diuji sekali pada data uji.")
    metrik = baca_metrik()
    kelas, final = metrik["kelas"], kunci_final(metrik)

    t1, t2, t3, t4 = st.tabs(["Hasil akhir", "Polutan berpengaruh", "Kinerja & Peta per stasiun",
                              "Kriteria dan keterbatasan"])

    with t1:
        hu = baca_csv("hasil_uji.csv", index_col=0)
        tabel(hu, maks=list(hu.columns), sorot_baris=final)
        tampil_plot(bar_metrik(hu, ["Accuracy", "F1-Score (macro)"], "Perbandingan model pada data uji",
                               horizontal=True))
        terbaik_uji = hu["F1-Score (macro)"].idxmax()
        if terbaik_uji != final:
            st.info(f"Pada data uji, F1 macro tertinggi dimiliki **{terbaik_uji}** "
                    f"({hu.loc[terbaik_uji, 'F1-Score (macro)']:.4f}). Model final "
                    f"({hu.loc[final, 'F1-Score (macro)']:.4f}) dipilih berdasarkan F1 macro validasi silang "
                    "pada data latih, bukan berdasarkan data uji, agar data uji tetap murni untuk evaluasi akhir.")

        st.subheader("Confusion matrix dan laporan per kelas")
        daftar = list(metrik["uji"])
        pilih = st.selectbox("Model", daftar, index=daftar.index(final), key="cm_uji")
        info = metrik["uji"][pilih]
        c1, c2 = st.columns(2)
        with c1:
            tampil_plot(gambar_cm(info["confusion_matrix"], kelas, False, "Jumlah"))
        with c2:
            tampil_plot(gambar_cm(info["confusion_matrix"], kelas, True, "Dinormalisasi per kelas asli"))
        st.caption(ringkas_kesalahan(info["confusion_matrix"], kelas))
        lap, akurasi = laporan_ke_df(info["laporan"])
        tabel(lap, kolom_int=["Support"])
        if akurasi is not None:
            st.caption(f"Akurasi keseluruhan: {akurasi:.4f}")

    with t2:
        imp = baca_csv("permutation_importance.csv")
        ab = baca_csv("ablasi.csv").set_index("Skenario")
        c1, c2 = st.columns(2)
        fig = px.bar(imp, y="Polutan", x="Penurunan F1 macro", error_x="Std", text_auto=".3f",
                     title="Permutation importance (data uji)", color_discrete_sequence=[WARNA_UTAMA])
        fig.update_yaxes(autorange="reversed", title="")
        fig.update_layout(height=380)
        with c1:
            tampil_plot(fig)
        fig = px.bar(ab.reset_index(), y="Skenario", x="F1 macro", text_auto=".3f",
                     title="Ablasi fitur: F1 macro validasi silang", color_discrete_sequence=[WARNA_BAHAYA])
        fig.update_yaxes(autorange="reversed", title="")
        fig.update_xaxes(range=[0, 1.08])
        fig.update_layout(height=380)
        with c2:
            tampil_plot(fig)
        c1, c2 = st.columns(2)
        with c1:
            tabel(imp.set_index("Polutan"))
        with c2:
            tabel(ab, maks=[])
        atas = imp.sort_values("Penurunan F1 macro", ascending=False).iloc[0]
        dasar = ab.loc["Semua fitur", "F1 macro"]
        terburuk = ab.drop(index="Semua fitur")["F1 macro"].idxmin()
        st.markdown(
            f"- **Permutation importance:** {atas['Polutan']} paling berpengaruh, mengacak nilainya menurunkan "
            f"F1 macro sebesar {atas['Penurunan F1 macro']:.4f}.\n"
            f"- **Ablasi fitur:** F1 macro turun dari {dasar:.4f} (semua fitur) menjadi "
            f"{ab.loc[terburuk, 'F1 macro']:.4f} ({terburuk.lower()})."
        )

    with t3:
        bagian_peta_spku()
        st.divider()
        st.subheader("Akurasi model final per stasiun (data uji)")
        ps = baca_csv("per_stasiun.csv")
        tabel(ps, kolom_int=["Jumlah uji", "Jumlah salah"])
        fig = px.bar(ps, x="stasiun", y="Akurasi", text_auto=".4f", title="Akurasi per stasiun (data uji)",
                     color_discrete_sequence=[WARNA_SEKUNDER])
        fig.update_yaxes(range=[0.9, 1.0])
        fig.update_layout(height=380, xaxis_title="")
        tampil_plot(fig)
        st.caption("Sumbu vertikal dimulai dari 0.9 agar perbedaan antar stasiun terlihat. Stasiun tidak dipakai "
                   "sebagai fitur, hanya untuk menganalisis kinerja.")

    with t4:
        kr = baca_csv("kriteria_keberhasilan.csv")
        kr["Terpenuhi"] = kr["Terpenuhi"].map({True: "✅ Terpenuhi", False: "❌ Belum terpenuhi"})
        tampil_tabel(kr, hide_index=True)
        st.subheader("Keterbatasan")
        st.markdown(
            "- Label diturunkan dari polutan melalui aturan ambang batas, sehingga akurasi tinggi berarti "
            "model menemukan kembali aturan ISPU.\n"
            "- Data harian saling berkorelasi dan periode hanya sekitar 23 bulan.\n"
            "- Model belum dapat mengenali kategori Sangat Tidak Sehat atau Berbahaya.\n"
            "- Tahap Deployment tidak termasuk dalam cakupan proyek. Halaman Prediksi hanya demonstrasi model."
        )

# ---------------------------------------------------------------------------
# Aplikasi utama
# ---------------------------------------------------------------------------
HALAMAN = {
    "Ringkasan": halaman_ringkasan,
    "Eksplorasi data": halaman_eksplorasi,
    "Persiapan data": halaman_persiapan,
    "Pemodelan": halaman_pemodelan,
    "Evaluasi": halaman_evaluasi,
}


def main() -> None:
    st.set_page_config(page_title=JUDUL, page_icon="🌫️", layout="wide")

    hilang = [b for b in BERKAS_WAJIB if not (HASIL / b).exists()]
    if hilang:
        st.error("Folder `hasil/` belum lengkap.")
        st.markdown(
            f"Letakkan isi `hasil_fp.zip` (keluaran notebook, bagian 6) ke folder `{HASIL}` "
            "di samping `app.py`. File yang belum ditemukan:")
        st.code("\n".join(hilang))
        st.stop()

    with st.sidebar:
        st.header("🌫️ ISPU DKI Jakarta")
        st.divider()
        pilihan = st.radio("Navigasi", list(HALAMAN), label_visibility="collapsed")
        st.divider()
        st.caption("Final Project Data Mining\n\nSavira Narita Rachman (23082010151)\n\nJamilah Farhana (23082010155)\n\nKhonsa' Abidah (23082010160)")

    terapkan_gaya()
    HALAMAN[pilihan]()


main()