"""Tema tampilan dan komponen UI bersama (CSS, ikon SVG, kartu, grafik dasar)."""

import plotly.graph_objects as go
import streamlit as st

from config import NAVY, PALET_EXTRA, WARNA_TETAP
from data_io import kenali_parameter

IKON = {
    "home": '<path d="M3 10.5 12 3l9 7.5V20a1 1 0 0 1-1 1h-5v-6H9v6H4a1 1 0 0 1-1-1z"/>',
    "droplet": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 12 10 5 10-5M2 17l10 5 10-5"/>',
    "award": '<circle cx="12" cy="9" r="6"/><path d="m8.5 14.5-1.5 7 5-3 5 3-1.5-7"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.2"/>',
    "activity": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "bars": '<path d="M5 21V11M12 21V3M19 21v-7"/>',
    "trend": '<path d="m3 17 6-6 4 4 8-8"/><path d="M15 7h6v6"/>',
    "thermo": '<path d="M14 14.8V4a2 2 0 0 0-4 0v10.8a4 4 0 1 0 4 0z"/>',
    "flask": '<path d="M9 3h6M10 3v6L4.5 19a1.5 1.5 0 0 0 1.3 2.2h12.4a1.5 1.5 0 0 0 1.3-2.2L14 9V3"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
    "cross": '<circle cx="12" cy="12" r="9"/><path d="m9 9 6 6M15 9l-6 6"/>',
    "alert": '<path d="M12 3 2 20h20z"/><path d="M12 10v4M12 17v.5"/>',
    "pie": '<path d="M21 12A9 9 0 1 1 12 3v9z"/><path d="M15 3.5A9 9 0 0 1 20.5 9H15z"/>',
    "sliders": '<path d="M4 6h8M18 6h2M4 12h2M12 12h8M4 18h10M20 18h0"/><circle cx="15" cy="6" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="18" r="2"/>',
    "grid": '<rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/>',
    "file": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5M9 13h6M9 17h6"/>',
    "upload": '<path d="M12 16V4M7 9l5-5 5 5M4 20h16"/>',
    "play": '<circle cx="12" cy="12" r="9"/><path d="m10 8.5 5.5 3.5-5.5 3.5z"/>',
    "list": '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@400;500;600;700&family=Barlow:wght@400;500;600;700&display=swap');

:root { --navy:#262637; --coral:#F98870; --mint:#9AE19A; --latar:#EAF6F6; --teal:#C4DDD8; --abu:#6B7280; }

html { font-size: 14px; }
html, body, [class*="css"], .stApp { font-family: 'Barlow', 'Segoe UI', sans-serif; color: var(--navy); }
.stApp { background: var(--latar); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding: 1rem 1.6rem 1.5rem 1.6rem; max-width: 1180px; }
[data-testid="stVerticalBlock"] { gap: .7rem; }
section[data-testid="stSidebar"] { width: 230px !important; }

h1, h2, h3, h4, .judul-oswald {
    font-family: 'Oswald', 'Arial Narrow', sans-serif !important;
    text-transform: uppercase; letter-spacing: .02em; color: var(--navy);
}

/* Sidebar */
[data-testid="stSidebar"] { background: var(--navy); border-right: none; }
[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { display: none; }
.merek { display:flex; align-items:center; gap:.6rem; padding:.2rem .2rem .8rem .2rem; }
.merek .logo { width:36px; height:36px; border-radius:50%; background:var(--coral);
    display:flex; align-items:center; justify-content:center; box-shadow: -6px 0 0 -2px #3B3B52 inset; }
.merek .nama { font-family:'Oswald',sans-serif; font-size:1.05rem; font-weight:600; color:#fff;
    letter-spacing:.04em; line-height:1.1; text-transform:uppercase; }
.merek .sub { font-size:.72rem; color:#A9A9C0; letter-spacing:.12em; text-transform:uppercase; }
.menu-judul { font-size:.7rem; letter-spacing:.16em; color:#7E7E98; text-transform:uppercase; margin:.6rem 0 .3rem .3rem; }

[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"],
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    justify-content: flex-start; border: none; border-radius: 12px; padding: .42rem .8rem;
    font-family: 'Oswald', sans-serif; text-transform: uppercase; letter-spacing: .05em; font-weight: 500;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"] { background: transparent; color: #F4B3A3; }
[data-testid="stSidebar"] [data-testid="stBaseButton-secondary"]:hover { background: rgba(249,136,112,.16); color:#fff; }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] { background: var(--coral); color: var(--navy); }
[data-testid="stSidebar"] button p { color: inherit; }

.status-model { background:#32324A; border-radius:12px; padding:.7rem .85rem; margin-top:.8rem; }
.status-model .t { font-size:.7rem; letter-spacing:.14em; color:#9A9AB5; text-transform:uppercase; }
.status-model .v { font-family:'Oswald',sans-serif; color:#fff; font-size:1.05rem; margin-top:.2rem; }
.status-model .s { font-size:.78rem; color:#B7B7CC; margin-top:.15rem; }
.tahun { text-align:center; color:#7E7E98; font-size:.75rem; margin-top:.8rem; }

/* Bilah atas halaman */
.topbar { display:flex; align-items:center; justify-content:space-between; gap:1rem;
    background:#fff; border-radius:14px; padding:.55rem 1rem; margin-bottom:.7rem; }
.topbar .judul { font-family:'Oswald',sans-serif; font-size:1.45rem; font-weight:600; line-height:1.1;
    text-transform:uppercase; color:var(--navy); }
.crumb { display:flex; align-items:center; gap:.4rem; font-family:'Oswald',sans-serif; font-size:.8rem;
    text-transform:uppercase; color:var(--navy); margin-top:.05rem; }
.pil { display:flex; align-items:center; gap:.5rem; border-radius:999px; padding:.3rem .8rem;
    font-family:'Oswald',sans-serif; text-transform:uppercase; letter-spacing:.04em; font-size:.8rem; }
.pil.aktif { background: var(--mint); color: var(--navy); }
.pil.kosong { background: #FDE3DC; color: #B2503B; }
.sub-halaman { color:#4B5563; margin: -.2rem 0 .7rem .2rem; font-size:.92rem; }

/* Hero */
.hero { position:relative; overflow:hidden; background: var(--navy); border-radius:16px;
    padding: 1.3rem 1.6rem; color:#fff; margin-bottom:.9rem; }
.hero::before { content:""; position:absolute; right:-60px; top:-60px; width:170px; height:170px;
    border-radius:50%; background: var(--coral); opacity:.95; }
.hero::after { content:""; position:absolute; right:90px; bottom:-70px; width:130px; height:130px;
    border-radius:50%; background: var(--mint); opacity:.9; }
.hero h1 { position:relative; z-index:1; color:#fff !important; font-size:1.7rem; font-weight:600; margin:0 0 .4rem 0;
    line-height:1.15; max-width:560px; }
.hero p { position:relative; z-index:1; color:#D9D9E8; font-size:.92rem; margin:0 0 .8rem 0; max-width:560px; line-height:1.5; }
.alur { position:relative; z-index:1; display:flex; flex-wrap:wrap; gap:.55rem; }
.alur .chip { display:flex; align-items:center; gap:.45rem; background:rgba(255,255,255,.1);
    border:1px solid rgba(255,255,255,.18); border-radius:999px; padding:.25rem .65rem;
    font-family:'Oswald',sans-serif; text-transform:uppercase; font-size:.74rem; letter-spacing:.05em; color:#fff; }

/* Kartu statistik */
.kartu { background:#fff; border-radius:12px; overflow:hidden; height:100%; }
.kartu .head { background:var(--navy); color:#fff; font-family:'Oswald',sans-serif; text-transform:uppercase;
    letter-spacing:.05em; font-size:.8rem; padding:.35rem .9rem; }
.kartu .body { display:flex; align-items:center; justify-content:space-between; gap:.6rem; padding:.55rem .9rem .1rem .9rem; }
.kartu .nilai { font-family:'Oswald',sans-serif; font-size:1.55rem; font-weight:500; color:var(--navy); line-height:1.1; }
.kartu .foot { padding:.1rem .9rem .5rem .9rem; font-size:.76rem; color:#6B7280; min-height:1rem; }
.lencana { width:38px; height:38px; border-radius:50%; display:flex; align-items:center; justify-content:center; flex:none; }
.lencana.navy { background:var(--navy); color:#fff; }
.lencana.mint { background:var(--mint); color:var(--navy); }
.lencana.coral { background:var(--coral); color:#fff; }

/* Judul seksi */
.seksi { display:flex; align-items:center; gap:.5rem; margin:.9rem 0 .4rem 0; }
.seksi .ic { width:28px; height:28px; border-radius:50%; background:var(--coral); color:#fff;
    display:flex; align-items:center; justify-content:center; }
.seksi .tx { font-family:'Oswald',sans-serif; font-size:1.05rem; font-weight:500; text-transform:uppercase;
    letter-spacing:.03em; color:var(--navy); }

/* Kotak info */
.callout { display:flex; align-items:center; gap:.8rem; border-radius:12px; padding:.55rem 1rem; margin-bottom:.6rem; }
.callout.mint { background:var(--mint); color:var(--navy); }
.callout.navy { background:var(--navy); color:#fff; }
.callout b { font-weight:700; }

/* Hasil prediksi */
.hasil-prediksi { border-radius:16px; padding:1.1rem; color:#fff; text-align:center; }
.hasil-prediksi .judul { font-family:'Oswald',sans-serif; text-transform:uppercase; letter-spacing:.08em; font-size:.95rem; opacity:.95; }
.hasil-prediksi .kelas { font-family:'Oswald',sans-serif; text-transform:uppercase; font-size:2.1rem; font-weight:600; line-height:1.15; }
.hasil-prediksi .ket { font-size:.88rem; opacity:.97; margin-top:.2rem; }
.hasil-prediksi .ik { display:flex; justify-content:center; margin-bottom:.4rem; }

/* Tabel status */
table.tbl { width:100%; border-collapse:collapse; background:#fff; border-radius:14px; overflow:hidden; }
table.tbl th { background:var(--navy); color:#fff; font-family:'Oswald',sans-serif; text-transform:uppercase;
    letter-spacing:.05em; font-weight:500; text-align:left; padding:.4rem .8rem; font-size:.8rem; }
table.tbl td { padding:.4rem .8rem; border-bottom:1px solid #EEF2F2; }
.st-ok, .st-no { display:inline-flex; align-items:center; gap:.4rem; font-weight:600; }
.st-ok { color:#2E9E5B; }
.st-no { color:#E0553D; }

/* Komponen Streamlit */
div[data-testid="stPlotlyChart"] { background:#fff; border-radius:12px; padding:.3rem .5rem; }
div[data-testid="stDataFrame"] { background:#fff; border-radius:14px; padding:.3rem; }
[data-testid="stFileUploader"] section { background:#fff; border-radius:12px; border:1.5px dashed var(--coral); }
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
    border-radius: 10px; font-weight: 600; font-family:'Oswald',sans-serif; text-transform:uppercase; letter-spacing:.05em; }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"],
.stDownloadButton > button[kind="primary"] { background: var(--coral); border-color: var(--coral); color: var(--navy); }
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover { background:#F2765C; border-color:#F2765C; color:#fff; }
div[data-testid="stTabs"] button { font-family:'Oswald',sans-serif; text-transform:uppercase; letter-spacing:.04em; font-weight:500; }
div[data-testid="stTabs"] [aria-selected="true"] { color: var(--coral); }
div[data-baseweb="tab-highlight"] { background-color: var(--coral) !important; }
</style>
"""


def pasang_tema():
    """Dipanggil sekali di app.py, setelah st.set_page_config."""
    st.markdown(CSS, unsafe_allow_html=True)


def ikon(nama, ukuran=22, warna="currentColor", tebal=1.9):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{ukuran}" height="{ukuran}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{warna}" stroke-width="{tebal}" stroke-linecap="round" '
        f'stroke-linejoin="round" style="flex:none">{IKON[nama]}</svg>'
    )


def persen(x):
    return f"{x * 100:.2f}%"


def judul(teks, sub=None):
    hasil_ = st.session_state.get("hasil")
    if hasil_ is None:
        pil = f'<div class="pil kosong">{ikon("alert", 15)} Belum ada model</div>'
    else:
        pil = (
            f'<div class="pil aktif">{ikon("check", 15)} Model aktif · K={hasil_["k"]} · '
            f'{hasil_["metrik"]["Accuracy"] * 100:.2f}%</div>'
        )
    st.markdown(
        f'<div class="topbar"><div><div class="judul">{teks}</div>'
        f'<div class="crumb">{ikon("home", 13)} Beranda &gt; {teks}</div></div>{pil}</div>',
        unsafe_allow_html=True,
    )
    if sub:
        st.markdown(f'<div class="sub-halaman">{sub}</div>', unsafe_allow_html=True)


def seksi(teks, nama_ikon="grid"):
    st.markdown(
        f'<div class="seksi"><div class="ic">{ikon(nama_ikon, 16)}</div><div class="tx">{teks}</div></div>',
        unsafe_allow_html=True,
    )


def kartu(nilai, label, nama_ikon="activity", warna="navy", judul_kartu=None):
    kepala = judul_kartu or label
    kaki = label if judul_kartu else ""
    st.markdown(
        f'<div class="kartu"><div class="head">{kepala}</div>'
        f'<div class="body"><div class="nilai">{nilai}</div>'
        f'<div class="lencana {warna}">{ikon(nama_ikon, 19)}</div></div>'
        f'<div class="foot">{kaki}</div></div>',
        unsafe_allow_html=True,
    )


def callout(teks, nama_ikon="check", warna="mint"):
    st.markdown(
        f'<div class="callout {warna}">{ikon(nama_ikon, 20)}<div>{teks}</div></div>',
        unsafe_allow_html=True,
    )


def grafik_dasar(fig, tinggi=300):
    fig.update_layout(
        height=tinggi, margin=dict(l=8, r=8, t=34, b=8),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Barlow, Segoe UI, sans-serif", color="#262637"),
    )
    return fig


def warna_fitur(fitur):
    peta, sisa = {}, list(PALET_EXTRA)
    for p in fitur:
        peta[p] = WARNA_TETAP.get(kenali_parameter(p)) or (sisa.pop(0) if sisa else "#7B61FF")
    return peta


def grafik_peringkat_pfi(pfi, fitur, tinggi=300):
    urut = pfi.sort_values("Nilai PFI")
    fig = go.Figure(
        go.Bar(
            x=urut["Nilai PFI"], y=urut["Fitur"], orientation="h",
            marker_color=[warna_fitur(fitur).get(f, "#7B61FF") for f in urut["Fitur"]],
            text=[f"{v * 100:.2f}%" for v in urut["Nilai PFI"]], textposition="outside",
        )
    )
    fig.update_layout(title="Peringkat kepentingan fitur (PFI)", xaxis=dict(tickformat=".0%"))
    return grafik_dasar(fig, tinggi)



