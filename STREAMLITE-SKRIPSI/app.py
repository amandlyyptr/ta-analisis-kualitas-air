"""
Aplikasi Streamlit: Klasifikasi Kualitas Air Kolam Lele dengan KNN dan analisis PFI
Alur mengikuti KodeProgram_SkripsiAmanda_FINAL.ipynb

Struktur modul:
    config.py     konstanta dan pengaturan
    data_io.py    baca file, deteksi kolom, data contoh
    cleaning.py   data cleaning dan imputasi
    pelabelan.py  pembentukan label rule-based (3.6.4)
    knn_model.py  pembagian data, SMOTE, KNN, validasi silang, evaluasi
    pfi.py        Permutation Feature Importance
    pipeline.py   merangkai cleaning -> label -> KNN -> PFI
    ui.py         tema dan komponen tampilan
    app.py        halaman-halaman Streamlit (file ini)

Jalankan dengan:  streamlit run app.py
"""

import io

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import (
    BATAS_DEFAULT, DAFTAR_K, FITUR_DEFAULT, HALAMAN, KELAS, NAVY, SKENARIO, WARNA,
)
from data_io import (
    baca_file, buat_data_contoh, deteksi_parameter, deteksi_struktur, kenali_parameter,
    standarkan_kolom,
)
from knn_model import ADA_SMOTE
from pelabelan import ambang_label, label_dari_r, tabel_operasional
from pipeline import jalankan_pipeline
from ui import (
    callout, grafik_dasar, grafik_peringkat_pfi, ikon, judul, kartu, pasang_tema, persen,
    seksi, warna_fitur,
)

st.set_page_config(
    page_title="Klasifikasi Kualitas Air",
    page_icon=":material/water_drop:",
    layout="wide",
    initial_sidebar_state="expanded",
)
pasang_tema()

# Daftar parameter mengikuti data yang dilatih (berubah sesuai kolom pada data)
FITUR = list(st.session_state.get("fitur", FITUR_DEFAULT))

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
hasil = st.session_state.get("hasil")
data = st.session_state.get("data")

IKON_MENU = {
    "Beranda": ":material/home:",
    "Prediksi": ":material/query_stats:",
    "Hasil Klasifikasi": ":material/fact_check:",
    "Skenario dan Model Terbaik": ":material/layers:",
    "Evaluasi Model KNN": ":material/analytics:",
    "Hasil PFI": ":material/bar_chart:",
}
st.session_state.setdefault("halaman", "Beranda")


def pindah_halaman(nama):
    st.session_state["halaman"] = nama


with st.sidebar:
    st.markdown(
        f'<div class="merek"><div class="logo">{ikon("droplet", 20, NAVY)}</div>'
        '<div><div class="nama">Kualitas Air</div><div class="sub">Klasifikasi & Kepentingan Fitur</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="menu-judul">Menu</div>', unsafe_allow_html=True)
    for nama_menu in HALAMAN:
        st.button(
            nama_menu, key=f"nav_{nama_menu}", icon=IKON_MENU[nama_menu], width="stretch",
            type="primary" if st.session_state["halaman"] == nama_menu else "secondary",
            on_click=pindah_halaman, args=(nama_menu,),
        )
    halaman = st.session_state["halaman"]

    if hasil is None:
        isi = '<div class="t">Model saat ini</div><div class="v">Belum ada model</div>' \
              '<div class="s">Unggah data di Beranda, lalu latih model.</div>'
    else:
        isi = (
            '<div class="t">Model saat ini</div>'
            f'<div class="v">K = {hasil["k"]} · {hasil["skenario"]}</div>'
            f'<div class="s">{hasil["sampling"]} · Akurasi {persen(hasil["metrik"]["Accuracy"])}<br>'
            f'{len(data):,} data · {st.session_state["sumber_data"]}</div>'
        )
    st.markdown(f'<div class="status-model">{isi}</div><div class="tahun">2026</div>', unsafe_allow_html=True)

if hasil is None and halaman != "Beranda":
    judul(halaman, "Halaman ini terisi setelah model dilatih.")
    callout("Belum ada model. Buka <b>Beranda</b>, unggah data sensor, lalu klik <b>Latih model</b>.", "alert", "navy")
    st.stop()


# ==================================================================
# HALAMAN 1: BERANDA
# ==================================================================
if halaman == "Beranda":
    judul("Beranda")
    chip = "".join(
        f'<div class="chip">{ikon(n, 13)} {t}</div>'
        for n, t in [("database", "Data mentah"), ("flask", "Cleaning dan imputasi"),
                     ("layers", "Skenario KNN"), ("award", "Model terbaik"), ("bars", "Peringkat PFI")]
    )
    st.markdown(
        f"""
        <div class="hero">
            <h1>Kualitas air pemeliharaan benih lele dengan klasifikasi KNN&PFI</h1>
            <p>Unggah data sensor mentah. Aplikasi membersihkan data, memberi label Baik,
            Sedang, atau Buruk, menguji beberapa skenario KNN, memilih model terbaik,
            lalu menunjukkan parameter yang paling berpengaruh.</p>
            <div class="alur">{chip}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.pop("baru_dilatih", False):
        callout("Model berhasil dilatih. Buka menu di sebelah kiri untuk melihat hasilnya.", "check", "mint")

    if hasil is not None:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kartu(f"{len(data):,}", f"Setelah cleaning · {len(FITUR)} parameter", "database", "navy", "Jumlah data")
        with c2:
            kartu(f"{hasil['n_latih']:,} / {hasil['n_uji']:,}", "Data latih dan data uji", "pie", "mint", "Latih / uji")
        with c3:
            kartu(f"K = {hasil['k']}", f"Skenario {hasil['skenario']} · {hasil['sampling']}", "layers", "coral", "Model KNN")
        with c4:
            kartu(persen(hasil["metrik"]["Accuracy"]), "Pada data uji", "target", "navy", "Accuracy")
        st.write("")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            kartu("1", "Unggah file Excel atau CSV", "upload", "navy", "Pilih data")
        with c2:
            kartu("2", "Batas label dan model", "sliders", "mint", "Atur")
        with c3:
            kartu("3", "Hasil muncul di semua menu", "play", "coral", "Latih model")
        st.write("")

    seksi("Data dan pengaturan model", "sliders")

    kiri, kanan = st.columns([1, 1], gap="large")

    with kiri:
        seksi("1. Pilih data mentah", "database")
        file = st.file_uploader(
            "Unggah file Excel atau CSV",
            type=["xlsx", "xls", "csv"],
            help="Nama kolom bebas. Kolom waktu, sesi, dan parameter dideteksi otomatis.",
        )
        st.download_button(
            "Unduh contoh format data",
            buat_data_contoh(2).to_csv(index=False).encode("utf-8-sig"),
            file_name="contoh_format_data.csv",
            mime="text/csv", icon=":material/download:",
        )

        df_mentah, nama_sumber = None, ""
        if file is not None:
            try:
                df_mentah = baca_file(file.getvalue(), file.name)
                nama_sumber = file.name
            except Exception as e:  # noqa: BLE001
                st.error(f"File tidak bisa dibaca: {e}")
        elif st.checkbox("Belum punya data? Pakai data contoh"):
            df_mentah = buat_data_contoh()
            nama_sumber = "Data contoh bawaan aplikasi"

        if df_mentah is not None:
            st.caption(f"Sumber: {nama_sumber} · {len(df_mentah):,} baris")
        else:
            st.caption("Belum ada data yang dipilih.")

        pilihan_fitur, df_siap = [], None
        if df_mentah is not None:
            df_std = standarkan_kolom(df_mentah)
            semua = list(df_std.columns)
            det = deteksi_struktur(df_mentah)
            KOSONG = "(tidak ada)"
            seksi("2. Kolom terdeteksi otomatis", "grid")
            kotak_deteksi = st.container()

            with st.expander("Ubah hasil deteksi (opsional)"):
                st.caption("Biasanya tidak perlu diubah. Gunakan hanya jika ada kolom yang salah terdeteksi.")
                o_kolom = [KOSONG] + semua

                def indeks(tebakan):
                    return o_kolom.index(tebakan) if tebakan in o_kolom else 0

                kc1, kc2 = st.columns(2)
                pilih_waktu = kc1.selectbox("Kolom waktu pengukuran", o_kolom, index=indeks(det["waktu"]), key=f"kw_{nama_sumber}")
                pilih_tgl = kc2.selectbox("Kolom tanggal", o_kolom, index=indeks(det["tanggal"]), key=f"kt_{nama_sumber}")
                pilih_sesi = st.selectbox("Kolom sesi", o_kolom, index=indeks(det["sesi"]), key=f"ks_{nama_sumber}")
                terpakai = [v for v in (pilih_waktu, pilih_tgl, pilih_sesi) if v != KOSONG]
                if det["label"] is not None:  # kolom label bawaan file tidak dipakai sebagai parameter
                    terpakai.append(det["label"])
                kandidat = deteksi_parameter(df_std, kecuali=terpakai)
                pilihan_fitur = st.multiselect(
                    "Kolom parameter", [c for c in semua if c not in terpakai], default=kandidat,
                    key=f"pf_{nama_sumber}_{'|'.join(map(str, terpakai))}",
                )

            if len(set(terpakai)) < len(terpakai):
                st.error("Satu kolom tidak boleh dipakai untuk dua peran sekaligus.")
            elif len(pilihan_fitur) < 2:
                st.warning("Minimal 2 kolom parameter diperlukan.")
            else:
                peta = {}
                if pilih_waktu != KOSONG:
                    peta[pilih_waktu] = "Waktu Aktual"
                for nama_std, kol in (("Tanggal", pilih_tgl), ("Sesi", pilih_sesi)):
                    if kol != KOSONG:
                        peta[kol] = nama_std
                df_siap = df_std[list(peta) + list(pilihan_fitur)].rename(columns=peta).copy()
                catatan_deteksi = []
                if "Waktu Aktual" not in df_siap.columns:
                    if "Tanggal" in df_siap.columns:
                        df_siap["Waktu Aktual"] = df_siap["Tanggal"]
                        catatan_deteksi.append("Kolom waktu tidak ditemukan, kolom tanggal dipakai sebagai waktu.")
                    else:
                        df_siap["Waktu Aktual"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(np.arange(len(df_siap)), unit="s")
                        catatan_deteksi.append("Kolom waktu tidak ditemukan, urutan baris dipakai sebagai urutan waktu.")
                if "Tanggal" not in df_siap.columns:
                    df_siap["Tanggal"] = pd.to_datetime(df_siap["Waktu Aktual"], errors="coerce").dt.normalize()
                if "Sesi" not in df_siap.columns:
                    df_siap["Sesi"] = "Semua"
                FITUR = list(pilihan_fitur)  # semua proses berikutnya mengikuti parameter ini
                ringkas_det = " · ".join(
                    f"<b>{n}</b>: {v if v != KOSONG else 'tidak ada'}"
                    for n, v in (("Waktu", pilih_waktu), ("Tanggal", pilih_tgl), ("Sesi", pilih_sesi))
                )
                with kotak_deteksi:
                    callout(
                        f"{ringkas_det}<br><b>Parameter ({len(pilihan_fitur)})</b>: {', '.join(pilihan_fitur)}"
                        + "".join(f"<br><i>{c}</i>" for c in catatan_deteksi),
                        "check", "mint",
                    )
            if df_siap is None:
                pilihan_fitur = []

        seksi("3. Batas rule-based", "list")
        b = {}
        with st.expander("Atur batas bawah dan batas atas tiap parameter"):
            if not pilihan_fitur:
                st.caption("Pilih data dan parameter terlebih dahulu.")
            else:
                df_std = standarkan_kolom(df_mentah)
                st.caption("Batas ini hanya acuan untuk memberi label. Parameter yang namanya dikenali (suhu, pH, TDS, kekeruhan) sudah diisi nilai awalnya; parameter lain diisi dari rentang data, silakan ubah sesuai acuan.")
                for p in pilihan_fitur:
                    if kenali_parameter(p) in BATAS_DEFAULT:
                        lo0, hi0 = BATAS_DEFAULT[kenali_parameter(p)]
                    else:
                        angka = pd.to_numeric(
                            df_std[p].astype(str).str.strip().str.replace(",", ".", regex=False), errors="coerce"
                        ).replace([np.inf, -np.inf], np.nan)
                        if angka.notna().any():
                            lo0, hi0 = round(float(angka.min()), 2), round(float(angka.max()), 2)
                        else:
                            lo0, hi0 = 0.0, 1.0
                    langkah = 0.1 if (hi0 - lo0) <= 60 else 10.0
                    a, c = st.columns(2)
                    lo = a.number_input(f"{p} · batas bawah", value=float(lo0), step=langkah, key=f"bb_{p}_{nama_sumber}")
                    hi = c.number_input(f"{p} · batas atas", value=float(hi0), step=langkah, key=f"ba_{p}_{nama_sumber}")
                    b[p] = (lo, hi)
                baik, sedang = ambang_label(len(pilihan_fitur))
                st.caption(
                    f"Aturan label dari {len(pilihan_fitur)} parameter: persentase kepatuhan "
                    f"R = N/{len(pilihan_fitur)} × 100%. Baik jika R ≥ 75% (minimal {baik} parameter memenuhi), "
                    f"Sedang jika 50% ≤ R < 75% (minimal {sedang} parameter), "
                    f"Buruk jika R < 50%."
                )

    with kanan:
        seksi("4. Model dan skenario", "layers")
        st.markdown(
            """
            <table class="tbl"><thead><tr><th>Komponen</th><th>Pengaturan</th></tr></thead><tbody>
            <tr><td><b>Pemberian label</b></td><td>Rule-based dari batas parameter</td></tr>
            <tr><td><b>Rasio latih:uji</b></td><td>70:30, 80:20, 90:10</td></tr>
            <tr><td><b>Penyeimbang kelas</b></td><td>Tanpa SMOTE dan dengan SMOTE</td></tr>
            <tr><td><b>Nilai K (KNN)</b></td><td>3, 5, 7, 9, 11</td></tr>
            <tr><td><b>Validasi</b></td><td>Stratified 5-Fold CV</td></tr>
            <tr><td><b>Model terbaik</b></td><td>F1-score validasi silang tertinggi</td></tr>
            <tr><td><b>PFI</b></td><td>10 kali pengulangan</td></tr>
            </tbody></table>
            """,
            unsafe_allow_html=True,
        )
        if not ADA_SMOTE:
            st.caption("Paket imbalanced-learn belum terpasang, skenario dengan SMOTE dilewati.")

        st.write("")
        if st.button("Latih model", type="primary", width="stretch", icon=":material/play_arrow:",
                     disabled=df_siap is None):
            salah_batas = [p for p, (lo, hi) in b.items() if lo > hi]
            if salah_batas:
                st.error("Batas bawah tidak boleh lebih besar dari batas atas: " + ", ".join(salah_batas))
                st.stop()
            with st.spinner("Membersihkan data, menguji skenario, dan menghitung PFI..."):
                try:
                    hasil_pipe = jalankan_pipeline(
                        df_siap, b, "Rule-based", True, "80:20", False, 5, 10, FITUR
                    )
                    st.session_state["data"] = hasil_pipe["data"]
                    st.session_state["hasil"] = hasil_pipe["hasil"]
                    st.session_state["info_cleaning"] = hasil_pipe["info"]
                    st.session_state["batas"] = b
                    st.session_state["fitur"] = list(FITUR)
                    st.session_state["sumber_data"] = nama_sumber
                    st.session_state["baru_dilatih"] = True
                    st.rerun()
                except ValueError as e:
                    st.error(str(e))

    st.write("")
    t0, t1, t2, t3 = st.tabs(
        [":material/table_chart: Data mentah", ":material/cleaning_services: Data setelah cleaning",
         ":material/pie_chart: Distribusi label", ":material/summarize: Ringkasan cleaning"]
    )
    with t0:
        if df_mentah is not None:
            st.dataframe(df_mentah.head(200), width="stretch", hide_index=True)
        else:
            st.info("Pilih data terlebih dahulu.")
    with t1:
        if hasil is not None:
            st.dataframe(data.head(200), width="stretch", hide_index=True)
        else:
            st.info("Muncul setelah model dilatih.")
    with t2:
        if hasil is not None:
            dist = data["Label"].value_counts().reindex(KELAS, fill_value=0).reset_index()
            dist.columns = ["Label", "Jumlah"]
            fig = px.bar(dist, x="Label", y="Jumlah", color="Label", color_discrete_map=WARNA, text="Jumlah")
            fig.update_layout(showlegend=False)
            st.plotly_chart(grafik_dasar(fig, 249), width="stretch")
            if "N_i" in data.columns:
                seksi("Operasional pembentukan label", "list")
                st.dataframe(tabel_operasional(data, KELAS), width="stretch", hide_index=True)
        else:
            st.info("Muncul setelah model dilatih.")
    with t3:
        if hasil is not None:
            info = st.session_state["info_cleaning"]
            seksi("Ringkasan data cleaning", "file")
            st.dataframe(info["ringkasan"], width="stretch", hide_index=True)
            if not info["perbandingan"].empty:
                seksi("Perbandingan metode imputasi (MAE, makin kecil makin baik)", "flask")
                st.dataframe(info["perbandingan"].round(4), width="stretch", hide_index=True)
                seksi("Rincian penanganan nilai kosong", "list")
                st.dataframe(info["log_imputasi"], width="stretch", hide_index=True)
            else:
                st.info("Tidak ada nilai kosong yang perlu diimputasi pada data ini.")
            st.caption("Nilai outlier IQR dipertahankan.")
        else:
            st.info("Muncul setelah model dilatih.")


# ==================================================================
# HALAMAN 2: PREDIKSI
# ==================================================================
elif halaman == "Prediksi":
    judul("Prediksi", "Isi nilai sensor secara manual atau unggah banyak data sekaligus.")

    tab_manual, tab_massal = st.tabs([":material/edit_note: Input manual", ":material/upload_file: Unggah banyak data"])
    b = st.session_state["batas"]

    with tab_manual:
        with st.form("form_prediksi"):
            nilai_input = {}
            kolom_form = st.columns(2)
            for i, p in enumerate(FITUR):
                lo_d, hi_d, med = float(data[p].min()), float(data[p].max()), float(data[p].median())
                rentang = hi_d - lo_d
                nilai_input[p] = kolom_form[i % 2].number_input(
                    p, min_value=float(min(0.0, lo_d - rentang)), max_value=float(hi_d + max(rentang, 1.0)),
                    value=round(med, 2), step=0.1 if rentang <= 60 else 10.0, key=f"in_{p}",
                )
            kirim = st.form_submit_button("Prediksi sekarang", type="primary", width="stretch", icon=":material/bolt:")

        if kirim:
            x = pd.DataFrame([[nilai_input[p] for p in FITUR]], columns=FITUR)
            x_s = pd.DataFrame(hasil["scaler"].transform(x), columns=FITUR)
            pred = hasil["model"].predict(x_s)[0]
            proba = hasil["model"].predict_proba(x_s)[0]
            kelas_model = list(hasil["model"].classes_)

            keterangan = {
                "Baik": "Sebagian besar parameter memenuhi batas. Kondisi air aman.",
                "Sedang": "Sekitar separuh parameter memenuhi batas. Perlu dipantau.",
                "Buruk": "Hanya sedikit parameter yang memenuhi batas. Perlu tindakan.",
            }
            kiri, kanan = st.columns([1, 1.2], gap="large")
            with kiri:
                st.markdown(
                    f'<div class="hasil-prediksi" style="background:{WARNA[pred]}">'
                    f'<div class="ik">{ikon({"Baik": "check", "Sedang": "activity", "Buruk": "alert"}[pred], 34, "#fff", 1.7)}</div>'
                    f'<div class="judul">Hasil prediksi</div>'
                    f'<div class="kelas">{pred}</div>'
                    f'<div class="ket">{keterangan[pred]}</div></div>',
                    unsafe_allow_html=True,
                )
            with kanan:
                df_p = pd.DataFrame({"Kelas": kelas_model, "Peluang": proba})
                fig = px.bar(df_p, x="Peluang", y="Kelas", orientation="h", color="Kelas",
                             color_discrete_map=WARNA, text=df_p["Peluang"].map(lambda v: f"{v:.0%}"))
                fig.update_layout(showlegend=False, xaxis=dict(range=[0, 1], tickformat=".0%"),
                                  title="Peluang tiap kelas")
                st.plotly_chart(grafik_dasar(fig, 179), width="stretch")

            seksi("Pemeriksaan terhadap batas parameter", "list")
            aturan = []
            for p in FITUR:
                lo, hi = b[p]
                v = nilai_input[p]
                aturan.append((p, v, f"{lo:g} – {hi:g}", lo <= v <= hi))
            baris_html = "".join(
                f"<tr><td><b>{nm}</b></td><td>{nl:g}</td><td>{bt}</td><td>"
                + (f'<span class="st-ok">{ikon("check", 20)} Memenuhi</span>' if ok
                   else f'<span class="st-no">{ikon("cross", 20)} Di luar batas</span>')
                + "</td></tr>"
                for nm, nl, bt, ok in aturan
            )
            st.markdown(
                '<table class="tbl"><thead><tr><th>Parameter</th><th>Nilai</th><th>Batas</th><th>Status</th></tr></thead>'
                f"<tbody>{baris_html}</tbody></table>",
                unsafe_allow_html=True,
            )
            n_ok = sum(1 for *_, ok in aturan if ok)
            r_ok = n_ok / len(FITUR) * 100
            label_aturan = label_dari_r([n_ok], len(FITUR))[0]
            st.caption(
                f"Menurut aturan rule-based: N = {n_ok} dari {len(FITUR)} parameter memenuhi batas, "
                f"R = {r_ok:.0f}%, sehingga labelnya {label_aturan}. "
                f"Hasil di atas adalah prediksi model KNN dan dapat berbeda dari label aturan."
            )
        else:
            st.info("Isi nilai di atas, lalu tekan Prediksi sekarang.")

    with tab_massal:
        st.caption("Nama kolom di file bebas. Kolom dicocokkan otomatis dengan parameter model: " + ", ".join(FITUR) + ".")
        file = st.file_uploader("Unggah file Excel atau CSV", type=["xlsx", "xls", "csv"], key="massal")
        if file is not None:
            try:
                std = standarkan_kolom(baca_file(file.getvalue(), file.name))
                kolom_file = list(std.columns)
                # pencocokan otomatis: nama sama / jenis parameter sama / kolom angka yang tersisa
                numerik = deteksi_parameter(std)
                tebakan = {}
                for p in FITUR:
                    cocok = next((c for c in kolom_file if c not in tebakan.values()
                                  and (str(c).strip().lower() == p.lower()
                                       or (kenali_parameter(p) and kenali_parameter(c) == kenali_parameter(p)))), None)
                    tebakan[p] = cocok
                sisa = [c for c in numerik if c not in tebakan.values()]
                for p in FITUR:
                    if tebakan[p] is None and sisa:
                        tebakan[p] = sisa.pop(0)
                belum = [p for p in FITUR if tebakan[p] is None]
                if belum:
                    st.warning("Kolom untuk parameter berikut belum ditemukan: " + ", ".join(belum)
                               + ". Pilih manual di bagian di bawah.")
                peta_p = {}
                with st.expander("Lihat atau ubah pencocokan kolom", expanded=bool(belum)):
                    grid = st.columns(2)
                    for i, p in enumerate(FITUR):
                        idx = kolom_file.index(tebakan[p]) if tebakan[p] in kolom_file else 0
                        peta_p[p] = grid[i % 2].selectbox(
                            f"Kolom untuk {p}", kolom_file, index=idx, key=f"pm_{p}_{file.name}"
                        )
                if len(set(peta_p.values())) < len(peta_p):
                    st.error("Satu kolom tidak boleh dipakai untuk dua parameter sekaligus.")
                else:
                    angka = pd.DataFrame(
                        {
                            p: pd.to_numeric(
                                std[peta_p[p]].astype(str).str.strip().str.replace(",", ".", regex=False),
                                errors="coerce",
                            )
                            for p in FITUR
                        }
                    )
                    valid = angka.notna().all(axis=1)
                    df_in = std.copy()
                    df_in["Prediksi Kualitas Air"] = "Data tidak lengkap"
                    if valid.any():
                        x_s = pd.DataFrame(
                            hasil["scaler"].transform(angka[valid]), columns=FITUR, index=angka[valid].index
                        )
                        df_in.loc[valid, "Prediksi Kualitas Air"] = hasil["model"].predict(x_s)
                    dibuang = int((~valid).sum())
                    callout(f"<b>{int(valid.sum()):,}</b> data berhasil diprediksi."
                            + (f" {dibuang} baris bernilai kosong ditandai 'Data tidak lengkap'." if dibuang else ""),
                            "check", "mint")
                    ringkas = df_in["Prediksi Kualitas Air"].value_counts().reindex(KELAS, fill_value=0)
                    cols = st.columns(3)
                    for col, nm in zip(cols, KELAS):
                        with col:
                            kartu(f"{ringkas[nm]:,}", f"Data diprediksi {nm.lower()}", {"Baik": "check", "Sedang": "activity", "Buruk": "alert"}[nm], {"Baik": "mint", "Sedang": "navy", "Buruk": "coral"}[nm], f"Kualitas {nm}")
                    st.write("")
                    st.dataframe(df_in, width="stretch", hide_index=True)
                    st.download_button(
                        "Unduh hasil prediksi",
                        df_in.to_csv(index=False).encode("utf-8-sig"),
                        file_name="hasil_prediksi.csv", mime="text/csv", icon=":material/download:", type="primary",
                    )
            except Exception as e:  # noqa: BLE001
                st.error(f"File tidak bisa diproses: {e}")


# ==================================================================
# HALAMAN 3: HASIL KLASIFIKASI
# ==================================================================
elif halaman == "Hasil Klasifikasi":
    judul("Hasil Klasifikasi", "Perbandingan label aktual dan label prediksi pada data uji.")

    hu = hasil["hasil_uji"]
    benar = int(hu["Benar"].sum())
    c1, c2, c3 = st.columns(3)
    with c1:
        kartu(f"{len(hu):,}", "Jumlah data uji", "database", "navy", "Data uji")
    with c2:
        kartu(f"{benar:,}", "Sesuai label aktual", "check", "mint", "Prediksi benar")
    with c3:
        kartu(f"{len(hu) - benar:,}", "Berbeda dari label aktual", "cross", "coral", "Prediksi salah")

    st.write("")
    kiri, kanan = st.columns(2, gap="large")
    with kiri:
        aktual = hu["Label Aktual"].value_counts().reindex(KELAS, fill_value=0)
        pred = hu["Label Prediksi"].value_counts().reindex(KELAS, fill_value=0)
        df_b = pd.DataFrame({"Kelas": KELAS * 2, "Jumlah": list(aktual) + list(pred),
                             "Jenis": ["Aktual"] * 3 + ["Prediksi"] * 3})
        fig = px.bar(df_b, x="Kelas", y="Jumlah", color="Jenis", barmode="group",
                     color_discrete_map={"Aktual": "#262637", "Prediksi": "#F98870"},
                     text="Jumlah", title="Jumlah data per kelas")
        st.plotly_chart(grafik_dasar(fig), width="stretch")
    with kanan:
        fig = px.pie(values=pred.values, names=pred.index, hole=0.55, color=pred.index,
                     color_discrete_map=WARNA, title="Proporsi kelas hasil prediksi")
        st.plotly_chart(grafik_dasar(fig), width="stretch")

    seksi("Sebaran tiap parameter per kelas prediksi", "bars")
    st.caption(f"Data memiliki {len(FITUR)} parameter, jadi ada {len(FITUR)} grafik. Jumlahnya mengikuti parameter pada data.")
    kolom_g = st.columns(2)
    for i, p in enumerate(FITUR):
        fig = px.box(hu, x="Label Prediksi", y=p, color="Label Prediksi", color_discrete_map=WARNA,
                     category_orders={"Label Prediksi": KELAS}, title=p)
        fig.update_layout(showlegend=False, xaxis_title=None)
        with kolom_g[i % 2]:
            st.plotly_chart(grafik_dasar(fig, 240), width="stretch")

    seksi("Tabel hasil klasifikasi data uji", "list")
    f1, f2 = st.columns([2, 1])
    pilih_kelas = f1.multiselect("Tampilkan kelas prediksi", KELAS, default=KELAS)
    hanya_salah = f2.toggle("Hanya yang salah")
    tampil = hu[hu["Label Prediksi"].isin(pilih_kelas)]
    if hanya_salah:
        tampil = tampil[~tampil["Benar"]]
    tampil = tampil.assign(Benar=tampil["Benar"].map({True: "Benar", False: "Salah"}))
    st.dataframe(tampil, width="stretch", hide_index=True)
    st.download_button(
        "Unduh tabel hasil", tampil.to_csv(index=False).encode("utf-8-sig"),
        file_name="hasil_klasifikasi.csv", mime="text/csv", icon=":material/download:",
    )


# ==================================================================
# HALAMAN: SKENARIO DAN MODEL TERBAIK
# ==================================================================
elif halaman == "Skenario dan Model Terbaik":
    tp = hasil["tabel_peringkat"]
    ekstra = hasil["ekstra"]
    judul(
        "Skenario dan Model Terbaik",
        f"{len(tp)} konfigurasi diuji: rasio data, tanpa/dengan SMOTE, dan nilai K.",
    )

    # 1. Skenario pembagian data
    seksi("1. Skenario pembagian data", "layers")
    sp_info = ekstra["split"]
    cols = st.columns(len(sp_info))
    for col, (_, r) in zip(cols, sp_info.iterrows()):
        with col:
            kartu(r["Skenario"], f"Latih {r['Data Latih']:,} · Uji {r['Data Uji']:,} · SMOTE {r['SMOTE Tersedia'].lower()}",
                  "pie", ["navy", "mint", "coral"][list(sp_info["Skenario"]).index(r["Skenario"]) % 3], "Rasio latih:uji")
    st.caption("Nilai K yang diuji: " + ", ".join(map(str, DAFTAR_K))
               + ". Semua pembagian memakai stratified split dengan random state 42.")

    # 2. Grafik hasil skenario
    seksi("2. Grafik hasil skenario", "trend")
    g1, g2, g3, g4 = st.tabs(
        [":material/show_chart: F1-score validasi silang", ":material/ssid_chart: Accuracy data uji",
         ":material/grid_on: Heatmap konfigurasi", ":material/bar_chart: Distribusi kelas SMOTE"]
    )
    warna_sampling = {"Tanpa SMOTE": "#262637", "Dengan SMOTE": "#F98870"}
    urut_skenario = [k for k in SKENARIO if k in set(tp["Skenario"])]
    with g1:
        d = tp.sort_values("K").assign(**{"F1-score CV (%)": lambda x: x["CV F1-Score Macro Mean"] * 100})
        fig = px.line(
            d, x="K", y="F1-score CV (%)", color="Metode Sampling", facet_col="Skenario",
            markers=True, color_discrete_map=warna_sampling,
            category_orders={"Skenario": urut_skenario},
        )
        fig.update_xaxes(tickvals=DAFTAR_K)
        st.plotly_chart(grafik_dasar(fig, 296), width="stretch")
    with g2:
        d = tp.sort_values("K").assign(**{"Accuracy data uji (%)": lambda x: x["Accuracy"] * 100})
        fig = px.line(
            d, x="K", y="Accuracy data uji (%)", color="Metode Sampling", facet_col="Skenario",
            markers=True, color_discrete_map=warna_sampling,
            category_orders={"Skenario": urut_skenario},
        )
        fig.update_xaxes(tickvals=DAFTAR_K)
        st.plotly_chart(grafik_dasar(fig, 296), width="stretch")
    with g3:
        tp2 = tp.assign(Konfigurasi=tp["Skenario"] + " · " + tp["Metode Sampling"])
        pivot = tp2.pivot_table(index="Konfigurasi", columns="K", values="CV F1-Score Macro Mean") * 100
        fig = px.imshow(
            pivot.round(2), text_auto=True, aspect="auto", color_continuous_scale="Teal",
            labels=dict(x="Nilai K", y="", color="F1 CV (%)"),
            title="F1-score validasi silang tiap konfigurasi (%)",
        )
        st.plotly_chart(grafik_dasar(fig, 296), width="stretch")
    with g4:
        dist = ekstra["dist"]
        fig = px.bar(
            dist, x="Kelas", y="Jumlah", color="Tahap", facet_col="Skenario", barmode="group",
            color_discrete_map={"Sebelum SMOTE": "#262637", "Sesudah SMOTE": "#9AE19A"},
            category_orders={"Kelas": KELAS, "Skenario": urut_skenario}, text="Jumlah",
            title="Distribusi kelas data latih",
        )
        st.plotly_chart(grafik_dasar(fig, 296), width="stretch")

    # 3. Tabel model terbaik
    seksi("3. Tabel model " + ("terbaik" if hasil["otomatis"] else "terpilih"), "award")
    pilih = tp[
        (tp["Skenario"] == hasil["skenario"])
        & (tp["Metode Sampling"] == hasil["sampling"])
        & (tp["K"] == hasil["k"])
    ]
    if not pilih.empty:
        r = pilih.iloc[0]
        ringkas = pd.DataFrame(
            {
                "Komponen": [
                    "Peringkat", "Rasio latih:uji", "Metode sampling", "Nilai K",
                    "CV Accuracy (%)", "CV F1-Score Macro (%)", "CV F1-Score SD (%)",
                    "Accuracy uji (%)", "Precision uji (%)", "Recall uji (%)", "F1-Score uji (%)",
                ],
                "Nilai": [
                    int(r["Peringkat"]), r["Skenario"], r["Metode Sampling"], int(r["K"]),
                    round(r["CV Accuracy Mean"] * 100, 2), round(r["CV F1-Score Macro Mean"] * 100, 2),
                    round(r["CV F1-Score Macro SD"] * 100, 2), round(r["Accuracy"] * 100, 2),
                    round(r["Precision Macro"] * 100, 2), round(r["Recall Macro"] * 100, 2),
                    round(r["F1-Score Macro"] * 100, 2),
                ],
            }
        ).astype({"Nilai": str})
        st.dataframe(ringkas, width="stretch", hide_index=True)
    else:
        st.info("Konfigurasi yang dipilih tidak punya hasil validasi silang.")
    if hasil["otomatis"]:
        st.caption("Dipilih dari F1-score macro validasi silang tertinggi, lalu accuracy validasi silang. "
                   "Metrik data uji tidak dipakai untuk memilih.")

    seksi("Peringkat seluruh konfigurasi", "list")
    tampil = tp.copy()
    kolom_pct = [c for c in tampil.columns if c not in ("Peringkat", "Skenario", "Metode Sampling", "K")]
    tampil[kolom_pct] = (tampil[kolom_pct] * 100).round(2)
    st.dataframe(tampil, width="stretch", hide_index=True)

    # 4. Grafik peringkat PFI
    seksi("4. Peringkat fitur (PFI) pada model ini", "bars")
    st.plotly_chart(grafik_peringkat_pfi(hasil["pfi"], FITUR, 265), width="stretch")
    st.caption("Rincian lengkap ada di menu Hasil PFI.")


# ==================================================================
# HALAMAN 4: EVALUASI MODEL KNN
# ==================================================================
elif halaman == "Evaluasi Model KNN":
    judul(
        "Evaluasi Model KNN",
        f"K = {hasil['k']} · Rasio {hasil['skenario']} · {hasil['sampling']} · "
        f"{hasil['n_uji']} data uji",
    )

    m = hasil["metrik"]
    cols = st.columns(4)
    for col, (nama, nilai) in zip(cols, m.items()):
        with col:
            kartu(persen(nilai), "Rata-rata macro" if nama != "Accuracy" else "Seluruh data uji",
                  {"Accuracy": "target", "Precision": "check", "Recall": "activity", "F1-Score": "award"}[nama],
                  {"Accuracy": "navy", "Precision": "mint", "Recall": "coral", "F1-Score": "navy"}[nama], nama)

    st.write("")
    kiri, kanan = st.columns([1, 1], gap="large")
    with kiri:
        fig = px.imshow(
            hasil["cm"], x=KELAS, y=KELAS, text_auto=True,
            color_continuous_scale="Teal", aspect="auto",
            labels=dict(x="Label prediksi", y="Label aktual", color="Jumlah"),
            title="Confusion matrix",
        )
        st.plotly_chart(grafik_dasar(fig, 327), width="stretch")
    with kanan:
        lap = hasil["laporan"].loc[KELAS, ["precision", "recall", "f1-score"]].reset_index()
        lap = lap.rename(columns={"index": "Kelas"}).melt("Kelas", var_name="Metrik", value_name="Nilai")
        fig = px.bar(lap, x="Kelas", y="Nilai", color="Metrik", barmode="group",
                     color_discrete_sequence=["#262637", "#F98870", "#9AE19A"],
                     title="Precision, recall, dan F1-score per kelas")
        fig.update_yaxes(range=[0, 1.05], tickformat=".0%")
        st.plotly_chart(grafik_dasar(fig, 327), width="stretch")

    seksi("Classification report", "file")
    tabel = hasil["laporan"].copy()
    tabel["support"] = tabel["support"].astype(int)
    st.dataframe(
        tabel.round(4).rename(columns={"precision": "Precision", "recall": "Recall",
                                        "f1-score": "F1-Score", "support": "Jumlah data"}),
        width="stretch",
    )


# ==================================================================
# HALAMAN 5: HASIL PFI
# ==================================================================
elif halaman == "Hasil PFI":
    judul(
        "Hasil PFI",
        f"Nilai PFI = accuracy awal − rata-rata accuracy setelah fitur diacak "
        f"({hasil['jumlah_ulang']} kali pengulangan).",
    )

    pfi = hasil["pfi"]
    teratas = pfi.iloc[0]
    callout(
        f"Fitur paling berpengaruh adalah <b>{teratas['Fitur']}</b>. "
        f"Accuracy turun {teratas['Nilai PFI'] * 100:.2f} poin saat nilainya diacak.",
        "award", "mint",
    )

    cols = st.columns(len(pfi))
    for col, (_, r) in zip(cols, pfi.iterrows()):
        with col:
            ik_fitur = {"Suhu (°C)": "thermo", "pH": "flask", "TDS": "droplet", "Kekeruhan": "activity"}.get(kenali_parameter(r["Fitur"]), "bars")
            kartu(f"{r['Nilai PFI'] * 100:.2f}%", f"Peringkat {int(r['Ranking'])}", ik_fitur,
                  ["coral", "navy", "mint", "navy"][(int(r["Ranking"]) - 1) % 4], r["Fitur"])

    st.write("")
    kiri, kanan = st.columns([1.2, 1], gap="large")
    with kiri:
        st.plotly_chart(grafik_peringkat_pfi(pfi, FITUR, 296), width="stretch")
    with kanan:
        det = hasil["pfi_detail"]
        fig = px.box(det, x="Fitur", y="Accuracy Permutasi", color="Fitur",
                     color_discrete_map=warna_fitur(FITUR), title="Sebaran accuracy setelah permutasi")
        fig.add_hline(y=teratas["Reference Accuracy"], line_dash="dash", line_color="#262637",
                      annotation_text="Accuracy awal")
        fig.update_layout(showlegend=False)
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(grafik_dasar(fig, 296), width="stretch")

    seksi("Tabel ranking PFI", "list")
    tampil = pfi.copy()
    for k in ["Reference Accuracy", "Rata-rata Accuracy Permutasi", "Nilai PFI"]:
        tampil[k] = (tampil[k] * 100).round(2)
    tampil = tampil.rename(columns={
        "Reference Accuracy": "Accuracy awal (%)",
        "Rata-rata Accuracy Permutasi": "Rata-rata accuracy permutasi (%)",
        "Nilai PFI": "Nilai PFI (poin %)",
    })
    st.dataframe(tampil, width="stretch", hide_index=True)

    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as w:
        tampil.to_excel(w, sheet_name="Ranking PFI", index=False)
        hasil["pfi_detail"].to_excel(w, sheet_name="Detail Permutasi", index=False)
    st.download_button(
        "Unduh hasil PFI (Excel)", buf.getvalue(), file_name="Hasil_Ranking_PFI.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        icon=":material/download:",
    )
