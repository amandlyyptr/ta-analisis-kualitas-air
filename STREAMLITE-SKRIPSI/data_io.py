"""Pembacaan file, deteksi struktur kolom otomatis, dan data contoh."""

import io
import re
import warnings

import numpy as np
import pandas as pd
import streamlit as st

from config import (
    ALIAS, FITUR_DEFAULT, KATA_KUNCI, KENALI, KOLOM_META, KOLOM_WAKTU, SESI_DIIZINKAN,
)


def standarkan_kolom(df):
    peta = {}
    for kolom in df.columns:
        kunci = str(kolom).strip().lower()
        for baku, daftar in ALIAS.items():
            if kunci == baku.lower() or kunci in daftar:
                peta[kolom] = baku
    return df.rename(columns=peta)


def kenali_parameter(nama):
    """Mengenali jenis parameter dari nama kolomnya (mis. 'temp air' -> Suhu). None jika tidak dikenal."""
    if nama in FITUR_DEFAULT:
        return nama
    token = re.findall(r"[a-z0-9]+", str(nama).lower())
    for baku, kata in KENALI.items():
        for t in token:
            if t in kata or any(len(k) > 3 and t.startswith(k) for k in kata):
                return baku
    return None


def _ke_datetime(seri):
    """Mengembalikan seri waktu jika isi kolom berupa tanggal/waktu, selain itu None."""
    if pd.api.types.is_datetime64_any_dtype(seri):
        return pd.to_datetime(seri, errors="coerce")
    if pd.api.types.is_numeric_dtype(seri):
        return None
    teks = seri.astype(str).str.strip()
    angka = pd.to_numeric(teks.str.replace(",", ".", regex=False), errors="coerce")
    if angka.notna().mean() >= 0.8:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt = pd.to_datetime(teks, errors="coerce")
    return dt if dt.notna().mean() >= 0.8 else None


def tebak_kolom(kolom, peran, kecuali=()):
    """Menebak kolom berdasarkan kata kunci pada nama kolom."""
    for c in kolom:
        nama = str(c).strip().lower()
        if c not in kecuali and any(k in nama for k in KATA_KUNCI[peran]):
            return c
    return None


def deteksi_parameter(df, kecuali=()):
    """Kolom berisi angka (di luar kolom waktu/sesi/label dan nomor urut) dianggap parameter."""
    d = standarkan_kolom(df)
    baku = [p for p in FITUR_DEFAULT if p in d.columns and p not in kecuali]
    lain = []
    for c in d.columns:
        kunci = str(c).strip().lower()
        if c in kecuali or c in baku or c in KOLOM_META:
            continue
        if kunci in {"no", "no.", "nomor", "id", "index"} or kunci.startswith("unnamed"):
            continue
        teks = d[c].astype(str).str.strip().str.replace(",", ".", regex=False)
        angka = pd.to_numeric(teks, errors="coerce").replace([np.inf, -np.inf], np.nan)
        if angka.notna().mean() >= 0.5:
            lain.append(c)
    return baku + lain


def deteksi_struktur(df):
    """Mendeteksi otomatis kolom waktu, tanggal, sesi, label, dan parameter dari nama dan isi kolom."""
    d = standarkan_kolom(df)
    semua = list(d.columns)
    dt = {c: v for c in semua if (v := _ke_datetime(d[c])) is not None}

    def punya_jam(v):
        v = v.dropna()
        return len(v) > 0 and bool((v != v.dt.normalize()).any())

    def kandidat_waktu(c):  # kolom dengan sedikit nilai unik (mis. 07:00/12:00/17:00) adalah sesi
        return punya_jam(dt[c]) and d[c].nunique() > 6

    waktu = next((c for c in dt if tebak_kolom([c], "waktu") is not None and kandidat_waktu(c)), None)
    if waktu is None:
        waktu = next((c for c in dt if kandidat_waktu(c)), None)
    tanggal = next(
        (c for c in dt if c != waktu and (tebak_kolom([c], "tanggal") is not None or not punya_jam(dt[c]))), None
    )
    pakai = [x for x in (waktu, tanggal) if x is not None]

    label = tebak_kolom(semua, "label", kecuali=pakai)
    if label is None:
        label = next(
            (c for c in semua if c not in pakai and d[c].dtype == object and d[c].notna().any()
             and set(d[c].dropna().astype(str).str.strip().str.lower()) <= {"baik", "sedang", "buruk"}), None
        )
    pakai2 = pakai + ([label] if label is not None else [])
    sesi = tebak_kolom(semua, "sesi", kecuali=pakai2)
    if sesi is None:
        sesi = next(
            (c for c in semua if c not in pakai2 and not pd.api.types.is_numeric_dtype(d[c])
             and 1 < d[c].nunique() <= 6), None
        )
    terpakai = pakai2 + ([sesi] if sesi is not None else [])
    return {
        "waktu": waktu, "tanggal": tanggal, "sesi": sesi, "label": label,
        "parameter": deteksi_parameter(d, kecuali=terpakai),
    }


@st.cache_data(show_spinner=False)
def baca_file(isi_bytes, nama):
    if nama.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(isi_bytes))
    return pd.read_csv(io.BytesIO(isi_bytes))


def buat_data_contoh(hari=14, seed=7):
    """Data contoh sintetis (3 sesi per hari, 30 pembacaan per sesi, interval 30 detik)."""
    rng = np.random.default_rng(seed)
    baris = []
    tanggal0 = pd.Timestamp("2026-09-01")
    for d in range(hari):
        tanggal = tanggal0 + pd.Timedelta(days=d)
        for sesi in SESI_DIIZINKAN:
            b_suhu = rng.normal(27.5, 3.0)
            b_ph = rng.normal(7.2, 1.0)
            b_tds = rng.gamma(4.0, 250)
            b_kek = rng.gamma(2.0, 30)
            mulai = pd.Timestamp(f"{tanggal.date()} {sesi}:00") + pd.Timedelta(
                seconds=int(rng.integers(0, 120))
            )
            for i in range(30):
                waktu = mulai + pd.Timedelta(seconds=30 * i + int(rng.integers(-2, 3)))
                baris.append(
                    {
                        "Tanggal": tanggal,
                        "Sesi": sesi,
                        KOLOM_WAKTU: waktu,
                        "Suhu (°C)": round(float(np.clip(b_suhu + rng.normal(0, 0.15), 15, 40)), 2),
                        "pH": round(float(np.clip(b_ph + rng.normal(0, 0.05), 3, 12)), 2),
                        "TDS": round(float(np.clip(b_tds + rng.normal(0, 12), 20, 3000)), 1),
                        "Kekeruhan": round(float(np.clip(b_kek + rng.normal(0, 2), 0.5, 300)), 1),
                    }
                )
    df = pd.DataFrame(baris)
    for kolom in FITUR_DEFAULT:  # sebagian kecil nilai dikosongkan agar tahap imputasi terlihat
        df.loc[rng.random(len(df)) < 0.03, kolom] = np.nan
    return df
