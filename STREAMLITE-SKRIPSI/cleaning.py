"""Data cleaning: duplikat, tipe data, anomali, validasi sesi, imputasi (mengikuti notebook)."""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from config import BATAS_ANOMALI, KOLOM_WAKTU
from data_io import kenali_parameter, standarkan_kolom


def kolom_wajib(fitur):
    return ["Tanggal", "Sesi", KOLOM_WAKTU] + list(fitur)


def normalisasi_sesi(nilai):
    if pd.isna(nilai):
        return np.nan
    bagian = str(nilai).strip().split(":")
    if len(bagian) >= 2:
        try:
            return f"{int(bagian[0]):02d}:{int(bagian[1]):02d}"
        except ValueError:
            return str(nilai).strip()
    return str(nilai).strip()


def bandingkan_imputasi(df_uji, fitur, jumlah_pengulangan=30, proporsi_uji=0.20, k_knn=5):
    """Median vs interpolasi berbasis waktu vs KNN Imputer; dinilai dengan MAE."""
    fitur = list(fitur)
    grup = [
        np.asarray(idx, dtype=int)
        for idx in df_uji.groupby(["Tanggal", "Sesi"], sort=False, dropna=False).indices.values()
    ]
    hasil = []
    for kolom in fitur:
        mae_med, mae_int, mae_knn, n_uji = [], [], [], []
        nilai_asli = df_uji[kolom].to_numpy(dtype=float)

        kandidat = []
        for idx_grup in grup:
            for urutan in range(1, len(idx_grup) - 1):
                pos = idx_grup[urutan]
                if (
                    np.isfinite(nilai_asli[pos])
                    and np.isfinite(nilai_asli[idx_grup[urutan - 1]])
                    and np.isfinite(nilai_asli[idx_grup[urutan + 1]])
                ):
                    kandidat.append(pos)

        for seed in range(jumlah_pengulangan):
            rng = np.random.default_rng(seed)
            if len(kandidat) < 5:
                continue
            jumlah_mask = max(1, int(round(len(kandidat) * proporsi_uji)))
            posisi_uji = np.sort(
                rng.choice(kandidat, size=min(jumlah_mask, len(kandidat)), replace=False)
            )

            masked = df_uji[fitur].copy()
            masked.loc[df_uji.index[posisi_uji], kolom] = np.nan
            aktual = nilai_asli[posisi_uji]

            # A. median
            pred_med = np.full(len(posisi_uji), masked[kolom].median())

            # B. interpolasi berbasis waktu aktual di dalam sesi
            seri_all = pd.Series(masked[kolom].to_numpy(dtype=float), index=df_uji.index)
            for idx_grup in grup:
                idx_asli = df_uji.index[idx_grup]
                waktu = pd.DatetimeIndex(df_uji.loc[idx_asli, KOLOM_WAKTU])
                bagian = pd.Series(seri_all.loc[idx_asli].to_numpy(dtype=float), index=waktu)
                seri_all.loc[idx_asli] = bagian.interpolate(
                    method="time", limit_area="inside"
                ).to_numpy()
            pred_int = seri_all.loc[df_uji.index[posisi_uji]].to_numpy(dtype=float)

            # C. KNN Imputer dengan standardisasi
            sc = StandardScaler()
            scaled = sc.fit_transform(masked[fitur])
            knn_scaled = KNNImputer(n_neighbors=k_knn, weights="distance").fit_transform(scaled)
            pred_knn = sc.inverse_transform(knn_scaled)[posisi_uji, fitur.index(kolom)]

            valid = (
                np.isfinite(aktual) & np.isfinite(pred_med)
                & np.isfinite(pred_int) & np.isfinite(pred_knn)
            )
            if valid.sum() == 0:
                continue
            mae_med.append(mean_absolute_error(aktual[valid], pred_med[valid]))
            mae_int.append(mean_absolute_error(aktual[valid], pred_int[valid]))
            mae_knn.append(mean_absolute_error(aktual[valid], pred_knn[valid]))
            n_uji.append(int(valid.sum()))

        hasil.append(
            {
                "Parameter": kolom,
                "MAE Median": np.mean(mae_med) if mae_med else np.nan,
                "MAE Interpolasi": np.mean(mae_int) if mae_int else np.nan,
                "MAE KNN Imputation": np.mean(mae_knn) if mae_knn else np.nan,
                "Rata-rata Posisi Uji Sama": round(np.mean(n_uji), 1) if n_uji else 0,
                "Pengulangan Berhasil": len(mae_knn),
            }
        )
    return pd.DataFrame(hasil)


def interpolasi_dalam_sesi(data, kolom):
    """Interpolasi waktu hanya untuk nilai kosong yang diapit data valid (tanpa ekstrapolasi)."""
    hasil_kolom = data[kolom].copy()
    status = {}
    for _, indeks in data.groupby(["Tanggal", "Sesi"], sort=False, dropna=False).groups.items():
        bagian = data.loc[list(indeks), [KOLOM_WAKTU, kolom]].sort_values(KOLOM_WAKTU)
        seri = pd.Series(
            bagian[kolom].to_numpy(dtype=float), index=pd.DatetimeIndex(bagian[KOLOM_WAKTU])
        )
        seri_interp = seri.interpolate(method="time", limit_area="inside")
        for idx, lama, baru in zip(
            bagian.index, bagian[kolom].to_numpy(dtype=float), seri_interp.to_numpy()
        ):
            if pd.isna(lama):
                if np.isfinite(baru):
                    hasil_kolom.loc[idx] = baru
                    status[idx] = "Interpolasi (diapit data valid)"
                else:
                    status[idx] = "Tidak dapat diinterpolasi (awal/akhir sesi)"
    return hasil_kolom, status


def bersihkan_data_skripsi(df_mentah, fitur):
    """Mengembalikan (df_cleaning, info). Tahapan sama dengan notebook."""
    fitur = list(fitur)
    df = standarkan_kolom(df_mentah.copy())
    hilang = [k for k in kolom_wajib(fitur) if k not in df.columns]
    if hilang:
        raise ValueError(
            "Kolom berikut tidak ditemukan: " + ", ".join(hilang)
            + ". Data mentah harus memiliki kolom Tanggal, Sesi, Waktu Aktual, dan parameter: "
            + ", ".join(fitur) + "."
        )

    jumlah_awal = len(df)

    # 2. Duplikat identik
    jumlah_duplikat = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    # 3. Tipe data
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    df[KOLOM_WAKTU] = pd.to_datetime(df[KOLOM_WAKTU], errors="coerce")
    for kolom in fitur:
        if kolom == "pH" or df[kolom].dtype == object:
            df[kolom] = df[kolom].astype(str).str.strip().str.replace(",", ".", regex=False)
        df[kolom] = pd.to_numeric(df[kolom], errors="coerce")

    # 5. Anomali sensor menjadi NaN (termasuk nilai tak hingga)
    jumlah_anomali = int(np.isinf(df[fitur].to_numpy(dtype=float)).sum())
    df[fitur] = df[fitur].replace([np.inf, -np.inf], np.nan)
    kosong_total = [p for p in fitur if df[p].notna().sum() == 0]
    if kosong_total:
        raise ValueError(
            "Parameter berikut tidak memiliki nilai angka yang valid: " + ", ".join(kosong_total)
            + ". Hapus dari pilihan parameter lalu coba lagi."
        )
    for kolom in fitur:
        jenis = kenali_parameter(kolom)
        if jenis not in BATAS_ANOMALI:
            continue
        bawah, atas = BATAS_ANOMALI[jenis]
        if bawah is not None:
            m = df[kolom] < bawah
            jumlah_anomali += int(m.sum())
            df.loc[m, kolom] = np.nan
        if atas is not None:
            m = df[kolom] > atas
            jumlah_anomali += int(m.sum())
            df.loc[m, kolom] = np.nan

    # 6. Sesi, tanggal, dan waktu aktual
    df["Sesi"] = df["Sesi"].apply(normalisasi_sesi)
    sesi_tak_dikenal = df["Sesi"].isna()
    tanggal_invalid = df["Tanggal"].isna()
    waktu_invalid = df[KOLOM_WAKTU].isna()
    n_sesi_tak_dikenal = int(sesi_tak_dikenal.sum())
    n_tanggal_invalid = int(tanggal_invalid.sum())
    n_waktu_invalid = int(waktu_invalid.sum())
    df = df[~(sesi_tak_dikenal | tanggal_invalid | waktu_invalid)].copy()

    df = df.sort_values(["Tanggal", "Sesi", KOLOM_WAKTU]).copy()

    # 7A. Satu timestamp hanya sekali per tanggal-sesi
    dup_ts = df.duplicated(subset=["Tanggal", "Sesi", KOLOM_WAKTU], keep="first")
    n_dup_ts = int(dup_ts.sum())
    df = df[~dup_ts].copy()

    # 8. Baris dengan semua parameter kosong
    semua_kosong = df[fitur].isna().all(axis=1)
    n_semua_kosong = int(semua_kosong.sum())
    df = df[~semua_kosong].copy()

    if len(df) < 20:
        raise ValueError("Data yang valid terlalu sedikit (kurang dari 20 baris) untuk dilatih.")

    # Imputasi
    df_sebelum = df.copy()
    n_baris_missing = int(df_sebelum[fitur].isna().any(axis=1).sum())
    tabel_banding = pd.DataFrame()
    log_imputasi = pd.DataFrame()
    df_hasil = df_sebelum.copy()

    if df_sebelum[fitur].isna().any().any():
        tabel_banding = bandingkan_imputasi(df_sebelum, fitur)

        metode_alt = {}
        for _, b in tabel_banding.iterrows():
            kandidat = {"knn": b["MAE KNN Imputation"], "median": b["MAE Median"]}
            valid = {n: v for n, v in kandidat.items() if pd.notna(v)}
            metode_alt[b["Parameter"]] = min(valid, key=valid.get) if valid else "median"

        sc = StandardScaler()
        knn_scaled = KNNImputer(n_neighbors=5, weights="distance").fit_transform(
            sc.fit_transform(df_sebelum[fitur])
        )
        data_knn = pd.DataFrame(
            sc.inverse_transform(knn_scaled), columns=fitur, index=df_sebelum.index
        )

        catatan = []
        for kolom in fitur:
            missing_awal = df_hasil[kolom].isna()
            if int(missing_awal.sum()) == 0:
                continue
            hasil_interp, status_interp = interpolasi_dalam_sesi(df_hasil, kolom)
            df_hasil[kolom] = hasil_interp
            for idx in df_hasil.index[missing_awal]:
                if status_interp.get(idx) == "Interpolasi (diapit data valid)":
                    metode = "Interpolasi berbasis Waktu Aktual"
                else:
                    metode = metode_alt[kolom]
                    nilai = (
                        data_knn.loc[idx, kolom] if metode == "knn"
                        else df_sebelum[kolom].median()
                    )
                    if pd.isna(df_hasil.loc[idx, kolom]):
                        df_hasil.loc[idx, kolom] = nilai
                catatan.append(
                    {
                        "Parameter": kolom,
                        "Kategori": status_interp.get(
                            idx, "Tidak dapat diinterpolasi (awal/akhir sesi)"
                        ),
                        "Metode Diterapkan": metode,
                    }
                )
        log_imputasi = (
            pd.DataFrame(catatan)
            .groupby(["Parameter", "Kategori", "Metode Diterapkan"])
            .size()
            .reset_index(name="Jumlah Nilai")
        )

    if df_hasil[fitur].isna().any().any():
        raise ValueError("Masih ada nilai kosong setelah imputasi. Periksa data sumber.")
    kolom_simpan = ["Tanggal", "Sesi", KOLOM_WAKTU] + fitur + (
        ["Label"] if "Label" in df_hasil.columns else []
    )
    df_hasil = df_hasil[kolom_simpan]

    ringkasan = pd.DataFrame(
        {
            "Tahapan": [
                "Jumlah data awal",
                "Duplikat identik dihapus",
                "Nilai anomali sensor dijadikan kosong",
                "Tanggal tidak terbaca (dibuang)",
                "Waktu Aktual tidak terbaca (dibuang)",
                "Sesi kosong (dibuang)",
                "Timestamp ganda dalam sesi (dibuang)",
                "Baris semua parameter kosong (dibuang)",
                "Baris dengan parameter kosong sebelum imputasi",
                "Jumlah data akhir",
            ],
            "Jumlah": [
                jumlah_awal, jumlah_duplikat, jumlah_anomali, n_tanggal_invalid,
                n_waktu_invalid, n_sesi_tak_dikenal, n_dup_ts, n_semua_kosong,
                n_baris_missing, len(df_hasil),
            ],
        }
    )
    info = {"ringkasan": ringkasan, "perbandingan": tabel_banding, "log_imputasi": log_imputasi}
    return df_hasil, info
