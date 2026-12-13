"""Pembentukan label target secara rule-based (naskah 3.6.4).

Alur:  Tabel 3.6 (batas parameter)
       -> I(x)  : 1 jika nilai parameter memenuhi batas, 0 jika di luar batas
       -> N_i   : jumlah parameter yang memenuhi batas        (Persamaan 3.1)
       -> R_i   : (N_i / jumlah parameter) x 100%             (Persamaan 3.2)
       -> Label : Baik / Sedang / Buruk dari R_i              (Persamaan 3.3, Tabel 3.7)

Dengan 4 parameter:  N = 3-4 -> R = 75-100% -> Baik
                     N = 2   -> R = 50%     -> Sedang
                     N = 0-1 -> R = 0-25%   -> Buruk
"""

import numpy as np
import pandas as pd


def ambang_label(jumlah_parameter):
    """Jumlah minimal parameter memenuhi batas untuk kelas Baik dan Sedang.
    Memakai aritmetika bilangan bulat agar tidak ada galat pembulatan."""
    baik = -(-75 * jumlah_parameter // 100)      # pembulatan ke atas
    sedang = -(-50 * jumlah_parameter // 100)
    return int(baik), int(sedang)


def label_dari_r(n_i, jumlah_parameter):
    """Persamaan (3.3): Baik jika R >= 75%, Sedang jika 50% <= R < 75%, Buruk jika R < 50%."""
    n_i = np.asarray(n_i)
    return np.where(
        n_i * 100 >= 75 * jumlah_parameter, "Baik",
        np.where(n_i * 100 >= 50 * jumlah_parameter, "Sedang", "Buruk"),
    )


def hitung_label(df, batas, fitur):
    """batas = {parameter: (batas_bawah, batas_atas)}.
    Mengembalikan DataFrame kolom N_i, R_i, Label (indeks sama dengan df)."""
    fitur = list(fitur)
    indikator = pd.DataFrame(
        {p: df[p].between(batas[p][0], batas[p][1]).astype(int) for p in fitur}, index=df.index
    )
    n_i = indikator.sum(axis=1)
    hasil = pd.DataFrame(index=df.index)
    hasil["N_i"] = n_i.astype(int)
    hasil["R_i"] = n_i / len(fitur) * 100
    hasil["Label"] = label_dari_r(n_i.to_numpy(), len(fitur))
    return hasil


def tabel_operasional(data, kelas):
    """Tabel 3.7 versi data: rentang N_i, R_i, label, dan jumlah data tiap kelas."""
    op = (
        data.groupby("Label")
        .agg(N_min=("N_i", "min"), N_maks=("N_i", "max"),
             R_min=("R_i", "min"), R_maks=("R_i", "max"), Jumlah_Data=("Label", "size"))
        .reindex(kelas).rename_axis("Label").dropna().reset_index()
    )
    op["Jumlah Parameter Memenuhi Batas"] = op.apply(
        lambda r: f"{int(r.N_min)}" if r.N_min == r.N_maks else f"{int(r.N_min)}-{int(r.N_maks)}", axis=1)
    op["Persentase Kepatuhan"] = op.apply(
        lambda r: f"{r.R_min:.0f}%" if r.R_min == r.R_maks else f"{r.R_min:.0f}-{r.R_maks:.0f}%", axis=1)
    op["Jumlah Data"] = op["Jumlah_Data"].astype(int)
    return op[["Jumlah Parameter Memenuhi Batas", "Persentase Kepatuhan", "Label", "Jumlah Data"]]
