"""Merangkai seluruh tahap: cleaning -> pelabelan -> KNN -> PFI."""

from config import KELAS
from cleaning import bersihkan_data_skripsi
from knn_model import latih_model
from pelabelan import hitung_label


def jalankan_pipeline(df_mentah, batas, sumber_label, otomatis, skenario,
                      pakai_smote, k, ulang, fitur):
    """Mengembalikan dict {data, hasil, info}. Tidak menyentuh session_state."""
    fitur = list(fitur)

    # 1. Data cleaning
    df_bersih, info = bersihkan_data_skripsi(df_mentah, fitur)
    data = df_bersih.copy()

    # 2. Pembentukan label target
    if sumber_label == "Kolom Label dari file" and "Label" in data.columns:
        data["Label"] = data["Label"].astype(str).str.strip().str.capitalize()
        data = data[data["Label"].isin(KELAS)].reset_index(drop=True)
    else:
        hitung = hitung_label(data, batas, fitur)
        data["N_i"] = hitung["N_i"]
        data["R_i"] = hitung["R_i"]
        data["Label"] = hitung["Label"]
    if data["Label"].nunique() < 2:
        raise ValueError(
            f"Seluruh data masuk satu kelas ({data['Label'].iloc[0]}), sehingga model tidak bisa dilatih. "
            "Periksa batas bawah dan batas atas tiap parameter agar sebagian data berada di luar rentang."
        )

    # 3. Pemodelan KNN dan PFI (X hanya memakai kolom fitur; N_i dan R_i tidak ikut)
    hasil = latih_model(data, fitur, otomatis, skenario, pakai_smote, k, ulang)
    return {"data": data, "hasil": hasil, "info": info}
