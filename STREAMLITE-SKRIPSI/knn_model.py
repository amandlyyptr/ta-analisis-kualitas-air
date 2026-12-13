"""Pemodelan KNN: pembagian data, standardisasi, SMOTE, validasi silang, evaluasi."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from config import DAFTAR_K, KELAS, SKENARIO
from pfi import hitung_pfi

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline
    ADA_SMOTE = True
except ImportError:  # aplikasi tetap jalan tanpa SMOTE
    from sklearn.pipeline import Pipeline
    ADA_SMOTE = False


def siapkan_split(X, y, rasio_uji, fitur, seed=42):
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=rasio_uji, random_state=seed, stratify=y
    )
    scaler = StandardScaler()
    X_tr_s = pd.DataFrame(scaler.fit_transform(X_tr), columns=fitur, index=X_tr.index)
    X_te_s = pd.DataFrame(scaler.transform(X_te), columns=fitur, index=X_te.index)
    return {
        "X_tr_raw": X_tr, "y_tr": y_tr, "X_te_raw": X_te, "y_te": y_te,
        "X_tr_s": X_tr_s, "X_te_s": X_te_s, "scaler": scaler,
    }


def terapkan_smote(X_tr_s, y_tr, fitur):
    """SMOTE standar k_neighbors=5 membutuhkan minimal 6 sampel per kelas."""
    if not ADA_SMOTE or y_tr.value_counts().min() < 6:
        return None
    Xs, ys = SMOTE(random_state=42, k_neighbors=5).fit_resample(X_tr_s, y_tr)
    return pd.DataFrame(Xs, columns=fitur), ys


def metrik_lengkap(y_te, y_pred):
    return {
        "Accuracy": accuracy_score(y_te, y_pred),
        "Precision": precision_score(y_te, y_pred, labels=KELAS, average="macro", zero_division=0),
        "Recall": recall_score(y_te, y_pred, labels=KELAS, average="macro", zero_division=0),
        "F1-Score": f1_score(y_te, y_pred, labels=KELAS, average="macro", zero_division=0),
    }


def peringkat_konfigurasi(X, y, fitur):
    """Eksperimen 3 rasio x (tanpa/dengan SMOTE) x K, dinilai dengan Stratified 5-Fold CV."""
    fitur = list(fitur)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    eksperimen, validasi, simpan = [], [], {}
    dist, info_split = [], []

    for nama, rasio in SKENARIO.items():
        sp = siapkan_split(X, y, rasio, fitur)
        sm = terapkan_smote(sp["X_tr_s"], sp["y_tr"], fitur)
        info_split.append(
            {
                "Skenario": nama,
                "Data Latih": len(sp["X_tr_raw"]),
                "Data Uji": len(sp["X_te_raw"]),
                "SMOTE Tersedia": "Ya" if sm is not None else "Tidak",
            }
        )
        for kelas in KELAS:
            dist.append({"Skenario": nama, "Tahap": "Sebelum SMOTE", "Kelas": kelas,
                         "Jumlah": int((sp["y_tr"] == kelas).sum())})
            if sm is not None:
                dist.append({"Skenario": nama, "Tahap": "Sesudah SMOTE", "Kelas": kelas,
                             "Jumlah": int((sm[1] == kelas).sum())})
        konfigurasi = {"Tanpa SMOTE": (sp["X_tr_s"], sp["y_tr"])}
        if sm is not None:
            konfigurasi["Dengan SMOTE"] = sm

        for sampling, (X_fit, y_fit) in konfigurasi.items():
            simpan[(nama, sampling)] = (sp, X_fit, y_fit)
            for k in DAFTAR_K:
                if len(X_fit) < k:
                    continue
                model = KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(X_fit, y_fit)
                y_pred = model.predict(sp["X_te_s"])
                eksperimen.append(
                    {
                        "Skenario": nama, "Metode Sampling": sampling, "K": k,
                        "Accuracy": accuracy_score(sp["y_te"], y_pred),
                        "Precision Macro": precision_score(sp["y_te"], y_pred, average="macro", zero_division=0),
                        "Recall Macro": recall_score(sp["y_te"], y_pred, average="macro", zero_division=0),
                        "F1-Score Macro": f1_score(sp["y_te"], y_pred, average="macro", zero_division=0),
                    }
                )

                langkah = [("scaler", StandardScaler())]
                if sampling == "Dengan SMOTE":
                    langkah.append(("smote", SMOTE(random_state=42, k_neighbors=5)))
                langkah.append(("knn", KNeighborsClassifier(n_neighbors=k, metric="euclidean")))
                try:
                    skor = cross_validate(
                        Pipeline(langkah), sp["X_tr_raw"], sp["y_tr"], cv=cv,
                        scoring={
                            "accuracy": "accuracy", "precision_macro": "precision_macro",
                            "recall_macro": "recall_macro", "f1_macro": "f1_macro",
                        },
                        error_score="raise",
                    )
                except ValueError:
                    continue
                validasi.append(
                    {
                        "Skenario": nama, "Metode Sampling": sampling, "K": k,
                        "CV Accuracy Mean": skor["test_accuracy"].mean(),
                        "CV Precision Macro Mean": skor["test_precision_macro"].mean(),
                        "CV Recall Macro Mean": skor["test_recall_macro"].mean(),
                        "CV F1-Score Macro Mean": skor["test_f1_macro"].mean(),
                        "CV F1-Score Macro SD": skor["test_f1_macro"].std(ddof=1),
                    }
                )

    if not eksperimen or not validasi:
        raise ValueError("Tidak ada hasil validasi silang. Periksa distribusi kelas pada data latih.")

    tabel = pd.DataFrame(eksperimen).merge(
        pd.DataFrame(validasi), on=["Skenario", "Metode Sampling", "K"], how="inner"
    )
    tabel = tabel.sort_values(
        ["CV F1-Score Macro Mean", "CV Accuracy Mean"], ascending=[False, False]
    ).reset_index(drop=True)
    tabel.insert(0, "Peringkat", range(1, len(tabel) + 1))
    ekstra = {"split": pd.DataFrame(info_split), "dist": pd.DataFrame(dist)}
    return tabel, simpan, ekstra


def bangun_hasil(sp, X_fit, y_fit, k, skenario, sampling, jumlah_ulang, tabel_peringkat, fitur):
    """Melatih model terpilih, mengevaluasi, lalu menghitung PFI (modul pfi.py)."""
    model = KNeighborsClassifier(n_neighbors=k, metric="euclidean").fit(X_fit, y_fit)
    X_te_s, y_te = sp["X_te_s"], sp["y_te"]
    y_pred = model.predict(X_te_s)

    metrik = metrik_lengkap(y_te, y_pred)
    cm = confusion_matrix(y_te, y_pred, labels=KELAS)
    laporan = pd.DataFrame(
        classification_report(y_te, y_pred, labels=KELAS, zero_division=0, output_dict=True)
    ).T

    pfi, df_detail, _ = hitung_pfi(model, X_te_s, y_te, fitur, jumlah_ulang)

    hasil_uji = sp["X_te_raw"].copy()
    hasil_uji["Label Aktual"] = y_te.values
    hasil_uji["Label Prediksi"] = y_pred
    hasil_uji["Benar"] = hasil_uji["Label Aktual"] == hasil_uji["Label Prediksi"]

    return {
        "model": model, "scaler": sp["scaler"], "k": int(k), "skenario": skenario,
        "sampling": sampling, "metrik": metrik, "cm": cm, "laporan": laporan,
        "pfi": pfi, "pfi_detail": df_detail, "hasil_uji": hasil_uji,
        "tabel_peringkat": tabel_peringkat, "n_latih": len(sp["X_tr_raw"]),
        "n_latih_model": len(X_fit), "n_uji": len(X_te_s), "jumlah_ulang": jumlah_ulang,
    }


def latih_model(data, fitur, otomatis, skenario, pakai_smote, k, jumlah_ulang):
    fitur = list(fitur)
    X, y = data[fitur], data["Label"]
    if y.value_counts().min() < 2:
        raise ValueError(
            "Setiap kelas minimal harus punya 2 data. Ubah data atau batas rule-based."
        )

    # Seluruh skenario selalu diuji agar perbandingannya bisa ditampilkan
    tabel, simpan, ekstra = peringkat_konfigurasi(X, y, fitur)

    if otomatis:
        terbaik = tabel.iloc[0]
        skenario, sampling, k = terbaik["Skenario"], terbaik["Metode Sampling"], int(terbaik["K"])
    else:
        sampling = "Dengan SMOTE" if pakai_smote else "Tanpa SMOTE"
        if (skenario, sampling) not in simpan:
            raise ValueError(
                f"Konfigurasi {skenario} · {sampling} tidak tersedia. "
                "SMOTE membutuhkan minimal 6 sampel pada setiap kelas data latih."
            )
        if len(simpan[(skenario, sampling)][1]) < k:
            raise ValueError("Data latih lebih sedikit daripada nilai K yang dipilih.")

    sp, X_fit, y_fit = simpan[(skenario, sampling)]
    hasil = bangun_hasil(sp, X_fit, y_fit, k, skenario, sampling, jumlah_ulang, tabel, fitur)
    hasil["ekstra"] = ekstra
    hasil["otomatis"] = otomatis
    return hasil
