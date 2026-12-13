"""Permutation Feature Importance (PFI).

Nilai PFI = accuracy awal (A_ref) - rata-rata accuracy setelah satu fitur diacak.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score


def hitung_pfi(model, X_te_s, y_te, fitur, jumlah_ulang=10):
    """Mengembalikan (tabel ranking PFI, detail tiap permutasi, A_ref)."""
    a_ref = accuracy_score(y_te, model.predict(X_te_s))

    detail = []
    for f in fitur:
        for j in range(1, jumlah_ulang + 1):
            X_perm = X_te_s.copy()
            nilai = X_perm[f].to_numpy().copy()
            np.random.default_rng(seed=42 + j).shuffle(nilai)   # acak satu fitur saja
            X_perm[f] = nilai
            detail.append(
                {"Fitur": f, "Pengulangan": j,
                 "Accuracy Permutasi": accuracy_score(y_te, model.predict(X_perm))}
            )
    df_detail = pd.DataFrame(detail)

    pfi = (
        df_detail.groupby("Fitur")["Accuracy Permutasi"].mean()
        .rename("Rata-rata Accuracy Permutasi").reset_index()
    )
    pfi["Reference Accuracy"] = a_ref
    pfi["Nilai PFI"] = a_ref - pfi["Rata-rata Accuracy Permutasi"]
    pfi = pfi.sort_values("Nilai PFI", ascending=False).reset_index(drop=True)
    pfi.insert(0, "Ranking", range(1, len(pfi) + 1))
    return pfi, df_detail, a_ref
