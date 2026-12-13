"""Konstanta dan pengaturan bersama untuk seluruh modul aplikasi."""

KOLOM_WAKTU = "Waktu Aktual"
FITUR_DEFAULT = ["Suhu (°C)", "pH", "TDS", "Kekeruhan"]
KOLOM_META = ["Tanggal", "Sesi", KOLOM_WAKTU, "Label"]

KELAS = ["Baik", "Sedang", "Buruk"]
SESI_DIIZINKAN = ["07:00", "12:00", "17:00"]
SKENARIO = {"70:30": 0.30, "80:20": 0.20, "90:10": 0.10}
DAFTAR_K = [3, 5, 7, 9, 11]

# Batas pemeriksaan anomali sensor (nilai di luar batas dijadikan kosong)
BATAS_ANOMALI = {
    "Suhu (°C)": (0, 50),
    "pH": (0, 14),
    "TDS": (0, None),
    "Kekeruhan": (0, None),
}

# Tabel 3.6: kriteria parameter untuk pembentukan label (batas bawah, batas atas)
BATAS_DEFAULT = {
    "Suhu (°C)": (25.0, 30.0),      # SNI 6484.4:2014
    "pH": (6.5, 8.0),               # SNI 6484.4:2014
    "TDS": (0.0, 1000.0),           # Amin et al. (2024); BSN (2018)
    "Kekeruhan": (0.0, 50.0),       # Jamiyanti et al. (2024)
}

# Pengenalan nama kolom
KATA_KUNCI = {
    "tanggal": ["tanggal", "tgl", "date"],
    "sesi": ["sesi", "session", "shift"],
    "waktu": ["waktu", "time", "jam", "timestamp", "datetime"],
    "label": ["label"],
}
KENALI = {
    "Suhu (°C)": ["suhu", "temp", "temperature"],
    "pH": ["ph", "keasaman"],
    "TDS": ["tds", "padatan", "dissolved"],
    "Kekeruhan": ["kekeruhan", "turbidity", "turbid", "ntu"],
}
ALIAS = {
    "Tanggal": ["tanggal", "date", "tgl"],
    "Sesi": ["sesi", "session", "shift"],
    KOLOM_WAKTU: ["waktu aktual", "waktu_aktual", "timestamp", "datetime"],
    "Suhu (°C)": ["suhu", "suhu (°c)", "suhu (c)", "temperature", "temp"],
    "pH": ["ph"],
    "TDS": ["tds"],
    "Kekeruhan": ["kekeruhan", "turbidity"],
    "Label": ["label"],
}

HALAMAN = [
    "Beranda",
    "Prediksi",
    "Hasil Klasifikasi",
    "Skenario dan Model Terbaik",
    "Evaluasi Model KNN",
    "Hasil PFI",
]

# Warna
NAVY, CORAL, MINT, LATAR = "#262637", "#F98870", "#9AE19A", "#EAF6F6"
WARNA = {"Baik": "#58C77A", "Sedang": "#F5B94B", "Buruk": "#F36B55"}
WARNA_TETAP = {"Suhu (°C)": "#262637", "pH": "#58C77A", "TDS": "#F5B94B", "Kekeruhan": "#F98870"}
PALET_EXTRA = ["#3FA7A0", "#9B7EDE", "#2F80ED", "#C77DA5", "#7A8B99", "#D4A373"]
