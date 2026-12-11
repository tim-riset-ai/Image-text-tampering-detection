import os

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FOLDER_DATA = os.path.join(AKAR, "data")
FOLDER_LATIH = os.path.join(FOLDER_DATA, "mentah")
FOLDER_UJI = os.path.join(FOLDER_DATA, "uji")
FOLDER_PERIKSA = os.path.join(FOLDER_DATA, "periksa")
FOLDER_OLAHAN = os.path.join(FOLDER_DATA, "olahan")

FOLDER_OUTPUT = os.path.join(AKAR, "output")
FOLDER_MODEL = os.path.join(FOLDER_OUTPUT, "model")
FOLDER_LAPORAN = os.path.join(FOLDER_OUTPUT, "laporan")
FOLDER_HASIL_PERIKSA = os.path.join(FOLDER_OUTPUT, "hasil_pemeriksaan")

KELAS = {"asli": 0, "dimanipulasi": 1}
EKSTENSI_GAMBAR = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

SISI_TERPANJANG = 1024
KUALITAS_SIMPAN = 95
KUALITAS_ELA = 90
SKALA_ELA = 20

UKURAN_MASUKAN_CNN = 320
JUMLAH_PUTARAN = 15
UKURAN_PAKET = 16
JUMLAH_KELOMPOK_VALIDASI = 5
BENIH_ACAK = 42

AMBANG_KEPUTUSAN = 0.5
AMBANG_RISIKO_TINGGI = 0.7
AMBANG_RISIKO_SEDANG = 0.4

KOLOM_OCR = [
    "jumlah_kotak",
    "keyakinan_rata",
    "keyakinan_min",
    "keyakinan_sebaran",
    "cv_tinggi_teks",
    "simpangan_garis_dasar",
    "selisih_keyakinan",
]
KOLOM_ELA = ["ela_rata", "ela_sebaran", "ela_cv_kotak", "jumlah_kotak_janggal"]
KOLOM_FUSI = ["prob_cnn"] + KOLOM_OCR + KOLOM_ELA
KOLOM_UKURAN = ["lebar_asal", "tinggi_asal", "rasio_asal", "bpp_asal", "jenis_berkas"]

NAMA_CNN = "cnn_final.pt"
NAMA_FUSI = "fusi_final.joblib"
NAMA_PEMBANDING = "pembanding.joblib"
NAMA_INFO = "info_model.json"
