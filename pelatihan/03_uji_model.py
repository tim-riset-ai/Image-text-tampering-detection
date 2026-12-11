import os
import sys

import joblib
import numpy as np
import pandas as pd

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)

from inktrace.perangkat import tampilkan_perangkat
from inktrace.konfigurasi import (
    AMBANG_KEPUTUSAN,
    FOLDER_LAPORAN,
    FOLDER_MODEL,
    FOLDER_OLAHAN,
    NAMA_CNN,
    NAMA_FUSI,
    NAMA_PEMBANDING,
)
from inktrace.metrik import cetak_tabel, hitung_metrik, susun_tabel
from inktrace.model_cnn import muat_cnn, prediksi_cnn


def main():
    tampilkan_perangkat()

    jalur_daftar = os.path.join(FOLDER_OLAHAN, "daftar_uji.csv")
    if not os.path.exists(jalur_daftar):
        sys.exit("Data uji belum disiapkan. Pastikan gambar uji ada di 'data/uji' lalu jalankan 'python pelatihan/01_siapkan_data.py'.")
    for nama in (NAMA_CNN, NAMA_FUSI, NAMA_PEMBANDING):
        if not os.path.exists(os.path.join(FOLDER_MODEL, nama)):
            sys.exit("Model belum tersedia. Jalankan dulu 'python pelatihan/02_latih_model.py'.")

    uji = pd.read_csv(jalur_daftar)
    label = uji["label"].values
    jalur_peta = [os.path.join(AKAR, p) for p in uji["peta_ela"]]

    cnn = muat_cnn(os.path.join(FOLDER_MODEL, NAMA_CNN))
    fusi = joblib.load(os.path.join(FOLDER_MODEL, NAMA_FUSI))
    pembanding = joblib.load(os.path.join(FOLDER_MODEL, NAMA_PEMBANDING))

    print(f"Menguji model dengan {len(uji)} gambar yang belum pernah dilihat saat pelatihan...")
    uji["prob_cnn"] = prediksi_cnn(cnn, jalur_peta)
    peluang_fusi = fusi["model"].predict_proba(uji[fusi["kolom"]].values)[:, 1]

    prediksi = {
        "CNN saja (peta ELA)": (uji["prob_cnn"].values >= AMBANG_KEPUTUSAN).astype(int),
        "Teks (OCR) saja": pembanding["ocr_saja"].predict(uji[pembanding["kolom_ocr"]].values),
        "Gabungan CNN + teks + ELA": (peluang_fusi >= AMBANG_KEPUTUSAN).astype(int),
        "Pembanding: hanya ukuran dan jenis berkas asli": pembanding["ukuran_saja"].predict(
            uji[pembanding["kolom_ukuran"]].values
        ),
    }
    tabel = susun_tabel(label, prediksi)

    print("\nHasil pengujian pada data uji (nilai mendekati 1 berarti semakin baik):\n")
    cetak_tabel(tabel)

    benar = int((prediksi["Gabungan CNN + teks + ELA"] == label).sum())
    print(f"\nModel gabungan menilai dengan benar {benar} dari {len(uji)} gambar uji ({benar / len(uji):.1%}).")

    per_kelas = []
    for kelas in ("asli", "dimanipulasi"):
        subset = uji["kelas"].values == kelas
        if subset.any():
            nilai = hitung_metrik(label[subset], prediksi["Gabungan CNN + teks + ELA"][subset])["Akurasi"]
            per_kelas.append(f"{kelas}: {nilai:.1%} benar")
    print("Rincian model gabungan -> " + " | ".join(per_kelas))

    uji["peluang_manipulasi"] = peluang_fusi
    uji["keputusan_model"] = np.where(peluang_fusi >= AMBANG_KEPUTUSAN, "dimanipulasi", "asli")
    uji["benar"] = (uji["keputusan_model"] == uji["kelas"])
    salah = uji[~uji["benar"]]
    if len(salah):
        print("\nGambar uji yang keliru dinilai (maksimal 10 ditampilkan):")
        for _, baris in salah.head(10).iterrows():
            print(f"   - {baris['berkas_asal']} (sebenarnya {baris['kelas']}, peluang manipulasi {baris['peluang_manipulasi']:.0%})")

    akurasi_pembanding = float(tabel.iloc[-1]["Akurasi"])
    if akurasi_pembanding > 0.65:
        print(
            f"\nPerhatian: ukuran dan jenis berkas saja mencapai ketepatan {akurasi_pembanding:.0%} pada data uji. "
            "Hasil model perlu dibaca dengan hati-hati karena bisa dipengaruhi perbedaan teknis berkas."
        )

    os.makedirs(FOLDER_LAPORAN, exist_ok=True)
    tabel.to_csv(os.path.join(FOLDER_LAPORAN, "hasil_pengujian.csv"), index=False)
    uji[["kode", "berkas_asal", "kelas", "prob_cnn", "peluang_manipulasi", "keputusan_model", "benar"]].to_csv(
        os.path.join(FOLDER_LAPORAN, "rincian_pengujian.csv"), index=False
    )
    print(f"\nLaporan lengkap tersimpan di folder: {FOLDER_LAPORAN}")


if __name__ == "__main__":
    main()
