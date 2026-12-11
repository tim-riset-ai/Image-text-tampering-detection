import json
import os
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)

from inktrace.perangkat import tampilkan_perangkat
from inktrace.konfigurasi import (
    AMBANG_KEPUTUSAN,
    FOLDER_LAPORAN,
    FOLDER_MODEL,
    FOLDER_OLAHAN,
    JUMLAH_KELOMPOK_VALIDASI,
    JUMLAH_PUTARAN,
    KOLOM_FUSI,
    KOLOM_OCR,
    KOLOM_UKURAN,
    NAMA_CNN,
    NAMA_FUSI,
    NAMA_INFO,
    NAMA_PEMBANDING,
    UKURAN_MASUKAN_CNN,
)
from inktrace.metrik import cetak_tabel, model_fusi, model_hutan, susun_tabel
from inktrace.model_cnn import bebaskan_memori, latih_cnn, prediksi_cnn, simpan_cnn


def main():
    tampilkan_perangkat()

    jalur_daftar = os.path.join(FOLDER_OLAHAN, "daftar_latih.csv")
    if not os.path.exists(jalur_daftar):
        sys.exit("Data latih belum disiapkan. Jalankan dulu 'python pelatihan/01_siapkan_data.py'.")

    daftar = pd.read_csv(jalur_daftar)
    label = daftar["label"].values
    kelompok = daftar["kelompok"].astype(str).values
    jalur_peta = [os.path.join(AKAR, p) for p in daftar["peta_ela"]]

    jumlah_bagian = min(JUMLAH_KELOMPOK_VALIDASI, len(set(kelompok)))
    if jumlah_bagian < 2:
        sys.exit("Data terlalu sedikit untuk dilatih. Tambahkan lebih banyak gambar.")
    pembagi = GroupKFold(n_splits=jumlah_bagian)

    print(f"Pelatihan dimulai dengan {len(daftar)} gambar.")
    print(
        f"\nTAHAP 1 dari 3 - Latihan percobaan. Data dibagi menjadi {jumlah_bagian} bagian; "
        "setiap bagian bergantian dipakai sebagai bahan uji internal agar ketepatan model dapat dinilai secara jujur."
    )
    prob_cnn = np.zeros(len(daftar))
    for urutan, (idx_latih, idx_cek) in enumerate(pembagi.split(daftar, label, kelompok), start=1):
        print(f"\nPercobaan {urutan} dari {jumlah_bagian}: melatih dengan {len(idx_latih)} gambar, menguji dengan {len(idx_cek)} gambar")
        model = latih_cnn([jalur_peta[i] for i in idx_latih], label[idx_latih])
        prob_cnn[idx_cek] = prediksi_cnn(model, [jalur_peta[i] for i in idx_cek])
        del model
        bebaskan_memori()
    daftar["prob_cnn"] = prob_cnn

    x_ocr = daftar[KOLOM_OCR].values
    x_fusi = daftar[KOLOM_FUSI].values
    x_ukuran = daftar[KOLOM_UKURAN].values

    prediksi = {
        "CNN saja (peta ELA)": (prob_cnn >= AMBANG_KEPUTUSAN).astype(int),
        "Teks (OCR) saja": cross_val_predict(model_hutan(), x_ocr, label, cv=pembagi, groups=kelompok),
        "Gabungan CNN + teks + ELA": cross_val_predict(model_fusi(), x_fusi, label, cv=pembagi, groups=kelompok),
        "Pembanding: hanya ukuran dan jenis berkas asli": cross_val_predict(
            model_hutan(), x_ukuran, label, cv=pembagi, groups=kelompok
        ),
    }
    tabel = susun_tabel(label, prediksi)

    print("\nHasil latihan percobaan (nilai mendekati 1 berarti semakin baik):\n")
    cetak_tabel(tabel)
    akurasi_pembanding = float(tabel.iloc[-1]["Akurasi"])
    if akurasi_pembanding > 0.65:
        print(
            f"\nPerhatian: ukuran dan jenis berkas saja sudah mampu menebak dengan ketepatan {akurasi_pembanding:.0%}. "
            "Artinya gambar asli dan gambar editan masih berbeda dalam hal ukuran atau format berkas, "
            "sehingga model bisa saja belajar dari perbedaan tersebut dan bukan dari jejak timpaan teks."
        )

    os.makedirs(FOLDER_MODEL, exist_ok=True)
    os.makedirs(FOLDER_LAPORAN, exist_ok=True)
    tabel.to_csv(os.path.join(FOLDER_LAPORAN, "hasil_latihan_percobaan.csv"), index=False)
    daftar[["kode", "berkas_asal", "label", "prob_cnn"]].to_csv(
        os.path.join(FOLDER_LAPORAN, "rincian_latihan_percobaan.csv"), index=False
    )

    print(f"\nTAHAP 2 dari 3 - Pelatihan model akhir memakai seluruh {len(daftar)} gambar latih.")
    cnn_akhir = latih_cnn(jalur_peta, label)
    simpan_cnn(cnn_akhir, os.path.join(FOLDER_MODEL, NAMA_CNN))

    print("\nTAHAP 3 dari 3 - Menyusun penggabung hasil dan model pembanding.")
    fusi_akhir = model_fusi().fit(x_fusi, label)
    joblib.dump({"model": fusi_akhir, "kolom": KOLOM_FUSI}, os.path.join(FOLDER_MODEL, NAMA_FUSI))

    pembanding = {
        "ocr_saja": model_hutan().fit(x_ocr, label),
        "kolom_ocr": KOLOM_OCR,
        "ukuran_saja": model_hutan().fit(x_ukuran, label),
        "kolom_ukuran": KOLOM_UKURAN,
    }
    joblib.dump(pembanding, os.path.join(FOLDER_MODEL, NAMA_PEMBANDING))

    info = {
        "tanggal_pelatihan": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "jumlah_gambar_latih": int(len(daftar)),
        "jumlah_per_kelas": {k: int(v) for k, v in daftar["kelas"].value_counts().items()},
        "ukuran_masukan_cnn": UKURAN_MASUKAN_CNN,
        "jumlah_putaran_latihan": JUMLAH_PUTARAN,
        "ambang_keputusan": AMBANG_KEPUTUSAN,
        "hasil_latihan_percobaan": json.loads(tabel.round(4).to_json(orient="records")),
    }
    with open(os.path.join(FOLDER_MODEL, NAMA_INFO), "w", encoding="utf-8") as berkas:
        json.dump(info, berkas, ensure_ascii=False, indent=2)

    print(f"\nPelatihan selesai. Model akhir tersimpan di folder: {FOLDER_MODEL}")
    print("Langkah berikutnya: jalankan 'python pelatihan/03_uji_model.py' untuk menguji dengan data uji.")


if __name__ == "__main__":
    main()
