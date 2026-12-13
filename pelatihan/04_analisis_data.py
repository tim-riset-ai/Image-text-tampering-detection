import hashlib
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)

from inktrace.konfigurasi import AMBANG_KEPUTUSAN, FOLDER_LAPORAN, FOLDER_OLAHAN

NAMA_JENIS = {1: "JPEG", 2: "PNG", 0: "Lainnya"}
BATAS_KELOMPOK = 50


def sidik_jari(jalur):
    with open(jalur, "rb") as berkas:
        return hashlib.md5(berkas.read()).hexdigest()


def tentukan_kelompok(tabel):
    tabel["jenis"] = tabel["jenis_berkas"].map(NAMA_JENIS)
    tabel["ukuran"] = tabel["lebar_asal"].astype(int).astype(str) + " x " + tabel["tinggi_asal"].astype(int).astype(str)
    jumlah = tabel.groupby(["ukuran", "jenis"]).size()
    besar = set(jumlah[jumlah >= BATAS_KELOMPOK].index)
    tabel["kelompok_data"] = [
        f"{u}, {j}" if (u, j) in besar else f"Ukuran lain, {j}" for u, j in zip(tabel["ukuran"], tabel["jenis"])
    ]
    return tabel


def ringkas_kelompok(tabel):
    baris = []
    for nama, bagian in tabel.groupby("kelompok_data"):
        label = bagian["label"].values
        prob = bagian["prob_cnn"].values
        benar = ((prob >= AMBANG_KEPUTUSAN).astype(int) == label).mean()
        auc = roc_auc_score(label, prob) if len(set(label)) == 2 else np.nan
        baris.append(
            {"Kelompok data": nama, "Jumlah gambar": len(bagian), "Jumlah pasangan": len(bagian) // 2,
             "Akurasi CNN": benar, "AUC CNN": auc}
        )
    label = tabel["label"].values
    prob = tabel["prob_cnn"].values
    baris.append(
        {"Kelompok data": "Seluruh data", "Jumlah gambar": len(tabel), "Jumlah pasangan": len(tabel) // 2,
         "Akurasi CNN": ((prob >= AMBANG_KEPUTUSAN).astype(int) == label).mean(), "AUC CNN": roc_auc_score(label, prob)}
    )
    return pd.DataFrame(baris)


def periksa_duplikat(tabel):
    tabel["sidik_jari"] = [sidik_jari(os.path.join(AKAR, p)) for p in tabel["berkas_asal"]]
    kembar = tabel.groupby("sidik_jari").filter(lambda g: len(g) > 1)
    bentrok = kembar.groupby("sidik_jari").filter(lambda g: g["label"].nunique() > 1)
    return kembar, bentrok


def main():
    jalur_daftar = os.path.join(FOLDER_OLAHAN, "daftar_latih.csv")
    jalur_rincian = os.path.join(FOLDER_LAPORAN, "rincian_latihan_percobaan.csv")
    if not (os.path.exists(jalur_daftar) and os.path.exists(jalur_rincian)):
        sys.exit("Hasil pelatihan belum lengkap. Jalankan dulu 'pelatihan/01_siapkan_data.py' dan 'pelatihan/02_latih_model.py'.")

    daftar = pd.read_csv(jalur_daftar)
    rincian = pd.read_csv(jalur_rincian)[["kode", "prob_cnn"]]
    tabel = tentukan_kelompok(daftar.merge(rincian, on="kode"))

    print("1. Ketepatan CNN menurut kelompok data (hasil latihan percobaan)\n")
    hasil = ringkas_kelompok(tabel)
    pd.set_option("display.width", 200)
    print(hasil.round(3).to_string(index=False))

    print("\n2. Pemeriksaan gambar kembar (isi berkas persis sama)\n")
    kembar, bentrok = periksa_duplikat(tabel)
    if kembar.empty:
        print("Tidak ditemukan berkas kembar.")
    else:
        print(f"Ditemukan {len(kembar)} berkas dengan isi persis sama dengan berkas lain.")
        if bentrok.empty:
            print("Tidak ada yang berlabel bertentangan.")
        else:
            print(
                f"Perhatian: {len(bentrok)} berkas kembar berlabel bertentangan (sama persis, tetapi satu berlabel asli "
                "dan satu berlabel dimanipulasi). Berkas ini membingungkan model dan sebaiknya diperiksa atau dibuang:"
            )
            for _, baris in bentrok.sort_values(["sidik_jari", "label"]).iterrows():
                print(f"   - {baris['berkas_asal']} (label {baris['kelas']})")

    print("\n3. Rata-rata jumlah kotak teks yang terbaca per gambar\n")
    print(tabel.groupby("kelas")["jumlah_kotak"].agg(["mean", lambda x: int((x == 0).sum())]).rename(
        columns={"mean": "Rata-rata kotak", "<lambda_0>": "Gambar tanpa teks terbaca"}).round(2).to_string())

    os.makedirs(FOLDER_LAPORAN, exist_ok=True)
    hasil.to_csv(os.path.join(FOLDER_LAPORAN, "analisis_per_kelompok.csv"), index=False)
    if not bentrok.empty:
        bentrok[["berkas_asal", "kelas", "sidik_jari"]].to_csv(os.path.join(FOLDER_LAPORAN, "berkas_kembar_bentrok.csv"), index=False)
    print(f"\nLaporan tersimpan di folder: {FOLDER_LAPORAN}")


if __name__ == "__main__":
    main()
