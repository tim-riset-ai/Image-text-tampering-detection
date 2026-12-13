import argparse
import os
import sys

import pandas as pd

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)

from inktrace.perangkat import tampilkan_perangkat
from inktrace.ekstraktor import EkstraktorFitur
from inktrace.konfigurasi import FOLDER_LATIH, FOLDER_OLAHAN, FOLDER_UJI, KELAS
from inktrace.pengolah_gambar import cari_gambar, sifat_berkas_asal


def kumpulkan(folder_induk):
    daftar = []
    for kelas, label in KELAS.items():
        for jalur in cari_gambar(os.path.join(folder_induk, kelas)):
            daftar.append((kelas, label, jalur))
    return daftar


def proses(daftar, nama_bagian, ekstraktor):
    folder_peta = os.path.join(FOLDER_OLAHAN, "peta_ela", nama_bagian)
    os.makedirs(folder_peta, exist_ok=True)
    baris, dilewati = [], []
    total = len(daftar)
    for nomor, (kelas, label, jalur) in enumerate(daftar, start=1):
        nama_relatif = os.path.relpath(jalur, AKAR)
        try:
            hasil = ekstraktor.ekstrak(jalur)
            sifat = sifat_berkas_asal(jalur)
        except Exception as alasan:
            dilewati.append((nama_relatif, str(alasan)))
            print(f"[{nomor}/{total}] Dilewati karena tidak bisa dibaca: {nama_relatif}")
            continue
        kode = f"{kelas}_{nomor:04d}"
        jalur_peta = os.path.join(folder_peta, kode + ".png")
        hasil["peta_ela"].save(jalur_peta)
        baris.append(
            {
                "kode": kode,
                "berkas_asal": nama_relatif,
                "kelompok": os.path.splitext(os.path.basename(jalur))[0].lower(),
                "kelas": kelas,
                "label": label,
                "peta_ela": os.path.relpath(jalur_peta, AKAR),
                **hasil["fitur"],
                **sifat,
            }
        )
        print(f"[{nomor}/{total}] Selesai diproses: {nama_relatif}")
    return pd.DataFrame(baris), dilewati


def ringkas(tabel, judul):
    print(f"\n{judul}: {len(tabel)} gambar")
    for kelas in KELAS:
        print(f"   - {kelas}: {int((tabel['kelas'] == kelas).sum())} gambar")


def main():
    pengurai = argparse.ArgumentParser(description="Menyiapkan data latih dan data uji untuk pelatihan.")
    pengurai.add_argument(
        "--hanya-uji",
        action="store_true",
        help="Hanya memproses gambar di data/uji dan mempertahankan hasil olahan data latih yang sudah ada.",
    )
    argumen = pengurai.parse_args()

    tampilkan_perangkat()

    daftar_uji = kumpulkan(FOLDER_UJI)
    jalur_latih = os.path.join(FOLDER_OLAHAN, "daftar_latih.csv")

    if argumen.hanya_uji:
        if not os.path.exists(jalur_latih):
            sys.exit("Hasil olahan data latih belum ada. Jalankan tanpa pilihan --hanya-uji terlebih dahulu.")
        if not daftar_uji:
            sys.exit("Belum ada gambar uji. Letakkan gambar di folder 'data/uji/asli' dan 'data/uji/dimanipulasi'.")
        daftar_latih = []
    else:
        daftar_latih = kumpulkan(FOLDER_LATIH)
        if not daftar_latih:
            sys.exit(
                "Belum ada gambar latih. Letakkan gambar asli di folder 'data/mentah/asli' "
                "dan gambar hasil editan di folder 'data/mentah/dimanipulasi', lalu jalankan ulang."
            )

    print(f"Ditemukan {len(daftar_latih)} gambar latih untuk diproses dan {len(daftar_uji)} gambar uji.")
    print("Proses ini membaca teks pada setiap gambar sehingga dapat memakan waktu cukup lama. Mohon ditunggu.\n")

    os.makedirs(FOLDER_OLAHAN, exist_ok=True)
    ekstraktor = EkstraktorFitur()

    if argumen.hanya_uji:
        tabel_latih, dilewati_latih = pd.read_csv(jalur_latih), []
    else:
        print("Memproses gambar latih...")
        tabel_latih, dilewati_latih = proses(daftar_latih, "latih", ekstraktor)
        tabel_latih.to_csv(jalur_latih, index=False)

    tabel_uji, dilewati_uji = pd.DataFrame(), []
    if daftar_uji:
        print("\nMemproses gambar uji...")
        tabel_uji, dilewati_uji = proses(daftar_uji, "uji", ekstraktor)
        tabel_uji.to_csv(os.path.join(FOLDER_OLAHAN, "daftar_uji.csv"), index=False)
    else:
        print("\nPeringatan: belum ada gambar uji di folder 'data/uji'. Pengujian akhir tidak bisa dilakukan.")

    ringkas(tabel_latih, "Data latih siap")
    if len(tabel_uji):
        ringkas(tabel_uji, "Data uji siap")

    jumlah = tabel_latih["kelas"].value_counts()
    if len(jumlah) == 2 and jumlah.max() > 2 * jumlah.min():
        print("\nPerhatian: jumlah gambar asli dan dimanipulasi sangat tidak seimbang. Hasil pelatihan bisa condong ke salah satu kelas.")

    if len(tabel_uji):
        irisan = sorted(set(tabel_latih["kelompok"].astype(str)) & set(tabel_uji["kelompok"].astype(str)))
        if irisan:
            print(
                f"\nPerhatian: {len(irisan)} nama dokumen muncul di data latih sekaligus data uji "
                f"(contoh: {', '.join(irisan[:5])}). Jika ini pasangan gambar asli dan hasil editannya "
                "yang terpisah, hasil pengujian bisa tampak lebih bagus dari kenyataan. "
                "Sebaiknya kedua pasangan dimasukkan ke sisi yang sama."
            )

    for nama, alasan in dilewati_latih + dilewati_uji:
        print(f"Tidak terbaca: {nama} ({alasan})")

    if argumen.hanya_uji:
        print("\nPenyiapan data uji selesai. Langkah berikutnya: jalankan 'python pelatihan/03_uji_model.py'.")
    else:
        print("\nPenyiapan data selesai. Langkah berikutnya: jalankan 'python pelatihan/02_latih_model.py'.")


if __name__ == "__main__":
    main()
