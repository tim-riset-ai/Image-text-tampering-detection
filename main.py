import argparse
import os
import sys

import pandas as pd

from inktrace import PemeriksaDokumen
from inktrace.konfigurasi import FOLDER_HASIL_PERIKSA, FOLDER_PERIKSA
from inktrace.pengolah_gambar import cari_gambar


def kumpulkan_berkas(daftar_sumber):
    berkas = []
    for sumber in daftar_sumber:
        if os.path.isdir(sumber):
            berkas += cari_gambar(sumber)
        elif os.path.isfile(sumber):
            berkas.append(sumber)
        else:
            print(f"Tidak ditemukan: {sumber}")
    return berkas


def tampilkan(nama, hasil):
    print("=" * 66)
    print(f"Berkas              : {nama}")
    print(f"Hasil pemeriksaan   : {hasil['vonis'].upper()}")
    print(f"Peluang manipulasi  : {hasil['peluang_manipulasi']:.1%}")
    print(f"Tingkat risiko      : {hasil['tingkat_risiko']}")
    print("Temuan              :")
    for temuan in hasil["temuan"]:
        print(f"   - {temuan}")


def main():
    pengurai = argparse.ArgumentParser(
        description="InkTrace - pemeriksa keaslian teks pada gambar dokumen, screenshot, dan meme."
    )
    pengurai.add_argument(
        "sumber",
        nargs="*",
        help="Alamat berkas gambar atau folder yang ingin diperiksa. Jika dikosongkan, folder 'data/periksa' akan dipakai.",
    )
    argumen = pengurai.parse_args()

    berkas = kumpulkan_berkas(argumen.sumber or [FOLDER_PERIKSA])
    if not berkas:
        sys.exit("Tidak ada gambar yang bisa diperiksa. Letakkan gambar di folder 'data/periksa' atau tulis alamat gambarnya.")

    try:
        pemeriksa = PemeriksaDokumen()
    except FileNotFoundError as alasan:
        sys.exit(str(alasan))

    os.makedirs(FOLDER_HASIL_PERIKSA, exist_ok=True)
    ringkasan = []
    for urutan, jalur in enumerate(berkas, start=1):
        nama = os.path.basename(jalur)
        dasar = f"{urutan:03d}_{os.path.splitext(nama)[0]}"
        try:
            hasil = pemeriksa.periksa(jalur)
        except Exception as alasan:
            print(f"Gagal memeriksa {nama}: {alasan}")
            continue
        hasil["peta_ela"].save(os.path.join(FOLDER_HASIL_PERIKSA, dasar + "_peta_ela.png"))
        hasil["gambar_penanda"].save(os.path.join(FOLDER_HASIL_PERIKSA, dasar + "_penanda.jpg"), quality=92)
        tampilkan(nama, hasil)
        ringkasan.append(
            {
                "berkas": jalur,
                "hasil": hasil["vonis"],
                "peluang_manipulasi": round(hasil["peluang_manipulasi"], 4),
                "tingkat_risiko": hasil["tingkat_risiko"],
                "temuan": " | ".join(hasil["temuan"]),
            }
        )

    if ringkasan:
        jalur_ringkasan = os.path.join(FOLDER_HASIL_PERIKSA, "ringkasan_pemeriksaan.csv")
        pd.DataFrame(ringkasan).to_csv(jalur_ringkasan, index=False)
        print("=" * 66)
        print(f"Selesai memeriksa {len(ringkasan)} gambar. Peta ELA, gambar bertanda, dan ringkasan tersimpan di: {FOLDER_HASIL_PERIKSA}")


if __name__ == "__main__":
    main()
