import io
import os

from PIL import Image, ImageOps

from .konfigurasi import EKSTENSI_GAMBAR, KUALITAS_SIMPAN, SISI_TERPANJANG


def siapkan_gambar(sumber):
    if isinstance(sumber, Image.Image):
        gambar = sumber
    else:
        gambar = Image.open(sumber)
    gambar = ImageOps.exif_transpose(gambar).convert("RGB")
    skala = SISI_TERPANJANG / max(gambar.size)
    if skala < 1:
        gambar = gambar.resize(
            (int(gambar.width * skala), int(gambar.height * skala)), Image.LANCZOS
        )
    penyangga = io.BytesIO()
    gambar.save(penyangga, "JPEG", quality=KUALITAS_SIMPAN)
    penyangga.seek(0)
    return Image.open(penyangga).convert("RGB")


def cari_gambar(folder):
    hasil = []
    if not os.path.isdir(folder):
        return hasil
    for induk, _, berkas in os.walk(folder):
        for nama in berkas:
            if nama.startswith("."):
                continue
            if os.path.splitext(nama)[1].lower() in EKSTENSI_GAMBAR:
                hasil.append(os.path.join(induk, nama))
    return sorted(hasil)


def sifat_berkas_asal(jalur):
    with Image.open(jalur) as gambar:
        lebar, tinggi = gambar.size
        format_asal = (gambar.format or "").upper()
    ukuran_berkas = os.path.getsize(jalur)
    return {
        "lebar_asal": lebar,
        "tinggi_asal": tinggi,
        "rasio_asal": lebar / tinggi,
        "bpp_asal": ukuran_berkas / (lebar * tinggi),
        "jenis_berkas": {"JPEG": 1, "PNG": 2}.get(format_asal, 0),
    }
