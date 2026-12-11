import io

import numpy as np
from PIL import Image, ImageChops

from .konfigurasi import KUALITAS_ELA, SKALA_ELA


def hitung_ela(gambar):
    gambar = gambar.convert("RGB")
    penyangga = io.BytesIO()
    gambar.save(penyangga, "JPEG", quality=KUALITAS_ELA)
    penyangga.seek(0)
    ulang = Image.open(penyangga).convert("RGB")
    selisih = ImageChops.difference(gambar, ulang)
    peta = selisih.point(lambda nilai: min(255, nilai * SKALA_ELA))
    return peta, np.asarray(selisih, dtype=np.float32)


def hitung_fitur_ela(selisih, kotak):
    tinggi, lebar = selisih.shape[:2]
    fitur = {
        "ela_rata": float(selisih.mean()),
        "ela_sebaran": float(selisih.std()),
        "ela_cv_kotak": 0.0,
        "jumlah_kotak_janggal": 0,
    }
    indeks_janggal = []
    if not kotak:
        return fitur, indeks_janggal

    nilai_kotak = []
    for item in kotak:
        x, y, w, h = item["kotak"]
        potongan = selisih[max(0, y):min(tinggi, y + h), max(0, x):min(lebar, x + w)]
        nilai_kotak.append(float(potongan.mean()) if potongan.size else 0.0)
    nilai_kotak = np.array(nilai_kotak, dtype=np.float32)

    rata = float(nilai_kotak.mean())
    fitur["ela_cv_kotak"] = float(nilai_kotak.std() / max(0.1, rata))
    for urutan, nilai in enumerate(nilai_kotak):
        rasio = float(nilai) / max(0.1, rata)
        menyimpang = rasio > 1.35 or rasio < 0.65
        if menyimpang and abs(float(nilai) - rata) > 0.25:
            indeks_janggal.append(urutan)
    fitur["jumlah_kotak_janggal"] = len(indeks_janggal)
    return fitur, indeks_janggal
