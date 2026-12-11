import os

import joblib
import numpy as np
from PIL import ImageDraw

from .ekstraktor import EkstraktorFitur
from .konfigurasi import (
    AMBANG_KEPUTUSAN,
    AMBANG_RISIKO_SEDANG,
    AMBANG_RISIKO_TINGGI,
    FOLDER_MODEL,
    NAMA_CNN,
    NAMA_FUSI,
)
from .model_cnn import muat_cnn, prediksi_satu


class PemeriksaDokumen:
    def __init__(self, folder_model=FOLDER_MODEL):
        jalur_cnn = os.path.join(folder_model, NAMA_CNN)
        jalur_fusi = os.path.join(folder_model, NAMA_FUSI)
        if not (os.path.exists(jalur_cnn) and os.path.exists(jalur_fusi)):
            raise FileNotFoundError(
                f"Model belum ditemukan di folder: {folder_model}. "
                "Jalankan pelatihan terlebih dahulu (lihat folder 'pelatihan')."
            )
        self.cnn = muat_cnn(jalur_cnn)
        paket = joblib.load(jalur_fusi)
        self.fusi = paket["model"]
        self.kolom = paket["kolom"]
        self.ekstraktor = EkstraktorFitur()

    def periksa(self, sumber):
        hasil = self.ekstraktor.ekstrak(sumber)
        skor_cnn = prediksi_satu(self.cnn, hasil["peta_ela"])
        fitur = dict(hasil["fitur"])
        fitur["prob_cnn"] = skor_cnn
        vektor = np.array([[fitur[nama] for nama in self.kolom]], dtype=np.float64)
        peluang = float(self.fusi.predict_proba(vektor)[0, 1])

        area_janggal = []
        for urutan in hasil["indeks_janggal"]:
            x, y, lebar, tinggi = hasil["kotak"][urutan]["kotak"]
            area_janggal.append(
                {"x": x, "y": y, "lebar": lebar, "tinggi": tinggi, "teks": hasil["kotak"][urutan]["teks"]}
            )

        return {
            "vonis": "Dimanipulasi" if peluang >= AMBANG_KEPUTUSAN else "Asli",
            "peluang_manipulasi": peluang,
            "tingkat_risiko": self._tingkat_risiko(peluang),
            "skor_cnn": skor_cnn,
            "temuan": self._susun_temuan(skor_cnn, fitur),
            "area_janggal": area_janggal,
            "peta_ela": hasil["peta_ela"],
            "gambar_penanda": self._gambar_penanda(hasil["gambar"], area_janggal),
        }

    @staticmethod
    def _tingkat_risiko(peluang):
        if peluang >= AMBANG_RISIKO_TINGGI:
            return "Tinggi"
        if peluang >= AMBANG_RISIKO_SEDANG:
            return "Sedang"
        return "Rendah"

    @staticmethod
    def _susun_temuan(skor_cnn, fitur):
        temuan = []
        if skor_cnn >= AMBANG_KEPUTUSAN:
            temuan.append("Pola kompresi pada gambar menyerupai gambar yang pernah disunting.")
        if fitur["jumlah_kotak_janggal"] > 0:
            temuan.append(
                f"{int(fitur['jumlah_kotak_janggal'])} area teks memiliki jejak kompresi "
                "yang berbeda dari teks di sekitarnya."
            )
        if fitur["cv_tinggi_teks"] > 0.15:
            temuan.append("Ukuran huruf antar baris teks tidak seragam.")
        if fitur["selisih_keyakinan"] > 0.25:
            temuan.append("Tingkat keterbacaan teks sangat berbeda antar area.")
        if not temuan:
            temuan.append("Tidak ditemukan keganjilan yang menonjol.")
        return temuan

    @staticmethod
    def _gambar_penanda(gambar, area_janggal):
        salinan = gambar.copy()
        kuas = ImageDraw.Draw(salinan)
        for area in area_janggal:
            kuas.rectangle(
                [area["x"], area["y"], area["x"] + area["lebar"], area["y"] + area["tinggi"]],
                outline=(255, 0, 0),
                width=3,
            )
        return salinan
