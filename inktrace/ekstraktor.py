from .fitur_ela import hitung_ela, hitung_fitur_ela
from .fitur_ocr import PembacaTeks, hitung_fitur_ocr
from .pengolah_gambar import siapkan_gambar


class EkstraktorFitur:
    def __init__(self):
        self.pembaca = PembacaTeks()

    def ekstrak(self, sumber):
        gambar = siapkan_gambar(sumber)
        peta_ela, selisih = hitung_ela(gambar)
        kotak = self.pembaca.baca(gambar)
        fitur = hitung_fitur_ocr(kotak)
        fitur_ela, indeks_janggal = hitung_fitur_ela(selisih, kotak)
        fitur.update(fitur_ela)
        return {
            "gambar": gambar,
            "peta_ela": peta_ela,
            "kotak": kotak,
            "indeks_janggal": indeks_janggal,
            "fitur": fitur,
        }
