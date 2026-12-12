"""
Pemeriksa Dokumen InkTrace - aplikasi desktop (Tkinter/ttk).

Dibangun di atas sistem yang sudah ada di repo ini:
  - pemeriksa : inktrace.PemeriksaDokumen (ELA + CNN MobileNetV2 + EasyOCR + fusi regresi logistik)
  - folder    : data/periksa  (gambar yang akan diperiksa)  dan  output/hasil_pemeriksaan  (hasil tersimpan)
  - ambang    : AMBANG_KEPUTUSAN, AMBANG_RISIKO_SEDANG, AMBANG_RISIKO_TINGGI dari konfigurasi

Alur kerja: kumpulkan banyak gambar ke antrean (tombol, folder, tempel, seret-jatuh), periksa satu per satu
atau sekaligus di utas terpisah, tinjau hasil tiap gambar, lalu simpan ringkasan CSV dan gambar penanda
ke output/hasil_pemeriksaan.
"""
import csv
import json
import os
import queue
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageGrab, ImageTk

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if AKAR not in sys.path:
    sys.path.insert(0, AKAR)

from inktrace.konfigurasi import (
    AMBANG_KEPUTUSAN,
    AMBANG_RISIKO_SEDANG,
    AMBANG_RISIKO_TINGGI,
    EKSTENSI_GAMBAR,
    FOLDER_HASIL_PERIKSA,
    FOLDER_MODEL,
    FOLDER_PERIKSA,
    NAMA_INFO,
)
from inktrace.pengolah_gambar import cari_gambar, siapkan_gambar

from .kompatibilitas import selaraskan_versi_sklearn
from .seret_jatuh import PenangkapSeretJatuh

# ---------------------------------------------------------------- warna & huruf
LATAR = "#F2F4F7"
PANEL = "#FFFFFF"
GARIS = "#D5DAE1"
TEKS = "#1D2430"
REDUP = "#667085"
AKSEN = "#0F4C5C"
AKSEN_GELAP = "#0A3540"
AMAN = "#1E7B4A"
WASPADA = "#B26A00"
BAHAYA = "#B3261E"
GELAP = "#20262E"

HURUF = ("Segoe UI", 10)
HURUF_TEBAL = ("Segoe UI Semibold", 10)
HURUF_KECIL = ("Segoe UI", 9)
HURUF_BESAR = ("Segoe UI Semibold", 22)
HURUF_SEDANG = ("Segoe UI Semibold", 13)
HURUF_TAK_ANDAL = ("Segoe UI Semibold", 17)      # vonis "Tidak dapat ditentukan" lebih panjang, agar muat di jendela 1280 px

WARNA_RISIKO = {"Rendah": AMAN, "Sedang": WASPADA, "Tinggi": BAHAYA}
VONIS_TAK_ANDAL = "Tidak dapat ditentukan"


def persen(x, digit=1):
    return f"{x * 100:.{digit}f}".replace(".", ",") + "%"


def butir_id(butir):
    return f"b{id(butir)}"


class Butir:
    """Satu gambar dalam antrean pemeriksaan."""

    def __init__(self, nama, jalur=None, gambar=None, format_asal=""):
        self.nama = nama
        self.jalur = jalur
        self.gambar = gambar               # PIL RGB (tempelan clipboard, atau pratinjau)
        self.format_asal = format_asal
        self.ukuran = None
        self.status = "belum"             # belum | antre | memeriksa | selesai | galat
        self.hasil = None
        self.diproses = None              # gambar hasil praproses (acuan koordinat area janggal)
        self.lama = None
        self.galat = ""

    @property
    def sumber(self):
        return self.jalur if self.jalur and os.path.exists(self.jalur) else self.gambar

    @property
    def andal(self):
        """ELA hanya bermakna untuk JPEG; PNG, tangkapan layar, dan tempelan clipboard tidak punya jejak kompresinya."""
        return self.format_asal in ("JPEG", "MPO")

    @property
    def vonis_tampil(self):
        return self.hasil["vonis"] if self.andal else VONIS_TAK_ANDAL


# ---------------------------------------------------------------- penampil gambar
class PenampilGambar(tk.Canvas):
    """Kanvas dengan zoom (roda tetikus), geser (seret), dan lapisan kotak area janggal."""

    def __init__(self, induk, petunjuk="Belum ada gambar dipilih"):
        super().__init__(induk, bg=GELAP, highlightthickness=0, cursor="fleur")
        self.petunjuk = petunjuk
        self.pil = None
        self.kotak = []
        self.terpilih = None
        self.tampilkan_kotak = True
        self.skala = 1.0
        self.ox = self.oy = 0.0
        self._foto = None
        self._awal = None
        self.bind("<Configure>", lambda e: self.pas())
        self.bind("<MouseWheel>", self._roda)
        self.bind("<ButtonPress-1>", self._mulai)
        self.bind("<B1-Motion>", self._geser)
        self.bind("<Double-Button-1>", lambda e: self.pas())

    def atur(self, pil, kotak=None, sorot=None):
        baru = pil is not self.pil
        self.pil, self.kotak, self.terpilih = pil, kotak or [], sorot
        if baru:
            self.pas()
        else:
            self._gambar()

    def kosongkan(self):
        self.pil = None
        self._tulis_petunjuk()

    def _tulis_petunjuk(self):
        self.delete("all")
        self.create_text(self.winfo_width() / 2, self.winfo_height() / 2, text=self.petunjuk, fill="#8A94A3", font=HURUF)

    def pas(self):
        if self.pil is None:
            self._tulis_petunjuk()
            return
        lebar, tinggi = max(self.winfo_width(), 50), max(self.winfo_height(), 50)
        self.skala = min((lebar - 16) / self.pil.width, (tinggi - 16) / self.pil.height)
        self.ox = (lebar - self.pil.width * self.skala) / 2
        self.oy = (tinggi - self.pil.height * self.skala) / 2
        self._gambar()

    def _gambar(self):
        self.delete("all")
        if self.pil is None:
            return
        w, h = max(1, int(self.pil.width * self.skala)), max(1, int(self.pil.height * self.skala))
        self._foto = ImageTk.PhotoImage(self.pil.resize((w, h), Image.Resampling.BILINEAR))
        self.create_image(self.ox, self.oy, image=self._foto, anchor="nw")
        if self.tampilkan_kotak:
            for urut, k in enumerate(self.kotak):
                x0, y0 = self.ox + k["x"] * self.skala, self.oy + k["y"] * self.skala
                x1, y1 = x0 + k["lebar"] * self.skala, y0 + k["tinggi"] * self.skala
                aktif = urut == self.terpilih
                self.create_rectangle(x0 - 2, y0 - 2, x1 + 2, y1 + 2, outline="#FFD43B" if aktif else "#19D3FF", width=3 if aktif else 2)
                self.create_text(x0 - 2, y0 - 4, text=str(urut + 1), anchor="sw", fill="#FFD43B" if aktif else "#19D3FF", font=HURUF_TEBAL)

    def _roda(self, e):
        if self.pil is None:
            return
        faktor = 1.15 if e.delta > 0 else 1 / 1.15
        baru = min(8.0, max(0.1, self.skala * faktor))
        faktor = baru / self.skala
        self.ox = e.x - (e.x - self.ox) * faktor
        self.oy = e.y - (e.y - self.oy) * faktor
        self.skala = baru
        self._gambar()

    def _mulai(self, e):
        self._awal = (e.x, e.y, self.ox, self.oy)

    def _geser(self, e):
        if self._awal and self.pil is not None:
            self.ox = self._awal[2] + e.x - self._awal[0]
            self.oy = self._awal[3] + e.y - self._awal[1]
            self._gambar()


# ---------------------------------------------------------------- skala risiko
class SkalaRisiko(tk.Canvas):
    """Pita risiko: zona rendah / sedang / tinggi menurut ambang konfigurasi, dengan penanda peluang."""

    def __init__(self, induk, tinggi=66):
        super().__init__(induk, height=tinggi, bg=PANEL, highlightthickness=0)
        self.nilai = None
        self.tampil = False          # skala baru muncul setelah ada hasil pemeriksaan
        self.warna_penanda = None    # None = ikuti zona risiko; isi bila hasil tidak andal
        self.bind("<Configure>", lambda e: self.gambar())

    def atur(self, nilai, warna_penanda=None):
        self.nilai = nilai
        self.tampil = nilai is not None
        self.warna_penanda = warna_penanda
        self.gambar()

    def gambar(self):
        self.delete("all")
        if not self.tampil:
            return
        lebar = max(self.winfo_width(), 100)
        kiri, kanan, atas, tinggi = 8, lebar - 8, 24, 12
        panjang = kanan - kiri
        zona = [(0, AMBANG_RISIKO_SEDANG, "#9AD2B3"), (AMBANG_RISIKO_SEDANG, AMBANG_RISIKO_TINGGI, "#F2CF8A"), (AMBANG_RISIKO_TINGGI, 1.0, "#E8A19C")]
        for a, b, warna in zona:
            self.create_rectangle(kiri + a * panjang, atas, kiri + b * panjang, atas + tinggi, fill=warna, outline="")
        for t in (AMBANG_RISIKO_SEDANG, AMBANG_KEPUTUSAN, AMBANG_RISIKO_TINGGI):
            x = kiri + t * panjang
            self.create_line(x, atas - 3, x, atas + tinggi + 3, fill=REDUP)
            self.create_text(x, atas + tinggi + 6, text=f"{t:.1f}".replace(".", ","), anchor="n", fill=REDUP, font=HURUF_KECIL)
        self.create_text(kiri, atas + tinggi + 6, text="0", anchor="nw", fill=REDUP, font=HURUF_KECIL)
        self.create_text(kanan, atas + tinggi + 6, text="1", anchor="ne", fill=REDUP, font=HURUF_KECIL)
        if self.nilai is not None:
            x = kiri + min(1.0, max(0.0, self.nilai)) * panjang
            warna = self.warna_penanda or (BAHAYA if self.nilai >= AMBANG_RISIKO_TINGGI else (WASPADA if self.nilai >= AMBANG_RISIKO_SEDANG else AMAN))
            self.create_polygon(x - 6, atas - 14, x + 6, atas - 14, x, atas - 1, fill=warna, outline="")
            self.create_line(x, atas - 1, x, atas + tinggi, fill=warna, width=2)


# ---------------------------------------------------------------- aplikasi
class AplikasiPemeriksa:
    def __init__(self, jendela):
        self.jendela = jendela
        self.k = max(1.0, jendela.winfo_fpixels("1i") / 96.0)     # faktor skala DPI untuk ukuran dalam piksel
        jendela.title("InkTrace · Pemeriksa Dokumen")
        lebar = min(1280, int(jendela.winfo_screenwidth() * 0.96))
        tinggi = min(820, int(jendela.winfo_screenheight() * 0.90))
        jendela.geometry(f"{lebar}x{tinggi}+{max(0, (jendela.winfo_screenwidth() - lebar) // 2)}+{max(0, (jendela.winfo_screenheight() - tinggi) // 4)}")
        jendela.minsize(min(1000, lebar), min(620, tinggi))
        self.px = lambda n: int(n * self.k)
        jendela.configure(bg=LATAR)

        self.pemeriksa = None
        self.model_siap = threading.Event()
        self.pesan = queue.Queue()
        self.tugas = queue.Queue()
        self.butir = []
        self.pilihan = None
        self.nomor_tempel = 0
        self.jumlah_tugas = 0
        self.tugas_selesai = 0

        self._atur_gaya()
        self._bangun_alat()
        self._bangun_status()
        self._bangun_isi()

        jendela.bind("<Control-v>", lambda e: self.tempel())
        jendela.bind("<Control-V>", lambda e: self.tempel())
        jendela.bind("<Control-o>", lambda e: self.tambah_gambar())
        jendela.bind("<Control-Return>", lambda e: self.periksa_semua())
        jendela.bind("<F5>", lambda e: self.periksa_terpilih())
        jendela.bind("<Delete>", lambda e: self.hapus_terpilih())

        jendela.update_idletasks()
        self.penangkap = PenangkapSeretJatuh(jendela, self._berkas_dijatuhkan)

        threading.Thread(target=self._muat_model, daemon=True).start()
        threading.Thread(target=self._pekerja, daemon=True).start()
        self.jendela.after(100, self._putar_pesan)

        os.makedirs(FOLDER_PERIKSA, exist_ok=True)
        awal = cari_gambar(FOLDER_PERIKSA)
        if awal:
            self._tambah_jalur(awal)
            self.status(f"{len(awal)} gambar dari data/periksa dimasukkan ke antrean.")
            self._pilih_pertama_bila_kosong()

        self._segarkan_ringkasan()
        self._tampilkan_model()

    # ============================================================ gaya
    def _atur_gaya(self):
        g = ttk.Style()
        g.theme_use("clam")
        g.configure(".", font=HURUF, background=LATAR, foreground=TEKS)
        g.configure("TFrame", background=LATAR)
        g.configure("Panel.TFrame", background=PANEL)
        g.configure("TLabel", background=LATAR, foreground=TEKS)
        g.configure("Panel.TLabel", background=PANEL, foreground=TEKS)
        g.configure("Redup.TLabel", background=PANEL, foreground=REDUP, font=HURUF_KECIL)
        g.configure("Judul.TLabel", background=PANEL, foreground=TEKS, font=HURUF_SEDANG)
        # tombol sekunder datar (hanya terisi saat disorot), tombol utama berwarna aksen
        g.configure("TButton", padding=(12, 7), background=LATAR, foreground=TEKS, bordercolor=LATAR, lightcolor=LATAR, darkcolor=LATAR, relief="flat", borderwidth=0, focusthickness=0)
        g.map("TButton", background=[("active", "#E1E6EC"), ("disabled", LATAR)], bordercolor=[("active", "#E1E6EC")], lightcolor=[("active", "#E1E6EC")], darkcolor=[("active", "#E1E6EC")], foreground=[("disabled", "#9AA3AF")])
        g.configure("Aksen.TButton", background=AKSEN, foreground="#FFFFFF", bordercolor=AKSEN, lightcolor=AKSEN, darkcolor=AKSEN, padding=(16, 7))
        g.map("Aksen.TButton", background=[("active", AKSEN_GELAP), ("disabled", "#8FB1B9")], bordercolor=[("active", AKSEN_GELAP), ("disabled", "#8FB1B9")], lightcolor=[("active", AKSEN_GELAP), ("disabled", "#8FB1B9")], darkcolor=[("active", AKSEN_GELAP), ("disabled", "#8FB1B9")], foreground=[("disabled", "#E8F0F2")])
        g.configure("TSeparator", background=GARIS)
        g.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEKS, rowheight=28, bordercolor=GARIS, font=HURUF)
        g.configure("Treeview.Heading", background="#E9EDF2", foreground=REDUP, font=HURUF_TEBAL, relief="flat", padding=(8, 5))
        g.map("Treeview", background=[("selected", "#D6E6EA")], foreground=[("selected", TEKS)])
        g.configure("TNotebook", background=LATAR, borderwidth=0)
        g.configure("TNotebook.Tab", padding=(16, 7), background="#E4E8EE", foreground=REDUP, font=HURUF)
        g.map("TNotebook.Tab", background=[("selected", PANEL)], foreground=[("selected", TEKS)], expand=[("selected", [0, 0, 0, 0])], padding=[("selected", (16, 7)), ("!selected", (16, 7))])
        g.configure("Horizontal.TProgressbar", troughcolor="#DDE2E8", background=AKSEN, bordercolor=GARIS, lightcolor=AKSEN, darkcolor=AKSEN)
        g.configure("TCheckbutton", background=PANEL, foreground=TEKS)

    # ============================================================ bangun UI
    def _bangun_alat(self):
        bar = ttk.Frame(self.jendela, padding=(14, 10))
        bar.pack(fill="x", side="top")
        def pemisah():
            ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=10, pady=4)

        ttk.Button(bar, text="Tambah gambar…", command=self.tambah_gambar).pack(side="left")
        ttk.Button(bar, text="Tambah folder…", command=self.tambah_folder).pack(side="left")
        ttk.Button(bar, text="Tempel (Ctrl+V)", command=self.tempel).pack(side="left")
        pemisah()
        self.btn_terpilih = ttk.Button(bar, text="Periksa terpilih", command=self.periksa_terpilih)
        self.btn_terpilih.pack(side="left", padx=(0, 6))
        self.btn_semua = ttk.Button(bar, text="Periksa semua", style="Aksen.TButton", command=self.periksa_semua)
        self.btn_semua.pack(side="left")
        pemisah()
        self.btn_hapus = ttk.Button(bar, text="Hapus dari antrean", command=self.hapus_terpilih)
        self.btn_hapus.pack(side="left")
        self.btn_buka_hasil = ttk.Button(bar, text="Buka folder hasil", command=self.buka_folder_hasil)
        self.btn_buka_hasil.pack(side="right")
        self.btn_simpan = ttk.Button(bar, text="Simpan hasil…", command=self.simpan_hasil)
        self.btn_simpan.pack(side="right", padx=(0, 6))

    def _bangun_isi(self):
        panel = tk.PanedWindow(self.jendela, orient="horizontal", bg=LATAR, sashwidth=6, bd=0, sashrelief="flat")
        panel.pack(fill="both", expand=True, padx=14, pady=(0, 6))

        # ---------- kiri: antrean
        kiri = ttk.Frame(panel, style="Panel.TFrame")
        panel.add(kiri, minsize=self.px(380), width=self.px(470))
        kepala = ttk.Frame(kiri, style="Panel.TFrame", padding=(12, 10, 12, 4))
        kepala.pack(fill="x")
        ttk.Label(kepala, text="Antrean pemeriksaan", style="Judul.TLabel").pack(side="left")
        self.lbl_jumlah = ttk.Label(kiri, text="0 gambar", style="Redup.TLabel", padding=(12, 0, 12, 6))
        self.lbl_jumlah.pack(fill="x")

        kolom = ("nama", "vonis", "peluang", "risiko")
        self.tabel = ttk.Treeview(kiri, columns=kolom, show="headings", selectmode="browse")
        for kunci, teks, lebar, rata in (("nama", "Berkas", 105, "w"), ("vonis", "Vonis", 130, "w"), ("peluang", "Peluang", 70, "e"), ("risiko", "Risiko", 58, "w")):
            self.tabel.heading(kunci, text=teks, anchor=rata)
            self.tabel.column(kunci, width=self.px(lebar), anchor=rata, stretch=(kunci == "nama"))
        gulir = ttk.Scrollbar(kiri, orient="vertical", command=self.tabel.yview)
        self.tabel.configure(yscrollcommand=gulir.set)
        gulir.pack(side="right", fill="y", pady=(0, 8))
        self.tabel.pack(fill="both", expand=True, padx=(8, 0), pady=(0, 8))
        self.tabel.tag_configure("asli", foreground=AMAN)
        self.tabel.tag_configure("sedang", foreground=WASPADA)
        self.tabel.tag_configure("manip", foreground=BAHAYA)
        self.tabel.tag_configure("antre", foreground=REDUP)
        self.tabel.tag_configure("galat", foreground=BAHAYA)
        self.tabel.bind("<<TreeviewSelect>>", lambda e: self._pilih())
        self.lbl_kosong = tk.Label(
            kiri, text="Antrean masih kosong.\n\nSeret gambar atau folder ke jendela ini,\ntekan Ctrl+V, atau pakai tombol di atas.\n\nGambar di folder data/periksa\notomatis masuk saat aplikasi dibuka.",
            bg=PANEL, fg=REDUP, font=HURUF, justify="center",
        )
        self.lbl_kosong.place(relx=0.5, rely=0.5, anchor="center")

        # ---------- kanan: detail
        kanan = ttk.Frame(panel, style="Panel.TFrame")
        panel.add(kanan, minsize=self.px(560))

        ringkas = ttk.Frame(kanan, style="Panel.TFrame", padding=(16, 12, 16, 4))
        ringkas.pack(fill="x")
        baris1 = ttk.Frame(ringkas, style="Panel.TFrame")
        baris1.pack(fill="x")
        self.lbl_nama = ttk.Label(baris1, text="Belum ada gambar dipilih", style="Judul.TLabel")
        self.lbl_nama.pack(side="left")
        self.lbl_meta = ttk.Label(baris1, text="", style="Redup.TLabel")
        self.lbl_meta.pack(side="right")

        baris2 = ttk.Frame(ringkas, style="Panel.TFrame")
        baris2.pack(fill="x", pady=(8, 0))
        self.lbl_vonis = tk.Label(baris2, text="–", bg=PANEL, fg=REDUP, font=HURUF_BESAR, anchor="w")
        self.lbl_vonis.pack(side="left")
        samping = ttk.Frame(baris2, style="Panel.TFrame")
        samping.pack(side="right")
        self.lbl_peluang = tk.Label(samping, text="", bg=PANEL, fg=TEKS, font=HURUF_SEDANG, anchor="e")
        self.lbl_peluang.pack(anchor="e")
        self.lbl_risiko = tk.Label(samping, text="", bg=PANEL, fg=REDUP, font=HURUF, anchor="e")
        self.lbl_risiko.pack(anchor="e")

        self.skala_risiko = SkalaRisiko(ringkas)
        self.skala_risiko.pack(fill="x", pady=(6, 0))

        self.lbl_peringatan = tk.Label(ringkas, text="", bg="#FFF3D6", fg="#7A4B00", font=HURUF_KECIL, justify="left", anchor="w", wraplength=self.px(720), padx=10, pady=6)
        # bungkus teks mengikuti lebar panel (bukan angka tetap) agar tidak terpotong di jendela sempit
        self.lbl_peringatan.bind("<Configure>", lambda e: self.lbl_peringatan.config(wraplength=max(200, e.width - 24)))

        self.lbl_angka = ttk.Label(ringkas, text="", style="Redup.TLabel")
        self.lbl_angka.pack(fill="x", pady=(4, 0))

        self.buku = ttk.Notebook(kanan)
        self.buku.pack(fill="both", expand=True, padx=12, pady=(8, 12))

        # tab gambar
        tab_gambar = ttk.Frame(self.buku, style="Panel.TFrame")
        self.buku.add(tab_gambar, text="Gambar")
        atas = ttk.Frame(tab_gambar, style="Panel.TFrame", padding=(8, 6))
        atas.pack(fill="x")
        self.var_kotak = tk.BooleanVar(value=True)
        ttk.Checkbutton(atas, text="Tandai area teks janggal", variable=self.var_kotak, command=self._ganti_kotak).pack(side="left")
        ttk.Label(atas, text="Roda: zoom · seret: geser · klik ganda: pas", style="Redup.TLabel").pack(side="right")
        self.penampil = PenampilGambar(tab_gambar)
        self.penampil.pack(fill="both", expand=True)

        # tab ELA
        tab_ela = ttk.Frame(self.buku, style="Panel.TFrame")
        self.buku.add(tab_ela, text="Peta ELA")
        self.penampil_ela = PenampilGambar(tab_ela, petunjuk="Peta ELA muncul setelah gambar diperiksa")
        self.penampil_ela.tampilkan_kotak = False
        self.penampil_ela.pack(fill="both", expand=True)

        # tab temuan
        tab_temuan = ttk.Frame(self.buku, style="Panel.TFrame")
        self.buku.add(tab_temuan, text="Temuan")
        self.teks_temuan = self._teks_gulir(tab_temuan, spacing3=6)
        self.teks_temuan.tag_configure("judul", font=HURUF_TEBAL, spacing1=8)
        self.teks_temuan.tag_configure("redup", foreground=REDUP)
        self.teks_temuan.config(state="disabled")

        # tab area janggal
        tab_area = ttk.Frame(self.buku, style="Panel.TFrame")
        self.buku.add(tab_area, text="Area janggal")
        self.tabel_area = ttk.Treeview(tab_area, columns=("no", "teks", "posisi", "ukuran"), show="headings", selectmode="browse")
        for kunci, teks, lebar, rata in (("no", "#", 40, "center"), ("teks", "Teks terbaca", 300, "w"), ("posisi", "Posisi (x, y)", 130, "w"), ("ukuran", "Ukuran (l × t)", 130, "w")):
            self.tabel_area.heading(kunci, text=teks)
            self.tabel_area.column(kunci, width=self.px(lebar), anchor=rata, stretch=(kunci == "teks"))
        self.tabel_area.pack(fill="both", expand=True, padx=8, pady=8)
        self.tabel_area.tag_configure("redup", foreground=REDUP)
        self.tabel_area.bind("<<TreeviewSelect>>", lambda e: self._sorot_area())

        # tab model
        tab_model = ttk.Frame(self.buku, style="Panel.TFrame")
        self.buku.add(tab_model, text="Model")
        self.teks_model = self._teks_gulir(tab_model, spacing3=4)
        self.teks_model.tag_configure("judul", font=HURUF_TEBAL, spacing1=8)
        self.teks_model.tag_configure("redup", foreground=REDUP)
        self.teks_model.config(state="disabled")

    @staticmethod
    def _teks_gulir(induk, **opsi):
        gulir = ttk.Scrollbar(induk, orient="vertical")
        teks = tk.Text(induk, bg=PANEL, fg=TEKS, font=HURUF, bd=0, wrap="word", padx=16, pady=12, yscrollcommand=gulir.set, **opsi)
        gulir.config(command=teks.yview)
        gulir.pack(side="right", fill="y")
        teks.pack(side="left", fill="both", expand=True)
        return teks

    def _bangun_status(self):
        bar = tk.Frame(self.jendela, bg="#E4E8EE")
        bar.pack(fill="x", side="bottom")
        self.lbl_status = tk.Label(bar, text="Memuat model…", bg="#E4E8EE", fg=TEKS, font=HURUF_KECIL, anchor="w", padx=14, pady=5)
        self.lbl_status.pack(side="left", fill="x", expand=True)
        self.lbl_model = tk.Label(bar, text="Model: memuat", bg="#E4E8EE", fg=WASPADA, font=HURUF_TEBAL, padx=14)
        self.lbl_model.pack(side="right")
        self.progres = ttk.Progressbar(bar, length=160, mode="determinate")

    def status(self, teks, galat=False):
        self.lbl_status.config(text=teks, fg=BAHAYA if galat else TEKS)

    # ============================================================ model & pekerja
    def _muat_model(self):
        try:
            from inktrace import PemeriksaDokumen

            pemeriksa = PemeriksaDokumen()
            selaraskan_versi_sklearn(pemeriksa)
            self.pemeriksa = pemeriksa
            self.pesan.put(("model_siap", None))
            self.model_siap.set()
        except Exception as alasan:
            self.pesan.put(("model_galat", str(alasan)))

    def _pekerja(self):
        while True:
            butir = self.tugas.get()
            self.model_siap.wait()
            if butir.status != "antre":          # dihapus / dibatalkan
                self.pesan.put(("lewati", butir))
                continue
            self.pesan.put(("mulai", butir))
            mulai = time.time()
            try:
                sumber = butir.sumber
                hasil = self.pemeriksa.periksa(sumber)
                diproses = siapkan_gambar(sumber)
                self.pesan.put(("selesai", (butir, hasil, diproses, time.time() - mulai)))
            except Exception as alasan:
                self.pesan.put(("galat", (butir, str(alasan))))

    def _putar_pesan(self):
        try:
            while True:
                jenis, isi = self.pesan.get_nowait()
                if jenis == "model_siap":
                    self.lbl_model.config(text="Model: siap", fg=AMAN)
                    self.status("Model siap. Tambahkan gambar ke antrean untuk diperiksa.")
                elif jenis == "model_galat":
                    self.lbl_model.config(text="Model: gagal", fg=BAHAYA)
                    self.status(f"Model gagal dimuat: {isi}", galat=True)
                    messagebox.showerror("Model gagal dimuat", f"{isi}\n\nPastikan folder output/model berisi cnn_final.pt dan fusi_final.joblib.")
                elif jenis == "mulai":
                    isi.status = "memeriksa"
                    self._perbarui_baris(isi)
                    self.status(f"Memeriksa {isi.nama}…")
                elif jenis == "selesai":
                    butir, hasil, diproses, lama = isi
                    butir.hasil, butir.diproses, butir.lama, butir.status = hasil, diproses, lama, "selesai"
                    self._tugas_beres()
                    self._perbarui_baris(butir)
                    if butir is self.pilihan:
                        self._tampilkan(butir)
                elif jenis == "galat":
                    butir, alasan = isi
                    butir.status, butir.galat = "galat", alasan
                    self._tugas_beres()
                    self._perbarui_baris(butir)
                    self.status(f"Gagal memeriksa {butir.nama}: {alasan}", galat=True)
                    if butir is self.pilihan:
                        self._tampilkan(butir)
                elif jenis == "lewati":
                    self._tugas_beres()
        except queue.Empty:
            pass
        self.jendela.after(100, self._putar_pesan)

    def _tugas_beres(self):
        self.tugas_selesai += 1
        self.progres["value"] = self.tugas_selesai
        if self.tugas_selesai >= self.jumlah_tugas:
            self.progres.pack_forget()
            self.jumlah_tugas = self.tugas_selesai = 0
            selesai = [b for b in self.butir if b.status == "selesai"]
            self.status(f"Pemeriksaan selesai. {len(selesai)} gambar sudah diperiksa.")
        self._segarkan_ringkasan()

    # ============================================================ antrean
    def _tambah_jalur(self, daftar):
        ada = {b.jalur for b in self.butir if b.jalur}
        baru = 0
        for jalur in daftar:
            jalur = os.path.normpath(jalur)
            if jalur in ada:
                continue
            try:
                with Image.open(jalur) as im:
                    format_asal = (im.format or "").upper()
                    ukuran = im.size
            except Exception:
                continue
            butir = Butir(os.path.basename(jalur), jalur=jalur, format_asal=format_asal)
            butir.ukuran = ukuran
            self.butir.append(butir)
            self._sisipkan_baris(butir)
            baru += 1
        self._segarkan_ringkasan()
        return baru

    def tambah_gambar(self):
        awal = FOLDER_PERIKSA if os.path.isdir(FOLDER_PERIKSA) else AKAR
        daftar = filedialog.askopenfilenames(
            title="Pilih gambar yang akan diperiksa", initialdir=awal,
            filetypes=[("Berkas gambar", "*.jpg *.jpeg *.png *.webp *.bmp"), ("Semua berkas", "*.*")],
        )
        if daftar:
            baru = self._tambah_jalur(list(daftar))
            self.status(f"{baru} gambar ditambahkan ke antrean.")
            self._pilih_pertama_bila_kosong()

    def tambah_folder(self):
        folder = filedialog.askdirectory(title="Pilih folder berisi gambar", initialdir=FOLDER_PERIKSA if os.path.isdir(FOLDER_PERIKSA) else AKAR)
        if folder:
            baru = self._tambah_jalur(cari_gambar(folder))
            self.status(f"{baru} gambar dari folder ditambahkan ke antrean.")
            self._pilih_pertama_bila_kosong()

    def tempel(self):
        try:
            isi = ImageGrab.grabclipboard()
        except Exception as alasan:
            self.status(f"Gagal membaca clipboard: {alasan}", galat=True)
            return
        if isinstance(isi, Image.Image):
            self.nomor_tempel += 1
            butir = Butir(f"tempel-{self.nomor_tempel}.png", gambar=isi.convert("RGB"), format_asal="")
            butir.ukuran = isi.size
            self.butir.append(butir)
            self._sisipkan_baris(butir)
            self._segarkan_ringkasan()
            self.status("Gambar dari clipboard ditambahkan ke antrean.")
            self.tabel.selection_set(butir_id(butir))
            return
        if isinstance(isi, list):
            baru = self._tambah_jalur([j for j in isi if os.path.isfile(j) and self._gambar_sah(j)])
            if baru:
                self.status(f"{baru} berkas dari clipboard ditambahkan ke antrean.")
                self._pilih_pertama_bila_kosong()
                return
        self.status("Tidak ada gambar yang valid di clipboard.", galat=True)

    def _berkas_dijatuhkan(self, daftar):
        semua = []
        for j in daftar:
            if os.path.isdir(j):
                semua.extend(cari_gambar(j))
            elif self._gambar_sah(j):
                semua.append(j)
        if not semua:
            self.status("Yang dijatuhkan bukan gambar (JPG, PNG, WEBP, BMP) atau folder berisi gambar.", galat=True)
            return
        baru = self._tambah_jalur(semua)
        self.status(f"{baru} gambar ditambahkan ke antrean.")
        self._pilih_pertama_bila_kosong()

    @staticmethod
    def _gambar_sah(jalur):
        return os.path.splitext(jalur)[1].lower() in EKSTENSI_GAMBAR

    def _pilih_pertama_bila_kosong(self):
        if self.pilihan is None and self.butir:
            self.tabel.selection_set(butir_id(self.butir[0]))

    def hapus_terpilih(self):
        if self.pilihan is None:
            return
        butir = self.pilihan
        if butir.status in ("memeriksa", "antre"):
            self.status("Gambar sedang diperiksa atau menunggu giliran; tunggu hingga selesai.", galat=True)
            return
        self.butir.remove(butir)
        self.tabel.delete(butir_id(butir))
        self.pilihan = None
        self._kosongkan_detail()
        self._segarkan_ringkasan()
        if self.butir:
            self.tabel.selection_set(butir_id(self.butir[0]))

    # ---- baris tabel
    def _sisipkan_baris(self, butir):
        self.tabel.insert("", "end", iid=butir_id(butir), values=self._nilai_baris(butir), tags=self._tag_baris(butir))

    def _perbarui_baris(self, butir):
        if self.tabel.exists(butir_id(butir)):
            self.tabel.item(butir_id(butir), values=self._nilai_baris(butir), tags=self._tag_baris(butir))

    @staticmethod
    def _nilai_baris(b):
        if b.status == "selesai":
            peluang = persen(b.hasil["peluang_manipulasi"])
            vonis = b.vonis_tampil if b.andal else "Tak dapat ditentukan"      # versi pendek agar muat di kolom
            return (b.nama, vonis, peluang if b.andal else "(" + peluang + ")", b.hasil["tingkat_risiko"] if b.andal else "–")
        return (b.nama, {"belum": "Belum diperiksa", "antre": "Menunggu…", "memeriksa": "Memeriksa…", "galat": "Gagal"}.get(b.status, b.status), "", "")

    @staticmethod
    def _tag_baris(b):
        # warna baris mengikuti tingkat risiko (sama dengan skala di panel kanan), bukan vonis biner
        if b.status == "selesai":
            if not b.andal:
                return ("antre",)
            return {"Tinggi": ("manip",), "Sedang": ("sedang",)}.get(b.hasil["tingkat_risiko"], ("asli",))
        return ("galat",) if b.status == "galat" else ("antre",)

    def _segarkan_ringkasan(self):
        n = len(self.butir)
        selesai = sum(1 for b in self.butir if b.status == "selesai")
        manip = sum(1 for b in self.butir if b.status == "selesai" and b.andal and b.hasil["vonis"] == "Dimanipulasi")
        tak_andal = sum(1 for b in self.butir if b.status == "selesai" and not b.andal)
        ringkas = f"{n} gambar"
        if selesai:
            ringkas += f"  ·  {selesai} diperiksa  ·  {manip} dimanipulasi"
            if tak_andal:
                ringkas += f"  ·  {tak_andal} tak dapat ditentukan"
        self.lbl_jumlah.config(text=ringkas)
        if n:
            self.lbl_kosong.place_forget()
        else:
            self.lbl_kosong.place(relx=0.5, rely=0.5, anchor="center")
        sibuk = self.jumlah_tugas > 0
        self.btn_semua.config(state="disabled" if sibuk else "normal")
        self.btn_simpan.config(state="normal" if selesai else "disabled")

    # ============================================================ pemeriksaan
    def _antrekan(self, daftar):
        daftar = [b for b in daftar if b.status in ("belum", "galat", "selesai")]
        if not daftar:
            self.status("Tidak ada gambar yang perlu diperiksa.")
            return
        if self.jumlah_tugas == 0:
            self.tugas_selesai = 0
        self.jumlah_tugas += len(daftar)
        self.progres.config(maximum=self.jumlah_tugas, value=self.tugas_selesai)
        if self.jumlah_tugas > 1:
            self.progres.pack(side="right", padx=(0, 10), pady=5)
        for b in daftar:
            b.status = "antre"
            self._perbarui_baris(b)
            self.tugas.put(b)
        if not self.model_siap.is_set():
            self.status("Menunggu model selesai dimuat, lalu pemeriksaan dimulai otomatis…")
        self._segarkan_ringkasan()

    def periksa_terpilih(self):
        if self.pilihan is not None:
            self._antrekan([self.pilihan])

    def periksa_semua(self):
        self._antrekan([b for b in self.butir if b.status in ("belum", "galat")])

    # ============================================================ detail
    def _pilih(self):
        pilih = self.tabel.selection()
        butir = next((b for b in self.butir if butir_id(b) == (pilih[0] if pilih else None)), None)
        self.pilihan = butir
        if butir is None:
            self._kosongkan_detail()
        else:
            self._tampilkan(butir)

    def _kosongkan_detail(self):
        self.lbl_nama.config(text="Belum ada gambar dipilih")
        self.lbl_meta.config(text="")
        self.lbl_vonis.config(text="–", fg=REDUP)
        self.lbl_peluang.config(text="")
        self.lbl_risiko.config(text="")
        self.lbl_angka.config(text="")
        self.lbl_peringatan.pack_forget()
        self.skala_risiko.atur(None)
        self.penampil.kosongkan()
        self.penampil_ela.kosongkan()
        self._isi_teks(self.teks_temuan, [])
        self.tabel_area.delete(*self.tabel_area.get_children())

    def _gambar_tampil(self, butir):
        if butir.diproses is not None:
            return butir.diproses
        if butir.gambar is None and butir.jalur:
            try:
                with Image.open(butir.jalur) as im:
                    butir.gambar = im.convert("RGB")
            except Exception:
                return None
        return butir.gambar

    def _tampilkan(self, butir):
        meta = []
        if butir.ukuran:
            meta.append(f"{butir.ukuran[0]} × {butir.ukuran[1]} px")
        meta.append(butir.format_asal or "gambar clipboard")
        self.lbl_nama.config(text=butir.nama)
        self.lbl_meta.config(text=" · ".join(meta))
        gambar = self._gambar_tampil(butir)

        if butir.status != "selesai":
            teks = {"belum": "Belum diperiksa", "antre": "Menunggu giliran…", "memeriksa": "Sedang diperiksa…", "galat": "Pemeriksaan gagal"}.get(butir.status, "")
            self.lbl_vonis.config(text=teks, fg=BAHAYA if butir.status == "galat" else REDUP, font=HURUF_SEDANG)
            self.lbl_peluang.config(text="")
            self.lbl_risiko.config(text="")
            self.lbl_angka.config(text=butir.galat if butir.status == "galat" else "Tekan “Periksa terpilih” (F5) atau “Periksa semua”.")
            self.lbl_peringatan.pack_forget()
            self.skala_risiko.atur(None)
            if gambar:
                self.penampil.atur(gambar)
            else:
                self.penampil.kosongkan()
            self.penampil_ela.kosongkan()
            self._isi_teks(self.teks_temuan, [])
            self.tabel_area.delete(*self.tabel_area.get_children())
            return

        hasil = butir.hasil
        peluang, risiko = hasil["peluang_manipulasi"], hasil["tingkat_risiko"]
        andal = butir.andal
        if andal:
            warna = WARNA_RISIKO.get(risiko, REDUP)
            self.lbl_vonis.config(text=hasil["vonis"], fg=warna, font=HURUF_BESAR)
            self.lbl_peluang.config(text=f"Peluang manipulasi {persen(peluang)}")
            self.lbl_risiko.config(text=f"Tingkat risiko: {risiko}", fg=warna)
        else:
            # bukan JPEG: jangan beri vonis tegas, tampilkan keluaran model sebagai angka indikatif saja
            self.lbl_vonis.config(text=VONIS_TAK_ANDAL, fg=WASPADA, font=HURUF_TAK_ANDAL)
            self.lbl_peluang.config(text=f"Keluaran model {persen(peluang)}")
            self.lbl_risiko.config(text="Tidak andal: bukan JPEG", fg=WASPADA)
        self.skala_risiko.atur(peluang, None if andal else REDUP)
        bagian = [f"Skor CNN {persen(hasil['skor_cnn'])}"]
        if hasil.get("jumlah_teks") is not None:
            bagian.append(f"{hasil['jumlah_teks']} teks terbaca")
        bagian += [f"{len(hasil['area_janggal'])} area janggal", f"{butir.lama:.1f}".replace(".", ",") + " detik"]
        self.lbl_angka.config(text="   ·   ".join(bagian))

        peringatan = self._peringatan(butir)
        if peringatan:
            # banner cukup satu kalimat ringkas; penjelasan lengkap ada di tab Temuan
            self.lbl_peringatan.config(text="  ".join(singkat for singkat, _ in peringatan))
            self.lbl_peringatan.pack(fill="x", pady=(10, 0), before=self.lbl_angka)
        else:
            self.lbl_peringatan.pack_forget()

        # pada gambar non-JPEG, kotak area janggal hanya derau; tampilkan hanya bila pengguna menyalakannya
        self.var_kotak.set(andal)
        self.penampil.tampilkan_kotak = andal
        self.penampil.atur(butir.diproses, hasil["area_janggal"])
        self.penampil_ela.atur(hasil["peta_ela"].convert("RGB"))

        baris = [("Temuan", "judul")] + [("• " + t, None) for t in hasil["temuan"]]
        if andal and hasil["vonis"] == "Dimanipulasi" and not hasil["area_janggal"]:
            baris.append(("• Tidak ada kotak teks yang ditandai: skor CNN dihitung dari seluruh peta ELA, sehingga model tidak menunjuk lokasi suntingan. Periksa tab “Peta ELA” secara manual.", None))
        if peringatan:
            baris += [("Catatan keandalan", "judul")] + [("• " + rinci, None) for _, rinci in peringatan]
        baris += [("Cara membaca", "judul"),
                  (f"Vonis “Dimanipulasi” bila peluang ≥ {str(AMBANG_KEPUTUSAN).replace('.', ',')}. Risiko sedang mulai {str(AMBANG_RISIKO_SEDANG).replace('.', ',')}, "
                   f"tinggi mulai {str(AMBANG_RISIKO_TINGGI).replace('.', ',')}. Ini indikasi berbasis model, bukan bukti hukum.", "redup")]
        self._isi_teks(self.teks_temuan, baris)

        self.tabel_area.delete(*self.tabel_area.get_children())
        if not hasil["area_janggal"]:
            self.tabel_area.insert("", "end", iid="kosong", values=("", "Tidak ada area teks yang ditandai", "", ""), tags=("redup",))
        for urut, a in enumerate(hasil["area_janggal"], 1):
            self.tabel_area.insert("", "end", iid=str(urut - 1), values=(urut, (a.get("teks") or "").strip() or "(tanpa teks)", f"{a['x']}, {a['y']}", f"{a['lebar']} × {a['tinggi']}"))

    @staticmethod
    def _peringatan(butir):
        """Daftar (ringkas untuk banner, rinci untuk tab Temuan)."""
        p = []
        if not butir.andal:
            p.append((
                "Bukan JPEG (PNG atau tangkapan layar): ELA tidak punya jejak kompresi untuk dibaca, jadi angka ini hanya indikatif. Rincian di tab Temuan.",
                "Gambar bukan JPEG (mis. PNG atau tangkapan layar). ELA bergantung pada jejak kompresi JPEG; pada data tim, ketepatan model pada PNG mendekati tebakan acak, sehingga vonis tidak ditampilkan.",
            ))
        if butir.hasil and butir.hasil.get("jumlah_teks", 1) == 0:
            kalimat = "Tidak ada teks yang terbaca, sehingga fitur teks (OCR) tidak berperan."
            p.append((kalimat, kalimat))
        return p

    def _ganti_kotak(self):
        self.penampil.tampilkan_kotak = self.var_kotak.get()
        self.penampil._gambar()

    def _sorot_area(self):
        pilih = self.tabel_area.selection()
        if pilih and pilih[0] == "kosong":
            return
        self.penampil.terpilih = int(pilih[0]) if pilih else None
        self.penampil._gambar()
        self.buku.select(0)

    @staticmethod
    def _isi_teks(widget, baris):
        widget.config(state="normal")
        widget.delete("1.0", "end")
        for teks, gaya in baris:
            widget.insert("end", teks + "\n", gaya or ())
        widget.config(state="disabled")

    # ============================================================ model
    def _tampilkan_model(self):
        jalur = os.path.join(FOLDER_MODEL, NAMA_INFO)
        if not os.path.exists(jalur):
            self._isi_teks(self.teks_model, [("Berkas info_model.json belum ada. Jalankan pelatihan terlebih dahulu.", "redup")])
            return
        with open(jalur, encoding="utf-8") as berkas:
            info = json.load(berkas)
        baris = [
            ("Pelatihan", "judul"),
            (f"Dilatih pada {info['tanggal_pelatihan']} dengan {info['jumlah_gambar_latih']} gambar ({', '.join(f'{k}: {v}' for k, v in info['jumlah_per_kelas'].items())}).", None),
            (f"CNN MobileNetV2, masukan {info['ukuran_masukan_cnn']} × {info['ukuran_masukan_cnn']} px, {info['jumlah_putaran_latihan']} putaran latihan. Ambang keputusan {str(info['ambang_keputusan']).replace('.', ',')}.", None),
            ("Hasil validasi silang 5-lipatan (dikelompokkan per pasangan gambar)", "judul"),
        ]
        for b in info["hasil_latihan_percobaan"]:
            baris.append((f"• {b['Metode']}: akurasi {persen(b['Akurasi'])}, presisi {persen(b['Presisi'])}, recall {persen(b['Recall'])}, F1 " + f"{b['F1']:.3f}".replace(".", ","), None))
        baris += [
            ("Keterbatasan", "judul"),
            ("Angka di atas adalah hasil validasi silang pada data latih tim (gambar JPEG). Pada tangkapan layar PNG ketepatan mendekati tebakan acak karena ELA bergantung pada jejak kompresi JPEG, sehingga aplikasi tidak memberi vonis untuk gambar non-JPEG. Performa di luar data tim belum diuji.", "redup"),
        ]
        self._isi_teks(self.teks_model, baris)

    # ============================================================ simpan hasil
    def simpan_hasil(self):
        selesai = [b for b in self.butir if b.status == "selesai"]
        if not selesai:
            return
        cap = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder = os.path.join(FOLDER_HASIL_PERIKSA, cap)
        os.makedirs(folder, exist_ok=True)
        jalur_csv = os.path.join(folder, "ringkasan_pemeriksaan.csv")
        with open(jalur_csv, "w", newline="", encoding="utf-8-sig") as berkas:
            tulis = csv.writer(berkas)
            tulis.writerow(["berkas", "vonis", "vonis_model", "keandalan", "peluang_manipulasi", "tingkat_risiko", "skor_cnn", "jumlah_teks", "jumlah_area_janggal", "temuan"])
            for b in selesai:
                h = b.hasil
                keandalan = "JPEG" if b.andal else "Rendah (bukan JPEG)"
                tulis.writerow([b.nama, b.vonis_tampil, h["vonis"], keandalan, f"{h['peluang_manipulasi']:.4f}", h["tingkat_risiko"], f"{h['skor_cnn']:.4f}", h.get("jumlah_teks", ""), len(h["area_janggal"]), " | ".join(h["temuan"])])
        for b in selesai:
            dasar = os.path.splitext(b.nama)[0]
            b.hasil["gambar_penanda"].save(os.path.join(folder, f"{dasar}_penanda.png"))
            b.hasil["peta_ela"].save(os.path.join(folder, f"{dasar}_ela.png"))
        self.status(f"Hasil {len(selesai)} gambar disimpan di output/hasil_pemeriksaan/{cap}")
        try:
            os.startfile(folder)
        except Exception:
            pass

    def buka_folder_hasil(self):
        os.makedirs(FOLDER_HASIL_PERIKSA, exist_ok=True)
        try:
            os.startfile(FOLDER_HASIL_PERIKSA)
        except Exception as alasan:
            self.status(f"Tidak dapat membuka folder: {alasan}", galat=True)


def jalankan():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)      # teks tajam di layar beresolusi tinggi
    except Exception:
        pass
    jendela = tk.Tk()
    AplikasiPemeriksa(jendela)
    jendela.mainloop()
