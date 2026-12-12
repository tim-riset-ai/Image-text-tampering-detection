"""Seret-jatuh (drag and drop) berkas dari Windows Explorer ke jendela Tkinter, tanpa pustaka tambahan."""
import ctypes
from ctypes import wintypes

WM_DROPFILES = 0x0233
GWL_WNDPROC = -4


class PenangkapSeretJatuh:
    def __init__(self, jendela, panggil_balik):
        self.jendela = jendela
        self.panggil_balik = panggil_balik
        self.hwnd = jendela.winfo_id()
        self.proses_lama = None
        self.aktif = False
        try:
            self._pasang()
        except Exception as alasan:       # bukan Windows, atau pemasangan gagal
            print(f"[PERINGATAN] Seret-jatuh tidak aktif: {alasan}")

    def _pasang(self):
        user32 = ctypes.windll.user32
        shell32 = ctypes.windll.shell32

        self.WNDPROC = ctypes.WINFUNCTYPE(
            ctypes.c_longlong, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
        )
        self.proses_baru = self.WNDPROC(self._proses_jendela)

        atur = user32.SetWindowLongPtrW
        atur.argtypes = [wintypes.HWND, ctypes.c_int, self.WNDPROC]
        atur.restype = ctypes.c_void_p

        self.panggil_proses = user32.CallWindowProcW
        self.panggil_proses.argtypes = [ctypes.c_void_p, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self.panggil_proses.restype = ctypes.c_longlong

        shell32.DragAcceptFiles(self.hwnd, True)
        self.proses_lama = atur(self.hwnd, GWL_WNDPROC, self.proses_baru)
        self.aktif = True

    def _proses_jendela(self, hwnd, pesan, wparam, lparam):
        if pesan == WM_DROPFILES:
            shell32 = ctypes.windll.shell32
            jumlah = shell32.DragQueryFileW(wparam, 0xFFFFFFFF, None, 0)
            berkas = []
            for urutan in range(jumlah):
                penyangga = ctypes.create_unicode_buffer(1024)
                shell32.DragQueryFileW(wparam, urutan, penyangga, 1024)
                berkas.append(penyangga.value)
            shell32.DragFinish(wparam)
            if berkas and self.panggil_balik:
                self.jendela.after(10, lambda: self.panggil_balik(berkas))
            return 0
        return self.panggil_proses(self.proses_lama, hwnd, pesan, wparam, lparam)
