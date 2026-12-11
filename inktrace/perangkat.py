import torch


def pilih_perangkat():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def tampilkan_perangkat():
    if torch.cuda.is_available():
        sifat = torch.cuda.get_device_properties(0)
        memori = sifat.total_memory / (1024 ** 3)
        print(f"Perangkat pemrosesan: kartu grafis {torch.cuda.get_device_name(0)} ({memori:.1f} GB). Proses akan berjalan lebih cepat.")
        return
    print("Perangkat pemrosesan: prosesor (CPU). Kartu grafis tidak terdeteksi, sehingga proses akan berjalan lebih lambat.")
    if torch.version.cuda is None:
        print("Penyebab yang mungkin: PyTorch yang terpasang adalah versi tanpa dukungan kartu grafis. Jalankan 'python pelatihan/00_cek_perangkat.py' untuk panduan.")
