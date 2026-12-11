import os
import sys

AKAR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, AKAR)

import torch


def main():
    print(f"Versi PyTorch terpasang : {torch.__version__}")
    print(f"Dukungan kartu grafis   : {'ada' if torch.version.cuda else 'tidak ada (versi CPU)'}")
    if torch.cuda.is_available():
        sifat = torch.cuda.get_device_properties(0)
        print(f"Kartu grafis terdeteksi : {torch.cuda.get_device_name(0)} ({sifat.total_memory / (1024 ** 3):.1f} GB)")
        print("\nSiap. Pelatihan dan pembacaan teks akan memakai kartu grafis.")
        return
    print("Kartu grafis terdeteksi : tidak ada")
    if torch.version.cuda is None:
        print("\nPenyebab: PyTorch yang terpasang adalah versi CPU. Jalankan dua perintah berikut:")
        print("   pip uninstall -y torch torchvision")
        print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126")
        print("Jika perintah di atas gagal, ambil perintah yang sesuai dari https://pytorch.org/get-started/locally/")
    else:
        print("\nPenyebab: PyTorch sudah mendukung kartu grafis, tetapi driver NVIDIA tidak terbaca.")
        print("Perbarui driver NVIDIA, lalu mulai ulang komputer dan jalankan skrip ini lagi.")


if __name__ == "__main__":
    main()
