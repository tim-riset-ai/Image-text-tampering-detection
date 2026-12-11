import gc

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from .konfigurasi import BENIH_ACAK, JUMLAH_PUTARAN, UKURAN_MASUKAN_CNN, UKURAN_PAKET
from .perangkat import pilih_perangkat

PERANGKAT = pilih_perangkat()
NORMALISASI = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
UKURAN = (UKURAN_MASUKAN_CNN, UKURAN_MASUKAN_CNN)
TRANSFORMASI_LATIH = transforms.Compose(
    [transforms.Resize(UKURAN), transforms.RandomHorizontalFlip(), transforms.ToTensor(), NORMALISASI]
)
TRANSFORMASI_UJI = transforms.Compose([transforms.Resize(UKURAN), transforms.ToTensor(), NORMALISASI])


class DataPetaELA(Dataset):
    def __init__(self, jalur, label, transformasi):
        self.jalur = list(jalur)
        self.label = list(label)
        self.transformasi = transformasi

    def __len__(self):
        return len(self.jalur)

    def __getitem__(self, urutan):
        gambar = Image.open(self.jalur[urutan]).convert("RGB")
        return self.transformasi(gambar), float(self.label[urutan])


def bangun_model(pakai_bobot_awal):
    bobot = models.MobileNet_V2_Weights.DEFAULT if pakai_bobot_awal else None
    model = models.mobilenet_v2(weights=bobot)
    for parameter in model.features.parameters():
        parameter.requires_grad = False
    for parameter in model.features[-3:].parameters():
        parameter.requires_grad = True
    model.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280, 1))
    return model.to(PERANGKAT)


def latih_cnn(jalur_peta, label):
    torch.manual_seed(BENIH_ACAK)
    model = bangun_model(True)
    pengoptimal = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-3
    )
    pemuat = DataLoader(
        DataPetaELA(jalur_peta, label, TRANSFORMASI_LATIH), batch_size=UKURAN_PAKET, shuffle=True
    )
    fungsi_kesalahan = nn.BCEWithLogitsLoss()
    for putaran in range(1, JUMLAH_PUTARAN + 1):
        model.train()
        model.features[:-3].eval()
        total = 0.0
        for masukan, target in pemuat:
            masukan, target = masukan.to(PERANGKAT), target.float().to(PERANGKAT)
            pengoptimal.zero_grad()
            kesalahan = fungsi_kesalahan(model(masukan).reshape(-1), target)
            kesalahan.backward()
            pengoptimal.step()
            total += kesalahan.item() * len(masukan)
        print(
            f"   Putaran latihan {putaran} dari {JUMLAH_PUTARAN} selesai. "
            f"Tingkat kesalahan rata-rata: {total / len(jalur_peta):.4f}"
        )
    return model


@torch.no_grad()
def prediksi_cnn(model, jalur_peta):
    model.eval()
    pemuat = DataLoader(
        DataPetaELA(jalur_peta, [0] * len(jalur_peta), TRANSFORMASI_UJI), batch_size=UKURAN_PAKET
    )
    hasil = []
    for masukan, _ in pemuat:
        hasil += torch.sigmoid(model(masukan.to(PERANGKAT)).reshape(-1)).cpu().tolist()
    return np.array(hasil)


@torch.no_grad()
def prediksi_satu(model, peta_ela):
    model.eval()
    masukan = TRANSFORMASI_UJI(peta_ela.convert("RGB")).unsqueeze(0).to(PERANGKAT)
    return float(torch.sigmoid(model(masukan)).reshape(-1)[0].item())


def simpan_cnn(model, jalur):
    torch.save(model.state_dict(), jalur)


def muat_cnn(jalur):
    model = bangun_model(False)
    model.load_state_dict(torch.load(jalur, map_location=PERANGKAT))
    model.eval()
    return model


def bebaskan_memori():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
