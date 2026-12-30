"""İki modelin ve tüm scriptlerin ortak kullandığı parçalar: model kurma ve veri yükleyiciler."""
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# Kopyalar temizlenmiş ayrım (TVT_KOD_temiz.py). Eski, sızıntılı ayrım: Desktop\TVT
ROOT = r"C:\Users\ardac\Desktop\TVT_temiz"
OUT = r"C:\Users\ardac\Desktop\sonuclar_temiz"   # eski sonuçlar Desktop\sonuclar içinde duruyor
MODELLER = ["mobilenet_v3_small", "efficientnet_b0"]


def seed_sabitle(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def model_kur(ad, sinif_sayisi):
    """Ön-eğitimli modeli yükler, tüm katmanları dondurur, yalnız son sınıflandırma katmanını değiştirir."""
    if ad == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        m = models.mobilenet_v3_small(weights=w)
        for p in m.parameters():
            p.requires_grad = False
        # classifier = [Linear(576,1024), Hardswish, Dropout, Linear(1024,1000)] -> sonuncusu değişir
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, sinif_sayisi)
    elif ad == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        m = models.efficientnet_b0(weights=w)
        for p in m.parameters():
            p.requires_grad = False
        # classifier = [Dropout(0.2), Linear(1280,1000)] -> sonuncusu değişir
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, sinif_sayisi)
    else:
        raise ValueError(f"Bilinmeyen model: {ad}")
    return m, w


def donuk_kisimlari_eval_yap(model):
    """requires_grad=False BatchNorm istatistiklerinin güncellenmesini durdurmaz.
    Özellik çıkarıcıyı eval modunda tutarak ön-eğitimli BN istatistiklerini sabit bırakıyoruz."""
    model.train()
    model.features.eval()


def veri_yukleyiciler(weights, batch_size, num_workers=2):
    # Ön-eğitimli ağırlıkların beklediği ön işleme (ImageNet: resize 256, center crop 224, ImageNet mean/std)
    eval_tf = weights.transforms()
    # Eğitimde sadece yatay çevirme ekliyoruz; geri kalan ön işleme aynı
    train_tf = transforms.Compose([transforms.RandomHorizontalFlip(), weights.transforms()])

    train_set = datasets.ImageFolder(f"{ROOT}/Train", transform=train_tf)
    val_set = datasets.ImageFolder(f"{ROOT}/Val", transform=eval_tf)
    test_set = datasets.ImageFolder(f"{ROOT}/Test", transform=eval_tf)
    assert train_set.classes == val_set.classes == test_set.classes, "Sınıf listeleri uyuşmuyor!"

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader, train_set.classes


@torch.no_grad()
def degerlendir(model, loader, kriter, cihaz):
    model.eval()
    toplam_kayip, dogru, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
        cikti = model(x)
        toplam_kayip += kriter(cikti, y).item() * y.size(0)
        dogru += (cikti.argmax(1) == y).sum().item()
        n += y.size(0)
    return toplam_kayip / n, dogru / n
