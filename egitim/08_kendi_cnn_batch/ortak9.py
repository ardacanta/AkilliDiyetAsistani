"""[KENDİ CNN - BATCH DENEMESİ] Tüm scriptlerin ortak kullandığı parçalar: model kurma, dondurma/açma, ön işleme, veri yükleyiciler.

Modeller:
  Ön-eğitimli (ImageNet):  mobilenet_v3_small, efficientnet_b0
  Kendi CNN'imiz (sıfırdan): cnn_derin  (5 aşama x 2 konvolüsyon = 10 katman, dar kanallar)
                            cnn_genis  (4 aşama x 1 konvolüsyon =  4 katman, geniş kanallar)
  İki kendi modelin parametre sayısı bilerek birbirine yakın tutuldu (~3,4M ve ~3,6M),
  böylece "derin mi geniş mi" karşılaştırması adil olur.
"""
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# Kopyalar temizlenmiş ayrım (TVT_KOD_temiz.py). Eski, sızıntılı ayrım: Desktop\TVT
ROOT = r"C:\Users\ardac\Desktop\TVT_temiz"
# 1. aşamanın (donuk model) sonuçları: SADECE OKUNUR, buraya yazılmaz.
# İnce ayar başlangıç ağırlığını buradan alır: DONUK_SONUC\<model>\en_iyi.pt
DONUK_SONUC = r"C:\Users\ardac\Desktop\sonuclar_temiz"
# 2. aşamanın sonuçları: her deney kendi alt klasörüne yazar
# İnce ayar sonuçları (karşılaştırma için, SADECE OKUNUR)
INCE_AYAR_SONUC = r"C:\Users\ardac\Desktop\sonuclar_ince_ayar"
# Kendi CNN sonuçları: sonuclar_cnn\kendi_cnn\cnn_derin\ ve cnn_genis\
# Batch 16 sonucu (karşılaştırma için, SADECE OKUNUR): sonuclar_cnn\kendi_cnn\cnn_derin
CNN_SONUC = r"C:\Users\ardac\Desktop\sonuclar_cnn"
# Batch denemesi sonuçları: sonuclar_cnn_batch\batch_32\cnn_derin\ ...
OUT = r"C:\Users\ardac\Desktop\sonuclar_cnn_batch"
ON_EGITIMLI = ["mobilenet_v3_small", "efficientnet_b0"]
KENDI_CNN = ["cnn_derin", "cnn_genis"]
MODELLER = ON_EGITIMLI + KENDI_CNN

# Kendi CNN'lerimiz ön-eğitimli olmadığı için kendi veri setimizden hesaplanan
# ortalama/standart sapmayı kullanıyoruz (normalize1.py, sadece Train).
KENDI_MEAN = [0.6366, 0.5385, 0.4254]
KENDI_STD = [0.2674, 0.2858, 0.3206]


def seed_sabitle(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ kendi CNN'lerimiz
def konv_blok(giris, cikis, adim=1):
    """Konvolüsyon -> Batch Normalization -> ReLU"""
    return [nn.Conv2d(giris, cikis, 3, stride=adim, padding=1, bias=False),
            nn.BatchNorm2d(cikis),
            nn.ReLU(inplace=True)]


class KendiCNN(nn.Module):
    """tur='derin': 5 aşama, her aşamada 2 konvolüsyon, kanallar 32-64-128-256-384
       tur='genis': 4 aşama, her aşamada 1 konvolüsyon, kanallar 96-192-384-768
       Her aşama sonunda MaxPool (boyutu yarıya indirir) + Dropout2d.
       Sonda Global Average Pooling + Dropout + tek Linear katman."""

    def __init__(self, sinif_sayisi, tur="derin", dropout_konv=0.1, dropout_son=0.5):
        super().__init__()
        katmanlar, giris = [], 3
        if tur == "derin":
            for c in [32, 64, 128, 256, 384]:                 # 224 -> 112 -> 56 -> 28 -> 14 -> 7
                katmanlar += konv_blok(giris, c) + konv_blok(c, c)
                katmanlar += [nn.MaxPool2d(2), nn.Dropout2d(dropout_konv)]
                giris = c
        elif tur == "genis":
            katmanlar += konv_blok(3, 96, adim=2)              # 224 -> 112 (ilk katmanda adım 2: bellek/hız için)
            katmanlar += [nn.MaxPool2d(2), nn.Dropout2d(dropout_konv)]   # -> 56
            giris = 96
            for c in [192, 384, 768]:                         # 56 -> 28 -> 14 -> 7
                katmanlar += konv_blok(giris, c)
                katmanlar += [nn.MaxPool2d(2), nn.Dropout2d(dropout_konv)]
                giris = c
        else:
            raise ValueError(tur)
        self.features = nn.Sequential(*katmanlar)
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout_son), nn.Linear(giris, sinif_sayisi))

    def forward(self, x):
        return self.classifier(self.havuz(self.features(x)))


# ------------------------------------------------------------------ model kurma
def model_kur(ad, sinif_sayisi, acik_blok=0):
    """Modeli kurar.
    Ön-eğitimli modeller: tüm katmanlar dondurulur, son sınıflandırma katmanı 102 sınıfa göre
      değiştirilir. acik_blok > 0 ise ÖZELLİK ÇIKARICININ SON acik_blok BLOĞU da eğitime açılır
      (ince ayar). acik_blok=0 -> ilk denemedeki donuk model.
    Kendi CNN'ler: tüm katmanlar sıfırdan eğitilir (acik_blok kullanılmaz)."""
    if ad in KENDI_CNN:
        return KendiCNN(sinif_sayisi, tur=ad.split("_")[1])

    if ad == "mobilenet_v3_small":
        m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        for p in m.parameters():
            p.requires_grad = False
        # classifier = [Linear(576,1024), Hardswish, Dropout, Linear(1024,1000)] -> sonuncusu değişir
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, sinif_sayisi)
    elif ad == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        for p in m.parameters():
            p.requires_grad = False
        # classifier = [Dropout(0.2), Linear(1280,1000)] -> sonuncusu değişir
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, sinif_sayisi)
    else:
        raise ValueError(f"Bilinmeyen model: {ad}")

    if acik_blok > 0:
        # İnce ayar: sınıflandırıcının tamamı + özellik çıkarıcının son 'acik_blok' bloğu açılır
        for p in m.classifier.parameters():
            p.requires_grad = True
        for blok in m.features[-acik_blok:]:
            for p in blok.parameters():
                p.requires_grad = True
    return m


def egitim_moduna_al(model):
    """model.train() yapar ama DONUK blokları tamamen eval modunda bırakır
    (1. aşamadaki gibi): BatchNorm istatistikleri sabit kalır, EfficientNet'in
    stochastic depth'i de donuk bloklarda kapalı olur.
    (requires_grad=False tek başına BatchNorm istatistiklerinin güncellenmesini durdurmaz.)
    Açılan bloklar ve kendi CNN'in tamamı normal şekilde eğitilir."""
    model.train()
    for blok in model.features:
        params = list(blok.parameters())
        # parametresi olmayan katmanlar (MaxPool, Dropout) atlanır; yoksa kendi CNN'in Dropout'u kapanırdı
        if params and not any(p.requires_grad for p in params):
            blok.eval()
    for m in model.modules():   # ek güvenlik: açık blok içinde donuk BN kalırsa
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters()):
                m.eval()


# ------------------------------------------------------------------ ön işleme + veri
def donusumler(ad):
    if ad in KENDI_CNN:
        # Sıfırdan eğitilen ağ ezberlemeye daha yatkın -> daha güçlü veri çoğaltma
        normalize = transforms.Normalize(KENDI_MEAN, KENDI_STD)
        train_tf = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(), normalize])
        eval_tf = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(), normalize])
        return train_tf, eval_tf
    # Ön-eğitimli ağırlıkların beklediği ön işleme (resize 256, center crop 224, ImageNet mean/std)
    w = {"mobilenet_v3_small": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
         "efficientnet_b0": models.EfficientNet_B0_Weights.IMAGENET1K_V1}[ad]
    return transforms.Compose([transforms.RandomHorizontalFlip(), w.transforms()]), w.transforms()


def veri_yukleyiciler(ad, batch_size, num_workers=2):
    train_tf, eval_tf = donusumler(ad)
    train_set = datasets.ImageFolder(f"{ROOT}/Train", transform=train_tf)
    val_set = datasets.ImageFolder(f"{ROOT}/Val", transform=eval_tf)
    test_set = datasets.ImageFolder(f"{ROOT}/Test", transform=eval_tf)
    assert train_set.classes == val_set.classes == test_set.classes, "Sınıf listeleri uyuşmuyor!"

    pin = torch.cuda.is_available()
    kalici = num_workers > 0
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                              pin_memory=pin, persistent_workers=kalici)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                            pin_memory=pin, persistent_workers=kalici)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                             pin_memory=pin)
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
