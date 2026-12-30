r"""SON TEST - TÜM MODELLERİ TEST SETİNDE BİR KEZ ÖLÇER.
Her model ailesinin DOĞRULAMAYA göre seçilmiş en iyi hâli test edilir
(seçim val'e göre yapıldı; test sonucuna bakarak model SEÇİLMEZ).
    python test7.py
DENEME (scriptin doğru çalıştığını kontrol, test setine DOKUNMADAN):
    python test7.py --bolum Val --sadece efficientnet_b0
    -> val doğruluğu eğitimdeki değerle (0.8672) aynı çıkmalı.
    Sonuçlar ayrı klasöre gider: sonuclar_test\val_kontrol\
Sonuçlar: Desktop\sonuclar_test\
    test_sonuclari.csv / .json   : her modelin test top1, top5, kayıp
    <model>_sinif_dogrulugu.csv  : her yemeğin ayrı ayrı doğruluğu
    <model>_karisan_ciftler.csv  : en çok birbirine karışan yemekler
    karisiklik_<en iyi model>.png: en iyi modelin karışıklık matrisi
    yolo_test\                   : YOLO'nun kendi çıktıları
Gereken: torch, torchvision, matplotlib, ultralytics (hepsi kurulu).
Her model EĞİTİMDEKİ ön işlemesiyle ölçülür:
    ön-eğitimli (EfficientNet/MobileNet): ImageNet ön işlemesi (weights.transforms())
    kendi CNN: kendi mean/std + resize 256 + ortadan 224 kırpma
    YOLO: Ultralytics'in kendi ön işlemesi (imgsz 224)
"""
import argparse, csv, json, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

MASA = r"C:\Users\ardac\Desktop"
TEST = os.path.join(MASA, "TVT_temiz", "Test")   # --bolum Val ile değişir
VERI = os.path.join(MASA, "TVT_temiz")
OUT = os.path.join(MASA, "sonuclar_test")

KENDI_MEAN = [0.6366, 0.5385, 0.4254]
KENDI_STD = [0.2674, 0.2858, 0.3206]

# Test edilecek modeller: (rapordaki adı, tür, model, ağırlık adayları)
# Birden fazla aday varsa VAL doğruluğu en yüksek olan seçilir.
MODELLER = [
    ("EfficientNet-B0 (5 blok, AdamW)", "torch", "efficientnet_b0",
     [r"sonuclar_ara_katman\adamw_5blok\efficientnet_b0\en_iyi.pt",
      r"sonuclar_ara_katman\adamw_3blok\efficientnet_b0\en_iyi.pt"]),
    ("MobileNetV3-Small (5 blok, AdamW)", "torch", "mobilenet_v3_small",
     [r"sonuclar_ara_katman\adamw_5blok\mobilenet_v3_small\en_iyi.pt"]),
    ("YOLO26n-cls (50 epoch)", "yolo", None,
     [r"sonuclar_yolo\yolo26n_cls_50ep\weights\best.pt"]),
    ("Kendi CNN - derin", "torch", "cnn_derin",
     [r"sonuclar_cnn\kendi_cnn_80ep\cnn_derin\en_iyi.pt",
      r"sonuclar_cnn\kendi_cnn\cnn_derin\en_iyi.pt"]),
    ("Kendi CNN - geniş", "torch", "cnn_genis",
     [r"sonuclar_cnn\kendi_cnn\cnn_genis\en_iyi.pt"]),
]


# ---------------------------------------------------------------- kendi CNN (ortak4.py ile aynı yapı)
def konv_blok(giris, cikis, adim=1):
    return [nn.Conv2d(giris, cikis, 3, stride=adim, padding=1, bias=False),
            nn.BatchNorm2d(cikis), nn.ReLU(inplace=True)]


class KendiCNN(nn.Module):
    def __init__(self, sinif_sayisi, tur="derin", dropout_konv=0.1, dropout_son=0.5):
        super().__init__()
        katmanlar, giris = [], 3
        if tur == "derin":
            for c in [32, 64, 128, 256, 384]:
                katmanlar += konv_blok(giris, c) + konv_blok(c, c)
                katmanlar += [nn.MaxPool2d(2), nn.Dropout2d(dropout_konv)]
                giris = c
        else:
            katmanlar += konv_blok(3, 96, adim=2)
            katmanlar += [nn.MaxPool2d(2), nn.Dropout2d(dropout_konv)]
            giris = 96
            for c in [192, 384, 768]:
                katmanlar += konv_blok(giris, c)
                katmanlar += [nn.MaxPool2d(2), nn.Dropout2d(dropout_konv)]
                giris = c
        self.features = nn.Sequential(*katmanlar)
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(dropout_son), nn.Linear(giris, sinif_sayisi))

    def forward(self, x):
        return self.classifier(self.havuz(self.features(x)))


def model_ve_donusum(ad, sinif_sayisi):
    """Modeli boş kurar (ağırlıklar sonra yüklenir) ve eğitimdeki değerlendirme ön işlemesini döndürür."""
    if ad == "efficientnet_b0":
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        m = models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, sinif_sayisi)
        return m, w.transforms()
    if ad == "mobilenet_v3_small":
        w = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1
        m = models.mobilenet_v3_small(weights=None)
        m.classifier[3] = nn.Linear(m.classifier[3].in_features, sinif_sayisi)
        return m, w.transforms()
    if ad in ("cnn_derin", "cnn_genis"):
        tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                 transforms.Normalize(KENDI_MEAN, KENDI_STD)])
        return KendiCNN(sinif_sayisi, tur=ad.split("_")[1]), tf
    raise ValueError(ad)


def aday_sec(adaylar):
    """Var olan adaylar içinden VAL doğruluğu en yüksek olanı seçer."""
    var = [os.path.join(MASA, a) for a in adaylar if os.path.exists(os.path.join(MASA, a))]
    if not var:
        return None, None
    if len(var) == 1:
        return var[0], None
    secim = max(var, key=lambda y: torch.load(y, map_location="cpu")["val_acc"])
    return secim, torch.load(secim, map_location="cpu")["val_acc"]


@torch.no_grad()
def torch_test(ad, yol, cihaz):
    ck = torch.load(yol, map_location="cpu")
    siniflar = ck["siniflar"]
    model, tf = model_ve_donusum(ad, len(siniflar))
    model.load_state_dict(ck["model"])
    model.to(cihaz).eval()
    ds = datasets.ImageFolder(TEST, transform=tf)
    assert ds.classes == siniflar, "Test klasörünün sınıf listesi modelinkiyle aynı değil!"
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2, pin_memory=torch.cuda.is_available())
    kriter = nn.CrossEntropyLoss(reduction="sum")
    n = len(siniflar)
    kar = np.zeros((n, n), dtype=np.int64)   # satır: gerçek, sütun: tahmin
    top5, kayip = 0, 0.0
    t0 = time.time()
    for x, y in dl:
        x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
        c = model(x)
        kayip += kriter(c, y).item()
        top5 += (c.topk(5, 1).indices == y[:, None]).any(1).sum().item()
        for g, t in zip(y.cpu().numpy(), c.argmax(1).cpu().numpy()):
            kar[g, t] += 1
    toplam = kar.sum()
    return {"top1": kar.trace() / toplam, "top5": top5 / toplam, "kayip": kayip / toplam,
            "n": int(toplam), "sure_sn": time.time() - t0, "val_acc": ck.get("val_acc"),
            "epoch": ck.get("epoch")}, kar, siniflar


def yolo_test(yol):
    from ultralytics import YOLO
    m = YOLO(yol)
    r = m.val(data=VERI, split=YOLO_SPLIT, imgsz=224, batch=32, project=OUT, name="yolo_test",
              exist_ok=True, plots=True)
    return {"top1": float(r.top1), "top5": float(r.top5), "kayip": None, "n": 4398,
            "sure_sn": None, "val_acc": None, "epoch": None}


def sinif_ve_karisiklik_kaydet(kisa, kar, siniflar):
    dogru_sayi = kar.sum(1)
    with open(os.path.join(OUT, f"{kisa}_sinif_dogrulugu.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sinif", "test_foto", "dogru", "dogruluk"])
        for i in np.argsort(kar.diagonal() / np.maximum(dogru_sayi, 1)):
            w.writerow([siniflar[i], int(dogru_sayi[i]), int(kar[i, i]), f"{kar[i, i] / max(dogru_sayi[i], 1):.4f}"])
    ciftler = []
    for g in range(len(siniflar)):
        for t in range(len(siniflar)):
            if g != t and kar[g, t] > 0:
                ciftler.append((kar[g, t] / dogru_sayi[g], int(kar[g, t]), siniflar[g], siniflar[t], int(dogru_sayi[g])))
    ciftler.sort(reverse=True)
    with open(os.path.join(OUT, f"{kisa}_karisan_ciftler.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["gercek", "tahmin_edilen", "kac_foto", "gercek_sinifin_test_foto", "oran"])
        for oran, sayi, g, t, top in ciftler[:50]:
            w.writerow([g, t, sayi, top, f"{oran:.4f}"])
    np.savetxt(os.path.join(OUT, f"{kisa}_karisiklik_matrisi.csv"), kar, fmt="%d", delimiter=",")
    return ciftler


def karisiklik_ciz(kisa, kar):
    import matplotlib.pyplot as plt
    oran = kar / np.maximum(kar.sum(1, keepdims=True), 1)
    plt.figure(figsize=(10, 9))
    plt.imshow(oran, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(label="oran (satır = gerçek sınıf)")
    plt.xlabel("Tahmin edilen sınıf (indeks)"); plt.ylabel("Gerçek sınıf (indeks)")
    plt.title(f"Karışıklık matrisi - {kisa} (test)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, f"karisiklik_{kisa}.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bolum", choices=["Test", "Val"], default="Test",
                    help="Val = sadece scripti kontrol etmek için (test setine dokunmaz)")
    ap.add_argument("--sadece", choices=["efficientnet_b0", "mobilenet_v3_small", "yolo", "cnn_derin", "cnn_genis"],
                    default=None, help="sadece bu modeli ölç")
    a = ap.parse_args()
    YOLO_SPLIT = "val" if a.bolum == "Val" else "test"
    if a.bolum == "Val":
        TEST = os.path.join(MASA, "TVT_temiz", "Val")
        OUT = os.path.join(MASA, "sonuclar_test", "val_kontrol")
        print(">>> KONTROL MODU: VAL seti ile ölçülüyor, test setine dokunulmuyor.")
    if a.sadece:
        MODELLER = [m for m in MODELLER if (m[2] or "yolo") == a.sadece]
    os.makedirs(OUT, exist_ok=True)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    print("Cihaz:", cihaz, "| Test klasörü:", TEST)
    sonuclar, matrisler = [], {}
    for etiket, tur, ad, adaylar in MODELLER:
        yol, secim_val = aday_sec(adaylar)
        if yol is None:
            print(f"\n[{etiket}] ağırlık bulunamadı, ATLANDI: {adaylar}")
            continue
        print(f"\n[{etiket}] test ediliyor: {yol}" + (f" (adaylar arasından val {secim_val:.4f} ile seçildi)" if secim_val else ""))
        if tur == "yolo":
            s = yolo_test(yol)
        else:
            s, kar, siniflar = torch_test(ad, yol, cihaz)
            kisa = ad
            ciftler = sinif_ve_karisiklik_kaydet(kisa, kar, siniflar)
            matrisler[kisa] = (kar, siniflar, ciftler, s["top1"])
        s.update({"model": etiket, "agirlik": yol})
        sonuclar.append(s)
        print(f"  TEST top1 {s['top1']:.4f} | top5 {s['top5']:.4f}"
              + (f" | kayıp {s['kayip']:.4f}" if s["kayip"] is not None else "")
              + (f" | (val {s['val_acc']:.4f}, epoch {s['epoch']})" if s["val_acc"] is not None else ""))

    # Özet tablo
    with open(os.path.join(OUT, "test_sonuclari.json"), "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "test_sonuclari.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "val_top1", "test_top1", "test_top5", "test_kayip", "agirlik"])
        for s in sonuclar:
            w.writerow([s["model"], "" if s["val_acc"] is None else f"{s['val_acc']:.4f}", f"{s['top1']:.4f}",
                        f"{s['top5']:.4f}", "" if s["kayip"] is None else f"{s['kayip']:.4f}", s["agirlik"]])
    print("\n" + "=" * 78)
    print(f"{'Model':<36}{'Val top1':>10}{'Test top1':>11}{'Test top5':>11}")
    for s in sonuclar:
        v = "-" if s["val_acc"] is None else f"{s['val_acc']:.4f}"
        print(f"{s['model']:<36}{v:>10}{s['top1']:>11.4f}{s['top5']:>11.4f}")
    print("(YOLO'nun val değeri: sonuclar_yolo\\yolo26n_cls_50ep -> 0.8236)")

    # En iyi PyTorch modelinin karışıklık matrisi ve en çok karışan çiftler
    if matrisler:
        en_iyi = max(matrisler, key=lambda k: matrisler[k][3])
        kar, siniflar, ciftler, _ = matrisler[en_iyi]
        karisiklik_ciz(en_iyi, kar)
        print(f"\nEn çok karışan 15 yemek çifti ({en_iyi}, test):")
        for oran, sayi, g, t, top in ciftler[:15]:
            print(f"  {g:<28} -> {t:<28} {sayi:>3}/{top:<3} (%{oran * 100:.1f})")
        dogruluk = kar.diagonal() / np.maximum(kar.sum(1), 1)
        sira = np.argsort(dogruluk)
        print(f"\nEn ZOR 10 yemek ({en_iyi}):")
        for i in sira[:10]:
            print(f"  {siniflar[i]:<28} %{dogruluk[i] * 100:.1f}")
        print(f"En KOLAY 10 yemek ({en_iyi}):")
        for i in sira[::-1][:10]:
            print(f"  {siniflar[i]:<28} %{dogruluk[i] * 100:.1f}")
    print("\nTüm dosyalar:", OUT)
