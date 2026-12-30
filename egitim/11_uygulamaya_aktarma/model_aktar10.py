r"""
model_aktar10.py  -  Seçilen modeli (EfficientNet-B0, 5 blok) telefona uygun ONNX biçimine çevirir.

Ne yapar:
  1) sonuclar_ara_katman\adamw_5blok\efficientnet_b0\en_iyi.pt dosyasını yükler
  2) Modelin sonuna softmax ekleyip ONNX dosyası olarak kaydeder (çıktı = 102 olasılık)
  3) Sınıf adlarını siniflar.txt dosyasına yazar (satır sırası = modelin çıktı sırası)
  4) Test klasöründen fotoğraflarla PyTorch ve ONNX tahminlerini karşılaştırır
     (ikisi aynı sonucu veriyorsa dönüşüm doğrudur)

Çıktılar: Masaüstü\mobil_model\
  yemek_model.onnx   -> telefona koyacağımız model
  siniflar.txt       -> 102 sınıfın adı
  bilgi.json         -> telefondaki ön işlemenin ayarları

Gerekli paketler (bir kez):
  pip install onnx onnxruntime onnxscript

Çalıştırma:
  python model_aktar10.py
  python model_aktar10.py --kontrol 500     (karşılaştırmayı 500 fotoğrafla yap)
"""
import argparse, json, os, random, time
import torch
import torch.nn as nn
from torchvision import datasets, models

MASA = r"C:\Users\ardac\Desktop"
MODEL_YOLU = os.path.join(MASA, r"sonuclar_ara_katman\adamw_5blok\efficientnet_b0\en_iyi.pt")
TEST = os.path.join(MASA, "TVT_temiz", "Test")
CIKTI = os.path.join(MASA, "mobil_model")


class OlasilikliModel(nn.Module):
    """Modelin ham çıktısına softmax ekler; telefonda doğrudan olasılık (0-1) alırız."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.softmax(self.model(x), dim=1)


def onnx_kaydet(paket, ornek, yol):
    ortak = dict(input_names=["girdi"], output_names=["olasilik"])
    try:
        # Klasik dönüştürücü (çoğu sürümde çalışır)
        torch.onnx.export(paket, ornek, yol, opset_version=17, dynamo=False, **ortak)
        print("  ONNX dönüştürücü: klasik (opset 17)")
    except Exception as e:
        print(f"  Klasik dönüştürücü çalışmadı ({type(e).__name__}), yeni dönüştürücü deneniyor...")
        torch.onnx.export(paket, (ornek,), yol, dynamo=True, **ortak)
        print("  ONNX dönüştürücü: yeni (dynamo)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kontrol", type=int, default=300, help="karşılaştırmada kullanılacak test fotoğrafı sayısı")
    args = ap.parse_args()
    os.makedirs(CIKTI, exist_ok=True)

    # 1) Modeli yükle
    print("1) Model yükleniyor:", MODEL_YOLU)
    ck = torch.load(MODEL_YOLU, map_location="cpu")
    siniflar = ck["siniflar"]
    w = models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(siniflar))
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"   {len(siniflar)} sınıf, kayıtlı val doğruluğu: %{100 * ck.get('val_acc', 0):.2f}")

    # 2) ONNX'e çevir
    print("2) ONNX dosyası oluşturuluyor...")
    paket = OlasilikliModel(model).eval()
    onnx_yol = os.path.join(CIKTI, "yemek_model.onnx")
    with torch.no_grad():
        onnx_kaydet(paket, torch.randn(1, 3, 224, 224), onnx_yol)
    import onnx
    onnx.checker.check_model(onnx.load(onnx_yol))
    boyut = sum(os.path.getsize(os.path.join(CIKTI, f)) for f in os.listdir(CIKTI)
                if f.startswith("yemek_model.onnx"))
    print(f"   Kaydedildi: {onnx_yol}  ({boyut / 1e6:.1f} MB)")

    # 3) Sınıf adları ve ön işleme bilgisi
    with open(os.path.join(CIKTI, "siniflar.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(siniflar) + "\n")
    bilgi = {
        "model": "EfficientNet-B0 (5 blok, AdamW)",
        "girdi": "1x3x224x224, RGB, float32",
        "on_isleme": {"kisa_kenar": 256, "merkez_kirp": 224,
                      "ortalama": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        "cikti": f"1x{len(siniflar)} olasılık (softmax)",
        "val_acc": ck.get("val_acc"),
    }
    with open(os.path.join(CIKTI, "bilgi.json"), "w", encoding="utf-8") as f:
        json.dump(bilgi, f, ensure_ascii=False, indent=2)
    print("3) siniflar.txt ve bilgi.json yazıldı")

    # 4) PyTorch ve ONNX aynı sonucu veriyor mu?
    print(f"4) Kontrol: {args.kontrol} test fotoğrafında PyTorch ve ONNX karşılaştırılıyor...")
    import numpy as np
    import onnxruntime as ort
    oturum = ort.InferenceSession(onnx_yol, providers=["CPUExecutionProvider"])
    ds = datasets.ImageFolder(TEST, transform=w.transforms())
    assert ds.classes == siniflar, "Test klasörünün sınıf listesi modelinkiyle aynı değil!"
    random.seed(0)
    secilen = random.sample(range(len(ds)), min(args.kontrol, len(ds)))
    ayni, dogru, en_fark = 0, 0, 0.0
    t0 = time.time()
    with torch.no_grad():
        for i in secilen:
            x, y = ds[i]
            x = x.unsqueeze(0)
            p_torch = paket(x).numpy()
            p_onnx = oturum.run(None, {"girdi": x.numpy()})[0]
            en_fark = max(en_fark, float(np.abs(p_torch - p_onnx).max()))
            ayni += int(p_torch.argmax() == p_onnx.argmax())
            dogru += int(p_onnx.argmax() == y)
    n = len(secilen)
    print(f"   Aynı tahmin: {ayni}/{n}   ONNX doğruluğu: %{100 * dogru / n:.1f}   "
          f"en büyük olasılık farkı: {en_fark:.6f}   ({time.time() - t0:.0f} sn)")
    if ayni == n and en_fark < 1e-3:
        print("\nTAMAM: ONNX modeli PyTorch ile aynı sonucu veriyor. Telefona hazır.")
    else:
        print("\nDİKKAT: Sonuçlar farklı çıktı, ekran görüntüsünü at.")
    print("Klasör:", CIKTI)


if __name__ == "__main__":
    main()
