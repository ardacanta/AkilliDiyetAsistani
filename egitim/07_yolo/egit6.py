r"""YOLO DENEMESİ - YOLO26n-cls (en yeni YOLO sürümü YOLO26'nın en hafif SINIFLANDIRMA modeli,
Ocak 2026). İstenirse eski sürüm: --model yolo11n-cls.pt --ad yolo11n_cls
Hocanın isteği: "YOLO'nun en hafif modelini de dene."
EfficientNet / MobileNet ile karşılaştırılabilsin diye ayarlar onlara yakın tutuldu:
  - Aynı veri: TVT_temiz (Train ile eğitim, Val ile seçim; Test'e DOKUNULMAZ)
  - ImageNet ön-eğitimli ağırlıktan başlar, 224x224, batch 16
  - AdamW (hocanın isteği; YOLO26'nın varsayılanı MuSGD'dir, burada açıkça AdamW seçildi),
    lr 0.0001, en fazla 20 epoch, erken durdurma patience 3
Farklar (Ultralytics kütüphanesinin kendi işleyişi):
  - Modelin TAMAMI eğitilir (blok dondurma yok)
  - Kendi veri çoğaltmasını kullanır (RandAugment, renk, çevirme, silme)
  - En iyi epoch seçimi (top1 + top5) / 2'ye göre yapılır

Kurulum (bir kez, internet ister, birkaç yüz MB olabilir -> Wi-Fi'da yap):
    pip install ultralytics
Çalıştırma:
    python egit6.py
Sonuçlar: Desktop\sonuclar_yolo\yolo26n_cls\
    results.csv  (her epoch: train kaybı, val top1/top5, val kaybı)
    weights\best.pt, weights\last.pt
    ozet.json    (bu scriptin yazdığı özet)
"""
import argparse, csv, json, os, time

VERI = r"C:\Users\ardac\Desktop\TVT_temiz"
OUT = r"C:\Users\ardac\Desktop\sonuclar_yolo"


def ozet_cikar(klasor, sure_sn, a):
    """results.csv'den en iyi val top1 epochunu bulur, ozet.json yazar."""
    yol = os.path.join(klasor, "results.csv")
    with open(yol, encoding="utf-8") as f:
        satirlar = [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]
    en_iyi = max(satirlar, key=lambda r: float(r["metrics/accuracy_top1"]))
    son = satirlar[-1]
    ozet = {
        "deney": a.ad, "model": a.model, "epochs_ust_sinir": a.epochs, "durdugu_epoch": int(float(son["epoch"])),
        "batch_size": a.batch, "optimizer": "AdamW", "lr": a.lr, "patience": a.patience,
        "en_iyi_val_acc": float(en_iyi["metrics/accuracy_top1"]),
        "en_iyi_val_top5": float(en_iyi["metrics/accuracy_top5"]),
        "en_iyi_epoch": int(float(en_iyi["epoch"])),
        "son_epoch_val_loss": float(son["val/loss"]) if "val/loss" in son else None,
        "toplam_sure_dk": round(sure_sn / 60, 1),
    }
    with open(os.path.join(klasor, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)
    print("\nEpoch | train kayıp | val top1 | val top5 | val kayıp")
    for r in satirlar:
        print(f"{int(float(r['epoch'])):>5} | {float(r['train/loss']):.4f}      | "
              f"{float(r['metrics/accuracy_top1']):.4f}   | {float(r['metrics/accuracy_top5']):.4f}   | "
              f"{float(r.get('val/loss', 'nan')):.4f}")
    print("\nBitti:", ozet)


if __name__ == "__main__":   # Windows'ta veri yükleyici işçileri için bu satır şart
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolo26n-cls.pt", help="ön-eğitimli YOLO sınıflandırma modeli")
    ap.add_argument("--ad", default="yolo26n_cls", help="sonuç alt klasörünün adı")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.model)   # ilk çalıştırmada ImageNet ön-eğitimli ağırlık iner (~5-6 MB)
    t0 = time.time()
    model.train(
        data=VERI, imgsz=224, epochs=a.epochs, batch=a.batch,
        optimizer="AdamW", lr0=a.lr, patience=a.patience,
        workers=a.workers, seed=42, deterministic=True,
        project=OUT, name=a.ad, exist_ok=False, device=0,
    )
    # Klasör varsa Ultralytics yeni bir ad verir (yolo11n_cls2 gibi); gerçek klasörü ondan al
    ozet_cikar(str(model.trainer.save_dir), time.time() - t0, a)
