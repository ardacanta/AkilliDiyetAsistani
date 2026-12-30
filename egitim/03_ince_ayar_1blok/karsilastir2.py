r"""Deneylerin kayıp/doğruluk eğrilerini çizer ve özet tablo yazdırır.
    python karsilastir2.py                              -> 1. aşama (donuk) + sonuclar_ince_ayar içindeki TÜM deneyler
    python karsilastir2.py ince_ayar_1blok donuk        -> sadece bu deney + 1. aşamanın donuk modelleri
    python karsilastir2.py kendi_cnn --ad kendi_cnn     -> grafik adı: karsilastirma_kendi_cnn.png
('donuk' = 1. aşamanın sonuçları: sonuclar_temiz\<model>, sadece okunur)
Grafik sonuclar_ince_ayar içine kaydedilir.
"""
import argparse, csv, json, os
import matplotlib.pyplot as plt
from ortak2 import OUT, DONUK_SONUC, MODELLER

ap = argparse.ArgumentParser()
ap.add_argument("deneyler", nargs="*")
ap.add_argument("--ad", default=None)
a = ap.parse_args()

os.makedirs(OUT, exist_ok=True)
deneyler = a.deneyler or ["donuk"] + sorted(d for d in os.listdir(OUT) if os.path.isdir(os.path.join(OUT, d)))
kosular = []   # (etiket, klasör)
for d in deneyler:
    for m in MODELLER:
        k = os.path.join(DONUK_SONUC, m) if d == "donuk" else os.path.join(OUT, d, m)
        if os.path.exists(os.path.join(k, "log.csv")):
            etiket = f"{d}/{m}"
            kosular.append((etiket, k))
if not kosular:
    raise SystemExit("Hiç log.csv bulunamadı.")

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
for etiket, k in kosular:
    with open(os.path.join(k, "log.csv"), encoding="utf-8") as f:
        satir = list(csv.DictReader(f))
    ep = [int(r["epoch"]) for r in satir]
    cizgi, = ax[0].plot(ep, [float(r["val_loss"]) for r in satir], "-", marker="o", ms=3, label=f"{etiket} val")
    ax[0].plot(ep, [float(r["train_loss"]) for r in satir], "--", color=cizgi.get_color(), alpha=.6, label=f"{etiket} train")
    ax[1].plot(ep, [float(r["val_acc"]) for r in satir], "-", marker="o", ms=3, color=cizgi.get_color(), label=f"{etiket} val")
    ax[1].plot(ep, [float(r["train_acc"]) for r in satir], "--", color=cizgi.get_color(), alpha=.6, label=f"{etiket} train")
ax[0].set_title("Kayıp (düz: val, kesik: train)"); ax[1].set_title("Doğruluk (düz: val, kesik: train)")
for x in ax:
    x.set_xlabel("Epoch"); x.grid(alpha=.3); x.legend(fontsize=7)
plt.tight_layout()
dosya = os.path.join(OUT, f"karsilastirma_{a.ad}.png" if a.ad else "karsilastirma_tum.png")
plt.savefig(dosya, dpi=150)
print("Grafik:", dosya)

print(f"\n{'Deney/Model':<40}{'Batch':>6}{'lr':>9}{'Eğit.param':>12}{'Toplam':>12}{'En iyi val':>11}{'Epoch':>7}{'Durdu':>7}")
for etiket, k in kosular:
    oz = json.load(open(os.path.join(k, "ozet.json"), encoding="utf-8"))
    toplam = oz.get("toplam_parametre", 0)
    print(f"{etiket:<40}{oz['batch_size']:>6}{oz['lr']:>9g}{oz['egitilen_parametre']:>12,}{toplam:>12,}"
          f"{oz['en_iyi_val_acc']:>11.4f}{oz['en_iyi_epoch']:>7}{oz.get('durdugu_epoch', oz.get('epochs', '-')):>7}")
