"""İki modelin eğitim/doğrulama kayıp ve doğruluk eğrilerini çizer, özet tablo yazdırır.
    python karsilastir.py
"""
import csv, json, os
import matplotlib.pyplot as plt
from ortak import OUT, MODELLER

veri = {}
for ad in MODELLER:
    yol = os.path.join(OUT, ad, "log.csv")
    if os.path.exists(yol):
        with open(yol, encoding="utf-8") as f:
            veri[ad] = list(csv.DictReader(f))

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for ad, satirlar in veri.items():
    ep = [int(r["epoch"]) for r in satirlar]
    for anahtar, stil, eksen in [("train_loss", "--", 0), ("val_loss", "-", 0), ("train_acc", "--", 1), ("val_acc", "-", 1)]:
        ax[eksen].plot(ep, [float(r[anahtar]) for r in satirlar], stil, marker="o", ms=3, label=f"{ad} {anahtar.split('_')[0]}")
ax[0].set_title("Kayıp"); ax[1].set_title("Doğruluk")
for a in ax:
    a.set_xlabel("Epoch"); a.grid(alpha=.3); a.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "karsilastirma.png"), dpi=150)
print("Grafik:", os.path.join(OUT, "karsilastirma.png"))

print(f"\n{'Model':<22}{'Batch':>6}{'Eğit.param':>12}{'En iyi val':>12}{'Epoch':>7}{'Son train':>11}")
for ad in veri:
    oz = json.load(open(os.path.join(OUT, ad, "ozet.json"), encoding="utf-8"))
    son = veri[ad][-1]
    print(f"{ad:<22}{oz['batch_size']:>6}{oz['egitilen_parametre']:>12,}{oz['en_iyi_val_acc']:>12.4f}"
          f"{oz['en_iyi_epoch']:>7}{float(son['train_acc']):>11.4f}")
