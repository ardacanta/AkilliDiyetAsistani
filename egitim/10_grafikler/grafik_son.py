r"""SON GRAFİKLER - sadece henüz çizilmemiş 2 grafik.
    python grafik_son.py
Çıktı: Desktop\grafikler_son\
  cnn_batch.png          Kendi CNN derin: batch 16 / 32 / 64 / 128 (lr 0.001, 40 epoch)
  cnn_batch64_80ep.png   Kendi CNN derin: batch 64 40 vs 80 epoch (+ batch 16 80 epoch referans)
Eğitimlere / sonuçlara dokunmaz, sadece log.csv dosyalarını OKUR.
Bitince grafik klasörünü kendisi açar.
"""
import csv, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

MASA = r"C:\Users\ardac\Desktop"
OUT = os.path.join(MASA, "grafikler_son")
RENK = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e4e3de", "legend.frameon": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})


def log_oku(*parcalar):
    dosya = os.path.join(MASA, *parcalar)
    if not os.path.exists(dosya):
        print("  !! BULUNAMADI:", dosya)
        return None
    with open(dosya, encoding="utf-8") as f:
        r = list(csv.DictReader(f))
    print(f"  okundu ({len(r)} epoch): {dosya}")
    return {"ep": [int(x["epoch"]) for x in r],
            "tr_loss": [float(x["train_loss"]) for x in r], "tr_acc": [float(x["train_acc"]) for x in r],
            "va_loss": [float(x["val_loss"]) for x in r], "va_acc": [float(x["val_acc"]) for x in r]}


def ciz(dosya_adi, baslik, seriler):
    seriler = [(e, v) for e, v in seriler if v is not None]
    if not seriler:
        print("  Veri yok, çizilmedi:", dosya_adi)
        return
    fig, (axk, axd) = plt.subplots(1, 2, figsize=(12, 4.6))
    for i, (etiket, v) in enumerate(seriler):
        c = RENK[i]
        b = max(range(len(v["va_acc"])), key=lambda j: v["va_acc"][j])
        axk.plot(v["ep"], v["va_loss"], "-", color=c, lw=2,
                 label=f"{etiket} – val (en iyi val %{v['va_acc'][b] * 100:.1f}, ep {v['ep'][b]})")
        axk.plot(v["ep"], v["tr_loss"], "--", color=c, lw=1.6, alpha=0.75, label=f"{etiket} – train")
        axd.plot(v["ep"], v["va_acc"], "-", color=c, lw=2)
        axd.plot(v["ep"], v["tr_acc"], "--", color=c, lw=1.6, alpha=0.75)
        axd.plot(v["ep"][b], v["va_acc"][b], "o", ms=8, color=c, markeredgecolor="white", markeredgewidth=2, zorder=5)
    axk.set_title("Kayıp"); axd.set_title("Doğruluk")
    for ax in (axk, axd):
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axd.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"%{y * 100:.0f}"))
    fig.suptitle(baslik, fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.06 + 0.045 * len(seriler), 1, 1))
    h, l = axk.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    yol = os.path.join(OUT, dosya_adi)
    fig.savefig(yol)
    plt.close(fig)
    print("  ÇİZİLDİ ->", yol)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print("Grafikler bu klasöre kaydedilecek:", OUT, "\n")

    print("[1/2] Kendi CNN batch denemesi")
    ciz("cnn_batch.png", "Kendi CNN (derin) – batch size denemesi (lr 0.001, 40 epoch)",
        [("batch 16", log_oku("sonuclar_cnn", "kendi_cnn", "cnn_derin", "log.csv")),
         ("batch 32", log_oku("sonuclar_cnn_batch", "batch_32", "cnn_derin", "log.csv")),
         ("batch 64", log_oku("sonuclar_cnn_batch", "batch_64", "cnn_derin", "log.csv")),
         ("batch 128", log_oku("sonuclar_cnn_batch", "batch_128", "cnn_derin", "log.csv"))])

    print("\n[2/2] Batch 64: 40 epoch vs 80 epoch")
    ciz("cnn_batch64_80ep.png", "Kendi CNN (derin) – batch 64: 40 epoch vs 80 epoch (lr 0.001)",
        [("batch 64, 40 epoch", log_oku("sonuclar_cnn_batch", "batch_64", "cnn_derin", "log.csv")),
         ("batch 64, 80 epoch", log_oku("sonuclar_cnn_batch", "batch_64_80ep", "cnn_derin", "log.csv")),
         ("batch 16, 80 epoch (referans)", log_oku("sonuclar_cnn", "kendi_cnn_80ep", "cnn_derin", "log.csv"))])

    print("\nBitti. Klasör açılıyor:", OUT)
    if sys.platform.startswith("win"):
        os.startfile(OUT)   # grafik klasörünü Windows'ta açar
