r"""RAPOR GRAFİKLERİ - üç grupta, düzenli.
    python grafik_rapor.py
Çıktı: Desktop\grafikler_rapor\
  karsilastirma\  "Hangisi daha iyi?"  -> ortak grafik, SADECE val doğruluğu (tek panel)
  tek_tek\        "Bu model ezberledi mi / doydu mu?" -> her eğitim ayrı: kayıp + doğruluk, train + val
  ozet\           Bütün modellerin test doğruluğu + karışıklık matrisi
Eğitimlere / sonuçlara dokunmaz, sadece log.csv / results.csv / test_sonuclari.csv OKUR.
Bulamadığı dosyayı atlar ve ekrana "BULUNAMADI" yazar. Bitince klasörü açar.
"""
import csv, os, shutil, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

MASA = r"C:\Users\ardac\Desktop"
OUT = os.path.join(MASA, "grafikler_rapor")
RENK = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # sabit sıra: mavi, turuncu, yeşil, sarı
YAZI, IKINCIL = "#1f1f1e", "#5f5e58"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": "#e4e3de", "grid.linewidth": 0.8, "axes.edgecolor": IKINCIL,
    "xtick.color": IKINCIL, "ytick.color": IKINCIL, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})

# ------------------------------------------------------------------ bütün eğitimler
# anahtar: (görünen ad, dosya yolu parçaları, tür)   tür: "log" = bizim log.csv, "yolo" = Ultralytics results.csv
EGITIMLER = {
    "eff_donuk":   ("EfficientNet-B0 – donuk (Adam, lr 0.001)",       ["sonuclar_temiz", "efficientnet_b0", "log.csv"], "log"),
    "mob_donuk":   ("MobileNetV3-Small – donuk (Adam, lr 0.001)",     ["sonuclar_temiz", "mobilenet_v3_small", "log.csv"], "log"),
    "eff_1blok":   ("EfficientNet-B0 – 1 blok (Adam), batch 16",      ["sonuclar_ince_ayar", "ince_ayar_1blok", "efficientnet_b0", "log.csv"], "log"),
    "mob_1blok":   ("MobileNetV3-Small – 1 blok (Adam)",              ["sonuclar_ince_ayar", "ince_ayar_1blok", "mobilenet_v3_small", "log.csv"], "log"),
    "eff_b32":     ("EfficientNet-B0 – 1 blok (Adam), batch 32",      ["sonuclar_batch", "batch_32", "efficientnet_b0", "log.csv"], "log"),
    "eff_b64":     ("EfficientNet-B0 – 1 blok (Adam), batch 64",      ["sonuclar_batch", "batch_64", "efficientnet_b0", "log.csv"], "log"),
    "eff_3blok":   ("EfficientNet-B0 – 3 blok (AdamW)",               ["sonuclar_ara_katman", "adamw_3blok", "efficientnet_b0", "log.csv"], "log"),
    "eff_5blok":   ("EfficientNet-B0 – 5 blok (AdamW)",               ["sonuclar_ara_katman", "adamw_5blok", "efficientnet_b0", "log.csv"], "log"),
    "mob_3blok":   ("MobileNetV3-Small – 3 blok (AdamW)",             ["sonuclar_ara_katman", "adamw_3blok", "mobilenet_v3_small", "log.csv"], "log"),
    "mob_5blok":   ("MobileNetV3-Small – 5 blok (AdamW)",             ["sonuclar_ara_katman", "adamw_5blok", "mobilenet_v3_small", "log.csv"], "log"),
    "yolo_20":     ("YOLO26n-cls – 20 epoch",                         ["sonuclar_yolo", "yolo26n_cls", "results.csv"], "yolo"),
    "yolo_50":     ("YOLO26n-cls – 50 epoch",                         ["sonuclar_yolo", "yolo26n_cls_50ep", "results.csv"], "yolo"),
    "cnn_derin40": ("Kendi CNN derin – 40 epoch, batch 16, lr 0.001", ["sonuclar_cnn", "kendi_cnn", "cnn_derin", "log.csv"], "log"),
    "cnn_genis40": ("Kendi CNN geniş – 40 epoch, batch 16, lr 0.001", ["sonuclar_cnn", "kendi_cnn", "cnn_genis", "log.csv"], "log"),
    "cnn_derin80": ("Kendi CNN derin – 80 epoch, batch 16, lr 0.001", ["sonuclar_cnn", "kendi_cnn_80ep", "cnn_derin", "log.csv"], "log"),
    "cnn_lr001":   ("Kendi CNN derin – lr 0.01, 50 epoch, batch 16",  ["sonuclar_cnn", "kendi_cnn_lr001", "cnn_derin", "log.csv"], "log"),
    "cnn_b32":     ("Kendi CNN derin – batch 32, 40 epoch",           ["sonuclar_cnn_batch", "batch_32", "cnn_derin", "log.csv"], "log"),
    "cnn_b64":     ("Kendi CNN derin – batch 64, 40 epoch",           ["sonuclar_cnn_batch", "batch_64", "cnn_derin", "log.csv"], "log"),
    "cnn_b128":    ("Kendi CNN derin – batch 128, 40 epoch",          ["sonuclar_cnn_batch", "batch_128", "cnn_derin", "log.csv"], "log"),
    "cnn_b64_80":  ("Kendi CNN derin – batch 64, 80 epoch",           ["sonuclar_cnn_batch", "batch_64_80ep", "cnn_derin", "log.csv"], "log"),
}

_onbellek = {}



def yuzde_yaz(x):
    # 0.8035 -> "80.4" (yukari yuvarlama; float hatasi icin kucuk ek)
    return f"{round(x * 100 + 1e-9, 1):.1f}"


def eksen_yuzde(y, _):
    v = round(y * 100, 1)
    return f"%{v:.0f}" if abs(v - round(v)) < 1e-6 else f"%{v:.1f}"

def oku(anahtar):
    if anahtar in _onbellek:
        return _onbellek[anahtar]
    _, parcalar, tur = EGITIMLER[anahtar]
    dosya = os.path.join(MASA, *parcalar)
    v = None
    if not os.path.exists(dosya):
        print("  !! BULUNAMADI:", dosya)
    else:
        with open(dosya, encoding="utf-8") as f:
            r = [{k.strip(): x.strip() for k, x in s.items()} for s in csv.DictReader(f)]
        if tur == "log":
            v = {"ep": [int(x["epoch"]) for x in r],
                 "tr_loss": [float(x["train_loss"]) for x in r], "tr_acc": [float(x["train_acc"]) for x in r],
                 "va_loss": [float(x["val_loss"]) for x in r], "va_acc": [float(x["val_acc"]) for x in r]}
        else:   # Ultralytics: eğitim doğruluğu yok
            v = {"ep": [int(float(x["epoch"])) for x in r],
                 "tr_loss": [float(x["train/loss"]) for x in r], "tr_acc": None,
                 "va_loss": [float(x["val/loss"]) for x in r],
                 "va_acc": [float(x["metrics/accuracy_top1"]) for x in r]}
    _onbellek[anahtar] = v
    return v


def en_iyi(v):
    b = max(range(len(v["va_acc"])), key=lambda j: v["va_acc"][j])
    return v["ep"][b], v["va_acc"][b]


def yuzde(ax):
    ax.yaxis.set_major_formatter(plt.FuncFormatter(eksen_yuzde))


def kaydet(fig, klasor, ad):
    yol = os.path.join(OUT, klasor, ad)
    fig.savefig(yol)
    plt.close(fig)
    print("  ÇİZİLDİ ->", os.path.join(klasor, ad))
    return 1


# ------------------------------------------------------------------ 1) karşılaştırma: sadece val doğruluğu
def karsilastir(ad, baslik, seriler):
    """seriler: [(kısa etiket, anahtar)] -> tek panel, val doğruluğu."""
    var = [(e, oku(k)) for e, k in seriler]
    var = [(e, v) for e, v in var if v is not None]
    if len(var) < 2:
        print("  (karşılaştırma için yeterli veri yok, atlandı):", ad)
        return 0
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, (etiket, v) in enumerate(var):
        ep, en = en_iyi(v)
        ax.plot(v["ep"], v["va_acc"], "-", color=RENK[i], lw=2.2,
                label=f"{etiket}  –  en iyi %{yuzde_yaz(en)} (epoch {ep})")
        ax.plot(ep, en, "o", ms=8, color=RENK[i], markeredgecolor="white", markeredgewidth=2, zorder=5)
    ax.set_title(baslik, loc="left")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Doğrulama (val) doğruluğu")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True)); yuzde(ax)
    ax.legend(loc="lower right", fontsize=9)
    return kaydet(fig, "karsilastirma", ad)


# ------------------------------------------------------------------ 2) tek tek: kayıp + doğruluk, train + val
def tek(no, anahtar):
    v = oku(anahtar)
    if v is None:
        return 0
    baslik = EGITIMLER[anahtar][0]
    ep, en = en_iyi(v)
    fig, (axk, axd) = plt.subplots(1, 2, figsize=(11, 4.2))
    axk.plot(v["ep"], v["tr_loss"], "--", color=RENK[1], lw=1.8, label="train")
    axk.plot(v["ep"], v["va_loss"], "-", color=RENK[0], lw=2.2, label="val")
    if v["tr_acc"] is not None:
        axd.plot(v["ep"], v["tr_acc"], "--", color=RENK[1], lw=1.8, label="train")
    axd.plot(v["ep"], v["va_acc"], "-", color=RENK[0], lw=2.2, label="val")
    axd.plot(ep, en, "o", ms=8, color=RENK[0], markeredgecolor="white", markeredgewidth=2, zorder=5,
             label=f"en iyi val %{yuzde_yaz(en)} (epoch {ep})")
    axk.set_title("Kayıp"); axd.set_title("Doğruluk")
    for ax in (axk, axd):
        ax.set_xlabel("Epoch"); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    yuzde(axd)
    # açıklama kutusu çizgilerin üstüne binmesin diye grafiklerin altına, tek satır
    h, l = axd.get_legend_handles_labels()
    if v["tr_acc"] is None:
        hk, lk = axk.get_legend_handles_labels()
        h, l = [hk[0]] + h, [lk[0]] + l
    fig.suptitle(baslik, fontsize=12.5, fontweight="bold", color=YAZI, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(h, l, loc="lower center", ncol=len(h), fontsize=9.5, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    if v["tr_acc"] is None:
        fig.text(0.01, -0.04, "Not: Ultralytics eğitim doğruluğunu kaydetmiyor; doğruluk grafiğinde sadece val var.",
                 fontsize=8.5, color=IKINCIL)
    return kaydet(fig, "tek_tek", f"{no:02d}_{anahtar}.png")


# ------------------------------------------------------------------ 3) özet
def test_cubuk():
    satirlar = []
    for d in [os.path.join(MASA, "sonuclar_test", "test_sonuclari.csv"),
              os.path.join(MASA, "sonuclar_test", "ek_modeller", "test_sonuclari.csv")]:
        if os.path.exists(d):
            with open(d, encoding="utf-8") as f:
                satirlar += [(r["model"], float(r["test_top1"])) for r in csv.DictReader(f)]
        else:
            print("  !! BULUNAMADI:", d)
    if not satirlar:
        return 0
    duzelt = {"Kendi CNN - derin": "Kendi CNN - derin (80 epoch)", "Kendi CNN - geniş": "Kendi CNN - geniş (40 epoch)"}
    satirlar = sorted([(duzelt.get(m, m), x) for m, x in satirlar], key=lambda t: t[1])
    secilen = "EfficientNet-B0 (5 blok, AdamW)"
    fig, ax = plt.subplots(figsize=(10, 0.42 * len(satirlar) + 1.2))
    ax.barh(range(len(satirlar)), [x for _, x in satirlar], height=0.7, edgecolor="white", linewidth=2,
            color=["#184f95" if m == secilen else "#86b6ef" for m, _ in satirlar])
    ax.set_yticks(range(len(satirlar)))
    ax.set_yticklabels([m + ("  ★ uygulama" if m == secilen else "") for m, _ in satirlar], fontsize=9)
    for i, (_, x) in enumerate(satirlar):
        ax.text(x + 0.003, i, f"%{yuzde_yaz(x)}", va="center", fontsize=8.5, color=YAZI)
    ax.set_xlim(0.6, 0.92); ax.set_axisbelow(True); ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"%{x * 100:.0f}"))
    ax.set_xlabel("Test top-1 doğruluğu")
    ax.set_title("Bütün modellerin TEST doğruluğu (4.398 fotoğraf)", loc="left")
    fig.tight_layout()
    return kaydet(fig, "ozet", "01_test_dogrulugu.png")


if __name__ == "__main__":
    for k in ["karsilastirma", "tek_tek", "ozet"]:
        os.makedirs(os.path.join(OUT, k), exist_ok=True)
    print("Grafikler bu klasöre kaydedilecek:", OUT)
    n = 0

    print("\n[1/3] KARŞILAŞTIRMA (sadece val doğruluğu)")
    n += karsilastir("01_effnet_blok.png", "EfficientNet-B0 – açılan blok sayısı",
                     [("donuk", "eff_donuk"), ("1 blok (Adam)", "eff_1blok"), ("3 blok (AdamW)", "eff_3blok"), ("5 blok (AdamW)", "eff_5blok")])
    n += karsilastir("02_mobilenet_blok.png", "MobileNetV3-Small – açılan blok sayısı",
                     [("donuk", "mob_donuk"), ("1 blok (Adam)", "mob_1blok"), ("3 blok (AdamW)", "mob_3blok"), ("5 blok (AdamW)", "mob_5blok")])
    n += karsilastir("03_effnet_batch.png", "EfficientNet-B0 (1 blok) – batch size",
                     [("batch 16", "eff_1blok"), ("batch 32", "eff_b32"), ("batch 64", "eff_b64")])
    n += karsilastir("04_cnn_batch.png", "Kendi CNN (derin) – batch size (lr 0.001, 40 epoch)",
                     [("batch 16", "cnn_derin40"), ("batch 32", "cnn_b32"), ("batch 64", "cnn_b64"), ("batch 128", "cnn_b128")])
    n += karsilastir("05_cnn_derin_genis.png", "Kendi CNN – derin vs geniş (40 epoch)",
                     [("derin (10 konv)", "cnn_derin40"), ("geniş (4 konv)", "cnn_genis40")])
    n += karsilastir("06_cnn_lr.png", "Kendi CNN (derin) – öğrenme hızı",
                     [("lr 0.001 (40 epoch)", "cnn_derin40"), ("lr 0.01 (50 epoch)", "cnn_lr001")])
    n += karsilastir("07_yolo_epoch.png", "YOLO26n-cls – epoch sayısı",
                     [("20 epoch", "yolo_20"), ("50 epoch", "yolo_50")])
    n += karsilastir("08_cnn_epoch.png", "Kendi CNN (derin, batch 16) – epoch sayısı",
                     [("40 epoch", "cnn_derin40"), ("80 epoch", "cnn_derin80")])
    n += karsilastir("09_cnn_batch64_epoch.png", "Kendi CNN (derin, batch 64) – epoch sayısı",
                     [("40 epoch", "cnn_b64"), ("80 epoch", "cnn_b64_80")])
    n += karsilastir("10_modeller.png", "Her modelin en iyi hâli",
                     [("EfficientNet-B0 (5 blok)", "eff_5blok"), ("MobileNetV3-Small (5 blok)", "mob_5blok"),
                      ("YOLO26n-cls (50 epoch)", "yolo_50"), ("Kendi CNN derin (80 epoch)", "cnn_derin80")])

    print("\n[2/3] TEK TEK (her eğitim ayrı: kayıp + doğruluk, train + val)")
    for i, k in enumerate(EGITIMLER, 1):
        n += tek(i, k)

    print("\n[3/3] ÖZET")
    n += test_cubuk()
    km = os.path.join(MASA, "sonuclar_test", "karisiklik_efficientnet_b0.png")
    if os.path.exists(km):
        shutil.copy(km, os.path.join(OUT, "ozet", "02_karisiklik_matrisi.png"))
        print("  KOPYALANDI ->", os.path.join("ozet", "02_karisiklik_matrisi.png")); n += 1
    else:
        print("  !! BULUNAMADI:", km)

    print(f"\nBitti: toplam {n} grafik. Klasör açılıyor: {OUT}")
    if sys.platform.startswith("win"):
        os.startfile(OUT)
