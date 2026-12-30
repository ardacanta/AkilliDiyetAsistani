r"""ARA KATMAN DENEMESİ (hocanın isteği): optimizer AdamW, daha fazla blok açık.
Ayarlar hazır: AdamW (weight decay 0.01), lr 0.0001, batch 16, en fazla 20 epoch, patience 3.
Başlangıç: 1. aşamanın (donuk) en iyi ağırlığı - 1 blok ince ayardaki gibi.
Model ve açılacak blok sayısını yaz:
    python egit5.py --model efficientnet_b0 --acik-blok 3
    python egit5.py --model efficientnet_b0 --acik-blok 5
    python egit5.py --model mobilenet_v3_small --acik-blok 3
    python egit5.py --model mobilenet_v3_small --acik-blok 5
    (AdamW etkisini ayrı görmek için kontrol: --acik-blok 1)
Sonuçlar: Desktop\sonuclar_ara_katman\adamw_<N>blok\<model>\
"""
import argparse, csv, json, os, time
import torch
import torch.nn as nn
from ortak5 import (OUT, DONUK_SONUC, MODELLER, KENDI_CNN, seed_sabitle, model_kur, egitim_moduna_al,
                   veri_yukleyiciler, degerlendir)


def varsayilan_deney(ad, acik_blok):
    return f"adamw_{acik_blok}blok"


def egit(a, batch_size):
    seed_sabitle(42)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    deney = a.deney or varsayilan_deney(a.model, a.acik_blok)
    klasor = os.path.join(OUT, deney, a.model)
    os.makedirs(klasor, exist_ok=True)

    train_loader, val_loader, _, siniflar = veri_yukleyiciler(a.model, batch_size, a.workers)
    model = model_kur(a.model, len(siniflar), a.acik_blok)

    # İnce ayarda: son katmanı rastgele başlatmak yerine donuk eğitimin en iyi ağırlığından başla
    baslangic = a.baslangic
    if baslangic is None and a.acik_blok > 0:
        aday = os.path.join(DONUK_SONUC, a.model, "en_iyi.pt")   # 1. aşamanın (donuk) sonucu
        baslangic = aday if os.path.exists(aday) else None
    if baslangic:
        ck = torch.load(baslangic, map_location="cpu")
        assert ck["siniflar"] == siniflar, "Başlangıç ağırlığının sınıfları farklı!"
        model.load_state_dict(ck["model"])
        print(f"Başlangıç ağırlığı: {baslangic} (o eğitimdeki val doğ {ck['val_acc']:.4f})")
    model.to(cihaz)

    egitilen = [p for p in model.parameters() if p.requires_grad]
    n_egitilen = sum(p.numel() for p in egitilen)
    n_toplam = sum(p.numel() for p in model.parameters())
    print(f"[{deney}/{a.model}] cihaz={cihaz} sınıf={len(siniflar)} batch={batch_size} lr={a.lr} "
          f"açık blok={a.acik_blok} eğitilen parametre={n_egitilen:,} / toplam={n_toplam:,}")
    acik = [i for i, b in enumerate(model.features) if any(p.requires_grad for p in b.parameters())]
    print(f"Açık özellik blokları (features indeksleri): {acik} / toplam {len(model.features)} blok")
    print(f"Train={len(train_loader.dataset)} Val={len(val_loader.dataset)} | "
          f"erken durdurma: {a.izle}, patience={a.patience}")

    optimizer = torch.optim.AdamW(egitilen, lr=a.lr, weight_decay=a.weight_decay)
    kriter = nn.CrossEntropyLoss()

    log_yolu = os.path.join(klasor, "log.csv")
    with open(log_yolu, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "sure_sn"])

    # val_acc büyüdükçe iyi, val_loss küçüldükçe iyi
    en_iyi_skor = -float("inf")
    en_iyi_epoch, en_iyi_val_acc, sabir, durdugu = 0, 0.0, 0, a.epochs
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        egitim_moduna_al(model)
        toplam_kayip, dogru, n = 0.0, 0, 0
        for i, (x, y) in enumerate(train_loader, 1):
            x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
            optimizer.zero_grad()
            cikti = model(x)
            kayip = kriter(cikti, y)
            kayip.backward()
            optimizer.step()
            toplam_kayip += kayip.item() * y.size(0)
            dogru += (cikti.argmax(1) == y).sum().item()
            n += y.size(0)
            if i % 200 == 0:
                print(f"  epoch {epoch} adım {i}/{len(train_loader)} kayıp={toplam_kayip/n:.4f} doğruluk={dogru/n:.4f}")
        tr_loss, tr_acc = toplam_kayip / n, dogru / n
        va_loss, va_acc = degerlendir(model, val_loader, kriter, cihaz)
        sure = time.time() - t0

        with open(log_yolu, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{tr_loss:.4f}", f"{tr_acc:.4f}", f"{va_loss:.4f}", f"{va_acc:.4f}", f"{sure:.0f}"])
        print(f"Epoch {epoch}/{a.epochs} | train kayıp {tr_loss:.4f} doğ {tr_acc:.4f} | "
              f"val kayıp {va_loss:.4f} doğ {va_acc:.4f} | {sure:.0f} sn")

        skor = va_acc if a.izle == "val_acc" else -va_loss
        if skor > en_iyi_skor:
            en_iyi_skor, en_iyi_epoch, en_iyi_val_acc, sabir = skor, epoch, va_acc, 0
            torch.save({"model": model.state_dict(), "siniflar": siniflar, "epoch": epoch, "val_acc": va_acc,
                        "batch_size": batch_size, "acik_blok": a.acik_blok}, os.path.join(klasor, "en_iyi.pt"))
            print(f"  -> en iyi model kaydedildi (epoch {epoch})")
        else:
            sabir += 1
            print(f"  -> {a.izle} iyileşmedi ({sabir}/{a.patience})")
            if sabir >= a.patience:
                durdugu = epoch
                print(f"ERKEN DURDURMA: {a.patience} epoch boyunca iyileşme yok, epoch {epoch}'da durduruldu.")
                break

    ozet = {"deney": deney, "model": a.model, "epochs_ust_sinir": a.epochs, "durdugu_epoch": durdugu,
            "batch_size": batch_size, "optimizer": "AdamW", "weight_decay": a.weight_decay, "lr": a.lr, "acik_blok": a.acik_blok,
            "erken_durdurma_olcut": a.izle, "patience": a.patience, "baslangic_agirligi": baslangic,
            "egitilen_parametre": n_egitilen, "toplam_parametre": n_toplam,
            "en_iyi_val_acc": en_iyi_val_acc, "en_iyi_epoch": en_iyi_epoch, "cihaz": cihaz}
    with open(os.path.join(klasor, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)
    print("Bitti:", ozet)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mobilenet_v3_small", "efficientnet_b0"], required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=20, help="üst sınır; erken durdurma daha önce kesebilir")
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--acik-blok", type=int, required=True, help="ince ayarda açılacak son blok sayısı (0 = donuk)")
    ap.add_argument("--patience", type=int, default=3, help="kaç epoch iyileşme olmazsa dursun")
    ap.add_argument("--izle", choices=["val_acc", "val_loss"], default="val_acc")
    ap.add_argument("--deney", default=None, help="sonuç alt klasörünün adı (boşsa otomatik)")
    ap.add_argument("--baslangic", default=None, help="başlangıç ağırlığı (.pt); ince ayarda boşsa donuk modelinki")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    try:
        egit(a, a.batch_size)
    except torch.cuda.OutOfMemoryError:
        if a.batch_size > 8:
            print("GPU belleği yetmedi -> batch size 8 ile baştan başlıyorum")
            torch.cuda.empty_cache()
            egit(a, 8)
        else:
            raise
