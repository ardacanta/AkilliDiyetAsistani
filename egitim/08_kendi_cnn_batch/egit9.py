r"""KENDİ CNN (derin) - BATCH SIZE DENEMESİ (hocanın isteği: lr 0.001 ile batch 32, 64, 128).
Batch 16 ile aynı ayarlar: cnn_derin, sıfırdan, AdamW (weight decay 0.01), lr 0.001, en fazla 40 epoch,
erken durdurma patience 5, kademeli lr azaltma (val 2 epoch artmazsa lr yarıya). Tek değişen: batch size.
Karşılaştırma tabanı: batch 16, 40 epoch -> sonuclar_cnn\kendi_cnn\cnn_derin (val %77,4)
Sadece batch size'ı yaz:
    python egit9.py --batch-size 32
    python egit9.py --batch-size 64
    python egit9.py --batch-size 128
Üçünü arka arkaya (PowerShell, gece için):
    python egit9.py --batch-size 128; python egit9.py --batch-size 64; python egit9.py --batch-size 32
Sonuçlar: Desktop\sonuclar_cnn_batch\batch_<N>\cnn_derin\
GPU belleği yetmezse (en olası batch 128'de) eğitim batch'i DEĞİŞTİRMEDEN durur ve
BELLEK_YETMEDI.txt yazar. O zaman: python egit9.py --batch-size 128 --amp  (karışık hassasiyet, ~yarı bellek)
"""
import argparse, csv, json, os, time
import torch
import torch.nn as nn
from ortak9 import (OUT, DONUK_SONUC, MODELLER, KENDI_CNN, seed_sabitle, model_kur, egitim_moduna_al,
                   veri_yukleyiciler, degerlendir)


def varsayilan_deney_batch(batch_size, amp):
    return f"batch_{batch_size}" + ("_amp" if amp else "")


def varsayilan_deney(ad, acik_blok):
    if ad in KENDI_CNN:
        return "kendi_cnn"
    return f"ince_ayar_{acik_blok}blok" if acik_blok > 0 else "donuk_erken_durdurma"


def egit(a, batch_size):
    seed_sabitle(42)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    deney = a.deney or varsayilan_deney_batch(batch_size, a.amp)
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
    print(f"Train={len(train_loader.dataset)} Val={len(val_loader.dataset)} | "
          f"erken durdurma: {a.izle}, patience={a.patience}")

    optimizer = torch.optim.AdamW(egitilen, lr=a.lr, weight_decay=a.weight_decay)
    # Kademeli lr azaltma: val doğruluğu 'lr_patience' epoch artmazsa lr 'lr_factor' ile çarpılır
    olcekleyici = torch.amp.GradScaler("cuda", enabled=a.amp)   # --amp yoksa hiçbir şey yapmaz
    zamanlayici = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=a.lr_factor, patience=a.lr_patience)
    kriter = nn.CrossEntropyLoss()

    log_yolu = os.path.join(klasor, "log.csv")
    with open(log_yolu, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "sure_sn", "lr"])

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
            with torch.autocast("cuda", dtype=torch.float16, enabled=a.amp):
                cikti = model(x)
                kayip = kriter(cikti, y)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(optimizer)
            olcekleyici.update()
            toplam_kayip += kayip.item() * y.size(0)
            dogru += (cikti.argmax(1) == y).sum().item()
            n += y.size(0)
            if epoch == 1 and i == 50 and cihaz == "cuda":
                print(f"  GPU bellek kullanımı (en yüksek): {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")
            if i % 200 == 0:
                print(f"  epoch {epoch} adım {i}/{len(train_loader)} kayıp={toplam_kayip/n:.4f} doğruluk={dogru/n:.4f}")
        tr_loss, tr_acc = toplam_kayip / n, dogru / n
        va_loss, va_acc = degerlendir(model, val_loader, kriter, cihaz)
        sure = time.time() - t0
        simdiki_lr = optimizer.param_groups[0]["lr"]   # bu epochta kullanılan lr

        with open(log_yolu, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{tr_loss:.4f}", f"{tr_acc:.4f}", f"{va_loss:.4f}", f"{va_acc:.4f}", f"{sure:.0f}", f"{simdiki_lr:g}"])
        print(f"Epoch {epoch}/{a.epochs} | train kayıp {tr_loss:.4f} doğ {tr_acc:.4f} | "
              f"val kayıp {va_loss:.4f} doğ {va_acc:.4f} | {sure:.0f} sn | lr {simdiki_lr:g}")
        zamanlayici.step(va_acc)
        if optimizer.param_groups[0]["lr"] < simdiki_lr:
            print(f"  -> val doğruluğu {a.lr_patience + 1} epoch üst üste artmadı: lr {simdiki_lr:g} -> {optimizer.param_groups[0]['lr']:g}")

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
            "batch_size": batch_size, "amp": a.amp, "optimizer": "AdamW", "weight_decay": a.weight_decay, "lr": a.lr, "lr_azaltma": f"x{a.lr_factor}, {a.lr_patience + 1} epoch artmazsa", "son_lr": optimizer.param_groups[0]["lr"], "acik_blok": a.acik_blok,
            "erken_durdurma_olcut": a.izle, "patience": a.patience, "baslangic_agirligi": baslangic,
            "egitilen_parametre": n_egitilen, "toplam_parametre": n_toplam,
            "en_iyi_val_acc": en_iyi_val_acc, "en_iyi_epoch": en_iyi_epoch, "cihaz": cihaz}
    with open(os.path.join(klasor, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)
    print("Bitti:", ozet)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=KENDI_CNN, default="cnn_derin")
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=40, help="üst sınır; erken durdurma daha önce kesebilir")
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--lr-factor", type=float, default=0.5, help="lr azaltılırken çarpılacak sayı")
    ap.add_argument("--lr-patience", type=int, default=1,
                    help="PyTorch ReduceLROnPlateau patience: 1 = val doğruluğu 2 epoch üst üste artmazsa lr azalır")
    ap.add_argument("--acik-blok", type=int, default=0, help="ince ayarda açılacak son blok sayısı (0 = donuk)")
    ap.add_argument("--patience", type=int, default=5, help="kaç epoch iyileşme olmazsa dursun")
    ap.add_argument("--izle", choices=["val_acc", "val_loss"], default="val_acc")
    ap.add_argument("--deney", default=None, help="sonuç alt klasörünün adı (boşsa otomatik)")
    ap.add_argument("--baslangic", default=None, help="başlangıç ağırlığı (.pt); ince ayarda boşsa donuk modelinki")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--amp", action="store_true", help="karışık hassasiyet (fp16): GPU belleği yetmezse")
    a = ap.parse_args()
    try:
        egit(a, a.batch_size)
    except torch.cuda.OutOfMemoryError:
        # Batch denemesinde batch'i KENDİLİĞİNDEN küçültmek yanlış olur -> dur ve haber ver
        mesaj = (f"GPU BELLEĞİ YETMEDİ: batch {a.batch_size}" + (" (amp açık)" if a.amp else "") +
                 f". Batch değiştirilmeden durduruldu.\nÇözüm: python egit9.py --batch-size {a.batch_size} --amp")
        print("\n" + "=" * 70 + "\n" + mesaj + "\n" + "=" * 70)
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"BELLEK_YETMEDI_batch_{a.batch_size}.txt"), "w", encoding="utf-8") as f:
            f.write(mesaj + "\n")
