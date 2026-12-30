"""Kullanım:
    python egit.py --model mobilenet_v3_small
    python egit.py --model efficientnet_b0
Hocanın ilk deneme ayarları: 10 epoch, batch 16, Adam, lr 0.001, özellik çıkarıcı donuk.
Bellek yetmezse otomatik olarak batch 8 ile yeniden başlar.
Test setine BURADA dokunulmaz; o test_degerlendir.py'nin işi.
"""
import argparse, csv, json, os, time
import torch
import torch.nn as nn
from ortak import (OUT, MODELLER, seed_sabitle, model_kur, donuk_kisimlari_eval_yap,
                   veri_yukleyiciler, degerlendir)


def egit(ad, batch_size, epochs, lr, num_workers):
    seed_sabitle(42)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    klasor = os.path.join(OUT, ad)
    os.makedirs(klasor, exist_ok=True)

    # Modeli önce 1000 sınıfla değil, doğrudan bizim sınıf sayımızla kurmak için önce weights'i alıyoruz
    _, weights = model_kur(ad, 1)
    train_loader, val_loader, _, siniflar = veri_yukleyiciler(weights, batch_size, num_workers)
    model, _ = model_kur(ad, len(siniflar))
    model.to(cihaz)

    egitilen = [p for p in model.parameters() if p.requires_grad]
    print(f"[{ad}] cihaz={cihaz} sınıf={len(siniflar)} batch={batch_size} "
          f"eğitilen parametre={sum(p.numel() for p in egitilen):,} / toplam={sum(p.numel() for p in model.parameters()):,}")
    print(f"Train={len(train_loader.dataset)} Val={len(val_loader.dataset)}")

    optimizer = torch.optim.Adam(egitilen, lr=lr)
    kriter = nn.CrossEntropyLoss()

    log_yolu = os.path.join(klasor, "log.csv")
    with open(log_yolu, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "sure_sn"])

    en_iyi_val, en_iyi_epoch = 0.0, 0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        donuk_kisimlari_eval_yap(model)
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
        print(f"Epoch {epoch}/{epochs} | train kayıp {tr_loss:.4f} doğ {tr_acc:.4f} | "
              f"val kayıp {va_loss:.4f} doğ {va_acc:.4f} | {sure:.0f} sn")

        # Model seçimi doğrulama doğruluğuna göre
        if va_acc > en_iyi_val:
            en_iyi_val, en_iyi_epoch = va_acc, epoch
            torch.save({"model": model.state_dict(), "siniflar": siniflar, "epoch": epoch,
                        "val_acc": va_acc, "batch_size": batch_size}, os.path.join(klasor, "en_iyi.pt"))

    ozet = {"model": ad, "epochs": epochs, "batch_size": batch_size, "optimizer": "Adam", "lr": lr,
            "donuk_ozellik_cikarici": True, "egitilen_parametre": sum(p.numel() for p in egitilen),
            "en_iyi_val_acc": en_iyi_val, "en_iyi_epoch": en_iyi_epoch, "cihaz": cihaz}
    with open(os.path.join(klasor, "ozet.json"), "w", encoding="utf-8") as f:
        json.dump(ozet, f, ensure_ascii=False, indent=2)
    print("Bitti:", ozet)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELLER, required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.001)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    try:
        egit(a.model, a.batch_size, a.epochs, a.lr, a.workers)
    except torch.cuda.OutOfMemoryError:
        if a.batch_size > 8:
            print("GPU belleği yetmedi -> batch size 8 ile baştan başlıyorum")
            torch.cuda.empty_cache()
            egit(a.model, 8, a.epochs, a.lr, a.workers)
        else:
            raise
