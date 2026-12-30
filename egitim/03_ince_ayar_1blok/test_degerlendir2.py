r"""SON DEĞERLENDİRME: Tüm denemeler bitip son modeller DOĞRULAMAYA göre seçildikten sonra BİR KEZ çalıştırılır.
    python test_degerlendir2.py ince_ayar_1blok/efficientnet_b0 ince_ayar_1blok/mobilenet_v3_small kendi_cnn/cnn_derin
Her birinin en_iyi.pt ağırlığını test setinde ölçer (top-1, top-5).
Sonuç: sonuclar_temiz\test_sonuclari.json
"""
import json, os, sys
import torch
import torch.nn as nn
from ortak2 import OUT, model_kur, veri_yukleyiciler, degerlendir


@torch.no_grad()
def top5(model, loader, cihaz):
    model.eval()
    dogru, n = 0, 0
    for x, y in loader:
        x, y = x.to(cihaz), y.to(cihaz)
        dogru += (model(x).topk(5, 1).indices == y[:, None]).any(1).sum().item()
        n += y.size(0)
    return dogru / n


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Hangi modelleri test edeyim? Örnek: python test_degerlendir2.py ince_ayar_1blok/efficientnet_b0")
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    sonuc_dosyasi = os.path.join(OUT, "test_sonuclari.json")
    sonuclar = json.load(open(sonuc_dosyasi, encoding="utf-8")) if os.path.exists(sonuc_dosyasi) else {}
    for hedef in sys.argv[1:]:
        yol = os.path.join(OUT, hedef, "en_iyi.pt")
        if not os.path.exists(yol):
            print(f"{hedef}: en_iyi.pt yok, atlanıyor"); continue
        ad = os.path.basename(hedef.rstrip("/\\"))
        ck = torch.load(yol, map_location=cihaz)
        model = model_kur(ad, len(ck["siniflar"]))
        model.load_state_dict(ck["model"]); model.to(cihaz)
        _, _, test_loader, siniflar = veri_yukleyiciler(ad, 32)
        assert siniflar == ck["siniflar"]
        loss, acc = degerlendir(model, test_loader, nn.CrossEntropyLoss(), cihaz)
        t5 = top5(model, test_loader, cihaz)
        sonuclar[hedef] = {"test_loss": round(loss, 4), "test_top1": round(acc, 4), "test_top5": round(t5, 4),
                           "secilen_epoch": ck["epoch"], "val_acc": round(ck["val_acc"], 4)}
        print(hedef, sonuclar[hedef])
    with open(sonuc_dosyasi, "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, ensure_ascii=False, indent=2)
    print("Kaydedildi:", sonuc_dosyasi)
