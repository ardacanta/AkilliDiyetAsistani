"""SON DEĞERLENDİRME: İki model de eğitildikten sonra bir kez çalıştırılır.
    python test_degerlendir.py
Her modelin doğrulamaya göre seçilmiş en iyi ağırlığını (en_iyi.pt) test setinde ölçer.
"""
import json, os
import torch
import torch.nn as nn
from ortak import OUT, MODELLER, model_kur, veri_yukleyiciler, degerlendir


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
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    sonuclar = {}
    for ad in MODELLER:
        yol = os.path.join(OUT, ad, "en_iyi.pt")
        if not os.path.exists(yol):
            print(f"{ad}: en_iyi.pt yok, atlanıyor"); continue
        ck = torch.load(yol, map_location=cihaz)
        model, weights = model_kur(ad, len(ck["siniflar"]))
        model.load_state_dict(ck["model"]); model.to(cihaz)
        _, _, test_loader, siniflar = veri_yukleyiciler(weights, 32)
        assert siniflar == ck["siniflar"]
        loss, acc = degerlendir(model, test_loader, nn.CrossEntropyLoss(), cihaz)
        t5 = top5(model, test_loader, cihaz)
        sonuclar[ad] = {"test_loss": round(loss, 4), "test_top1": round(acc, 4), "test_top5": round(t5, 4),
                        "secilen_epoch": ck["epoch"], "val_acc": round(ck["val_acc"], 4)}
        print(ad, sonuclar[ad])
    with open(os.path.join(OUT, "test_sonuclari.json"), "w", encoding="utf-8") as f:
        json.dump(sonuclar, f, ensure_ascii=False, indent=2)
