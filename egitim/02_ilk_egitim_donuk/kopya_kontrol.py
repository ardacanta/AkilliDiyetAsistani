"""Train / Val / Test arasında birebir aynı fotoğraf var mı kontrol eder (veri sızıntısı).
Dosya içeriğine bakar (isim farklı olsa bile aynı dosyayı yakalar).
    python kopya_kontrol.py
"""
import hashlib, os
from collections import defaultdict
from ortak import ROOT

EXTS = (".jpg", ".jpeg", ".png")
hashler = defaultdict(list)   # hash -> [(split, sınıf, dosya), ...]

for split in ["Train", "Val", "Test"]:
    for sinif in sorted(os.listdir(os.path.join(ROOT, split))):
        klasor = os.path.join(ROOT, split, sinif)
        for f in os.listdir(klasor):
            if f.lower().endswith(EXTS):
                with open(os.path.join(klasor, f), "rb") as fp:
                    h = hashlib.md5(fp.read()).hexdigest()
                hashler[h].append((split, sinif, f))
    print(split, "tarandı")

ayni_split, capraz, farkli_sinif = 0, defaultdict(int), 0
ornekler = []
for h, liste in hashler.items():
    if len(liste) < 2:
        continue
    splitler = {s for s, _, _ in liste}
    siniflar = {c for _, c, _ in liste}
    if len(siniflar) > 1:
        farkli_sinif += 1
    if len(splitler) == 1:
        ayni_split += 1
    else:
        for s in splitler - {"Train"}:
            if "Train" in splitler:
                capraz[f"Train-{s}"] += 1
        if {"Val", "Test"} <= splitler:
            capraz["Val-Test"] += 1
        if len(ornekler) < 10:
            ornekler.append(liste)

print(f"\nToplam benzersiz fotoğraf: {len(hashler)}")
print(f"Aynı split içinde kopya grubu: {ayni_split}")
print(f"Splitler arası kopya grubu   : {dict(capraz) or 'YOK'}")
print(f"Farklı sınıflarda aynı foto  : {farkli_sinif}")
if ornekler:
    print("\nÖrnekler:")
    for liste in ornekler:
        print("  ", liste)
