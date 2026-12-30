"""Kopyaları temizleyerek %80/%10/%10 ayrımı baştan yapar.
- Aynı içerikli (MD5) dosyalardan sınıf içinde yalnız biri tutulur.
- Birden fazla sınıfta geçen fotoğraflar (çelişkili etiket) tamamen çıkarılır.
- Çıkarılanların listesi: TVT_temiz\cikarilanlar.csv
Eski TVT klasörüne dokunmaz.
    python TVT_KOD_temiz.py
"""
import csv, hashlib, os, random, shutil
from collections import defaultdict

random.seed(42)
src = r"C:\Users\ardac\Desktop\TR-yemekler\Turkish Food"   # ham veri (102 sınıf klasörü)
dst = r"C:\Users\ardac\Desktop\TVT_temiz"
ratios = {"Train": 0.8, "Val": 0.1, "Test": 0.1}
exts = (".jpg", ".jpeg", ".png")

if os.path.exists(dst):
    raise SystemExit("TVT_temiz zaten var; sil veya adını değiştir.")

classes = sorted(c for c in os.listdir(src) if os.path.isdir(os.path.join(src, c)))
print(len(classes), "sınıf bulundu")

# 1) Tüm dosyaların içerik özetini çıkar
hash_to = defaultdict(list)   # hash -> [(sınıf, dosya)]
for cls in classes:
    for f in sorted(os.listdir(os.path.join(src, cls))):
        if f.lower().endswith(exts):
            with open(os.path.join(src, cls, f), "rb") as fp:
                hash_to[hashlib.md5(fp.read()).hexdigest()].append((cls, f))
toplam = sum(len(v) for v in hash_to.values())
print("Toplam dosya:", toplam, "| benzersiz:", len(hash_to))

# 2) Kopyaları ve çelişkili etiketleri ayıkla
tutulan = defaultdict(list)    # sınıf -> [dosya]
cikarilan = []                 # (sınıf, dosya, sebep)
for h, liste in hash_to.items():
    siniflar = {c for c, _ in liste}
    if len(siniflar) > 1:
        cikarilan += [(c, f, "farkli_siniflarda_ayni_foto") for c, f in liste]
        continue
    cls, ilk = liste[0]                      # sıralı listede ilk dosya tutulur
    tutulan[cls].append(ilk)
    cikarilan += [(c, f, f"kopya_tutulan={ilk}") for c, f in liste[1:]]

# 3) Sınıf bazında ayır (eski kodla aynı kural)
total = {k: 0 for k in ratios}
for cls in classes:
    files = sorted(tutulan[cls])
    random.shuffle(files)
    n = len(files)
    n_val = max(1, round(n * ratios["Val"]))
    n_test = max(1, round(n * ratios["Test"]))
    splits = {"Val": files[:n_val], "Test": files[n_val:n_val + n_test], "Train": files[n_val + n_test:]}
    for split, items in splits.items():
        out = os.path.join(dst, split, cls)
        os.makedirs(out, exist_ok=True)
        for f in items:
            shutil.copy2(os.path.join(src, cls, f), os.path.join(out, f))
        total[split] += len(items)

with open(os.path.join(dst, "cikarilanlar.csv"), "w", newline="", encoding="utf-8") as fp:
    w = csv.writer(fp)
    w.writerow(["sinif", "dosya", "sebep"])
    w.writerows(cikarilan)

n_celiski = sum(1 for _, _, s in cikarilan if s.startswith("farkli"))
print(f"Çıkarılan: {len(cikarilan)} dosya (kopya: {len(cikarilan) - n_celiski}, çelişkili etiket: {n_celiski})")
print("Yeni ayrım:", total, "| toplam:", sum(total.values()))
bos = [c for c in classes if len(tutulan[c]) < 10]
if bos:
    print("UYARI - 10'dan az fotoğrafı kalan sınıflar:", bos)
