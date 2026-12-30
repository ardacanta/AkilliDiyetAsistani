import os, random, shutil

random.seed(42)
src = r"C:\Users\ardac\Desktop\TR-yemekler\Turkish Food"   # ham veri (102 sınıf klasörü)
dst = r"C:\Users\ardac\Desktop\TVT"       # oluşacak: Train / Val / Test
ratios = {"Train": 0.8, "Val": 0.1, "Test": 0.1}
exts = (".jpg", ".jpeg", ".png")

if os.path.exists(dst):
    raise SystemExit("dataset klasörü zaten var; sil veya adını değiştir.")

total = {k: 0 for k in ratios}
classes = sorted(c for c in os.listdir(src) if os.path.isdir(os.path.join(src, c)))
print(len(classes), "sınıf bulundu")

for cls in classes:
    cls_dir = os.path.join(src, cls)
    files = sorted(f for f in os.listdir(cls_dir) if f.lower().endswith(exts))
    random.shuffle(files)
    n = len(files)
    n_val = max(1, round(n * ratios["Val"]))
    n_test = max(1, round(n * ratios["Test"]))
    splits = {
        "Val": files[:n_val],
        "Test": files[n_val:n_val + n_test],
        "Train": files[n_val + n_test:],
    }
    for split, items in splits.items():
        out = os.path.join(dst, split, cls)
        os.makedirs(out, exist_ok=True)
        for f in items:
            shutil.copy2(os.path.join(cls_dir, f), os.path.join(out, f))
        total[split] += len(items)

print(total)