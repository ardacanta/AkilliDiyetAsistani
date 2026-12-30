"""Kopyaları temizlenmiş ANA veri setini (ayrımsız) masaüstüne kaydeder.
TVT_temiz içindeki Train + Val + Test'i tekrar sınıf klasörlerinde birleştirir.
Sonuç: Desktop\Turkish Food_temiz\<sınıf>\<dosya>  (102 sınıf, 44.005 fotoğraf)
    python temiz_ana_veri.py
"""
import os, shutil

kaynak = r"C:\Users\ardac\Desktop\TVT_temiz"
hedef = r"C:\Users\ardac\Desktop\Turkish Food_temiz"

if os.path.exists(hedef):
    raise SystemExit("'Turkish Food_temiz' zaten var; sil veya adını değiştir.")

toplam = 0
for split in ["Train", "Val", "Test"]:
    for sinif in sorted(os.listdir(os.path.join(kaynak, split))):
        k = os.path.join(kaynak, split, sinif)
        h = os.path.join(hedef, sinif)
        os.makedirs(h, exist_ok=True)
        for f in os.listdir(k):
            yol = os.path.join(h, f)
            if os.path.exists(yol):
                raise SystemExit(f"Aynı isimde dosya var, durduruldu: {yol}")
            shutil.copy2(os.path.join(k, f), yol)
            toplam += 1
    print(split, "eklendi")

siniflar = os.listdir(hedef)
print(f"\nBitti: {len(siniflar)} sınıf, {toplam} fotoğraf -> {hedef}")
