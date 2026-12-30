import os

# Sadece anne-koftesi klasörünün tam yolu
klasor_yolu = r"C:\Users\ardac\Desktop\TR-yemekler\Turkish Food\adana-kebap"

dosyalar = os.listdir(klasor_yolu)
sayac = 0  # 0000'dan başlaması için

for dosya in dosyalar:
  uzanti = os.path.splitext(dosya)[1].lower()
  if uzanti in [".jpg", ".jpeg", ".png"]:
    yeni_isim = f"adana-kebap{sayac:04d}{uzanti}"

    eski_yol = os.path.join(klasor_yolu, dosya)
    yeni_yol = os.path.join(klasor_yolu, yeni_isim)

    os.rename(eski_yol, yeni_yol)
    sayac += 1

print("Sadece anne-koftesi klasöründeki fotoğraflar başarıyla yeniden adlandırıldı!")