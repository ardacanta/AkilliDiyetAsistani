r"""
internet_test1.py  -  İnternetten (Google) indirilen fotoğrafları modele tahmin ettirir.

Hazırlık:
  1) Masaüstünde "internet_foto" adlı bir klasör aç.
  2) Google Görseller'den yemek fotoğrafları indirip bu klasöre koy.
  3) Her dosyaya yemeğin adıyla başlayan bir isim ver (Türkçe karakter yok):
        manti_1.jpg, lahmacun_1.jpg, mercimek-corbasi_1.jpg, iskender_2.png ...
     (İsimler siniflar listesindekiyle aynı olmalı. Bilinmeyen isimler "gerçek: ?" olarak gösterilir.)

Çalıştırma:
  cd C:\Users\ardac\Desktop
  python internet_test1.py

Çıktılar (Masaüstü\rapor_tahmin\):
  internet_tahminler.png  -> her fotoğraf + modelin ilk 3 tahmini (yeşil: doğru, kırmızı: yanlış)
  internet_sonuclar.csv   -> her fotoğrafın sonucu
"""
import argparse, csv, math, os
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MASA = r"C:\Users\ardac\Desktop"
MODEL_YOLU = os.path.join(MASA, r"sonuclar_ara_katman\adamw_5blok\efficientnet_b0\en_iyi.pt")
KLASOR = os.path.join(MASA, "internet_foto")
CIKTI = os.path.join(MASA, "rapor_tahmin")
ESIK = 0.50   # uygulamadaki "Emin olamadım" eşiği ile aynı
UZANTI = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

AD = {
    "adana-kebap": "Adana kebap",
    "anne-koftesi": "Anne köftesi",
    "armut": "Armut",
    "avokado": "Avokado",
    "ayran": "Ayran",
    "baklava": "Baklava",
    "beyaz-lahana-sarmasi": "Lahana sarması",
    "biber-dolma": "Biber dolma",
    "brokoli": "Brokoli",
    "bruksel-lahanasi": "Brüksel lahanası",
    "bulgur-pilavi": "Bulgur pilavı",
    "cacik": "Cacık",
    "canak-enginar": "Çanak enginar",
    "cay": "Çay",
    "cig-kofte": "Çiğ köfte",
    "cilek": "Çilek",
    "cipura": "Çipura",
    "coban-salatasi": "Çoban salatası",
    "domates": "Domates",
    "domates-corbasi": "Domates çorbası",
    "dondurma": "Dondurma",
    "doner": "Döner",
    "ekmek": "Ekmek",
    "elma": "Elma",
    "erik": "Erik",
    "et-sote": "Et sote",
    "hamsi-tava": "Hamsi tava",
    "haslanmis-yumurta": "Haşlanmış yumurta",
    "havuc": "Havuç",
    "hunkar-begendi": "Hünkar beğendi",
    "icli-kofte": "İçli köfte",
    "incir": "İncir",
    "iskender": "İskender",
    "ispanak-yemegi": "Ispanak yemeği",
    "kabak-mucver": "Kabak mücver",
    "kalburabasti": "Kalburabastı",
    "karnabahar": "Karnabahar",
    "karniyarik": "Karnıyarık",
    "karpuz": "Karpuz",
    "kavun": "Kavun",
    "kayisi": "Kayısı",
    "kazandibi": "Kazandibi",
    "kemal-pasa-tatlisi": "Kemalpaşa tatlısı",
    "kiraz": "Kiraz",
    "kisir": "Kısır",
    "kivi": "Kivi",
    "kiymali-borek": "Kıymalı börek",
    "kiymali-pide": "Kıymalı pide",
    "kokorec": "Kokoreç",
    "lahmacun": "Lahmacun",
    "levrek": "Levrek",
    "lokma": "Lokma",
    "mango": "Mango",
    "manti": "Mantı",
    "menemen": "Menemen",
    "mercimek-corbasi": "Mercimek çorbası",
    "mercimek-koftesi": "Mercimek köftesi",
    "midye-dolma": "Midye dolma",
    "midye-tava": "Midye tava",
    "mumbar-dolmasi": "Mumbar dolması",
    "muz": "Muz",
    "nar": "Nar",
    "omlet": "Omlet",
    "patates-kizartmasi": "Patates kızartması",
    "patates-puresi": "Patates püresi",
    "patates-salatasi": "Patates salatası",
    "patlican-kebabi": "Patlıcan kebabı",
    "peynirli-borek": "Peynirli börek",
    "pilav": "Pilav",
    "pirasa": "Zeytinyağlı pırasa",
    "portakal": "Portakal",
    "sahlep": "Sahlep",
    "salatalik": "Salatalık",
    "salcali-makarna": "Salçalı makarna",
    "sandvic": "Sandviç",
    "seftali": "Şeftali",
    "sehriye-corbasi": "Şehriye çorbası",
    "siyah-zeytin": "Siyah zeytin",
    "su-boregi": "Su böreği",
    "sucuklu-yumurta": "Sucuklu yumurta",
    "sulu-bamya-yemegi": "Bamya yemeği",
    "sulu-barbunya-yemegi": "Barbunya yemeği",
    "sulu-bezelye-yemegi": "Bezelye yemeği",
    "sulu-kuru-fasulye-yemegi": "Kuru fasulye",
    "sulu-mercimek-yemegi": "Yeşil mercimek yemeği",
    "sulu-nohut-yemegi": "Nohut yemeği",
    "sulu-patates-yemegi": "Patates yemeği",
    "sutlac": "Sütlaç",
    "tantuni": "Tantuni",
    "tarhana-corbasi": "Tarhana çorbası",
    "tas-kebabi": "Tas kebabı",
    "tavuk-sote": "Tavuk sote",
    "tulumba-tatlisi": "Tulumba tatlısı",
    "turk-kahvesi": "Türk kahvesi",
    "tursu": "Turşu",
    "uzum": "Üzüm",
    "yaprak-sarma": "Yaprak sarma",
    "yayla-corbasi": "Yayla çorbası",
    "yesil-zeytin": "Yeşil zeytin",
    "yogurt": "Yoğurt",
    "yogurtlu-makarna": "Yoğurtlu makarna",
    "zeytinyagli-fasulye": "Zeytinyağlı taze fasulye",
}


def ad(sinif):
    return AD.get(sinif, sinif) if sinif else "?"


def gercek_sinif(dosya, siniflar):
    """Dosya adının başındaki sınıf adını bulur (en uzun eşleşme: 'mercimek-corbasi' > 'mercimek-koftesi' karışmasın)."""
    isim = os.path.splitext(dosya)[0].lower()
    adaylar = [s for s in siniflar if isim == s or isim.startswith(s + "_") or isim.startswith(s + " ")
               or (isim.startswith(s) and isim[len(s):].isdigit())]
    return max(adaylar, key=len) if adaylar else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--klasor", default=KLASOR)
    ap.add_argument("--en-fazla", type=int, default=12, help="şekilde gösterilecek en fazla fotoğraf sayısı")
    a = ap.parse_args()
    if not os.path.isdir(a.klasor):
        raise SystemExit(f"Klasör bulunamadı: {a.klasor}")
    os.makedirs(CIKTI, exist_ok=True)

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(MODEL_YOLU, map_location="cpu")
    siniflar = ck["siniflar"]
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(siniflar))
    model.load_state_dict(ck["model"])
    model.eval().to(cihaz)
    donustur = models.EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()

    dosyalar = sorted(f for f in os.listdir(a.klasor) if f.lower().endswith(UZANTI))
    if not dosyalar:
        raise SystemExit("Klasörde fotoğraf yok.")

    sonuclar = []
    for f in dosyalar:
        try:
            resim = ImageOps.exif_transpose(Image.open(os.path.join(a.klasor, f))).convert("RGB")
        except Exception as hata:
            print(f"  {f}: açılamadı ({hata}), atlandı"); continue
        with torch.no_grad():
            p = torch.softmax(model(donustur(resim).unsqueeze(0).to(cihaz)), dim=1)[0].cpu()
        deger, sira = p.topk(3)
        ilk3 = [(siniflar[i], float(v)) for v, i in zip(deger, sira)]
        g = gercek_sinif(f, siniflar)
        sonuclar.append((f, g, ilk3, resim))

    # ---- Ekrana ve CSV'ye yaz ----
    bilinen = [s for s in sonuclar if s[1]]
    top1 = sum(s[2][0][0] == s[1] for s in bilinen)
    top3 = sum(s[1] in [x for x, _ in s[2]] for s in bilinen)
    with open(os.path.join(CIKTI, "internet_sonuclar.csv"), "w", newline="", encoding="utf-8-sig") as fp:
        y = csv.writer(fp, delimiter=";")
        y.writerow(["dosya", "gercek", "tahmin1", "olasilik1", "tahmin2", "olasilik2", "tahmin3", "olasilik3", "dogru_mu"])
        for f, g, ilk3, _ in sonuclar:
            dogru = "" if not g else ("evet" if ilk3[0][0] == g else "hayır")
            y.writerow([f, ad(g)] + [v for s, p in ilk3 for v in (ad(s), f"{100*p:.1f}")] + [dogru])
            print(f"{f:28s} gerçek: {ad(g):18s} -> " + ", ".join(f"{ad(s)} %{100*p:.1f}" for s, p in ilk3)
                  + ("" if not g else ("   DOĞRU" if ilk3[0][0] == g else "   YANLIŞ")))
    if bilinen:
        print(f"\nToplam {len(bilinen)} fotoğraf: top-1 {top1}/{len(bilinen)} (%{100*top1/len(bilinen):.1f}), "
              f"top-3 {top3}/{len(bilinen)} (%{100*top3/len(bilinen):.1f})")

    # ---- Şekil ----
    goster = sonuclar[:a.en_fazla]
    sutun = 3
    satir = math.ceil(len(goster) / sutun)
    fig, eksenler = plt.subplots(satir, sutun, figsize=(12, 4.6 * satir), squeeze=False)
    for eks in eksenler.flat:
        eks.axis("off")
    for eks, (f, g, ilk3, resim) in zip(eksenler.flat, goster):
        kucuk = resim.copy(); kucuk.thumbnail((500, 500))
        eks.imshow(kucuk)
        eks.set_title(f"Gerçek: {ad(g)}", fontsize=12, fontweight="bold")
        yazi = "\n".join(f"{i + 1}. {ad(s)}  %{100 * p:.1f}" for i, (s, p) in enumerate(ilk3))
        if ilk3[0][1] < ESIK:
            yazi += "\n(uygulamada: Emin olamadım)"
        renk = "black" if not g else ("#1F6B2E" if ilk3[0][0] == g else "#B22222")
        eks.text(0.5, -0.03, yazi, transform=eks.transAxes, ha="center", va="top", fontsize=11, color=renk)
    plt.tight_layout(h_pad=4)
    yol = os.path.join(CIKTI, "internet_tahminler.png")
    plt.savefig(yol, dpi=200, bbox_inches="tight")
    plt.close()
    print("\nKaydedildi:", yol)
    print("Kaydedildi:", os.path.join(CIKTI, "internet_sonuclar.csv"))


if __name__ == "__main__":
    main()
