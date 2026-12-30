r"""
tahmin_gorsel15.py  -  Rapor için "örnek tahmin" ve "yanlış tahmin" şekilleri üretir.

Ne üretir (Masaüstü\rapor_tahmin\):
  tek_tahmin_manti.png  -> solda fotoğraf, sağda modelin ilk 5 tahmini (çubuk grafik)
  ornek_tahminler.png   -> 6 farklı yemek, her birinin altında ilk 3 tahmin
  yanlis_tahminler.png  -> modelin en çok karıştırdığı 6 yemek çiftinden birer örnek
  en_cok_karisanlar.csv -> tüm test kümesinde en çok karıştırılan 15 yemek çifti

Fotoğraflar TEST kümesinden alınır (model bunları eğitimde hiç görmedi).

Çalıştırma:
  python tahmin_gorsel15.py
  python tahmin_gorsel15.py --sinif iskender                 (tek tahmin başka yemekle)
  python tahmin_gorsel15.py --dosya C:\Users\ardac\Desktop\manti.jpg   (kendi fotoğrafınla)
  python tahmin_gorsel15.py --tohum 5                       (6'lı tablo ve yanlış örnekler için başka fotoğraflar)
  python tahmin_gorsel15.py --tek-dosya manti0078.jpg       (tek tahmin için test klasöründen belirli fotoğraf)
  python tahmin_gorsel15.py --tek-dosya manti0078.jpg --tohum 7   (ikisi birlikte)
  python tahmin_gorsel15.py --tek-dosya manti0078.jpg --sadece-dogru   (6'lı tabloda yalnızca doğru tanınan örnekler)
"""
import argparse, csv, os, random
from collections import Counter
import torch
import torch.nn as nn
from PIL import Image, ImageOps
from torchvision import datasets, models
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MASA = r"C:\Users\ardac\Desktop"
MODEL_YOLU = os.path.join(MASA, r"sonuclar_ara_katman\adamw_5blok\efficientnet_b0\en_iyi.pt")
TEST = os.path.join(MASA, "TVT_temiz", "Test")
CIKTI = os.path.join(MASA, "rapor_tahmin")
GRID_SINIFLAR = ["manti", "iskender", "mercimek-corbasi", "lahmacun", "baklava", "menemen"]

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
    return AD.get(sinif, sinif)


def model_yukle():
    ck = torch.load(MODEL_YOLU, map_location="cpu")
    siniflar = ck["siniflar"]
    model = models.efficientnet_b0(weights=None)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(siniflar))
    model.load_state_dict(ck["model"])
    model.eval()
    return model, siniflar


CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


def tahmin(model, siniflar, donustur, resim, k):
    with torch.no_grad():
        p = torch.softmax(model(donustur(resim).unsqueeze(0).to(CIHAZ)), dim=1)[0].cpu()
    deger, sira = p.topk(k)
    return [(siniflar[i], float(v)) for v, i in zip(deger, sira)]


def rastgele_foto(sinif, rnd):
    klasor = os.path.join(TEST, sinif)
    dosyalar = sorted(f for f in os.listdir(klasor) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp")))
    return os.path.join(klasor, rnd.choice(dosyalar))


def ac(yol):
    return ImageOps.exif_transpose(Image.open(yol)).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sinif", default="manti")
    ap.add_argument("--dosya", default=None)
    ap.add_argument("--tohum", type=int, default=1)
    ap.add_argument("--sadece-dogru", action="store_true", help="6'lı tabloda her yemekten modelin doğru tanıdığı bir fotoğraf seçilir")
    ap.add_argument("--tek-dosya", default=None, help="tek tahmin için Test/<sınıf>/ içindeki dosya adı (ör. manti0078.jpg)")
    a = ap.parse_args()
    os.makedirs(CIKTI, exist_ok=True)
    rnd = random.Random(a.tohum)
    model, siniflar = model_yukle()
    model.to(CIHAZ)
    donustur = models.EfficientNet_B0_Weights.IMAGENET1K_V1.transforms()

    # ---------- 1) Tek fotoğraf + ilk 5 tahmin ----------
    if a.dosya:
        yol, gercek = a.dosya, None
    elif a.tek_dosya:
        yol, gercek = os.path.join(TEST, a.sinif, a.tek_dosya), a.sinif
        if not os.path.exists(yol):
            raise SystemExit(f"Dosya bulunamadı: {yol}")
    else:
        # tek tahmin kendi rastgele seçimini yapar (6'lı tabloyu etkilemez)
        yol, gercek = rastgele_foto(a.sinif, random.Random(a.tohum + 1000)), a.sinif
    resim = ac(yol)
    ilk5 = tahmin(model, siniflar, donustur, resim, 5)

    fig, (e1, e2) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1, 1.25]})
    goster = resim.copy(); goster.thumbnail((600, 600))
    e1.imshow(goster); e1.axis("off")
    e1.set_title("Girdi fotoğrafı" + (f" (gerçek: {ad(gercek)})" if gercek else ""), fontsize=11)
    isimler = [ad(s) for s, _ in ilk5][::-1]
    yuzdeler = [100 * p for _, p in ilk5][::-1]
    renkler = ["#9DB8D9"] * 4 + ["#2E5E9E"]
    if gercek and ilk5[0][0] != gercek:
        renkler[-1] = "#C0504D"
    cubuk = e2.barh(isimler, yuzdeler, color=renkler)
    for c, y in zip(cubuk, yuzdeler):
        e2.text(c.get_width() + 1, c.get_y() + c.get_height() / 2, f"%{y:.1f}", va="center", fontsize=10)
    e2.set_xlim(0, 110); e2.set_xlabel("Olasılık (%)")
    e2.set_title("Modelin ilk 5 tahmini (EfficientNet-B0)", fontsize=11)
    for k in ("top", "right"):
        e2.spines[k].set_visible(False)
    plt.tight_layout()
    ad_dosya = f"tek_tahmin_{a.sinif if not a.dosya else 'kendi_foto'}.png"
    plt.savefig(os.path.join(CIKTI, ad_dosya), dpi=200, bbox_inches="tight")
    plt.close()
    print("Tek tahmin:", os.path.basename(yol), "->", ", ".join(f"{ad(s)} %{100*p:.1f}" for s, p in ilk5))
    print("Kaydedildi:", os.path.join(CIKTI, ad_dosya))

    # ---------- 2) 6 yemeklik örnek tablo ----------
    fig, eksenler = plt.subplots(2, 3, figsize=(12, 9.2))
    for eks, sinif in zip(eksenler.flat, GRID_SINIFLAR):
        yol = rastgele_foto(sinif, rnd)
        resim = ac(yol)
        ilk3 = tahmin(model, siniflar, donustur, resim, 3)
        if a.sadece_dogru:
            # Doğru tanınan bir fotoğraf bulunana kadar (en fazla 40 deneme) başka fotoğraf seçilir
            deneme = 0
            while ilk3[0][0] != sinif and deneme < 40:
                yol = rastgele_foto(sinif, rnd)
                resim = ac(yol)
                ilk3 = tahmin(model, siniflar, donustur, resim, 3)
                deneme += 1
        kucuk = resim.copy(); kucuk.thumbnail((500, 500))
        eks.imshow(kucuk); eks.axis("off")
        eks.set_title(f"Gerçek: {ad(sinif)}", fontsize=12, fontweight="bold")
        dogru = ilk3[0][0] == sinif
        yazi = "\n".join(f"{i + 1}. {ad(s)}  %{100 * p:.1f}" for i, (s, p) in enumerate(ilk3))
        eks.text(0.5, -0.03, yazi, transform=eks.transAxes, ha="center", va="top", fontsize=11,
                 color="#1F6B2E" if dogru else "#B22222")
        print(f"{ad(sinif):20s} -> " + ", ".join(f"{ad(s)} %{100*p:.1f}" for s, p in ilk3))
    plt.tight_layout(h_pad=4)
    plt.savefig(os.path.join(CIKTI, "ornek_tahminler.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("Kaydedildi:", os.path.join(CIKTI, "ornek_tahminler.png"))

    # ---------- 3) Yanlış tahminler: tüm test kümesi taranır ----------
    print(f"\nTüm test kümesi taranıyor ({CIHAZ})...")
    ds = datasets.ImageFolder(TEST, transform=donustur)
    assert ds.classes == siniflar, "Test klasörünün sınıf listesi modelinkiyle aynı değil!"
    yukleyici = torch.utils.data.DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)
    tahminler, olasiliklar = [], []
    with torch.no_grad():
        for x, _ in yukleyici:
            p = torch.softmax(model(x.to(CIHAZ)), dim=1).cpu()
            o, t = p.max(dim=1)
            tahminler += t.tolist(); olasiliklar += o.tolist()
    gercekler = [y for _, y in ds.samples]
    dogru = sum(int(t == g) for t, g in zip(tahminler, gercekler))
    print(f"Test top-1: {dogru}/{len(ds)} = %{100 * dogru / len(ds):.2f}  (yanlış: {len(ds) - dogru})")

    ciftler = Counter((siniflar[g], siniflar[t]) for t, g in zip(tahminler, gercekler) if t != g)
    with open(os.path.join(CIKTI, "en_cok_karisanlar.csv"), "w", newline="", encoding="utf-8-sig") as fp:
        y = csv.writer(fp, delimiter=";")
        y.writerow(["gercek_yemek", "modelin_tahmini", "kac_kez", "gercek_sinifin_test_sayisi"])
        sinif_sayisi = Counter(gercekler)
        print("\nEn çok karıştırılan 15 çift (gerçek -> tahmin):")
        for (g, t), n in ciftler.most_common(15):
            toplam = sinif_sayisi[siniflar.index(g)]
            y.writerow([ad(g), ad(t), n, toplam])
            print(f"  {ad(g):25s} -> {ad(t):25s} {n} kez (bu sınıfın {toplam} test fotoğrafından)")

    # En sık 6 karışmadan birer örnek fotoğraf
    fig, eksenler = plt.subplots(2, 3, figsize=(12, 9.2))
    for eks, ((g, t), n) in zip(eksenler.flat, ciftler.most_common(6)):
        gi, ti = siniflar.index(g), siniflar.index(t)
        adaylar = [i for i, (tt, gg) in enumerate(zip(tahminler, gercekler)) if gg == gi and tt == ti]
        i = rnd.choice(adaylar)
        resim = ac(ds.samples[i][0])
        kucuk = resim.copy(); kucuk.thumbnail((500, 500))
        eks.imshow(kucuk); eks.axis("off")
        eks.set_title(f"Gerçek: {ad(g)}", fontsize=12, fontweight="bold")
        eks.text(0.5, -0.03, f"Tahmin: {ad(t)}  %{100 * olasiliklar[i]:.1f}\n(bu karışma testte {n} kez)",
                 transform=eks.transAxes, ha="center", va="top", fontsize=11, color="#B22222")
    plt.tight_layout(h_pad=4)
    plt.savefig(os.path.join(CIKTI, "yanlis_tahminler.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print("\nKaydedildi:", os.path.join(CIKTI, "yanlis_tahminler.png"))
    print("Kaydedildi:", os.path.join(CIKTI, "en_cok_karisanlar.csv"))


if __name__ == "__main__":
    main()
