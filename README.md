# Akıllı Diyet Asistanı

Fotoğraftan Türk yemeklerini tanıyan ve yemeğin kalori, protein, karbonhidrat ve yağ değerlerini gösteren Android diyet uygulaması.

Bilecik Şeyh Edebali Üniversitesi, Bilgisayar Mühendisliği Bölümü, Bitirme Çalışması (2026–2027)
**Öğrenci:** Arda Çanta · **Danışman:** Dr. Öğr. Üyesi Salim CEYHAN

## Özet

- **Veri kümesi:** [Kaggle – Turkish Food](https://www.kaggle.com/datasets/dietapp/turkish-food), 102 sınıf. Birebir aynı fotoğraflar temizlendikten sonra 44.005 fotoğraf; %80 eğitim, %10 doğrulama, %10 test.
- **Karşılaştırılan yaklaşımlar:** transfer öğrenme (EfficientNet-B0, MobileNetV3-Small), YOLO26n-cls ve sıfırdan tasarlanan iki CNN.
- **Seçilen model:** EfficientNet-B0 (son 5 blok eğitildi, AdamW) — test kümesinde **%87,4 top-1**, **%97,5 top-5** doğruluk.
- **Uygulama:** Kotlin + Jetpack Compose. Model ONNX biçiminde telefonda çalışır, internet gerekmez.

| Model | Test top-1 |
|---|---|
| EfficientNet-B0 (5 blok, AdamW) | %87,4 |
| MobileNetV3-Small (5 blok) | %83,2 |
| YOLO26n-cls | %82,5 |
| Kendi CNN (derin) | %80,7 |
| Kendi CNN (geniş) | %72,7 |

## Uygulamanın özellikleri

- Kayıt ve giriş (şifreler PBKDF2 ile tuzlanarak saklanır)
- Günlük kalori hedefi: Mifflin-St Jeor denklemi
- Fotoğraf çek / galeriden seç → modelin ilk 3 tahmini
- Porsiyon ve öğün seçimi, kalori ve makro hesabı
- Elle yemek ekleme, son 7 günün grafiği, profil güncelleme, öğün önerisi
- 102 yemeklik besin değeri tablosu (TÜRKOMP, USDA ve diğer kaynaklar)

## Klasörler

```
mobil_uygulama/                 Android Studio projesi (model ve besin tablosu app/src/main/assets içinde)
egitim/
  01_veri_hazirlama/            Dosya adlarını düzenleme, normalize etme, 80/10/10 bölme
  02_ilk_egitim_donuk/          İlk eğitimler (yalnız son katman), kopya fotoğraf kontrolü ve temizliği
  03_ince_ayar_1blok/           Son 1 blok açık ince ayar
  04_batch_denemesi/            Batch size denemesi
  05_kendi_cnn/                 Sıfırdan tasarlanan CNN'ler (derin ve geniş)
  06_ara_katman_adamw/          3 ve 5 blok açık, AdamW denemeleri (seçilen model)
  07_yolo/                      YOLO26n-cls eğitimi
  08_kendi_cnn_batch/           Kendi CNN için batch size denemesi
  09_test/                      Seçilen modellerin test kümesinde ölçülmesi
  10_grafikler/                 Rapordaki grafikler
  11_uygulamaya_aktarma/        ONNX'e aktarma, örnek tahmin görselleri, internet fotoğrafı testi
```

Her klasördeki `egitN.py` dosyası o aşamanın eğitim kodu, `ortakN.py` ise ortak fonksiyonlarıdır (model kurma, ön işleme, veri yükleyiciler).

## Çalıştırma

**Android:** `mobil_uygulama` klasörünü Android Studio ile açın ve ▶ Run'a basın.

**Python:** PyTorch, torchvision, ultralytics, matplotlib ve onnx gerekir. Veri kümesi boyutu nedeniyle depoya eklenmemiştir; Kaggle'dan indirilmelidir.

## Sınırlılıklar

Model yalnızca 102 yemeği tanır; listede olmayan bir yemeği en çok benzediği yemeğe atar. Fotoğrafta tek yemek olduğu varsayılır ve porsiyon fotoğraftan tahmin edilmez.
