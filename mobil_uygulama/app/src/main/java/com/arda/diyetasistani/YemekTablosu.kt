package com.arda.diyetasistani

// 102 yemeğin besin değerleri: app/src/main/assets/yemekler.csv dosyasından okunur

import android.content.Context
import java.util.Calendar
import java.util.Locale
import kotlin.random.Random

data class Yemek(
    val sinif: String,          // modelin sınıf adı (ör. "mercimek-corbasi")
    val ad: String,             // ekranda görünen ad (ör. "Mercimek çorbası")
    val porsiyonAdi: String,    // "1 kase", "2 adet" ...
    val porsiyonGram: Double,
    val kcal100: Double,        // 100 g başına değerler
    val protein100: Double,
    val karb100: Double,
    val yag100: Double,
    val kaynak: String
) {
    // carpan: 0.5 = yarım porsiyon, 1.0 = 1 porsiyon, 2.0 = 2 porsiyon
    private fun hesap(deger100: Double, carpan: Double) = deger100 * porsiyonGram / 100.0 * carpan
    fun kcal(carpan: Double = 1.0) = hesap(kcal100, carpan)
    fun protein(carpan: Double = 1.0) = hesap(protein100, carpan)
    fun karb(carpan: Double = 1.0) = hesap(karb100, carpan)
    fun yag(carpan: Double = 1.0) = hesap(yag100, carpan)

    // "1 porsiyon = 1 kase (250 g)"
    // Porsiyon adı zaten "1 porsiyon" ile başlıyorsa: "1 porsiyon = 255 g", "1 porsiyon (et) = 150 g"
    fun porsiyonAciklama(): String {
        val gram = "${porsiyonGram.toInt()} g"
        return if (porsiyonAdi.startsWith("1 porsiyon")) "$porsiyonAdi = $gram"
        else "1 porsiyon = $porsiyonAdi ($gram)"
    }
}

object YemekTablosu {
    private var onbellek: List<Yemek>? = null

    fun yukle(context: Context): List<Yemek> {
        onbellek?.let { return it }
        // Dosya bulunamazsa uygulama kapanmasın: boş liste döner
        val liste = try { context.assets.open("yemekler.csv").bufferedReader(Charsets.UTF_8).useLines { satirlar ->
            satirlar.drop(1)                         // başlık satırı
                .filter { it.isNotBlank() }
                .map { satir ->
                    val p = satir.trim().split(";")
                    Yemek(
                        sinif = p[0], ad = p[1], porsiyonAdi = p[2],
                        porsiyonGram = p[3].toDouble(),
                        kcal100 = p[4].toDouble(), protein100 = p[5].toDouble(),
                        karb100 = p[6].toDouble(), yag100 = p[7].toDouble(),
                        kaynak = p.getOrElse(8) { "" }
                    )
                }
                .toList()
        } } catch (e: Exception) {
            emptyList()
        }
        if (liste.isNotEmpty()) onbellek = liste
        return liste
    }

    // Model "mercimek-corbasi" dediğinde tablodaki satırı bulur
    fun bul(tablo: List<Yemek>, sinif: String): Yemek? = tablo.firstOrNull { it.sinif == sinif }
}

// Arama için: "Köfte" -> "kofte" (Türkçe harfler sadeleşir, büyük/küçük fark etmez)
fun String.sade(): String = lowercase(Locale.forLanguageTag("tr-TR"))
    .replace('ç', 'c').replace('ğ', 'g').replace('ı', 'i')
    .replace('ö', 'o').replace('ş', 's').replace('ü', 'u')

fun yemekAra(tablo: List<Yemek>, arama: String): List<Yemek> {
    val a = arama.trim().sade()
    if (a.isEmpty()) return emptyList()
    // Önce adı aramayla başlayanlar, sonra içinde geçenler
    val baslayan = tablo.filter { it.ad.sade().startsWith(a) }
    val iceren = tablo.filter { it.ad.sade().contains(a) && it !in baslayan }
    return (baslayan + iceren).take(6)
}

// ---------- Öneri ----------
// Öneride çıkmayacaklar: tatlılar, içecekler ve tek başına öğün olmayan yan ürünler
val ONERI_DISI = setOf(
    "baklava", "dondurma", "kazandibi", "kemal-pasa-tatlisi", "lokma", "sutlac", "tulumba-tatlisi",
    "sahlep", "cay", "turk-kahvesi", "ayran", "ekmek", "tursu", "siyah-zeytin", "yesil-zeytin"
)

// Kahvaltı ve ara öğünde önerilecekler; öğle/akşamda bunlar önerilmez
val KAHVALTILIK = setOf(
    "menemen", "omlet", "haslanmis-yumurta", "sucuklu-yumurta", "peynirli-borek", "su-boregi", "kiymali-borek", "sandvic"
)
val ARA_OGUNLUK = setOf(
    "elma", "armut", "muz", "portakal", "kivi", "cilek", "kiraz", "uzum", "seftali", "kayisi", "erik",
    "incir", "nar", "karpuz", "kavun", "mango", "yogurt", "cacik", "haslanmis-yumurta"
)

data class Oneri(val ogun: String, val hakki: Int, val yemekler: List<Yemek>)

// Saate göre sıradaki öğün ve kalan ana öğün sayısı
fun siradakiOgun(saat: Int): Pair<String, Int> = when {
    saat < 11 -> "Kahvaltı" to 3
    saat < 16 -> "Öğle" to 2
    saat < 21 -> "Akşam" to 1
    else -> "Ara öğün" to 1
}

// 1) Kalan hak, kalan öğün sayısına bölünür (bir öğün en fazla hedefin %40'ı, ara öğün en fazla 300 kcal)
// 2) Öğüne uygun ve hakka sığan yemeklerden proteini yüksek olanlar seçilir
// 3) Aynı gün içinde öneriler sabit kalır
fun oneriBul(tablo: List<Yemek>, kalan: Int, hedef: Int, tarih: String,
             saat: Int = Calendar.getInstance().get(Calendar.HOUR_OF_DAY)): Oneri? {
    if (kalan < 60) return null
    val (ogun, kalanOgun) = siradakiOgun(saat)
    val ust = if (ogun == "Ara öğün") 300 else (hedef * 0.4).toInt()
    val ham = minOf(kalan / kalanOgun, ust, kalan)
    val hakki = if (ham >= 100) ham / 50 * 50 else ham   // ekranda yuvarlak görünsün (ör. 1000)

    // Öğüne uygun yemekler
    val ogunun = when (ogun) {
        "Kahvaltı" -> tablo.filter { it.sinif in KAHVALTILIK }
        "Ara öğün" -> tablo.filter { it.sinif in ARA_OGUNLUK }
        else -> tablo.filter { it.sinif !in ONERI_DISI && it.sinif !in KAHVALTILIK && it.sinif !in ARA_OGUNLUK }
    }
    val sigan = ogunun.filter { it.kcal() >= 40 && it.kcal() <= hakki }
    if (sigan.isEmpty()) return Oneri(ogun, hakki, emptyList())

    // Ara öğünde küçük şeyler önerilir; ana öğünde çok küçük porsiyonlar elenir
    if (ogun == "Ara öğün") return Oneri(ogun, hakki, sigan.shuffled(Random(tarih.hashCode())).take(3))
    val aday = sigan.filter { it.kcal() >= hakki * 0.25 }.ifEmpty { sigan }

    // Protein oranı: proteinden gelen kalori / toplam kalori
    val secilen = aday.sortedByDescending { it.protein100 * 4 / it.kcal100 }
        .take(8)
        .shuffled(Random(tarih.hashCode()))
        .take(3)
    return Oneri(ogun, hakki, secilen)
}
