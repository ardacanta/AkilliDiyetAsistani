package com.arda.diyetasistani

// Giriş yaptıktan sonraki bölüm: Ana sayfa, Geçmiş, Profil (alt menü ile)

import android.widget.Toast
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.PathEffect
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.coerceAtLeast
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.arda.diyetasistani.ui.theme.AkilliDiyetAsistaniTheme
import java.text.SimpleDateFormat
import java.util.Calendar
import java.util.Date
import java.util.Locale
import kotlin.math.roundToInt

enum class Sekme { ANA_SAYFA, GECMIS, PROFIL }

val OGUN_ADLARI = listOf("Kahvaltı", "Öğle", "Akşam", "Ara öğün")
val Turuncu = Color(0xFFE08A00)
val TR = Locale.forLanguageTag("tr-TR")

// Veritabanında saklanan tarih: "2026-12-06"
fun bugununTarihi(): String = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())

// Ekranda görünen tarih: "6 Aralık Pazar"
fun bugununYazisi(): String = SimpleDateFormat("d MMMM EEEE", TR).format(Date())

// Saate göre varsayılan öğün
fun saateGoreOgun(): String {
    val saat = Calendar.getInstance().get(Calendar.HOUR_OF_DAY)
    return when {
        saat < 11 -> "Kahvaltı"
        saat < 16 -> "Öğle"
        saat < 21 -> "Akşam"
        else -> "Ara öğün"
    }
}

// "12.5" veya "12,5" yazılabilsin
fun sayiTemizle(yazi: String): String =
    yazi.replace(',', '.').filter { it.isDigit() || it == '.' }.take(6)

// ================= SEKMELİ ANA BÖLÜM =================
@Composable
fun AnaBolum(
    db: Veritabani,
    kullanici: Kullanici,
    onProfilGuncellendi: () -> Unit,
    onCikis: () -> Unit
) {
    val context = LocalContext.current
    var sekme by rememberSaveable { mutableStateOf(Sekme.ANA_SAYFA) }
    var elleEkleAcik by rememberSaveable { mutableStateOf(false) }
    var fotoAcik by rememberSaveable { mutableStateOf(false) }

    // "yenile" değişince bugünün yemekleri veritabanından tekrar okunur
    var yenile by remember { mutableIntStateOf(0) }
    val tarih = bugununTarihi()
    val kayitlar = remember(yenile, tarih) { db.gununOgunleri(kullanici.id, tarih) }
    val tablo = remember { YemekTablosu.yukle(context) }

    // Tablo yoksa kullanıcı uyarılır (yemekler.csv assets klasöründe olmalı)
    LaunchedEffect(Unit) {
        if (tablo.isEmpty()) {
            Toast.makeText(context, "Yemek tablosu bulunamadı (assets/yemekler.csv)", Toast.LENGTH_LONG).show()
        }
    }

    // Fotoğraf çek -> tanıma -> porsiyon akışı (tam ekran)
    if (fotoAcik) {
        FotografAkisi(
            tablo = tablo,
            gunlukHedef = kullanici.gunlukKalori,
            onKapat = { fotoAcik = false },
            onKendimYaz = { fotoAcik = false; elleEkleAcik = true },
            onKaydet = { ogun, yemek, carpan ->
                db.ogunEkle(
                    kullanici.id, tarih, ogun, yemek.ad, carpan,
                    yemek.kcal(carpan), yemek.protein(carpan), yemek.karb(carpan), yemek.yag(carpan)
                )
                fotoAcik = false
                yenile++
            }
        )
        return
    }

    Scaffold(
        containerColor = AcikYesil,
        bottomBar = { AltMenu(secili = sekme, onSec = { sekme = it }) }
    ) { icBosluk ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(icBosluk)
        ) {
            when (sekme) {
                Sekme.ANA_SAYFA -> AnaSayfaIcerik(
                    kullanici = kullanici,
                    kayitlar = kayitlar,
                    oneri = oneriBul(tablo, kullanici.gunlukKalori - kayitlar.sumOf { it.kcal }.roundToInt(), kullanici.gunlukKalori, tarih),
                    onFotografCek = { fotoAcik = true },
                    onElleEkle = { elleEkleAcik = true },
                    onSil = { id -> db.ogunSil(id); yenile++ }
                )
                Sekme.GECMIS -> GecmisIcerik(db = db, kullanici = kullanici, yenile = yenile)
                Sekme.PROFIL -> ProfilIcerik(
                    kullanici = kullanici,
                    onKaydet = { yas, cinsiyet, boy, kilo, hareket, hedef, kalori ->
                        db.kullaniciGuncelle(kullanici.id, yas, cinsiyet, boy, kilo, hareket, hedef, kalori)
                        onProfilGuncellendi()
                    },
                    onCikis = onCikis
                )
            }
        }
    }

    if (elleEkleAcik) {
        ElleEklePenceresi(
            tablo = tablo,
            onKapat = { elleEkleAcik = false },
            onKaydet = { ogun, ad, porsiyon, kcal, protein, karb, yag ->
                db.ogunEkle(kullanici.id, tarih, ogun, ad, porsiyon, kcal, protein, karb, yag)
                elleEkleAcik = false
                yenile++
            }
        )
    }
}

// ---------------- ALT MENÜ ----------------
@Composable
fun AltMenu(secili: Sekme, onSec: (Sekme) -> Unit) {
    val ogeler = listOf(
        Triple(Sekme.ANA_SAYFA, "🏠", "Ana sayfa"),
        Triple(Sekme.GECMIS, "📊", "Geçmiş"),
        Triple(Sekme.PROFIL, "👤", "Profil")
    )
    NavigationBar(containerColor = Color.White) {
        ogeler.forEach { (sekme, ikon, yazi) ->
            NavigationBarItem(
                selected = secili == sekme,
                onClick = { onSec(sekme) },
                icon = { Text(ikon, fontSize = 20.sp) },
                label = { Text(yazi) },
                colors = NavigationBarItemDefaults.colors(
                    selectedTextColor = KoyuYesil,
                    unselectedTextColor = Yesil,
                    indicatorColor = OrtaYesil
                )
            )
        }
    }
}

// ================= ANA SAYFA =================
@Composable
fun AnaSayfaIcerik(
    kullanici: Kullanici,
    kayitlar: List<OgunKaydi>,
    oneri: Oneri?,
    onFotografCek: () -> Unit,
    onElleEkle: () -> Unit,
    onSil: (Long) -> Unit
) {
    val hedef = kullanici.gunlukKalori
    val alinan = kayitlar.sumOf { it.kcal }.roundToInt()
    val kalan = hedef - alinan
    val oran = if (hedef > 0) alinan.toFloat() / hedef else 0f

    // Halka rengi: normal yeşil, %90'dan sonra turuncu, aşınca kırmızı
    val halkaRengi = when {
        oran > 1f -> HataKirmizi
        oran >= 0.9f -> Turuncu
        else -> Yesil
    }

    // Makro hedefleri: kalorinin %50'si karbonhidrat, %20'si protein, %30'u yağ
    // (1 g karbonhidrat = 4 kcal, 1 g protein = 4 kcal, 1 g yağ = 9 kcal)
    val hedefKarb = hedef * 0.50 / 4
    val hedefProtein = hedef * 0.20 / 4
    val hedefYag = hedef * 0.30 / 9

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        // --- Başlık ---
        Row(verticalAlignment = Alignment.CenterVertically) {
            Column(Modifier.weight(1f)) {
                Text(
                    "Merhaba ${kullanici.ad.ilkHarfBuyuk()}",
                    fontSize = 24.sp,
                    fontWeight = FontWeight.Bold,
                    color = KoyuYesil
                )
                Text(bugununYazisi(), fontSize = 14.sp, color = Yesil)
            }
            Box(
                modifier = Modifier
                    .size(44.dp)
                    .background(OrtaYesil, CircleShape),
                contentAlignment = Alignment.Center
            ) {
                Text(
                    kullanici.ad.take(1).uppercase(TR),
                    fontSize = 18.sp,
                    fontWeight = FontWeight.Bold,
                    color = KoyuYesil
                )
            }
        }

        // --- Kalori kartı ---
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(Color.White, RoundedCornerShape(16.dp))
                .padding(16.dp)
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                KaloriHalkasi(oran = oran, renk = halkaRengi, kalan = kalan)
                Spacer(Modifier.width(16.dp))
                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    MakroCubugu("Karbonhidrat", kayitlar.sumOf { it.karbonhidrat }, hedefKarb)
                    MakroCubugu("Protein", kayitlar.sumOf { it.protein }, hedefProtein)
                    MakroCubugu("Yağ", kayitlar.sumOf { it.yag }, hedefYag)
                }
            }
            Spacer(Modifier.height(10.dp))
            Text(
                "Alınan $alinan / Hedef $hedef kcal",
                fontSize = 13.sp,
                color = Yesil,
                textAlign = TextAlign.Center,
                modifier = Modifier.fillMaxWidth()
            )
        }

        // --- Butonlar ---
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Button(
                onClick = onFotografCek,
                modifier = Modifier
                    .weight(2f)
                    .height(52.dp),
                shape = RoundedCornerShape(14.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Yesil, contentColor = AcikYesil)
            ) {
                Text("📷  Fotoğraf çek", fontSize = 16.sp, fontWeight = FontWeight.Medium)
            }
            OutlinedButton(
                onClick = onElleEkle,
                modifier = Modifier
                    .weight(1.3f)
                    .height(52.dp),
                shape = RoundedCornerShape(14.dp),
                border = BorderStroke(1.5.dp, Yesil),
                colors = ButtonDefaults.outlinedButtonColors(contentColor = Yesil)
            ) {
                Text("✏️ Elle ekle", fontSize = 15.sp, fontWeight = FontWeight.Medium)
            }
        }

        // --- Öğünler ---
        Text("Bugünkü öğünler", fontSize = 17.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(Color.White, RoundedCornerShape(16.dp))
                .padding(horizontal = 14.dp, vertical = 4.dp)
        ) {
            OGUN_ADLARI.forEachIndexed { i, ogun ->
                OgunSatiri(
                    ogun = ogun,
                    yemekler = kayitlar.filter { it.ogun == ogun },
                    onSil = onSil
                )
                if (i < OGUN_ADLARI.lastIndex) HorizontalDivider(color = AcikYesil)
            }
        }

        // --- Öneri kartı ---
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(OrtaYesil, RoundedCornerShape(16.dp))
                .padding(14.dp)
        ) {
            Text("💡 Öneri", fontSize = 15.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
            Spacer(Modifier.height(4.dp))
            Text(
                when {
                    kalan <= 0 -> "Bugünkü kalori hedefine ulaştın."
                    oneri == null || oneri.yemekler.isEmpty() -> "$kalan kcal hakkın kaldı."
                    else -> "${oneri.ogun} için yaklaşık ${oneri.hakki} kcal'lik bir öğün uygun:"
                },
                fontSize = 14.sp,
                color = KoyuYesil
            )
            (oneri?.yemekler ?: emptyList()).forEach { y ->
                Text(
                    "• ${y.ad} · ${y.porsiyonAdi} · ${y.kcal().roundToInt()} kcal",
                    fontSize = 14.sp,
                    color = KoyuYesil
                )
            }
        }
    }
}

// Kalan kaloriyi gösteren halka
@Composable
fun KaloriHalkasi(oran: Float, renk: Color, kalan: Int) {
    Box(modifier = Modifier.size(124.dp), contentAlignment = Alignment.Center) {
        Canvas(modifier = Modifier.fillMaxSize()) {
            val kalinlik = 12.dp.toPx()
            val yarim = kalinlik / 2
            val cizimAlani = Size(size.width - kalinlik, size.height - kalinlik)
            // Arka (boş) halka
            drawArc(
                color = AcikYesil,
                startAngle = 0f,
                sweepAngle = 360f,
                useCenter = false,
                topLeft = Offset(yarim, yarim),
                size = cizimAlani,
                style = Stroke(width = kalinlik)
            )
            // Dolu kısım (tepeden başlar)
            drawArc(
                color = renk,
                startAngle = -90f,
                sweepAngle = 360f * oran.coerceIn(0f, 1f),
                useCenter = false,
                topLeft = Offset(yarim, yarim),
                size = cizimAlani,
                style = Stroke(width = kalinlik, cap = StrokeCap.Round)
            )
        }
        Column(horizontalAlignment = Alignment.CenterHorizontally) {
            Text(
                if (kalan >= 0) "$kalan" else "${-kalan}",
                fontSize = 24.sp,
                fontWeight = FontWeight.Bold,
                color = if (kalan >= 0) KoyuYesil else HataKirmizi
            )
            Text(
                if (kalan >= 0) "kcal kaldı" else "kcal aştın",
                fontSize = 12.sp,
                color = if (kalan >= 0) Yesil else HataKirmizi
            )
        }
    }
}

// Karbonhidrat / protein / yağ çubuğu
@Composable
fun MakroCubugu(ad: String, alinan: Double, hedef: Double) {
    val doluluk = if (hedef > 0) (alinan / hedef).toFloat().coerceIn(0f, 1f) else 0f
    Column {
        Row {
            Text(ad, fontSize = 12.sp, color = Yesil, modifier = Modifier.weight(1f))
            Text("${alinan.roundToInt()}/${hedef.roundToInt()} g", fontSize = 12.sp, color = Yesil)
        }
        Spacer(Modifier.height(4.dp))
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(6.dp)
                .clip(RoundedCornerShape(3.dp))
                .background(OrtaYesil)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth(doluluk)
                    .height(6.dp)
                    .clip(RoundedCornerShape(3.dp))
                    .background(Yesil)
            )
        }
    }
}

// Tek öğün satırı: dokununca içindeki yemekler açılır
@Composable
fun OgunSatiri(ogun: String, yemekler: List<OgunKaydi>, onSil: (Long) -> Unit) {
    var acik by rememberSaveable(ogun) { mutableStateOf(false) }
    val toplam = yemekler.sumOf { it.kcal }.roundToInt()

    Column {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier
                .fillMaxWidth()
                .clickable(enabled = yemekler.isNotEmpty()) { acik = !acik }
                .padding(vertical = 10.dp)
        ) {
            Column(Modifier.weight(1f)) {
                Text(ogun, fontSize = 15.sp, fontWeight = FontWeight.Medium, color = KoyuYesil)
                Text(
                    if (yemekler.isEmpty()) "henüz eklenmedi"
                    else yemekler.joinToString(", ") { it.yemekAdi },
                    fontSize = 13.sp,
                    color = Yesil,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            Text(
                if (yemekler.isEmpty()) "—" else "$toplam kcal",
                fontSize = 14.sp,
                fontWeight = FontWeight.Medium,
                color = KoyuYesil
            )
        }

        if (acik) {
            yemekler.forEach { y ->
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(start = 12.dp)
                ) {
                    val porsiyonYazi = if (y.porsiyon != 1.0) " ×${porsiyonMetni(y.porsiyon)}" else ""
                    Text("• ${y.yemekAdi}$porsiyonYazi", fontSize = 14.sp, color = KoyuYesil, modifier = Modifier.weight(1f))
                    Text("${y.kcal.roundToInt()} kcal", fontSize = 13.sp, color = Yesil)
                    TextButton(onClick = { onSil(y.id) }) {
                        Text("Sil", color = HataKirmizi, fontSize = 13.sp)
                    }
                }
            }
        }
    }
}

// ---------------- ELLE EKLE PENCERESİ ----------------
// 1) Tablodan ara ve seç -> porsiyon seç -> değerler otomatik
// 2) Listede yoksa: şimdilik değerleri kullanıcı yazar (sonra internetten bulunacak)

val PORSIYONLAR = listOf("½", "1", "1½", "2")
fun porsiyonCarpani(yazi: String) = when (yazi) {
    "½" -> 0.5
    "1½" -> 1.5
    "2" -> 2.0
    else -> 1.0
}
fun porsiyonMetni(carpan: Double) = when (carpan) {
    0.5 -> "½"
    1.5 -> "1½"
    2.0 -> "2"
    else -> "1"
}

@Composable
fun ElleEklePenceresi(
    tablo: List<Yemek>,
    onKapat: () -> Unit,
    onKaydet: (ogun: String, ad: String, porsiyon: Double, kcal: Double, protein: Double, karb: Double, yag: Double) -> Unit
) {
    var ogun by rememberSaveable { mutableStateOf(saateGoreOgun()) }
    var arama by rememberSaveable { mutableStateOf("") }
    var secilenSinif by rememberSaveable { mutableStateOf<String?>(null) }
    var porsiyon by rememberSaveable { mutableStateOf("1") }
    var elleMod by rememberSaveable { mutableStateOf(false) }
    var denendi by rememberSaveable { mutableStateOf(false) }

    // Elle yazma alanları
    var ad by rememberSaveable { mutableStateOf("") }
    var kcal by rememberSaveable { mutableStateOf("") }
    var protein by rememberSaveable { mutableStateOf("") }
    var karb by rememberSaveable { mutableStateOf("") }
    var yag by rememberSaveable { mutableStateOf("") }

    val secilen = secilenSinif?.let { YemekTablosu.bul(tablo, it) }
    val carpan = porsiyonCarpani(porsiyon)
    val sonuclar = yemekAra(tablo, arama)

    AlertDialog(
        onDismissRequest = onKapat,
        containerColor = AcikYesil,
        title = { Text("Yemek ekle", color = KoyuYesil, fontWeight = FontWeight.Bold) },
        text = {
            Column(
                modifier = Modifier.verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                SecimGrubu(
                    baslik = "Öğün",
                    secenekler = OGUN_ADLARI,
                    secili = ogun,
                    onSec = { ogun = it },
                    yaziBoyutu = 12
                )

                when {
                    // ---- 1) Tablodan seçilen yemek ----
                    secilen != null -> {
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(Color.White, RoundedCornerShape(12.dp))
                                .padding(12.dp)
                        ) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(
                                    secilen.ad,
                                    fontSize = 17.sp,
                                    fontWeight = FontWeight.Bold,
                                    color = KoyuYesil,
                                    modifier = Modifier.weight(1f)
                                )
                                TextButton(onClick = { secilenSinif = null }) {
                                    Text("Değiştir", color = Yesil)
                                }
                            }
                            Text(
                                secilen.porsiyonAciklama(),
                                fontSize = 12.sp,
                                color = Yesil
                            )
                        }
                        SecimGrubu(
                            baslik = "Kaç porsiyon?",
                            secenekler = PORSIYONLAR,
                            secili = porsiyon,
                            onSec = { porsiyon = it }
                        )
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(OrtaYesil, RoundedCornerShape(12.dp))
                                .padding(12.dp)
                        ) {
                            Text(
                                "${secilen.kcal(carpan).roundToInt()} kcal",
                                fontSize = 24.sp,
                                fontWeight = FontWeight.Bold,
                                color = KoyuYesil
                            )
                            Text(
                                "Protein ${secilen.protein(carpan).roundToInt()} g · " +
                                    "Karb. ${secilen.karb(carpan).roundToInt()} g · " +
                                    "Yağ ${secilen.yag(carpan).roundToInt()} g",
                                fontSize = 13.sp,
                                color = KoyuYesil
                            )
                        }
                    }

                    // ---- 2) Listede yok: değerleri kullanıcı yazar ----
                    elleMod -> {
                        FormAlani(
                            deger = ad, onDegis = { ad = it }, etiket = "Yemek adı",
                            hata = if (denendi && ad.isBlank()) "Yemek adını yaz" else null,
                            buyukHarf = true
                        )
                        FormAlani(
                            deger = kcal, onDegis = { kcal = sayiTemizle(it) }, etiket = "Kalori (kcal)",
                            hata = if (denendi && kcal.toDoubleOrNull() == null) "Kaloriyi yaz" else null,
                            klavye = KeyboardType.Decimal
                        )
                        Text("İsteğe bağlı (gram):", fontSize = 13.sp, color = Yesil)
                        Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            FormAlani(
                                deger = protein, onDegis = { protein = sayiTemizle(it) },
                                etiket = "Prot.", klavye = KeyboardType.Decimal,
                                modifier = Modifier.weight(1f)
                            )
                            FormAlani(
                                deger = karb, onDegis = { karb = sayiTemizle(it) },
                                etiket = "Karb.", klavye = KeyboardType.Decimal,
                                modifier = Modifier.weight(1f)
                            )
                            FormAlani(
                                deger = yag, onDegis = { yag = sayiTemizle(it) },
                                etiket = "Yağ", klavye = KeyboardType.Decimal, sonAlan = true,
                                modifier = Modifier.weight(1f)
                            )
                        }
                        TextButton(onClick = { elleMod = false }) {
                            Text("← Listeden ara", color = Yesil)
                        }
                    }

                    // ---- 3) Arama ----
                    else -> {
                        FormAlani(
                            deger = arama,
                            onDegis = { arama = it },
                            etiket = "Yemek ara (ör. menemen)",
                            hata = if (denendi) "Listeden bir yemek seç" else null,
                            sonAlan = true
                        )
                        Column(
                            modifier = Modifier
                                .fillMaxWidth()
                                .background(Color.White, RoundedCornerShape(12.dp))
                        ) {
                            sonuclar.forEachIndexed { i, y ->
                                Row(
                                    verticalAlignment = Alignment.CenterVertically,
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .clickable {
                                            secilenSinif = y.sinif
                                            porsiyon = "1"
                                            denendi = false
                                        }
                                        .padding(horizontal = 12.dp, vertical = 10.dp)
                                ) {
                                    Column(Modifier.weight(1f)) {
                                        Text(y.ad, fontSize = 15.sp, color = KoyuYesil)
                                        Text(y.porsiyonAdi, fontSize = 12.sp, color = Yesil)
                                    }
                                    Text("${y.kcal().roundToInt()} kcal", fontSize = 13.sp, color = Yesil)
                                }
                                if (i < sonuclar.lastIndex) HorizontalDivider(color = AcikYesil)
                            }
                        }
                        if (arama.isNotBlank() && sonuclar.isEmpty()) {
                            Text("\"$arama\" listede yok.", fontSize = 13.sp, color = Yesil)
                        }
                        if (arama.isNotBlank()) {
                            TextButton(onClick = {
                                elleMod = true
                                ad = arama.trim().ilkHarfBuyuk()
                                denendi = false
                            }) {
                                Text("Listede yok, değerleri kendim yazayım", color = Yesil)
                            }
                        }
                    }
                }
            }
        },
        confirmButton = {
            TextButton(onClick = {
                denendi = true
                when {
                    secilen != null -> onKaydet(
                        ogun, secilen.ad, carpan,
                        secilen.kcal(carpan), secilen.protein(carpan),
                        secilen.karb(carpan), secilen.yag(carpan)
                    )
                    elleMod && ad.isNotBlank() && kcal.toDoubleOrNull() != null -> onKaydet(
                        ogun, ad.trim(), 1.0,
                        kcal.toDouble(),
                        protein.toDoubleOrNull() ?: 0.0,
                        karb.toDoubleOrNull() ?: 0.0,
                        yag.toDoubleOrNull() ?: 0.0
                    )
                }
            }) {
                Text("Ekle", color = Yesil, fontWeight = FontWeight.Bold, fontSize = 16.sp)
            }
        },
        dismissButton = {
            TextButton(onClick = onKapat) {
                Text("Vazgeç", color = Yesil, fontSize = 16.sp)
            }
        }
    )
}

// ================= GEÇMİŞ =================
// Son 7 günün tarihleri (eskiden yeniye, sonuncusu bugün)
fun sonYediGun(): List<Date> {
    val takvim = Calendar.getInstance()
    takvim.add(Calendar.DAY_OF_YEAR, -6)
    return List(7) {
        val gun = takvim.time
        takvim.add(Calendar.DAY_OF_YEAR, 1)
        gun
    }
}

@Composable
fun GecmisIcerik(db: Veritabani, kullanici: Kullanici, yenile: Int) {
    val tarihBicimi = remember { SimpleDateFormat("yyyy-MM-dd", Locale.US) }
    val kisaGun = remember { SimpleDateFormat("EEE", TR) }
    val uzunGun = remember { SimpleDateFormat("d MMMM EEEE", TR) }

    val gunler = remember { sonYediGun() }
    val tarihler = gunler.map { tarihBicimi.format(it) }

    // Her günün toplam kalorisi (kayıt olmayan gün listede yok)
    val toplamlar = remember(yenile) {
        db.gunlukToplamlar(kullanici.id, tarihler.first(), tarihler.last())
    }
    var secili by rememberSaveable { mutableStateOf(tarihler.last()) }
    val seciliYemekler = remember(secili, yenile) { db.gununOgunleri(kullanici.id, secili) }

    val hedef = kullanici.gunlukKalori
    val kayitliGunler = tarihler.mapNotNull { toplamlar[it] }
    val ortalama = if (kayitliGunler.isEmpty()) null else kayitliGunler.average().roundToInt()
    val hedefteGun = kayitliGunler.count { it <= hedef }

    // Grafiğin üst sınırı: hedefin biraz üstü ya da en yüksek gün
    val ustSinir = maxOf(hedef * 1.25, (toplamlar.values.maxOrNull() ?: 0.0) * 1.1)
    val hedefOrani = (hedef / ustSinir).toFloat()
    val grafikYuksekligi = 160.dp

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Column {
            Text("Geçmiş", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
            Text("Son 7 gün", fontSize = 14.sp, color = Yesil)
        }

        // ---- Çubuk grafik ----
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(Color.White, RoundedCornerShape(16.dp))
                .padding(12.dp)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(grafikYuksekligi)
            ) {
                Row(
                    modifier = Modifier.fillMaxSize(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                    verticalAlignment = Alignment.Bottom
                ) {
                    tarihler.forEach { tarih ->
                        val toplam = toplamlar[tarih] ?: 0.0
                        val oran = (toplam / ustSinir).toFloat().coerceIn(0f, 1f)
                        val renk = when {
                            toplam > hedef -> HataKirmizi           // hedef aşıldı
                            tarih == tarihler.last() -> Yesil      // bugün
                            else -> OrtaYesil
                        }
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .fillMaxHeight()
                                .clickable { secili = tarih },
                            contentAlignment = Alignment.BottomCenter
                        ) {
                            if (toplam > 0) {
                                Box(
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .fillMaxHeight(oran)
                                        .clip(RoundedCornerShape(topStart = 4.dp, topEnd = 4.dp))
                                        .background(renk)
                                        .then(
                                            if (tarih == secili)
                                                Modifier.border(2.dp, KoyuYesil, RoundedCornerShape(topStart = 4.dp, topEnd = 4.dp))
                                            else Modifier
                                        )
                                )
                            }
                        }
                    }
                }
                // Kesikli hedef çizgisi
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val y = size.height * (1f - hedefOrani)
                    drawLine(
                        color = KoyuYesil,
                        start = Offset(0f, y),
                        end = Offset(size.width, y),
                        strokeWidth = 1.5.dp.toPx(),
                        pathEffect = PathEffect.dashPathEffect(floatArrayOf(12f, 8f))
                    )
                }
                Text(
                    "Hedef $hedef",
                    fontSize = 11.sp,
                    color = KoyuYesil,
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(top = (grafikYuksekligi * (1f - hedefOrani) - 16.dp).coerceAtLeast(0.dp))
                )
            }
            // Gün adları
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(top = 4.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                tarihler.forEachIndexed { i, tarih ->
                    Text(
                        if (i == tarihler.lastIndex) "Bugün" else kisaGun.format(gunler[i]),
                        fontSize = 11.sp,
                        fontWeight = if (tarih == secili) FontWeight.Bold else FontWeight.Normal,
                        color = if (tarih == secili) KoyuYesil else Yesil,
                        textAlign = TextAlign.Center,
                        maxLines = 1,
                        modifier = Modifier.weight(1f)
                    )
                }
            }
        }

        // ---- Özet kutuları ----
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            OzetKutusu("Günlük ortalama", if (ortalama == null) "-" else "$ortalama kcal", Modifier.weight(1f))
            OzetKutusu(
                "Hedefte kalınan gün",
                if (kayitliGunler.isEmpty()) "-" else "$hedefteGun / ${kayitliGunler.size}",
                Modifier.weight(1f)
            )
        }

        // ---- Seçilen günün yemekleri ----
        val seciliGun = gunler[tarihler.indexOf(secili).coerceAtLeast(0)]
        val seciliToplam = seciliYemekler.sumOf { it.kcal }.roundToInt()
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(Color.White, RoundedCornerShape(16.dp))
                .padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp)
        ) {
            Text(
                "${uzunGun.format(seciliGun)} · $seciliToplam kcal",
                fontSize = 15.sp,
                fontWeight = FontWeight.Bold,
                color = KoyuYesil
            )
            if (seciliYemekler.isEmpty()) {
                Text("Bu gün için kayıt yok", fontSize = 14.sp, color = Yesil)
            } else {
                val sira = listOf("Kahvaltı", "Öğle", "Akşam", "Ara öğün")
                seciliYemekler.sortedBy { sira.indexOf(it.ogun) }.forEach { y ->
                    Row {
                        Text(
                            "${y.ogun} · ${y.yemekAdi}",
                            fontSize = 14.sp,
                            color = KoyuYesil,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis,
                            modifier = Modifier.weight(1f)
                        )
                        Text("${y.kcal.roundToInt()} kcal", fontSize = 14.sp, color = Yesil)
                    }
                }
            }
        }
        Text(
            "Bir güne dokununca o günün yemekleri görünür. Kırmızı çubuk: hedef aşıldı.",
            fontSize = 12.sp,
            color = Yesil
        )
    }
}

@Composable
fun OzetKutusu(baslik: String, deger: String, modifier: Modifier = Modifier) {
    Column(
        modifier = modifier
            .background(Color.White, RoundedCornerShape(14.dp))
            .padding(horizontal = 12.dp, vertical = 10.dp)
    ) {
        Text(baslik, fontSize = 12.sp, color = Yesil)
        Text(deger, fontSize = 18.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
    }
}

// ================= PROFİL =================
@Composable
fun ProfilIcerik(
    kullanici: Kullanici,
    onKaydet: (yas: Int, cinsiyet: String, boy: Int, kilo: Double, hareket: String, hedef: String, kalori: Int) -> Unit,
    onCikis: () -> Unit
) {
    // Düzenlenen bilgiler (kayıt ekranındaki KayitBilgisi yapısı kullanılır)
    var bilgi by remember(kullanici) {
        mutableStateOf(
            KayitBilgisi(
                yas = kullanici.yas.toString(),
                cinsiyet = kullanici.cinsiyet,
                boy = kullanici.boy.toString(),
                kilo = kullanici.kilo.roundToInt().toString(),
                hareket = kullanici.hareket,
                hedef = kullanici.hedef
            )
        )
    }
    var mesaj by remember { mutableStateOf<String?>(null) }

    val yasHata = if ((bilgi.yas.toIntOrNull() ?: 0) !in 10..100) "10-100 arası" else null
    val boyHata = if ((bilgi.boy.toIntOrNull() ?: 0) !in 100..250) "100-250 cm" else null
    val kiloHata = if ((bilgi.kilo.toDoubleOrNull() ?: 0.0) !in 30.0..300.0) "30-300 kg" else null
    val hepsiDogru = yasHata == null && boyHata == null && kiloHata == null
    val yeniKalori = if (hepsiDogru) gunlukKaloriHesapla(bilgi) else null

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp)
    ) {
        Text("Profil", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)

        // Değişmeyen bilgiler
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .background(Color.White, RoundedCornerShape(16.dp))
                .padding(horizontal = 14.dp, vertical = 6.dp)
        ) {
            val satirlar = listOf(
                "Ad soyad" to "${kullanici.ad.ilkHarfBuyuk()} ${kullanici.soyad.ilkHarfBuyuk()}",
                "E-posta" to kullanici.eposta,
                "Telefon" to kullanici.telefon,
                "Günlük kalori" to "${kullanici.gunlukKalori} kcal"
            )
            satirlar.forEachIndexed { i, (baslik, deger) ->
                Row(Modifier.padding(vertical = 10.dp)) {
                    Text(baslik, fontSize = 14.sp, color = Yesil, modifier = Modifier.weight(1f))
                    Text(deger, fontSize = 14.sp, fontWeight = FontWeight.Medium, color = KoyuYesil)
                }
                if (i < satirlar.lastIndex) HorizontalDivider(color = AcikYesil)
            }
        }

        // Düzenlenebilen bilgiler
        Text("Vücut bilgilerini güncelle", fontSize = 16.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            FormAlani(
                deger = bilgi.yas,
                onDegis = { y -> bilgi = bilgi.copy(yas = y.filter { it.isDigit() }.take(3)); mesaj = null },
                etiket = "Yaş",
                hata = yasHata,
                klavye = KeyboardType.Number,
                modifier = Modifier.weight(1f)
            )
            FormAlani(
                deger = bilgi.boy,
                onDegis = { y -> bilgi = bilgi.copy(boy = y.filter { it.isDigit() }.take(3)); mesaj = null },
                etiket = "Boy (cm)",
                hata = boyHata,
                klavye = KeyboardType.Number,
                modifier = Modifier.weight(1f)
            )
            FormAlani(
                deger = bilgi.kilo,
                onDegis = { y -> bilgi = bilgi.copy(kilo = y.filter { it.isDigit() }.take(3)); mesaj = null },
                etiket = "Kilo (kg)",
                hata = kiloHata,
                klavye = KeyboardType.Number,
                sonAlan = true,
                modifier = Modifier.weight(1f)
            )
        }
        SecimGrubu(
            baslik = "Cinsiyet",
            secenekler = listOf("Kadın", "Erkek"),
            secili = bilgi.cinsiyet,
            onSec = { bilgi = bilgi.copy(cinsiyet = it); mesaj = null }
        )
        SecimGrubu(
            baslik = "Hareket seviyen",
            secenekler = listOf("Az", "Orta", "Çok"),
            aciklamalar = listOf("Masa başı", "Haftada 3-5 spor", "Her gün spor"),
            secili = bilgi.hareket,
            onSec = { bilgi = bilgi.copy(hareket = it); mesaj = null }
        )
        SecimGrubu(
            baslik = "Hedefin",
            secenekler = listOf("Kilo ver", "Koru", "Kilo al"),
            secili = bilgi.hedef,
            onSec = { bilgi = bilgi.copy(hedef = it); mesaj = null }
        )

        // Yeni hedef (Mifflin-St Jeor ile anında hesaplanır)
        if (yeniKalori != null) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(OrtaYesil, RoundedCornerShape(14.dp))
                    .padding(14.dp)
            ) {
                Text("Yeni günlük hedefin", fontSize = 13.sp, color = KoyuYesil)
                Row(verticalAlignment = Alignment.Bottom) {
                    Text("$yeniKalori kcal", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
                    if (yeniKalori != kullanici.gunlukKalori) {
                        Text(
                            "  (önce ${kullanici.gunlukKalori})",
                            fontSize = 13.sp,
                            color = KoyuYesil,
                            modifier = Modifier.padding(bottom = 4.dp)
                        )
                    }
                }
            }
        }

        AnaButon("Kaydet", onClick = {
            if (hepsiDogru && yeniKalori != null) {
                onKaydet(
                    bilgi.yas.toInt(), bilgi.cinsiyet, bilgi.boy.toInt(), bilgi.kilo.toDouble(),
                    bilgi.hareket, bilgi.hedef, yeniKalori
                )
                mesaj = "Kaydedildi. Günlük hedefin: $yeniKalori kcal"
            } else {
                mesaj = "Lütfen bilgileri kontrol et"
            }
        })
        mesaj?.let {
            Text(
                it,
                fontSize = 14.sp,
                color = if (it.startsWith("Kaydedildi")) Yesil else HataKirmizi,
                fontWeight = FontWeight.Medium
            )
        }
        Spacer(Modifier.height(4.dp))
        IkinciButon("Çıkış yap", onClick = onCikis)
    }
}

// ================= ÖNİZLEMELER =================
val ornekKullanici = Kullanici(
    1, "Arda", "Çanta", "arda@mail.com", "05000000000",
    21, "Erkek", 187, 90.0, "Orta", "Koru", 3051
)

@Preview(showSystemUi = true)
@Composable
fun AnaSayfaOnizleme() {
    val ornekler = listOf(
        OgunKaydi(1, "Kahvaltı", "Menemen", 1.0, 380.0, 18.0, 12.0, 28.0),
        OgunKaydi(2, "Kahvaltı", "Çay", 1.0, 2.0, 0.0, 0.0, 0.0),
        OgunKaydi(3, "Öğle", "Mercimek çorbası", 1.0, 180.0, 10.0, 25.0, 5.0),
        OgunKaydi(4, "Öğle", "İskender", 1.0, 900.0, 45.0, 60.0, 50.0),
        OgunKaydi(5, "Ara öğün", "Ayran", 1.0, 75.0, 4.0, 5.0, 4.0)
    )
    AkilliDiyetAsistaniTheme {
        Box(Modifier.background(AcikYesil)) {
            AnaSayfaIcerik(
                ornekKullanici, ornekler,
                oneri = Oneri("Akşam", 700, listOf(
                    Yemek("tavuk-sote", "Tavuk sote", "1 porsiyon", 250.0, 140.0, 17.0, 4.0, 6.5, ""),
                    Yemek("cacik", "Cacık", "1 kase", 200.0, 45.0, 2.8, 3.5, 2.2, ""),
                    Yemek("pilav", "Pilav", "1 porsiyon", 150.0, 160.0, 3.0, 28.0, 4.0, "")
                )),
                onFotografCek = {}, onElleEkle = {}, onSil = {}
            )
        }
    }
}

@Preview(showSystemUi = true)
@Composable
fun ProfilOnizleme() {
    AkilliDiyetAsistaniTheme {
        Box(Modifier.background(AcikYesil)) {
            ProfilIcerik(ornekKullanici, { _, _, _, _, _, _, _ -> }, {})
        }
    }
}
