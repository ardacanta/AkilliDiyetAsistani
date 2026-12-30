package com.arda.diyetasistani

// Fotoğraf çek / galeriden seç -> model ile tanı -> ilk 3 tahmin -> porsiyon -> öğüne ekle
// Model: assets/yemek_model.onnx (EfficientNet-B0), sınıflar: assets/siniflar.txt

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.media.ExifInterface
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.FileProvider
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.min
import kotlin.math.roundToInt

// ================= MODEL =================

data class Tahmin(val sinif: String, val olasilik: Float)

object YemekTanima {
    private var oturum: OrtSession? = null
    private var siniflar: List<String> = emptyList()

    // Eğitimdeki ön işlemenin aynısı (torchvision EfficientNet_B0 transforms)
    private const val KISA_KENAR = 256
    private const val KIRP = 224
    private val ORTALAMA = floatArrayOf(0.485f, 0.456f, 0.406f)
    private val STD = floatArrayOf(0.229f, 0.224f, 0.225f)

    // Modeli ilk kullanımda yükler (assets -> uygulama klasörüne kopyalanır)
    private fun hazirla(context: Context): OrtSession {
        oturum?.let { return it }
        val klasor = context.filesDir
        // Model dosyası (ve varsa yanındaki .data dosyası) kopyalanır
        for (ad in listOf("yemek_model.onnx", "yemek_model.onnx.data")) {
            val hedef = File(klasor, ad)
            val varMi = try { context.assets.open(ad).close(); true } catch (e: Exception) { false }
            if (varMi && !hedef.exists()) {
                context.assets.open(ad).use { g -> hedef.outputStream().use { c -> g.copyTo(c) } }
            }
        }
        siniflar = context.assets.open("siniflar.txt").bufferedReader().readLines().filter { it.isNotBlank() }
        val env = OrtEnvironment.getEnvironment()
        val yeni = env.createSession(File(klasor, "yemek_model.onnx").absolutePath, OrtSession.SessionOptions())
        oturum = yeni
        return yeni
    }

    // Fotoğrafı 1x3x224x224 sayılara çevirir
    private fun onIsle(foto: Bitmap): FloatArray {
        // 1) Kısa kenar 256 olacak şekilde küçült (büyük fotoğraflar adım adım yarıya)
        var b = foto
        while (min(b.width, b.height) / 2 >= KISA_KENAR) {
            b = Bitmap.createScaledBitmap(b, b.width / 2, b.height / 2, true)
        }
        val oran = KISA_KENAR.toFloat() / min(b.width, b.height)
        b = Bitmap.createScaledBitmap(b, (b.width * oran).roundToInt(), (b.height * oran).roundToInt(), true)
        // 2) Ortadan 224x224 kes
        val x0 = (b.width - KIRP) / 2
        val y0 = (b.height - KIRP) / 2
        val piksel = IntArray(KIRP * KIRP)
        b.getPixels(piksel, 0, KIRP, x0, y0, KIRP, KIRP)
        // 3) Normalizasyon, kanal sırası RGB, düzen CHW
        val alan = KIRP * KIRP
        val dizi = FloatArray(3 * alan)
        for (i in 0 until alan) {
            val p = piksel[i]
            dizi[i] = (((p shr 16) and 0xFF) / 255f - ORTALAMA[0]) / STD[0]
            dizi[alan + i] = (((p shr 8) and 0xFF) / 255f - ORTALAMA[1]) / STD[1]
            dizi[2 * alan + i] = ((p and 0xFF) / 255f - ORTALAMA[2]) / STD[2]
        }
        return dizi
    }

    // İlk k tahmini döndürür (arka planda çalıştırılmalı)
    fun tani(context: Context, foto: Bitmap, k: Int = 3): List<Tahmin> {
        val s = hazirla(context)
        val env = OrtEnvironment.getEnvironment()
        val girdi = OnnxTensor.createTensor(env, FloatBuffer.wrap(onIsle(foto)), longArrayOf(1, 3, KIRP.toLong(), KIRP.toLong()))
        val olasilik = girdi.use { t ->
            s.run(mapOf("girdi" to t)).use { sonuc ->
                @Suppress("UNCHECKED_CAST")
                (sonuc[0].value as Array<FloatArray>)[0]
            }
        }
        return olasilik.indices.sortedByDescending { olasilik[it] }.take(k)
            .map { Tahmin(siniflar[it], olasilik[it]) }
    }
}

// Fotoğrafı okur, telefonun yan çevirme bilgisine (EXIF) göre düzeltir
fun fotografYukle(context: Context, uri: Uri): Bitmap? {
    return try {
        val sinir = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, sinir) }
        var olcek = 1
        while (min(sinir.outWidth, sinir.outHeight) / (olcek * 2) >= 512) olcek *= 2
        val ayar = BitmapFactory.Options().apply { inSampleSize = olcek }
        val bmp = context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, ayar) }
            ?: return null
        val donus = context.contentResolver.openInputStream(uri)?.use {
            when (ExifInterface(it).getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)) {
                ExifInterface.ORIENTATION_ROTATE_90 -> 90f
                ExifInterface.ORIENTATION_ROTATE_180 -> 180f
                ExifInterface.ORIENTATION_ROTATE_270 -> 270f
                else -> 0f
            }
        } ?: 0f
        if (donus == 0f) bmp
        else Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, Matrix().apply { postRotate(donus) }, true)
    } catch (e: Exception) {
        null
    }
}

// ================= EKRANLAR =================

private enum class Adim { SECIM, TANIMA, SONUC, PORSIYON }

@Composable
fun FotografAkisi(
    tablo: List<Yemek>,
    gunlukHedef: Int,
    onKapat: () -> Unit,
    onKendimYaz: () -> Unit,
    onKaydet: (ogun: String, yemek: Yemek, carpan: Double) -> Unit
) {
    val context = LocalContext.current
    var adim by remember { mutableStateOf(Adim.SECIM) }
    var foto by remember { mutableStateOf<Bitmap?>(null) }
    var tahminler by remember { mutableStateOf<List<Tahmin>>(emptyList()) }
    var secilen by remember { mutableStateOf<Yemek?>(null) }
    var hata by remember { mutableStateOf<String?>(null) }
    var kameraUri by rememberSaveable { mutableStateOf<String?>(null) }

    fun fotoGeldi(uri: Uri) {
        val b = fotografYukle(context, uri)
        if (b == null) { hata = "Fotoğraf açılamadı"; return }
        foto = b; hata = null; adim = Adim.TANIMA
    }

    // Kamera: fotoğraf uygulamanın geçici klasörüne kaydedilir
    val kamera = rememberLauncherForActivityResult(ActivityResultContracts.TakePicture()) { basarili ->
        val u = kameraUri
        if (basarili && u != null) fotoGeldi(Uri.parse(u))
    }
    // Galeri: izin gerektirmez
    val galeri = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) fotoGeldi(uri)
    }

    // Tanıma arka planda çalışır
    LaunchedEffect(adim) {
        if (adim == Adim.TANIMA) {
            val b = foto ?: return@LaunchedEffect
            try {
                tahminler = withContext(Dispatchers.Default) { YemekTanima.tani(context, b) }
                adim = Adim.SONUC
            } catch (e: Exception) {
                hata = "Model çalıştırılamadı: ${e.message}"
                adim = Adim.SECIM
            }
        }
    }

    BackHandler {
        when (adim) {
            Adim.PORSIYON -> adim = Adim.SONUC
            Adim.SONUC -> adim = Adim.SECIM
            else -> onKapat()
        }
    }

    FormZemini {
        GeriButonu {
            when (adim) {
                Adim.PORSIYON -> adim = Adim.SONUC
                Adim.SONUC -> adim = Adim.SECIM
                else -> onKapat()
            }
        }
        when (adim) {
            // ---------- 1) Fotoğraf seç ----------
            Adim.SECIM -> {
                Text("Yemeğini çek", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
                Text("Tabağı yukarıdan, iyi ışıkta ve tek yemek olacak şekilde çek", fontSize = 14.sp, color = Yesil)
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(260.dp)
                        .clip(RoundedCornerShape(16.dp))
                        .background(Color(0xFF1F2A14)),
                    contentAlignment = Alignment.Center
                ) {
                    Text("📷", fontSize = 64.sp)
                }
                if (hata != null) Text(hata!!, fontSize = 14.sp, color = HataKirmizi)
                Spacer(Modifier.height(8.dp))
                AnaButon("📷  Fotoğraf çek", onClick = {
                    val klasor = File(context.cacheDir, "fotolar").apply { mkdirs() }
                    val dosya = File(klasor, "yemek_${System.currentTimeMillis()}.jpg")
                    val uri = FileProvider.getUriForFile(context, "${context.packageName}.dosyalar", dosya)
                    kameraUri = uri.toString()
                    kamera.launch(uri)
                })
                IkinciButon("🖼️  Galeriden seç", onClick = {
                    galeri.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
                })
            }

            // ---------- Bekleme ----------
            Adim.TANIMA -> {
                FotoKutusu(foto)
                Spacer(Modifier.height(24.dp))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    CircularProgressIndicator(color = Yesil, modifier = Modifier.size(28.dp))
                    Spacer(Modifier.width(12.dp))
                    Text("Yemek tanınıyor...", fontSize = 16.sp, color = KoyuYesil)
                }
            }

            // ---------- 2) Tanıma sonucu: ilk 3 tahmin ----------
            Adim.SONUC -> {
                FotoKutusu(foto)
                val eminDegil = (tahminler.firstOrNull()?.olasilik ?: 0f) < 0.5f
                Text(
                    if (eminDegil) "Emin olamadım, bunlardan biri mi?" else "Bu hangisi?",
                    fontSize = 20.sp, fontWeight = FontWeight.Bold, color = KoyuYesil
                )
                tahminler.forEachIndexed { i, t ->
                    val yemek = YemekTablosu.bul(tablo, t.sinif)
                    TahminSatiri(
                        ad = yemek?.ad ?: t.sinif,
                        olasilik = t.olasilik,
                        vurgulu = i == 0 && !eminDegil,
                        onSec = {
                            if (yemek != null) { secilen = yemek; adim = Adim.PORSIYON }
                            else hata = "Bu yemek tabloda yok"
                        }
                    )
                }
                if (hata != null) Text(hata!!, fontSize = 14.sp, color = HataKirmizi)
                TextButton(onClick = onKendimYaz, modifier = Modifier.align(Alignment.CenterHorizontally)) {
                    Text("Hiçbiri değil, kendim yazayım", color = Yesil, fontSize = 15.sp)
                }
            }

            // ---------- 3) Porsiyon ve öğün ----------
            Adim.PORSIYON -> {
                val y = secilen ?: return@FormZemini
                PorsiyonSecimi(yemek = y, gunlukHedef = gunlukHedef, onKaydet = { ogun, carpan -> onKaydet(ogun, y, carpan) })
            }
        }
    }
}

@Composable
private fun FotoKutusu(foto: Bitmap?) {
    if (foto == null) return
    Image(
        bitmap = foto.asImageBitmap(),
        contentDescription = "Seçilen fotoğraf",
        contentScale = ContentScale.Crop,
        modifier = Modifier
            .fillMaxWidth()
            .height(200.dp)
            .clip(RoundedCornerShape(16.dp))
    )
}

@Composable
private fun TahminSatiri(ad: String, olasilik: Float, vurgulu: Boolean, onSec: () -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .background(Color.White)
            .border(if (vurgulu) 2.dp else 1.dp, if (vurgulu) Yesil else OrtaYesil, RoundedCornerShape(12.dp))
            .clickable { onSec() }
            .padding(12.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(ad, fontSize = 16.sp, fontWeight = FontWeight.Medium, color = KoyuYesil, modifier = Modifier.weight(1f))
            Text("%${(olasilik * 100).roundToInt()}", fontSize = 15.sp, fontWeight = FontWeight.Bold, color = Yesil)
        }
        Spacer(Modifier.height(6.dp))
        Box(
            modifier = Modifier
                .fillMaxWidth()
                .height(6.dp)
                .clip(RoundedCornerShape(3.dp))
                .background(OrtaYesil)
        ) {
            Box(
                modifier = Modifier
                    .fillMaxWidth(olasilik.coerceIn(0f, 1f))
                    .height(6.dp)
                    .background(Yesil)
            )
        }
    }
}

@Composable
private fun PorsiyonSecimi(yemek: Yemek, gunlukHedef: Int, onKaydet: (ogun: String, carpan: Double) -> Unit) {
    var porsiyon by rememberSaveable { mutableStateOf("1") }
    var ogun by rememberSaveable { mutableStateOf(saateGoreOgun()) }
    val carpan = porsiyonCarpani(porsiyon)
    val kcal = yemek.kcal(carpan)

    Text(yemek.ad, fontSize = 24.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
    Text(yemek.porsiyonAciklama(), fontSize = 14.sp, color = Yesil)
    SecimGrubu(baslik = "Kaç porsiyon?", secenekler = PORSIYONLAR, secili = porsiyon, onSec = { porsiyon = it })
    Column(
        modifier = Modifier
            .fillMaxWidth()
            .background(OrtaYesil, RoundedCornerShape(14.dp))
            .padding(14.dp)
    ) {
        Text("${kcal.roundToInt()} kcal", fontSize = 28.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
        Text(
            "Protein ${yemek.protein(carpan).roundToInt()} g · Karb. ${yemek.karb(carpan).roundToInt()} g · Yağ ${yemek.yag(carpan).roundToInt()} g",
            fontSize = 14.sp, color = KoyuYesil
        )
        if (gunlukHedef > 0) {
            Text(
                "Günlük hedefinin %${(kcal * 100 / gunlukHedef).roundToInt()}'i",
                fontSize = 14.sp, color = KoyuYesil
            )
        }
    }
    SecimGrubu(baslik = "Öğün", secenekler = OGUN_ADLARI, secili = ogun, onSec = { ogun = it }, yaziBoyutu = 12)
    Spacer(Modifier.height(8.dp))
    AnaButon("Öğüne ekle", onClick = { onKaydet(ogun, carpan) })
}
