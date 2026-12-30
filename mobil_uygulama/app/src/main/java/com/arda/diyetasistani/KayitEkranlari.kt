package com.arda.diyetasistani

// Kayıt ekranları (Adım 1 ve Adım 2)

import android.util.Patterns
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.CheckboxDefaults
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardCapitalization
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.input.VisualTransformation
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.tooling.preview.Preview
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.arda.diyetasistani.ui.theme.AkilliDiyetAsistaniTheme

// Kayıt sırasında yazılan bilgiler (2 adım boyunca burada tutulur)
data class KayitBilgisi(
    val ad: String = "",
    val soyad: String = "",
    val eposta: String = "",
    val telefon: String = "",
    val sifre: String = "",
    val sifreTekrar: String = "",
    // 2. adım (sonraki sayfa)
    val yas: String = "",
    val cinsiyet: String = "",
    val boy: String = "",
    val kilo: String = "",
    val hareket: String = "",
    val hedef: String = ""
)

// ---------------- 4) KAYIT EKRANI - ADIM 1 ----------------
@Composable
fun KayitEkrani1(
    bilgi: KayitBilgisi,
    onDegis: (KayitBilgisi) -> Unit,
    epostaKayitliMi: (String) -> Boolean,
    onDevam: () -> Unit,
    onGeri: () -> Unit
) {
    // "Devam"a basılınca hatalar görünür
    var denendi by rememberSaveable { mutableStateOf(false) }
    var zatenKayitli by rememberSaveable { mutableStateOf(false) }

    val adHata = if (bilgi.ad.isBlank()) "Adını yaz" else null
    val soyadHata = if (bilgi.soyad.isBlank()) "Soyadını yaz" else null
    val epostaHata = when {
        bilgi.eposta.isBlank() -> "E-posta yaz"
        !Patterns.EMAIL_ADDRESS.matcher(bilgi.eposta.trim()).matches() -> "Geçerli bir e-posta yaz"
        zatenKayitli -> "Bu e-posta zaten kayıtlı"
        else -> null
    }
    val telefonHata = if (bilgi.telefon.length !in 10..11) "Telefon 10-11 haneli olmalı" else null
    val sifreHata = if (bilgi.sifre.length < 6) "Şifre en az 6 karakter olmalı" else null
    val tekrarHata = if (bilgi.sifreTekrar != bilgi.sifre) "Şifreler aynı değil" else null

    val hepsiDogru = listOf(adHata, soyadHata, epostaHata, telefonHata, sifreHata, tekrarHata)
        .all { it == null }

    FormZemini {
        GeriButonu(onGeri)
        Text("Seni tanıyalım", fontSize = 26.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
        Text("Adım 1 / 2 · Hesap bilgilerin", fontSize = 14.sp, color = Yesil)
        AdimCubugu(adim = 1)
        Spacer(Modifier.height(8.dp))

        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            FormAlani(
                deger = bilgi.ad,
                onDegis = { onDegis(bilgi.copy(ad = it)) },
                etiket = "Ad",
                hata = if (denendi) adHata else null,
                buyukHarf = true,
                modifier = Modifier.weight(1f)
            )
            FormAlani(
                deger = bilgi.soyad,
                onDegis = { onDegis(bilgi.copy(soyad = it)) },
                etiket = "Soyad",
                hata = if (denendi) soyadHata else null,
                buyukHarf = true,
                modifier = Modifier.weight(1f)
            )
        }
        FormAlani(
            deger = bilgi.eposta,
            onDegis = { zatenKayitli = false; onDegis(bilgi.copy(eposta = it.trim())) },
            etiket = "E-posta",
            hata = if (denendi) epostaHata else null,
            klavye = KeyboardType.Email
        )
        FormAlani(
            deger = bilgi.telefon,
            // sadece rakam, en fazla 11 hane
            onDegis = { yeni -> onDegis(bilgi.copy(telefon = yeni.filter { it.isDigit() }.take(11))) },
            etiket = "Telefon (05xx...)",
            hata = if (denendi) telefonHata else null,
            klavye = KeyboardType.Phone
        )
        FormAlani(
            deger = bilgi.sifre,
            onDegis = { onDegis(bilgi.copy(sifre = it)) },
            etiket = "Şifre",
            hata = if (denendi) sifreHata else null,
            klavye = KeyboardType.Password,
            sifreMi = true
        )
        FormAlani(
            deger = bilgi.sifreTekrar,
            onDegis = { onDegis(bilgi.copy(sifreTekrar = it)) },
            etiket = "Şifre tekrar",
            hata = if (denendi) tekrarHata else null,
            klavye = KeyboardType.Password,
            sifreMi = true,
            sonAlan = true
        )

        Spacer(Modifier.height(16.dp))
        AnaButon("Devam", onClick = {
            denendi = true
            if (hepsiDogru) {
                // Veritabanında bu e-posta var mı?
                if (epostaKayitliMi(bilgi.eposta)) zatenKayitli = true else onDevam()
            }
        })
    }
}

// ---------------- 5) KAYIT EKRANI - ADIM 2 ----------------

// Günlük kalori hedefi (Mifflin-St Jeor formülü)
fun gunlukKaloriHesapla(b: KayitBilgisi): Int? {
    val yas = b.yas.toIntOrNull() ?: return null
    val boy = b.boy.toIntOrNull() ?: return null
    val kilo = b.kilo.toDoubleOrNull() ?: return null
    if (b.cinsiyet.isEmpty() || b.hareket.isEmpty() || b.hedef.isEmpty()) return null

    val bmr = 10 * kilo + 6.25 * boy - 5 * yas + (if (b.cinsiyet == "Erkek") 5 else -161)
    val katsayi = when (b.hareket) {
        "Az" -> 1.2
        "Orta" -> 1.55
        else -> 1.725      // Çok
    }
    val fark = when (b.hedef) {
        "Kilo ver" -> -500
        "Kilo al" -> 300
        else -> 0          // Koru
    }
    return (bmr * katsayi + fark).toInt()
}

@Composable
fun KayitEkrani2(
    bilgi: KayitBilgisi,
    onDegis: (KayitBilgisi) -> Unit,
    onKayitOl: (gunlukKalori: Int) -> Unit,
    onGeri: () -> Unit
) {
    var denendi by rememberSaveable { mutableStateOf(false) }

    val yasHata = if ((bilgi.yas.toIntOrNull() ?: 0) !in 10..100) "10-100 arası" else null
    val boyHata = if ((bilgi.boy.toIntOrNull() ?: 0) !in 100..250) "100-250 cm" else null
    val kiloHata = if ((bilgi.kilo.toDoubleOrNull() ?: 0.0) !in 30.0..300.0) "30-300 kg" else null
    val cinsiyetHata = if (bilgi.cinsiyet.isEmpty()) "Birini seç" else null
    val hareketHata = if (bilgi.hareket.isEmpty()) "Birini seç" else null
    val hedefHata = if (bilgi.hedef.isEmpty()) "Birini seç" else null

    val hepsiDogru = listOf(yasHata, boyHata, kiloHata, cinsiyetHata, hareketHata, hedefHata)
        .all { it == null }
    val kalori = if (hepsiDogru) gunlukKaloriHesapla(bilgi) else null

    FormZemini {
        GeriButonu(onGeri)
        Text("Vücut bilgilerin", fontSize = 26.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
        Text("Adım 2 / 2 · Günlük kalori hedefin için", fontSize = 14.sp, color = Yesil)
        AdimCubugu(adim = 2)
        Spacer(Modifier.height(8.dp))

        Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            FormAlani(
                deger = bilgi.yas,
                onDegis = { y -> onDegis(bilgi.copy(yas = y.filter { it.isDigit() }.take(3))) },
                etiket = "Yaş",
                hata = if (denendi) yasHata else null,
                klavye = KeyboardType.Number,
                modifier = Modifier.weight(1f)
            )
            FormAlani(
                deger = bilgi.boy,
                onDegis = { y -> onDegis(bilgi.copy(boy = y.filter { it.isDigit() }.take(3))) },
                etiket = "Boy (cm)",
                hata = if (denendi) boyHata else null,
                klavye = KeyboardType.Number,
                modifier = Modifier.weight(1f)
            )
            FormAlani(
                deger = bilgi.kilo,
                onDegis = { y -> onDegis(bilgi.copy(kilo = y.filter { it.isDigit() }.take(3))) },
                etiket = "Kilo (kg)",
                hata = if (denendi) kiloHata else null,
                klavye = KeyboardType.Number,
                sonAlan = true,
                modifier = Modifier.weight(1f)
            )
        }

        SecimGrubu(
            baslik = "Cinsiyet",
            secenekler = listOf("Kadın", "Erkek"),
            secili = bilgi.cinsiyet,
            hata = if (denendi) cinsiyetHata else null,
            onSec = { onDegis(bilgi.copy(cinsiyet = it)) }
        )
        SecimGrubu(
            baslik = "Hareket seviyen",
            secenekler = listOf("Az", "Orta", "Çok"),
            aciklamalar = listOf("Masa başı", "Haftada 3-5 spor", "Her gün spor"),
            secili = bilgi.hareket,
            hata = if (denendi) hareketHata else null,
            onSec = { onDegis(bilgi.copy(hareket = it)) }
        )
        SecimGrubu(
            baslik = "Hedefin",
            secenekler = listOf("Kilo ver", "Koru", "Kilo al"),
            secili = bilgi.hedef,
            hata = if (denendi) hedefHata else null,
            onSec = { onDegis(bilgi.copy(hedef = it)) }
        )

        // Hesaplanan günlük kalori kutusu
        if (kalori != null) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(OrtaYesil, RoundedCornerShape(14.dp))
                    .padding(14.dp)
            ) {
                Column {
                    Text("Günlük kalori hedefin", fontSize = 13.sp, color = KoyuYesil)
                    Text("$kalori kcal", fontSize = 24.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
                }
            }
        }

        Spacer(Modifier.height(8.dp))
        AnaButon("Kayıt ol", onClick = {
            denendi = true
            if (hepsiDogru && kalori != null) onKayitOl(kalori)
        })
    }
}

// ---------------- ÖNİZLEMELER ----------------
@Preview(showSystemUi = true)
@Composable
fun Kayit1Onizleme() {
    AkilliDiyetAsistaniTheme {
        KayitEkrani1(bilgi = KayitBilgisi(), onDegis = {}, epostaKayitliMi = { false }, onDevam = {}, onGeri = {})
    }
}

@Preview(showSystemUi = true)
@Composable
fun Kayit2Onizleme() {
    AkilliDiyetAsistaniTheme {
        KayitEkrani2(
            bilgi = KayitBilgisi(yas = "22", boy = "178", kilo = "75", cinsiyet = "Erkek", hareket = "Orta", hedef = "Koru"),
            onDegis = {}, onKayitOl = {}, onGeri = {}
        )
    }
}
