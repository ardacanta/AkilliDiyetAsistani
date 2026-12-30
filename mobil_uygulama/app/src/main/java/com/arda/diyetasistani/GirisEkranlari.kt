package com.arda.diyetasistani

// Hoş geldin, Seçim ve Giriş yap ekranları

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

// ---------------- 1) HOŞ GELDİN EKRANI ----------------
@Composable
fun HosGeldinEkrani(onBasla: () -> Unit) {
    EkranZemini {
        Spacer(Modifier.weight(1f))
        Logo(boyut = 120)
        Spacer(Modifier.height(24.dp))
        Text(
            "Akıllı Diyet Asistanı",
            fontSize = 28.sp,
            fontWeight = FontWeight.Bold,
            color = KoyuYesil,
            textAlign = TextAlign.Center
        )
        Spacer(Modifier.height(8.dp))
        Text(
            "Yemeğinin fotoğrafını çek,\nkalorisini öğren",
            fontSize = 16.sp,
            color = Yesil,
            textAlign = TextAlign.Center
        )
        Spacer(Modifier.weight(1f))
        AnaButon("Başla", onClick = onBasla)
    }
}

// ---------------- 2) GİRİŞ / KAYIT SEÇİM EKRANI ----------------
@Composable
fun SecimEkrani(onGirisYap: () -> Unit, onKayitOl: () -> Unit) {
    EkranZemini {
        Spacer(Modifier.weight(1f))
        Logo(boyut = 90)
        Spacer(Modifier.height(20.dp))
        Text(
            "Hoş geldin",
            fontSize = 26.sp,
            fontWeight = FontWeight.Bold,
            color = KoyuYesil
        )
        Spacer(Modifier.height(8.dp))
        Text(
            "Devam etmek için giriş yap\nya da yeni hesap oluştur",
            fontSize = 15.sp,
            color = Yesil,
            textAlign = TextAlign.Center
        )
        Spacer(Modifier.weight(1f))
        AnaButon("Giriş yap", onClick = onGirisYap)
        Spacer(Modifier.height(12.dp))
        IkinciButon("Kayıt ol", onClick = onKayitOl)
    }
}

// ---------------- 3) GİRİŞ YAP EKRANI ----------------
@Composable
fun GirisYapEkrani(
    baslangicEposta: String,
    bilgiMesaji: String?,
    onGirisYap: (eposta: String, sifre: String, hatirla: Boolean) -> Boolean,
    onKayitOl: () -> Unit,
    onGeri: () -> Unit
) {
    var eposta by rememberSaveable { mutableStateOf(baslangicEposta) }
    var sifre by rememberSaveable { mutableStateOf("") }
    var hatirla by rememberSaveable { mutableStateOf(true) }
    var hata by rememberSaveable { mutableStateOf<String?>(null) }

    FormZemini {
        GeriButonu(onGeri)
        Text("Tekrar hoş geldin", fontSize = 26.sp, fontWeight = FontWeight.Bold, color = KoyuYesil)
        Text("Hesabına giriş yap", fontSize = 14.sp, color = Yesil)

        // Kayıttan sonra gelen yeşil bilgi kutusu
        if (bilgiMesaji != null) {
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .background(OrtaYesil, RoundedCornerShape(12.dp))
                    .padding(12.dp)
            ) {
                Text(bilgiMesaji, fontSize = 14.sp, color = KoyuYesil)
            }
        }
        Spacer(Modifier.height(8.dp))

        FormAlani(
            deger = eposta,
            onDegis = { eposta = it.trim(); hata = null },
            etiket = "E-posta",
            klavye = KeyboardType.Email
        )
        FormAlani(
            deger = sifre,
            onDegis = { sifre = it; hata = null },
            etiket = "Şifre",
            klavye = KeyboardType.Password,
            sifreMi = true,
            sonAlan = true
        )

        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.clickable { hatirla = !hatirla }
        ) {
            Checkbox(
                checked = hatirla,
                onCheckedChange = { hatirla = it },
                colors = CheckboxDefaults.colors(checkedColor = Yesil, checkmarkColor = Color.White)
            )
            Text("Beni hatırla", fontSize = 15.sp, color = KoyuYesil)
        }

        if (hata != null) {
            Text(hata!!, fontSize = 14.sp, color = HataKirmizi)
        }

        Spacer(Modifier.height(8.dp))
        AnaButon("Giriş yap", onClick = {
            hata = when {
                eposta.isBlank() || sifre.isBlank() -> "E-posta ve şifreni yaz"
                !onGirisYap(eposta, sifre, hatirla) -> "E-posta veya şifre yanlış"
                else -> null
            }
        })
        TextButton(
            onClick = onKayitOl,
            modifier = Modifier.align(Alignment.CenterHorizontally)
        ) {
            Text("Hesabın yok mu? Kayıt ol", color = Yesil, fontSize = 15.sp)
        }
    }
}

// ---------------- ÖNİZLEMELER ----------------
@Preview(showSystemUi = true)
@Composable
fun HosGeldinOnizleme() {
    AkilliDiyetAsistaniTheme { HosGeldinEkrani(onBasla = {}) }
}

@Preview(showSystemUi = true)
@Composable
fun SecimOnizleme() {
    AkilliDiyetAsistaniTheme { SecimEkrani(onGirisYap = {}, onKayitOl = {}) }
}

@Preview(showSystemUi = true)
@Composable
fun GirisYapOnizleme() {
    AkilliDiyetAsistaniTheme {
        GirisYapEkrani(
            baslangicEposta = "arda@mail.com",
            bilgiMesaji = "Kaydın oluşturuldu, şimdi giriş yapabilirsin",
            onGirisYap = { _, _, _ -> false },
            onKayitOl = {}, onGeri = {}
        )
    }
}
