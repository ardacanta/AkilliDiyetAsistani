package com.arda.diyetasistani

// Tüm ekranların kullandığı renkler ve parçalar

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

// ---------------- RENKLER ----------------
val AcikYesil = Color(0xFFEAF3DE)   // arka plan
val OrtaYesil = Color(0xFFC0DD97)   // logo dairesi
val Yesil = Color(0xFF3B6D11)       // butonlar
val KoyuYesil = Color(0xFF27500A)   // başlıklar

val HataKirmizi = Color(0xFFB3261E)

// ---------------- ORTAK PARÇALAR ----------------

// Tüm ekranların yeşil arka planı
@Composable
fun EkranZemini(icerik: @Composable ColumnScope.() -> Unit) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(AcikYesil)
            .systemBarsPadding()
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 24.dp, vertical = 32.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Top,
            content = icerik
        )
    }
}

// Form sayfalarının zemini: kaydırılabilir, klavye açılınca yukarı kayar
@Composable
fun FormZemini(icerik: @Composable ColumnScope.() -> Unit) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(AcikYesil)
            .systemBarsPadding()
            .imePadding()
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .verticalScroll(rememberScrollState())
                .padding(horizontal = 24.dp, vertical = 16.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
            content = icerik
        )
    }
}

// Sol üstteki "← Geri"
@Composable
fun GeriButonu(onGeri: () -> Unit) {
    TextButton(onClick = onGeri, contentPadding = PaddingValues(0.dp)) {
        Text("← Geri", color = Yesil, fontSize = 15.sp)
    }
}

// Adım çubuğu (1/2 veya 2/2)
@Composable
fun AdimCubugu(adim: Int, toplam: Int = 2) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        repeat(toplam) { i ->
            Box(
                modifier = Modifier
                    .weight(1f)
                    .height(6.dp)
                    .background(if (i < adim) Yesil else OrtaYesil, RoundedCornerShape(3.dp))
            )
        }
    }
}

// Beyaz yazı kutusu
@Composable
fun FormAlani(
    deger: String,
    onDegis: (String) -> Unit,
    etiket: String,
    hata: String? = null,
    klavye: KeyboardType = KeyboardType.Text,
    sifreMi: Boolean = false,
    buyukHarf: Boolean = false,
    sonAlan: Boolean = false,
    modifier: Modifier = Modifier.fillMaxWidth()
) {
    var goster by remember { mutableStateOf(false) }

    OutlinedTextField(
        value = deger,
        onValueChange = onDegis,
        label = { Text(etiket) },
        singleLine = true,
        isError = hata != null,
        supportingText = if (hata != null) {
            { Text(hata) }
        } else null,
        keyboardOptions = KeyboardOptions(
            keyboardType = klavye,
            capitalization = if (buyukHarf) KeyboardCapitalization.Words else KeyboardCapitalization.None,
            imeAction = if (sonAlan) ImeAction.Done else ImeAction.Next
        ),
        visualTransformation = if (sifreMi && !goster) PasswordVisualTransformation() else VisualTransformation.None,
        trailingIcon = if (sifreMi) {
            {
                TextButton(onClick = { goster = !goster }) {
                    Text(if (goster) "Gizle" else "Göster", color = Yesil, fontSize = 13.sp)
                }
            }
        } else null,
        shape = RoundedCornerShape(12.dp),
        colors = OutlinedTextFieldDefaults.colors(
            focusedTextColor = KoyuYesil,          // telefon karanlık moddayken de yazı koyu görünsün
            unfocusedTextColor = KoyuYesil,
            errorTextColor = KoyuYesil,
            focusedContainerColor = Color.White,
            unfocusedContainerColor = Color.White,
            errorContainerColor = Color.White,
            focusedBorderColor = Yesil,
            unfocusedBorderColor = OrtaYesil,
            focusedLabelColor = Yesil,
            unfocusedLabelColor = Yesil,
            focusedPlaceholderColor = Yesil,
            unfocusedPlaceholderColor = Yesil,
            cursorColor = Yesil
        ),
        modifier = modifier
    )
}

// Yan yana seçim kutuları (Kadın/Erkek, Az/Orta/Çok gibi)
@Composable
fun SecimGrubu(
    baslik: String,
    secenekler: List<String>,
    secili: String,
    onSec: (String) -> Unit,
    aciklamalar: List<String>? = null,
    hata: String? = null,
    yaziBoyutu: Int = 15
) {
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Text(baslik, fontSize = 14.sp, fontWeight = FontWeight.Medium, color = KoyuYesil)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            secenekler.forEachIndexed { i, secenek ->
                val seciliMi = secenek == secili
                Box(
                    modifier = Modifier
                        .weight(1f)
                        .clip(RoundedCornerShape(12.dp))
                        .background(if (seciliMi) Yesil else Color.White)
                        .border(
                            1.dp,
                            if (hata != null) HataKirmizi else if (seciliMi) Yesil else OrtaYesil,
                            RoundedCornerShape(12.dp)
                        )
                        .clickable { onSec(secenek) }
                        .padding(vertical = 12.dp, horizontal = 6.dp),
                    contentAlignment = Alignment.Center
                ) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(
                            secenek,
                            fontSize = yaziBoyutu.sp,
                            fontWeight = FontWeight.Medium,
                            color = if (seciliMi) AcikYesil else KoyuYesil
                        )
                        if (aciklamalar != null) {
                            Text(
                                aciklamalar[i],
                                fontSize = 11.sp,
                                textAlign = TextAlign.Center,
                                color = if (seciliMi) AcikYesil else Yesil
                            )
                        }
                    }
                }
            }
        }
        if (hata != null) {
            Text(hata, fontSize = 12.sp, color = HataKirmizi)
        }
    }
}

// Yuvarlak salata logosu
@Composable
fun Logo(boyut: Int) {
    Box(
        modifier = Modifier
            .size(boyut.dp)
            .background(OrtaYesil, CircleShape),
        contentAlignment = Alignment.Center
    ) {
        Text("🥗", fontSize = (boyut / 2).sp)
    }
}

// Dolu yeşil buton
@Composable
fun AnaButon(yazi: String, onClick: () -> Unit) {
    Button(
        onClick = onClick,
        modifier = Modifier
            .fillMaxWidth()
            .height(54.dp),
        shape = RoundedCornerShape(14.dp),
        colors = ButtonDefaults.buttonColors(
            containerColor = Yesil,
            contentColor = AcikYesil
        )
    ) {
        Text(yazi, fontSize = 17.sp, fontWeight = FontWeight.Medium)
    }
}

// Çerçeveli buton
@Composable
fun IkinciButon(yazi: String, onClick: () -> Unit) {
    OutlinedButton(
        onClick = onClick,
        modifier = Modifier
            .fillMaxWidth()
            .height(54.dp),
        shape = RoundedCornerShape(14.dp),
        border = BorderStroke(1.5.dp, Yesil),
        colors = ButtonDefaults.outlinedButtonColors(contentColor = Yesil)
    ) {
        Text(yazi, fontSize = 17.sp, fontWeight = FontWeight.Medium)
    }
}

