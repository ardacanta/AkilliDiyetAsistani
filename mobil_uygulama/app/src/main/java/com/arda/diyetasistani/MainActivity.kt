package com.arda.diyetasistani

// Uygulamanın başladığı yer + ekranlar arası geçiş

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import com.arda.diyetasistani.ui.theme.AkilliDiyetAsistaniTheme

// Uygulamadaki ekranlar
enum class Ekran { HOS_GELDIN, SECIM, GIRIS, KAYIT, KAYIT2, ANA }

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        val veritabani = Veritabani(this)
        val oturum = Oturum(this)
        setContent {
            AkilliDiyetAsistaniTheme {
                Uygulama(veritabani, oturum)
            }
        }
    }
}

@Composable
fun Uygulama(db: Veritabani, oturum: Oturum) {
    // "Beni hatırla" açıksa kayıtlı kullanıcı id'si gelir
    var kullaniciId by rememberSaveable { mutableStateOf(oturum.kullaniciId()) }
    // Profil güncellenince "kullaniciSurum" artar ve kullanıcı veritabanından tekrar okunur
    var kullaniciSurum by remember { mutableIntStateOf(0) }
    val kullanici = remember(kullaniciId, kullaniciSurum) { kullaniciId?.let { db.kullaniciGetir(it) } }

    var ekran by rememberSaveable {
        mutableStateOf(if (kullaniciId != null) Ekran.ANA else Ekran.HOS_GELDIN)
    }
    var kayit by remember { mutableStateOf(KayitBilgisi()) }
    var girisEposta by rememberSaveable { mutableStateOf("") }
    var girisMesaji by rememberSaveable { mutableStateOf<String?>(null) }

    // Telefonun geri tuşu
    BackHandler(enabled = ekran != Ekran.HOS_GELDIN && ekran != Ekran.ANA) {
        ekran = when (ekran) {
            Ekran.GIRIS, Ekran.KAYIT -> Ekran.SECIM
            Ekran.KAYIT2 -> Ekran.KAYIT
            else -> Ekran.HOS_GELDIN
        }
        girisMesaji = null
    }

    when (ekran) {
        Ekran.HOS_GELDIN -> HosGeldinEkrani(onBasla = { ekran = Ekran.SECIM })

        Ekran.SECIM -> SecimEkrani(
            onGirisYap = { girisEposta = ""; ekran = Ekran.GIRIS },
            onKayitOl = { ekran = Ekran.KAYIT }
        )

        Ekran.GIRIS -> GirisYapEkrani(
            baslangicEposta = girisEposta,
            bilgiMesaji = girisMesaji,
            onGirisYap = { eposta, sifre, hatirla ->
                val k = db.girisYap(eposta, sifre)
                if (k != null) {
                    if (hatirla) oturum.kaydet(k.id) else oturum.cikis()
                    kullaniciId = k.id
                    girisMesaji = null
                    ekran = Ekran.ANA
                    true
                } else {
                    false
                }
            },
            onKayitOl = { girisMesaji = null; ekran = Ekran.KAYIT },
            onGeri = { girisMesaji = null; ekran = Ekran.SECIM }
        )

        Ekran.KAYIT -> KayitEkrani1(
            bilgi = kayit,
            onDegis = { kayit = it },
            epostaKayitliMi = { db.epostaVarMi(it) },
            onDevam = { ekran = Ekran.KAYIT2 },
            onGeri = { ekran = Ekran.SECIM }
        )

        Ekran.KAYIT2 -> KayitEkrani2(
            bilgi = kayit,
            onDegis = { kayit = it },
            onKayitOl = { kalori ->
                val yeniId = db.kullaniciEkle(kayit, kalori)
                if (yeniId != -1L) {
                    girisEposta = kayit.eposta
                    girisMesaji = "Kaydın oluşturuldu, şimdi giriş yapabilirsin"
                    kayit = KayitBilgisi()      // formu temizle
                    ekran = Ekran.GIRIS
                }
            },
            onGeri = { ekran = Ekran.KAYIT }
        )

        Ekran.ANA -> {
            val k = kullanici
            if (k == null) {
                LaunchedEffect(Unit) { ekran = Ekran.HOS_GELDIN }
            } else {
                AnaBolum(
                    db = db,
                    kullanici = k,
                    onProfilGuncellendi = { kullaniciSurum++ },
                    onCikis = {
                        oturum.cikis()
                        kullaniciId = null
                        ekran = Ekran.HOS_GELDIN
                    }
                )
            }
        }
    }
}
