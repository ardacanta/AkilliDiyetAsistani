package com.arda.diyetasistani

// Telefonun içindeki SQLite veritabanı + şifre hash'leme + "Beni hatırla"

import android.content.ContentValues
import android.content.Context
import android.database.Cursor
import android.database.sqlite.SQLiteDatabase
import android.database.sqlite.SQLiteOpenHelper
import android.util.Base64
import java.security.SecureRandom
import java.util.Locale
import javax.crypto.SecretKeyFactory
import javax.crypto.spec.PBEKeySpec

// Veritabanından okunan kullanıcı
data class Kullanici(
    val id: Long,
    val ad: String,
    val soyad: String,
    val eposta: String,
    val telefon: String,
    val yas: Int,
    val cinsiyet: String,
    val boy: Int,
    val kilo: Double,
    val hareket: String,
    val hedef: String,
    val gunlukKalori: Int
)

// Bir öğüne eklenmiş tek yemek
data class OgunKaydi(
    val id: Long,
    val ogun: String,          // Kahvaltı / Öğle / Akşam / Ara öğün
    val yemekAdi: String,
    val porsiyon: Double,
    val kcal: Double,
    val protein: Double,
    val karbonhidrat: Double,
    val yag: Double
)

class Veritabani(context: Context) : SQLiteOpenHelper(context, "diyet.db", null, 2) {

    // Uygulama ilk açıldığında tablo oluşturulur
    override fun onCreate(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE kullanicilar (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ad TEXT NOT NULL,
                soyad TEXT NOT NULL,
                eposta TEXT NOT NULL UNIQUE,
                telefon TEXT NOT NULL,
                sifre_hash TEXT NOT NULL,
                tuz TEXT NOT NULL,
                yas INTEGER NOT NULL,
                cinsiyet TEXT NOT NULL,
                boy INTEGER NOT NULL,
                kilo REAL NOT NULL,
                hareket TEXT NOT NULL,
                hedef TEXT NOT NULL,
                gunluk_kalori INTEGER NOT NULL,
                kayit_tarihi INTEGER NOT NULL
            )
            """.trimIndent()
        )
        ogunTablosunuOlustur(db)
    }

    // Sürüm 1'den gelenlerde kullanıcılar silinmez, sadece öğün tablosu eklenir
    override fun onUpgrade(db: SQLiteDatabase, eskiSurum: Int, yeniSurum: Int) {
        if (eskiSurum < 2) ogunTablosunuOlustur(db)
    }

    private fun ogunTablosunuOlustur(db: SQLiteDatabase) {
        db.execSQL(
            """
            CREATE TABLE IF NOT EXISTS ogunler (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kullanici_id INTEGER NOT NULL,
                tarih TEXT NOT NULL,
                ogun TEXT NOT NULL,
                yemek_adi TEXT NOT NULL,
                porsiyon REAL NOT NULL,
                kcal REAL NOT NULL,
                protein REAL NOT NULL,
                karbonhidrat REAL NOT NULL,
                yag REAL NOT NULL,
                eklenme INTEGER NOT NULL
            )
            """.trimIndent()
        )
    }

    // Bu e-posta ile kayıt var mı?
    fun epostaVarMi(eposta: String): Boolean {
        return readableDatabase.rawQuery(
            "SELECT 1 FROM kullanicilar WHERE eposta = ?",
            arrayOf(eposta.trim().lowercase())
        ).use { imlec -> imlec.moveToFirst() }
    }

    // Yeni kullanıcı kaydet. Dönen değer: yeni id (hata olursa -1)
    fun kullaniciEkle(b: KayitBilgisi, gunlukKalori: Int): Long {
        val tuz = SifreAraci.tuzUret()
        val degerler = ContentValues().apply {
            put("ad", b.ad.trim().ilkHarfBuyuk())
            put("soyad", b.soyad.trim().ilkHarfBuyuk())
            put("eposta", b.eposta.trim().lowercase())
            put("telefon", b.telefon)
            put("sifre_hash", SifreAraci.hashle(b.sifre, tuz))   // şifrenin kendisi kaydedilmez
            put("tuz", tuz)
            put("yas", b.yas.toInt())
            put("cinsiyet", b.cinsiyet)
            put("boy", b.boy.toInt())
            put("kilo", b.kilo.toDouble())
            put("hareket", b.hareket)
            put("hedef", b.hedef)
            put("gunluk_kalori", gunlukKalori)
            put("kayit_tarihi", System.currentTimeMillis())
        }
        return writableDatabase.insert("kullanicilar", null, degerler)
    }

    // E-posta + şifre doğruysa kullanıcıyı döndürür, yanlışsa null
    fun girisYap(eposta: String, sifre: String): Kullanici? {
        return readableDatabase.rawQuery(
            "SELECT * FROM kullanicilar WHERE eposta = ?",
            arrayOf(eposta.trim().lowercase())
        ).use { imlec ->
            if (!imlec.moveToFirst()) {
                null    // böyle bir e-posta yok
            } else {
                val tuz = imlec.getString(imlec.getColumnIndexOrThrow("tuz"))
                val kayitliHash = imlec.getString(imlec.getColumnIndexOrThrow("sifre_hash"))
                if (SifreAraci.hashle(sifre, tuz) == kayitliHash) imlectenKullanici(imlec) else null
            }
        }
    }

    // "Beni hatırla" için: id ile kullanıcıyı getir
    fun kullaniciGetir(id: Long): Kullanici? {
        return readableDatabase.rawQuery(
            "SELECT * FROM kullanicilar WHERE id = ?",
            arrayOf(id.toString())
        ).use { imlec ->
            if (imlec.moveToFirst()) imlectenKullanici(imlec) else null
        }
    }

    // ---------------- ÖĞÜNLER ----------------

    fun ogunEkle(
        kullaniciId: Long, tarih: String, ogun: String, yemekAdi: String, porsiyon: Double,
        kcal: Double, protein: Double, karbonhidrat: Double, yag: Double
    ): Long {
        val degerler = ContentValues().apply {
            put("kullanici_id", kullaniciId)
            put("tarih", tarih)
            put("ogun", ogun)
            put("yemek_adi", yemekAdi)
            put("porsiyon", porsiyon)
            put("kcal", kcal)
            put("protein", protein)
            put("karbonhidrat", karbonhidrat)
            put("yag", yag)
            put("eklenme", System.currentTimeMillis())
        }
        return writableDatabase.insert("ogunler", null, degerler)
    }

    // Bir günün tüm yemekleri (tarih: "2026-12-06" gibi)
    fun gununOgunleri(kullaniciId: Long, tarih: String): List<OgunKaydi> {
        return readableDatabase.rawQuery(
            "SELECT * FROM ogunler WHERE kullanici_id = ? AND tarih = ? ORDER BY eklenme",
            arrayOf(kullaniciId.toString(), tarih)
        ).use { c ->
            val liste = mutableListOf<OgunKaydi>()
            while (c.moveToNext()) {
                liste.add(
                    OgunKaydi(
                        id = c.getLong(c.getColumnIndexOrThrow("id")),
                        ogun = c.getString(c.getColumnIndexOrThrow("ogun")),
                        yemekAdi = c.getString(c.getColumnIndexOrThrow("yemek_adi")),
                        porsiyon = c.getDouble(c.getColumnIndexOrThrow("porsiyon")),
                        kcal = c.getDouble(c.getColumnIndexOrThrow("kcal")),
                        protein = c.getDouble(c.getColumnIndexOrThrow("protein")),
                        karbonhidrat = c.getDouble(c.getColumnIndexOrThrow("karbonhidrat")),
                        yag = c.getDouble(c.getColumnIndexOrThrow("yag"))
                    )
                )
            }
            liste
        }
    }

    // İki tarih arasındaki her günün toplam kalorisi: {"2026-12-28": 2240.0, ...}
    fun gunlukToplamlar(kullaniciId: Long, ilkTarih: String, sonTarih: String): Map<String, Double> {
        return readableDatabase.rawQuery(
            "SELECT tarih, SUM(kcal) AS toplam FROM ogunler " +
                "WHERE kullanici_id = ? AND tarih BETWEEN ? AND ? GROUP BY tarih",
            arrayOf(kullaniciId.toString(), ilkTarih, sonTarih)
        ).use { c ->
            val sonuc = mutableMapOf<String, Double>()
            while (c.moveToNext()) {
                sonuc[c.getString(0)] = c.getDouble(1)
            }
            sonuc
        }
    }

    // ---------------- PROFİL GÜNCELLEME ----------------
    fun kullaniciGuncelle(
        id: Long, yas: Int, cinsiyet: String, boy: Int, kilo: Double,
        hareket: String, hedef: String, gunlukKalori: Int
    ) {
        val degerler = ContentValues().apply {
            put("yas", yas)
            put("cinsiyet", cinsiyet)
            put("boy", boy)
            put("kilo", kilo)
            put("hareket", hareket)
            put("hedef", hedef)
            put("gunluk_kalori", gunlukKalori)
        }
        writableDatabase.update("kullanicilar", degerler, "id = ?", arrayOf(id.toString()))
    }

    fun ogunSil(id: Long) {
        writableDatabase.delete("ogunler", "id = ?", arrayOf(id.toString()))
    }

    private fun imlectenKullanici(c: Cursor) = Kullanici(
        id = c.getLong(c.getColumnIndexOrThrow("id")),
        ad = c.getString(c.getColumnIndexOrThrow("ad")),
        soyad = c.getString(c.getColumnIndexOrThrow("soyad")),
        eposta = c.getString(c.getColumnIndexOrThrow("eposta")),
        telefon = c.getString(c.getColumnIndexOrThrow("telefon")),
        yas = c.getInt(c.getColumnIndexOrThrow("yas")),
        cinsiyet = c.getString(c.getColumnIndexOrThrow("cinsiyet")),
        boy = c.getInt(c.getColumnIndexOrThrow("boy")),
        kilo = c.getDouble(c.getColumnIndexOrThrow("kilo")),
        hareket = c.getString(c.getColumnIndexOrThrow("hareket")),
        hedef = c.getString(c.getColumnIndexOrThrow("hedef")),
        gunlukKalori = c.getInt(c.getColumnIndexOrThrow("gunluk_kalori"))
    )
}

// Şifre hash'leme: PBKDF2 + rastgele tuz (salt)
object SifreAraci {
    fun tuzUret(): String {
        val bayt = ByteArray(16)
        SecureRandom().nextBytes(bayt)
        return Base64.encodeToString(bayt, Base64.NO_WRAP)
    }

    fun hashle(sifre: String, tuz: String): String {
        val ozellik = PBEKeySpec(sifre.toCharArray(), Base64.decode(tuz, Base64.NO_WRAP), 10000, 256)
        val fabrika = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA1")
        return Base64.encodeToString(fabrika.generateSecret(ozellik).encoded, Base64.NO_WRAP)
    }
}

// "Beni hatırla": giriş yapan kullanıcının id'si telefonda saklanır
class Oturum(context: Context) {
    private val tercihler = context.getSharedPreferences("oturum", Context.MODE_PRIVATE)

    fun kaydet(id: Long) = tercihler.edit().putLong("kullanici_id", id).apply()

    fun kullaniciId(): Long? = tercihler.getLong("kullanici_id", -1L).takeIf { it != -1L }

    fun cikis() = tercihler.edit().remove("kullanici_id").apply()
}

// "arda" -> "Arda" (Türkçe harflere uygun: "ismail" -> "İsmail")
fun String.ilkHarfBuyuk(): String =
    replaceFirstChar { it.titlecase(Locale.forLanguageTag("tr-TR")) }
