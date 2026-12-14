# 🎬 Sinematiklik Skoru

Sayısal Görüntü İşleme ödevi. Bir görüntünün **ne kadar "film karesi gibi"** göründüğünü 0–100 arası bir skorla ölçer ve film kareleri ile sıradan telefon fotoğraflarını bu skorla ayırt etmeye çalışır.

Ödevin adı: **Görüntülerde Sinematik Nitelik Analizi.** Saf görüntü işleme teknikleriyle kurulan bir skor, iki hazır derin öğrenme modeliyle (NIMA ve CLIP) karşılaştırılır.

| Dosya | Ne yapar |
|---|---|
| `sinematiklik.py` | Klasik yöntem: tüm veri setini puanlar, `sonuclar.csv` ve `sonuc_grafik.png` üretir. |
| `derin_model.py` | Klasik yöntem + NIMA + CLIP karşılaştırması: `karsilastirma.csv` ve `karsilastirma_grafik.png` üretir. |
| `uygulama.py` | Tek bir görüntü yükleyip skorunu ve her filtrenin çıktısını gösteren web arayüzü (Streamlit). |
| `uygulama_dilara.py` | **Sinematikölçer**: aynı skoru tasarımlı bir arayüzde gösteren ve renk kartelası çıkaran web uygulaması (Streamlit). |
| `renk_paleti_dilara.py` | Sinematikölçer'in kullandığı renk paleti / kartela çıkarma modülü. |
| `ek_testler.py` | Ek veri setini (tablolar, yatay telefon fotoğrafları, oyun görselleri, ek film kareleri) puanlayıp `ek_testler.csv` üretir. |

---

## 1. Kurulum

**Gereken:** Python 3.9 veya üstü.

```bash
git clone https://github.com/zeynep3349/sinematiklik_analizi.git
cd sinematiklik_analizi
```

(İsteğe bağlı ama önerilir) sanal ortam oluştur:

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate

# Windows
python -m venv .venv
.venv\Scripts\activate
```

Kütüphaneleri kur:

```bash
python3 -m pip install -r requirements.txt
```

> Windows'ta komutlarda `python3` yerine `python` yaz.

---

## 2. Veri setini puanlamak (`sinematiklik.py`)

Proje klasörünün **içindeyken** çalıştır:

```bash
python3 sinematiklik.py veri
```

Beklenen çıktının sonu şuna benzer:

```
Film ort: 54.0 | Telefon ort: 37.0
Esik 45.5 ile dogruluk: 84%
sonuclar.csv ve sonuc_grafik.png kaydedildi.
```

Sınıf bazında: film karelerinin 103/123'ü (%84), telefon fotoğraflarının 19/23'ü (%83) doğru sınıflanıyor.

- `sonuclar.csv` → her görüntünün skoru ve 6 ölçütün ayrı puanları
- `sonuc_grafik.png` → film ve telefon skorlarının kutu grafiği (boxplot)

Bu iki dosya, komutu **hangi klasörden çalıştırdıysan oraya** yazılır (repodaki hazır sürümlerin üzerine yazar).

> Çalışırken `RuntimeWarning: Mean of empty slice` uyarısı görebilirsin; bazı tek renkli karelerden kaynaklanır, sonucu bozmaz.

### Veri klasörü yapısı

```
veri/
├── film/           → film kareleri (123 adet .jpg)
├── telefon/        → dikey telefon fotoğrafları (23 adet .jpg)
├── telefon_yatay/  → ek test: yatay telefon fotoğrafları (13)
├── tablo/          → ek test: ünlü tablolar (8)
├── oyun/           → ek test: oyun / dijital sanat görselleri (2)
└── film_ek/        → ek test: ek film kareleri (3)
```

Kendi görüntülerini denemek istersen aynı yapıda bir klasör oluşturup `python3 sinematiklik.py <klasör_adı>` ile çalıştırabilirsin. Klasör adları mutlaka `film` ve `telefon` olmalı. (`sinematiklik.py` yalnızca bu iki klasörü okur; diğer klasörler `ek_testler.py` içindir.)

> ⚠️ **HEIC dosyaları okunmaz.** OpenCV HEIC desteklemediği için bunlar sessizce atlanır; sadece `.jpg` / `.png` dosyaları puanlanır. iPhone fotoğraflarını önce JPG'ye çevir.

---

## 3. Arayüzü açmak (`uygulama.py`)

```bash
python3 -m streamlit run uygulama.py
```

Tarayıcıda otomatik olarak `http://localhost:8501` açılır (açılmazsa bu adresi elle gir). Sonra:

1. Bir JPG/PNG görüntü yükle (örneğin `veri/film/` içinden bir kare).
2. Sağda skor ve 6 ölçütün puanları görünür:
   - **≥ 60** → 🎬 Çok sinematik
   - **44–60** → 🎞️ Biraz sinematik
   - **< 44** → 📱 Sıradan fotoğraf
3. Soldaki filtre seçicisiyle her yöntemin görüntü üzerindeki etkisini gör.

Kapatmak için terminalde `Ctrl + C`.

> `uygulama.py`, `sinematiklik.py` dosyasını içe aktarır; ikisi aynı klasörde durmalı.

### Sinematikölçer (`uygulama_dilara.py`)

```bash
python3 -m streamlit run uygulama_dilara.py
```

Aynı skoru daha görsel bir arayüzde gösterir; ayrıca görüntünün baskın renklerinden bir kartela çıkarır ve PNG olarak indirmeye izin verir. `sinematiklik.py`, `renk_paleti_dilara.py`, `assets/` ve `.streamlit/` ile aynı klasörde çalıştırılmalı.

---

## 4. Skor nasıl hesaplanıyor?

Altı ölçüt 0–1 arasında puanlanır, ağırlıklı toplamı 100 ile çarpılır.

| Ölçüt | Yöntem | Ağırlık | Ne arar |
|---|---|---|---|
| En-boy oranı | Siyah bant (letterbox) tespiti | 0.15 | 1.85:1 / 2.39:1 gibi geniş sinema oranı |
| Alan derinliği | Laplacian varyansı | 0.20 | Merkez keskin, kenarlar bulanık mı |
| Işık | Otsu eşikleme + tonal aralık | 0.20 | Işık/gölge ayrımı güçlü mü (low-key) |
| Renk paleti | k-means (5 renk) + LAB + HSV | 0.15 | Teal-orange ayrımı, orta doygunluk |
| Vinyet | Merkez/köşe parlaklık farkı | 0.10 | Köşeler merkezden karanlık mı |
| Kompozisyon | Gauss + Canny + Otsu + momentler | 0.20 | İlgi bölgesi üçte bir noktalarına yakın mı |

Ağırlıklar `sinematiklik.py` içindeki `AGIRLIK` sözlüğünden değiştirilebilir.

---

## 5. Derin öğrenme karşılaştırması (`derin_model.py`)

Klasik skoru iki hazır (ek eğitim gerektirmeyen) modelle karşılaştırır:

| Model | Ne yapar |
|---|---|
| **NIMA** (Google, AVA veri seti) | Bir fotoğrafa insanların vereceği estetik puanı (1–10) tahmin eder. |
| **CLIP** ViT-L/14 (OpenAI) | Görüntüyü cümlelerle karşılaştırır: *"a cinematic film still"* mi *"a photo taken with a smartphone"* mı? Sonuç: sinematik olma olasılığı (0–100). Aynı yolla karenin animasyon mu canlı çekim mi olduğunu da tahmin eder. |

İki model de görüntüyü kare olarak gördüğünden en-boy oranını bilmez; siyah bantlar da önceden kesilir. Bu yüzden klasik yöntem **en-boy hariç** hâliyle de raporlanır.

### Kurulum ve çalıştırma

Derin öğrenme paketleri büyük olduğu için (PyTorch vb.) ayrı bir dosyada. Python 3.10+ gerekir:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r requirements-derin.txt
python derin_model.py veri
```

İlk çalıştırmada model ağırlıkları indirilir (~1.9 GB, `~/.cache` içine). Mac'te Apple GPU (MPS), varsa NVIDIA GPU kullanılır.

### Sonuçlar

Asıl karşılaştırma **canlı çekim film kareleri (60) vs. telefon fotoğrafları (23)**. Animasyonlar adil olmadığı için ayrı tutulur. AUC: rastgele bir film karesinin rastgele bir telefon fotoğrafından yüksek puan alma olasılığı (0.5 = yazı tura, 1.0 = kusursuz).

| Yöntem | Film ort. | Telefon ort. | AUC | Dengeli doğruluk |
|---|---|---|---|---|
| Klasik (6 ölçüt) | 53.7 | 37.0 | 0.91 | %85 |
| Klasik (en-boy hariç) | 46.0 | 43.5 | 0.59 | %54 |
| NIMA (estetik, 1–10) | 4.86 | 4.74 | 0.60 | %60 |
| CLIP (zero-shot) | 98.9 | 11.0 | **1.00** | **%100** |

**Yorum**
- Klasik yöntemin başarısının çoğu **en-boy oranından** geliyor; o çıkarılınca NIMA ile aynı seviyeye düşüyor.
- **NIMA** "güzel fotoğraf" ölçüyor, "sinematik" değil; iki sınıfı zayıf ayırıyor.
- **CLIP** iki sınıfı kusursuz ayırıyor. Ancak dikkat: CLIP internetteki milyonlarca film karesiyle eğitildi, bu ünlü filmleri büyük olasılıkla daha önce görmüş olabilir. Ayrıca telefon fotoğrafları kişisel ve sıradan konular içeriyor; CLIP "konudan" da ayırıyor olabilir.
- Yöntemler arası sıra korelasyonu (Spearman) düşük: klasik–CLIP 0.33, klasik–NIMA 0.06. Üç yöntem farklı şeyleri ölçüyor.
- **Animasyon tespiti:** CLIP 146 görüntünün 132'sini (%90) doğru sınıfladı. Hataların çoğu karakter olmayan çizim manzaralar (Lion King gün doğumu gibi). İlginç not: dosya adına bakıp The Grinch'i animasyon sanmıştık; CLIP onun 2000 yapımı canlı çekim film olduğunu doğru buldu.

---

## 6. Ek testler (`ek_testler.py`)

Yöntemlerin ana veri setinin dışında nasıl davrandığını görmek için ek görüntüler puanlandı (NIMA/CLIP için `derin_model.py` ile aynı ortam gerekir):

```bash
python ek_testler.py veri telefon_yatay oyun tablo film_ek
python ek_testler.py veri tablo --sadece-klasik   # NIMA/CLIP olmadan
```

Yatay telefon fotoğrafları ortadan 16:9'a kırpılır; diğer gruplar kendi oranlarıyla puanlanır. Sonuçlar `ek_testler.csv` dosyasındadır.

| Grup | Adet | Klasik ort. | Klasikte "film" sayılan (≥ 45.5) | NIMA ort. | CLIP ort. | CLIP'te "sinematik" (≥ 50) |
|---|---|---|---|---|---|---|
| Yatay telefon (16:9) | 13 | 51.2 | 10/13 | 4.83 | 33.9 | 4/13 |
| Tablo | 8 | 42.7 | 3/8 | 5.12 | 89.0 | 8/8 |
| Oyun / dijital sanat | 2 | 54.9 | 2/2 | 6.08 | 98.8 | 2/2 |
| Ek film kareleri | 3 | 47.8 | 1/3 | 5.17 | 99.6 | 3/3 |

**Yorum**
- Telefon fotoğrafı yatay çekilip 16:9'a kırpılınca klasik skor onu çoğunlukla film sanıyor (10/13). Bu, klasik yöntemin en-boy oranına fazla bağlı olduğunu doğruluyor. CLIP ise bu fotoğrafların çoğunu hâlâ telefon fotoğrafı olarak tanıyor (4/13).
- CLIP tabloların hepsine yüksek "sinematik" puan veriyor: "sinematik" kavramını "sanatsal / özenli görüntü" olarak genelliyor.

---

## 7. Sık karşılaşılan sorunlar

| Sorun | Çözüm |
|---|---|
| `ModuleNotFoundError: No module named 'cv2'` | `python3 -m pip install -r requirements.txt` komutunu çalıştır; sanal ortam kullanıyorsan aktif olduğundan emin ol. |
| `streamlit: command not found` | `streamlit run` yerine `python3 -m streamlit run uygulama.py` kullan. |
| `Goruntu bulunamadi!` | Komutu proje klasöründen çalıştırdığından ve `veri/film`, `veri/telefon` klasörlerinin var olduğundan emin ol. |
| Arayüzde "Görüntü okunamadı" | Dosya muhtemelen HEIC; JPG'ye çevirip tekrar yükle. |
| Windows'ta `python3` bulunamıyor | `python` yaz. |
