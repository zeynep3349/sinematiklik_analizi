"""
Sinematiklik Skoru - Sayisal Goruntu Isleme Odevi
Kullanim:  python sinematiklik.py veri/
  veri/film/    -> film kareleri
  veri/telefon/ -> siradan telefon fotograflari
Cikti: sonuclar.csv + sonuc_grafik.png
"""
import sys, os, csv, glob
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def clamp01(x):
    return float(max(0.0, min(1.0, x)))


# 1) EN-BOY ORANI: sinema 1.85:1 veya 2.39:1, telefon 4:3 / 16:9
def en_boy_puani(img):
    h, w = img.shape[:2]
    oran = w / h
    # Ust/alt siyah bant (letterbox) varsa gercek goruntu oranini bul
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    satir_ort = gri.mean(axis=1)
    dolu = np.where(satir_ort > 15)[0]
    if len(dolu) > 0:
        oran = w / (dolu[-1] - dolu[0] + 1)
    # 4:3 (1.33) -> 0 puan, sinema standardi 1.85 ve ustu (2.39 dahil) -> 1 puan
    return clamp01((oran - 1.33) / (1.85 - 1.33)), oran


# 2) ALAN DERINLIGI (LAPLACIAN): merkez keskin, kenarlar bulanik mi?
#    Laplacian = ikinci turev; keskin bolgede varyansi yuksek, bulanik bolgede dusuk.
def alan_derinligi_puani(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gri = cv2.resize(gri, (600, int(600 * gri.shape[0] / gri.shape[1])))
    h, w = gri.shape
    lap = cv2.Laplacian(gri, cv2.CV_64F)
    merkez = lap[h // 4: 3 * h // 4, w // 4: 3 * w // 4].var()
    kenar_maske = np.ones_like(lap, dtype=bool)
    kenar_maske[h // 4: 3 * h // 4, w // 4: 3 * w // 4] = False
    kenar = lap[kenar_maske].var()
    fark = merkez / (kenar + 1e-6)       # >1 ise arka plan daha bulanik
    return clamp01(np.log2(fark + 1e-6) / 3), fark   # 8 kat fark -> 1 puan


# 3) ISIK (OTSU): Sinema karesinde isik/golge net ayrilir (low-key).
#    Otsu'nun ayrilma puani = sigma_b^2 / sigma_toplam^2 (0..1). Yuksekse figur-zemin ayrimi guclu.
def isik_puani(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    esik, _ = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    g = gri.astype(float)
    w0, w1 = (g <= esik).mean(), (g > esik).mean()
    if w0 == 0 or w1 == 0 or g.var() < 1e-6:
        return 0.0, esik
    m0, m1 = g[g <= esik].mean(), g[g > esik].mean()
    ayrilma = w0 * w1 * (m0 - m1) ** 2 / g.var()      # slayttaki puan, normalize
    p5, p95 = np.percentile(gri, [5, 95])
    aralik = (p95 - p5) / 255                          # tonal aralik
    return clamp01(0.6 * ayrilma / 0.9 + 0.4 * aralik / 0.8), esik


# 4) RENK PALETI: k-means ile 5 ana renk; teal-orange ayrimi + uyum
def renk_puani(img):
    kucuk = cv2.resize(img, (150, 100)).reshape(-1, 3).astype(np.float32)
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, etiket, merkez = cv2.kmeans(kucuk, 5, None, kriter, 3, cv2.KMEANS_PP_CENTERS)
    lab = cv2.cvtColor(kucuk.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_BGR2LAB)[0].astype(float)
    a, b = lab[:, 1] - 128, lab[:, 2] - 128
    L = lab[:, 0]
    # Teal-orange: golgeler mavi-yesile (b<0), aydinliklar turuncuya (b>0) kayiyor mu
    golge_b = b[L < np.percentile(L, 30)].mean()
    isik_b = b[L > np.percentile(L, 70)].mean()
    teal_orange = clamp01((isik_b - golge_b) / 25)
    # Doygunluk orta seviyede mi (asiri doygun = telefon filtresi)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    doy = hsv[:, :, 1].mean() / 255
    doy_puan = clamp01(1 - abs(doy - 0.35) / 0.35)
    return clamp01(0.6 * teal_orange + 0.4 * doy_puan), merkez.astype(int)


# 5) VINYET: kenarlar merkezden karanlik mi?
def vinyet_puani(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float)
    h, w = gri.shape
    merkez = gri[h // 3: 2 * h // 3, w // 3: 2 * w // 3].mean()
    koseler = np.mean([gri[:h // 6, :w // 6].mean(), gri[:h // 6, -w // 6:].mean(),
                       gri[-h // 6:, :w // 6].mean(), gri[-h // 6:, -w // 6:].mean()])
    return clamp01((merkez - koseler) / 60)


# 6) KOMPOZISYON (CANNY + OTSU): Ilgi bolgesi ucte bir cizgilerine yakin mi?
#    Gauss ile yumusat -> Canny kenarlari -> kenar yogunluk haritasi -> Otsu ile "ilgi bolgesi" -> agirlik merkezi
def kompozisyon_puani(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gri = cv2.resize(gri, (600, int(600 * gri.shape[0] / gri.shape[1])))
    h, w = gri.shape
    kenar = cv2.Canny(cv2.GaussianBlur(gri, (5, 5), 1.4), 50, 150)
    if (kenar > 0).mean() < 0.001:                     # neredeyse hic kenar yok (duz duvar)
        return 0.0
    yogunluk = cv2.GaussianBlur(kenar.astype(np.float32), (0, 0), w / 20)
    yogunluk = cv2.normalize(yogunluk, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, ilgi = cv2.threshold(yogunluk, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.moments(ilgi, binaryImage=True)
    if m["m00"] == 0:
        return 0.0
    cx, cy = m["m10"] / m["m00"] / w, m["m01"] / m["m00"] / h
    # En yakin ucte bir kesisim noktasina uzaklik
    d = min(np.hypot(cx - x, cy - y) for x in (1 / 3, 2 / 3) for y in (1 / 3, 2 / 3))
    return clamp01(1 - d / 0.25)


AGIRLIK = {"en_boy": 0.15, "alan_derinligi": 0.20, "isik": 0.20, "renk": 0.15,
           "vinyet": 0.10, "kompozisyon": 0.20}


def sinematiklik(yol):
    img = cv2.imread(yol)
    if img is None:
        return None
    return sinematiklik_img(img)


def siyah_bant_kes(img):
    """Ust/alt siyah bantlari (letterbox) kesip sadece goruntunun kendisini dondurur."""
    satir_ort = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean(axis=1)
    dolu = np.where(satir_ort > 15)[0]
    if len(dolu) > 10:
        img = img[dolu[0]:dolu[-1] + 1]
    return img


def sinematiklik_img(img):
    p = {}
    p["en_boy"], _ = en_boy_puani(img)
    # Siyah bantlari kes, diger olcumler sadece goruntunun kendisinde yapilsin
    img = siyah_bant_kes(img)
    p["alan_derinligi"], _ = alan_derinligi_puani(img)
    p["isik"], _ = isik_puani(img)
    p["renk"], _ = renk_puani(img)
    p["vinyet"] = vinyet_puani(img)
    p["kompozisyon"] = kompozisyon_puani(img)
    skor = 100 * sum(AGIRLIK[k] * p[k] for k in AGIRLIK)
    return skor, p


def main(klasor):
    satirlar = []
    for sinif in ["film", "telefon"]:
        for yol in sorted(glob.glob(os.path.join(klasor, sinif, "*"))):
            r = sinematiklik(yol)
            if r is None:
                continue
            skor, p = r
            satirlar.append([os.path.basename(yol), sinif, round(skor, 1)] + [round(p[k], 2) for k in AGIRLIK])
            print(f"{sinif:8s} {os.path.basename(yol):30s} skor={skor:5.1f}")

    if not satirlar:
        print(f"Goruntu bulunamadi! '{klasor}/film' ve '{klasor}/telefon' klasorlerini kontrol et.")
        return

    with open("sonuclar.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["dosya", "sinif", "skor"] + list(AGIRLIK)] + satirlar)

    film = [s[2] for s in satirlar if s[1] == "film"]
    tel = [s[2] for s in satirlar if s[1] == "telefon"]
    if film and tel:
        esik = (np.mean(film) + np.mean(tel)) / 2
        dogru = sum(s >= esik for s in film) + sum(s < esik for s in tel)
        print(f"\nFilm ort: {np.mean(film):.1f} | Telefon ort: {np.mean(tel):.1f}")
        print(f"Esik {esik:.1f} ile dogruluk: {100 * dogru / (len(film) + len(tel)):.0f}%")
        plt.figure(figsize=(6, 4))
        plt.boxplot([film, tel])
        plt.xticks([1, 2], ["Film kareleri", "Telefon fotograflari"])
        plt.ylabel("Sinematiklik skoru (0-100)")
        plt.title("Sinematiklik skoru karsilastirmasi")
        plt.tight_layout()
        plt.savefig("sonuc_grafik.png", dpi=150)
        print("sonuclar.csv ve sonuc_grafik.png kaydedildi.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "veri")
