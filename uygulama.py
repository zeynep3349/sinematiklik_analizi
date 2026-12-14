"""
Sinematiklik Olcer - basit uygulama
Kurulum:  python3 -m pip install streamlit
Calistir: python3 -m streamlit run uygulama.py
(sinematiklik.py ayni klasorde olmali)
"""
import cv2
import numpy as np
import streamlit as st
import sinematiklik as s

st.set_page_config(page_title="Sinematiklik Olcer", page_icon="🎬", layout="wide")
st.title("🎬 Sinematiklik Ölçer")
st.caption("Bir görüntü yükle, ne kadar sinematik olduğunu ve her ölçütün nasıl çalıştığını gör.")

ISIMLER = {
    "en_boy": "📐 En-boy oranı",
    "alan_derinligi": "🔍 Alan derinliği (Laplacian)",
    "isik": "💡 Işık (Otsu)",
    "renk": "🎨 Renk paleti",
    "vinyet": "🌑 Vinyet",
    "kompozisyon": "🧭 Kompozisyon (Canny + Otsu)",
}


# ---------- Filtre gorsellestirmeleri ----------
def f_laplacian(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gri, cv2.CV_64F))
    lap = cv2.GaussianBlur(lap, (0, 0), 3)                     # keskinlik haritasi
    lap = cv2.normalize(lap, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(lap, cv2.COLORMAP_INFERNO), "Parlak = keskin bölge, koyu = bulanık bölge."


def f_otsu(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    esik, ikili = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return cv2.cvtColor(ikili, cv2.COLOR_GRAY2BGR), f"Otsu eşiği = {int(esik)}. Beyaz = ışık, siyah = gölge."


def f_canny(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    kenar = cv2.Canny(cv2.GaussianBlur(gri, (5, 5), 1.4), 50, 150)
    return cv2.cvtColor(kenar, cv2.COLOR_GRAY2BGR), "Gauss ile yumuşatıldıktan sonra Canny kenarları."


def f_kompozisyon(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gri.shape
    kenar = cv2.Canny(cv2.GaussianBlur(gri, (5, 5), 1.4), 50, 150)
    yog = cv2.GaussianBlur(kenar.astype(np.float32), (0, 0), w / 20)
    yog = cv2.normalize(yog, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, ilgi = cv2.threshold(yog, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cikti = img.copy()
    yesil = np.zeros_like(img)
    yesil[:, :, 1] = ilgi
    cikti = cv2.addWeighted(cikti, 1.0, yesil, 0.35, 0)
    t = max(2, w // 400)
    for x in (w // 3, 2 * w // 3):
        cv2.line(cikti, (x, 0), (x, h), (255, 255, 255), t)
    for y in (h // 3, 2 * h // 3):
        cv2.line(cikti, (0, y), (w, y), (255, 255, 255), t)
    m = cv2.moments(ilgi, binaryImage=True)
    if m["m00"] > 0:
        cx, cy = int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])
        cv2.circle(cikti, (cx, cy), max(8, w // 60), (0, 0, 255), -1)
    return cikti, "Yeşil = ilgi bölgesi, kırmızı nokta = merkezi, beyaz çizgiler = üçte bir ızgarası."


def f_renk(img):
    kucuk = cv2.resize(img, (150, 100)).reshape(-1, 3).astype(np.float32)
    kriter = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, etiket, merkez = cv2.kmeans(kucuk, 5, None, kriter, 3, cv2.KMEANS_PP_CENTERS)
    oran = np.bincount(etiket.flatten(), minlength=5) / len(etiket)
    sira = np.argsort(-oran)
    h, w = img.shape[:2]
    serit_h = max(40, h // 6)
    serit = np.zeros((serit_h, w, 3), np.uint8)
    x = 0
    for i in sira:
        g = int(round(oran[i] * w))
        serit[:, x:x + g] = merkez[i]
        x += g
    serit[:, x:] = merkez[sira[-1]]
    return np.vstack([img, serit]), "Alttaki şerit: k-means ile bulunan 5 ana renk (genişlik = oran)."


def f_vinyet(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gri.shape
    k = max(3, (min(h, w) // 8) | 1)
    bulanik = cv2.GaussianBlur(gri, (k, k), 0)              # genel isik dagilimi
    renkli = cv2.applyColorMap(bulanik, cv2.COLORMAP_JET)
    return renkli, "Isı haritası: kırmızı = aydınlık, mavi = karanlık. Köşeler maviyse vinyet var."


FILTRELER = {
    "Orijinal": None,
    "Laplacian (alan derinliği)": f_laplacian,
    "Otsu eşikleme (ışık)": f_otsu,
    "Canny kenarları": f_canny,
    "Kompozisyon (üçte bir)": f_kompozisyon,
    "Renk paleti (k-means)": f_renk,
    "Vinyet (ışık haritası)": f_vinyet,
}

# ---------- Arayuz ----------
dosya = st.file_uploader("Görüntü seç (JPG / PNG)", type=["jpg", "jpeg", "png"])
if dosya is None:
    st.info("Başlamak için bir film karesi ya da telefon fotoğrafı yükle.")
    st.stop()

img = cv2.imdecode(np.frombuffer(dosya.read(), np.uint8), cv2.IMREAD_COLOR)
if img is None:
    st.error("Görüntü okunamadı. HEIC ise önce JPG'ye çevir.")
    st.stop()

# Cok buyuk goruntuleri kucult (hiz icin)
if img.shape[1] > 1600:
    img = cv2.resize(img, (1600, int(1600 * img.shape[0] / img.shape[1])))

skor, puanlar = s.sinematiklik_img(img)

sol, sag = st.columns([2, 1])
with sag:
    st.metric("Sinematiklik skoru", f"{skor:.0f} / 100")
    if skor >= 60:
        st.success("🎬 Çok sinematik!")
    elif skor >= 44:
        st.warning("🎞️ Biraz sinematik")
    else:
        st.error("📱 Sıradan fotoğraf")
    st.write("**Ölçütler**")
    for k, ad in ISIMLER.items():
        st.write(f"{ad}: **{puanlar[k]:.2f}**  (ağırlık {s.AGIRLIK[k]:.2f})")
        st.progress(float(puanlar[k]))

with sol:
    secim = st.radio("Filtre seç", list(FILTRELER.keys()), horizontal=True)
    if FILTRELER[secim] is None:
        st.image(img, channels="BGR")
    else:
        cikti, aciklama = FILTRELER[secim](img)
        st.image(cikti, channels="BGR")
        st.caption(aciklama)
