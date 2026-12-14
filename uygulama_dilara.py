"""Çalıştırma: python -m streamlit run uygulama_dilara.py"""
from pathlib import Path
import base64
import warnings
import cv2
import numpy as np
import streamlit as st
import sinematiklik as s
from renk_paleti_dilara import palet_cikar, kartela_png

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Sinematikölçer", page_icon="🎞️", layout="wide")
st.markdown("""<style>
.stApp {background:radial-gradient(ellipse at 30% 0%,#142a472e,transparent 65%),#070d18;color:#edf3ff}
.block-container {max-width:1420px;padding:2rem 3rem 3rem}
h1,h2,h3 {color:#edf3ff!important;letter-spacing:-.04em}
[data-testid="stHeader"] {background:transparent}
.site-nav {display:flex;align-items:center;justify-content:space-between;padding:0 4px 26px;color:#a6b8d0;font-size:.68rem;letter-spacing:.18em}
.nav-brand {display:flex;align-items:center;gap:12px;color:#d8e8fa;font-weight:650}
.brand-mark {display:inline-flex;align-items:center;justify-content:center;width:28px;height:28px;border:1px solid #6ba8e884;border-radius:8px;font-size:18px;color:#9fd1ff;letter-spacing:0}
.nav-status {display:flex;align-items:center;gap:8px}
.status-dot {width:5px;height:5px;background:#85c7ff;border-radius:50%;box-shadow:0 0 10px #8cccff}
.st-key-stage {position:relative;isolation:isolate;overflow:hidden;padding:0 56px!important;border:1px solid #537aab42;border-radius:28px;background:#0b1729;box-shadow:0 25px 90px #0004}
.st-key-stage [data-testid="stHorizontalBlock"] {display:grid!important;grid-template-columns:minmax(0,1.2fr) minmax(0,1fr);gap:48px!important;align-items:center!important;height:auto!important}
.st-key-stage [data-testid="stColumn"] {display:flex!important;flex-direction:column;justify-content:center!important;align-self:center!important;min-width:0!important;min-height:0!important;width:100%!important;height:auto!important;margin:0!important;padding:0!important;box-sizing:border-box;flex:none!important}
.st-key-stage .st-key-upload-panel {width:100%;height:auto!important;box-sizing:border-box;margin-block:0!important}
.st-key-stage [data-testid="stColumn"] > div {height:auto!important;min-height:0!important;flex:none!important;justify-content:flex-start!important}
.st-key-stage::before {content:"";position:absolute;inset:0;z-index:-2;background-size:cover;background-position:center;opacity:.6}
.st-key-stage::after {content:"";pointer-events:none;position:absolute;inset:-10%;z-index:-1;background:linear-gradient(90deg,#b1d9ff08,#91caff38);clip-path:polygon(78% 51%,0 22%,0 92%);transform-origin:78% 51%;animation:beam-breathe 9s ease-in-out infinite alternate;mix-blend-mode:screen}
.cinema-scene {position:relative;min-height:450px;display:flex;flex-direction:column;justify-content:center;align-items:flex-start;padding:10px 0 20px;animation:scene-enter 1.1s ease both}
.scene-kicker {display:flex;gap:10px;align-items:center;font-size:.65rem;letter-spacing:.22em;color:#a8d4ff;margin-bottom:24px}
.cinema-scene h1 {font-family:Georgia,'Times New Roman',serif;font-size:clamp(3.3rem,6vw,5.6rem)!important;font-weight:400!important;line-height:.98;letter-spacing:-.065em!important;margin:0;padding:0 0 20px;color:#f0f6ff!important;text-shadow:0 0 36px #9bcdff33}
.cinema-scene h1 span {display:block;color:#add6ff;font-style:italic}
.scene-copy {color:#c1d0e2;font-size:1rem;line-height:1.7;margin:0}
.scene-foot {display:flex;gap:18px;color:#89a6c6;font-size:.66rem;letter-spacing:.1em;margin-top:36px}
.scene-foot span+span {border-left:1px solid #58729166;padding-left:18px}
.dust {position:absolute;inset:0;pointer-events:none;overflow:hidden}
.dust i {position:absolute;bottom:8%;width:2px;height:2px;border-radius:50%;background:#d5ebff;box-shadow:0 0 6px #b8dcff;opacity:0;animation:dust-drift 14s linear infinite}
.dust i:nth-child(1){left:12%;animation-delay:-2s}.dust i:nth-child(2){left:32%;animation-delay:-7s}.dust i:nth-child(3){left:57%;animation-delay:-4s}.dust i:nth-child(4){left:77%;animation-delay:-10s}.dust i:nth-child(5){left:44%;animation-delay:-12s}.dust i:nth-child(6){left:65%;animation-delay:-1s}
.st-key-upload-panel {min-height:420px;background:linear-gradient(150deg,#18283ccb,#0c192be8);border:1px solid #7aa7d744!important;border-radius:22px;padding:28px!important;box-shadow:0 14px 45px #0003;animation:none}
.upload-eyebrow {font-size:.61rem;letter-spacing:.18em;color:#90b7e0;margin-bottom:10px}
.st-key-upload-panel h3 {font-size:1.65rem!important;font-weight:550;letter-spacing:-.04em}
.st-key-upload-panel [data-testid="stCaptionContainer"] {color:#a4b7d0;font-size:.82rem}
.st-key-upload-panel [data-testid="stFileUploaderDropzone"] {min-height:160px;background:#0b152575;border:1px dashed #83b8ee66;border-radius:14px;transition:background .25s,border-color .25s,box-shadow .25s}
.st-key-upload-panel [data-testid="stFileUploaderDropzone"]:hover {background:#192e4977;border-color:#a7d6ff;box-shadow:0 0 25px #79b8ff12}
.st-key-upload-panel [data-testid="stExpander"] {border-color:#58769744;background:#09142444;border-radius:12px}
.feature-grid {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-top:24px}
.feature {padding:24px;border:1px solid #26394f88;border-radius:18px;background:linear-gradient(135deg,#101e2c88,#0a142088);transition:transform .25s,border-color .25s;animation:scene-enter .9s .25s ease both}
.feature:nth-child(2){animation-delay:.35s}.feature:nth-child(3){animation-delay:.45s}
.feature:hover {transform:translateY(-4px);border-color:#6390c177}
.feature-icon {height:28px;display:flex;align-items:center;margin-bottom:18px}
.swatches {display:flex;gap:4px}.swatches i {width:17px;height:22px;border-radius:4px;background:#294764}.swatches i:nth-child(2){background:#628aa4}.swatches i:nth-child(3){background:#afd0d9}.swatches i:nth-child(4){background:#d8bba0}.swatches i:nth-child(5){background:#8b604d}
.light-bars {display:flex;align-items:center;gap:4px;height:28px}.light-bars i {width:4px;border-radius:3px;background:#8bbbee;height:12px;animation:bars-breathe 3s ease-in-out infinite alternate}.light-bars i:nth-child(2){height:21px;animation-delay:-.7s}.light-bars i:nth-child(3){height:28px;animation-delay:-1.4s}.light-bars i:nth-child(4){height:18px;animation-delay:-2s}.light-bars i:nth-child(5){height:10px;animation-delay:-.4s}
.frame-icon {width:43px;height:28px;border:1px solid #88aed4;border-radius:3px;background:linear-gradient(90deg,transparent 32%,#88aed466 33%,transparent 34%,transparent 65%,#88aed466 66%,transparent 67%),linear-gradient(transparent 32%,#88aed466 33%,transparent 34%,transparent 65%,#88aed466 66%,transparent 67%)}
.feature h4 {font-size:.95rem;font-weight:550;color:#deebfa;margin:0 0 8px;letter-spacing:-.015em}
.feature p {font-size:.82rem;line-height:1.6;color:#91a6c0;margin:0}
.quiet-footer {margin-top:22px;text-align:center;font-size:.66rem;color:#607895;letter-spacing:.06em}
[data-testid="stMetric"] {background:#101e32;border:1px solid #273e5c;border-radius:16px;padding:18px}
[data-testid="stMetricValue"] {color:#91c9ff}
@keyframes scene-enter {from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:translateY(0)}}
@keyframes beam-breathe {from{opacity:.2;transform:rotate(-1.5deg)}to{opacity:.65;transform:rotate(1.5deg)}}
@keyframes dust-drift {0%{opacity:0;transform:translate(0,0)}20%{opacity:.45}80%{opacity:.3}100%{opacity:0;transform:translate(-40px,-320px)}}
@keyframes bars-breathe {from{opacity:.45;transform:scaleY(.7)}to{opacity:1;transform:scaleY(1)}}
@media(max-width:1000px){.block-container{padding:1.5rem}.st-key-stage{padding:0 36px!important}.st-key-stage .st-key-upload-panel{margin-block:0!important}.st-key-upload-panel{padding:20px!important}.cinema-scene h1{font-size:4.3rem!important}.scene-foot{gap:10px;font-size:.58rem}}
@media(max-width:640px){.st-key-stage [data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1fr);gap:24px!important}.block-container{padding:1rem}.site-nav{font-size:.57rem;letter-spacing:.09em;padding-bottom:18px}.nav-status{display:none}.st-key-stage{padding:0 24px!important;border-radius:22px}.st-key-stage .st-key-upload-panel{margin-block:0!important}.st-key-stage::before{background-position:65% center;opacity:.45}.cinema-scene{min-height:330px;padding:5px 0 20px}.cinema-scene h1{font-size:clamp(2.8rem,13vw,4.3rem)!important}.scene-kicker{margin-bottom:18px;font-size:.58rem}.scene-copy{font-size:.88rem}.scene-foot{margin-top:24px}.st-key-upload-panel{min-height:0;padding:20px!important}.feature-grid{grid-template-columns:1fr;gap:10px;margin-top:16px}.feature{padding:20px;display:grid;grid-template-columns:70px 1fr;align-items:center;column-gap:12px}.feature-icon{grid-row:1/3;margin:0}.feature h4{margin-bottom:4px}.quiet-footer{font-size:.58rem}}
@supports (background: -webkit-named-image(i)){@media(min-width:641px){.st-key-stage .st-key-upload-panel{position:relative;top:50px}}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}

[role="dialog"] {width:min(880px,calc(100vw - 32px))!important;max-width:880px!important;max-height:92dvh!important;overflow-y:auto!important;background:linear-gradient(145deg,#132238,#0a1322)!important;border:1px solid #6089b95c!important;border-radius:24px!important;box-shadow:0 30px 110px #0009!important}
[role="dialog"] h2 {font-size:1.3rem!important}
[role="dialog"] h3 {font-size:1rem!important;margin:0 0 8px!important}
[role="dialog"] [data-testid="stMetric"] {padding:10px 16px;background:#0b1728;border-radius:12px}
[role="dialog"] [data-testid="stMetricValue"] {font-size:1.8rem!important}
[role="dialog"] [data-testid="stCaptionContainer"] {color:#a3bad6;font-size:.78rem}
[role="dialog"] [data-testid="stImage"] {display:flex;justify-content:center}
[role="dialog"] [data-testid="stImage"] img {border-radius:10px;object-fit:contain}
[role="dialog"] hr {margin:12px 0!important;border-color:#37527277}
[data-testid="stDialog"] > div {backdrop-filter:none}
@media(max-width:640px){[role="dialog"]{width:calc(100vw - 20px)!important;max-height:94dvh!important;border-radius:18px!important}}

.palette-strip {height:22px;display:flex;overflow:hidden;border-radius:8px;margin:4px 0 14px;border:1px solid #7697c044}
.palette-grid {display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin-bottom:12px}
.palette-card {border:1px solid #54739a55;border-radius:10px;overflow:hidden;background:#0b1728}
.palette-chip {height:45px}
.palette-detail {padding:8px 10px}
.palette-hex {display:flex;justify-content:space-between;gap:6px;align-items:center;font:600 .78rem ui-monospace,monospace;color:#edf5ff}
.palette-share {font-size:.7rem;font-weight:400;color:#a8c5e8}
.palette-rgb {font:.65rem ui-monospace,monospace;color:#99b1cf;margin-top:5px}
@media(max-width:640px){.palette-grid{grid-template-columns:repeat(2,minmax(0,1fr))}.palette-chip{height:40px}}

/* Telefon ve küçük tablet görünümü. Masaüstü yerleşimini korur. */
@media(max-width:768px){
  .block-container{padding:1.25rem max(12px,env(safe-area-inset-right)) calc(1.5rem + env(safe-area-inset-bottom)) max(12px,env(safe-area-inset-left))!important;min-width:0}
  .site-nav{padding:0 2px 16px;font-size:.6rem;letter-spacing:.08em}.nav-status{display:none}.nav-brand{gap:9px}.brand-mark{width:25px;height:25px}
  .st-key-stage{padding:0 16px!important;border-radius:20px;box-shadow:0 14px 40px #0003}
  .st-key-stage [data-testid="stHorizontalBlock"]{grid-template-columns:minmax(0,1fr)!important;gap:12px!important}
  .st-key-stage [data-testid="stColumn"]{min-width:0!important;max-width:100%!important}
  .st-key-stage [data-testid="stElementContainer"]:has(.stage-spacer){display:none!important}
  .stage-spacer{display:none!important;height:0!important;min-height:0!important}
  .st-key-stage::before{background-position:68% top;opacity:.45}
  .cinema-scene{min-height:205px;padding:18px 2px 8px;animation:none}
  .scene-kicker{font-size:.55rem;letter-spacing:.16em;margin-bottom:12px}
  .cinema-scene h1{font-size:clamp(2.7rem,12vw,3.65rem)!important;line-height:1!important;padding-bottom:10px;max-width:100%;overflow-wrap:normal}
  .scene-copy{font-size:.85rem;line-height:1.45;margin:0!important}.scene-foot{margin-top:14px;gap:12px;font-size:.56rem}
  .scene-foot span+span{padding-left:12px}
  .dust i,.light-bars i{animation:none}.dust i{opacity:.2}
  .st-key-stage .st-key-upload-panel{top:0!important;min-height:0!important;padding:16px!important;border-radius:16px;margin:0 0 16px!important}
  .upload-eyebrow{font-size:.56rem;letter-spacing:.12em;margin-bottom:5px}
  .st-key-upload-panel h3{font-size:1.35rem!important;line-height:1.2!important}
  .st-key-upload-panel [data-testid="stCaptionContainer"]{font-size:.8rem;line-height:1.4}
  .st-key-upload-panel [data-testid="stFileUploaderDropzone"]{display:flex;flex-direction:column;align-items:stretch;min-height:115px;padding:12px;gap:8px}
  .st-key-upload-panel [data-testid="stFileUploaderDropzone"] button{width:100%;min-height:44px}
  .st-key-upload-panel [data-testid="stFileUploader"]{min-width:0;max-width:100%}
  .st-key-upload-panel button,[role="dialog"] button{min-height:44px}
  .st-key-upload-panel input,[role="dialog"] input{font-size:16px!important}
  .feature-grid{grid-template-columns:1fr;gap:10px;margin-top:16px}
  .feature{padding:16px;display:grid;grid-template-columns:64px minmax(0,1fr);column-gap:12px;align-items:center;animation:none}
  .feature:hover{transform:none}.feature-icon{grid-row:1/3;margin:0}.feature h4{font-size:.9rem;margin-bottom:4px}.feature p{font-size:.78rem;line-height:1.45}
  .quiet-footer{font-size:.58rem;line-height:1.6;letter-spacing:.03em;margin-top:16px}
  [role="dialog"]{width:calc(100vw - 16px)!important;max-width:calc(100vw - 16px)!important;max-height:calc(100dvh - 16px)!important;margin:8px!important;border-radius:16px!important;overscroll-behavior:contain;-webkit-overflow-scrolling:touch}
  [role="dialog"] [data-testid="stVerticalBlock"]{gap:.65rem}
  .st-key-result-summary [data-testid="stHorizontalBlock"]{display:flex!important;flex-direction:column-reverse;gap:12px!important}
  .st-key-result-summary [data-testid="stColumn"]{width:100%!important;min-width:0!important;flex:none!important}
  .st-key-result-summary [data-testid="stMarkdownContainer"] p{font-size:.86rem;line-height:1.45}
  [role="dialog"] [data-testid="stMetric"]{padding:9px 12px}
  [role="dialog"] [data-testid="stMetricValue"]{font-size:1.6rem!important}
  [role="dialog"] [data-testid="stImage"]{max-width:100%}
  [role="dialog"] [data-testid="stImage"] img{max-width:100%!important;height:auto!important}
  .palette-grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}.palette-chip{height:40px}.palette-detail{padding:8px}
  .palette-hex{font-size:.72rem;gap:4px}.palette-share{font-size:.64rem}.palette-rgb{font-size:.61rem;overflow-wrap:anywhere}
  .palette-strip{height:20px;margin-bottom:10px}
  .st-key-sonuc_kapat{position:sticky;bottom:0;z-index:3;background:#0d1829;padding-top:8px}
}
@media(max-width:360px){
  .st-key-stage{padding:0 12px!important}.st-key-stage .st-key-upload-panel{padding:12px!important}
  .cinema-scene h1{font-size:2.65rem!important}.palette-hex{font-size:.67rem}.palette-share{font-size:.6rem}
}
</style>""", unsafe_allow_html=True)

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


def f_vinyet(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gri.shape
    k = max(3, (min(h, w) // 8) | 1)
    bulanik = cv2.GaussianBlur(gri, (k, k), 0)              # genel isik dagilimi
    renkli = cv2.applyColorMap(bulanik, cv2.COLORMAP_JET)
    return renkli, "Isı haritası: kırmızı = aydınlık, mavi = karanlık. Köşeler maviyse vinyet var."

@st.cache_data(show_spinner=False, max_entries=16, ttl=3600)
def hesapla(veri):
    img = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Görüntü okunamadı. JPG veya PNG dosyası seç.")
    if min(img.shape[:2]) < 32:
        raise ValueError("Analiz için görüntünün iki kenarı da en az 32 piksel olmalı.")
    if max(img.shape[:2]) > 1600:
        oran = 1600 / max(img.shape[:2])
        img = cv2.resize(img, (max(1, round(img.shape[1]*oran)), max(1, round(img.shape[0]*oran))))
    if min(img.shape[:2]) < 32:
        raise ValueError("Bu görüntü analiz için fazla ince. Daha dengeli bir kadraj seç.")
    cv2.setRNGSeed(42)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        skor, puanlar = s.sinematiklik_img(img)
    return img, skor, puanlar

ISIMLER = {
    "en_boy": "Kadraj oranı", "alan_derinligi": "Keskinlik dağılımı",
    "isik": "Işık ve tonlar", "renk": "Renk ilişkileri",
    "vinyet": "Merkez–köşe parlaklığı", "kompozisyon": "Üçte bir yerleşimi",
}
HARITALAR = {
    "Renk paleti": (None, "Renk paleti"),
    "Keskinlik": (f_laplacian, "Keskinlik"),
    "Işık ve gölge": (f_otsu, "Işık ve gölge"),
    "Kenarlar": (f_canny, "Kenarlar"),
    "Kompozisyon": (f_kompozisyon, "Kompozisyon"),
    "Parlaklık dağılımı": (f_vinyet, "Parlaklık dağılımı"),
}


def ornek_temizle():
    st.session_state.pop("ornek_yolu", None)
    st.session_state["sonuc_ac"] = True

def ornek_sec(yol):
    st.session_state["ornek_yolu"] = str(yol)
    st.session_state["sonuc_ac"] = True


def sonucu_kapat():
    st.session_state["sonuc_ac"] = False

def sonucu_ac():
    st.session_state["sonuc_ac"] = True

def kucuk_goruntu(img, genislik=380, yukseklik=170):
    h, w = img.shape[:2]
    oran = min(genislik / w, yukseklik / h, 1.0)
    return cv2.resize(img, (max(1, round(w * oran)), max(1, round(h * oran))), interpolation=cv2.INTER_AREA)

ANALIZ_NOTLARI = {
    "Renk paleti": "Alttaki şerit, fotoğraftaki beş baskın rengi gösterir. Her rengin genişliği görüntüdeki yaklaşık payıdır.",
    "Keskinlik": "Parlak alanlarda daha çok ayrıntı vardır. Koyu alanlar daha az ayrıntı içerir; renkler analiz için eklenir.",
    "Işık ve gölge": "Beyaz alanlar otomatik eşiğin üstündeki açık tonları, siyah alanlar koyu tonları gösterir.",
    "Kenarlar": "Beyaz çizgiler, parlaklığın belirgin değiştiği sınırları ve ayrıntıları gösterir.",
    "Kompozisyon": "Yeşil alan kenar yoğunluğunu, kırmızı nokta merkezini gösterir. Çizgiler üçte bir ızgarasıdır.",
    "Parlaklık dağılımı": "Kırmızı daha aydınlık, mavi daha karanlık bölgeleri gösterir. Bunlar fotoğrafın gerçek renkleri değildir.",
}


@st.cache_data(show_spinner=False, max_entries=16, ttl=3600)
def paleti_hesapla(veri, renk_sayisi, bantlari_cikar):
    tam_goruntu = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_COLOR)
    return palet_cikar(tam_goruntu, renk_sayisi, bantlari_cikar)

def kartelayi_goster(palet):
    renkler = palet["renkler"]
    serit = "".join(f'<span style="flex:{c["oran"]};background:{c["hex"]}" title="{c["hex"]} · %{c["yuzde"]:.1f}"></span>' for c in renkler)
    kartlar = "".join(f'''<div class="palette-card"><div class="palette-chip" style="background:{c['hex']}"></div><div class="palette-detail"><div class="palette-hex">{c['hex']}<span class="palette-share">%{c['yuzde']:.1f}</span></div><div class="palette-rgb">RGB {', '.join(map(str,c['rgb']))}</div></div></div>''' for c in renkler)
    st.markdown(f'<div class="palette-strip" aria-label="Renklerin fotoğraftaki dağılımı">{serit}</div><div class="palette-grid">{kartlar}</div>', unsafe_allow_html=True)
    st.download_button("Kartelayı PNG indir ↓", kartela_png(palet), "renk-kartelasi.png", "image/png", key="kartela_indir", on_click="ignore")

@st.dialog("Karenin analizi", width="large", dismissible=False)
def sonuc_penceresi(img, skor, puanlar, veri):
    with st.container(key="result-summary"):
        sol, sag = st.columns([1, 1.15], gap="large")
        with sol:
            st.subheader("Bu kare bize ne söylüyor?")
            st.write("Genel puan; kadraj, keskinlik, ışık, renk, vinyet ve kompozisyon ölçümlerinin ağırlıklı toplamıdır.")
            en_yuksek = max(puanlar, key=puanlar.get)
            en_dusuk = min(puanlar, key=puanlar.get)
            st.caption(f"En yüksek ölçüt: {ISIMLER[en_yuksek]} · {puanlar[en_yuksek]*100:.0f}/100")
            st.caption(f"En düşük ölçüt: {ISIMLER[en_dusuk]} · {puanlar[en_dusuk]*100:.0f}/100")
            st.caption("Klasik görüntü işleme ile hesaplanır; bir sinematiklik olasılığı değildir.")
        with sag:
            st.metric("Genel puan", f"{skor:.1f} / 100")
            st.image(kucuk_goruntu(img, 390, 165), channels="BGR", width="content")
            st.caption("Orijinal fotoğraf")
    st.divider()
    secim = st.selectbox("Yakından incele", list(HARITALAR), key="pencere_analiz")
    if secim == "Renk paleti":
        renk_sayisi = 8
        bantlari_cikar = st.checkbox("Siyah kenar bantlarını çıkar", key="palet_bantlar", value=False)
        with st.spinner("Renk kartelası hazırlanıyor…"):
            palet = paleti_hesapla(veri, renk_sayisi, bantlari_cikar)
        kartelayi_goster(palet)
        kapsam = "Üst/alt siyah bantlar çıkarıldı." if palet["bant_kesildi"] else "Fotoğrafın tamamı kullanıldı."
        st.caption(f"{kapsam} Benzer tonlar gruplanır; yüzdeler renk gruplarının görüntüdeki yaklaşık payıdır.")
        if len(palet["renkler"]) < renk_sayisi:
            st.caption(f"Bu görüntüde {len(palet['renkler'])} farklı renk grubu bulundu.")
    else:
        aciklama, onizleme = st.columns([1, 1.15], gap="large")
        with aciklama:
            st.caption(ANALIZ_NOTLARI[secim])
        with onizleme:
            fn, baslik = HARITALAR[secim]
            cv2.setRNGSeed(42)
            cikti, _ = fn(s.siyah_bant_kes(img))
            st.image(kucuk_goruntu(cikti, 390, 165), channels="BGR", width="content")
    with st.expander("Altı ölçütün puanları"):
        st.dataframe([{"Ölçüt":isim, "Puan / 100":round(puanlar[k]*100,1), "Ağırlık (%)":int(s.AGIRLIK[k]*100), "Katkı":round(puanlar[k]*s.AGIRLIK[k]*100,1)} for k,isim in ISIMLER.items()], hide_index=True, width="stretch")
    if st.button("Kapat", key="sonuc_kapat", width="stretch"):
        sonucu_kapat()
        st.rerun()

gorsel = base64.b64encode((ROOT / "assets/sinematograf.png").read_bytes()).decode("ascii")
st.markdown('<nav class="site-nav"><div class="nav-brand"><span class="brand-mark" aria-hidden="true">◈</span>SİNEMATİKÖLÇER</div><div class="nav-status"><span class="status-dot"></span>GÖRÜNTÜNÜN İÇİNDEKİ SİNEMA</div></nav>', unsafe_allow_html=True)
st.markdown(f'''<style>.st-key-stage::before {{background-image:linear-gradient(90deg,#07111ee0 0%,#07111e66 45%,#07111e77 100%),url(data:image/png;base64,{gorsel})}}</style>''', unsafe_allow_html=True)
with st.container(key="stage"):
    sinema, yukleme = st.columns([1.2, 1], gap="large", vertical_alignment="top")
    with sinema:
        st.markdown('''<section class="cinema-scene" aria-label="Sinematikölçer">
<div class="dust" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i><i></i></div>
<div class="scene-kicker"><span class="status-dot"></span>HER KARE BİR HİKÂYE.</div>
<h1>Sinematik<span>ölçer</span></h1>
<p class="scene-copy">Bir fotoğraf.<br>İçindeki sinemayı keşfet.</p>
<div class="scene-foot"><span>RENK</span><span>IŞIK</span><span>KOMPOZİSYON</span></div>
</section>''', unsafe_allow_html=True)
    with yukleme:
        st.markdown('<div class="stage-spacer" style="height:56px;min-height:56px" aria-hidden="true"></div>', unsafe_allow_html=True)
        with st.container(border=True, key="upload-panel"):
            st.markdown('<div class="upload-eyebrow">SENİN KAREN, SENİN BAKIŞIN</div>', unsafe_allow_html=True)
            st.subheader("Bir fotoğrafla başla.")
            st.caption("Yükle. Renklerini, ışığını ve kadrajını gör.")
            dosya = st.file_uploader("Fotoğraf seç", type=["jpg", "jpeg", "png"], label_visibility="collapsed", key="fotograf", on_change=ornek_temizle)
            if dosya is not None or st.session_state.get("ornek_yolu"):
                st.button("Analizi aç ↗", on_click=sonucu_ac, key="analizi_yeniden_ac", width="stretch")
            with st.expander("Ya da bir örnekle keşfet"):
                ornekler = {"Film karesi · Amsterdam": ROOT / "veri/film/Amsterdam_10.jpg",
                            "Telefon fotoğrafı": ROOT / "veri/telefon/IMG_0815.jpg"}
                secilen = st.selectbox("Örnek görüntü", list(ornekler), label_visibility="collapsed")
                st.button("Örneği analiz et →", on_click=ornek_sec, args=(ornekler[secilen],), use_container_width=True)
        st.markdown('<div class="stage-spacer" style="height:56px;min-height:56px" aria-hidden="true"></div>', unsafe_allow_html=True)

st.markdown('''<div class="feature-grid">
<article class="feature"><div class="feature-icon swatches" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div><h4>Her karenin bir paleti var.</h4><p>Baskın tonları, renk kodlarını ve dağılımlarını keşfet.</p></article>
<article class="feature"><div class="feature-icon light-bars" aria-hidden="true"><i></i><i></i><i></i><i></i><i></i></div><h4>Işığın izini sür.</h4><p>Aydınlık, gölge ve detayları birlikte gör.</p></article>
<article class="feature"><div class="feature-icon" aria-hidden="true"><div class="frame-icon"></div></div><h4>Kadrajın dilini oku.</h4><p>Kompozisyonun puana katkısını incele.</p></article>
</div><div class="quiet-footer">TEK KARE · ALTI GÖRSEL ÖLÇÜT · YENİ BİR BAKIŞ</div>''', unsafe_allow_html=True)

veri = None
ornek_yolu = st.session_state.get("ornek_yolu")
if ornek_yolu:
    yol = Path(ornek_yolu)
    if yol.is_file():
        veri, ad = yol.read_bytes(), yol.name
    else:
        st.error("Örnek görüntü bulunamadı. Kendi görüntünü yükle.")
elif dosya is not None:
    veri, ad = dosya.getvalue(), dosya.name
if veri is None:
    st.stop()

try:
    img, skor, puanlar = hesapla(veri)
except (ValueError, cv2.error):
    st.error("En az 32 × 32 piksel boyutunda, geçerli bir JPG veya PNG seç.")
    st.stop()

if st.session_state.get("sonuc_ac", False):
    sonuc_penceresi(img, skor, puanlar, veri)
