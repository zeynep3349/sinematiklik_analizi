"""
Klasik goruntu isleme vs. derin ogrenme - Sinematiklik karsilastirmasi
Kullanim:  .venv/bin/python derin_model.py veri
  veri/film/    -> film kareleri
  veri/telefon/ -> siradan telefon fotograflari
Cikti: karsilastirma.csv + karsilastirma_grafik.png

Karsilastirilan 3 yontem:
  1) Klasik   : sinematiklik.py (Laplacian, Otsu, Canny, k-means... 6 olcut)
  2) NIMA     : Google'in estetik modeli (AVA veri setiyle egitilmis CNN).
                "Insanlar bu fotografa 1-10 arasi kac puan verir?" sorusunu tahmin eder.
  3) CLIP     : OpenAI'nin goruntu-metin modeli. Ek egitim olmadan (zero-shot)
                "sinematik film karesi" mi "telefon fotografi" mi diye sorulur.
Ek olarak CLIP ile karenin animasyon mu gercek cekim mi oldugu da tahmin edilir.

Not: Iki derin model de goruntuyu kare (224x224 / 299x299) olarak gordugu icin
en-boy oranini neredeyse hic bilmez. Siyah bantlar da once kesilir. Bu yuzden
klasik yontem "en-boy haric" haliyle de raporlanir; adil karsilastirma odur.
"""
import sys, os, csv, glob, warnings
import cv2
import numpy as np
import torch
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import open_clip
import pyiqa
import sinematiklik as s

warnings.filterwarnings("ignore")

CIHAZ = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

# Dosya adina gore animasyon filmleri (CLIP'in tahminini kontrol etmek icin "dogru cevap")
# (The_Grinch kareleri 2000 yapimi Jim Carrey'li canli cekim filmden; animasyon degil)
ANIMASYON = ("Aladdin", "The_Lion_King", "Pinocchio", "Snow-White",
             "Persepolis", "Sleeping_Beauty", "image_57ecff16")

# CLIP'e sorulan cumleler: her sinif icin birkac cumlenin ortalamasi alinir (prompt ensemble)
SINEMATIK = ["a cinematic film still", "a still frame from a movie",
             "a screenshot from a feature film", "a frame from a film with cinematic lighting"]
TELEFON = ["a photo taken with a smartphone", "a casual snapshot taken with a phone",
           "an amateur phone photo", "a personal photo from someone's camera roll"]
ANIM = ["a frame from an animated cartoon", "a hand-drawn or computer-animated image"]
GERCEK = ["a frame from a live-action movie", "a real photograph of real people and places"]


# ---------- Modeller ----------
class Clip:
    def __init__(self):
        self.model, _, self.on_isle = open_clip.create_model_and_transforms(
            "ViT-L-14", pretrained="openai", device=CIHAZ)
        self.model.eval()
        tok = open_clip.get_tokenizer("ViT-L-14")
        with torch.no_grad():
            def metin(cumleler):
                f = self.model.encode_text(tok(cumleler).to(CIHAZ)).float()
                f = f / f.norm(dim=-1, keepdim=True)
                f = f.mean(0)
                return f / f.norm()
            self.sinema = torch.stack([metin(SINEMATIK), metin(TELEFON)])
            self.anim = torch.stack([metin(ANIM), metin(GERCEK)])

    @torch.no_grad()
    def puanla(self, pil):
        x = self.on_isle(pil).unsqueeze(0).to(CIHAZ)
        f = self.model.encode_image(x).float()
        f = f / f.norm(dim=-1, keepdim=True)
        # Kosinus benzerligi * 100 -> softmax = iki cumleden hangisine daha yakin (olasilik)
        p_sinema = (100 * f @ self.sinema.T).softmax(-1)[0, 0].item()
        p_anim = (100 * f @ self.anim.T).softmax(-1)[0, 0].item()
        return 100 * p_sinema, 100 * p_anim


class Nima:
    def __init__(self):
        self.model = pyiqa.create_metric("nima", device=CIHAZ)   # 1-10 arasi ortalama puan

    @torch.no_grad()
    def puanla(self, pil):
        x = torch.from_numpy(np.asarray(pil)).permute(2, 0, 1).float().unsqueeze(0) / 255
        return self.model(x.to(CIHAZ)).item()


# ---------- Istatistik yardimcilari ----------
def auc(film, tel):
    """Rastgele bir film karesinin rastgele bir telefon fotografindan yuksek puan alma olasiligi.
    0.5 = yazi tura, 1.0 = kusursuz ayrim. Esik secmeye gerek yok."""
    film, tel = np.asarray(film), np.asarray(tel)
    buyuk = (film[:, None] > tel[None, :]).sum() + 0.5 * (film[:, None] == tel[None, :]).sum()
    return buyuk / (len(film) * len(tel))


def dengeli_dogruluk(film, tel):
    """sinematiklik.py'deki gibi esik = iki ortalamanin ortasi. Sinif sayilari farkli
    oldugu icin (123 film / 20 telefon) iki sinifin dogrulugunun ortalamasi alinir."""
    esik = (np.mean(film) + np.mean(tel)) / 2
    return 0.5 * (np.mean(np.asarray(film) >= esik) + np.mean(np.asarray(tel) < esik))


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return np.corrcoef(ra, rb)[0, 1]


# ---------- Ana akis ----------
def main(klasor):
    print(f"Cihaz: {CIHAZ}. Modeller yukleniyor (ilk seferde indirilir)...")
    clip, nima = Clip(), Nima()

    satirlar = []
    for sinif in ["film", "telefon"]:
        for yol in sorted(glob.glob(os.path.join(klasor, sinif, "*"))):
            img = cv2.imread(yol)
            if img is None:                       # HEIC vb. okunamayan dosyalar
                continue
            ad = os.path.basename(yol)
            klasik, p = s.sinematiklik_img(img)
            # en-boy haric: kalan 5 olcutun agirlikli ortalamasi (0-100)
            w = {k: v for k, v in s.AGIRLIK.items() if k != "en_boy"}
            klasik_eb = 100 * sum(w[k] * p[k] for k in w) / sum(w.values())

            pil = Image.fromarray(cv2.cvtColor(s.siyah_bant_kes(img), cv2.COLOR_BGR2RGB))
            if max(pil.size) > 1024:              # hiz icin kucult (modeller zaten 224-299 px gorur)
                pil.thumbnail((1024, 1024))
            clip_skor, clip_anim = clip.puanla(pil)
            nima_skor = nima.puanla(pil)

            tur = "telefon" if sinif == "telefon" else ("animasyon" if ad.startswith(ANIMASYON) else "canli")
            satirlar.append(dict(dosya=ad, sinif=sinif, tur=tur, klasik=round(klasik, 1),
                                 klasik_enboy_haric=round(klasik_eb, 1), nima=round(nima_skor, 2),
                                 clip_sinematik=round(clip_skor, 1), clip_animasyon=round(clip_anim, 1)))
            print(f"{tur:9s} {ad:32s} klasik={klasik:5.1f}  nima={nima_skor:4.2f}  "
                  f"clip={clip_skor:5.1f}  anim%={clip_anim:5.1f}")

    if not satirlar:
        print(f"Goruntu bulunamadi! '{klasor}/film' ve '{klasor}/telefon' klasorlerini kontrol et.")
        return

    with open("karsilastirma.csv", "w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, fieldnames=list(satirlar[0]))
        yaz.writeheader()
        yaz.writerows(satirlar)

    YONTEM = {"klasik": "Klasik (6 olcut)", "klasik_enboy_haric": "Klasik (en-boy haric)",
              "nima": "NIMA (estetik)", "clip_sinematik": "CLIP (zero-shot)"}

    def grup(tur, k):
        return [r[k] for r in satirlar if r["tur"] in tur]

    # 1) Film vs telefon ayrimi
    for baslik, film_turu in [("TUM FILM KARELERI vs TELEFON", ("canli", "animasyon")),
                              ("SADECE CANLI CEKIM FILMLER vs TELEFON (asil karsilastirma)", ("canli",))]:
        n = len(grup(film_turu, "klasik"))
        print(f"\n=== {baslik}  ({n} film / {len(grup(('telefon',), 'klasik'))} telefon) ===")
        print(f"{'Yontem':24s} {'Film ort':>9s} {'Tel ort':>8s} {'AUC':>6s} {'Dengeli dogr.':>14s}")
        for k, ad in YONTEM.items():
            fl, tl = grup(film_turu, k), grup(("telefon",), k)
            print(f"{ad:24s} {np.mean(fl):9.2f} {np.mean(tl):8.2f} {auc(fl, tl):6.2f} "
                  f"{100 * dengeli_dogruluk(fl, tl):13.0f}%")

    # 2) Yontemler birbiriyle ne kadar ayni fikirde? (Spearman sira korelasyonu)
    print("\n=== YONTEMLER ARASI KORELASYON (Spearman, tum goruntuler) ===")
    anahtar = list(YONTEM)
    print(" " * 24 + "".join(f"{YONTEM[k][:12]:>14s}" for k in anahtar))
    for a in anahtar:
        print(f"{YONTEM[a]:24s}" + "".join(f"{spearman(grup(('canli', 'animasyon', 'telefon'), a), grup(('canli', 'animasyon', 'telefon'), b)):14.2f}" for b in anahtar))

    # 3) CLIP animasyonu tanidi mi?
    dogru = sum((r["clip_animasyon"] >= 50) == (r["tur"] == "animasyon") for r in satirlar)
    print(f"\n=== CLIP ANIMASYON TESPITI ===\n{dogru}/{len(satirlar)} goruntu dogru "
          f"({100 * dogru / len(satirlar):.0f}%)")
    for r in satirlar:
        if (r["clip_animasyon"] >= 50) != (r["tur"] == "animasyon"):
            print(f"  hata: {r['dosya']} (gercek: {r['tur']}, CLIP animasyon olasiligi %{r['clip_animasyon']})")

    # 4) Grafik: her yontem icin 3 grubun kutu grafigi
    fig, eksen = plt.subplots(1, 4, figsize=(16, 4.2))
    for ax, (k, ad) in zip(eksen, YONTEM.items()):
        ax.boxplot([grup(("animasyon",), k), grup(("canli",), k), grup(("telefon",), k)])
        ax.set_xticks([1, 2, 3], ["Animasyon", "Canli film", "Telefon"])
        fl, tl = grup(("canli",), k), grup(("telefon",), k)
        ax.set_title(f"{ad}\nAUC (canli vs tel) = {auc(fl, tl):.2f}", fontsize=10)
    eksen[0].set_ylabel("Skor")
    eksen[2].set_ylabel("NIMA puani (1-10)")
    plt.suptitle("Sinematiklik: klasik goruntu isleme vs. derin ogrenme")
    plt.tight_layout()
    plt.savefig("karsilastirma_grafik.png", dpi=150)
    print("\nkarsilastirma.csv ve karsilastirma_grafik.png kaydedildi.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "veri")
