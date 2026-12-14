"""
Ek testler: yeni bir klasordeki goruntuleri klasik skor, NIMA ve CLIP ile puanlar
ve mevcut film / telefon sonuclariyla (karsilastirma.csv) kiyaslar.

Kullanim (repo klasorunden, derin_model.py ile ayni ortamda):
  .venv/bin/python ek_testler.py veri tablo telefon_yatay film_yeni
  .venv/bin/python ek_testler.py veri tablo --sadece-klasik      # NIMA/CLIP olmadan

  veri/tablo/          -> unlu tablolar (kirpilmaz, kendi oranlariyla)
  veri/telefon_yatay/  -> yatay telefon fotograflari (ortadan 16:9'a kirpilir)
  veri/film_yeni/      -> 2021 sonrasi film kareleri (kirpilmaz)
  veri/oyun/, veri/film_ek/ -> oyun / dijital sanat gorselleri, ek film kareleri (kirpilmaz)

12 Aralik ek veri seti (ek_veri.zip) icin:
  .venv/bin/python ek_testler.py veri telefon_yatay oyun tablo film_ek
Cikti: ek_testler.csv
"""
import sys, os, csv, glob
import cv2
import numpy as np
import sinematiklik as s

KIRP_169 = {"telefon_yatay"}          # bu klasorlerdeki goruntuler ortadan 16:9'a kirpilir
ESIK_KLASIK = 45.5                    # sinematiklik.py'nin veri setindeki esigi


def kirp_169(img):
    h, w = img.shape[:2]
    if w / h > 16 / 9:                                  # daha genisse yanlardan kes
        nw = int(round(h * 16 / 9)); x = (w - nw) // 2
        return img[:, x:x + nw]
    nh = int(round(w * 9 / 16)); y = (h - nh) // 2      # daha dar/uzunsa ust-alttan kes
    return img[y:y + nh]


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return ((a[:, None] > b[None, :]).sum() + 0.5 * (a[:, None] == b[None, :]).sum()) / (len(a) * len(b))


def main(klasor, gruplar, derin):
    if derin:
        from PIL import Image
        import derin_model as d
        print(f"Cihaz: {d.CIHAZ}. Modeller yukleniyor...")
        clip, nima = d.Clip(), d.Nima()

    satirlar = []
    for g in gruplar:
        yollar = sorted(glob.glob(os.path.join(klasor, g, "*")))
        for yol in yollar:
            img = cv2.imread(yol)
            if img is None:                              # HEIC, webp vb. okunamayan dosyalar
                print(f"  okunamadi, atlandi: {os.path.basename(yol)}")
                continue
            if g in KIRP_169:
                img = kirp_169(img)
            klasik, p = s.sinematiklik_img(img)
            w = {k: v for k, v in s.AGIRLIK.items() if k != "en_boy"}
            klasik_eb = 100 * sum(w[k] * p[k] for k in w) / sum(w.values())
            r = dict(dosya=os.path.basename(yol), grup=g, oran=round(img.shape[1] / img.shape[0], 2),
                     klasik=round(klasik, 1), klasik_enboy_haric=round(klasik_eb, 1),
                     en_boy_puani=round(p["en_boy"], 2))
            if derin:
                pil = Image.fromarray(cv2.cvtColor(s.siyah_bant_kes(img), cv2.COLOR_BGR2RGB))
                if max(pil.size) > 1024:
                    pil.thumbnail((1024, 1024))
                cs, ca = clip.puanla(pil)
                r.update(nima=round(nima.puanla(pil), 2), clip_sinematik=round(cs, 1), clip_animasyon=round(ca, 1))
            satirlar.append(r)
            print(f"{g:14s} {r['dosya']:34s} oran={r['oran']:4.2f} klasik={klasik:5.1f}"
                  + (f"  nima={r['nima']:4.2f}  clip={r['clip_sinematik']:5.1f}" if derin else ""))

    if not satirlar:
        print("Goruntu bulunamadi. Klasor adlarini kontrol et:", ", ".join(os.path.join(klasor, g) for g in gruplar))
        return
    with open("ek_testler.csv", "w", newline="", encoding="utf-8") as f:
        yaz = csv.DictWriter(f, fieldnames=list(satirlar[0])); yaz.writeheader(); yaz.writerows(satirlar)

    # Kiyas icin mevcut sonuclar (derin_model.py'nin urettigi karsilastirma.csv)
    ref = list(csv.DictReader(open("karsilastirma.csv", encoding="utf-8")))
    yontemler = ["klasik", "klasik_enboy_haric"] + (["nima", "clip_sinematik"] if derin else [])
    canli = {k: [float(x[k]) for x in ref if x["tur"] == "canli"] for k in yontemler}
    tel = {k: [float(x[k]) for x in ref if x["tur"] == "telefon"] for k in yontemler}

    print(f"\nReferans: canli film ({len(canli['klasik'])}) ve telefon ({len(tel['klasik'])}) ortalamalari, karsilastirma.csv'den")
    print(f"{'Grup':14s} {'Yontem':20s} {'Ort':>7s} {'Canli ort':>10s} {'Tel ort':>8s} {'AUC vs tel':>11s} {'AUC vs canli':>13s}")
    for g in gruplar:
        gs = [r for r in satirlar if r["grup"] == g]
        if not gs:
            continue
        for k in yontemler:
            v = [r[k] for r in gs]
            print(f"{g:14s} {k:20s} {np.mean(v):7.2f} {np.mean(canli[k]):10.2f} {np.mean(tel[k]):8.2f} "
                  f"{auc(v, tel[k]):11.2f} {auc(v, canli[k]):13.2f}")
        film_sayilan = sum(r["klasik"] >= ESIK_KLASIK for r in gs)
        print(f"{g:14s} klasik esik {ESIK_KLASIK} ustu ('film' sayilan): {film_sayilan}/{len(gs)}")
        if derin:
            print(f"{g:14s} CLIP >= 50 ('sinematik' sayilan): {sum(r['clip_sinematik'] >= 50 for r in gs)}/{len(gs)}")
        print()
    print("ek_testler.csv kaydedildi.")


if __name__ == "__main__":
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(argv) < 2:
        print(__doc__); sys.exit(1)
    main(argv[0], argv[1:], derin="--sadece-klasik" not in sys.argv)
