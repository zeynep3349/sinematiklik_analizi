"""Algısal renk uzayında baskın renkler ve indirilebilir kartela."""
import cv2
import numpy as np


def kenar_bantlarini_kes(img):
    """Yalnızca neredeyse tamamen siyah, düz üst/alt bantları çıkar."""
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bant = ((gri < 12).mean(axis=1) >= 0.99) & (gri.std(axis=1) < 3)
    h = len(bant)
    ust, alt = 0, h
    while ust < h and bant[ust]:
        ust += 1
    while alt > ust and bant[alt - 1]:
        alt -= 1
    if ust > h // 5 or h - alt > h // 5 or alt - ust < 32:
        return img, False
    return img[ust:alt], bool(ust or alt != h)


def lab_renkleri(bgr):
    return cv2.cvtColor(bgr.reshape(1, -1, 3).astype(np.float32) / 255, cv2.COLOR_BGR2LAB).reshape(-1, 3)


def palet_cikar(img, renk_sayisi=8, bantlari_cikar=False):
    if img is None or img.ndim != 3 or img.shape[2] != 3 or not img.size:
        raise ValueError("Geçerli bir BGR görüntü gerekli.")
    if not 1 <= int(renk_sayisi) <= 12:
        raise ValueError("Renk sayısı 1–12 arasında olmalı.")
    kesildi = False
    if bantlari_cikar:
        img, kesildi = kenar_bantlarini_kes(img)
    pixels = np.ascontiguousarray(img).reshape(-1, 3)
    rng = np.random.default_rng(42)
    if len(pixels) > 40000:
        sample = pixels[rng.choice(len(pixels), 40000, replace=False)]
    else:
        sample = pixels
    k = min(int(renk_sayisi), len(np.unique(sample, axis=0)))
    lab = lab_renkleri(sample)
    if k == 1:
        centers = lab.mean(axis=0, keepdims=True)
    else:
        cv2.setRNGSeed(42)
        _, _, centers = cv2.kmeans(lab, k, None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 70, 0.03),
            4, cv2.KMEANS_PP_CENTERS)

    counts = np.zeros(k, dtype=np.int64)
    nearest = np.full(k, np.inf)
    representatives = np.zeros((k, 3), dtype=np.uint8)
    # Yüzdeler örnekten değil, analiz alanındaki bütün piksellerden hesaplanır.
    for start in range(0, len(pixels), 32768):
        block = pixels[start:start + 32768]
        block_lab = lab_renkleri(block)
        distances = ((block_lab[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        counts += np.bincount(labels, minlength=k)
        for j in range(k):
            indices = np.flatnonzero(labels == j)
            if not len(indices):
                continue
            index = indices[distances[indices, j].argmin()]
            if distances[index, j] < nearest[j]:
                nearest[j] = distances[index, j]
                representatives[j] = block[index]

    order = np.argsort(-counts, kind="stable")
    order = order[counts[order] > 0]
    # Ondalık yüzdeler ekranda da tam %100 toplansın.
    shares = counts[order] / len(pixels) * 1000
    units = np.floor(shares).astype(int)
    missing = 1000 - int(units.sum())
    remainder_order = np.argsort(-(shares - units), kind="stable")
    units[remainder_order[:missing]] += 1
    colors = []
    for pos, j in enumerate(order):
        # Küme ortalaması yerine fotoğrafta gerçekten bulunan en yakın rengi göster.
        rgb = [int(x) for x in representatives[j][::-1]]
        colors.append({"hex": "#%02X%02X%02X" % tuple(rgb), "rgb": rgb,
                       "yuzde": float(units[pos] / 10),
                       "oran": float(counts[j] / len(pixels)), "piksel": int(counts[j])})
    return {"renkler": colors, "piksel_sayisi": len(pixels), "bant_kesildi": kesildi}


def kartela_png(palet):
    colors = palet["renkler"]
    canvas = np.full((140 + 100 * len(colors), 960, 3), (28, 18, 10), np.uint8)
    cv2.putText(canvas, "SINEMATIKOLCER / RENK KARTELASI", (32, 48), cv2.FONT_HERSHEY_SIMPLEX, .85, (245, 238, 227), 2, cv2.LINE_AA)
    x = 32
    for i, c in enumerate(colors):
        end = 928 if i == len(colors) - 1 else x + round(896 * c["oran"])
        canvas[74:100, x:end] = c["rgb"][::-1]
        x = end
    for i, c in enumerate(colors):
        y = 125 + 100 * i
        canvas[y:y + 72, 32:260] = c["rgb"][::-1]
        cv2.putText(canvas, c["hex"], (290, y + 30), cv2.FONT_HERSHEY_SIMPLEX, .85, (245, 238, 227), 2, cv2.LINE_AA)
        rgb = ", ".join(str(v) for v in c["rgb"])
        cv2.putText(canvas, f"RGB {rgb}", (290, y + 62), cv2.FONT_HERSHEY_SIMPLEX, .52, (190, 174, 148), 1, cv2.LINE_AA)
        cv2.putText(canvas, f"{c['yuzde']:.1f}%", (780, y + 43), cv2.FONT_HERSHEY_SIMPLEX, .8, (238, 197, 141), 2, cv2.LINE_AA)
    ok, data = cv2.imencode(".png", canvas)
    if not ok:
        raise ValueError("Kartela oluşturulamadı.")
    return data.tobytes()
