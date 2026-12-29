"""IoU / Dice au niveau pixel et erreur relative de surface, sur un dossier d'images."""
from pathlib import Path

import cv2
import numpy as np


def masque_verite(label_path, h, w):
    m = np.zeros((h, w), np.uint8)
    p = Path(label_path)
    if p.exists():
        for ligne in p.read_text().splitlines():
            v = np.array(ligne.split()[1:], dtype=np.float32)
            if len(v) >= 6:
                pts = (v.reshape(-1, 2) * [w, h]).round().astype(np.int32)
                cv2.fillPoly(m, [pts], 1)
    return m


def masque_prediction(result, h, w):
    m = np.zeros((h, w), np.uint8)
    if result.masks is not None:
        for poly in result.masks.xy:          # polygones en pixels de l'image d'origine
            if len(poly) >= 3:
                cv2.fillPoly(m, [poly.round().astype(np.int32)], 1)
    return m


def evaluer_pixels(model, dossier_images, dossier_labels, resolution_m=0.2,
                   imgsz=1024, conf=0.25):
    inter = union = s_pred = s_vrai = 0
    for p in sorted(Path(dossier_images).glob("*.jpg")):
        r = model.predict(str(p), imgsz=imgsz, conf=conf, verbose=False)[0]
        h, w = r.orig_shape
        gt = masque_verite(Path(dossier_labels) / (p.stem + ".txt"), h, w)
        pr = masque_prediction(r, h, w)
        inter += int((gt & pr).sum())
        union += int((gt | pr).sum())
        s_pred += int(pr.sum())
        s_vrai += int(gt.sum())
    m2 = resolution_m ** 2
    return {
        "iou_pixel": inter / union if union else float("nan"),
        "dice_pixel": 2 * inter / (s_pred + s_vrai) if (s_pred + s_vrai) else float("nan"),
        "surface_predite_m2": s_pred * m2,
        "surface_vraie_m2": s_vrai * m2,
        # signe conservé : > 0 = surestimation, < 0 = sous-estimation
        "erreur_relative_surface": (s_pred - s_vrai) / s_vrai if s_vrai else float("nan"),
    }
