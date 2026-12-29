"""Prétraitements : une fonction par opération, activée par un fichier YAML.

Toutes les images sont manipulées en uint8 BGR (convention OpenCV).
Les statistiques (moyennes, écarts-types, image de référence) sont calculées
sur l'ENTRAÎNEMENT uniquement, puis appliquées à train, val et test.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import yaml
from skimage.exposure import match_histograms


# ---------- statistiques calculées sur l'entraînement ----------
def calculer_stats_train(chemins_images):
    bgr, lab, lum = [], [], []
    for p in chemins_images:
        img = cv2.imread(str(p))
        l = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
        b = img.reshape(-1, 3).astype(np.float64)
        bgr.append((b.mean(0), b.std(0)))
        lab.append((l.mean(0), l.std(0)))
        lum.append(l[:, 0].mean())
    lum = np.array(lum)
    ref = chemins_images[int(np.argmin(np.abs(lum - np.median(lum))))]
    return {
        "bgr_mean": np.mean([m for m, _ in bgr], 0).tolist(),
        "bgr_std": np.mean([s for _, s in bgr], 0).tolist(),
        "lab_mean": np.mean([m for m, _ in lab], 0).tolist(),
        "lab_std": np.mean([s for _, s in lab], 0).tolist(),
        "image_reference": str(ref),   # luminosité médiane de l'entraînement
    }


def sauver_stats(stats, chemin):
    Path(chemin).write_text(json.dumps(stats, indent=2))


# ---------- opérations ----------
def normalisation(img, ctx):
    """Ramène chaque canal à la moyenne / écart-type moyens de l'entraînement."""
    x = img.astype(np.float32)
    m, s = x.reshape(-1, 3).mean(0), x.reshape(-1, 3).std(0) + 1e-6
    out = (x - m) / s * np.array(ctx["bgr_std"]) + np.array(ctx["bgr_mean"])
    return np.clip(out, 0, 255).astype(np.uint8)


def clahe(img, ctx, clip_limit=2.0, tile_grid=8):
    """Égalisation adaptative du contraste, sur la luminance (canal L de Lab)."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    c = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[..., 0] = c.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def gamma(img, ctx, gamma=0.8):
    """sortie = 255 * (entrée/255) ** gamma : gamma < 1 éclaircit, gamma > 1 assombrit."""
    lut = (255 * (np.arange(256) / 255.0) ** gamma).clip(0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def reinhard(img, ctx):
    """Transfert colorimétrique de Reinhard : statistiques Lab ramenées à celles de l'entraînement."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    m, s = lab.reshape(-1, 3).mean(0), lab.reshape(-1, 3).std(0) + 1e-6
    out = (lab - m) / s * np.array(ctx["lab_std"]) + np.array(ctx["lab_mean"])
    return cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


_REF_CACHE = {}


def appariement_histogrammes(img, ctx):
    """Donne à l'image l'histogramme de l'image de référence de l'entraînement."""
    p = ctx["image_reference"]
    if p not in _REF_CACHE:
        _REF_CACHE[p] = cv2.imread(p)
    out = match_histograms(img, _REF_CACHE[p], channel_axis=-1)
    return np.clip(out, 0, 255).astype(np.uint8)


def redimensionnement(img, ctx, resolution_cible=0.5, resolution_source=0.2):
    """Ré-échantillonne de resolution_source à resolution_cible mètres par pixel."""
    f = resolution_source / resolution_cible
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)


OPERATIONS = {
    "normalisation": normalisation,
    "clahe": clahe,
    "gamma": gamma,
    "reinhard": reinhard,
    "appariement_histogrammes": appariement_histogrammes,
    "redimensionnement": redimensionnement,
}


# ---------- pipeline piloté par YAML ----------
def charger_config(chemin):
    cfg = yaml.safe_load(Path(chemin).read_text())
    cfg.setdefault("etapes", [])
    return cfg


def appliquer_pipeline(img, cfg, ctx):
    for etape in cfg.get("etapes") or []:
        etape = dict(etape)
        if not etape.pop("actif", True):
            continue
        op = etape.pop("op")
        img = OPERATIONS[op](img, ctx, **etape)
    return img


def construire_dataset_pretraite(split_root, out_root, cfg, ctx):
    """Applique le pipeline à train, val et test (prétraitement = entraînement ET inférence)."""
    import shutil
    split_root, out_root = Path(split_root), Path(out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val", "test"):
        (out_root / "images" / split).mkdir(parents=True)
        shutil.copytree(split_root / "labels" / split, out_root / "labels" / split)
        for p in sorted((split_root / "images" / split).glob("*.jpg")):
            img = appliquer_pipeline(cv2.imread(str(p)), cfg, ctx)
            cv2.imwrite(str(out_root / "images" / split / p.name), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
    (out_root / "data.yaml").write_text(
        f"path: {out_root.resolve()}\ntrain: images/train\nval: images/val\n"
        "test: images/test\nnames:\n  0: roof\n")
    return out_root / "data.yaml"
