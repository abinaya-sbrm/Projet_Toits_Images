"""Découpage du jeu de données par zone géographique (et non par tuile aléatoire).

Les noms de fichiers sont des coordonnées de tuiles « x_y » : x augmente vers l'est,
y vers le sud. On découpe ainsi :
  - zone SOURCE  = colonnes ouest (SOURCE_FRAC des colonnes) -> train + val
  - zone CIBLE   = colonnes est -> test (jamais vue pendant l'entraînement)
  - une bande tampon de BUFFER tuiles est retirée entre les zones, car deux tuiles
    voisines partagent les mêmes toits en bordure (fuite spatiale).
"""
import shutil
from pathlib import Path

import pandas as pd


def lister_tuiles(src_root):
    src_root = Path(src_root)
    rows = []
    for img in sorted(src_root.glob("images/*/*.jpg")):
        x, y = img.stem.split("_")[:2]
        lab = src_root / "labels" / img.parent.name / (img.stem + ".txt")
        rows.append({"nom": img.stem, "x": int(x), "y": int(y),
                     "split_origine": img.parent.name,
                     "image": str(img), "label": str(lab) if lab.exists() else ""})
    if not rows:
        raise FileNotFoundError(f"Aucune image trouvée dans {src_root}/images/*/")
    return pd.DataFrame(rows)


def attribuer_zones(df, source_frac=0.6, val_frac=0.2, buffer=1):
    xs = sorted(df.x.unique())
    x_cut = xs[int(round(len(xs) * source_frac))]          # 1re colonne de la cible
    src = df.x < x_cut - buffer
    cible = df.x >= x_cut
    ys = sorted(df[src].y.unique())
    y_cut = ys[int(round(len(ys) * (1 - val_frac)))]      # 1re ligne de la validation
    df = df.copy()
    df["split"] = "tampon"
    df.loc[src & (df.y < y_cut - buffer), "split"] = "train"
    df.loc[src & (df.y >= y_cut), "split"] = "val"
    df.loc[cible, "split"] = "test"
    return df


def ecrire_dataset(df, out_root):
    out_root = Path(out_root)
    if out_root.exists():
        shutil.rmtree(out_root)
    for split in ("train", "val", "test"):
        (out_root / "images" / split).mkdir(parents=True)
        (out_root / "labels" / split).mkdir(parents=True)
    for r in df[df.split != "tampon"].itertuples():
        shutil.copy(r.image, out_root / "images" / r.split / f"{r.nom}.jpg")
        dst = out_root / "labels" / r.split / f"{r.nom}.txt"
        if r.label:
            shutil.copy(r.label, dst)
        else:
            dst.touch()                                   # image sans toit
    ecrire_yaml(out_root)
    df.drop(columns=["image", "label"]).to_csv(out_root / "split.csv", index=False)


def ecrire_yaml(root):
    root = Path(root)
    (root / "data.yaml").write_text(
        f"path: {root.resolve()}\ntrain: images/train\nval: images/val\n"
        "test: images/test\nnames:\n  0: roof\n")
    return root / "data.yaml"


def carte_du_decoupage(df, chemin):
    import matplotlib.pyplot as plt
    couleurs = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c", "tampon": "#bbbbbb"}
    noms = {"train": "train (source)", "val": "val (source)", "test": "test (cible)", "tampon": "tampon (retiré)"}
    fig, ax = plt.subplots(figsize=(6, 7))
    for s, c in couleurs.items():
        d = df[df.split == s]
        ax.scatter(d.x, d.y, c=c, marker="s", s=90, label=f"{noms[s]} : {len(d)}")
    ax.invert_yaxis()
    ax.set_xlabel("x de la tuile (vers l'est)")
    ax.set_ylabel("y de la tuile (vers le sud)")
    ax.set_title("Découpage par zone géographique")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
    ax.set_aspect("equal")
    ax.ticklabel_format(useOffset=False, style="plain")
    fig.tight_layout()
    fig.savefig(chemin, dpi=150)
    return fig
