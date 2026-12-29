# Détection de toits sur images satellitaires : effet du prétraitement

Projet de la matière « Analyse et restitution » (Sujet 2, proposé par Madame Chourib).
Soutenance le 15/03/2027.

## 1. Problématique

Les images aériennes et satellitaires varient selon le capteur, l'heure, la saison et l'atmosphère. Un modèle entraîné sur une zone perd souvent en performance sur une autre.

**Question :** à modèle fixé (YOLO), quels prétraitements rendent les images homogènes et améliorent la détection de toits, surtout quand on change de zone ou de capteur ?

Notre contribution n'est pas un nouveau modèle. C'est la **preuve chiffrée** de ce que chaque prétraitement apporte, sur la zone d'entraînement et hors domaine.

## 2. Niveau choisi

**Segmentation d'instances.** Les annotations fournies sont des polygones (format YOLO-seg), ce qui permet d'obtenir le contour de chaque toit, de calculer les surfaces et de produire la carte demandée. Modèle d'ablation : YOLO11n-seg (Ultralytics).

Les livrables 4 (erreur de surface) et 5 (carte des toits) demandent des masques : la segmentation est donc la cible naturelle.

## 3. Données

| Jeu | Contenu | Accès |
|---|---|---|
| Dossier `dataset` fourni par l'enseignante | Orthophotos RGB 1024 × 1024 px, annotations YOLO-seg | Dataset Kaggle privé du binôme |

- **Nombre d'images** : 364 tuiles RGB de 1024 × 1024 px (JPEG), chacune avec son fichier d'annotation. Le découpage fourni (train 291, val 36, test 37) n'est **pas** utilisé, voir section 4.
- **Classe unique** : `0: roof`.
- **Format des annotations** : polygones YOLO-seg (un `.txt` par image, une ligne par polygone, coordonnées normalisées entre 0 et 1). Pas de conversion masques → polygones nécessaire ; conversion vers COCO prévue pour Mask R-CNN.
- **Zone** : une seule zone urbaine contiguë. Les noms de fichiers (`x_y.jpg`) correspondent à des coordonnées de tuiles cartographiques ; d'après ces coordonnées, la zone est située dans le **centre de Toulouse** (toits en tuiles). Pas de seconde ville dans le jeu.
- **Résolution (à confirmer)** : le sujet indique 20 cm/pixel. Si les noms correspondent à des tuiles cartographiques de niveau 20, une tuile couvre environ 28 m de côté, soit environ 3 cm/pixel. Point à vérifier (par exemple en mesurant une voiture ou une rue) avant de calculer des surfaces en m².
- **Licence et provenance** : à confirmer auprès de l'enseignante ; usage limité au cadre pédagogique.
- **Points de vigilance** : nombreux toits coupés en bord d'image ; toits mitoyens souvent fusionnés en un seul polygone (un polygone = un îlot, pas un bâtiment).

Règles appliquées :
- découpage **par zone géographique**, jamais par tuile aléatoire (fuite spatiale) ;
- statistiques de normalisation calculées **sur l'entraînement uniquement** ;
- aucune image ni poids de modèle dans le dépôt (`.gitignore`) ; les données sont sur un dataset Kaggle privé.

## 4. Zones source et cible

Le découpage train/val/test fourni est **aléatoire** : les trois ensembles couvrent la même zone, et des tuiles voisines (qui partagent les mêmes toits en bordure) se retrouvent de part et d'autre. Il est refait par zone géographique (`scripts/split_by_zone.py`) :

| Rôle | Zone | Nb d'images |
|---|---|---|
| Source (entraînement) | 60 % des colonnes de tuiles à l'ouest, hors lignes du sud | voir `results/decoupage_zones.csv` |
| Validation | même bande ouest, lignes du sud (20 %) | voir `results/decoupage_zones.csv` |
| Cible (test hors domaine) | colonnes à l'est (40 %), jamais vues à l'entraînement | voir `results/decoupage_zones.csv` |
| Tampon (retiré) | 1 rangée de tuiles entre chaque zone | — |

La carte du découpage est dans `results/figures/decoupage_zones.png`. Faute de seconde ville, le test « hors domaine » se fait entre deux quartiers de Toulouse ; une seconde zone sera demandée à l'enseignante.

## 5. Rôles dans le binôme

| | Membre A « Données et prétraitement » | Membre B « Modèles et évaluation » |
|---|---|---|
| Nom | **Maxence Dufour** | **Abinaya Subramaniam** |
| Données | Téléchargement, découpage par zone, conversion des annotations | Contrôle visuel, statistiques sur la taille des bâtiments |
| Prétraitement | Pipeline YAML, figures avant/après, tuilage et reconstitution | Augmentation de données |
| Modèles | SAM 3 | YOLO (ablation), Mask R-CNN, DETR |
| Évaluation | Erreur de surface, carte finale | mAP, IoU, écart source/cible, graines multiples |
| Restitution | Démonstration | Tableaux et figures |

En commun : ablation, interprétation, rapport, présentation. Une branche par fonctionnalité, chaque pull request est relue par l'autre membre, et `CONTRIBUTIONS.md` est mis à jour à chaque séance. Suivi des tâches sur Jira.

## 6. Installation et exécution

Les entraînements se font sur **Kaggle** (GPU T4 gratuit) :

1. Importer `notebooks/01_reference_pretraitements.ipynb` dans un notebook Kaggle.
2. *Add Input* → le dataset privé du projet ; *Settings* → GPU T4 et Internet activés.
3. *Save Version* → *Save & Run All* ; récupérer `resultats.zip` dans l'onglet *Output* et le dézipper à la racine du dépôt (dossier `results/`).

En local (Python 3.12) :

```bash
git clone https://github.com/abinaya-sbrm/Projet_Toits_Images.git
cd Projet_Toits_Images
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Paramètres fixes de toutes les expériences : YOLO11n-seg, 30 époques, `imgsz` 1024, batch 8, graine 0.

## 7. Premiers tests (séance 1)

```bash
python scripts/test_tiling.py                                  # image synthétique
python scripts/test_tiling.py --image <chemin_image> --tile 512 --overlap 128
python -m pytest tests/
```

Une image 1024 × 1024 découpée en tuiles de 512 px avec 128 px de chevauchement donne 9 tuiles (coins à 0, 384 et 512 px). La reconstitution est vérifiée à l'identique.

## 8. Structure

```
configs/            une configuration YAML par expérience d'ablation
data/               vide (données sur Kaggle)
notebooks/          01_reference_pretraitements.ipynb (séance 2)
scripts/            découpage par zone, tests
src/preprocessing/  prétraitements (ops.py), tuilage
src/models/         YOLO, Mask R-CNN, DETR, SAM 3
src/evaluation/     IoU, Dice, erreur de surface (pixel_metrics.py)
results/            experiences.csv, tableaux, figures, carte
app/                démonstration Streamlit/Gradio
docs/               rapport, présentation
```

## 9. Planning

| Étape | Date | Attendu |
|---|---|---|
| Séance 1 | 10/11/2026 | README de cadrage |
| Travail autonome | nov.–déc. | Découpage par zone, pipeline, YOLO de référence |
| Séance 2 | 05/01/2027 | Référence source/cible, pipeline, premiers résultats d'ablation |
| Partiels | 11–13/01/2027 | Pause du projet |
| Travail autonome | janv.–févr. | Ablation, domaine, résolution, autres modèles, carte |
| Séance 3 | 01/03/2027 | Revue, test de la démonstration |
| Dépôt final | 12/03/2027 23h59 (à confirmer) | Tag v1.0 |
| Soutenance | 15/03/2027 | Présentation + démonstration |

## 10. Usage de l'IA

Le code de base du notebook `01_reference_pretraitements.ipynb` et des modules `scripts/split_by_zone.py`, `src/preprocessing/ops.py` et `src/evaluation/pixel_metrics.py` a été généré avec l'aide d'un assistant IA (Claude), puis relu, exécuté et vérifié par le binôme.
