"""
Figure 4 de l'affiche : carte de l'enclos de BFA, puis figure combinée B-SOiD + BFA
(4 panneaux : occupation, candidats B-SOiD, candidats BFA, course B-SOiD).

Ce dossier est indépendant du code B-SOiD. Il lit tout dans donnees/ :
    donnees/poster_enclos.png      figure de l'enclos de B-SOiD
                                   (copie de Code/resultats/poster/poster_enclos.png)
    donnees/clusters.csv           groupes de BFA (notebook clustering_simple.ipynb, étape 7)
                                   colonnes : video, frame_id, instance_id, action, cluster
    donnees/keypoints/train/*.csv  fichiers keypoints de PrecisionTrack (position des souris)
    donnees/keypoints/val/*.csv

Utilisation :
    python figure4.py
Résultats dans resultats/ :
    poster_enclos_bfa.png          carte de l'enclos de BFA (même style que B-SOiD)
    poster_enclos_combine.png      figure 4 de l'affiche
"""
from pathlib import Path

import matplotlib.font_manager as fm
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from enclos_commun import figure_enclos, zone

DOSSIER = Path(__file__).resolve().parent
DONNEES = DOSSIER / "donnees"
RESULTATS = DOSSIER / "resultats"
POINT_POSITION = 5                                 # keypoint « centroïde », comme pour B-SOiD
ROUGE, SARCELLE = (204, 0, 0), (0, 90, 90)         # themeColor et teal!70!black de l'affiche


# ---------------------------------------------------------------------------
# 1. Carte de l'enclos de BFA
# ---------------------------------------------------------------------------
def charger_bfa() -> pd.DataFrame:
    """Groupes BFA + position de chaque souris + zone de l'enclos."""
    cl = pd.read_csv(DONNEES / "clusters.csv")
    x, y = f"x{POINT_POSITION}", f"y{POINT_POSITION}"
    positions = []
    for video in cl["video"].unique():                      # ex. « train/13-10-02 »
        k = pd.read_csv(DONNEES / "keypoints" / f"{video}.csv",
                        usecols=["frame_id", "instance_id", x, y])
        k = k[k["instance_id"] >= 0].drop_duplicates(["frame_id", "instance_id"])
        k["video"] = video
        positions.append(k)
    d = cl.merge(pd.concat(positions), on=["video", "frame_id", "instance_id"],
                 how="left", validate="one_to_one")
    d = d.rename(columns={x: "pos_x", y: "pos_y", "cluster": "groupe"}).dropna(subset=["pos_x"])
    d["zone"] = zone(d["pos_x"], d["pos_y"])
    return d


# ---------------------------------------------------------------------------
# 2. Figure combinée
# ---------------------------------------------------------------------------
def decouper(chemin: Path):
    """Repère les 3 panneaux (titre + carte) et la barre de couleur d'une figure d'enclos."""
    img = Image.open(chemin).convert("RGB")
    a = np.asarray(img.convert("L")).astype(int)
    h, w = a.shape
    cols = (a[int(h * 0.15):int(h * 0.75)] < 245).any(axis=0)
    bords = np.flatnonzero(np.diff(cols.astype(int))) + 1
    x = list(zip(bords[0::2], bords[1::2]))[:3]
    lignes = (a < 245).any(axis=1)
    blocs = np.flatnonzero(np.diff(lignes.astype(int))) + 1
    haut_titre, debut_carte, fin_carte = blocs[0], blocs[4], blocs[5]
    panneaux = [img.crop((x0 - 8, haut_titre - 10, x1 + 8, fin_carte + 8)) for x0, x1 in x]
    barre = img.crop((0, fin_carte + 40, w, h))
    return panneaux, barre, debut_carte - haut_titre


def composer(fig_bsoid: Path, fig_bfa: Path, sortie: Path) -> None:
    p_bsoid, barre, decal_b = decouper(fig_bsoid)
    p_bfa, _, decal_f = decouper(fig_bfa)
    panneaux = [(p_bsoid[0], "", None), (p_bsoid[1], "B-SOiD", ROUGE),
                (p_bfa[1], "BFA", SARCELLE), (p_bsoid[2], "B-SOiD", ROUGE)]
    decalages = [decal_b, decal_b, decal_f, decal_b]        # aligne le haut des cartes

    pw = max(p.width for p, _, _ in panneaux)
    ph = max(p.height + (max(decalages) - d) for (p, _, _), d in zip(panneaux, decalages))
    marge, entete = 90, 120
    W, H = 4 * pw + 3 * marge, entete + ph + 40 + barre.height
    img = Image.new("RGB", (W, H), "white")
    police = ImageFont.truetype(fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold")), 78)
    dessin = ImageDraw.Draw(img)
    for i, ((p, methode, couleur), d) in enumerate(zip(panneaux, decalages)):
        img.paste(p, (i * (pw + marge) + (pw - p.width) // 2, entete + (max(decalages) - d)))
        if methode:
            largeur = dessin.textlength(methode, font=police)
            dessin.text((i * (pw + marge) + (pw - largeur) / 2, 15), methode, fill=couleur, font=police)
    img.paste(barre, ((W - barre.width) // 2, entete + ph + 40))
    img.save(sortie)
    print("Figure enregistrée :", sortie)


if __name__ == "__main__":
    choix = figure_enclos(charger_bfa(), RESULTATS / "poster_enclos_bfa.png")
    print("BFA : candidats", choix["candidats"], "| course", choix["course"])
    composer(DONNEES / "poster_enclos.png", RESULTATS / "poster_enclos_bfa.png",
             RESULTATS / "poster_enclos_combine.png")
