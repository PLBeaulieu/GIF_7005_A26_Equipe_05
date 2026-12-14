"""
Zones de l'enclos et cartes d'occupation par cluster.

La caméra est fixe : les zones sont définies une fois pour toutes, en pixels,
à partir de la carte d'occupation des 4 vidéos (où les souris passent du temps).
On y voit un carré bordé de murs, 4 structures circulaires (anneaux d'occupation)
et 2 renfoncements très fréquentés au milieu des murs nord et sud (« niches »).
Vérifiez les zones avec tracer_zones() et ajustez les constantes si besoin.

Ces zones servent à INTERPRÉTER les clusters (où se produit chaque comportement ?)
et à mesurer la dépendance au lieu ; elles n'entrent pas dans le clustering
(sauf dans la variante « position », qui utilise la position brute).

Utilisation :
    from enclos import ajouter_zones, tracer_zones, cartes_clusters, zones_par_cluster
"""
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_mutual_info_score

from preparation import FRAME_COL, ID_COL

# ---------------------------------------------------------------------------
# Géométrie de l'enclos (pixels, origine en haut à gauche, y vers le bas)
# ---------------------------------------------------------------------------
MURS = {"x_min": 250, "x_max": 2440, "y_min": 330, "y_max": 2440}   # intérieur du carré
LARGEUR_BORDURE = 150                                               # ≈ 1 longueur de corps

STRUCTURES = {                     # centre (x, y) des 4 structures circulaires
    "structure_NO": (740, 900),
    "structure_NE": (1770, 1020),
    "structure_SO": (850, 1840),
    "structure_SE": (1840, 1930),
}
RAYON_STRUCTURE = 230              # l'anneau d'occupation est à ~120 px du centre

NICHES = {                         # rectangles (x_min, x_max, y_min, y_max)
    "niche_N": (1450, 1800, 0, 330),
    "niche_S": (850, 1250, 2440, 3000),
}

ZONES = list(NICHES) + list(STRUCTURES) + ["bordure", "centre"]
POINT_POSITION = "5"               # keypoint utilisé comme position : le centroïde


def zone(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Nom de la zone de chaque point. Ordre de priorité : niche, structure,
    bordure, centre (un point près d'une structure ET d'un mur compte pour la structure)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    resultat = np.full(len(x), "centre", dtype=object)
    m = MURS
    pres_du_mur = ((x < m["x_min"] + LARGEUR_BORDURE) | (x > m["x_max"] - LARGEUR_BORDURE)
                   | (y < m["y_min"] + LARGEUR_BORDURE) | (y > m["y_max"] - LARGEUR_BORDURE))
    resultat[pres_du_mur] = "bordure"
    for nom, (cx, cy) in STRUCTURES.items():
        resultat[np.hypot(x - cx, y - cy) < RAYON_STRUCTURE] = nom
    for nom, (x0, x1, y0, y1) in NICHES.items():
        resultat[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = nom
    return resultat


def ajouter_zones(pred: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """Ajoute à `pred` (une ligne par frame) la position du centroïde (pos_x, pos_y)
    et la zone de l'enclos, en les prenant dans `frames` (sortie de l'étape 0/1)."""
    cles = ["enregistrement", ID_COL, FRAME_COL]
    pos = frames[cles + [f"x{POINT_POSITION}", f"y{POINT_POSITION}"]].rename(
        columns={f"x{POINT_POSITION}": "pos_x", f"y{POINT_POSITION}": "pos_y"})
    pred = pred.drop(columns=["pos_x", "pos_y", "zone"], errors="ignore").merge(
        pos, on=cles, how="left", validate="one_to_one")
    pred["zone"] = zone(pred["pos_x"], pred["pos_y"])
    return pred


# ---------------------------------------------------------------------------
# Mesures
# ---------------------------------------------------------------------------
def zones_par_cluster(pred: pd.DataFrame, colonne: str = "comportement") -> pd.DataFrame:
    """Enrichissement de chaque zone dans chaque cluster :
    (part du temps du cluster passée dans la zone) / (part du temps de TOUTES les
    souris dans cette zone). 1 = comme d'habitude, 3 = trois fois plus que d'habitude,
    0,5 = deux fois moins. Une colonne 'zone_preferee' résume le résultat."""
    d = pred[pred[colonne] >= 0]
    globale = d["zone"].value_counts(normalize=True)
    par_cluster = pd.crosstab(d[colonne], d["zone"], normalize="index")
    enrichissement = (par_cluster / globale).reindex(columns=ZONES).round(2)
    enrichissement.insert(0, "zone_preferee", enrichissement.idxmax(axis=1))
    enrichissement.insert(1, "part_dans_zone_preferee",
                          [round(par_cluster.loc[c, z], 2) for c, z in
                           zip(enrichissement.index, enrichissement["zone_preferee"])])
    enrichissement.index.name = "cluster"
    return enrichissement


def dependance_lieu(pred: pd.DataFrame, colonne: str = "comportement") -> float:
    """À quel point le cluster d'une frame renseigne sur la zone où se trouve la souris
    (AMI entre clusters et zones ; 0 = aucun lien). Une valeur élevée signale un
    clustering « par endroit » plutôt que par comportement."""
    d = pred[(pred[colonne] >= 0) & pred["zone"].notna()]
    return round(float(adjusted_mutual_info_score(d["zone"], d[colonne])), 3)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _dessiner_zones(ax, couleur="cyan") -> None:
    import matplotlib.patches as patches

    m = MURS
    ax.add_patch(patches.Rectangle((m["x_min"], m["y_min"]), m["x_max"] - m["x_min"],
                                   m["y_max"] - m["y_min"], fill=False, ec=couleur, lw=0.8))
    b = LARGEUR_BORDURE
    ax.add_patch(patches.Rectangle((m["x_min"] + b, m["y_min"] + b), m["x_max"] - m["x_min"] - 2 * b,
                                   m["y_max"] - m["y_min"] - 2 * b, fill=False, ec=couleur,
                                   lw=0.6, ls="--"))
    for nom, (cx, cy) in STRUCTURES.items():
        ax.add_patch(patches.Circle((cx, cy), RAYON_STRUCTURE, fill=False, ec=couleur, lw=0.8))
        ax.text(cx, cy, nom.split("_")[1], color=couleur, ha="center", va="center", fontsize=7)
    for nom, (x0, x1, y0, y1) in NICHES.items():
        y0, y1 = max(y0, 150), min(y1, 2650)
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=couleur, lw=0.8))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, nom.split("_")[1], color=couleur,
                ha="center", va="center", fontsize=7)


def _carte(ax, x, y, titre, bins=60):
    from matplotlib.colors import LogNorm

    ax.hist2d(x, y, bins=bins, range=[[150, 2550], [100, 2700]], cmap="magma",
              norm=LogNorm(), rasterized=True)
    _dessiner_zones(ax)
    ax.set_xlim(150, 2550); ax.set_ylim(2700, 100)          # y vers le bas, comme l'image
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(titre, fontsize=8)


def tracer_zones(pred: pd.DataFrame, fichier: str | None = "enclos_zones.png") -> None:
    """Carte d'occupation de toutes les souris avec les zones superposées, et la part
    du temps passée dans chaque zone. À regarder une fois pour valider les zones."""
    import matplotlib.pyplot as plt

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw={"width_ratios": [1.1, 1]})
    _carte(ax, pred["pos_x"], pred["pos_y"], "Occupation de toutes les souris", bins=90)
    parts = pred["zone"].value_counts(normalize=True).reindex(ZONES).fillna(0) * 100
    ax2.barh(parts.index[::-1], parts.values[::-1], color="#5b7fa6")
    for i, v in enumerate(parts.values[::-1]):
        ax2.text(v + 0.5, i, f"{v:.1f} %", va="center", fontsize=8)
    ax2.set_xlabel("Part du temps (%)")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    _sauver(fig, fichier)


def cartes_clusters(pred: pd.DataFrame, clusters=None, colonne: str = "comportement",
                    fichier: str | None = "enclos_clusters.png", n_colonnes: int = 6) -> None:
    """Une carte d'occupation par cluster (petits multiples), zones superposées.
    Le titre indique la zone la plus surreprésentée et son enrichissement."""
    import matplotlib.pyplot as plt

    if clusters is None:
        clusters = sorted(c for c in pred[colonne].unique() if c >= 0)
    enrich = zones_par_cluster(pred, colonne)
    n_lignes = int(np.ceil((len(clusters) + 1) / n_colonnes))
    fig, axes = plt.subplots(n_lignes, n_colonnes, figsize=(2.3 * n_colonnes, 2.5 * n_lignes))
    axes = np.atleast_1d(axes).ravel()
    _carte(axes[0], pred["pos_x"], pred["pos_y"], "toutes les frames")
    for ax, c in zip(axes[1:], clusters):
        d = pred[pred[colonne] == c]
        z = enrich.loc[c, "zone_preferee"]
        _carte(ax, d["pos_x"], d["pos_y"],
               f"cluster {c} ({len(d) / len(pred):.1%})\n{z} ×{enrich.loc[c, z]:.1f}")
    for ax in axes[len(clusters) + 1:]:
        ax.axis("off")
    fig.tight_layout()
    _sauver(fig, fichier)


def _sauver(fig, fichier):
    import matplotlib.pyplot as plt

    if fichier:
        fig.savefig(fichier, dpi=130)
        print(f"Graphique enregistré : {fichier}")
    else:
        plt.show()
    plt.close(fig)