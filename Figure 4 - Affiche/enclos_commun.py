"""
Outils communs pour les cartes de l'enclos (copie autonome, indépendante du code B-SOiD).

Géométrie de l'enclos (pixels, origine en haut à gauche, y vers le bas), zones
(grilles, roues, bordure, centre), et figure à 3 panneaux : occupation de toutes les
souris, groupes candidats réunis (≥ 80 % Other), groupe Running le plus concentré au centre.
Mêmes calculs et même style que la figure 2 de B-SOiD (figures_poster.py).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Rectangle

# --- Géométrie (identique à enclos.py du code B-SOiD) ------------------------------
MURS = {"x_min": 250, "x_max": 2440, "y_min": 330, "y_max": 2440}
LARGEUR_BORDURE = 150
ROUES = {"roue_NO": (740, 900), "roue_NE": (1770, 1020),
         "roue_SO": (850, 1840), "roue_SE": (1840, 1930)}
RAYON_ROUE = 230
GRILLES = {"grille_N": (1450, 1800, 0, 330), "grille_S": (850, 1250, 2440, 3000)}

# --- Réglages de la figure ---------------------------------------------------------
ACTIONS = ["Running", "Grooming", "Rearing", "Interacting", "Other"]
SEUIL_CANDIDAT = 0.8
BINS = 32
ETENDUE = [[150, 2550], [100, 2700]]
CM = 1 / 2.54
plt.rcParams.update({
    "font.size": 20, "axes.titlesize": 21, "axes.labelsize": 20,
    "xtick.labelsize": 19, "ytick.labelsize": 18, "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,
})


def zone(x, y) -> np.ndarray:
    """Nom de la zone de chaque point (priorité : grille, roue, bordure, centre)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    z = np.full(len(x), "centre", dtype=object)
    m = MURS
    pres_mur = ((x < m["x_min"] + LARGEUR_BORDURE) | (x > m["x_max"] - LARGEUR_BORDURE)
                | (y < m["y_min"] + LARGEUR_BORDURE) | (y > m["y_max"] - LARGEUR_BORDURE))
    z[pres_mur] = "bordure"
    for nom, (cx, cy) in ROUES.items():
        z[np.hypot(x - cx, y - cy) < RAYON_ROUE] = nom
    for nom, (x0, x1, y0, y1) in GRILLES.items():
        z[(x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)] = nom
    return z


def pct(v: float) -> str:
    return f"{100 * v:.0f} %"


def _virgule(v: float) -> str:
    return f"{v:.1f}".replace(".", ",")


def _enrichissement_zone(sous: pd.DataFrame, tous: pd.DataFrame, zones: list) -> float:
    """Part du temps du sous-ensemble dans les zones / part du temps de toutes les souris."""
    return sous["zone"].isin(zones).mean() / tous["zone"].isin(zones).mean()


def _dessiner_enclos(ax) -> None:
    m = MURS
    style = dict(fill=False, ec="#1b9fbf", lw=1.6)
    ax.add_patch(Rectangle((m["x_min"], m["y_min"]), m["x_max"] - m["x_min"],
                           m["y_max"] - m["y_min"], **style))
    for cx, cy in ROUES.values():
        ax.add_patch(Circle((cx, cy), RAYON_ROUE, **style))
    for x0, x1, y0, y1 in GRILLES.values():
        y0, y1 = max(y0, 150), min(y1, 2650)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, **style))


def _cadre(ax, titre: str) -> None:
    _dessiner_enclos(ax)
    ax.set_xlim(150, 2550); ax.set_ylim(2700, 100)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(titre, fontsize=19, pad=8, linespacing=1.3)


def _occupation(ax, d: pd.DataFrame, titre: str) -> None:
    ax.set_facecolor("black")
    ax.hist2d(d["pos_x"], d["pos_y"], bins=BINS, range=ETENDUE, cmap="magma",
              norm=LogNorm(), rasterized=True)
    _cadre(ax, titre)


def _enrichissement(ax, d_groupe: pd.DataFrame, d_tous: pd.DataFrame, titre: str,
                    min_images: int = 30):
    """Rapport (part du temps du groupe dans la case) / (part du temps de toutes les
    souris), en log2, coloré de ×1 (blanc) à ×8 ; cases < min_images en gris."""
    h_g, xe, ye = np.histogram2d(d_groupe["pos_x"], d_groupe["pos_y"], bins=BINS, range=ETENDUE)
    h_t, _, _ = np.histogram2d(d_tous["pos_x"], d_tous["pos_y"], bins=BINS, range=ETENDUE)
    with np.errstate(divide="ignore", invalid="ignore"):
        rapport = (h_g / h_g.sum()) / (h_t / h_t.sum())
        lr = np.log2(np.where(rapport > 0, rapport, 1 / 16))
    lr = np.ma.masked_where(h_t < min_images, np.clip(lr, 0, 3))
    ax.set_facecolor("#bdbdbd")
    im = ax.imshow(lr.T, extent=[xe[0], xe[-1], ye[-1], ye[0]], cmap="Reds",
                   vmin=0, vmax=3, interpolation="nearest", rasterized=True)
    _cadre(ax, titre)
    return im


def figure_enclos(d: pd.DataFrame, sortie: Path) -> dict:
    """d : une ligne par souris et par image, colonnes groupe, action, pos_x, pos_y, zone."""
    d = d[d["groupe"] >= 0]
    compo = pd.crosstab(d["groupe"], d["action"], normalize="index").reindex(columns=ACTIONS, fill_value=0)
    candidats = sorted(compo.index[compo["Other"] >= SEUIL_CANDIDAT])
    course = compo.index[compo[ACTIONS].idxmax(axis=1) == "Running"]
    centre = {c: _enrichissement_zone(d[d["groupe"] == c], d, ["centre"]) for c in course}
    course = sorted(centre, key=centre.get, reverse=True)[:1]

    panneaux = []
    if candidats:
        cand = d[d["groupe"].isin(candidats)]
        x = max(_enrichissement_zone(cand, d, ["grille_N"]), _enrichissement_zone(cand, d, ["grille_S"]))
        noms = ", ".join(f"R{c}" for c in candidats)
        panneaux.append((cand, f"Candidats ({noms}) :\n{pct((cand['action'] == 'Other').mean())} "
                               f"Other, grilles ×{_virgule(x)}"))
    for c in course:
        panneaux.append((d[d["groupe"] == c], f"R{c} : {pct(compo.loc[c, 'Running'])} Running\n"
                                              f"centre ×{_virgule(centre[c])}"))

    n = len(panneaux) + 1
    fig, axes = plt.subplots(1, n, figsize=(13 * n * CM, 17 * CM))
    _occupation(axes[0], d, "Occupation de\ntoutes les souris")
    im = None
    for ax, (donnees, titre) in zip(axes[1:], panneaux):
        im = _enrichissement(ax, donnees, d, titre)
    fig.tight_layout(w_pad=1.0, rect=(0, 0.16, 1, 1))
    cax = fig.add_axes([0.2, 0.07, 0.6, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 1, 2, 3])
    cb.set_ticklabels(["×1 ou moins", "×2", "×4", "×8"])
    cb.set_label("Surreprésentation du regroupement par rapport à toutes les souris")
    sortie.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(sortie, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Figure enregistrée :", sortie)
    return {"candidats": candidats, "course": course}
