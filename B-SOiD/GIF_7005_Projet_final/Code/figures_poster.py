"""
Deux figures condensées pour l'affiche (comparaison B-SOiD / VAME / Keypoint-MoSeq).

  Figure 1 — poster_contingence : clusters × actions MART (proportion de chaque action
             dans chaque cluster), sur la vidéo de validation. Comparable d'une méthode à l'autre : VAME et
             Keypoint-MoSeq peuvent produire la même figure avec leurs motifs/syllabes.
  Figure 2 — poster_enclos : où se produisent les candidats (≥ 80 % Other sur la
             validation, réunis) et le cluster de course, sur toutes les vidéos.

Les figures sont dessinées à leur taille réelle sur l'affiche (A1), avec des polices
lisibles à 1–2 m. Elles sont enregistrées en PDF (vectoriel, pour LaTeX) et en PNG.

Utilisation :
    python figures_poster.py              # relance la variante « base », puis dessine
ou, depuis une console où le pipeline a déjà tourné :
    from figures_poster import figure_contingence, figure_enclos
    figure_contingence(pred);  figure_enclos(pred)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Rectangle

from enclos import MURS, NICHES, RAYON_STRUCTURE, STRUCTURES, zones_par_cluster

DOSSIER = Path(__file__).resolve().parent / "resultats" / "poster"
ACTIONS = ["Running", "Grooming", "Rearing", "Interacting", "Other"]
SEUIL_CANDIDAT = 0.8          # même seuil que evaluation.decouverte
VIDEO_VAL = "14-20-02"        # vidéo de validation : contingence et choix des candidats
CM = 1 / 2.54                 # matplotlib travaille en pouces

plt.rcParams.update({
    "font.size": 20, "axes.titlesize": 21, "axes.labelsize": 20,
    "xtick.labelsize": 19, "ytick.labelsize": 18, "font.family": "DejaVu Sans",
    "pdf.fonttype": 42,       # polices intégrées et modifiables dans le PDF
})


def g(action: str) -> str:
    """Nom d'une action MART tel qu'affiché sur les figures."""
    return action


def pct(v: float, decimales: int = 0) -> str:
    """Pourcentage au format français : 0.734 → « 73 % »."""
    return f"{100 * v:.{decimales}f}".replace(".", ",") + " %"


def _enregistrer(fig, nom: str) -> None:
    DOSSIER.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(DOSSIER / f"{nom}.{ext}", dpi=300, bbox_inches="tight")
    print(f"Figure enregistrée : {DOSSIER / nom}.pdf / .png")
    plt.close(fig)


# ===========================================================================
# Figure 1 — clusters × actions MART
# ===========================================================================
def _composition(pred: pd.DataFrame, colonne: str) -> pd.DataFrame:
    d = pred[(pred[colonne] >= 0) & pred["action"].notna()]
    return pd.crosstab(d[colonne], d["action"], normalize="index").reindex(columns=ACTIONS, fill_value=0)


def table_contingence(pred: pd.DataFrame, colonne: str = "comportement",
                      pred_etiquetage: pd.DataFrame | None = None) -> pd.DataFrame:
    """Proportion de chaque action MART dans chaque cluster (lignes = clusters, somme = 1),
    + taille du cluster, action dominante et statut de candidat.
    pred_etiquetage : données où l'on choisit l'action dominante de chaque cluster
    (l'entraînement, comme pour les F1) ; par défaut, `pred` lui-même."""
    d = pred[(pred[colonne] >= 0) & pred["action"].notna()]
    tab = _composition(pred, colonne)
    tab["taille"] = d[colonne].value_counts(normalize=True)
    if pred_etiquetage is None:
        tab["dominante"] = tab[ACTIONS].idxmax(axis=1)
    else:
        dominante = _composition(pred_etiquetage, colonne)[ACTIONS].idxmax(axis=1)
        tab["dominante"] = dominante.reindex(tab.index).fillna(tab[ACTIONS].idxmax(axis=1))
    tab["purete"] = [tab.loc[c, a] for c, a in zip(tab.index, tab["dominante"])]
    tab["candidat"] = tab["Other"] >= SEUIL_CANDIDAT
    # groupes d'affichage : actions connues, puis Other « candidats », puis Other mixtes
    cand, mixte = f"Candidats\n(≥ 80 % {g('Other')})", f"{g('Other')} (mixte)"
    tab["groupe"] = np.where(tab["candidat"], cand,
                             np.where(tab["dominante"] == "Other", mixte, tab["dominante"].map(g)))
    ordre = [g(a) for a in ACTIONS[:-1]] + [cand, mixte]
    tab["rang_groupe"] = tab["groupe"].map({g: i for i, g in enumerate(ordre)})
    return tab.sort_values(["rang_groupe", "purete"], ascending=[True, False])


def figure_contingence(pred: pd.DataFrame, colonne: str = "comportement",
                       nom: str = "poster_contingence",
                       pred_etiquetage: pd.DataFrame | None = None) -> pd.DataFrame:
    tab = table_contingence(pred, colonne, pred_etiquetage)
    M = tab[ACTIONS].to_numpy()
    n = len(tab)

    fig, ax = plt.subplots(figsize=(26 * CM, (4 + 1.25 * n) * CM))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")

    # valeurs dans les cases (≥ 10 %), en blanc sur fond foncé
    for i in range(n):
        for j in range(len(ACTIONS)):
            v = M[i, j]
            if v >= 0.10:
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=16,
                        color="white" if v > 0.55 else "#1f2d3d")

    # étiquettes de lignes : numéro du cluster + taille
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"R{c}  ({pct(t, 1)})" for c, t in zip(tab.index, tab["taille"])])
    ax.set_xticks(range(len(ACTIONS)))
    ax.set_xticklabels([g(a) for a in ACTIONS])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)

    # séparateurs et noms des groupes, à droite
    groupes = tab["groupe"].to_numpy()
    debut = 0
    for i in range(1, n + 1):
        if i == n or groupes[i] != groupes[i - 1]:
            if i < n:
                ax.axhline(i - 0.5, color="#333333", lw=2)
            milieu = (debut + i - 1) / 2
            candidat = groupes[i - 1].startswith("Candidats")
            ax.annotate(groupes[i - 1], xy=(len(ACTIONS) - 0.4, milieu), xycoords="data",
                        xytext=(12, 0), textcoords="offset points", va="center", ha="left",
                        fontsize=19, fontweight="bold" if candidat else "normal",
                        color="#b4005a" if candidat else "#333333", annotation_clip=False)
            debut = i

    # mise en évidence des candidats (cadre autour de leur bloc)
    lignes_cand = np.flatnonzero(tab["candidat"].to_numpy())
    if len(lignes_cand):
        ax.add_patch(Rectangle((-0.5, lignes_cand.min() - 0.5), len(ACTIONS), len(lignes_cand),
                               fill=False, ec="#b4005a", lw=4, clip_on=False))

    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.035, pad=0.03, aspect=40)
    cb.set_label("Proportion des images du regroupement (%)\n"
                 "valeurs inférieures à 10 % non affichées", linespacing=1.5)
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1])
    cb.set_ticklabels(["0", "25", "50", "75", "100"])
    _enregistrer(fig, nom)
    return tab


# ===========================================================================
# Figure 2 — cartes de l'enclos
# ===========================================================================
def _dessiner_enclos(ax) -> None:
    m, b = MURS, 150
    style = dict(fill=False, ec="#1b9fbf", lw=1.6)
    ax.add_patch(Rectangle((m["x_min"], m["y_min"]), m["x_max"] - m["x_min"], m["y_max"] - m["y_min"], **style))
    for cx, cy in STRUCTURES.values():
        ax.add_patch(Circle((cx, cy), RAYON_STRUCTURE, **style))
    for x0, x1, y0, y1 in NICHES.values():
        y0, y1 = max(y0, 150), min(y1, 2650)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, **style))


BINS = 32                                  # cases de la carte (≈ 75 px, une demi-longueur de corps)
ETENDUE = [[150, 2550], [100, 2700]]


def _occupation(ax, d: pd.DataFrame, titre: str) -> None:
    """Carte de référence : où toutes les souris passent leur temps (échelle log)."""
    ax.set_facecolor("black")
    ax.hist2d(d["pos_x"], d["pos_y"], bins=BINS, range=ETENDUE, cmap="magma",
              norm=LogNorm(), rasterized=True)
    _cadre(ax, titre)


def _enrichissement(ax, d_cluster: pd.DataFrame, d_tous: pd.DataFrame, titre: str,
                    min_frames: int = 30):
    """Carte d'enrichissement : part du temps du cluster dans chaque case divisée par
    la part du temps de toutes les souris (log2). Seule la surreprésentation est colorée
    (blanc = ×1 ou moins, rouge foncé = ×8) ; les cases presque jamais visitées
    (< min_frames) restent grises."""
    h_c, xe, ye = np.histogram2d(d_cluster["pos_x"], d_cluster["pos_y"], bins=BINS, range=ETENDUE)
    h_t, _, _ = np.histogram2d(d_tous["pos_x"], d_tous["pos_y"], bins=BINS, range=ETENDUE)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = (h_c / h_c.sum()) / (h_t / h_t.sum())
        lr = np.log2(np.where(ratio > 0, ratio, 1 / 16))
    lr = np.ma.masked_where(h_t < min_frames, np.clip(lr, 0, 3))
    ax.set_facecolor("#bdbdbd")
    im = ax.imshow(lr.T, extent=[xe[0], xe[-1], ye[-1], ye[0]], cmap="Reds",
                   vmin=0, vmax=3, interpolation="nearest", rasterized=True)
    _cadre(ax, titre)
    return im


def _cadre(ax, titre: str) -> None:
    _dessiner_enclos(ax)
    ax.set_xlim(150, 2550); ax.set_ylim(2700, 100)
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(titre, fontsize=19, pad=8, linespacing=1.3)


def validation(pred: pd.DataFrame) -> pd.DataFrame:
    """Lignes de la vidéo de validation seulement."""
    return pred[pred["enregistrement"] == VIDEO_VAL]


def choisir_clusters(pred: pd.DataFrame, colonne: str = "comportement",
                     pred_composition: pd.DataFrame | None = None,
                     pred_etiquetage: pd.DataFrame | None = None) -> dict:
    """Choix automatique : tous les clusters candidats (≥ 80 % Other), réunis dans un
    seul panneau, et le cluster Running le plus concentré au centre (contraste).
    La composition (part d'Other, action dominante) est calculée sur `pred_composition`
    (la validation, comme la contingence et le tableau) ; les lieux, sur `pred`."""
    tab = table_contingence(pred if pred_composition is None else pred_composition, colonne,
                            pred_etiquetage)
    enr = zones_par_cluster(pred, colonne)
    candidats = sorted(tab.index[tab["candidat"]])
    running = enr.loc[tab.index[tab["dominante"] == "Running"], "centre"].sort_values(ascending=False)
    return {"candidats": candidats, "course": list(running.index[:1]), "tab": tab, "enr": enr}


def _enrichissement_zone(sous: pd.DataFrame, tous: pd.DataFrame, zones: list[str]) -> float:
    """Part du temps du sous-ensemble dans les zones / part du temps de toutes les souris."""
    return sous["zone"].isin(zones).mean() / tous["zone"].isin(zones).mean()


def _virgule(v: float) -> str:
    return f"{v:.1f}".replace(".", ",")


def figure_enclos(pred: pd.DataFrame, colonne: str = "comportement",
                  nom: str = "poster_enclos", pred_composition: pd.DataFrame | None = None,
                  pred_etiquetage: pd.DataFrame | None = None) -> dict:
    """Trois panneaux sur une ligne : occupation de toutes les souris, tous les
    candidats réunis, et le cluster Running le plus concentré au centre.
    Les cartes utilisent `pred` (toutes les vidéos) ; le choix des candidats et les
    pourcentages des titres utilisent `pred_composition` (la validation)."""
    choix = choisir_clusters(pred, colonne, pred_composition, pred_etiquetage)
    tab, enr = choix["tab"], choix["enr"]
    d = pred[pred[colonne] >= 0]

    panneaux = []
    if choix["candidats"]:
        cand = d[d[colonne].isin(choix["candidats"])]
        compo = cand if pred_composition is None else \
            pred_composition[pred_composition[colonne].isin(choix["candidats"])]
        part_other = (compo["action"] == "Other").mean()
        x = max(_enrichissement_zone(cand, d, ["niche_N"]), _enrichissement_zone(cand, d, ["niche_S"]))
        noms = ", ".join(f"R{c}" for c in choix["candidats"])
        panneaux.append((cand, f"Candidats ({noms}) :\n{pct(part_other)} {g('Other')}, grilles ×{_virgule(x)}"))
    for c in choix["course"]:
        panneaux.append((d[d[colonne] == c],
                         f"R{c} : {pct(tab.loc[c, 'Running'])} {g('Running')}\n"
                         f"centre ×{_virgule(enr.loc[c, 'centre'])}"))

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
    _enregistrer(fig, nom)
    return choix


if __name__ == "__main__":
    from pipeline import executer

    resultats = executer("base", figures=False)
    pred = resultats["pred"]
    val = validation(pred)
    train = pred[pred["enregistrement"] != VIDEO_VAL]

    # Figure 1 : contingence sur la validation (comme l'AMI, les F1 et le tableau) ;
    # l'action de chaque groupe est celle apprise sur l'entraînement, comme pour les F1
    tab = figure_contingence(val, pred_etiquetage=train)
    # Figure 2 : cartes sur toutes les vidéos, candidats choisis sur la validation
    choix = figure_enclos(pred, pred_etiquetage=train)

    print(tab[ACTIONS + ["taille", "groupe"]].round(2).to_string())
    print("Candidats sur la validation (pour le tableau) :", len(choix["candidats"]), choix["candidats"])
    print("Cluster de course de la figure 2 :", choix["course"])