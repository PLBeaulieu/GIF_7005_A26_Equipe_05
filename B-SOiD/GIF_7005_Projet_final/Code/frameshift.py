"""
Étape 7 — Prédiction en « frameshift » (B-SOiD, Algorithme 2) et nettoyage des épisodes.

Problème : les fenêtres de l'étape 2 regroupent F = 3 frames ; une prédiction par
fenêtre ne donne qu'un comportement toutes les 3 frames (~107 ms).
Solution de B-SOiD : refaire les fenêtres F fois en les décalant d'une frame
(décalage 0, 1, ..., F-1), prédire chaque version avec la forêt aléatoire, puis
entrelacer les prédictions. Chaque frame reçoit le comportement prédit pour la
fenêtre qui COMMENCE à cette frame → résolution native de 28 Hz.

Ensuite, les épisodes (suites de frames consécutives avec le même comportement)
de moins de 3 frames sont considérés comme des erreurs ponctuelles et remplacés
par le comportement de l'épisode précédent (B-SOiD : « at least three samples »).

Utilisation depuis main.py :
    from frameshift import predire_frameshift, filtrer_episodes, resumer_episodes
    pred = predire_frameshift(frames, colonnes, foret, pretraitement)
    pred = filtrer_episodes(pred)
"""
import numpy as np
import pandas as pd

from classifieur import predire
from preparation import FPS, FRAME_COL, ID_COL
from sous_echantillonnage import F, regrouper_fenetres

CLE_SEGMENT = ["enregistrement", "segment"]
DUREE_MIN_EPISODE = 3   # frames (B-SOiD : au moins 3 échantillons)


# ---------------------------------------------------------------------------
# Algorithme 2
# ---------------------------------------------------------------------------
def predire_frameshift(frames: pd.DataFrame, colonnes: list[str], foret, pretraitement,
                       taille: int = F) -> pd.DataFrame:
    """Une prédiction par frame, par entrelacement de `taille` décalages.

    frames  : sortie de l'étape 1 (une ligne par frame, avec les 64 caractéristiques)
    pretraitement : Pretraitement appris à l'étape 2 (standardisation + pondération),
                    réappliqué tel quel aux fenêtres décalées
    Renvoie une ligne par frame avec : comportement, confiance, decalage (d'où vient
    la prédiction). Les frames sans fenêtre (1re frame d'un segment, fin de segment)
    reçoivent le comportement de la frame prédite la plus proche dans le même segment.
    """
    morceaux = []
    for decalage in range(taille):
        fen = regrouper_fenetres(frames, colonnes, taille=taille, decalage=decalage)
        fen = pretraitement.transformer(fen)
        comportement, confiance = predire(foret, fen, colonnes, avec_confiance=True)
        morceaux.append(pd.DataFrame({
            "enregistrement": fen["enregistrement"].to_numpy(),
            "segment": fen["segment"].to_numpy(),
            FRAME_COL: fen["frame_debut"].to_numpy(),   # la fenêtre étiquette sa 1re frame
            "comportement": comportement,
            "confiance": confiance,
            "decalage": decalage,
        }))
        print(f"Frameshift : décalage {decalage} → {len(fen):,} fenêtres prédites")
    predictions = pd.concat(morceaux, ignore_index=True)

    # On repart de toutes les frames pour n'en oublier aucune
    infos = ["enregistrement", "split", ID_COL, "segment", FRAME_COL]
    infos += [c for c in ("action",) if c in frames.columns]
    pred = (frames[infos]
            .merge(predictions, on=CLE_SEGMENT + [FRAME_COL], how="left", validate="one_to_one")
            .sort_values(CLE_SEGMENT + [FRAME_COL])
            .reset_index(drop=True))

    # Frames sans prédiction : comportement de la frame prédite voisine (même segment)
    pred["predite"] = pred["comportement"].notna()
    pred[["comportement", "confiance"]] = (pred.groupby(CLE_SEGMENT)[["comportement", "confiance"]]
                                               .transform(lambda c: c.ffill().bfill()))
    sans = pred["comportement"].isna()
    if sans.any():   # segments trop courts pour contenir une seule fenêtre
        print(f"Frameshift : {sans.sum():,} frames dans des segments trop courts, laissées sans comportement")
    pred["comportement"] = pred["comportement"].fillna(-1).astype(int)
    print(f"Frameshift : {pred['predite'].mean():.1%} des frames prédites directement, "
          f"{(~pred['predite'] & ~sans).mean():.1%} complétées par voisinage")
    return pred


def predire_sans_frameshift(frames: pd.DataFrame, colonnes: list[str], foret, pretraitement,
                            taille: int = F) -> pd.DataFrame:
    """Version de référence : un seul décalage, chaque prédiction recopiée sur les
    `taille` frames de sa fenêtre. Sert à mesurer ce qu'apporte le frameshift."""
    fen = pretraitement.transformer(regrouper_fenetres(frames, colonnes, taille=taille))
    fen["comportement"] = predire(foret, fen, colonnes)
    lignes = fen.loc[fen.index.repeat(taille), CLE_SEGMENT + ["frame_debut", "comportement"]]
    lignes[FRAME_COL] = lignes["frame_debut"] + np.tile(np.arange(taille), len(fen))
    return (frames[["enregistrement", "split", ID_COL, "segment", FRAME_COL]]
            .merge(lignes.drop(columns="frame_debut"), on=CLE_SEGMENT + [FRAME_COL], how="inner"))


# ---------------------------------------------------------------------------
# Épisodes
# ---------------------------------------------------------------------------
def numeroter_episodes(pred: pd.DataFrame, colonne: str = "comportement") -> pd.Series:
    """Numéro d'épisode : change quand le comportement ou le segment change."""
    pred = pred.sort_values(CLE_SEGMENT + [FRAME_COL])
    nouveau = ((pred[colonne] != pred[colonne].shift())
               | (pred["segment"] != pred["segment"].shift())
               | (pred["enregistrement"] != pred["enregistrement"].shift()))
    return nouveau.cumsum()


def filtrer_episodes(pred: pd.DataFrame, duree_min: int = DUREE_MIN_EPISODE) -> pd.DataFrame:
    """Remplace les épisodes de moins de `duree_min` frames par le comportement de
    l'épisode précédent dans le même segment (ou du suivant, en début de segment).
    L'ancien comportement est conservé dans 'comportement_brut'."""
    pred = pred.sort_values(CLE_SEGMENT + [FRAME_COL]).reset_index(drop=True)
    pred["comportement_brut"] = pred["comportement"]

    episode = numeroter_episodes(pred)
    duree = episode.map(episode.value_counts())
    court = (duree < duree_min) & (pred["comportement"] >= 0)

    corrige = pred["comportement"].astype(float).mask(court)
    corrige = corrige.groupby([pred[c] for c in CLE_SEGMENT]).transform(lambda c: c.ffill().bfill())
    pred["comportement"] = corrige.fillna(pred["comportement_brut"]).astype(int)

    print(f"Épisodes < {duree_min} frames ({1000 * duree_min / FPS:.0f} ms) : "
          f"{court.mean():.1%} des frames réattribuées")
    return pred


def resumer_episodes(pred: pd.DataFrame, colonne: str = "comportement") -> pd.DataFrame:
    """Par comportement : nombre d'épisodes, durée médiane et moyenne (en secondes),
    part du temps total."""
    pred = pred.sort_values(CLE_SEGMENT + [FRAME_COL]).reset_index(drop=True)
    episodes = (pred.assign(episode=numeroter_episodes(pred, colonne))
                    .groupby("episode").agg(comportement=(colonne, "first"),
                                            frames=(FRAME_COL, "size")))
    if pd.api.types.is_numeric_dtype(episodes["comportement"]):
        episodes = episodes[episodes["comportement"] >= 0]   # frames sans comportement exclues
    episodes["duree_s"] = episodes["frames"] / FPS
    resume = episodes.groupby("comportement").agg(
        n_episodes=("duree_s", "size"),
        duree_mediane_s=("duree_s", "median"),
        duree_moyenne_s=("duree_s", "mean"),
        temps_total=("frames", "sum"))
    resume["part_du_temps_%"] = (100 * resume.pop("temps_total") / len(pred)).round(1)
    return resume.round(2)


def statistiques_episodes(pred: pd.DataFrame, colonne: str = "comportement") -> dict:
    """Nombre total d'épisodes et durée médiane d'un épisode (toutes classes confondues)."""
    pred = pred.sort_values(CLE_SEGMENT + [FRAME_COL]).reset_index(drop=True)
    tailles = pred.groupby(numeroter_episodes(pred, colonne)).size() / FPS
    return {"n_episodes": len(tailles), "duree_mediane_s": round(float(tailles.median()), 2)}


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------
def tracer_ethogramme(versions: dict, enregistrement: str, souris: int,
                      debut_s: float = 0, duree_s: float = 30,
                      fichier: str | None = None) -> None:
    """Éthogramme d'une souris : une bande par version, en fonction du temps.

    versions : {nom de la bande: (DataFrame, colonne)}, par ex.
               {"MART": (pred, "action"), "frameshift": (pred, "comportement")}
    Un cluster a toujours la même couleur d'une bande à l'autre ; les actions MART
    ont leur propre palette, avec une légende."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    f0, f1 = int(debut_s * FPS), int((debut_s + duree_s) * FPS)
    clusters = plt.get_cmap("tab20").colors
    actions = plt.get_cmap("Set1").colors
    legende_actions = {}

    def couleur(v):
        if isinstance(v, str):                      # action MART
            if v not in legende_actions:
                legende_actions[v] = actions[len(legende_actions) % len(actions)]
            return legende_actions[v]
        return (0.85, 0.85, 0.85) if v < 0 else clusters[int(v) % 20]

    fig, axes = plt.subplots(len(versions), 1, figsize=(11, 0.9 * len(versions) + 1.2),
                             sharex=True, squeeze=False)
    for ax, (nom, (df, colonne)) in zip(axes[:, 0], versions.items()):
        d = df[(df["enregistrement"] == enregistrement) & (df[ID_COL] == souris)
               & df[FRAME_COL].between(f0, f1)].sort_values(FRAME_COL)
        ax.bar(d[FRAME_COL] / FPS, 1, width=1 / FPS, align="edge", linewidth=0,
               color=[couleur(v) for v in d[colonne]])
        ax.set_yticks([]); ax.set_ylabel(nom, rotation=0, ha="right", va="center")
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[-1, 0].set_xlabel("Temps (s)")
    if legende_actions:
        fig.legend([Patch(color=c) for c in legende_actions.values()], legende_actions.keys(),
                   loc="upper right", ncol=len(legende_actions), frameon=False, fontsize=8)
    fig.suptitle(f"Éthogramme : {enregistrement}, souris {souris}", fontsize=11, x=0.3)
    fig.tight_layout()
    if fichier:
        fig.savefig(fichier, dpi=150)
        print(f"Graphique enregistré : {fichier}")
    else:
        plt.show()
    plt.close(fig)