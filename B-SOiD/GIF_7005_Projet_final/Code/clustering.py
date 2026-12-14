"""
Étape 5 — Clustering de l'espace UMAP avec HDBSCAN (B-SOiD).

HDBSCAN regroupe les zones denses de l'espace UMAP. Les points situés entre ces
zones reçoivent l'étiquette -1 (« bruit ») : ils seront exclus de l'entraînement
de la forêt aléatoire (étape 6), qui leur attribuera ensuite un comportement.

Paramètre principal : min_cluster_size, la taille minimale d'un cluster.
B-SOiD la fait varier entre 0,5 % et 1 % des points et retient la valeur qui
donne le PLUS GRAND NOMBRE de clusters.

Utilisation depuis main.py :
    from clustering import balayer, clusteriser, contingence, tracer_clusters
    tableau = balayer(embedding)
    etiquettes = clusteriser(embedding, tableau)
"""
import inspect

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.metrics import silhouette_score

POURCENTAGES = np.round(np.linspace(0.5, 1.0, 6), 2)   # min_cluster_size en % des points
METHODE = "leaf"     # voir explication dans clusteriser()
MIN_SAMPLES = None   # None = valeur par défaut de HDBSCAN (= min_cluster_size)
GRAINE = 42


def _hdbscan(embedding: np.ndarray, pourcentage: float, methode: str,
             min_samples: int | None) -> np.ndarray:
    taille_min = max(2, int(round(pourcentage / 100 * len(embedding))))
    options = dict(min_cluster_size=taille_min, min_samples=min_samples,
                   cluster_selection_method=methode)
    if "copy" in inspect.signature(HDBSCAN).parameters:   # évite un FutureWarning (sklearn >= 1.8)
        options["copy"] = True
    return HDBSCAN(**options).fit_predict(embedding)


def _silhouette(embedding: np.ndarray, etiquettes: np.ndarray, n_max: int = 10_000,
                graine: int = GRAINE) -> float:
    """Silhouette sur les points non-bruit (sous-échantillon : le calcul est en n²)."""
    ok = np.flatnonzero(etiquettes >= 0)
    if len(np.unique(etiquettes[ok])) < 2:
        return np.nan
    rng = np.random.default_rng(graine)
    choix = rng.choice(ok, size=min(n_max, len(ok)), replace=False)
    return float(silhouette_score(embedding[choix], etiquettes[choix]))


def balayer(embedding: np.ndarray, pourcentages=POURCENTAGES, methode: str = METHODE,
            min_samples: int | None = MIN_SAMPLES, afficher: bool = True) -> pd.DataFrame:
    """Lance HDBSCAN pour chaque valeur de min_cluster_size (en % des points) et
    résume le résultat : nombre de clusters, proportion de bruit, taille du plus
    gros cluster, silhouette."""
    lignes = []
    for p in pourcentages:
        etiquettes = _hdbscan(embedding, p, methode, min_samples)
        ok = etiquettes >= 0
        n = int(etiquettes.max() + 1)
        lignes.append({
            "pourcentage": p,
            "min_cluster_size": max(2, int(round(p / 100 * len(embedding)))),
            "n_clusters": n,
            "bruit": round(1 - ok.mean(), 3),
            "plus_gros": round(np.bincount(etiquettes[ok]).max() / len(etiquettes), 3) if n else np.nan,
            "silhouette": round(_silhouette(embedding, etiquettes), 3),
        })
    tableau = pd.DataFrame(lignes)
    if afficher:
        print(f"=== HDBSCAN ({methode}, min_samples={min_samples}) sur {len(embedding):,} points ===")
        print(tableau.to_string(index=False))
    return tableau


def choisir_pourcentage(tableau: pd.DataFrame) -> float:
    """Règle de B-SOiD : la valeur qui donne le plus de clusters.
    En cas d'égalité, la plus grande (clusters plus robustes)."""
    meilleur = tableau[tableau["n_clusters"] == tableau["n_clusters"].max()]
    return float(meilleur["pourcentage"].max())


def clusteriser(embedding: np.ndarray, tableau: pd.DataFrame | None = None,
                pourcentage: float | None = None, methode: str = METHODE,
                min_samples: int | None = MIN_SAMPLES) -> np.ndarray:
    """Étiquettes HDBSCAN finales (−1 = bruit).

    pourcentage : min_cluster_size en % des points. Si None, choisi dans `tableau`
                  (résultat de balayer) avec la règle de B-SOiD.

    methode :
      "eom"  (défaut de HDBSCAN) garde les clusters les plus stables de la hiérarchie.
             Sur nos données, il ne trouve que 2 clusters : « repos » et « tout le reste »,
             parce que le reste forme une seule masse dense et continue.
      "leaf" garde les clusters les plus fins de la hiérarchie : beaucoup plus de
             comportements distincts, mais davantage de points classés en bruit.
    """
    if pourcentage is None:
        if tableau is None:
            raise ValueError("Donnez `pourcentage` ou le `tableau` produit par balayer().")
        pourcentage = choisir_pourcentage(tableau)
    etiquettes = _hdbscan(embedding, pourcentage, methode, min_samples)
    ok = etiquettes >= 0
    print(f"HDBSCAN retenu : {methode}, min_cluster_size = {pourcentage} % → "
          f"{etiquettes.max() + 1} clusters, {100 * (1 - ok.mean()):.0f} % de bruit")
    return etiquettes


# ---------------------------------------------------------------------------
# Inspection des clusters (les actions MART servent ici uniquement à interpréter)
# ---------------------------------------------------------------------------
def contingence(etiquettes: np.ndarray, actions: pd.Series) -> pd.DataFrame:
    """Pour chaque cluster : taille, action MART dominante et sa proportion,
    puis la répartition complète des actions. Les clusters dominés par « Other »
    sont des candidats de comportements que MART ne distingue pas."""
    tab = pd.crosstab(pd.Series(etiquettes, name="cluster"),
                      pd.Series(np.asarray(actions), name="action"), normalize="index")
    tab = tab.drop(index=-1, errors="ignore")
    resume = pd.DataFrame({
        "taille_%": (pd.Series(etiquettes).value_counts(normalize=True)
                       .reindex(tab.index) * 100).round(1),
        "action_dominante": tab.idxmax(axis=1),
        "purete": tab.max(axis=1).round(2),
    })
    return pd.concat([resume, tab.round(2)], axis=1).sort_values("taille_%", ascending=False)


def tracer_clusters(coords_2d: np.ndarray, etiquettes: np.ndarray,
                    fichier: str | None = None,
                    titre: str = "Clusters HDBSCAN (projection UMAP 2D)") -> None:
    """Nuage UMAP 2D coloré par cluster ; le bruit est en gris clair.
    Le numéro de chaque cluster est écrit à sa position médiane."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 7))
    bruit = etiquettes < 0
    ax.scatter(coords_2d[bruit, 0], coords_2d[bruit, 1], s=1, color="#d0d0d0",
               alpha=0.3, rasterized=True, label=f"bruit ({bruit.mean():.0%})")
    couleurs = plt.get_cmap("tab20")
    for c in range(etiquettes.max() + 1):
        m = etiquettes == c
        ax.scatter(coords_2d[m, 0], coords_2d[m, 1], s=1, alpha=0.6,
                   color=couleurs(c % 20), rasterized=True)
        x, y = np.median(coords_2d[m], axis=0)
        ax.text(x, y, str(c), fontsize=9, weight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    ax.set_title(titre)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(markerscale=8, frameon=False, loc="lower left")
    fig.tight_layout()
    if fichier:
        fig.savefig(fichier, dpi=150)
        print(f"Graphique enregistré : {fichier}")
    else:
        plt.show()
    plt.close(fig)