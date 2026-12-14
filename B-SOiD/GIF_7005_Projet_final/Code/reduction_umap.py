"""
Étape 4 — Réduction de dimension non linéaire avec UMAP (B-SOiD).

Paramètres de l'article : n_neighbors = 60, min_dist = 0.0, métrique euclidienne,
n_components = k (choisi par la PCA à l'étape 3).
  - min_dist = 0 : UMAP tasse les points semblables les uns contre les autres,
    ce qui facilite le clustering par densité (HDBSCAN, étape 5).

UMAP est lent sur des centaines de milliers de points : on l'ajuste sur un
sous-échantillon aléatoire des fenêtres d'entraînement. Les autres fenêtres
(et la validation) seront étiquetées plus tard par la forêt aléatoire (étape 6),
exactement comme dans B-SOiD.

Installation (une fois, dans le terminal Anaconda) :
    pip install umap-learn

Utilisation depuis main.py :
    from reduction_umap import ajuster_umap, umap_2d, tracer_umap
    echantillon, embedding, modele = ajuster_umap(train, colonnes, k)
"""
import inspect
from pathlib import Path

import numpy as np
import pandas as pd

N_VOISINS = 60          # n_neighbors de l'article
MIN_DIST = 0.0          # min_dist de l'article
N_ECHANTILLONS = 50_000 # taille du sous-échantillon d'entraînement (à ajuster selon la machine)
GRAINE = 42             # pour des résultats reproductibles


def sous_echantillonner(fen_train: pd.DataFrame, n: int = N_ECHANTILLONS,
                        graine: int = GRAINE) -> pd.DataFrame:
    """Tire `n` fenêtres au hasard, en gardant la même proportion pour chaque
    enregistrement (aucune vidéo n'est sur- ou sous-représentée)."""
    if n >= len(fen_train):
        return fen_train.copy()
    fraction = n / len(fen_train)
    return (fen_train.groupby("enregistrement", group_keys=False)
                     .sample(frac=fraction, random_state=graine))


# Tous les fichiers cache vont dans ce dossier (Code/cache/), quel que soit le dossier
# d'où le script est lancé. On peut le supprimer à tout moment : il sera recréé.
DOSSIER_CACHE = Path(__file__).resolve().parent / "cache"


def _umap_avec_cache(X: np.ndarray, n_composantes: int, graine: int,
                     cache: str | None) -> tuple[np.ndarray, object]:
    """Ajuste UMAP sur X, ou relit le résultat dans `cache` (nom de fichier, placé
    dans DOSSIER_CACHE) s'il a été calculé
    avec exactement les mêmes paramètres et les mêmes données."""
    signature = (f"dim={n_composantes}|n={len(X)}|graine={graine}|voisins={N_VOISINS}"
                 f"|min_dist={MIN_DIST}|somme={float(np.round(X.sum(), 3))}")

    if cache:
        DOSSIER_CACHE.mkdir(exist_ok=True)
        cache = DOSSIER_CACHE / Path(cache).name

    if cache and cache.exists():
        donnees = np.load(cache, allow_pickle=False)
        if str(donnees["signature"]) == signature:
            print(f"UMAP {n_composantes}D : relu depuis cache/{cache.name}")
            return donnees["embedding"], None

    import umap   # importé ici : le module se charge même si umap-learn n'est pas installé

    print(f"UMAP {n_composantes}D : ajustement sur {len(X):,} fenêtres "
          f"(n_neighbors={N_VOISINS}, min_dist={MIN_DIST})... quelques minutes")
    options = dict(n_components=n_composantes, n_neighbors=N_VOISINS, min_dist=MIN_DIST,
                   metric="euclidean", random_state=graine,
                   n_jobs=1)   # avec une graine fixe, UMAP ne peut utiliser qu'un cœur ;
                               # le préciser évite l'avertissement « n_jobs overridden to 1 »
    # umap-learn >= 0.6 : garder l'algorithme classique (celui des versions 0.5, utilisé
    # par B-SOiD) ; ce paramètre n'existe pas dans les versions antérieures.
    if "compatibility_layout" in inspect.signature(umap.UMAP).parameters:
        options["compatibility_layout"] = True
    modele = umap.UMAP(**options)
    embedding = modele.fit_transform(X)
    if cache:
        np.savez(cache, embedding=embedding, signature=signature)
        print(f"UMAP {n_composantes}D : enregistré dans cache/{cache.name}")
    return embedding, modele


def ajuster_umap(fen_train: pd.DataFrame, colonnes: list[str], k: int,
                 n: int = N_ECHANTILLONS, graine: int = GRAINE,
                 cache: str | None = "cache_umap.npz"
                 ) -> tuple[pd.DataFrame, np.ndarray, object]:
    """Ajuste UMAP à k dimensions sur un sous-échantillon de `fen_train`.

    Renvoie (echantillon, embedding, modele) :
      echantillon : les fenêtres utilisées (avec leurs infos : souris, frames, action...)
      embedding   : tableau (n, k) des coordonnées UMAP, dans le même ordre
      modele      : l'objet UMAP ajusté (None si l'embedding vient du cache)

    cache : fichier où l'embedding est enregistré. S'il existe et que les données et
            les paramètres n'ont pas changé, il est relu au lieu de refaire UMAP.
            Tout changement (k, PONDERER, données...) relance le calcul automatiquement.
            cache=None pour toujours recalculer.
    """
    echantillon = sous_echantillonner(fen_train, n, graine)
    embedding, modele = _umap_avec_cache(echantillon[colonnes].to_numpy(), k, graine, cache)
    return echantillon, embedding, modele


def umap_2d(echantillon: pd.DataFrame, colonnes: list[str], graine: int = GRAINE,
            cache: str | None = "cache_umap_2d.npz") -> np.ndarray:
    """UMAP séparé en 2 dimensions, uniquement pour VISUALISER les données.
    Le clustering (étape 5) utilise l'embedding à k dimensions, pas celui-ci."""
    return _umap_avec_cache(echantillon[colonnes].to_numpy(), 2, graine, cache)[0]


def tracer_umap(coords_2d: np.ndarray, etiquettes: pd.Series, fichier: str | None = None,
                titre: str = "UMAP 2D coloré par action MART") -> None:
    """Nuage de points 2D, une couleur par étiquette (actions MART ou clusters).
    Avec les actions MART, c'est un contrôle visuel : les comportements connus
    devraient occuper des régions distinctes si les caractéristiques sont informatives."""
    import matplotlib.pyplot as plt

    etiquettes = pd.Series(etiquettes).astype(str).to_numpy()
    categories = pd.Series(etiquettes).value_counts().index      # plus fréquente en premier
    couleurs = plt.get_cmap("tab10")

    fig, ax = plt.subplots(figsize=(7, 6))
    for i, cat in enumerate(categories):
        m = etiquettes == cat
        ax.scatter(coords_2d[m, 0], coords_2d[m, 1], s=1, alpha=0.4,
                   color=couleurs(i % 10), label=f"{cat} ({m.mean():.0%})", rasterized=True)
    ax.set_title(titre)
    ax.set_xticks([]); ax.set_yticks([])
    ax.legend(markerscale=8, frameon=False, loc="best")
    fig.tight_layout()
    if fichier:
        fig.savefig(fichier, dpi=150)
        print(f"Graphique enregistré : {fichier}")
    else:
        plt.show()
    plt.close(fig)