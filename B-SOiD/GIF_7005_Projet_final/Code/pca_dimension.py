"""
Étape 3 — Choix de la dimension de l'espace UMAP avec une PCA (B-SOiD).

B-SOiD ajuste une PCA sur les caractéristiques standardisées et retient le plus
petit nombre de composantes k qui explique au moins 70 % de la variance.
k sert UNIQUEMENT à fixer n_components d'UMAP (étape 4) : les composantes de
la PCA ne sont pas données à UMAP.

Utilisation depuis main.py :
    from pca_dimension import choisir_dimension, tracer_variance
    k, pca = choisir_dimension(fen[fen["split"] == "train"], colonnes)
    tracer_variance(pca, "variance_pca.png")
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

SEUIL_VARIANCE = 0.70   # valeur de l'article


def choisir_dimension(fen_train: pd.DataFrame, colonnes: list[str],
                      seuil: float = SEUIL_VARIANCE, afficher: bool = True
                      ) -> tuple[int, PCA]:
    """Ajuste une PCA sur les fenêtres d'entraînement (déjà standardisées) et renvoie
    (k, pca), où k = nombre minimal de composantes expliquant au moins `seuil` de la variance."""
    pca = PCA().fit(fen_train[colonnes].to_numpy())       # toutes les composantes (64)
    cumul = np.cumsum(pca.explained_variance_ratio_)      # variance expliquée cumulée
    k = int(np.searchsorted(cumul, seuil) + 1)            # 1re position où cumul >= seuil

    if afficher:
        print(f"=== PCA sur {len(fen_train):,} fenêtres, {len(colonnes)} caractéristiques ===")
        print(f"k = {k} composantes expliquent {100 * cumul[k - 1]:.1f} % de la variance "
              f"(seuil {100 * seuil:.0f} %)")
        for seuil_info in (0.5, 0.8, 0.9, 0.95):
            k_info = int(np.searchsorted(cumul, seuil_info) + 1)
            print(f"  {100 * seuil_info:.0f} % de la variance : {k_info} composantes")
    return k, pca


def contributions(pca: PCA, colonnes: list[str], n_composantes: int = 3,
                  n_top: int = 5) -> None:
    """Affiche, pour les premières composantes, les caractéristiques qui y pèsent le plus.
    Utile pour interpréter ce que capte chaque axe (posture, vitesse, rotation...)."""
    for c in range(n_composantes):
        poids = pd.Series(pca.components_[c], index=colonnes)
        top = poids.abs().sort_values(ascending=False).head(n_top).index
        print(f"CP{c + 1} ({100 * pca.explained_variance_ratio_[c]:.1f} %) : "
              + ", ".join(f"{nom} ({poids[nom]:+.2f})" for nom in top))


def sensibilite_seuil(pca: PCA, seuils=(0.6, 0.7, 0.8, 0.9, 0.95)) -> pd.DataFrame:
    """Valeur de k pour plusieurs seuils de variance (analyse de sensibilité).
    Les k obtenus pourront être comparés une fois UMAP et HDBSCAN en place."""
    cumul = np.cumsum(pca.explained_variance_ratio_)
    tableau = pd.DataFrame({"seuil": seuils,
                            "k": [int(np.searchsorted(cumul, s) + 1) for s in seuils]})
    tableau["variance_expliquee"] = cumul[tableau["k"] - 1].round(3)
    return tableau


def k_par_enregistrement(fen_train: pd.DataFrame, colonnes: list[str],
                         seuil: float = SEUIL_VARIANCE) -> pd.Series:
    """k calculé séparément sur chaque enregistrement d'entraînement.
    Si les valeurs sont proches, le choix de k ne dépend pas d'une vidéo en particulier."""
    return fen_train.groupby("enregistrement").apply(
        lambda g: choisir_dimension(g, colonnes, seuil, afficher=False)[0]).rename("k")


def tracer_variance(pca: PCA, fichier: str | None = None,
                    seuil: float = SEUIL_VARIANCE) -> None:
    """Graphique de la variance expliquée cumulée, avec le seuil et k marqués."""
    import matplotlib.pyplot as plt

    cumul = np.cumsum(pca.explained_variance_ratio_)
    k = int(np.searchsorted(cumul, seuil) + 1)
    x = np.arange(1, len(cumul) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(x, pca.explained_variance_ratio_, color="#9bb7d4", label="par composante")
    ax.plot(x, cumul, color="#1f4e79", marker="o", markersize=3, label="cumulée")
    ax.axhline(seuil, color="#c0392b", linestyle="--", linewidth=1)
    ax.axvline(k, color="#c0392b", linestyle="--", linewidth=1)
    ax.annotate(f"k = {k}", (k, seuil), xytext=(k + 2, seuil - 0.12), color="#c0392b")
    ax.set_xlabel("Nombre de composantes principales")
    ax.set_ylabel("Proportion de variance expliquée")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="center right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    if fichier:
        fig.savefig(fichier, dpi=150)
        print(f"Graphique enregistré : {fichier}")
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    from caracteristiques import extraire_caracteristiques
    from preparation import lister_enregistrements, preparer_enregistrement
    from sous_echantillonnage import ajuster_standardisation, regrouper_fenetres, standardiser

    tables = []
    for nom in lister_enregistrements():
        df, colonnes = extraire_caracteristiques(preparer_enregistrement(nom, afficher=False))
        tables.append(df)
    fen = regrouper_fenetres(pd.concat(tables, ignore_index=True), colonnes)
    train = fen["split"] == "train"
    fen = standardiser(fen, colonnes, ajuster_standardisation(fen[train], colonnes))

    from sous_echantillonnage import ponderer_groupes

    for nom, donnees in [("B-SOiD (fidèle)", fen), ("groupes pondérés", ponderer_groupes(fen, colonnes))]:
        print(f"\n##### {nom} #####")
        k, pca = choisir_dimension(donnees[train], colonnes)
        contributions(pca, colonnes)
        print(sensibilite_seuil(pca).to_string(index=False))
        print("k par enregistrement :", k_par_enregistrement(donnees[train], colonnes).to_dict())