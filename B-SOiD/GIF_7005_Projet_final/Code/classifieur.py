"""
Étape 6 — Forêt aléatoire qui apprend les clusters HDBSCAN (B-SOiD).

Entrée  : les 64 caractéristiques standardisées des fenêtres (PAS les coordonnées UMAP).
Cible   : l'étiquette HDBSCAN de chaque fenêtre de l'échantillon, sans le bruit (-1).
Usage   : prédire un comportement pour TOUTES les fenêtres (bruit, reste de train,
          validation, nouvelles vidéos) sans refaire UMAP ni HDBSCAN.

Validation de l'article : 20 % des données retenues pour le test + validation
croisée à 10 plis. Ajout : validation « une vidéo exclue », plus honnête, parce
que des fenêtres voisines dans le temps se ressemblent beaucoup (voir evaluer()).

Utilisation depuis main.py :
    from classifieur import entrainer, evaluer, predire
    modele = entrainer(echantillon, etiquettes, colonnes)
    evaluer(echantillon, etiquettes, colonnes)
    fen["comportement"] = predire(modele, fen, colonnes)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (GroupKFold, StratifiedKFold, cross_val_score,
                                     train_test_split)

GRAINE = 42


def _nouvelle_foret(graine: int = GRAINE) -> RandomForestClassifier:
    """Paramètres par défaut, comme l'article (100 arbres) ; n_jobs=-1 = tous les cœurs."""
    return RandomForestClassifier(random_state=graine, n_jobs=-1)


def _sans_bruit(echantillon: pd.DataFrame, etiquettes: np.ndarray, colonnes: list[str]):
    ok = etiquettes >= 0
    return echantillon.loc[ok, colonnes].to_numpy(), etiquettes[ok], echantillon.loc[ok]


def entrainer(echantillon: pd.DataFrame, etiquettes: np.ndarray, colonnes: list[str],
              graine: int = GRAINE) -> RandomForestClassifier:
    """Entraîne la forêt sur toutes les fenêtres non-bruit de l'échantillon."""
    X, y, _ = _sans_bruit(echantillon, etiquettes, colonnes)
    print(f"Forêt aléatoire : entraînement sur {len(y):,} fenêtres, {len(np.unique(y))} clusters")
    return _nouvelle_foret(graine).fit(X, y)


def evaluer(echantillon: pd.DataFrame, etiquettes: np.ndarray, colonnes: list[str],
            graine: int = GRAINE) -> dict:
    """Mesure à quel point la forêt reproduit les clusters HDBSCAN.

    1. Test retenu de 20 % (article)
    2. Validation croisée à 10 plis (article)
    3. Une vidéo exclue : on entraîne sur deux vidéos et on teste sur la troisième.
       Les deux premières mesures mélangent des fenêtres voisines dans le temps entre
       entraînement et test, ce qui gonfle le score ; celle-ci mesure la vraie
       généralisation à une vidéo jamais vue.
    """
    X, y, ech = _sans_bruit(echantillon, etiquettes, colonnes)
    resultats = {}

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=graine)
    resultats["test_20%"] = accuracy_score(y_te, _nouvelle_foret(graine).fit(X_tr, y_tr).predict(X_te))

    plis = StratifiedKFold(n_splits=10, shuffle=True, random_state=graine)
    scores = cross_val_score(_nouvelle_foret(graine), X, y, cv=plis)
    resultats["cv10_moyenne"], resultats["cv10_ecart_type"] = scores.mean(), scores.std()

    videos = ech["enregistrement"].to_numpy()
    if len(np.unique(videos)) > 1:
        par_video = {}
        for i_tr, i_te in GroupKFold(n_splits=len(np.unique(videos))).split(X, y, videos):
            foret = _nouvelle_foret(graine).fit(X[i_tr], y[i_tr])
            par_video[videos[i_te][0]] = accuracy_score(y[i_te], foret.predict(X[i_te]))
        resultats["video_exclue"] = par_video

    print("=== Accord forêt aléatoire / HDBSCAN ===")
    print(f"Test retenu 20 %          : {resultats['test_20%']:.3f}")
    print(f"Validation croisée 10 plis : {resultats['cv10_moyenne']:.3f} "
          f"± {resultats['cv10_ecart_type']:.3f}")
    if "video_exclue" in resultats:
        print("Une vidéo exclue          : " + ", ".join(
            f"{v} {s:.3f}" for v, s in resultats["video_exclue"].items()))
    return resultats


def predire(modele: RandomForestClassifier, fen: pd.DataFrame, colonnes: list[str],
            avec_confiance: bool = False):
    """Comportement prédit pour chaque fenêtre de `fen`.
    avec_confiance=True renvoie aussi la probabilité de la classe prédite
    (proportion d'arbres d'accord) : utile pour repérer les fenêtres ambiguës."""
    proba = modele.predict_proba(fen[colonnes].to_numpy())
    classes = modele.classes_[proba.argmax(axis=1)]
    return (classes, proba.max(axis=1)) if avec_confiance else classes


def importance(modele: RandomForestClassifier, colonnes: list[str], n: int = 10) -> pd.Series:
    """Caractéristiques les plus utilisées par la forêt pour distinguer les clusters."""
    return (pd.Series(modele.feature_importances_, index=colonnes)
              .sort_values(ascending=False).head(n).round(3))


def resumer_predictions(fen: pd.DataFrame, colonne: str = "comportement") -> pd.DataFrame:
    """Proportion de chaque comportement prédit, par split (train / val).
    Des proportions proches indiquent que le modèle se comporte de façon semblable
    sur les données de validation."""
    return (pd.crosstab(fen[colonne], fen["split"], normalize="columns") * 100).round(1)