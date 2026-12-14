"""
Étape 8 — Évaluation des clusters.

Quatre familles de mesures, chacune répondant à une question :
  1. Qualité interne   : les clusters sont-ils bien formés ?            (sans étiquettes)
  2. Stabilité         : retrouve-t-on les mêmes clusters si on recommence ?
  3. Accord avec MART  : les comportements connus sont-ils retrouvés ?
  4. Découverte        : quels clusters « Other » sont de nouveaux comportements crédibles ?

Les fonctions prennent des étiquettes de clusters quelconques : elles serviront
telles quelles pour comparer d'autres méthodes (k-moyennes, GMM...) plus tard.

Utilisation depuis main.py : voir le bloc « Étape 8 ».
"""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import (adjusted_mutual_info_score, adjusted_rand_score,
                             calinski_harabasz_score, classification_report,
                             davies_bouldin_score, homogeneity_completeness_v_measure,
                             silhouette_score)

from preparation import FPS, FRAME_COL, ID_COL

GRAINE = 42
DOSSIER_RESULTATS = Path(__file__).resolve().parent / "resultats"   # Code/resultats/


def enregistrer(tableau: pd.DataFrame, nom: str, index: bool = True,
                dossier: str | Path | None = None) -> None:
    """Enregistre un tableau en CSV dans `dossier` (par défaut resultats/), pour le rapport."""
    dossier = Path(dossier) if dossier else DOSSIER_RESULTATS
    dossier.mkdir(parents=True, exist_ok=True)
    chemin = dossier / f"{nom}.csv"
    tableau.to_csv(chemin, index=index, encoding="utf-8-sig")   # utf-8-sig : accents OK dans Excel
    print(f"Tableau enregistré : {chemin}")


def _sous_ensemble(n_total: int, n_max: int, graine: int = GRAINE) -> np.ndarray:
    rng = np.random.default_rng(graine)
    return np.sort(rng.choice(n_total, size=min(n_max, n_total), replace=False))


# ===========================================================================
# 1. Qualité interne
# ===========================================================================
def qualite_interne(embedding: np.ndarray, X: np.ndarray, etiquettes: np.ndarray,
                    n_max: int = 10_000, n_dbcv: int = 5_000) -> pd.DataFrame:
    """Métriques sans étiquettes, calculées sur les points assignés à un cluster,
    dans deux espaces : l'espace UMAP (où le clustering a été fait) et l'espace
    des 64 caractéristiques (plus exigeant : vérifie que les clusters ne sont pas
    un artefact d'UMAP).

      silhouette        ∈ [-1, 1], plus haut = mieux (favorise les clusters ronds)
      davies_bouldin    ≥ 0, plus bas = mieux
      calinski_harabasz ≥ 0, plus haut = mieux
      dbcv              ∈ [-1, 1], plus haut = mieux ; adaptée aux clusters de forme
                        quelconque (HDBSCAN). Nécessite le paquet hdbscan (sinon NaN).
    """
    ok = np.flatnonzero(etiquettes >= 0)
    lignes = {}
    for nom, espace in [("UMAP", embedding), ("caractéristiques", X)]:
        Z, y = espace[ok], etiquettes[ok]
        i = _sous_ensemble(len(y), n_max)
        j = _sous_ensemble(len(y), n_dbcv)
        lignes[nom] = {
            "silhouette": silhouette_score(Z[i], y[i]),
            "davies_bouldin": davies_bouldin_score(Z, y),
            "calinski_harabasz": calinski_harabasz_score(Z, y),
            "dbcv": _dbcv(Z[j], y[j]),
        }
    tableau = pd.DataFrame(lignes).T.round(3)
    tableau.insert(0, "n_clusters", int(etiquettes.max() + 1))
    tableau.insert(1, "bruit", round(1 - len(ok) / len(etiquettes), 3))
    return tableau


def _dbcv(Z: np.ndarray, y: np.ndarray) -> float:
    try:
        from hdbscan.validity import validity_index
    except ImportError:
        return np.nan
    try:
        with np.errstate(all="ignore"):   # débordements numériques internes sans effet
            return float(validity_index(Z.astype(np.float64), y))
    except Exception:   # cluster trop petit dans le sous-échantillon, etc.
        return np.nan


# ===========================================================================
# 2. Stabilité
# ===========================================================================
def _refaire_pipeline(fen_train: pd.DataFrame, colonnes: list[str], k: int,
                      pourcentage: float, methode: str, graine: int, n: int,
                      prefixe_cache: str = ""):
    """UMAP → HDBSCAN → forêt aléatoire avec une autre graine (autre sous-échantillon,
    autre initialisation d'UMAP). Renvoie (forêt, nombre de clusters)."""
    from classifieur import entrainer
    from clustering import _hdbscan
    from reduction_umap import ajuster_umap

    echantillon, embedding, _ = ajuster_umap(fen_train, colonnes, k, n=n, graine=graine,
                                             cache=f"cache_{prefixe_cache}stabilite_{graine}.npz")
    etiquettes = _hdbscan(embedding, pourcentage, methode, None)
    return entrainer(echantillon, etiquettes, colonnes, graine), int(etiquettes.max() + 1)


def stabilite_repetitions(fen_train: pd.DataFrame, colonnes: list[str], k: int,
                          pourcentage: float, methode: str, foret_reference,
                          n_repetitions: int = 5, n: int = 50_000,
                          n_comparaison: int = 20_000, prefixe_cache: str = "") -> pd.DataFrame:
    """Refait tout le pipeline `n_repetitions` fois avec des graines différentes.
    Chaque version prédit le même ensemble de fenêtres ; on compare les partitions
    deux à deux par l'ARI (1 = identiques, 0 = pas mieux que le hasard).
    L'ARI ne dépend pas des numéros des clusters, seulement des regroupements."""
    i = _sous_ensemble(len(fen_train), n_comparaison)
    X = fen_train[colonnes].to_numpy()[i]

    partitions = {"référence": foret_reference.predict(X)}
    n_clusters = {"référence": len(foret_reference.classes_)}
    for r in range(1, n_repetitions + 1):
        print(f"--- Stabilité : répétition {r}/{n_repetitions} ---")
        foret, nc = _refaire_pipeline(fen_train, colonnes, k, pourcentage, methode,
                                      graine=GRAINE + r, n=n, prefixe_cache=prefixe_cache)
        partitions[f"graine {GRAINE + r}"] = foret.predict(X)
        n_clusters[f"graine {GRAINE + r}"] = nc

    noms = list(partitions)
    ari = pd.DataFrame(np.eye(len(noms)), index=noms, columns=noms)
    for a, b in combinations(noms, 2):
        ari.loc[a, b] = ari.loc[b, a] = adjusted_rand_score(partitions[a], partitions[b])
    ari["n_clusters"] = pd.Series(n_clusters)
    paires = [ari.loc[a, b] for a, b in combinations(noms, 2)]
    print(f"Stabilité : ARI moyen entre répétitions = {np.mean(paires):.3f} "
          f"(min {np.min(paires):.3f}) ; clusters : {list(n_clusters.values())}")
    return ari.round(3)


def stabilite_videos(fen_train: pd.DataFrame, colonnes: list[str], k: int,
                     pourcentage: float, methode: str, foret_reference,
                     n: int = 50_000, prefixe_cache: str = "") -> pd.Series:
    """Pour chaque vidéo d'entraînement : refait le pipeline SANS cette vidéo, prédit
    ses fenêtres, et compare à la prédiction du modèle complet (ARI).
    Un ARI élevé signifie que les clusters ne dépendent pas d'une vidéo en particulier."""
    resultats = {}
    for video in sorted(fen_train["enregistrement"].unique()):
        print(f"--- Stabilité : pipeline sans {video} ---")
        autres = fen_train[fen_train["enregistrement"] != video]
        foret, _ = _refaire_pipeline(autres, colonnes, k, pourcentage, methode,
                                     graine=GRAINE, n=min(n, len(autres)),
                                     prefixe_cache=f"{prefixe_cache}sans_{video}_")
        X = fen_train.loc[fen_train["enregistrement"] == video, colonnes].to_numpy()
        resultats[video] = adjusted_rand_score(foret_reference.predict(X), foret.predict(X))
    serie = pd.Series(resultats, name="ARI_sans_la_video").round(3)
    print("Stabilité par vidéo exclue (ARI) :", serie.to_dict())
    return serie


def comparer_train_val(fen: pd.DataFrame, colonne: str = "comportement") -> dict:
    """Les comportements sont-ils utilisés dans les mêmes proportions en train et en val ?
    Divergence de Jensen-Shannon ∈ [0, 1] (0 = mêmes proportions), et confiance médiane."""
    proportions = pd.crosstab(fen[colonne], fen["split"], normalize="columns")
    resultat = {"jensen_shannon": round(float(jensenshannon(proportions["train"],
                                                            proportions["val"], base=2)), 3)}
    if "confiance" in fen:
        resultat.update({f"confiance_{s}": round(float(v), 3)
                         for s, v in fen.groupby("split")["confiance"].median().items()})
    return resultat


def stabilite_temporelle(pred: pd.DataFrame, colonnes: dict[str, str]) -> pd.DataFrame:
    """Durée médiane des épisodes et nombre de changements de comportement par seconde,
    pour plusieurs versions (ex. MART, frameshift brut, frameshift filtré)."""
    from frameshift import statistiques_episodes

    lignes = {}
    for nom, col in colonnes.items():
        stats = statistiques_episodes(pred, col)
        duree_totale_s = len(pred) / FPS
        stats["transitions_par_s"] = round(stats["n_episodes"] / duree_totale_s, 3)
        lignes[nom] = stats
    return pd.DataFrame(lignes).T


# ===========================================================================
# 3. Accord avec MART
# ===========================================================================
def accord_mart(pred: pd.DataFrame, colonne: str = "comportement") -> pd.DataFrame:
    """Comparaison frame par frame des clusters et des actions MART, par split.

      homogeneite : chaque cluster contient-il une seule action ? (mesure clé :
                    découper une action en sous-types n'est pas pénalisé)
      completude  : chaque action tombe-t-elle dans un seul cluster ? (faible attendu)
      v_mesure    : moyenne harmonique des deux
      AMI, ARI    : accord global corrigé du hasard (l'ARI pénalise les sous-types)
    """
    lignes = {}
    for split, d in pred[(pred[colonne] >= 0) & pred["action"].notna()].groupby("split"):
        h, c, v = homogeneity_completeness_v_measure(d["action"], d[colonne])
        lignes[split] = {"homogeneite": h, "completude": c, "v_mesure": v,
                         "AMI": adjusted_mutual_info_score(d["action"], d[colonne]),
                         "ARI": adjusted_rand_score(d["action"], d[colonne])}
    return pd.DataFrame(lignes).T.round(3)


def association_clusters_actions(pred: pd.DataFrame, colonne: str = "comportement") -> pd.Series:
    """Action MART majoritaire de chaque cluster, apprise sur TRAIN seulement."""
    d = pred[(pred["split"] == "train") & (pred[colonne] >= 0)]
    return d.groupby(colonne)["action"].agg(lambda a: a.value_counts().index[0])


def f1_par_action(pred: pd.DataFrame, colonne: str = "comportement") -> pd.DataFrame:
    """Chaque cluster est remplacé par son action majoritaire (apprise sur train),
    puis on mesure précision, rappel et F1 de chaque action MART sur VAL.
    Répond à : « Grooming est-il retrouvé, et à quel point ? »"""
    association = association_clusters_actions(pred, colonne)
    val = pred[(pred["split"] == "val") & (pred[colonne] >= 0)]
    predite = val[colonne].map(association)
    rapport = classification_report(val["action"], predite, output_dict=True, zero_division=0)
    tableau = pd.DataFrame(rapport).T.drop(index=["accuracy"], errors="ignore")
    tableau = tableau.rename(columns={"precision": "precision", "recall": "rappel",
                                      "f1-score": "F1", "support": "frames"})
    tableau["clusters_associes"] = [", ".join(map(str, association[association == a].index))
                                    if a in set(association) else "" for a in tableau.index]
    return tableau.round(3)


# ===========================================================================
# 4. Découverte
# ===========================================================================
PROFIL = {   # caractéristique (z-score) → nom lisible
    "depl_centroide": "vitesse_corps",
    "depl_museau": "mouvement_tete",
    "dist_museau_base_queue": "longueur_corps",
    "angle_museau_base_queue": "rotation",
}


def profil_clusters(fen: pd.DataFrame, colonne: str = "comportement") -> pd.DataFrame:
    """Profil cinématique de chaque cluster : médiane des z-scores de quelques
    caractéristiques lisibles (0 = moyenne, -1 = un écart-type sous la moyenne).
    La rotation est prise en valeur absolue (sens de rotation ignoré)."""
    disponibles = [c for c in PROFIL if c in fen.columns]   # absentes pour brut / ego
    d = fen[[colonne] + disponibles].copy()
    if "angle_museau_base_queue" in d:
        d["angle_museau_base_queue"] = d["angle_museau_base_queue"].abs()
    return d.groupby(colonne).median().rename(columns=PROFIL).round(2)


def decouverte(pred: pd.DataFrame, fen: pd.DataFrame, colonne: str = "comportement",
               seuil_other: float = 0.8) -> pd.DataFrame:
    """Une ligne par cluster, pour juger s'il s'agit d'un nouveau comportement crédible :
      part_other        : proportion de frames « Other » (MART) dans le cluster
      candidat          : part_other ≥ seuil_other
      n_videos          : vidéos où le cluster représente ≥ 1 % du temps des souris
      souris_max        : part du cluster venant d'une seule souris (élevé = suspect)
      duree_mediane_s   : durée médiane d'un épisode
      confiance         : confiance médiane de la forêt aléatoire
      + profil cinématique (vitesse, longueur du corps, rotation...)
    """
    from frameshift import resumer_episodes

    d = pred[pred[colonne] >= 0]
    taille = d[colonne].value_counts(normalize=True)
    part_other = d.groupby(colonne)["action"].agg(lambda a: (a == "Other").mean())

    temps_par_video = pd.crosstab(d[colonne], d["enregistrement"], normalize="columns")
    n_videos = (temps_par_video >= 0.01).sum(axis=1)
    par_souris = d.groupby([colonne, "enregistrement", ID_COL]).size()
    souris_max = par_souris.groupby(level=0).max() / par_souris.groupby(level=0).sum()

    tableau = pd.DataFrame({
        "taille_%": (100 * taille).round(1),
        "part_other": part_other.round(2),
        "action_dominante": d.groupby(colonne)["action"].agg(lambda a: a.value_counts().index[0]),
        "n_videos": n_videos,
        "souris_max": souris_max.round(2),
        "duree_mediane_s": resumer_episodes(pred, colonne)["duree_mediane_s"],
        "confiance": d.groupby(colonne)["confiance"].median().round(2),
    }).join(profil_clusters(fen, colonne))
    tableau.insert(2, "candidat", tableau["part_other"] >= seuil_other)
    tableau.index.name = "cluster"

    candidats = tableau.index[tableau["candidat"]]
    other = d["action"] == "Other"
    print(f"Découverte : {len(candidats)} clusters candidats (≥ {seuil_other:.0%} « Other ») : "
          f"{list(candidats)} ; ils couvrent {d.loc[other, colonne].isin(candidats).mean():.1%} "
          f"des frames « Other » de MART")
    return tableau.sort_values(["candidat", "part_other"], ascending=False)


def episodes_a_visionner(pred: pd.DataFrame, clusters, n_par_cluster: int = 10,
                         duree_min_s: float = 1.0, colonne: str = "comportement",
                         graine: int = GRAINE) -> pd.DataFrame:
    """Liste d'épisodes tirés au hasard pour chaque cluster, à regarder dans les vidéos.
    On garde les épisodes d'au moins `duree_min_s` (sinon les plus longs disponibles).
    Le temps est donné en mm:ss depuis le début de la vidéo (28 Hz)."""
    from frameshift import numeroter_episodes

    p = pred.sort_values(["enregistrement", "segment", FRAME_COL]).reset_index(drop=True)
    p["episode"] = numeroter_episodes(p, colonne)
    episodes = p.groupby("episode").agg(
        cluster=(colonne, "first"), enregistrement=("enregistrement", "first"),
        split=("split", "first"), souris=(ID_COL, "first"),
        frame_debut=(FRAME_COL, "min"), frame_fin=(FRAME_COL, "max"),
        action_MART=("action", lambda a: a.value_counts().index[0]))
    episodes["duree_s"] = ((episodes["frame_fin"] - episodes["frame_debut"] + 1) / FPS).round(2)

    choix = []
    for c in clusters:
        e = episodes[episodes["cluster"] == c]
        longs = e[e["duree_s"] >= duree_min_s]
        if len(longs) >= n_par_cluster:
            choix.append(longs.sample(n_par_cluster, random_state=graine))
        else:
            choix.append(e.nlargest(n_par_cluster, "duree_s"))
    liste = pd.concat(choix)
    secondes = liste["frame_debut"] / FPS
    liste.insert(6, "debut_mm:ss", [f"{int(s // 60):02d}:{s % 60:05.2f}" for s in secondes])
    return liste.sort_values(["cluster", "enregistrement", "frame_debut"]).reset_index(drop=True)


# ===========================================================================
# 5. Contrôle positif : retrouve-t-on les actions connues de MART ?
# ===========================================================================
ACTIONS_CONNUES = ["Running", "Grooming", "Rearing", "Interacting"]


def controle_positif(fen: pd.DataFrame, colonnes: list[str], k: int,
                     actions=ACTIONS_CONNUES, n: int = 50_000,
                     methode: str | None = None, graine: int = GRAINE,
                     figure: str | None = "controle_positif_umap.png",
                     prefixe_cache: str = "") -> dict:
    """Refait UMAP → HDBSCAN → forêt aléatoire UNIQUEMENT sur les fenêtres que MART
    étiquette comme une action connue (pas « Other »), SANS utiliser ces étiquettes,
    puis vérifie si les clusters retrouvent les actions.

    Deux références pour interpréter le résultat :
      - hasard   : AMI ≈ 0
      - supervisé : forêt entraînée directement sur les étiquettes MART (train → val).
                    C'est le mieux que nos caractéristiques permettent ; si même le
                    supervisé échoue pour une action, ce n'est pas la faute du clustering.
    """
    from sklearn.ensemble import RandomForestClassifier

    from classifieur import entrainer, predire
    from clustering import METHODE, balayer, clusteriser, contingence
    from reduction_umap import ajuster_umap, tracer_umap, umap_2d

    methode = methode or METHODE
    connues = fen[fen["action"].isin(actions)]
    train = connues[connues["split"] == "train"]
    val = connues[connues["split"] == "val"]
    print(f"Contrôle positif : {len(train):,} fenêtres train et {len(val):,} val "
          f"({', '.join(actions)})")

    # --- Pipeline non supervisé (les étiquettes ne servent qu'à l'évaluation) ---
    echantillon, embedding, _ = ajuster_umap(train, colonnes, k, n=n, graine=graine,
                                             cache=f"cache_{prefixe_cache}controle_positif.npz")
    tableau = balayer(embedding, methode=methode, afficher=False)
    etiquettes = clusteriser(embedding, tableau, methode=methode)
    foret = entrainer(echantillon, etiquettes, colonnes, graine)
    clusters_val = predire(foret, val, colonnes)

    # --- Mesures ---
    ok = etiquettes >= 0
    h, c, v = homogeneity_completeness_v_measure(echantillon["action"][ok], etiquettes[ok])
    hv, cv, vv = homogeneity_completeness_v_measure(val["action"], clusters_val)
    mesures = pd.DataFrame({
        "clusters HDBSCAN (train, sans bruit)": {
            "homogeneite": h, "completude": c, "v_mesure": v,
            "AMI": adjusted_mutual_info_score(echantillon["action"][ok], etiquettes[ok]),
            "ARI": adjusted_rand_score(echantillon["action"][ok], etiquettes[ok])},
        "forêt non supervisée (val)": {
            "homogeneite": hv, "completude": cv, "v_mesure": vv,
            "AMI": adjusted_mutual_info_score(val["action"], clusters_val),
            "ARI": adjusted_rand_score(val["action"], clusters_val)},
    }).T.round(3)

    # F1 par action : cluster → action majoritaire (apprise sur train), testé sur val
    clusters_train = predire(foret, train, colonnes)
    association = (pd.Series(train["action"].to_numpy(), index=clusters_train)
                     .groupby(level=0).agg(lambda a: a.value_counts().index[0]))
    f1_non_sup = classification_report(val["action"], pd.Series(clusters_val).map(association),
                                       output_dict=True, zero_division=0)
    # Référence supervisée
    supervise = RandomForestClassifier(random_state=graine, n_jobs=-1).fit(
        train[colonnes].to_numpy(), train["action"])
    f1_sup = classification_report(val["action"], supervise.predict(val[colonnes].to_numpy()),
                                   output_dict=True, zero_division=0)
    f1 = pd.DataFrame({
        "F1 non supervisé": {a: f1_non_sup[a]["f1-score"] for a in actions},
        "F1 supervisé (référence)": {a: f1_sup[a]["f1-score"] for a in actions},
        "clusters associés": {a: ", ".join(map(str, association[association == a].index))
                              for a in actions},
        "frames val": {a: int(f1_sup[a]["support"]) for a in actions},
    })
    f1.loc["moyenne (macro)"] = [f1_non_sup["macro avg"]["f1-score"],
                                 f1_sup["macro avg"]["f1-score"], "", len(val)]

    table_contingence = contingence(etiquettes, echantillon["action"])
    print(mesures.to_string())
    print(f1.round(3).to_string())

    if figure:
        coords = umap_2d(echantillon, colonnes, graine, cache=f"cache_{prefixe_cache}controle_positif_2d.npz")
        tracer_umap(coords, echantillon["action"], figure,
                    titre="Contrôle positif : UMAP 2D des actions connues (couleur = MART)")
    return {"mesures": mesures, "f1": f1.round(3), "contingence": table_contingence}