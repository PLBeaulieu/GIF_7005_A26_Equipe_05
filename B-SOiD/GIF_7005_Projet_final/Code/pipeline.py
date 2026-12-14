"""
Pipeline complet (étapes 0 à 8) pour UNE variante de caractéristiques.

    resultats = executer("base")       # B-SOiD fidèle
    resultats = executer("social")     # + caractéristiques sociales

Toutes les sorties d'une variante (tableaux CSV et figures) vont dans
Code/resultats/<variante>/ ; les caches UMAP dans Code/cache/. Les caches UMAP portent le nom de la variante, donc
relancer une variante déjà calculée est rapide.

Utilisé par main.py (une variante) et comparer_variantes.py (toutes).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from caracteristiques import extraire_caracteristiques
from classifieur import entrainer, evaluer, importance, predire, resumer_predictions
from clustering import (METHODE, balayer, choisir_pourcentage, clusteriser, contingence,
                        tracer_clusters)
from enclos import (ajouter_zones, cartes_clusters, dependance_lieu, tracer_zones,
                    zones_par_cluster)
from evaluation import (DOSSIER_RESULTATS, accord_mart, comparer_train_val, controle_positif,
                        decouverte,
                        enregistrer, episodes_a_visionner, f1_par_action, qualite_interne,
                        stabilite_repetitions, stabilite_temporelle, stabilite_videos)
from frameshift import (filtrer_episodes, predire_frameshift, predire_sans_frameshift,
                        resumer_episodes, statistiques_episodes, tracer_ethogramme)
from pca_dimension import (choisir_dimension, contributions, k_par_enregistrement,
                           sensibilite_seuil, tracer_variance)
from preparation import lister_enregistrements, preparer_enregistrement
from reduction_umap import ajuster_umap, tracer_umap, umap_2d
from sous_echantillonnage import Pretraitement, regrouper_fenetres, resumer

ACTIONS_CONNUES = ["Running", "Grooming", "Rearing", "Interacting"]


def charger_donnees() -> list[pd.DataFrame]:
    """Étape 0 pour tous les enregistrements (commune à toutes les variantes)."""
    return [preparer_enregistrement(nom, afficher=False) for nom in lister_enregistrements()]


def titre(texte: str) -> None:
    print(f"\n{'=' * 70}\n{texte}\n{'=' * 70}")


def executer(variante: str = "base", ponderer_base: bool = False,
             evaluer_stabilite: bool = False, figures: bool = True,
             donnees: list[pd.DataFrame] | None = None) -> dict:
    """Exécute les étapes 0 à 8 pour une variante et renvoie un dictionnaire
    contenant les objets utiles (frames, fen, pred, forêt...) et 'resume', une ligne
    de mesures clés pour le tableau comparatif des variantes.

    variante          : "base", "vitesses", "bbox", "position", "social" (ou "social+bbox"...),
                        ou "brut" / "ego" : références sans B-SOiD
    ponderer_base     : True = groupes L, Θ, D de même poids (ancienne option PONDERER)
    evaluer_stabilite : True = refait le pipeline 8 fois (~15 min de plus)
    figures           : False = pas d'UMAP 2D ni de figures (plus rapide)
    donnees           : sortie de charger_donnees(), pour ne pas relire les CSV
    """
    dossier = DOSSIER_RESULTATS / variante
    dossier.mkdir(parents=True, exist_ok=True)
    fig = (lambda nom: str(dossier / nom)) if figures else (lambda nom: None)
    prefixe = "" if variante == "base" and not ponderer_base else f"{variante}_{int(ponderer_base)}_"

    # ----- Étapes 0 et 1 -------------------------------------------------------
    titre(f"VARIANTE « {variante} » — étapes 0 et 1 : données et caractéristiques")
    donnees = donnees if donnees is not None else charger_donnees()
    tables = []
    for df in donnees:
        df, colonnes = extraire_caracteristiques(df, variante=variante)
        tables.append(df)
    frames = pd.concat(tables, ignore_index=True)
    print(f"{len(colonnes)} caractéristiques utilisées pour le clustering")

    # ----- Étape 2 -------------------------------------------------------------
    titre("Étape 2 : fenêtres de ~100 ms, standardisation et pondération")
    fen = regrouper_fenetres(frames, colonnes)
    resumer(frames, fen)
    pretraitement = Pretraitement(ponderer_base).ajuster(fen[fen["split"] == "train"], colonnes)
    fen = pretraitement.transformer(fen)
    print("Variance totale par groupe :", pretraitement.poids_par_groupe().to_dict())

    # ----- Étape 3 -------------------------------------------------------------
    titre("Étape 3 : PCA")
    train = fen[fen["split"] == "train"]
    k, pca = choisir_dimension(train, colonnes)
    contributions(pca, colonnes)
    print(sensibilite_seuil(pca).to_string(index=False))
    print("k par enregistrement :", k_par_enregistrement(train, colonnes).to_dict())
    if figures:
        tracer_variance(pca, fig("variance_pca.png"))

    # ----- Étape 4 -------------------------------------------------------------
    titre("Étape 4 : UMAP")
    echantillon, embedding, _ = ajuster_umap(train, colonnes, k, cache=f"cache_{prefixe}umap.npz")
    coords_2d = None
    if figures:
        coords_2d = umap_2d(echantillon, colonnes, cache=f"cache_{prefixe}umap_2d.npz")
        tracer_umap(coords_2d, echantillon["action"], fig("umap_actions.png"))

    # ----- Étape 5 -------------------------------------------------------------
    titre("Étape 5 : HDBSCAN")
    tableau_hdbscan = balayer(embedding)
    etiquettes = clusteriser(embedding, tableau_hdbscan)
    print(contingence(etiquettes, echantillon["action"]).to_string())
    if figures:
        tracer_clusters(coords_2d, etiquettes, fig("umap_clusters.png"))

    # ----- Étape 6 -------------------------------------------------------------
    titre("Étape 6 : forêt aléatoire")
    evaluer(echantillon, etiquettes, colonnes)
    foret = entrainer(echantillon, etiquettes, colonnes)
    print("Caractéristiques les plus importantes :\n", importance(foret, colonnes).to_string())
    fen["comportement"], fen["confiance"] = predire(foret, fen, colonnes, avec_confiance=True)
    print(resumer_predictions(fen).to_string())

    # ----- Étape 7 -------------------------------------------------------------
    titre("Étape 7 : frameshift et épisodes")
    pred = filtrer_episodes(predire_frameshift(frames, colonnes, foret, pretraitement))
    print(resumer_episodes(pred).to_string())
    for nom, col in [("MART", "action"), ("frameshift brut", "comportement_brut"),
                     ("frameshift filtré", "comportement")]:
        print(f"{nom:18s}:", statistiques_episodes(pred, col))
    if figures:
        pred_sans = predire_sans_frameshift(frames, colonnes, foret, pretraitement)
        tracer_ethogramme({"MART": (pred, "action"), "sans frameshift": (pred_sans, "comportement"),
                           "frameshift brut": (pred, "comportement_brut"),
                           "frameshift filtré": (pred, "comportement")},
                          enregistrement="13-10-02", souris=0, debut_s=60, duree_s=30,
                          fichier=fig("ethogramme.png"))

    # ----- Étape 8 -------------------------------------------------------------
    titre("Étape 8.1 : qualité interne")
    qualite = qualite_interne(embedding, echantillon[colonnes].to_numpy(), etiquettes)
    print(qualite.to_string()); enregistrer(qualite, "1_qualite_interne", dossier=dossier)

    titre("Étape 8.2 : stabilité")
    ari_moyen, ari_video, plage_clusters = np.nan, np.nan, ""
    if evaluer_stabilite:
        pourcentage = choisir_pourcentage(tableau_hdbscan)
        ari = stabilite_repetitions(train, colonnes, k, pourcentage, METHODE, foret,
                                    prefixe_cache=prefixe)
        enregistrer(ari, "2a_stabilite_repetitions", dossier=dossier)
        noms = [c for c in ari.columns if c != "n_clusters"]
        ari_moyen = float(np.mean([ari.loc[a, b] for i, a in enumerate(noms) for b in noms[i + 1:]]))
        par_video = stabilite_videos(train, colonnes, k, pourcentage, METHODE, foret,
                                     prefixe_cache=prefixe)
        enregistrer(par_video.to_frame(), "2b_stabilite_videos", dossier=dossier)
        ari_video = float(par_video.mean())
        plage_clusters = f"{int(ari['n_clusters'].min())}–{int(ari['n_clusters'].max())}"
    train_val = comparer_train_val(fen)
    print("Train vs val :", train_val)
    temporel = stabilite_temporelle(pred, {"MART": "action", "frameshift brut": "comportement_brut",
                                           "frameshift filtré": "comportement"})
    print(temporel.to_string()); enregistrer(temporel, "2c_stabilite_temporelle", dossier=dossier)

    titre("Étape 8.3 : accord avec MART")
    accord = accord_mart(pred)
    print(accord.to_string()); enregistrer(accord, "3a_accord_mart", dossier=dossier)
    f1 = f1_par_action(pred)
    print(f1.to_string()); enregistrer(f1, "3b_f1_par_action", dossier=dossier)

    titre("Étape 8.4 : découverte et enclos")
    pred = ajouter_zones(pred, frames)
    tableau_decouverte = decouverte(pred, fen)
    zones = zones_par_cluster(pred)
    tableau_decouverte = tableau_decouverte.join(zones[["zone_preferee", "part_dans_zone_preferee"]])
    print(tableau_decouverte.to_string())
    enregistrer(tableau_decouverte, "4a_decouverte", dossier=dossier)
    enregistrer(zones, "4c_enrichissement_zones", dossier=dossier)
    candidats = tableau_decouverte.index[tableau_decouverte["candidat"]]
    enregistrer(episodes_a_visionner(pred, candidats), "4b_episodes_a_visionner",
                index=False, dossier=dossier)
    lieu = dependance_lieu(pred)
    print(f"Dépendance au lieu (AMI clusters ↔ zones) : {lieu}")
    if figures:
        tracer_zones(pred, fig("enclos_zones.png"))
    cartes_clusters(pred, fichier=str(dossier / "enclos_clusters.png"))   # toujours (rapide)

    titre("Étape 8.5 : contrôle positif (actions connues seulement)")
    controle = controle_positif(fen, colonnes, k, figure=fig("controle_positif_umap.png"),
                                prefixe_cache=prefixe)
    for nom, tableau in controle.items():
        enregistrer(tableau, f"5_controle_positif_{nom}", dossier=dossier)

    # ----- Résumé pour la comparaison des variantes -----------------------------
    other = pred[(pred["comportement"] >= 0) & (pred["action"] == "Other")]
    resume = {
        "variante": variante,
        "n_caracteristiques": len(colonnes),
        "k": k,
        "n_clusters": int(etiquettes.max() + 1),
        "bruit": round(float((etiquettes < 0).mean()), 3),
        "silhouette_UMAP": qualite.loc["UMAP", "silhouette"],
        "silhouette_caract": qualite.loc["caractéristiques", "silhouette"],
        "ARI_stabilite": round(ari_moyen, 3),          # entre graines (5 répétitions)
        "ARI_video_exclue": round(ari_video, 3),       # pipeline sans une vidéo
        "n_clusters_min_max": plage_clusters,          # entre les répétitions
        "JS_train_val": train_val["jensen_shannon"],
        "AMI_MART_val": accord.loc["val", "AMI"],
        "homogeneite_val": accord.loc["val", "homogeneite"],
        **{f"F1_{a}": f1.loc[a, "F1"] if a in f1.index else np.nan for a in ACTIONS_CONNUES},
        **{f"CP_F1_{a}": controle["f1"].loc[a, "F1 non supervisé"] for a in ACTIONS_CONNUES},
        "CP_F1_macro": controle["f1"].loc["moyenne (macro)", "F1 non supervisé"],
        "CP_F1_macro_supervise": controle["f1"].loc["moyenne (macro)", "F1 supervisé (référence)"],
        "n_candidats": int(len(candidats)),
        "couverture_other": round(float(other["comportement"].isin(candidats).mean()), 3),
        "dependance_lieu": lieu,
    }
    enregistrer(pd.DataFrame([resume]), "0_resume", index=False, dossier=dossier)

    return {"variante": variante, "colonnes": colonnes, "frames": frames, "fen": fen,
            "pretraitement": pretraitement, "k": k, "echantillon": echantillon,
            "embedding": embedding, "etiquettes": etiquettes, "foret": foret, "pred": pred,
            "decouverte": tableau_decouverte, "zones": zones, "controle": controle,
            "resume": resume}