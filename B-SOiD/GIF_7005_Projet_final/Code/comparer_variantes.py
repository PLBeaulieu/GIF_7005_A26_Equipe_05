"""
Étude d'ablation : exécute le pipeline pour chaque variante de caractéristiques
et rassemble les mesures clés dans resultats/comparaison_variantes.csv.

Chaque variante = la base B-SOiD + UNE source de données supplémentaire, pour que
chaque différence s'explique par un seul ajout. S'y ajoutent deux références SANS
B-SOiD (« brut » et « ego ») : UMAP + HDBSCAN appliqués directement aux données.
Durée : ~8 à 10 min par variante.

Lecture du tableau :
  F1_<action>        : actions MART retrouvées sur toutes les données (val)
  CP_F1_<action>     : contrôle positif (actions connues seulement, sans « Other »)
  CP_F1_macro_supervise : le mieux que les caractéristiques permettent (référence)
  couverture_other   : part des frames « Other » expliquée par les clusters candidats
  dependance_lieu    : à quel point les clusters indiquent l'endroit (élevé = suspect)
  ARI_stabilite      : accord entre 5 répétitions avec d'autres graines (si EVALUER_STABILITE)
  ARI_video_exclue   : accord quand on refait le pipeline sans une vidéo (si EVALUER_STABILITE)
"""
import pandas as pd

from evaluation import enregistrer
from pipeline import charger_donnees, executer

VARIANTES = ["base", "vitesses", "bbox", "position", "social",   # B-SOiD + un ajout
             "brut", "ego"]                                       # références sans B-SOiD
PONDERER = False
EVALUER_STABILITE = False   # True : +15 min par variante
FIGURES = False             # True : figures UMAP 2D par variante (+2 min par variante)

donnees = charger_donnees()          # lu une seule fois pour toutes les variantes
resumes = []
for variante in VARIANTES:
    resultats = executer(variante, ponderer_base=PONDERER, evaluer_stabilite=EVALUER_STABILITE,
                         figures=FIGURES, donnees=donnees)
    resumes.append(resultats["resume"])
    del resultats                    # libère la mémoire avant la variante suivante

comparaison = pd.DataFrame(resumes).set_index("variante")
if not EVALUER_STABILITE:
    comparaison = comparaison.drop(columns=["ARI_stabilite", "ARI_video_exclue",
                                            "n_clusters_min_max"])

# Différence avec la base : positif = mieux pour les mesures où « plus haut = mieux »
numeriques = comparaison.select_dtypes("number")
ecarts = (numeriques - numeriques.loc["base"]).drop(index="base")

pd.set_option("display.width", 250)
print("\n===== Comparaison des variantes =====")
print(comparaison.T.to_string())
print("\n===== Écart par rapport à la base =====")
print(ecarts.T.round(3).to_string())
enregistrer(comparaison.T, "comparaison_variantes")
enregistrer(ecarts.T.round(3), "comparaison_variantes_ecarts")