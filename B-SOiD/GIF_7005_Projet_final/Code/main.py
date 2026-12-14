"""
Point d'entrée : exécute tout le pipeline (étapes 0 à 8) pour UNE variante.
Les résultats (tableaux CSV et figures) vont dans resultats/<VARIANTE>/.

Pour comparer toutes les variantes : lancer comparer_variantes.py.
"""
from pipeline import executer

# Variante de caractéristiques :
#   "base"      : B-SOiD fidèle (poses seulement)
#   "vitesses"  : + vitesses PrecisionTrack
#   "bbox"      : + géométrie de la bounding box
#   "position"  : + position absolue dans l'enclos
#   "social"    : + relations avec les autres souris
#   combinaisons possibles avec « + », ex. "social+bbox"
# Références SANS B-SOiD (UMAP + HDBSCAN directement sur les données) :
#   "brut"      : données telles quelles (keypoints en pixels, bbox, vitesses)
#   "ego"       : pose égocentrée (keypoints dans le repère du corps) + vitesses
VARIANTE = "vitesses+social"

PONDERER = False           # True = groupes L, Θ, D de même poids
EVALUER_STABILITE = True  # True = refait le pipeline 8 fois (~15 min de plus)
FIGURES = True             # False = pas d'UMAP 2D ni de figures (plus rapide)

resultats = executer(VARIANTE, ponderer_base=PONDERER,
                     evaluer_stabilite=EVALUER_STABILITE, figures=FIGURES)

# Objets disponibles pour explorer la suite dans la console :
frames = resultats["frames"]   # une ligne par frame, avec les caractéristiques
fen = resultats["fen"]         # une ligne par fenêtre de ~100 ms (standardisée)
pred = resultats["pred"]       # une ligne par frame, avec le comportement prédit et la zone