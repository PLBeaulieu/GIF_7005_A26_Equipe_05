"""
Étape 2 — Lissage, regroupement en fenêtres de ~100 ms et standardisation (B-SOiD).

1. Lissage : moyenne glissante centrée de ~60 ms sur chaque caractéristique,
   à l'intérieur de chaque segment.
2. Regroupement : fenêtres de F = FPS/10 frames consécutives (3 frames à 28 Hz,
   ≈ 107 ms), sans chevauchement, à l'intérieur de chaque segment.
     - déplacements (D) et changements d'angle (Θ) : SOMME sur la fenêtre
       (mouvement total pendant ~100 ms)
     - distances (L) : MOYENNE sur la fenêtre (posture moyenne)
3. Standardisation (z-score) : ajustée sur train uniquement, appliquée à train et val.

Utilisation depuis main.py :
    from sous_echantillonnage import regrouper_fenetres, ajuster_standardisation, standardiser
    fen = regrouper_fenetres(df, colonnes)            # df et colonnes : sortie de l'étape 1
    scaler = ajuster_standardisation(fen[fen.split == "train"], colonnes)
    fen = standardiser(fen, colonnes, scaler)
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from caracteristiques import (AGREGATION, COLS_ANGLE, COLS_DEPL, COLS_DIST,
                              GROUPES_SUPPLEMENTAIRES)
from preparation import FPS, FRAME_COL, ID_COL

# Taille des fenêtres : nombre de frames dans ~100 ms (B-SOiD travaille à 10 fps)
F = max(1, round(FPS / 10))                                    # 3 à 28 Hz

# Fenêtre de lissage, formule du code B-SOiD : ±50 ms arrondi, toujours impair.
# À 28 Hz : round(0.05 * 28) * 2 - 1 = 1 → pas de lissage. Une frame dure ~36 ms,
# donc une fenêtre de ±30 ms ne contient aucune frame voisine.
FENETRE_LISSAGE = max(1, round(0.05 * FPS) * 2 - 1)

# Clé d'un segment : les numéros de segment recommencent à 0 dans chaque enregistrement
CLE_SEGMENT = ["enregistrement", "segment"]

# Colonnes de description conservées pour chaque fenêtre (non utilisées pour le clustering)
COLS_INFO = ["enregistrement", "split", ID_COL, "segment"]


# ---------------------------------------------------------------------------
# 1. Lissage
# ---------------------------------------------------------------------------
def lisser(df: pd.DataFrame, colonnes: list[str],
           fenetre: int = FENETRE_LISSAGE) -> pd.DataFrame:
    """Moyenne glissante centrée de `fenetre` frames, segment par segment.
    Aux bords d'un segment, la moyenne porte sur les frames disponibles."""
    if fenetre <= 1:
        return df
    df = df.copy()
    df[colonnes] = (df.groupby(CLE_SEGMENT)[colonnes]
                      .transform(lambda c: c.rolling(fenetre, center=True, min_periods=1).mean()))
    return df


# ---------------------------------------------------------------------------
# 2. Regroupement en fenêtres
# ---------------------------------------------------------------------------
def regrouper_fenetres(df: pd.DataFrame, colonnes: list[str], taille: int = F,
                       decalage: int = 0, fenetre_lissage: int = FENETRE_LISSAGE
                       ) -> pd.DataFrame:
    """Lisse puis regroupe les frames en fenêtres de `taille` frames.

    decalage : nombre de frames sautées au début de chaque segment avant la
               1re fenêtre (0 à taille-1). Servira au « frameshift » de l'étape 7.
    Renvoie un DataFrame avec une ligne par fenêtre.
    """
    df = df.sort_values(CLE_SEGMENT + [FRAME_COL]).reset_index(drop=True)

    # La 1re frame de chaque segment n'a ni Θ ni D (pas de frame précédente) : on l'enlève.
    df = df.dropna(subset=colonnes).reset_index(drop=True)

    df = lisser(df, colonnes, fenetre_lissage)

    # Position de chaque frame dans son segment (0, 1, 2, ...) → numéro de fenêtre
    position = df.groupby(CLE_SEGMENT).cumcount().to_numpy() - decalage
    df["fenetre"] = position // taille
    df = df[position >= 0]

    # On ne garde que les fenêtres complètes (la dernière d'un segment peut être tronquée)
    cles = CLE_SEGMENT + ["fenetre"]
    df = df[df.groupby(cles)[FRAME_COL].transform("size") == taille]

    # Agrégation : somme pour les mouvements (Θ, D...), moyenne pour les états (L...),
    # selon AGREGATION (caracteristiques.py) ; moyenne par défaut
    regles = {c: AGREGATION.get(c, "mean") for c in colonnes}
    regles.update({c: "first" for c in COLS_INFO if c not in CLE_SEGMENT})
    regles["frame_debut"] = (FRAME_COL, "min")
    regles["frame_fin"] = (FRAME_COL, "max")

    groupes = df.groupby(cles, sort=True)
    fen = groupes.agg(**{nom: (r if isinstance(r, tuple) else (nom, r))
                         for nom, r in regles.items()})

    # Action MART majoritaire de la fenêtre : servira UNIQUEMENT à la validation
    if "action" in df.columns:
        # compte de chaque action par fenêtre, puis action la plus fréquente
        comptes = df.groupby(cles + ["action"]).size().reset_index(name="n")
        comptes = comptes.sort_values("n", ascending=False).drop_duplicates(cles)
        fen = fen.join(comptes.set_index(cles)["action"])

    fen = fen.reset_index()
    return fen[COLS_INFO + ["fenetre", "frame_debut", "frame_fin"]
               + (["action"] if "action" in fen else []) + colonnes]


# ---------------------------------------------------------------------------
# 3. Standardisation
# ---------------------------------------------------------------------------
def ajuster_standardisation(fen_train: pd.DataFrame, colonnes: list[str]) -> StandardScaler:
    """Calcule moyenne et écart-type de chaque caractéristique sur les données d'entraînement."""
    return StandardScaler().fit(fen_train[colonnes].to_numpy())


def standardiser(fen: pd.DataFrame, colonnes: list[str], scaler: StandardScaler) -> pd.DataFrame:
    """Applique (x - moyenne) / écart-type avec les paramètres appris sur train."""
    fen = fen.copy()
    fen[colonnes] = scaler.transform(fen[colonnes].to_numpy())
    return fen


def ponderer_groupes(fen: pd.DataFrame, colonnes: list[str]) -> pd.DataFrame:
    """Donne le même poids total aux trois groupes de caractéristiques (L, Θ, D).

    Après standardisation, chaque colonne a une variance de 1 : un groupe de 28
    colonnes pèse donc 28 fois plus qu'une seule colonne dans les distances
    euclidiennes (PCA, UMAP). On divise chaque colonne par √(taille de son groupe),
    ce qui ramène la variance totale de chaque groupe à 1.
    Ajout par rapport à B-SOiD : à appliquer APRÈS standardiser()."""
    fen = fen.copy()
    for groupe in (COLS_DIST, COLS_ANGLE, COLS_DEPL):
        cols = [c for c in colonnes if c in groupe]
        if cols:
            fen[cols] = fen[cols] / np.sqrt(len(cols))
    return fen


class Pretraitement:
    """Standardisation + pondération, apprises sur train et réappliquées partout
    (fenêtres de l'étape 2, fenêtres décalées du frameshift, nouvelles vidéos).

    ponderer_base=False : B-SOiD fidèle, chaque colonne de base a le poids 1
                          (groupes L, Θ, D de 28, 28 et 8 colonnes).
    ponderer_base=True  : groupes L, Θ, D de même poids total (cf. ponderer_groupes).
    Groupes supplémentaires (variantes) : chaque groupe reçoit le poids total d'un
    groupe de base MOYEN. Sans cela, 2 ou 3 colonnes ajoutées à côté de 64 ne
    changeraient presque rien, et on conclurait à tort qu'elles sont inutiles.
    """

    def __init__(self, ponderer_base: bool = False):
        self.ponderer_base = ponderer_base

    def ajuster(self, fen_train: pd.DataFrame, colonnes: list[str]) -> "Pretraitement":
        self.colonnes = list(colonnes)
        self.scaler = ajuster_standardisation(fen_train, self.colonnes)
        base = [COLS_DIST, COLS_ANGLE, COLS_DEPL]
        supplementaires = [c for g in GROUPES_SUPPLEMENTAIRES.values() for c in g]
        # colonnes « principales » : les 64 de B-SOiD, ou celles d'une référence (brut, ego)
        n_principal = len([c for c in self.colonnes if c not in supplementaires])
        a_base = any(c in g for g in base for c in self.colonnes)
        # variance totale visée pour un groupe ajouté : celle d'un groupe de base moyen
        # (un tiers des colonnes principales), ou 1 si les groupes de base sont pondérés
        cible = 1.0 if (self.ponderer_base and a_base) else n_principal / 3
        poids = pd.Series(1.0, index=self.colonnes)
        if self.ponderer_base and a_base:
            for g in base:
                cols = [c for c in self.colonnes if c in g]
                poids[cols] = 1 / np.sqrt(len(cols))
        for g in GROUPES_SUPPLEMENTAIRES.values():
            cols = [c for c in self.colonnes if c in g]
            if cols:
                poids[cols] = np.sqrt(cible / len(cols))
        self.poids = poids
        return self

    def transformer(self, fen: pd.DataFrame) -> pd.DataFrame:
        fen = standardiser(fen, self.colonnes, self.scaler)
        fen[self.colonnes] = fen[self.colonnes] * self.poids.to_numpy()
        return fen

    def poids_par_groupe(self) -> pd.Series:
        """Variance totale de chaque groupe après pondération (pour vérification)."""
        groupes = {"distances": COLS_DIST, "angles": COLS_ANGLE, "deplacements": COLS_DEPL,
                   **GROUPES_SUPPLEMENTAIRES}
        dans_un_groupe = {c for g in groupes.values() for c in g}
        resultat = {nom: float((self.poids[[c for c in self.colonnes if c in g]] ** 2).sum())
                    for nom, g in groupes.items() if any(c in g for c in self.colonnes)}
        autres = [c for c in self.colonnes if c not in dans_un_groupe]   # brut / ego
        if autres:
            resultat["reference"] = float((self.poids[autres] ** 2).sum())
        return pd.Series(resultat).round(2)


# ---------------------------------------------------------------------------
# Vérification rapide
# ---------------------------------------------------------------------------
def resumer(df_frames: pd.DataFrame, fen: pd.DataFrame) -> None:
    print(f"=== Fenêtres de {F} frames ({1000 * F / FPS:.0f} ms), lissage sur "
          f"{FENETRE_LISSAGE} frame(s) ===")
    print(f"{len(df_frames):,} frames → {len(fen):,} fenêtres "
          f"({len(df_frames) / max(len(fen), 1):.2f} frames par fenêtre en moyenne)")
    perdues = len(df_frames) - F * len(fen)
    print(f"Frames non utilisées (débuts et fins de segments) : {perdues:,} "
          f"({100 * perdues / len(df_frames):.1f} %)")
    print("Fenêtres par split :", fen["split"].value_counts().to_dict())


if __name__ == "__main__":
    from caracteristiques import extraire_caracteristiques
    from preparation import lister_enregistrements, preparer_enregistrement

    tables = []
    for nom in lister_enregistrements():
        df, colonnes = extraire_caracteristiques(preparer_enregistrement(nom, afficher=False))
        tables.append(df)
    frames = pd.concat(tables, ignore_index=True)

    fen = regrouper_fenetres(frames, colonnes)
    resumer(frames, fen)

    scaler = ajuster_standardisation(fen[fen["split"] == "train"], colonnes)
    fen = standardiser(fen, colonnes, scaler)
    print(fen.groupby("split")[colonnes].mean().abs().mean(axis=1).round(3).to_dict(),
          "← moyenne |z| par split (≈ 0 pour train)")