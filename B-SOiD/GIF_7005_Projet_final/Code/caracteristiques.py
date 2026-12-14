"""
Étape 1 — Extraction des caractéristiques spatio-temporelles (B-SOiD, Algorithme 1).

Pour chaque souris et chaque frame, à partir des 8 keypoints :
    L : distance entre chaque paire de keypoints          → C(8,2) = 28 valeurs
    Θ : changement d'angle de chaque vecteur entre paires  → 28 valeurs
        (de la frame t-1 à la frame t, en degrés, signé)
    D : déplacement de chaque keypoint                    → 8 valeurs
        (de la frame t-1 à la frame t)
Total : 64 caractéristiques par ligne.

Variantes (paramètre `variante`) : la base B-SOiD + UN groupe supplémentaire,
pour mesurer ce que chaque source de données change aux clusters :
    "base"      : les 64 caractéristiques ci-dessus (B-SOiD fidèle)
    "vitesses"  : + vitesses PrecisionTrack (norme, avant/arrière, latérale)
    "bbox"      : + géométrie de la bounding box (aire, allongement)
    "position"  : + position absolue dans l'enclos (x, y normalisés, distance au mur)
    "social"    : + relations avec les autres souris (distance à la plus proche,
                  museau → autres souris, orientation, nombre de voisines, rapprochement)
Les groupes se combinent avec « + », ex. "social+bbox".

Variantes de RÉFÉRENCE, sans B-SOiD : elles REMPLACENT les 64 caractéristiques
(UMAP + HDBSCAN appliqués directement aux données) :
    "brut"      : données telles quelles (x, y des 8 keypoints, bbox, vitesses), en pixels
    "ego"       : pose égocentrée : keypoints recentrés sur le centroïde, tournés pour
                  aligner le corps, divisés par la longueur du corps, + vitesses
                  (retire la position et l'orientation, sans rien de propre à B-SOiD)

Les caractéristiques temporelles (Θ et D) sont calculées à l'intérieur d'un même
segment continu (colonne 'segment' de preparation.py) : la 1re frame de chaque
segment n'a pas de frame précédente, Θ et D y valent donc NaN.

Utilisation depuis main.py :
    from preparation import preparer_enregistrement
    from caracteristiques import extraire_caracteristiques
    df = preparer_enregistrement("13-10-02")
    feats, colonnes = extraire_caracteristiques(df)
    feats, colonnes = extraire_caracteristiques(df, variante="social")
"""
from itertools import combinations

import numpy as np
import pandas as pd

from preparation import ID_COL, KEYPOINTS, KP_X, KP_Y, N_KEYPOINTS

# Toutes les paires de keypoints (i < j) : (0,1), (0,2), ..., (6,7) → 28 paires
PAIRES = list(combinations(range(N_KEYPOINTS), 2))
I_PAIRE = np.array([i for i, _ in PAIRES])
J_PAIRE = np.array([j for _, j in PAIRES])

# Noms des colonnes produites
COLS_DIST = [f"dist_{KEYPOINTS[i]}_{KEYPOINTS[j]}" for i, j in PAIRES]
COLS_ANGLE = [f"angle_{KEYPOINTS[i]}_{KEYPOINTS[j]}" for i, j in PAIRES]
COLS_DEPL = [f"depl_{nom}" for nom in KEYPOINTS]
COLS_CARACTERISTIQUES = COLS_DIST + COLS_ANGLE + COLS_DEPL

# Colonnes des groupes supplémentaires (variantes)
COLS_VITESSES = ["vit_norme", "vit_avant", "vit_laterale"]
COLS_BBOX = ["bb_aire", "bb_allongement"]
COLS_POSITION = ["pos_x_norm", "pos_y_norm", "dist_mur"]
COLS_SOCIAL = ["soc_dist_voisine", "soc_museau_voisine", "soc_museau_queue_voisine",
               "soc_orientation", "soc_n_proches", "soc_rapprochement"]
GROUPES_SUPPLEMENTAIRES = {"vitesses": COLS_VITESSES, "bbox": COLS_BBOX,
                           "position": COLS_POSITION, "social": COLS_SOCIAL}
# Variantes de référence qui REMPLACENT les caractéristiques B-SOiD
COLS_BRUT = ([f"brut_x{i}" for i in range(N_KEYPOINTS)] + [f"brut_y{i}" for i in range(N_KEYPOINTS)]
             + ["brut_bb_x", "brut_bb_y", "brut_bb_w", "brut_bb_h", "brut_vx", "brut_vy"])
POINTS_EGO = [k for k in KEYPOINTS if k != "centroide"]   # le centroïde est l'origine (toujours 0)
COLS_EGO = ([f"ego_avant_{k}" for k in POINTS_EGO] + [f"ego_cote_{k}" for k in POINTS_EGO]
            + ["ego_vit_norme", "ego_vit_avant", "ego_vit_laterale"])
REMPLACEMENTS = {"brut": COLS_BRUT, "ego": COLS_EGO}

VARIANTES = ["base"] + list(GROUPES_SUPPLEMENTAIRES) + list(REMPLACEMENTS)

# Comment chaque caractéristique est résumée sur une fenêtre de ~100 ms (étape 2) :
# « sum » pour les mouvements (total sur la fenêtre), « mean » pour les états.
AGREGATION = {**{c: "mean" for c in COLS_DIST}, **{c: "sum" for c in COLS_ANGLE},
              **{c: "sum" for c in COLS_DEPL},
              **{c: "mean" for c in COLS_VITESSES + COLS_BBOX + COLS_POSITION + COLS_SOCIAL},
              "soc_rapprochement": "sum"}

DISTANCE_MAX = 10.0      # distances sociales plafonnées à 10 longueurs de corps (souris seule...)
RAYON_PROCHE = 2.0       # une voisine est « proche » à moins de 2 longueurs de corps

# Longueur de référence pour normaliser les distances (museau → base de la queue)
REF_LONGUEUR = (KEYPOINTS.index("museau"), KEYPOINTS.index("base_queue"))


# ---------------------------------------------------------------------------
# Outils
# ---------------------------------------------------------------------------
def positions(df: pd.DataFrame) -> np.ndarray:
    """Coordonnées des keypoints sous forme de tableau (n_lignes, 8, 2)."""
    x = df[KP_X].to_numpy(float)
    y = df[KP_Y].to_numpy(float)
    return np.stack([x, y], axis=-1)


def frame_precedente(tableau: np.ndarray, segments: np.ndarray) -> np.ndarray:
    """Décale `tableau` d'une ligne vers le bas (valeur de la frame t-1).
    Là où la ligne précédente appartient à un autre segment, on met NaN."""
    prec = np.full_like(tableau, np.nan)
    prec[1:] = tableau[:-1]
    debut_segment = np.ones(len(segments), dtype=bool)
    debut_segment[1:] = segments[1:] != segments[:-1]
    prec[debut_segment] = np.nan
    return prec


def longueur_corps(df: pd.DataFrame, P: np.ndarray) -> np.ndarray:
    """Longueur du corps de chaque ligne : médiane, pour la souris, de la distance
    museau → base de la queue sur tout l'enregistrement (robuste aux postures)."""
    a, b = REF_LONGUEUR
    longueur = np.linalg.norm(P[:, a] - P[:, b], axis=-1)
    cles = [df["enregistrement"], df[ID_COL]]
    return pd.Series(longueur, index=df.index).groupby(cles).transform("median").to_numpy()


# ---------------------------------------------------------------------------
# Algorithme 1
# ---------------------------------------------------------------------------
def groupes_variante(variante: str) -> list[str]:
    """Groupes supplémentaires d'une variante : "social+bbox" → ["social", "bbox"]."""
    groupes = [g.strip() for g in variante.split("+") if g.strip() and g.strip() != "base"]
    inconnus = [g for g in groupes if g not in GROUPES_SUPPLEMENTAIRES and g not in REMPLACEMENTS]
    if inconnus:
        raise ValueError(f"Variante inconnue : {inconnus}. Choix : {VARIANTES}")
    if sum(g in REMPLACEMENTS for g in groupes) > 1:
        raise ValueError("« brut » et « ego » ne se combinent pas entre eux.")
    return groupes


def caracteristiques_bsoid(P: np.ndarray, lc: np.ndarray, segments: np.ndarray,
                           normaliser: bool, index) -> pd.DataFrame:
    """Les 64 caractéristiques de l'Algorithme 1 de B-SOiD : distances L, changements
    d'angle Θ et déplacements D (voir le haut du fichier)."""
    # --- L : distances entre paires --------------------------------------
    V = P[:, J_PAIRE] - P[:, I_PAIRE]                   # vecteurs i→j : (n, 28, 2)
    L = np.linalg.norm(V, axis=-1)                      # (n, 28)

    # --- Θ : changement d'angle de chaque vecteur entre t-1 et t ---------
    # angle signé = atan2(produit vectoriel, produit scalaire)
    # (l'article écrit arccos, qui donne la même valeur absolue mais perd le sens
    #  de rotation et devient imprécis près de 0° et 180°)
    V_prec = frame_precedente(V, segments)
    croix = V_prec[..., 0] * V[..., 1] - V_prec[..., 1] * V[..., 0]
    scalaire = (V_prec * V).sum(axis=-1)
    theta = np.degrees(np.arctan2(croix, scalaire))      # (n, 28), dans ]-180°, 180°]

    # --- D : déplacement de chaque keypoint entre t-1 et t --------------
    D = np.linalg.norm(P - frame_precedente(P, segments), axis=-1)   # (n, 8)

    # --- Normalisation par la longueur du corps --------------------------
    if normaliser:
        L = L / lc[:, None]                             # (n, 1) → s'applique à chaque colonne
        D = D / lc[:, None]

    return pd.DataFrame(np.hstack([L, theta, D]), columns=COLS_CARACTERISTIQUES, index=index)


def extraire_caracteristiques(df: pd.DataFrame, normaliser: bool = True,
                              variante: str = "base") -> tuple[pd.DataFrame, list[str]]:
    """Ajoute à `df` les 64 caractéristiques B-SOiD (L, Θ, D), plus celles de la variante.

    normaliser=True : distances et déplacements divisés par la longueur du corps
    de la souris (unités « longueurs de corps » au lieu de pixels). Les angles
    ne sont pas touchés.
    variante : "base", "vitesses", "bbox", "position", "social" (combinables avec « + »),
               ou "brut" / "ego" (références sans B-SOiD, qui remplacent les 64).
    `df` doit contenir UN enregistrement complet (toutes les souris : nécessaire
    pour les caractéristiques sociales).
    Renvoie (df avec les nouvelles colonnes, liste des noms de ces colonnes).
    """
    # Les calculs « frame précédente » supposent les lignes triées par segment puis frame
    df = df.sort_values(["segment", "frame_id"]).reset_index(drop=True)
    segments = df["segment"].to_numpy()

    P = positions(df)                                   # (n, 8, 2)
    lc = longueur_corps(df, P)                          # (n,) longueur du corps
    groupes = groupes_variante(variante)

    # --- Caractéristiques principales : B-SOiD, ou une référence sans B-SOiD ---
    remplacement = [g for g in groupes if g in REMPLACEMENTS]
    if remplacement:
        calcul = {"brut": caracteristiques_brutes, "ego": caracteristiques_ego}[remplacement[0]]
        feats = calcul(df, P, lc, segments)
    else:
        feats = caracteristiques_bsoid(P, lc, segments, normaliser, df.index)
    colonnes = list(feats.columns)

    # --- Groupes supplémentaires de la variante ---------------------------
    calculs = {"vitesses": caracteristiques_vitesses, "bbox": caracteristiques_bbox,
               "position": caracteristiques_position, "social": caracteristiques_sociales}
    for groupe in [g for g in groupes if g in GROUPES_SUPPLEMENTAIRES]:
        supp = calculs[groupe](df, P, lc, segments)
        feats = pd.concat([feats, supp], axis=1)
        colonnes += list(supp.columns)
    return pd.concat([df, feats], axis=1), colonnes


# ---------------------------------------------------------------------------
# Groupes supplémentaires (variantes)
# Chaque fonction reçoit df, P (n, 8, 2), lc (longueur du corps, n) et segments,
# et renvoie un DataFrame aligné sur df.
# ---------------------------------------------------------------------------
I_MUSEAU, I_CENTROIDE, I_QUEUE = (KEYPOINTS.index(k) for k in ("museau", "centroide", "base_queue"))


def direction_corps(P: np.ndarray) -> np.ndarray:
    """Vecteur unitaire base de la queue → museau (vers où la souris est tournée)."""
    v = P[:, I_MUSEAU] - P[:, I_QUEUE]
    norme = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, norme, out=np.zeros_like(v), where=norme > 0)


def caracteristiques_vitesses(df, P, lc, segments) -> pd.DataFrame:
    """Vitesse PrecisionTrack (px/frame) exprimée dans le repère du corps, en
    longueurs de corps par frame : norme, composante avant (+) / arrière (-),
    composante latérale (valeur absolue)."""
    v = df[["vx", "vy"]].to_numpy(float)
    h = direction_corps(P)
    return pd.DataFrame({
        "vit_norme": np.linalg.norm(v, axis=-1) / lc,
        "vit_avant": (v * h).sum(axis=-1) / lc,
        "vit_laterale": np.abs(v[:, 0] * h[:, 1] - v[:, 1] * h[:, 0]) / lc,
    }, index=df.index)


def caracteristiques_bbox(df, P, lc, segments) -> pd.DataFrame:
    """Géométrie de la bounding box : aire (en longueurs de corps²) et allongement
    (grand côté / petit côté). Attention : la boîte est alignée sur l'image, donc
    ces valeurs dépendent aussi de l'orientation de la souris."""
    w, h = df["bb_w"].to_numpy(float), df["bb_h"].to_numpy(float)
    return pd.DataFrame({
        "bb_aire": w * h / lc ** 2,
        "bb_allongement": np.maximum(w, h) / np.maximum(np.minimum(w, h), 1),
    }, index=df.index)


def caracteristiques_position(df, P, lc, segments) -> pd.DataFrame:
    """Position absolue du centroïde dans l'enclos (0 à 1 sur chaque axe) et distance
    au mur le plus proche (en longueurs de corps, 0 dans les niches)."""
    from enclos import MURS

    x, y = P[:, I_CENTROIDE, 0], P[:, I_CENTROIDE, 1]
    m = MURS
    dist_mur = np.minimum.reduce([x - m["x_min"], m["x_max"] - x, y - m["y_min"], m["y_max"] - y])
    return pd.DataFrame({
        "pos_x_norm": (x - m["x_min"]) / (m["x_max"] - m["x_min"]),
        "pos_y_norm": (y - m["y_min"]) / (m["y_max"] - m["y_min"]),
        "dist_mur": np.clip(dist_mur, 0, None) / lc,
    }, index=df.index)


def caracteristiques_sociales(df, P, lc, segments, taille_bloc: int = 40_000) -> pd.DataFrame:
    """Relations avec les autres souris de la même frame (distances en longueurs de corps) :
      soc_dist_voisine         : distance centroïde → centroïde de la plus proche voisine
      soc_museau_voisine       : distance museau → centroïde le plus proche (exploration d'une autre souris)
      soc_museau_queue_voisine : distance museau → base de queue la plus proche (reniflage ano-génital)
      soc_orientation          : cosinus entre la direction du corps et la direction de la plus
                                 proche voisine (1 = tournée vers elle, -1 = dos à elle)
      soc_n_proches            : nombre de voisines à moins de RAYON_PROCHE longueurs de corps
      soc_rapprochement        : variation de soc_dist_voisine depuis la frame précédente
                                 (négatif = se rapproche)
    Une souris seule dans la frame reçoit DISTANCE_MAX, orientation 0 et 0 voisine.
    Limite : seules les souris suivies (identifiant ≥ 0) sont visibles."""
    frames = df["frame_id"].to_numpy()
    ordre = np.argsort(frames, kind="stable")
    f_tri = frames[ordre]
    debuts = np.flatnonzero(np.r_[True, f_tri[1:] != f_tri[:-1]])
    tailles = np.diff(np.r_[debuts, len(f_tri)])
    n_frames, m_max = len(debuts), int(tailles.max())

    # Tableaux « frame × souris » (complétés par NaN) : centroïdes et bases de queue
    num_frame = np.empty(len(df), dtype=np.int64)
    rang = np.empty(len(df), dtype=np.int64)
    num_frame[ordre] = np.repeat(np.arange(n_frames), tailles)
    rang[ordre] = np.arange(len(df)) - np.repeat(debuts, tailles)
    C = np.full((n_frames, m_max, 2), np.nan, dtype=np.float32)
    Q = np.full((n_frames, m_max, 2), np.nan, dtype=np.float32)
    C[num_frame, rang] = P[:, I_CENTROIDE]
    Q[num_frame, rang] = P[:, I_QUEUE]

    h = direction_corps(P)
    sortie = {c: np.empty(len(df)) for c in COLS_SOCIAL if c != "soc_rapprochement"}
    for a in range(0, len(df), taille_bloc):
        b = slice(a, min(a + taille_bloc, len(df)))
        autres_c, autres_q = C[num_frame[b]], Q[num_frame[b]]          # (bloc, m_max, 2)
        soi = np.zeros(autres_c.shape[:2], dtype=bool)
        soi[np.arange(soi.shape[0]), rang[b]] = True                    # exclure la souris elle-même

        def distances(point, autres):
            d = np.linalg.norm(autres - point[:, None, :].astype(np.float32), axis=-1)
            d[soi] = np.nan
            return d

        d_cc = distances(P[b, I_CENTROIDE], autres_c)
        d_mc = distances(P[b, I_MUSEAU], autres_c)
        d_mq = distances(P[b, I_MUSEAU], autres_q)
        lc_b = lc[b]
        seule = np.all(np.isnan(d_cc), axis=1)
        with np.errstate(all="ignore"):
            plus_proche = np.where(seule, 0, np.nanargmin(np.where(seule[:, None], 0, d_cc), axis=1))
            vers = autres_c[np.arange(len(plus_proche)), plus_proche] - P[b, I_CENTROIDE]
            norme = np.linalg.norm(vers, axis=-1)
            cos = (vers * h[b]).sum(axis=-1) / norme
            sortie["soc_dist_voisine"][b] = np.nanmin(np.where(seule[:, None], np.inf, d_cc), axis=1) / lc_b
            sortie["soc_museau_voisine"][b] = np.nanmin(np.where(seule[:, None], np.inf, d_mc), axis=1) / lc_b
            sortie["soc_museau_queue_voisine"][b] = np.nanmin(np.where(seule[:, None], np.inf, d_mq), axis=1) / lc_b
        sortie["soc_orientation"][b] = np.where(seule | ~np.isfinite(cos), 0, cos)
        sortie["soc_n_proches"][b] = np.nansum(d_cc < RAYON_PROCHE * lc_b[:, None], axis=1)

    resultat = pd.DataFrame(sortie, index=df.index)
    for c in ("soc_dist_voisine", "soc_museau_voisine", "soc_museau_queue_voisine"):
        resultat[c] = resultat[c].clip(upper=DISTANCE_MAX)
    resultat["soc_rapprochement"] = (resultat["soc_dist_voisine"].to_numpy()
                                     - frame_precedente(resultat["soc_dist_voisine"].to_numpy(), segments))
    return resultat[COLS_SOCIAL]


# ---------------------------------------------------------------------------
# Variantes de référence sans B-SOiD (remplacent les 64 caractéristiques)
# ---------------------------------------------------------------------------
def caracteristiques_brutes(df, P, lc, segments) -> pd.DataFrame:
    """Les données du jeu telles quelles, en pixels : coordonnées des 8 keypoints,
    bounding box (coin supérieur gauche, largeur, hauteur) et vitesses PrecisionTrack.
    Aucune transformation : la position et l'orientation dans l'image sont incluses."""
    brut = pd.DataFrame(index=df.index)
    for i in range(N_KEYPOINTS):
        brut[f"brut_x{i}"] = P[:, i, 0]
    for i in range(N_KEYPOINTS):
        brut[f"brut_y{i}"] = P[:, i, 1]
    for c in ("bb_x", "bb_y", "bb_w", "bb_h", "vx", "vy"):
        brut[f"brut_{c}"] = df[c].to_numpy(float)
    return brut[COLS_BRUT]


def caracteristiques_ego(df, P, lc, segments) -> pd.DataFrame:
    """Pose égocentrée : chaque keypoint exprimé dans le repère du corps de la souris.
      origine  : le centroïde
      axe avant: direction base de la queue → museau
      unité    : la longueur du corps
    ego_avant_<point> > 0 : le point est devant le centroïde ; ego_cote_<point> : à gauche
    ou à droite de l'axe. La position et l'orientation dans l'enclos disparaissent.
    S'y ajoutent les vitesses dans le même repère (cf. caracteristiques_vitesses)."""
    h = direction_corps(P)                                    # axe avant (unitaire)
    n = np.stack([-h[:, 1], h[:, 0]], axis=-1)                # axe latéral
    rel = P - P[:, [I_CENTROIDE]]                             # (n, 8, 2), relatif au centroïde
    avant = (rel * h[:, None, :]).sum(axis=-1) / lc[:, None]  # (n, 8)
    cote = (rel * n[:, None, :]).sum(axis=-1) / lc[:, None]
    garder = [KEYPOINTS.index(k) for k in POINTS_EGO]
    ego = pd.DataFrame(np.hstack([avant[:, garder], cote[:, garder]]),
                       columns=COLS_EGO[:2 * len(POINTS_EGO)], index=df.index)
    vit = caracteristiques_vitesses(df, P, lc, segments)
    for c in ("norme", "avant", "laterale"):
        ego[f"ego_vit_{c}"] = vit[f"vit_{c}"].to_numpy()
    return ego[COLS_EGO]


# ---------------------------------------------------------------------------
# Vérification rapide
# ---------------------------------------------------------------------------
def resumer(df: pd.DataFrame) -> None:
    """Affiche quelques statistiques pour vérifier que les valeurs sont plausibles."""
    groupes = {"Distances (L)": COLS_DIST, "Angles (Θ, degrés)": COLS_ANGLE,
               "Déplacements (D)": COLS_DEPL}
    print(f"=== Caractéristiques : {len(COLS_CARACTERISTIQUES)} colonnes, {len(df):,} lignes ===")
    for nom, cols in groupes.items():
        v = df[cols].to_numpy()
        print(f"{nom:20s} médiane {np.nanmedian(v):7.3f} | 1er–99e centile "
              f"[{np.nanpercentile(v, 1):7.3f}, {np.nanpercentile(v, 99):7.3f}] | "
              f"NaN : {np.isnan(v).any(axis=1).sum():,} lignes")


if __name__ == "__main__":
    from preparation import lister_enregistrements, preparer_enregistrement

    nom = next(iter(lister_enregistrements()))
    df, cols = extraire_caracteristiques(preparer_enregistrement(nom, afficher=False))
    resumer(df)