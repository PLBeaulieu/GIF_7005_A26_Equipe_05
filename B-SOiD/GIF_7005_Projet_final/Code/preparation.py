"""
Étape 0 — Chargement, fusion et vérification des données PrecisionTrack.

Structure du projet :
    GIF_7005_Projet_final/
        Code/                      ← main.py et preparation.py
        Jeux de données/           ← DATA_DIR
            actions/    train/ (13-10-02.csv, 13-20-02.csv, 13-40-02.csv), val/, train_chunked/
            bboxes/     train/, val/, train_chunked/
            keypoints/  train/, val/, train_chunked/
            velocities/ train/, val/
Les dossiers *_chunked (mêmes données découpées en morceaux) sont ignorés.

Utilisation depuis main.py :
    from preparation import DATA_DIR, lister_enregistrements, preparer_enregistrement
    df = preparer_enregistrement("13-10-02")
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------------------
# Dossier qui contient CE fichier (indépendant du dossier d'où on lance Python).
PROJECT_DIR = Path(__file__).resolve().parent

# À ADAPTER : chemin vers le dossier qui contient actions/, bboxes/, etc.
#   - relatif au projet :  (PROJECT_DIR / ".." / "data").resolve()
#   - ou absolu :          Path(r"C:\Users\moi\Documents\data")   (Windows)
DATA_DIR = (PROJECT_DIR / ".." / "Jeux de données").resolve()

# ---------------------------------------------------------------------------
# Format des données PrecisionTrack
# ---------------------------------------------------------------------------
FRAME_COL = "frame_id"
CLASS_COL = "class_id"
ID_COL = "instance_id"
KEYS = [FRAME_COL, ID_COL]

FPS = 28  # fréquence d'acquisition des vidéos MICE (article PrecisionTrack, Methods)

# Ordre des keypoints : texte de l'article (Methods) + vérification géométrique sur 13-10-02
# (vue de dessus ; côté droit/gauche déterminé par rapport à l'axe queue → museau).
KEYPOINTS = ["museau", "oreille_d", "hanche_d", "hanche_g",
             "oreille_g", "centroide", "base_queue", "tag"]
N_KEYPOINTS = len(KEYPOINTS)
KP_X = [f"x{i}" for i in range(N_KEYPOINTS)]
KP_Y = [f"y{i}" for i in range(N_KEYPOINTS)]
KP_SCORE = [f"score{i}" for i in range(N_KEYPOINTS)]

# Colonnes renommées pour éviter les collisions (bboxes et keypoints ont tous deux x, y, score)
RENOMMAGE = {
    "actions":    {},                                            # action, with
    "bboxes":     {"x": "bb_x", "y": "bb_y", "w": "bb_w", "h": "bb_h", "score": "bb_score"},
    "keypoints":  {},                                            # x0..x7, y0..y7, score0..score7
    "velocities": {},                                            # vx, vy
}
SOURCES = list(RENOMMAGE)

# Paramètres de vérification
SAUT_MAX_PX = 150   # déplacement médian des keypoints au-delà duquel on suspecte un
                    # changement d'identité (le 99,99e centile observé est d'environ 100 px)
SEUIL_SCORE = 0.5   # keypoints sous ce score = peu fiables (sans effet si tous les scores valent 1)


# ---------------------------------------------------------------------------
# Localisation des fichiers
# ---------------------------------------------------------------------------
def _fichiers_source(source: str, dossier: Path = DATA_DIR) -> list[Path]:
    """CSV sous `dossier` dont le chemin contient un dossier `source`.
    Les versions « chunked » (le même enregistrement découpé en morceaux) sont ignorées."""
    dossier = Path(dossier)
    if not dossier.exists():
        raise FileNotFoundError(f"Dossier introuvable : {dossier} "
                                f"(calculé depuis {PROJECT_DIR}) — corrigez DATA_DIR.")
    fichiers = []
    for p in dossier.rglob("*.csv"):
        parties = [x.lower() for x in p.relative_to(dossier).parts[:-1]]
        if source in parties and not any("chunk" in x for x in parties):
            fichiers.append(p)
    return fichiers


def trouver_fichier(source: str, enregistrement: str, dossier: Path = DATA_DIR) -> Path:
    """Trouve le CSV <enregistrement> de la source donnée (ex. keypoints, 13-10-02)."""
    candidats = [p for p in _fichiers_source(source, dossier) if p.stem == enregistrement]
    if len(candidats) != 1:
        raise FileNotFoundError(f"{len(candidats)} fichier(s) {source}/{enregistrement}.csv "
                                f"trouvé(s) sous {dossier} : {candidats}")
    return candidats[0]


def detecter_split(chemin: Path) -> str:
    """Déduit 'train' ou 'val' du chemin du fichier ('' si rien ne l'indique)."""
    parties = [x.lower() for x in chemin.parts[-3:-1]]   # ex. ('keypoints', 'train')
    if any(x.startswith("val") for x in parties):
        return "val"
    if any(x.startswith("train") for x in parties):
        return "train"
    return ""


def lister_enregistrements(dossier: Path = DATA_DIR) -> dict[str, str]:
    """Enregistrements présents dans les quatre sources, avec leur split : {nom: split}."""
    noms = None
    for source in SOURCES:
        trouves = {p.stem for p in _fichiers_source(source, dossier)}
        noms = trouves if noms is None else noms & trouves
    return {n: detecter_split(trouver_fichier("keypoints", n, dossier)) for n in sorted(noms or [])}


# ---------------------------------------------------------------------------
# Chargement et fusion
# ---------------------------------------------------------------------------
def charger_enregistrement(enregistrement: str, dossier: Path = DATA_DIR) -> pd.DataFrame:
    """Charge les 4 sources d'un enregistrement et les fusionne sur (frame, souris)."""
    fusion = None
    for source in SOURCES:
        df = pd.read_csv(trouver_fichier(source, enregistrement, dossier))
        afficher_info = source == "keypoints"   # même message pour les 4 sources : un seul suffit
        manquantes = [c for c in KEYS if c not in df.columns]
        if manquantes:
            raise KeyError(f"{source} : colonnes clés absentes {manquantes}")
        df = df.drop(columns=[CLASS_COL], errors="ignore").rename(columns=RENOMMAGE[source])

        # Détections sans identité (-1) : plusieurs par frame possibles → impossibles à
        # apparier entre sources. On les retire avant la fusion.
        df = df[df[ID_COL] >= 0]

        # Doublons (même identifiant deux fois dans une frame) : dans les données réelles,
        # les deux poses sont loin l'une de l'autre (~1 800 px en médiane) → ce sont deux
        # souris différentes avec le même identifiant. Impossible de savoir laquelle est la
        # bonne : on retire les deux. La frame manquante coupera le segment (« trou »).
        doublons = df.duplicated(KEYS, keep=False)
        if doublons.any() and afficher_info:
            print(f"Info : {enregistrement}/{source} : {doublons.sum()} lignes retirées "
                  f"(identifiant présent deux fois dans la même frame)")
        df = df[~doublons]

        if fusion is None:
            fusion = df
        else:
            n_avant = len(fusion)
            fusion = fusion.merge(df, on=KEYS, how="inner", validate="one_to_one")
            if len(fusion) != n_avant or len(fusion) != len(df):
                print(f"Attention : {source} n'a pas exactement les mêmes lignes "
                      f"({n_avant} vs {len(df)} → {len(fusion)} après fusion)")
    fusion.insert(0, "enregistrement", enregistrement)
    fusion.insert(1, "split", detecter_split(trouver_fichier("keypoints", enregistrement, dossier)))
    return fusion.sort_values([ID_COL, FRAME_COL]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Nettoyage
# ---------------------------------------------------------------------------
def retirer_non_suivis(df: pd.DataFrame) -> pd.DataFrame:
    """Retire les détections sans identité (instance_id = -1)."""
    return df[df[ID_COL] >= 0].copy()


def remplacer_keypoints_peu_fiables(df: pd.DataFrame, seuil: float = SEUIL_SCORE) -> pd.DataFrame:
    """Comme B-SOiD : un keypoint sous le seuil de confiance est remplacé par sa
    dernière position fiable (déplacement nul). À appeler après ajouter_segments()."""
    df = df.copy()
    for x, y, s in zip(KP_X, KP_Y, KP_SCORE):
        peu_fiable = df[s] < seuil
        if peu_fiable.any():
            df[x] = df[x].astype(float)
            df[y] = df[y].astype(float)
            df.loc[peu_fiable, [x, y]] = np.nan
            df[[x, y]] = df.groupby("segment")[[x, y]].ffill()
    return df


def ajouter_segments(df: pd.DataFrame, saut_max_px: float = SAUT_MAX_PX) -> pd.DataFrame:
    """Numérote les séquences continues de chaque souris. Une nouvelle séquence commence :
    - quand des frames manquent (trou de suivi) ;
    - quand la pose saute de plus de `saut_max_px` d'une frame à l'autre
      (changement d'identité probable)."""
    df = df.sort_values([ID_COL, FRAME_COL]).copy()
    par_souris = df.groupby(ID_COL)
    trou = par_souris[FRAME_COL].diff() != 1          # vrai aussi pour la 1re frame (NaN)

    dx = par_souris[KP_X].diff().to_numpy(float)
    dy = par_souris[KP_Y].diff().to_numpy(float)
    deplacement = np.hypot(dx, dy)
    with warnings.catch_warnings():   # 1re frame de chaque souris : que des NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        saut_median = np.nanmedian(deplacement, axis=1)
    saut = pd.Series(saut_median, index=df.index).fillna(0) > saut_max_px

    df["coupure"] = np.select([trou, saut], ["trou", "saut"], default="")
    df["segment"] = (trou | saut).cumsum() - 1
    return df


# ---------------------------------------------------------------------------
# Rapport de vérification
# ---------------------------------------------------------------------------
def verifier(df: pd.DataFrame) -> None:
    """Affiche un rapport de qualité (df doit contenir la colonne 'segment')."""
    print(f"=== Vérification : {df['enregistrement'].iat[0]} {df['split'].iat[0]} ===")
    print(f"Lignes : {len(df):,} | frames : {df[FRAME_COL].nunique():,} "
          f"({df[FRAME_COL].min()}–{df[FRAME_COL].max()}) | souris : {df[ID_COL].nunique()}")

    souris_par_frame = df.groupby(FRAME_COL).size()
    print(f"Souris par frame : {souris_par_frame.value_counts().sort_index().to_dict()}")

    print(f"Doublons (frame, souris) : {df.duplicated(KEYS).sum()}")

    nan = df.isna().sum()
    print(f"Valeurs manquantes : {nan[nan > 0].to_dict() or 'aucune'}")

    scores = df[KP_SCORE].to_numpy()
    print(f"Scores des keypoints : valeurs distinctes = {np.unique(scores)[:10]}"
          + ("  → aucune information de confiance" if np.all(scores == scores.flat[0]) else ""))

    coupures = df["coupure"].value_counts()
    n_souris = df[ID_COL].nunique()
    print(f"Coupures : {coupures.get('trou', 0) - n_souris} trous de suivi, "
          f"{coupures.get('saut', 0)} sauts > {SAUT_MAX_PX} px")

    longueurs = df.groupby("segment").size()
    print(f"Segments : {len(longueurs)} | médiane {longueurs.median():.0f} frames | "
          f"min {longueurs.min()} | max {longueurs.max()} | < 10 frames : {(longueurs < 10).sum()}")

    print("\nRépartition des actions MART :")
    print(df["action"].value_counts(normalize=True).round(3).to_string())


# ---------------------------------------------------------------------------
# Pipeline complet de l'étape 0
# ---------------------------------------------------------------------------
def preparer_enregistrement(enregistrement: str, dossier: Path = DATA_DIR,
                            afficher: bool = True) -> pd.DataFrame:
    df = charger_enregistrement(enregistrement, dossier)   # retire déjà les -1
    df = ajouter_segments(df)
    df = remplacer_keypoints_peu_fiables(df)
    if afficher:
        verifier(df)
    return df


def afficher_arborescence(dossier: Path = DATA_DIR, max_fichiers: int = 4) -> None:
    """Affiche les dossiers et quelques fichiers par dossier (pour vérifier la structure)."""
    dossier = Path(dossier)
    for d in sorted([dossier, *[p for p in dossier.rglob("*") if p.is_dir()]]):
        fichiers = sorted(p.name for p in d.glob("*.csv"))
        niveau = len(d.relative_to(dossier).parts)
        print("  " * niveau + f"{d.name}/  ({len(fichiers)} csv) "
              + ", ".join(fichiers[:max_fichiers]) + (" ..." if len(fichiers) > max_fichiers else ""))


if __name__ == "__main__":
    afficher_arborescence()
    print(f"\nEnregistrements trouvés : {lister_enregistrements()}")