import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from hmmlearn import hmm
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    adjusted_rand_score,
    adjusted_mutual_info_score,
    normalized_mutual_info_score,
    homogeneity_score,
    f1_score,
)
from sklearn.metrics.cluster import contingency_matrix
from vame.util.auxiliary import read_config

# --- 1. PARAMÈTRES À ADAPTER ---
config_path = "PrecisionTrack-Clean/config.yaml"

csv_par_video = {
    "13-10-02": "data/13-10-02_actions.csv",
    "13-20-02": "data/13-20-02_actions.csv",
    "13-40-02": "data/13-40-02_actions.csv",
}

# Mettez le modèle VAME à évaluer (ex: hmm-20, hmm-15, kmeans-20...)
n_cluster = 20
param = "hmm"   # "hmm" ou "kmeans"

# Si la diapo évalue uniquement sur 1 vidéo de validation (ex: ["13-40-02"]), filtrez ici (ou None pour toutes)
videos_validation = None  # ex: ["13-40-02"]

cfg = read_config(Path(config_path).resolve())
project_dir = str(Path(config_path).resolve().parent)
model_name = cfg["model_name"]
offset = cfg["time_window"] // 2

dfs = {vid: pd.read_csv(p, sep=None, engine="python") for vid, p in csv_par_video.items()}

all_vame, all_mart, all_latents, all_mouse_ids = [], [], [], []
seq_latents_stability, seq_lengths_stability = [], []

# --- 2. CHARGEMENT DES DONNÉES ---
for file in cfg["video_sets"]:
    m = re.match(r"(.+)_id(\d+)$", file)
    if not m:
        continue
    vid, inst_id = m.group(1), int(m.group(2))
    if vid not in dfs:
        continue
    if videos_validation is not None and vid not in videos_validation:
        continue

    folder = os.path.join(project_dir, "results", file, model_name, f"{param}-{n_cluster}")
    lab_path = os.path.join(folder, f"{n_cluster}_km_label_{file}.npy")
    lat_path = os.path.join(folder, f"latent_vector_{file}.npy")
    if not os.path.exists(lab_path) or not os.path.exists(lat_path):
        continue

    vame_lab = np.load(lab_path)
    lat = np.load(lat_path)
    seq_latents_stability.append(lat[:3000])  # bloc continu par souris pour ARI stabilité rapide
    seq_lengths_stability.append(min(len(lat), 3000))

    df = dfs[vid]
    df_mouse = df[df["instance_id"] == inst_id].drop_duplicates(subset="frame_id").sort_values("frame_id")
    max_frame = int(df["frame_id"].max())

    if abs(len(vame_lab) - len(df_mouse)) < abs(len(vame_lab) - max_frame):
        mf = df_mouse["frame_id"].values
        end = min(len(mf), offset + len(vame_lab))
        aligned_frames = mf[offset:end]
        vame_lab = vame_lab[:len(aligned_frames)]
        lat = lat[:len(aligned_frames)]
    else:
        aligned_frames = np.arange(len(vame_lab)) + offset

    sup = df_mouse.set_index("frame_id")["action"].reindex(aligned_frames)
    valid = sup.notna().values

    all_vame.append(vame_lab[valid].astype(int))
    all_mart.append(sup[valid].astype(str).values)
    all_latents.append(lat[valid])
    all_mouse_ids.append(np.full(valid.sum(), file))

vame_all = np.concatenate(all_vame)
mart_all = np.concatenate(all_mart)
X_all = np.vstack(all_latents)
mouse_all = np.concatenate(all_mouse_ids)

# --- 3. CALCUL DES MÉTRIQUES ---
nb_groupes = len(np.unique(vame_all))
ami_mart = adjusted_mutual_info_score(mart_all, vame_all)
homog = homogeneity_score(mart_all, vame_all)
identite_ami = adjusted_mutual_info_score(mouse_all, vame_all)
identite_nmi = normalized_mutual_info_score(mouse_all, vame_all)

# F1 par action MART (mapping majoritaire) & Sous-groupes >= 80% Other
vame_classes = np.unique(vame_all)
mart_classes = np.unique(mart_all)
cm = contingency_matrix(vame_all, mart_all)

mapping = {v: mart_classes[np.argmax(cm[i])] for i, v in enumerate(vame_classes)}
vame_mapped = np.array([mapping[v] for v in vame_all])

actions_cibles = ["Running", "Grooming", "Rearing", "Interacting"]
f1_actions = f1_score(mart_all, vame_mapped, labels=actions_cibles, average=None, zero_division=0)

other_idx = list(mart_classes).index("Other")
pct_other = cm[:, other_idx] / cm.sum(axis=1)
sous_groupes_other = int(np.sum(pct_other >= 0.80))

# ARI stabilité (rapide : sur un échantillon continu de 5 souris, 2000 frames chacune)
X_stab = np.vstack([s[:2000] for s in seq_latents_stability[:5]])
len_stab = [min(len(s), 2000) for s in seq_latents_stability[:5]]

if param == "kmeans":
    p1 = KMeans(n_clusters=n_cluster, random_state=0, n_init=10).fit_predict(X_stab)
    p2 = KMeans(n_clusters=n_cluster, random_state=42, n_init=10).fit_predict(X_stab)
else:
    m1 = hmm.GaussianHMM(n_components=n_cluster, covariance_type="diag", n_iter=30, random_state=0).fit(X_stab, len_stab)
    m2 = hmm.GaussianHMM(n_components=n_cluster, covariance_type="diag", n_iter=30, random_state=42).fit(X_stab, len_stab)
    p1 = m1.predict(X_stab, len_stab)
    p2 = m2.predict(X_stab, len_stab)
ari_stabilite = adjusted_rand_score(p1, p2)

# F1 d'un classifieur simple sur les vecteurs latents (5 actions MART)
idx = np.linspace(0, len(X_all) - 1, min(len(X_all), 60000), dtype=int)
X_tr, X_te, y_tr, y_te = train_test_split(X_all[idx], mart_all[idx], test_size=0.2, random_state=42, stratify=mart_all[idx])
clf = LogisticRegression(max_iter=500).fit(X_tr, y_tr)
y_pred = clf.predict(X_te)
f1_clf_macro = f1_score(y_te, y_pred, average="macro", zero_division=0)
f1_clf_weighted = f1_score(y_te, y_pred, average="weighted", zero_division=0)

# --- 4. AFFICHAGE PRÊT POUR VOS TABLEAUX ---
print("\n=== TABLEAU 1 (VAME) ===")
print(f"Nb. de groupes            : {nb_groupes}")
print(f"ARI stabilité             : {ari_stabilite:.2f}")
print(f"AMI avec MART             : {ami_mart:.2f}")
for act, val in zip(actions_cibles, f1_actions):
    print(f"F1 {act:<12}           : {val:.2f}")
print(f"Sous-groupes dans 'Other' : {sous_groupes_other}")

print("\n=== TABLEAU 2 (VAME) ===")
print(f"Sous-groupes dans 'Other' : {sous_groupes_other}")
print(f"Homogénéité               : {homog:.2f}")
print(f"Identité (AMI souris)     : {identite_ami:.2f}  (NMI souris = {identite_nmi:.2f})")
print(f"F1 classifieur simple     : macro={f1_clf_macro:.2f} | weighted={f1_clf_weighted:.2f}")