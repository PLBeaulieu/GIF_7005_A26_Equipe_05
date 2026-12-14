import os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from vame.util.auxiliary import read_config

# 1. Config
config_path = "PrecisionTrack-Clean/config.yaml"
cfg = read_config(Path(config_path).resolve())
project_dir = str(Path(config_path).resolve().parent)

model_name = cfg["model_name"]
n_cluster = cfg["n_cluster"]
param = cfg["parameterization"]

# 2. Charger et échantillonner les vecteurs latents de toutes les souris
max_points_per_mouse = 3000
all_latents = []

for file in cfg["video_sets"]:
    path_latent = os.path.join(
        project_dir, "results", file, model_name,
        f"{param}-{n_cluster}", f"latent_vector_{file}.npy"
    )
    if not os.path.exists(path_latent):
        continue
    lat = np.load(path_latent)
    if len(lat) > max_points_per_mouse:
        idx = np.linspace(0, len(lat) - 1, max_points_per_mouse, dtype=int)
        lat = lat[idx]
    all_latents.append(lat)

X = np.vstack(all_latents)
print(f"Calcul de la méthode du coude sur {X.shape[0]} points (dim={X.shape[1]})...")

# 3. Tester différents nombres de clusters k
k_values = np.array([2, 4, 6, 8, 10, 12, 15, 20, 25, 30, 35, 40, 50])
inertias = []

for k in k_values:
    km = KMeans(n_clusters=int(k), random_state=42, n_init=10)
    km.fit(X)
    inertias.append(km.inertia_)
    print(f"k = {k:2d} -> inertie = {km.inertia_:.1f}")

inertias = np.array(inertias)

# 4. Détection automatique du coude (distance max à la droite reliant les deux extrémités)
x_norm = (k_values - k_values.min()) / (k_values.max() - k_values.min())
y_norm = (inertias - inertias.min()) / (inertias.max() - inertias.min())
p1, p2 = np.array([x_norm[0], y_norm[0]]), np.array([x_norm[-1], y_norm[-1]])
dists = [np.abs(np.cross(p2 - p1, p1 - np.array([x, y]))) / np.linalg.norm(p2 - p1)
         for x, y in zip(x_norm, y_norm)]
best_k = k_values[np.argmax(dists)]
print(f"\nCoude détecté automatiquement vers k = {best_k}")

# 5. Tracer le graphique
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(k_values, inertias, "o-", linewidth=2, markersize=6)
ax.axvline(best_k, color="red", linestyle="--", label=f"Coude suggéré (k={best_k})")
ax.set_xlabel("Nombre de clusters (k / n_cluster)")
ax.set_ylabel("Inertie (somme des distances au carré)")
ax.set_title("Méthode du coude sur l'espace latent VAME")
ax.set_xticks(k_values)
ax.grid(True, alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("methode_du_coude.png", dpi=250)
plt.close(fig)