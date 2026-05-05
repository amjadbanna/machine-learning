import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

# Load dataset
df = pd.read_csv('q7-clustering-dataset.csv')
X = df[['X', 'Y']].values

# Plot raw data
plt.scatter(X[:, 0], X[:, 1])
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Raw Clustering Dataset')
plt.show()

# DBSCAN with default parameters
labels_default = DBSCAN().fit_predict(X)
unique = set(labels_default)
print(f"DBSCAN default — clusters: {len([l for l in unique if l != -1])}, noise: {np.sum(labels_default == -1)}")

plt.scatter(X[:, 0], X[:, 1], c=labels_default, cmap='tab10')
plt.title('DBSCAN (default: eps=0.5, min_samples=5)')
plt.show()

# DBSCAN parameter sweep
eps_values = [1.0, 2.0, 3.0, 5.0]
min_samples_values = [3, 5, 7]

fig, axes = plt.subplots(3, 4, figsize=(14, 9))
for row, ms in enumerate(min_samples_values):
    for col, ep in enumerate(eps_values):
        lbs = DBSCAN(eps=ep, min_samples=ms).fit_predict(X)
        n_clusters = len(set(lbs) - {-1})
        n_noise = np.sum(lbs == -1)
        axes[row][col].scatter(X[:, 0], X[:, 1], c=lbs, cmap='tab10', s=8)
        axes[row][col].set_title(f'eps={ep}, min_s={ms}\n{n_clusters} clusters, {n_noise} noise', fontsize=8)
        axes[row][col].set_xticks([])
        axes[row][col].set_yticks([])
plt.suptitle('DBSCAN Parameter Sweep')
plt.tight_layout()
plt.show()

# Best DBSCAN: eps=3.0, min_samples=5
labels_dbscan = DBSCAN(eps=3.0, min_samples=5).fit_predict(X)
sil_dbscan = silhouette_score(X, labels_dbscan)
print(f"DBSCAN (eps=3.0, min_samples=5) silhouette: {sil_dbscan:.4f}")

# KMeans with n_clusters=2
labels_kmeans = KMeans(n_clusters=2, random_state=42, n_init=10).fit_predict(X)
sil_kmeans = silhouette_score(X, labels_kmeans)
print(f"KMeans (n_clusters=2) silhouette: {sil_kmeans:.4f}")

# Agglomerative with n_clusters=2
labels_agg = AgglomerativeClustering(n_clusters=2).fit_predict(X)
sil_agg = silhouette_score(X, labels_agg)
print(f"AgglomerativeClustering (n_clusters=2) silhouette: {sil_agg:.4f}")

# Side-by-side comparison
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

for ax, labels, title, sil in zip(
    axes,
    [labels_dbscan, labels_kmeans, labels_agg],
    ['DBSCAN (eps=3.0, min_s=5)', 'KMeans (n_clusters=2)', 'Agglomerative (n_clusters=2)'],
    [sil_dbscan, sil_kmeans, sil_agg]
):
    ax.scatter(X[:, 0], X[:, 1], c=labels, cmap='tab10', s=20)
    ax.set_title(f'{title}\nSilhouette: {sil:.4f}')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')

plt.suptitle('Clustering Comparison')
plt.tight_layout()
plt.show()