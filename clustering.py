"""
clustering.py
-------------
Wrapper around sklearn clustering algorithms.
Provides:
  - run_kmeans
  - run_agglomerative
  - run_dbscan
  - baseline_pca_kmeans    (PCA + KMeans baseline)
  - baseline_ae_kmeans     (simple linear AE + KMeans)
"""

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# ═══════════════════════════════════════════════════════════════════════════
# Core clustering
# ═══════════════════════════════════════════════════════════════════════════

def run_kmeans(Z: np.ndarray, n_clusters: int = 5,
               seed: int = 42) -> np.ndarray:
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=20)
    labels = km.fit_predict(Z)
    return labels, km


def run_agglomerative(Z: np.ndarray, n_clusters: int = 5,
                      linkage: str = "ward") -> np.ndarray:
    ag = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    labels = ag.fit_predict(Z)
    return labels, ag


def run_dbscan(Z: np.ndarray, eps: float = 1.0,
               min_samples: int = 5) -> np.ndarray:
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(Z)
    return labels, db


# ═══════════════════════════════════════════════════════════════════════════
# Baselines
# ═══════════════════════════════════════════════════════════════════════════

def baseline_pca_kmeans(X: np.ndarray, n_components: int = 16,
                         n_clusters: int = 5,
                         seed: int = 42):
    """PCA dimensionality reduction followed by KMeans."""
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)
    pca    = PCA(n_components=n_components, random_state=seed)
    Z_pca  = pca.fit_transform(X_sc)
    labels, km = run_kmeans(Z_pca, n_clusters, seed)
    print(f"[Baseline PCA+KMeans] explained_var={pca.explained_variance_ratio_.sum():.3f}")
    return labels, Z_pca, pca


def baseline_ae_kmeans(X: np.ndarray, latent_dim: int = 16,
                        n_clusters: int = 5, epochs: int = 80,
                        lr: float = 1e-3, seed: int = 42):
    """
    Shallow linear Autoencoder (no VAE) + KMeans.
    Encoder: X → W_enc (X.shape[1] × latent_dim)
    Decoder: Z → W_dec (latent_dim × X.shape[1])
    Loss: MSE
    """
    rng = np.random.default_rng(seed)
    N, D = X.shape

    # Initialise
    W_enc = rng.normal(0, 0.01, (D, latent_dim)).astype(np.float32)
    W_dec = rng.normal(0, 0.01, (latent_dim, D)).astype(np.float32)
    b_enc = np.zeros(latent_dim, np.float32)
    b_dec = np.zeros(D, np.float32)

    # Adam states
    params = {"We": W_enc, "Wd": W_dec, "be": b_enc, "bd": b_dec}
    m = {k: np.zeros_like(v) for k, v in params.items()}
    v = {k: np.zeros_like(v) for k, v in params.items()}
    t = 0
    b1, b2, eps = 0.9, 0.999, 1e-8
    batch_size = 64

    for epoch in range(1, epochs + 1):
        idx = rng.permutation(N)
        t += 1
        for start in range(0, N, batch_size):
            bi     = idx[start:start + batch_size]
            batch  = X[bi]
            # Forward
            Z      = np.maximum(0, batch @ W_enc + b_enc)   # ReLU
            X_hat  = Z @ W_dec + b_dec
            # Loss + grad
            dL     = 2 * (X_hat - batch) / len(bi)
            # Decoder grad
            g_Wd   = Z.T @ dL
            g_bd   = dL.sum(0)
            dZ     = dL @ W_dec.T * (Z > 0)
            # Encoder grad
            g_We   = batch.T @ dZ
            g_be   = dZ.sum(0)
            grads  = {"We": g_We, "Wd": g_Wd, "be": g_be, "bd": g_bd}
            # Adam update
            for k in params:
                m[k]  = b1 * m[k] + (1 - b1) * grads[k]
                v[k]  = b2 * v[k] + (1 - b2) * grads[k]**2
                mh    = m[k] / (1 - b1**t)
                vh    = v[k] / (1 - b2**t)
                params[k] -= lr * mh / (np.sqrt(vh) + eps)

    # Extract latent
    Z_ae = np.maximum(0, X @ params["We"] + params["be"])
    labels, km = run_kmeans(Z_ae, n_clusters, seed)
    return labels, Z_ae


# ═══════════════════════════════════════════════════════════════════════════
# Auto-tune DBSCAN eps using nearest-neighbour heuristic
# ═══════════════════════════════════════════════════════════════════════════

def tune_dbscan_eps(Z: np.ndarray, k: int = 5, percentile: float = 90):
    """Return a reasonable eps for DBSCAN based on k-NN distances."""
    from sklearn.neighbors import NearestNeighbors
    nn  = NearestNeighbors(n_neighbors=k).fit(Z)
    d, _ = nn.kneighbors(Z)
    eps  = np.percentile(d[:, -1], percentile)
    return eps
