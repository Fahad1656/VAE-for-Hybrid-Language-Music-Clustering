"""
visualisation.py
----------------
All plotting functions for the VAE music clustering project.

Functions
---------
plot_loss_curves          — training history
plot_tsne                 — t-SNE 2-D projection coloured by label
plot_latent_pca           — PCA 2-D of latent space
plot_cluster_distribution — bar chart of genre/language per cluster
plot_metric_comparison    — grouped bar chart comparing all methods
plot_reconstruction       — show original vs reconstructed features
plot_latent_traversal     — interpolate through latent dims (Beta-VAE)
save_all_figures          — save every figure in the results dir
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # headless rendering
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import os

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# ── Colour palette ─────────────────────────────────────────────────────────
GENRE_COLORS = {
    "Pop":       "#FF6B6B",
    "Rock":      "#4ECDC4",
    "Classical": "#45B7D1",
    "Folk":      "#96CEB4",
    "Jazz":      "#FFEAA7",
}
LANG_COLORS  = {"English": "#6C5CE7", "Bangla": "#FD79A8"}
CLUSTER_CMAP = "tab10"

GENRES    = ["Pop", "Rock", "Classical", "Folk", "Jazz"]
LANGUAGES = ["English", "Bangla"]


# ═══════════════════════════════════════════════════════════════════════════
# Helper
# ═══════════════════════════════════════════════════════════════════════════

def _save(fig, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  [vis] Saved → {path}")


def _pca2d(Z: np.ndarray):
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(Z)


def _tsne2d(Z: np.ndarray, seed: int = 42):
    perp = min(30, max(5, Z.shape[0] // 10))
    ts   = TSNE(n_components=2, perplexity=perp,
                random_state=seed, max_iter=600, learning_rate="auto",
                init="pca")
    return ts.fit_transform(Z)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Training Loss Curves
# ═══════════════════════════════════════════════════════════════════════════

def plot_loss_curves(history: dict, title: str = "VAE Training Loss",
                     save_path: str = None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, color in zip(axes,
                               ["total", "recon", "kl"],
                               ["#2d3436", "#e17055", "#0984e3"]):
        ax.plot(history[key], color=color, linewidth=2)
        ax.set_title(key.capitalize() + " Loss")
        ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
        ax.grid(alpha=0.3)
    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 2. t-SNE plot
# ═══════════════════════════════════════════════════════════════════════════

def plot_tsne(Z: np.ndarray, labels: np.ndarray,
              label_names: list = None, title: str = "t-SNE",
              color_map: dict = None, save_path: str = None):
    Z2 = _tsne2d(Z)
    unique  = np.unique(labels)
    n_labs  = len(unique)
    cmap    = plt.get_cmap(CLUSTER_CMAP)

    fig, ax = plt.subplots(figsize=(9, 7))
    for i, lab in enumerate(unique):
        mask = labels == lab
        name = label_names[lab] if label_names else str(lab)
        col  = color_map[name] if color_map and name in color_map else cmap(i / n_labs)
        ax.scatter(Z2[mask, 0], Z2[mask, 1],
                   c=[col], label=name, alpha=0.7, s=25, edgecolors="none")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2")
    ax.legend(loc="best", markerscale=1.5, fontsize=9)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 3. PCA latent space
# ═══════════════════════════════════════════════════════════════════════════

def plot_latent_pca(Z: np.ndarray, labels: np.ndarray,
                    label_names: list = None,
                    color_map: dict = None,
                    title: str = "Latent Space (PCA)",
                    save_path: str = None):
    Z2      = _pca2d(Z)
    unique  = np.unique(labels)
    n_labs  = len(unique)
    cmap    = plt.get_cmap(CLUSTER_CMAP)

    fig, ax = plt.subplots(figsize=(9, 7))
    for i, lab in enumerate(unique):
        mask = labels == lab
        name = label_names[lab] if label_names else str(lab)
        col  = color_map[name] if color_map and name in color_map else cmap(i / n_labs)
        ax.scatter(Z2[mask, 0], Z2[mask, 1],
                   c=[col], label=name, alpha=0.7, s=25, edgecolors="none")

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.legend(loc="best", markerscale=1.5, fontsize=9)
    ax.grid(alpha=0.2)
    plt.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 4. Cluster distribution over genres/languages
# ═══════════════════════════════════════════════════════════════════════════

def plot_cluster_distribution(cluster_labels: np.ndarray,
                               true_labels: np.ndarray,
                               label_names: list,
                               title: str = "Genre Distribution per Cluster",
                               save_path: str = None):
    clusters  = np.unique(cluster_labels[cluster_labels != -1])
    n_cl      = len(clusters)
    n_lab     = len(label_names)
    counts    = np.zeros((n_cl, n_lab), dtype=int)

    for ci, cl in enumerate(clusters):
        mask = cluster_labels == cl
        for li in range(n_lab):
            counts[ci, li] = (true_labels[mask] == li).sum()

    x   = np.arange(n_cl)
    w   = 0.8 / n_lab
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(max(8, n_cl * 1.2), 5))

    for li in range(n_lab):
        ax.bar(x + li * w - 0.4 + w / 2, counts[:, li],
               width=w, label=label_names[li], color=cmap(li / n_lab),
               edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Cluster {c}" for c in clusters])
    ax.set_ylabel("Count"); ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="best", fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 5. Metric comparison bar chart
# ═══════════════════════════════════════════════════════════════════════════

def plot_metric_comparison(results: dict, save_path: str = None):
    """
    results = {
        "VAE+KMeans": {"Silhouette": .., "ARI": .., ...},
        "PCA+KMeans": {...},
        ...
    }
    """
    methods = list(results.keys())
    # Collect metric names (union)
    all_metrics = []
    for m in results.values():
        for k in m:
            if k not in all_metrics:
                all_metrics.append(k)
    # Exclude Davies-Bouldin from this chart for clarity (lower=better, different scale)
    metrics_plot = [m for m in all_metrics
                    if m not in ("Davies-Bouldin",) and not np.isnan(
                        list(results.values())[0].get(m, np.nan))]

    n_m   = len(metrics_plot)
    n_meth = len(methods)
    x     = np.arange(n_m)
    w     = 0.8 / n_meth
    cmap  = plt.get_cmap("Set2")

    fig, ax = plt.subplots(figsize=(max(10, n_m * 2), 5))
    for mi, meth in enumerate(methods):
        vals = [results[meth].get(metric, np.nan) for metric in metrics_plot]
        ax.bar(x + mi * w - 0.4 + w / 2, vals,
               width=w, label=meth, color=cmap(mi / n_meth),
               edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_plot, rotation=15, ha="right")
    ax.set_ylabel("Score"); ax.set_title("Clustering Performance Comparison",
                                          fontsize=13, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 6. Reconstruction comparison
# ═══════════════════════════════════════════════════════════════════════════

def plot_reconstruction(X_orig: np.ndarray, X_recon: np.ndarray,
                        n: int = 5, title: str = "VAE Reconstruction",
                        save_path: str = None):
    fig, axes = plt.subplots(2, n, figsize=(n * 3, 4))
    for i in range(n):
        axes[0, i].plot(X_orig[i],  color="#2d3436", linewidth=1)
        axes[0, i].set_title(f"Original {i+1}", fontsize=9)
        axes[0, i].axis("off")
        axes[1, i].plot(X_recon[i], color="#e17055", linewidth=1)
        axes[1, i].set_title(f"Recon {i+1}",    fontsize=9)
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original", fontsize=10)
    axes[1, 0].set_ylabel("Reconstructed", fontsize=10)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 7. Latent space traversal  (Beta-VAE disentanglement check)
# ═══════════════════════════════════════════════════════════════════════════

def plot_latent_traversal(vae, latent_dim_idx: int = 0,
                           n_steps: int = 7, base_z: np.ndarray = None,
                           title: str = "Latent Traversal",
                           save_path: str = None):
    """Traverse one latent dimension and plot decoded outputs."""
    if base_z is None:
        base_z = np.zeros((1, vae.latent_dim), dtype=np.float32)

    vals = np.linspace(-3, 3, n_steps)
    fig, axes = plt.subplots(1, n_steps, figsize=(n_steps * 2.5, 3))

    for i, v in enumerate(vals):
        z      = base_z.copy()
        z[0, latent_dim_idx] = v
        x_hat, _ = vae.decode(z)
        axes[i].plot(x_hat[0], linewidth=1, color="#0984e3")
        axes[i].set_title(f"z={v:.1f}", fontsize=9)
        axes[i].axis("off")

    fig.suptitle(f"{title}  (dim {latent_dim_idx})",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# 8. Summary heatmap of all metrics × methods
# ═══════════════════════════════════════════════════════════════════════════

def plot_metrics_heatmap(results: dict, save_path: str = None):
    methods = list(results.keys())
    all_metrics = []
    for m in results.values():
        for k in m:
            if k not in all_metrics:
                all_metrics.append(k)

    mat = np.full((len(methods), len(all_metrics)), np.nan)
    for mi, meth in enumerate(methods):
        for ki, key in enumerate(all_metrics):
            mat[mi, ki] = results[meth].get(key, np.nan)

    # Normalise each column to [0,1] for display
    mat_norm = mat.copy()
    for ki, key in enumerate(all_metrics):
        col   = mat[:, ki]
        valid = col[~np.isnan(col)]
        if len(valid) < 2:
            continue
        rng   = valid.max() - valid.min()
        if rng == 0:
            continue
        mat_norm[:, ki] = (col - valid.min()) / rng
        if key == "Davies-Bouldin":            # lower is better → invert
            mat_norm[:, ki] = 1 - mat_norm[:, ki]

    fig, ax = plt.subplots(figsize=(max(8, len(all_metrics) * 1.4),
                                     max(4, len(methods) * 0.8)))
    im = ax.imshow(mat_norm, cmap="YlGn", aspect="auto", vmin=0, vmax=1)

    ax.set_xticks(range(len(all_metrics)))
    ax.set_yticks(range(len(methods)))
    ax.set_xticklabels(all_metrics, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(methods, fontsize=10)

    # Annotate cells with raw values
    for mi in range(len(methods)):
        for ki in range(len(all_metrics)):
            val = mat[mi, ki]
            txt = f"{val:.3f}" if not np.isnan(val) else "—"
            ax.text(ki, mi, txt, ha="center", va="center",
                    fontsize=9, color="black")

    plt.colorbar(im, ax=ax, label="Normalised score (higher = better)")
    ax.set_title("Clustering Metrics Summary (all methods)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        _save(fig, save_path)
    return fig
