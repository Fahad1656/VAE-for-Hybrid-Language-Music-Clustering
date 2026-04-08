"""
evaluation.py
-------------
Implements all 6 clustering metrics required by the assignment:

  1. Silhouette Score
  2. Calinski-Harabasz Index
  3. Davies-Bouldin Index
  4. Adjusted Rand Index  (ARI)
  5. Normalised Mutual Information  (NMI)
  6. Cluster Purity

Each function returns a scalar. The `evaluate_all` convenience function
runs all metrics and returns a dict.
"""

import numpy as np
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)


# ═══════════════════════════════════════════════════════════════════════════
# 1-3: Unsupervised metrics  (require X + labels only)
# ═══════════════════════════════════════════════════════════════════════════

def compute_silhouette(Z: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette Score — ranges [-1, 1]; higher is better."""
    unique = np.unique(labels)
    if len(unique) < 2 or (labels == -1).all():
        return np.nan
    # Remove noise points (DBSCAN label = -1)
    mask = labels != -1
    if mask.sum() < 2 or len(np.unique(labels[mask])) < 2:
        return np.nan
    return float(silhouette_score(Z[mask], labels[mask]))


def compute_calinski_harabasz(Z: np.ndarray, labels: np.ndarray) -> float:
    """Calinski-Harabasz Index — higher is better."""
    mask = labels != -1
    if len(np.unique(labels[mask])) < 2:
        return np.nan
    return float(calinski_harabasz_score(Z[mask], labels[mask]))


def compute_davies_bouldin(Z: np.ndarray, labels: np.ndarray) -> float:
    """Davies-Bouldin Index — lower is better."""
    mask = labels != -1
    if len(np.unique(labels[mask])) < 2:
        return np.nan
    return float(davies_bouldin_score(Z[mask], labels[mask]))


# ═══════════════════════════════════════════════════════════════════════════
# 4-6: Semi-supervised metrics  (require ground-truth labels)
# ═══════════════════════════════════════════════════════════════════════════

def compute_ari(labels_pred: np.ndarray, labels_true: np.ndarray) -> float:
    """Adjusted Rand Index — 1 is perfect, 0 is random."""
    mask = labels_pred != -1
    return float(adjusted_rand_score(labels_true[mask], labels_pred[mask]))


def compute_nmi(labels_pred: np.ndarray, labels_true: np.ndarray) -> float:
    """Normalised Mutual Information — [0, 1]; higher is better."""
    mask = labels_pred != -1
    return float(normalized_mutual_info_score(
        labels_true[mask], labels_pred[mask], average_method="arithmetic"))


def compute_purity(labels_pred: np.ndarray, labels_true: np.ndarray) -> float:
    """
    Cluster Purity:
        Purity = (1/N) Σ_k max_j |c_k ∩ t_j|
    """
    mask = labels_pred != -1
    lp   = labels_pred[mask]
    lt   = labels_true[mask]
    N    = mask.sum()
    total = 0
    for cl in np.unique(lp):
        cl_mask = lp == cl
        counts  = np.bincount(lt[cl_mask].astype(int))
        total  += counts.max()
    return float(total / N)


# ═══════════════════════════════════════════════════════════════════════════
# Convenience: run all metrics
# ═══════════════════════════════════════════════════════════════════════════

def evaluate_all(Z: np.ndarray, labels_pred: np.ndarray,
                 labels_true: np.ndarray = None) -> dict:
    """
    Returns a dict with all metrics.
    `labels_true` is needed for ARI, NMI, Purity.
    """
    metrics = {
        "Silhouette":          compute_silhouette(Z, labels_pred),
        "Calinski-Harabasz":   compute_calinski_harabasz(Z, labels_pred),
        "Davies-Bouldin":      compute_davies_bouldin(Z, labels_pred),
    }
    if labels_true is not None:
        metrics["ARI"]     = compute_ari(labels_pred, labels_true)
        metrics["NMI"]     = compute_nmi(labels_pred, labels_true)
        metrics["Purity"]  = compute_purity(labels_pred, labels_true)
    return metrics


def print_metrics(name: str, metrics: dict):
    print(f"\n{'─'*52}")
    print(f"  {name}")
    print(f"{'─'*52}")
    for k, v in metrics.items():
        arrow = "↑" if k not in ("Davies-Bouldin",) else "↓"
        val   = f"{v:.4f}" if not np.isnan(v) else "N/A"
        print(f"  {k:<28} {val:>8}  {arrow}")
    print(f"{'─'*52}")
