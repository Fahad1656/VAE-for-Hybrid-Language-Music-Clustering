"""
main.py
-------
End-to-end pipeline for the VAE Hybrid Language Music Clustering project.

Runs three stages:
  ① Easy   — Basic VAE + KMeans + t-SNE/PCA   (vs PCA+KMeans baseline)
  ② Medium — ConvVAE + hybrid features + KMeans / Agglomerative / DBSCAN
  ③ Hard   — BetaVAE + CVAE + multi-modal + full metric suite

All results saved to  results/clustering_metrics.csv
All figures saved to  results/latent_visualization/
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd

from dataset        import generate_dataset, normalise, generate_mfcc_sequences, GENRES, LANGUAGES
from vae            import VAE, ConvVAE, BetaVAE, CVAE
from clustering     import (run_kmeans, run_agglomerative, run_dbscan,
                            baseline_pca_kmeans, baseline_ae_kmeans, tune_dbscan_eps)
from evaluation     import evaluate_all, print_metrics
from visualisation  import (plot_loss_curves, plot_tsne, plot_latent_pca,
                             plot_cluster_distribution, plot_metric_comparison,
                             plot_reconstruction, plot_latent_traversal,
                             plot_metrics_heatmap)

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
VIS_DIR     = os.path.join(RESULTS_DIR, "latent_visualization")
os.makedirs(VIS_DIR, exist_ok=True)

N_PER_CLASS = 100        # 100 × 5 genres × 2 languages = 1000 samples
N_CLUSTERS  = 5          # = number of genres
LATENT_DIM  = 16
EPOCHS_BASE = 120
EPOCHS_CONV = 100
EPOCHS_BETA = 120

all_results = {}   # will be written to CSV at end


# ════════════════════════════════════════════════════════════════════════════
# 0. Generate dataset
# ════════════════════════════════════════════════════════════════════════════

print("\n" + "═"*60)
print("  STEP 0 — Generating Synthetic Dataset")
print("═"*60)

X_audio, X_lyrics, X_hybrid, y_genre, y_lang, meta = generate_dataset(
    n_per_class=N_PER_CLASS)

X_audio_n,  mu_a, std_a = normalise(X_audio)
X_lyrics_n, mu_l, std_l = normalise(X_lyrics)
X_hybrid_n, mu_h, std_h = normalise(X_hybrid)

# MFCC sequences  (for ConvVAE flat input)
X_seq = generate_mfcc_sequences(X_audio, time_steps=32)
X_seq_flat = X_seq.reshape(X_seq.shape[0], -1).astype(np.float32)   # (N, 32*40)
X_seq_n, mu_s, std_s = normalise(X_seq_flat)

print(f"\nDataset ready:")
print(f"  Audio  : {X_audio_n.shape}  Lyrics: {X_lyrics_n.shape}")
print(f"  Hybrid : {X_hybrid_n.shape}")
print(f"  Seq    : {X_seq_n.shape}   (flattened for ConvVAE)")
print(f"  Genres : {np.bincount(y_genre)}")
print(f"  Languages: {np.bincount(y_lang)}")


# ════════════════════════════════════════════════════════════════════════════
# ① EASY TASK
# ════════════════════════════════════════════════════════════════════════════

print("\n" + "═"*60)
print("  EASY TASK: Basic VAE + KMeans + t-SNE/PCA Visualisation")
print("═"*60)

# ── Train basic VAE ──────────────────────────────────────────────────────
vae_easy = VAE(input_dim=X_audio_n.shape[1], latent_dim=LATENT_DIM,
               hidden=[256, 128], beta=1.0, lr=1e-3)
print("\n[Easy] Training Basic VAE on audio MFCC features …")
vae_easy.fit(X_audio_n, epochs=EPOCHS_BASE, batch_size=64, verbose=True)

plot_loss_curves(vae_easy.history, title="Basic VAE Training Loss",
                 save_path=f"{VIS_DIR}/easy_loss_curves.png")

# ── Extract latent codes ─────────────────────────────────────────────────
Z_easy = vae_easy.get_latent(X_audio_n)
print(f"\n[Easy] Latent space shape: {Z_easy.shape}")

# ── KMeans clustering ────────────────────────────────────────────────────
labels_km_easy, _ = run_kmeans(Z_easy, N_CLUSTERS)

# ── Baselines ────────────────────────────────────────────────────────────
print("\n[Easy] Running PCA + KMeans baseline …")
labels_pca, Z_pca, _ = baseline_pca_kmeans(X_audio_n, n_components=LATENT_DIM,
                                             n_clusters=N_CLUSTERS)

# ── Evaluate ─────────────────────────────────────────────────────────────
m_vae_km   = evaluate_all(Z_easy, labels_km_easy, y_genre)
m_pca_km   = evaluate_all(Z_pca,  labels_pca,     y_genre)

print_metrics("Easy — VAE + KMeans",   m_vae_km)
print_metrics("Easy — PCA + KMeans",   m_pca_km)

all_results["VAE+KMeans (Easy)"]  = m_vae_km
all_results["PCA+KMeans (Easy)"]  = m_pca_km

# ── Visualise ────────────────────────────────────────────────────────────
print("\n[Easy] Generating visualisations …")

plot_tsne(Z_easy, y_genre, label_names=GENRES, color_map=None,
          title="t-SNE: VAE Latent Space (coloured by Genre)",
          save_path=f"{VIS_DIR}/easy_tsne_genre.png")

plot_tsne(Z_easy, y_lang,  label_names=LANGUAGES, color_map=None,
          title="t-SNE: VAE Latent Space (coloured by Language)",
          save_path=f"{VIS_DIR}/easy_tsne_language.png")

plot_tsne(Z_easy, labels_km_easy, label_names=None,
          title="t-SNE: VAE Latent Space (coloured by KMeans cluster)",
          save_path=f"{VIS_DIR}/easy_tsne_clusters.png")

plot_latent_pca(Z_easy, y_genre, label_names=GENRES,
                title="PCA: VAE Latent Space (Genre)",
                save_path=f"{VIS_DIR}/easy_pca_genre.png")

plot_cluster_distribution(labels_km_easy, y_genre, GENRES,
                           title="Genre Distribution per KMeans Cluster (Easy VAE)",
                           save_path=f"{VIS_DIR}/easy_cluster_dist_genre.png")

plot_metric_comparison({"VAE+KMeans": m_vae_km, "PCA+KMeans": m_pca_km},
                        save_path=f"{VIS_DIR}/easy_metric_comparison.png")

# ── Reconstruction ───────────────────────────────────────────────────────
X_recon_easy = vae_easy.reconstruct(X_audio_n[:5])
plot_reconstruction(X_audio_n[:5], X_recon_easy,
                    title="VAE Reconstruction (Easy)",
                    save_path=f"{VIS_DIR}/easy_reconstruction.png")

print("\n✅  Easy Task complete.")


# ════════════════════════════════════════════════════════════════════════════
# ② MEDIUM TASK
# ════════════════════════════════════════════════════════════════════════════

print("\n" + "═"*60)
print("  MEDIUM TASK: ConvVAE + Hybrid Features + Multi-Algorithm Clustering")
print("═"*60)

# ── Train ConvVAE on flattened MFCC sequence ─────────────────────────────
print("\n[Medium] Training ConvVAE on MFCC sequence …")
vae_conv = ConvVAE(seq_input_dim=X_seq_n.shape[1], latent_dim=20,
                   beta=1.0, lr=1e-3)
vae_conv.fit(X_seq_n, epochs=EPOCHS_CONV, batch_size=64, verbose=True)
Z_conv = vae_conv.get_latent(X_seq_n)

# ── Train VAE on hybrid (audio + lyrics) ─────────────────────────────────
print("\n[Medium] Training VAE on hybrid (audio + lyrics) features …")
vae_hybrid = VAE(input_dim=X_hybrid_n.shape[1], latent_dim=LATENT_DIM,
                 hidden=[512, 256], beta=1.0, lr=1e-3)
vae_hybrid.fit(X_hybrid_n, epochs=EPOCHS_BASE, batch_size=64, verbose=True)
Z_hybrid = vae_hybrid.get_latent(X_hybrid_n)

plot_loss_curves(vae_conv.history,   title="ConvVAE Loss",
                 save_path=f"{VIS_DIR}/medium_convvae_loss.png")
plot_loss_curves(vae_hybrid.history, title="Hybrid VAE Loss",
                 save_path=f"{VIS_DIR}/medium_hybridvae_loss.png")

# ── Clustering: KMeans / Agglomerative / DBSCAN ───────────────────────────
print("\n[Medium] Running clustering algorithms …")

labels_conv_km, _ = run_kmeans(Z_hybrid, N_CLUSTERS)
labels_agg,     _ = run_agglomerative(Z_hybrid, N_CLUSTERS, linkage="ward")

eps_auto = tune_dbscan_eps(Z_hybrid, k=5, percentile=85)
print(f"  DBSCAN auto-eps = {eps_auto:.3f}")
labels_db, _  = run_dbscan(Z_hybrid, eps=eps_auto, min_samples=5)
n_db_clusters = len(set(labels_db) - {-1})
print(f"  DBSCAN found {n_db_clusters} clusters  "
      f"({(labels_db==-1).sum()} noise points)")

# ── Baseline: AE + KMeans ─────────────────────────────────────────────────
print("\n[Medium] Running AE + KMeans baseline …")
labels_ae, Z_ae = baseline_ae_kmeans(X_hybrid_n, latent_dim=LATENT_DIM,
                                      n_clusters=N_CLUSTERS, epochs=80)

# ── Evaluate ─────────────────────────────────────────────────────────────
m_conv_km  = evaluate_all(Z_hybrid, labels_conv_km, y_genre)
m_agg      = evaluate_all(Z_hybrid, labels_agg,     y_genre)
m_db       = evaluate_all(Z_hybrid, labels_db,      y_genre)
m_ae       = evaluate_all(Z_ae,     labels_ae,      y_genre)

print_metrics("Medium — HybridVAE + KMeans",          m_conv_km)
print_metrics("Medium — HybridVAE + Agglomerative",   m_agg)
print_metrics("Medium — HybridVAE + DBSCAN",          m_db)
print_metrics("Medium — AE + KMeans",                 m_ae)

all_results["HybridVAE+KMeans (Med)"]  = m_conv_km
all_results["HybridVAE+Agglo (Med)"]   = m_agg
all_results["HybridVAE+DBSCAN (Med)"]  = m_db
all_results["AE+KMeans (Med)"]         = m_ae

# ── Visualise ────────────────────────────────────────────────────────────
print("\n[Medium] Generating visualisations …")

plot_tsne(Z_hybrid, y_genre, label_names=GENRES,
          title="t-SNE: HybridVAE Latent (Genre)",
          save_path=f"{VIS_DIR}/medium_tsne_genre.png")

plot_tsne(Z_hybrid, labels_conv_km,
          title="t-SNE: HybridVAE KMeans Clusters",
          save_path=f"{VIS_DIR}/medium_tsne_kmeans.png")

plot_tsne(Z_hybrid, labels_agg,
          title="t-SNE: HybridVAE Agglomerative Clusters",
          save_path=f"{VIS_DIR}/medium_tsne_agglo.png")

plot_cluster_distribution(labels_conv_km, y_genre, GENRES,
                           title="Genre per Cluster — HybridVAE + KMeans",
                           save_path=f"{VIS_DIR}/medium_cluster_genre.png")

plot_cluster_distribution(labels_conv_km, y_lang, LANGUAGES,
                           title="Language per Cluster — HybridVAE + KMeans",
                           save_path=f"{VIS_DIR}/medium_cluster_language.png")

plot_metric_comparison({
    "HybridVAE+KM": m_conv_km,
    "HybridVAE+Ag": m_agg,
    "AE+KMeans":    m_ae,
    "PCA+KMeans":   m_pca_km,
}, save_path=f"{VIS_DIR}/medium_metric_comparison.png")

print("\n✅  Medium Task complete.")


# ════════════════════════════════════════════════════════════════════════════
# ③ HARD TASK
# ════════════════════════════════════════════════════════════════════════════

print("\n" + "═"*60)
print("  HARD TASK: Beta-VAE + CVAE + Multi-modal + Full Evaluation")
print("═"*60)

# ── Beta-VAE ──────────────────────────────────────────────────────────────
print("\n[Hard] Training β-VAE (β=6) on hybrid features …")
vae_beta = BetaVAE(input_dim=X_hybrid_n.shape[1], latent_dim=LATENT_DIM,
                   hidden=[512, 256], beta=6.0, lr=8e-4)
vae_beta.fit(X_hybrid_n, epochs=EPOCHS_BETA, batch_size=64, verbose=True)
Z_beta = vae_beta.get_latent(X_hybrid_n)

plot_loss_curves(vae_beta.history, title="β-VAE Training Loss (β=6)",
                 save_path=f"{VIS_DIR}/hard_betavae_loss.png")

labels_beta_km, _  = run_kmeans(Z_beta, N_CLUSTERS)
labels_beta_agg, _ = run_agglomerative(Z_beta, N_CLUSTERS)

# ── CVAE ──────────────────────────────────────────────────────────────────
print("\n[Hard] Training CVAE (conditioned on genre) on hybrid features …")
cvae = CVAE(input_dim=X_hybrid_n.shape[1], n_classes=len(GENRES),
            latent_dim=LATENT_DIM, hidden=[512, 256], beta=1.0, lr=1e-3)
cvae.fit_conditional(X_hybrid_n, y_genre,
                     epochs=EPOCHS_BETA, batch_size=64, verbose=True)
Z_cvae = cvae.get_latent_conditional(X_hybrid_n, y_genre)

plot_loss_curves(cvae.history, title="CVAE Training Loss",
                 save_path=f"{VIS_DIR}/hard_cvae_loss.png")

labels_cvae_km, _ = run_kmeans(Z_cvae, N_CLUSTERS)

# ── Evaluate all Hard methods ─────────────────────────────────────────────
m_beta_km  = evaluate_all(Z_beta,  labels_beta_km,  y_genre)
m_beta_agg = evaluate_all(Z_beta,  labels_beta_agg, y_genre)
m_cvae_km  = evaluate_all(Z_cvae,  labels_cvae_km,  y_genre)

print_metrics("Hard — β-VAE + KMeans",          m_beta_km)
print_metrics("Hard — β-VAE + Agglomerative",   m_beta_agg)
print_metrics("Hard — CVAE + KMeans",           m_cvae_km)

all_results["BetaVAE+KMeans (Hard)"]   = m_beta_km
all_results["BetaVAE+Agglo (Hard)"]    = m_beta_agg
all_results["CVAE+KMeans (Hard)"]      = m_cvae_km

# ── Visualise ────────────────────────────────────────────────────────────
print("\n[Hard] Generating Hard-task visualisations …")

plot_tsne(Z_beta, y_genre, label_names=GENRES,
          title="t-SNE: β-VAE Latent Space (Genre)",
          save_path=f"{VIS_DIR}/hard_tsne_betavae_genre.png")

plot_tsne(Z_beta, labels_beta_km,
          title="t-SNE: β-VAE KMeans Clusters",
          save_path=f"{VIS_DIR}/hard_tsne_betavae_clusters.png")

plot_tsne(Z_cvae, y_genre, label_names=GENRES,
          title="t-SNE: CVAE Latent Space (Genre)",
          save_path=f"{VIS_DIR}/hard_tsne_cvae_genre.png")

plot_tsne(Z_cvae, labels_cvae_km,
          title="t-SNE: CVAE KMeans Clusters",
          save_path=f"{VIS_DIR}/hard_tsne_cvae_clusters.png")

# Latent traversal (Beta-VAE disentanglement)
for dim_idx in [0, 1, 2]:
    plot_latent_traversal(vae_beta, latent_dim_idx=dim_idx,
                          title=f"β-VAE Latent Traversal",
                          save_path=f"{VIS_DIR}/hard_traversal_dim{dim_idx}.png")

plot_cluster_distribution(labels_beta_km, y_genre, GENRES,
                           title="Genre per Cluster — β-VAE + KMeans",
                           save_path=f"{VIS_DIR}/hard_cluster_genre_beta.png")

plot_cluster_distribution(labels_cvae_km, y_genre, GENRES,
                           title="Genre per Cluster — CVAE + KMeans",
                           save_path=f"{VIS_DIR}/hard_cluster_genre_cvae.png")

# Reconstruction from β-VAE
X_recon_beta = vae_beta.reconstruct(X_hybrid_n[:5])
plot_reconstruction(X_hybrid_n[:5], X_recon_beta,
                    title="β-VAE Reconstruction (first 40 dims shown)",
                    save_path=f"{VIS_DIR}/hard_reconstruction_betavae.png")

X_recon_cvae = cvae.reconstruct(X_hybrid_n[:5])
plot_reconstruction(X_hybrid_n[:5], X_recon_cvae[:, :X_hybrid_n.shape[1]],
                    title="CVAE Reconstruction",
                    save_path=f"{VIS_DIR}/hard_reconstruction_cvae.png")

print("\n✅  Hard Task complete.")


# ════════════════════════════════════════════════════════════════════════════
# ④ MASTER COMPARISON
# ════════════════════════════════════════════════════════════════════════════

print("\n" + "═"*60)
print("  MASTER COMPARISON — All Methods")
print("═"*60)

# Collect a clean comparison subset
comparison = {
    "PCA+KMeans":         m_pca_km,
    "AE+KMeans":          m_ae,
    "VAE+KMeans":         m_vae_km,
    "HybridVAE+KMeans":   m_conv_km,
    "BetaVAE+KMeans":     m_beta_km,
    "CVAE+KMeans":        m_cvae_km,
}

plot_metrics_heatmap(comparison,
                     save_path=f"{VIS_DIR}/master_metrics_heatmap.png")
plot_metric_comparison(comparison,
                        save_path=f"{VIS_DIR}/master_metric_comparison.png")

# ── Save CSV ──────────────────────────────────────────────────────────────
rows = []
for method, metrics in all_results.items():
    row = {"Method": method}
    row.update(metrics)
    rows.append(row)

df = pd.DataFrame(rows)
csv_path = os.path.join(RESULTS_DIR, "clustering_metrics.csv")
df.to_csv(csv_path, index=False)
print(f"\n[main] Metrics saved → {csv_path}")
print(df.to_string(index=False))

print("\n" + "═"*60)
print("  ALL TASKS COMPLETE  🎵")
print("═"*60)
print(f"\nResults : {RESULTS_DIR}/clustering_metrics.csv")
print(f"Figures : {VIS_DIR}/")
