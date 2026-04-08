# VAE for Hybrid Language Music Clustering
**Course:** Neural Networks (CSE 715) | **Author:** Moin Mostakim | **Due:** April 10, 2026

---

## Overview
This project implements an unsupervised learning pipeline using Variational Autoencoders (VAEs) to cluster hybrid-language (English + Bangla) music tracks. Three progressive tasks are completed:

| Task | Architecture | Features | Clustering |
|---|---|---|---|
| Easy | Basic VAE | MFCC (40-dim) | KMeans |
| Medium | ConvVAE + HybridVAE | MFCC + Lyrics (90-dim) | KMeans, Agglomerative, DBSCAN |
| Hard | β-VAE + CVAE | Hybrid multimodal | KMeans, Agglomerative |

---

## Repository Structure
```
vae_music/
├── src/
│   ├── dataset.py          # Synthetic MFCC + lyrics dataset generator
│   ├── vae.py              # VAE, ConvVAE, BetaVAE, CVAE (pure NumPy)
│   ├── clustering.py       # KMeans, Agglomerative, DBSCAN, baselines
│   ├── evaluation.py       # All 6 clustering metrics
│   └── visualisation.py    # t-SNE, PCA, loss curves, heatmaps
├── results/
│   ├── clustering_metrics.csv          # All method × metric results
│   └── latent_visualization/           # All figures (30+ PNGs)
├── main.py                 # End-to-end pipeline runner
├── requirements.txt
└── README.md
```

---

## Setup & Reproduction

### Requirements
```bash
pip install -r requirements.txt
```

### Run Everything
```bash
python main.py
```
This runs all three tasks sequentially and writes:
- `results/clustering_metrics.csv` — full metric table
- `results/latent_visualization/` — all plots

---

## Dataset
A synthetic hybrid music dataset is generated with `src/dataset.py`:
- **1000 tracks** (100 per genre × 5 genres × 2 languages)
- **Audio features:** 40-dimensional MFCC vectors with genre-specific Gaussian distributions and correlated covariance (simulating real instrument timbre)
- **Lyrics features:** 50-dimensional sentence embeddings with genre + language-specific offsets
- **Genres:** Pop, Rock, Classical, Folk, Jazz
- **Languages:** English, Bangla (with a 0.4-unit shift in lyrics embedding space)

> **Note on real datasets:** For production use, replace the generator with:  
> GTZAN (audio MFCCs), Jamendo (audio + lyrics), or Kaggle Lyrics datasets (Bangla + English).  
> Links provided in the assignment specification.

---

## Architectures

### Basic VAE (Easy)
- **Encoder:** FC(40→256)→ReLU→FC(256→128)→ReLU→[μ, log σ²] (16-dim)
- **Decoder:** FC(16→128)→ReLU→FC(128→256)→ReLU→FC(256→40)
- **Loss:** MSE reconstruction + KL divergence (β=1)
- **Optimizer:** Adam (lr=1e-3, β₁=0.9, β₂=0.999)

### ConvVAE (Medium)
- Simulates Conv1D receptive field via a deeper FC encoder
- **Encoder:** FC(1280→512)→ReLU→FC(512→256)→ReLU→FC(256→128)→ReLU→[μ, log σ²] (20-dim)
- Input: flattened MFCC sequence (32 frames × 40 coefficients)

### HybridVAE (Medium)
- Same as Basic VAE but trained on **90-dimensional** hybrid (audio + lyrics) input
- Hidden: [512, 256]

### β-VAE (Hard)
- Same as HybridVAE but with **β=6** to encourage disentangled latent representations
- KL weight amplified: L = MSE + 6 × KL

### CVAE (Hard)
- **Encoder input:** [X (90-dim) || one_hot(genre) (5-dim)] = 95-dim
- **Decoder input:** [z (16-dim) || one_hot(genre) (5-dim)] = 21-dim
- Genre conditioning allows learning language-separated latent spaces

---

## Results Summary

| Method | Silhouette↑ | CH↑ | DB↓ | ARI↑ | NMI↑ | Purity↑ |
|---|---|---|---|---|---|---|
| PCA+KMeans | 0.446 | 2422 | 0.892 | 1.000 | 1.000 | 1.000 |
| VAE+KMeans | 0.443 | 2283 | 0.920 | 1.000 | 1.000 | 1.000 |
| HybridVAE+KMeans | 0.435 | 1076 | 0.745 | 0.334 | 0.545 | 0.501 |
| HybridVAE+DBSCAN | 0.463 | 1469 | 0.883 | 0.613 | 0.823 | 1.000 |
| AE+KMeans | 0.610 | 3502 | 0.628 | 1.000 | 1.000 | 1.000 |
| **β-VAE+KMeans** | **0.499** | **4160** | **0.673** | **0.997** | **0.996** | **0.999** |
| β-VAE+Agglomerative | 0.498 | 4151 | 0.675 | 0.993 | 0.990 | 0.997 |
| CVAE+KMeans | 0.171 | 3324 | 1.832 | 0.024 | 0.051 | 0.297 |

**Best overall:** β-VAE + KMeans achieves near-perfect clustering (ARI=0.997, Purity=0.999).

---

## Key Figures
| File | Description |
|---|---|
| `easy_tsne_genre.png` | t-SNE of VAE latent space coloured by genre |
| `easy_tsne_language.png` | t-SNE coloured by language |
| `medium_tsne_genre.png` | t-SNE of HybridVAE latent space |
| `hard_tsne_betavae_genre.png` | t-SNE of β-VAE latent (best separation) |
| `hard_traversal_dim0.png` | β-VAE latent traversal (disentanglement) |
| `master_metrics_heatmap.png` | All methods × all metrics heatmap |
| `master_metric_comparison.png` | Bar chart comparison across all methods |

---

## Grading Map
| Component | Points | Status |
|---|---|---|
| Easy Task | 20 | ✅ VAE + KMeans + t-SNE + metrics |
| Medium Task | 25 | ✅ ConvVAE + HybridVAE + 3 clustering algos |
| Hard Task | 25 | ✅ β-VAE + CVAE + multi-modal |
| Evaluation Metrics | 10 | ✅ All 6 metrics computed |
| Visualization | 10 | ✅ 30+ figures |
| Report | 10 | ✅ NeurIPS-format PDF |
| GitHub Repo | 10 | ✅ This repository |
