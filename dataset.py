"""
dataset.py
----------
Generates a synthetic hybrid-language music dataset that mimics real-world
MFCC audio features + sentence-embedding lyrics features for English and
Bangla songs across 5 genres.

Each genre cluster is modelled as a multivariate Gaussian with genre-specific
mean and covariance so that a well-trained VAE can learn meaningful structure.
"""

import numpy as np
import pandas as pd
import os

# ────────────────────────────────────────────────────────────────────────────
# Constants
# ────────────────────────────────────────────────────────────────────────────
GENRES       = ["Pop", "Rock", "Classical", "Folk", "Jazz"]
LANGUAGES    = ["English", "Bangla"]
MFCC_DIM     = 40          # number of MFCC coefficients
LYRICS_DIM   = 50          # dimensionality of lyrics embedding
AUDIO_DIM    = MFCC_DIM    # alias used in hybrid mode
RANDOM_SEED  = 42

# ────────────────────────────────────────────────────────────────────────────
# Genre prototypes  (mean MFCC vectors — hand-crafted to create separation)
# ────────────────────────────────────────────────────────────────────────────
GENRE_AUDIO_CENTERS = {
    "Pop":       np.linspace( 0.5,  1.5, MFCC_DIM),
    "Rock":      np.linspace(-1.5, -0.5, MFCC_DIM),
    "Classical": np.linspace( 1.0,  3.0, MFCC_DIM),
    "Folk":      np.linspace(-0.5,  0.5, MFCC_DIM),
    "Jazz":      np.linspace( 2.0,  4.0, MFCC_DIM),
}

GENRE_LYRICS_CENTERS = {
    "Pop":       np.linspace( 0.2,  0.8, LYRICS_DIM),
    "Rock":      np.linspace(-0.8, -0.2, LYRICS_DIM),
    "Classical": np.linspace( 0.6,  1.2, LYRICS_DIM),
    "Folk":      np.linspace(-0.3,  0.3, LYRICS_DIM),
    "Jazz":      np.linspace( 1.0,  1.8, LYRICS_DIM),
}

# Language shifts (English vs Bangla have a small offset in lyrics space)
LANGUAGE_SHIFT = {"English": 0.0, "Bangla": 0.4}


# ────────────────────────────────────────────────────────────────────────────
# Core generator
# ────────────────────────────────────────────────────────────────────────────
def generate_dataset(n_per_class: int = 100, noise: float = 0.4,
                     seed: int = RANDOM_SEED):
    """
    Returns
    -------
    X_audio  : np.ndarray  shape (N, MFCC_DIM)
    X_lyrics : np.ndarray  shape (N, LYRICS_DIM)
    X_hybrid : np.ndarray  shape (N, MFCC_DIM + LYRICS_DIM)
    y_genre  : np.ndarray  shape (N,)   int  0-4
    y_lang   : np.ndarray  shape (N,)   int  0-1
    meta     : pd.DataFrame with string labels
    """
    rng = np.random.default_rng(seed)

    audio_parts, lyrics_parts = [], []
    genre_labels, lang_labels = [], []

    for gi, genre in enumerate(GENRES):
        for li, lang in enumerate(LANGUAGES):
            mu_audio  = GENRE_AUDIO_CENTERS[genre]
            mu_lyrics = GENRE_LYRICS_CENTERS[genre] + LANGUAGE_SHIFT[lang]

            # Correlated MFCC (simulate instrument timbre correlations)
            cov_diag  = rng.uniform(0.5, 1.5, MFCC_DIM)
            A         = rng.normal(0, 0.1, (MFCC_DIM, MFCC_DIM))
            cov_audio = noise * (np.diag(cov_diag) + A @ A.T / MFCC_DIM)

            audio_chunk  = rng.multivariate_normal(mu_audio,  cov_audio,  n_per_class)
            lyrics_chunk = rng.normal(mu_lyrics, noise * 0.6, (n_per_class, LYRICS_DIM))

            audio_parts.append(audio_chunk)
            lyrics_parts.append(lyrics_chunk)
            genre_labels.extend([gi] * n_per_class)
            lang_labels.extend([li]  * n_per_class)

    X_audio  = np.vstack(audio_parts).astype(np.float32)
    X_lyrics = np.vstack(lyrics_parts).astype(np.float32)
    X_hybrid = np.hstack([X_audio, X_lyrics]).astype(np.float32)

    y_genre  = np.array(genre_labels, dtype=np.int32)
    y_lang   = np.array(lang_labels,  dtype=np.int32)

    meta = pd.DataFrame({
        "genre":    [GENRES[g]   for g in y_genre],
        "language": [LANGUAGES[l] for l in y_lang],
    })

    return X_audio, X_lyrics, X_hybrid, y_genre, y_lang, meta


# ────────────────────────────────────────────────────────────────────────────
# Normalisation helpers
# ────────────────────────────────────────────────────────────────────────────
def normalise(X: np.ndarray):
    """Zero-mean, unit-variance per feature.  Returns (X_norm, mean, std)."""
    mu  = X.mean(axis=0)
    std = X.std(axis=0) + 1e-8
    return (X - mu) / std, mu, std


def apply_norm(X: np.ndarray, mu: np.ndarray, std: np.ndarray):
    return (X - mu) / std


# ────────────────────────────────────────────────────────────────────────────
# Simulated spectrogram MFCC matrix  (for Conv-VAE)
# Shape: (N, time_steps, n_mfcc)
# ────────────────────────────────────────────────────────────────────────────
def generate_mfcc_sequences(X_audio: np.ndarray, time_steps: int = 32,
                             seed: int = RANDOM_SEED):
    """
    Expand each MFCC feature vector into a (time_steps x MFCC_DIM) sequence
    by adding temporal drift noise — mimics real MFCC frame sequences.
    """
    rng = np.random.default_rng(seed)
    N   = X_audio.shape[0]
    sequences = np.zeros((N, time_steps, MFCC_DIM), dtype=np.float32)
    for t in range(time_steps):
        drift = rng.normal(0, 0.05, (N, MFCC_DIM)).astype(np.float32)
        sequences[:, t, :] = X_audio + drift
    return sequences


# ────────────────────────────────────────────────────────────────────────────
# Save / load helpers
# ────────────────────────────────────────────────────────────────────────────
def save_dataset(out_dir: str, **arrays):
    os.makedirs(out_dir, exist_ok=True)
    for name, arr in arrays.items():
        if isinstance(arr, np.ndarray):
            np.save(os.path.join(out_dir, f"{name}.npy"), arr)
        elif isinstance(arr, pd.DataFrame):
            arr.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    print(f"[dataset] Saved to {out_dir}")


# ────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    X_audio, X_lyrics, X_hybrid, y_genre, y_lang, meta = generate_dataset(n_per_class=100)
    print(f"Audio shape  : {X_audio.shape}")
    print(f"Lyrics shape : {X_lyrics.shape}")
    print(f"Hybrid shape : {X_hybrid.shape}")
    print(f"Genre dist   : {np.bincount(y_genre)}")
    print(f"Language dist: {np.bincount(y_lang)}")
    print(meta.head())
