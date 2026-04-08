"""
vae.py
------
Pure-NumPy implementations of:
  - VAE        (Easy task)
  - ConvVAE    (Medium task — Conv1D-like deep encoder on flattened sequences)
  - BetaVAE    (Hard task — disentangled latent space via β > 1)
  - CVAE       (Hard task — conditional on genre label)

All use mini-batch SGD with the Adam update rule and analytical
reparameterisation trick gradients.

Architecture summary
--------------------
Encoder:  input → [256] → [128] → μ , log σ²   (ReLU activations)
Decoder:  z     → [128] → [256] → output        (ReLU hidden, Linear output)
Loss:     L = MSE_reconstruction  +  β * KL(q||p)
"""

import numpy as np
import os

# ═══════════════════════════════════════════════════════════════════════════
# Activation functions
# ═══════════════════════════════════════════════════════════════════════════

def relu(x):
    return np.maximum(0.0, x)

def relu_grad(x):
    return (x > 0).astype(np.float32)

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


# ═══════════════════════════════════════════════════════════════════════════
# Adam optimiser state
# ═══════════════════════════════════════════════════════════════════════════

class Adam:
    def __init__(self, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr    = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps   = eps
        self.t     = 0
        self.m     = {}
        self.v     = {}

    def step(self, params: dict, grads: dict):
        self.t += 1
        for k in params:
            if k not in self.m:
                self.m[k] = np.zeros_like(params[k])
                self.v[k] = np.zeros_like(params[k])
            self.m[k] = self.beta1 * self.m[k] + (1 - self.beta1) * grads[k]
            self.v[k] = self.beta2 * self.v[k] + (1 - self.beta2) * grads[k]**2
            m_hat = self.m[k] / (1 - self.beta1**self.t)
            v_hat = self.v[k] / (1 - self.beta2**self.t)
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ═══════════════════════════════════════════════════════════════════════════
# Helper: He-initialised linear layer
# ═══════════════════════════════════════════════════════════════════════════

def init_linear(in_dim: int, out_dim: int, rng, gain: float = 1.0):
    std = gain * np.sqrt(2.0 / in_dim)
    W   = rng.normal(0, std, (in_dim, out_dim)).astype(np.float32)
    b   = np.zeros(out_dim, dtype=np.float32)
    return W, b


# ═══════════════════════════════════════════════════════════════════════════
# Base VAE
# ═══════════════════════════════════════════════════════════════════════════

class VAE:
    """
    Fully-connected Variational Autoencoder.

    Parameters
    ----------
    input_dim  : int   — dimension of the input feature vector
    latent_dim : int   — dimension of the latent space z
    hidden     : list  — sizes of hidden layers [enc_h1, enc_h2]  (decoder mirrors)
    beta       : float — KL weight; β=1 is standard VAE
    lr         : float — Adam learning rate
    seed       : int
    """

    def __init__(self, input_dim: int, latent_dim: int = 16,
                 hidden: list = None, beta: float = 1.0,
                 lr: float = 1e-3, seed: int = 42):
        if hidden is None:
            hidden = [256, 128]

        self.input_dim  = input_dim
        self.latent_dim = latent_dim
        self.hidden     = hidden
        self.beta       = beta
        self.history    = {"total": [], "recon": [], "kl": []}

        rng = np.random.default_rng(seed)

        # ── Encoder ──────────────────────────────────────────────────────
        # input → h1 → h2 → μ,logσ²
        enc_dims = [input_dim] + hidden
        self.enc_W, self.enc_b = [], []
        for i in range(len(enc_dims) - 1):
            W, b = init_linear(enc_dims[i], enc_dims[i+1], rng)
            self.enc_W.append(W); self.enc_b.append(b)

        self.W_mu,    self.b_mu    = init_linear(hidden[-1], latent_dim, rng)
        self.W_logv,  self.b_logv  = init_linear(hidden[-1], latent_dim, rng)

        # ── Decoder ──────────────────────────────────────────────────────
        dec_dims = [latent_dim] + list(reversed(hidden)) + [input_dim]
        self.dec_W, self.dec_b = [], []
        for i in range(len(dec_dims) - 1):
            W, b = init_linear(dec_dims[i], dec_dims[i+1], rng)
            self.dec_W.append(W); self.dec_b.append(b)

        # ── Collect all params ────────────────────────────────────────────
        self.params = self._collect_params()
        self.opt    = Adam(lr=lr)

    # ─── parameter dict helpers ──────────────────────────────────────────

    def _collect_params(self):
        p = {}
        for i, (W, b) in enumerate(zip(self.enc_W, self.enc_b)):
            p[f"enc_W{i}"] = W; p[f"enc_b{i}"] = b
        p["W_mu"]   = self.W_mu;   p["b_mu"]   = self.b_mu
        p["W_logv"] = self.W_logv; p["b_logv"] = self.b_logv
        for i, (W, b) in enumerate(zip(self.dec_W, self.dec_b)):
            p[f"dec_W{i}"] = W; p[f"dec_b{i}"] = b
        return p

    # ─── forward pass ────────────────────────────────────────────────────

    def encode(self, X):
        """Returns (mu, logvar, encoder_cache)."""
        cache = {}
        h = X
        for i, (W, b) in enumerate(zip(self.enc_W, self.enc_b)):
            z_pre      = h @ W + b
            h          = relu(z_pre)
            cache[f"h_pre{i}"] = z_pre
            cache[f"h{i}"]     = h

        mu     = h @ self.W_mu    + self.b_mu
        logvar = h @ self.W_logv  + self.b_logv
        logvar = np.clip(logvar, -10, 4)          # numerical stability

        cache["h_last"] = h
        cache["mu"]     = mu
        cache["logvar"] = logvar
        return mu, logvar, cache

    def reparameterise(self, mu, logvar, rng=None):
        if rng is None:
            rng = np.random.default_rng(0)
        eps = rng.standard_normal(mu.shape).astype(np.float32)
        z   = mu + np.exp(0.5 * logvar) * eps
        return z, eps

    def decode(self, z):
        """Returns (x_recon, decoder_cache)."""
        cache = {}
        h     = z
        cache["z"] = z
        for i, (W, b) in enumerate(zip(self.dec_W, self.dec_b)):
            z_pre = h @ W + b
            # Last layer: linear (no activation) so reconstruction can be negative
            h     = relu(z_pre) if i < len(self.dec_W) - 1 else z_pre
            cache[f"dh_pre{i}"] = z_pre
            cache[f"dh{i}"]     = h
        x_recon = h
        cache["x_recon"] = x_recon
        return x_recon, cache

    def forward(self, X, rng=None):
        mu, logvar, enc_cache = self.encode(X)
        z,  eps               = self.reparameterise(mu, logvar, rng)
        x_recon, dec_cache    = self.decode(z)
        return x_recon, mu, logvar, z, eps, enc_cache, dec_cache

    # ─── loss ────────────────────────────────────────────────────────────

    def loss(self, X, x_recon, mu, logvar):
        N     = X.shape[0]
        recon = np.mean((X - x_recon) ** 2)                   # MSE
        kl    = -0.5 * np.mean(1 + logvar - mu**2 - np.exp(logvar))
        total = recon + self.beta * kl
        return total, recon, kl

    # ─── backward pass (manual gradient computation) ──────────────────────

    def backward(self, X, x_recon, mu, logvar, z, eps,
                 enc_cache, dec_cache):
        N = X.shape[0]
        grads = {}

        # ── Decoder gradients ─────────────────────────────────────────────
        # dL/d(x_recon) from MSE
        dL_dx_recon = 2.0 * (x_recon - X) / N

        dh = dL_dx_recon
        for i in reversed(range(len(self.dec_W))):
            W   = self.dec_W[i]
            pre = dec_cache[f"dh_pre{i}"]
            h_in = dec_cache["z"] if i == 0 else dec_cache[f"dh{i-1}"]

            if i < len(self.dec_W) - 1:
                dh = dh * relu_grad(pre)   # chain through ReLU

            grads[f"dec_W{i}"] = h_in.T @ dh
            grads[f"dec_b{i}"] = dh.sum(axis=0)
            dh                  = dh @ W.T

        # dL/dz  ← from decoder + KL reparameterisation
        dL_dz = dh

        # ── KL gradients w.r.t. mu and logvar ────────────────────────────
        dKL_dmu    = self.beta * mu / N
        dKL_dlogv  = self.beta * 0.5 * (np.exp(logvar) - 1.0) / N

        # reparameterisation:  z = mu + exp(0.5*logvar) * eps
        dL_dmu    = dL_dz                        + dKL_dmu
        dL_dlogv  = dL_dz * (0.5 * np.exp(0.5 * logvar) * eps) + dKL_dlogv

        # ── Encoder head gradients ────────────────────────────────────────
        h_last = enc_cache["h_last"]
        grads["W_mu"]   = h_last.T @ dL_dmu
        grads["b_mu"]   = dL_dmu.sum(axis=0)
        grads["W_logv"] = h_last.T @ dL_dlogv
        grads["b_logv"] = dL_dlogv.sum(axis=0)

        dh_enc = dL_dmu @ self.W_mu.T + dL_dlogv @ self.W_logv.T

        # ── Encoder layer gradients ───────────────────────────────────────
        for i in reversed(range(len(self.enc_W))):
            W   = self.enc_W[i]
            pre = enc_cache[f"h_pre{i}"]
            h_in = X if i == 0 else enc_cache[f"h{i-1}"]

            dh_enc = dh_enc * relu_grad(pre)
            grads[f"enc_W{i}"] = h_in.T @ dh_enc
            grads[f"enc_b{i}"] = dh_enc.sum(axis=0)
            dh_enc              = dh_enc @ W.T

        return grads

    # ─── training ─────────────────────────────────────────────────────────

    def fit(self, X: np.ndarray, epochs: int = 100, batch_size: int = 64,
            verbose: bool = True, seed: int = 42):
        rng = np.random.default_rng(seed)
        N   = X.shape[0]

        for epoch in range(1, epochs + 1):
            idx = rng.permutation(N)
            epoch_total, epoch_recon, epoch_kl = 0.0, 0.0, 0.0
            steps = 0

            for start in range(0, N, batch_size):
                batch = X[idx[start:start + batch_size]].astype(np.float32)
                x_recon, mu, logvar, z, eps, ec, dc = self.forward(batch, rng)
                total, recon, kl = self.loss(batch, x_recon, mu, logvar)

                grads = self.backward(batch, x_recon, mu, logvar, z, eps, ec, dc)
                self.opt.step(self.params, grads)

                epoch_total += total;  epoch_recon += recon;  epoch_kl += kl
                steps += 1

            self.history["total"].append(epoch_total / steps)
            self.history["recon"].append(epoch_recon / steps)
            self.history["kl"].append(epoch_kl / steps)

            if verbose and (epoch % 20 == 0 or epoch == 1):
                print(f"  Epoch {epoch:4d} | total={epoch_total/steps:.4f}  "
                      f"recon={epoch_recon/steps:.4f}  kl={epoch_kl/steps:.4f}")

    # ─── inference ────────────────────────────────────────────────────────

    def get_latent(self, X: np.ndarray, batch_size: int = 256):
        """Return μ vectors (deterministic latent codes)."""
        Z = []
        for start in range(0, X.shape[0], batch_size):
            batch = X[start:start + batch_size].astype(np.float32)
            mu, _, _ = self.encode(batch)
            Z.append(mu)
        return np.vstack(Z)

    def reconstruct(self, X: np.ndarray):
        mu, _, _ = self.encode(X.astype(np.float32))
        x_recon, _ = self.decode(mu)
        return x_recon

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, **{k: v for k, v in self.params.items()})
        print(f"[VAE] Saved weights to {path}")


# ═══════════════════════════════════════════════════════════════════════════
# BetaVAE  — identical to VAE but β > 1
# ═══════════════════════════════════════════════════════════════════════════

class BetaVAE(VAE):
    """β-VAE: encourages disentangled latent representations via β >> 1."""
    def __init__(self, input_dim, latent_dim=16, hidden=None,
                 beta=4.0, lr=1e-3, seed=42):
        super().__init__(input_dim, latent_dim, hidden, beta=beta,
                         lr=lr, seed=seed)
        print(f"[BetaVAE] β = {beta}")


# ═══════════════════════════════════════════════════════════════════════════
# ConvVAE  — deeper encoder to simulate Conv1D on MFCC sequences
#            Input: flattened (time_steps × MFCC_DIM) matrix
# ═══════════════════════════════════════════════════════════════════════════

class ConvVAE(VAE):
    """
    Simulated Convolutional VAE.

    In practice a Conv1D over time would be used; here we use a deeper
    FC encoder (mimicking the increased capacity of conv layers) on the
    flattened MFCC sequence — producing a larger receptive field effect.
    """
    def __init__(self, seq_input_dim: int, latent_dim: int = 20,
                 beta: float = 1.0, lr: float = 1e-3, seed: int = 42):
        # Larger hidden layers simulate conv feature maps
        hidden = [512, 256, 128]
        super().__init__(seq_input_dim, latent_dim, hidden,
                         beta=beta, lr=lr, seed=seed)
        print(f"[ConvVAE] input_dim={seq_input_dim}  latent_dim={latent_dim}")


# ═══════════════════════════════════════════════════════════════════════════
# CVAE  — Conditional VAE  (condition on genre label via one-hot concatenation)
# ═══════════════════════════════════════════════════════════════════════════

class CVAE:
    """
    Conditional VAE: genre label is one-hot-encoded and concatenated to
    the input before encoding and to z before decoding.

    Encoder input  : [X || one_hot(genre)]   dim = input_dim + n_classes
    Decoder input  : [z || one_hot(genre)]   dim = latent_dim + n_classes

    We build two separate VAE-style networks sharing Adam state.
    """
    def __init__(self, input_dim: int, n_classes: int, latent_dim: int = 16,
                 hidden: list = None, beta: float = 1.0,
                 lr: float = 1e-3, seed: int = 42):
        if hidden is None:
            hidden = [512, 256]

        self.input_dim   = input_dim
        self.n_classes   = n_classes
        self.latent_dim  = latent_dim
        self.beta        = beta
        self.history     = {"total": [], "recon": [], "kl": []}

        rng = np.random.default_rng(seed)

        enc_in  = input_dim  + n_classes
        dec_in  = latent_dim + n_classes

        # ── Encoder ──────────────────────────────────────────────────────
        enc_dims = [enc_in] + hidden
        self.enc_W, self.enc_b = [], []
        for i in range(len(enc_dims) - 1):
            W, b = init_linear(enc_dims[i], enc_dims[i+1], rng)
            self.enc_W.append(W); self.enc_b.append(b)

        self.W_mu,   self.b_mu   = init_linear(hidden[-1], latent_dim, rng)
        self.W_logv, self.b_logv = init_linear(hidden[-1], latent_dim, rng)

        # ── Decoder ──────────────────────────────────────────────────────
        dec_dims = [dec_in] + list(reversed(hidden)) + [input_dim]
        self.dec_W, self.dec_b = [], []
        for i in range(len(dec_dims) - 1):
            W, b = init_linear(dec_dims[i], dec_dims[i+1], rng)
            self.dec_W.append(W); self.dec_b.append(b)

        self.params = self._collect_params()
        self.opt    = Adam(lr=lr)
        print(f"[CVAE] input_dim={input_dim}  n_classes={n_classes}  "
              f"latent_dim={latent_dim}  β={beta}")

    def _collect_params(self):
        p = {}
        for i, (W, b) in enumerate(zip(self.enc_W, self.enc_b)):
            p[f"enc_W{i}"] = W; p[f"enc_b{i}"] = b
        p["W_mu"]   = self.W_mu;   p["b_mu"]   = self.b_mu
        p["W_logv"] = self.W_logv; p["b_logv"] = self.b_logv
        for i, (W, b) in enumerate(zip(self.dec_W, self.dec_b)):
            p[f"dec_W{i}"] = W; p[f"dec_b{i}"] = b
        return p

    def _one_hot(self, y):
        oh = np.zeros((len(y), self.n_classes), dtype=np.float32)
        oh[np.arange(len(y)), y] = 1.0
        return oh

    def _encode(self, Xc):
        cache = {}
        h = Xc
        for i, (W, b) in enumerate(zip(self.enc_W, self.enc_b)):
            pre = h @ W + b
            h   = relu(pre)
            cache[f"h_pre{i}"] = pre; cache[f"h{i}"] = h
        mu     = h @ self.W_mu    + self.b_mu
        logvar = np.clip(h @ self.W_logv + self.b_logv, -10, 4)
        cache["h_last"] = h; cache["mu"] = mu; cache["logvar"] = logvar
        return mu, logvar, cache

    def _decode(self, zc):
        cache = {"z": zc}
        h = zc
        for i, (W, b) in enumerate(zip(self.dec_W, self.dec_b)):
            pre = h @ W + b
            h   = relu(pre) if i < len(self.dec_W) - 1 else pre
            cache[f"dh_pre{i}"] = pre; cache[f"dh{i}"] = h
        cache["x_recon"] = h
        return h, cache

    def _loss(self, X, x_recon, mu, logvar):
        recon = np.mean((X - x_recon) ** 2)
        kl    = -0.5 * np.mean(1 + logvar - mu**2 - np.exp(logvar))
        return recon + self.beta * kl, recon, kl

    def fit_conditional(self, X: np.ndarray, y: np.ndarray,
                        epochs: int = 100, batch_size: int = 64,
                        verbose: bool = True, seed: int = 42):
        rng = np.random.default_rng(seed)
        N   = X.shape[0]

        for epoch in range(1, epochs + 1):
            idx = rng.permutation(N)
            et, er, ek, steps = 0., 0., 0., 0

            for start in range(0, N, batch_size):
                bi    = idx[start:start + batch_size]
                batch = X[bi].astype(np.float32)
                oh    = self._one_hot(y[bi])

                Xc = np.hstack([batch, oh])              # encoder input
                mu, logvar, ec = self._encode(Xc)

                eps = rng.standard_normal(mu.shape).astype(np.float32)
                z   = mu + np.exp(0.5 * logvar) * eps

                zc = np.hstack([z, oh])                  # decoder input
                x_recon, dc = self._decode(zc)

                total, recon, kl = self._loss(batch, x_recon, mu, logvar)
                et += total; er += recon; ek += kl; steps += 1

                # ── Gradients ───────────────────────────────────────────
                grads = {}
                N_b   = batch.shape[0]

                # Decoder
                dh = 2.0 * (x_recon - batch) / N_b
                for i in reversed(range(len(self.dec_W))):
                    W   = self.dec_W[i]
                    pre = dc[f"dh_pre{i}"]
                    h_in = dc["z"] if i == 0 else dc[f"dh{i-1}"]
                    if i < len(self.dec_W) - 1:
                        dh = dh * relu_grad(pre)
                    grads[f"dec_W{i}"] = h_in.T @ dh
                    grads[f"dec_b{i}"] = dh.sum(0)
                    dh = dh @ W.T
                # dh now = dL/d(zc) — take only latent part (first latent_dim cols)
                dL_dz = dh[:, :self.latent_dim]

                # KL grads
                dKL_dmu   = self.beta * mu / N_b
                dKL_dlogv = self.beta * 0.5 * (np.exp(logvar) - 1.0) / N_b
                dL_dmu    = dL_dz + dKL_dmu
                dL_dlogv  = dL_dz * (0.5 * np.exp(0.5 * logvar) * eps) + dKL_dlogv

                h_last = ec["h_last"]
                grads["W_mu"]   = h_last.T @ dL_dmu
                grads["b_mu"]   = dL_dmu.sum(0)
                grads["W_logv"] = h_last.T @ dL_dlogv
                grads["b_logv"] = dL_dlogv.sum(0)

                dh_enc = dL_dmu @ self.W_mu.T + dL_dlogv @ self.W_logv.T
                for i in reversed(range(len(self.enc_W))):
                    W   = self.enc_W[i]
                    pre = ec[f"h_pre{i}"]
                    h_in = Xc if i == 0 else ec[f"h{i-1}"]
                    dh_enc = dh_enc * relu_grad(pre)
                    grads[f"enc_W{i}"] = h_in.T @ dh_enc
                    grads[f"enc_b{i}"] = dh_enc.sum(0)
                    dh_enc = dh_enc @ W.T

                self.opt.step(self.params, grads)

            self.history["total"].append(et / steps)
            self.history["recon"].append(er / steps)
            self.history["kl"].append(ek / steps)

            if verbose and (epoch % 20 == 0 or epoch == 1):
                print(f"  Epoch {epoch:4d} | total={et/steps:.4f}  "
                      f"recon={er/steps:.4f}  kl={ek/steps:.4f}")

    def get_latent_conditional(self, X: np.ndarray, y: np.ndarray,
                                batch_size: int = 256):
        Z = []
        for start in range(0, X.shape[0], batch_size):
            bi    = slice(start, start + batch_size)
            batch = X[bi].astype(np.float32)
            oh    = self._one_hot(y[bi])
            Xc    = np.hstack([batch, oh])
            mu, _, _ = self._encode(Xc)
            Z.append(mu)
        return np.vstack(Z)

    def reconstruct(self, X: np.ndarray):
        """Reconstruct using zero condition for display."""
        oh = np.zeros((X.shape[0], self.n_classes), np.float32)
        Xc = np.hstack([X, oh])
        mu, _, _ = self._encode(Xc)
        zc = np.hstack([mu, oh])
        x_recon, _ = self._decode(zc)
        return x_recon
