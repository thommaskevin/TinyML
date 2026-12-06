# utils.py
"""
Utility functions for Variational Autoencoder (VAE) workflows.

Contents
--------
1.  ``export_to_json``          -- Serialize a trained VAEModel to JSON.
2.  ``train_model``             -- Mini-batch training loop with KL annealing.
3.  ``plot_training_history``   -- Loss, reconstruction, KL and beta curves.
4.  ``plot_reconstructions``    -- Original vs. reconstructed samples.
5.  ``plot_latent_space``       -- 2-D view of the posterior means + prior check.
6.  ``plot_latent_traversal``   -- Decode a sweep along individual latent axes.
7.  ``plot_latent_manifold``    -- Decode a regular grid of a 2-D latent space.
8.  ``plot_generated_samples``  -- Samples decoded from the prior N(0, I).
9.  ``plot_kl_per_dim``         -- Per-dimension KL and active-unit diagnosis.
10. ``plot_anomaly_scores``     -- Score distributions and detection threshold.
11. ``plot_beta_tradeoff``      -- Rate-distortion comparison across models.
12. ``evaluate_metrics``        -- Full metric report.
"""

import json
import os
from typing import Optional

import numpy as np
import torch
import matplotlib.pyplot as plt


# =============================================================================
# Helpers
# =============================================================================

def _np(t) -> np.ndarray:
    """Convert a tensor (or array-like) to a NumPy array."""
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def _tensor(x, like: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Convert array-like input to a float32 tensor."""
    if isinstance(x, torch.Tensor):
        return x.float()
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


# =============================================================================
# 1.  Export
# =============================================================================

def export_to_json(model, filepath: str) -> None:
    """
    Serialize a trained ``VAEModel`` to a JSON file.

    The JSON contains two top-level keys:

    - ``architecture`` : Input / latent sizes, the output activation, and the
                         per-layer description of the encoder and decoder
                         (the decoder list includes the output layer).
    - ``parameters``   : Mapping of parameter names to nested lists:
                         ``enc_{i}_weight/bias``, ``mu_weight/bias``,
                         ``logvar_weight/bias`` and ``dec_{i}_weight/bias``.

    Layers created with ``bias=False`` are exported with an all-zero bias so
    that downstream consumers (the C++ generator) need no special case.

    Args:
        model    : A trained ``VAEModel`` instance.
        filepath : Destination file path.  Parent directories are created
                   automatically.
    """
    def _w(t):
        return t.detach().cpu().tolist()

    def _layer(prefix: str, i: int, layer, params: dict) -> dict:
        params[f'{prefix}_{i}_weight'] = _w(layer.linear.weight)
        b = layer.linear.bias
        params[f'{prefix}_{i}_bias'] = (
            _w(b) if b is not None else [0.0] * layer.out_features
        )
        return {
            'index':        i,
            'in_features':  layer.in_features,
            'out_features': layer.out_features,
            'activation':   layer.activation_name,
        }

    params: dict = {}
    enc = [_layer('enc', i, l, params) for i, l in enumerate(model.encoder)]
    dec = [_layer('dec', i, l, params) for i, l in enumerate(model.decoder)]

    head = model.latent_head
    params['mu_weight']     = _w(head.mu.weight)
    params['mu_bias']       = _w(head.mu.bias)
    params['logvar_weight'] = _w(head.logvar.weight)
    params['logvar_bias']   = _w(head.logvar.bias)

    data = {
        'architecture': {
            'input_dim':         model.input_dim,
            'latent_dim':        model.latent_dim,
            'output_activation': model.output_activation,
            'encoder':           enc,
            'decoder':           dec,
        },
        'parameters': params,
    }

    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

    print(f"Model exported -> {filepath}")


# =============================================================================
# 2.  Training loop
# =============================================================================

def train_model(
    model,
    X_train:     torch.Tensor,
    optimizer,
    loss_name:   str   = 'elbo',
    epochs:      int   = 100,
    batch_size:  int   = 64,
    beta                = 1.0,
    X_val:       Optional[torch.Tensor] = None,
    print_every: int   = 10,
    shuffle:     bool  = True,
    **loss_kwargs,
) -> dict:
    """
    Mini-batch training loop for ``VAEModel``.

    Args:
        model       : ``VAEModel`` instance.
        X_train     : Training data of shape ``(N, input_dim)``.
        optimizer   : A PyTorch optimizer (e.g. ``torch.optim.Adam``).
        loss_name   : Loss name from ``losses.py`` (default: ``'elbo'``).
        epochs      : Number of epochs (default: ``100``).
        batch_size  : Mini-batch size (default: ``64``).
        beta        : KL weight.  Either a float or a callable
                      ``beta(epoch) -> float`` such as a ``KLAnnealer``.
        X_val       : Optional validation data; when given, the true negative
                      ELBO (``beta = 1``) is tracked each epoch.
        print_every : Log frequency in epochs (default: ``10``).
        shuffle     : Whether to shuffle the data every epoch.
        **loss_kwargs : Forwarded to the loss (e.g. ``recon='bce'``,
                      ``free_bits=0.25``).

    Returns:
        A history dict with per-epoch lists under the keys ``epoch``,
        ``beta``, ``total``, ``recon``, ``kl`` and, if *X_val* is given,
        ``val_recon``, ``val_kl``, ``val_elbo``.
    """
    from losses import compute_loss

    X_train = _tensor(X_train)
    if X_val is not None:
        X_val = _tensor(X_val)

    keys = ['epoch', 'beta', 'total', 'recon', 'kl']
    if X_val is not None:
        keys += ['val_recon', 'val_kl', 'val_elbo']
    history = {k: [] for k in keys}

    N = X_train.shape[0]
    for epoch in range(epochs):
        b = float(beta(epoch)) if callable(beta) else float(beta)
        model.train()
        perm = torch.randperm(N) if shuffle else torch.arange(N)
        s_tot = s_rec = s_kl = 0.0

        for i in range(0, N, batch_size):
            xb = X_train[perm[i:i + batch_size]]
            optimizer.zero_grad()
            x_hat, mu, logvar, z = model(xb)
            total, rec, kl = compute_loss(
                loss_name, xb, x_hat, mu, logvar, z, beta=b, **loss_kwargs
            )
            total.backward()
            optimizer.step()
            n = xb.shape[0]
            s_tot += total.item() * n
            s_rec += rec.item() * n
            s_kl  += kl.item() * n

        history['epoch'].append(epoch + 1)
        history['beta'].append(b)
        history['total'].append(s_tot / N)
        history['recon'].append(s_rec / N)
        history['kl'].append(s_kl / N)

        if X_val is not None:
            model.eval()
            with torch.no_grad():
                x_hat, mu, logvar, z = model(X_val)
                _, v_rec, v_kl = compute_loss(
                    'elbo', X_val, x_hat, mu, logvar, z,
                    beta=1.0, recon=loss_kwargs.get('recon', 'mse'),
                )
            history['val_recon'].append(v_rec.item())
            history['val_kl'].append(v_kl.item())
            history['val_elbo'].append(v_rec.item() + v_kl.item())

        if (epoch + 1) % print_every == 0 or epoch == 0:
            msg = (
                f"  Epoch {epoch + 1:>4}/{epochs}"
                f"  |  loss = {history['total'][-1]:.4f}"
                f"  |  recon = {history['recon'][-1]:.4f}"
                f"  |  KL = {history['kl'][-1]:.4f}"
                f"  |  beta = {b:.3f}"
            )
            if X_val is not None:
                msg += f"  |  val ELBO = {history['val_elbo'][-1]:.4f}"
            print(msg)

    return history


# =============================================================================
# 3.  Training history
# =============================================================================

def plot_training_history(
    history: dict,
    title:   str = 'VAE Training History',
) -> None:
    """
    Plot the training curves: total loss, its two components, and the KL
    weight schedule.

    Args:
        history : Dict returned by ``train_model``.
        title   : Figure title.
    """
    ep = history['epoch']
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    axes[0].plot(ep, history['total'], color='darkviolet', label='Train loss')
    if 'val_elbo' in history:
        axes[0].plot(ep, history['val_elbo'], color='tomato',
                     linestyle='--', label='Val negative ELBO')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Total loss')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ep, history['recon'], color='steelblue', label='Reconstruction')
    axes[1].plot(ep, history['kl'], color='darkorange', label='KL divergence')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Per-sample value')
    axes[1].set_title('Loss components')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(ep, history['beta'], color='seagreen')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('beta')
    axes[2].set_title('KL weight')
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


# =============================================================================
# 4.  Reconstructions
# =============================================================================

def plot_reconstructions(
    model,
    X:           torch.Tensor,
    n:           int = 10,
    image_shape: Optional[tuple] = None,
    title:       str = 'VAE Reconstructions',
) -> None:
    """
    Show original samples next to their deterministic reconstructions.

    Args:
        model       : Trained ``VAEModel``.
        X           : Data of shape ``(N, input_dim)``.
        n           : Number of samples to show (default: ``10``).
        image_shape : ``(H, W)`` to render samples as images.  When ``None``
                      the samples are drawn as 1-D signals.
        title       : Figure title.
    """
    X = _tensor(X)[:n]
    recon = _np(model.reconstruct(X))
    orig  = _np(X)
    n     = orig.shape[0]

    if image_shape is not None:
        fig, axes = plt.subplots(2, n, figsize=(1.5 * n, 3.4))
        axes = np.atleast_2d(axes)
        for i in range(n):
            axes[0, i].imshow(orig[i].reshape(image_shape), cmap='gray_r')
            axes[1, i].imshow(recon[i].reshape(image_shape), cmap='gray_r')
            axes[0, i].axis('off')
            axes[1, i].axis('off')
        axes[0, 0].set_title('Original', fontsize=9, loc='left')
        axes[1, 0].set_title('Reconstruction', fontsize=9, loc='left')
    else:
        cols = min(n, 4)
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 2.6 * rows))
        axes = np.atleast_1d(axes).ravel()
        for i in range(n):
            axes[i].plot(orig[i], color='steelblue', label='Original')
            axes[i].plot(recon[i], color='tomato', linestyle='--',
                         label='Reconstruction')
            axes[i].grid(True, alpha=0.25)
            if i == 0:
                axes[i].legend(fontsize=7)
        for j in range(n, len(axes)):
            axes[j].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()


# =============================================================================
# 5.  Latent space
# =============================================================================

def plot_latent_space(
    model,
    X:      torch.Tensor,
    labels: Optional[np.ndarray] = None,
    title:  str = 'VAE Latent Space',
) -> None:
    """
    Visualize the posterior means and check the match with the prior.

    Left panel  : scatter of the posterior means mu(x), colored by *labels*.
                  When ``latent_dim > 2`` the means are projected to two
                  dimensions with PCA.
    Right panel : histogram of all posterior-mean coordinates with the
                  N(0, 1) prior density overlaid.  A good fit indicates that
                  the aggregate posterior is close to the prior, so sampling
                  from the prior produces realistic outputs.

    Args:
        model  : Trained ``VAEModel``.
        X      : Data of shape ``(N, input_dim)``.
        labels : Optional class labels of shape ``(N,)``.
        title  : Figure title.
    """
    X = _tensor(X)
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(X)
    mu = _np(mu)

    if mu.shape[1] > 2:
        from sklearn.decomposition import PCA
        pts = PCA(n_components=2).fit_transform(mu)
        xl, yl = 'PC 1 of mu', 'PC 2 of mu'
    elif mu.shape[1] == 2:
        pts = mu
        xl, yl = 'z[0]', 'z[1]'
    else:
        pts = np.stack([mu[:, 0], np.zeros(len(mu))], axis=1)
        xl, yl = 'z[0]', ''

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    ax = axes[0]
    if labels is not None:
        sc = ax.scatter(pts[:, 0], pts[:, 1], c=labels, cmap='tab10',
                        s=14, alpha=0.8, edgecolors='none')
        fig.colorbar(sc, ax=ax, label='Label')
    else:
        ax.scatter(pts[:, 0], pts[:, 1], c='steelblue', s=14, alpha=0.7,
                   edgecolors='none')
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title('Posterior means')
    ax.grid(True, alpha=0.25)

    ax2 = axes[1]
    ax2.hist(mu.ravel(), bins=50, density=True, color='mediumorchid',
             alpha=0.7, edgecolor='white', label='Posterior means')
    grid = np.linspace(-4, 4, 300)
    ax2.plot(grid, np.exp(-0.5 * grid ** 2) / np.sqrt(2 * np.pi),
             color='black', linewidth=1.5, label='Prior N(0, 1)')
    ax2.set_xlabel('Latent coordinate')
    ax2.set_ylabel('Density')
    ax2.set_title('Aggregate posterior vs. prior')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.show()


# =============================================================================
# 6.  Latent traversal
# =============================================================================

def plot_latent_traversal(
    model,
    x_ref:       torch.Tensor,
    dims:        Optional[list] = None,
    span:        float = 3.0,
    steps:       int   = 9,
    image_shape: Optional[tuple] = None,
    title:       str = 'Latent Traversal',
) -> None:
    """
    Decode a sweep of one latent coordinate at a time, holding the others at
    the posterior mean of a reference sample.

    Rows correspond to latent dimensions; columns to values from ``-span`` to
    ``+span``.  If a dimension controls a distinct generative factor, a
    coherent change is visible along its row.

    Args:
        model       : Trained ``VAEModel``.
        x_ref       : Reference sample of shape ``(input_dim,)``.
        dims        : Latent dimensions to traverse (default: all, max 8).
        span        : Half-width of the sweep in prior standard deviations.
        steps       : Number of values per sweep (default: ``9``).
        image_shape : ``(H, W)`` for image data; 1-D signals otherwise.
        title       : Figure title.
    """
    x_ref = _tensor(x_ref).reshape(1, -1)
    model.eval()
    with torch.no_grad():
        mu, _ = model.encode(x_ref)
        dims = dims if dims is not None else list(range(min(model.latent_dim, 8)))
        values = torch.linspace(-span, span, steps)

        rows = []
        for d in dims:
            z = mu.repeat(steps, 1)
            z[:, d] = values
            rows.append(_np(model.decode(z)))

    n_rows = len(dims)
    fig, axes = plt.subplots(n_rows, steps, figsize=(1.3 * steps, 1.3 * n_rows + 0.8))
    axes = np.array(axes).reshape(n_rows, steps)
    for r, d in enumerate(dims):
        for c in range(steps):
            ax = axes[r, c]
            if image_shape is not None:
                ax.imshow(rows[r][c].reshape(image_shape), cmap='gray_r')
                ax.axis('off')
            else:
                ax.plot(rows[r][c], color='darkviolet', linewidth=1)
                ax.set_xticks([])
                ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(f'z[{d}]', fontsize=9)
            if r == 0:
                ax.set_title(f'{float(values[c]):+.1f}', fontsize=8)
    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()


# =============================================================================
# 7.  Latent manifold
# =============================================================================

def plot_latent_manifold(
    model,
    n:           int   = 15,
    limit:       float = 3.0,
    image_shape: Optional[tuple] = None,
    title:       str = 'Latent Manifold',
) -> None:
    """
    Decode a regular ``n x n`` grid over the first two latent dimensions
    (remaining dimensions are set to zero) and tile the outputs.

    Only meaningful for image-like data.

    Args:
        model       : Trained ``VAEModel``.
        n           : Grid resolution per axis (default: ``15``).
        limit       : Grid half-width in prior standard deviations.
        image_shape : ``(H, W)`` of each decoded sample (required).
        title       : Figure title.

    Raises:
        ValueError: if *image_shape* is ``None`` or ``latent_dim < 2``.
    """
    if image_shape is None:
        raise ValueError("plot_latent_manifold requires image_shape=(H, W).")
    if model.latent_dim < 2:
        raise ValueError("plot_latent_manifold requires latent_dim >= 2.")

    h, w = image_shape
    grid = np.linspace(-limit, limit, n)
    canvas = np.zeros((n * h, n * w))

    model.eval()
    with torch.no_grad():
        for i, zy in enumerate(grid[::-1]):
            z = torch.zeros(n, model.latent_dim)
            z[:, 0] = torch.tensor(grid, dtype=torch.float32)
            z[:, 1] = float(zy)
            imgs = _np(model.decode(z))
            for j in range(n):
                canvas[i * h:(i + 1) * h, j * w:(j + 1) * w] = imgs[j].reshape(h, w)

    plt.figure(figsize=(8, 8))
    plt.imshow(canvas, cmap='gray_r',
               extent=[-limit, limit, -limit, limit])
    plt.xlabel('z[0]')
    plt.ylabel('z[1]')
    plt.title(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()


# =============================================================================
# 8.  Generated samples
# =============================================================================

def plot_generated_samples(
    model,
    n:           int = 16,
    image_shape: Optional[tuple] = None,
    title:       str = 'Samples from the Prior',
) -> None:
    """
    Plot *n* new observations generated by decoding z ~ N(0, I).

    Args:
        model       : Trained ``VAEModel``.
        n           : Number of samples (default: ``16``).
        image_shape : ``(H, W)`` for image data; 1-D signals otherwise.
        title       : Figure title.
    """
    samples = _np(model.sample(n))
    cols = min(n, 8)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(1.6 * cols, 1.7 * rows + 0.6))
    axes = np.atleast_1d(axes).ravel()
    for i in range(n):
        if image_shape is not None:
            axes[i].imshow(samples[i].reshape(image_shape), cmap='gray_r')
            axes[i].axis('off')
        else:
            axes[i].plot(samples[i], color='darkviolet', linewidth=1)
            axes[i].set_xticks([])
            axes[i].set_yticks([])
    for j in range(n, len(axes)):
        axes[j].set_visible(False)
    fig.suptitle(title, fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.show()


# =============================================================================
# 9.  KL per dimension
# =============================================================================

def plot_kl_per_dim(
    model,
    X:         torch.Tensor,
    threshold: float = 0.01,
    title:     str = 'Latent Dimension Usage',
) -> None:
    """
    Plot the KL contributed by each latent dimension and the variance of the
    posterior means, which together identify collapsed (inactive) dimensions.

    Args:
        model     : Trained ``VAEModel``.
        X         : Data of shape ``(N, input_dim)``.
        threshold : Active-unit variance threshold (default: ``0.01``).
        title     : Figure title.
    """
    from vi import per_dimension_kl, active_units

    X = _tensor(X)
    kl = per_dimension_kl(model, X)
    n_act, var = active_units(model, X, threshold)
    idx = np.arange(len(kl))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle(f'{title}  ({n_act}/{len(kl)} active)',
                 fontsize=14, fontweight='bold')

    axes[0].bar(idx, kl, color='darkorange', alpha=0.8, edgecolor='white')
    axes[0].set_xlabel('Latent dimension')
    axes[0].set_ylabel('KL (nats)')
    axes[0].set_title('KL per dimension')
    axes[0].set_xticks(idx)
    axes[0].grid(True, alpha=0.25, axis='y')

    colors = ['seagreen' if v > threshold else 'tomato' for v in var]
    axes[1].bar(idx, var, color=colors, alpha=0.85, edgecolor='white')
    axes[1].axhline(threshold, color='black', linestyle='--', linewidth=1,
                    label=f'Threshold = {threshold}')
    axes[1].set_xlabel('Latent dimension')
    axes[1].set_ylabel('Var of posterior mean')
    axes[1].set_title('Active-unit test')
    axes[1].set_xticks(idx)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25, axis='y')

    plt.tight_layout()
    plt.show()


# =============================================================================
# 10.  Anomaly scores
# =============================================================================

def plot_anomaly_scores(
    scores:    np.ndarray,
    labels:    Optional[np.ndarray] = None,
    threshold: Optional[float] = None,
    title:     str = 'Reconstruction-Error Anomaly Scores',
) -> None:
    """
    Plot the distribution of anomaly scores and the detection threshold.

    Args:
        scores    : Per-sample scores of shape ``(N,)`` (higher = more
                    anomalous).
        labels    : Optional binary labels (``1`` = anomaly).
        threshold : Optional decision threshold drawn as a vertical line.
        title     : Figure title.
    """
    scores = _np(scores).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    bins = np.linspace(scores.min(), scores.max(), 50)
    if labels is not None:
        labels = _np(labels).ravel().astype(int)
        axes[0].hist(scores[labels == 0], bins=bins, color='steelblue',
                     alpha=0.7, label='Normal', edgecolor='white')
        axes[0].hist(scores[labels == 1], bins=bins, color='tomato',
                     alpha=0.7, label='Anomaly', edgecolor='white')
    else:
        axes[0].hist(scores, bins=bins, color='steelblue', alpha=0.8,
                     edgecolor='white')
    if threshold is not None:
        axes[0].axvline(threshold, color='black', linestyle='--',
                        label=f'Threshold = {threshold:.4f}')
    axes[0].set_xlabel('Reconstruction error (MSE)')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Score distribution')
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.25)

    order = np.arange(len(scores))
    if labels is not None:
        axes[1].scatter(order[labels == 0], scores[labels == 0], s=8,
                        c='steelblue', alpha=0.6, label='Normal')
        axes[1].scatter(order[labels == 1], scores[labels == 1], s=14,
                        c='tomato', alpha=0.9, label='Anomaly')
    else:
        axes[1].scatter(order, scores, s=8, c='steelblue', alpha=0.6)
    if threshold is not None:
        axes[1].axhline(threshold, color='black', linestyle='--')
    axes[1].set_xlabel('Sample index')
    axes[1].set_ylabel('Reconstruction error (MSE)')
    axes[1].set_title('Scores by sample')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    plt.show()


# =============================================================================
# 11.  Rate-distortion trade-off
# =============================================================================

def plot_beta_tradeoff(
    results: dict,
    title:   str = 'Rate-Distortion Trade-off',
) -> None:
    """
    Compare several trained models in the reconstruction-vs-KL plane.

    Args:
        results : Dict mapping a model name to a dict with the keys
                  ``'recon'`` (float), ``'kl'`` (float) and ``'kl_dim'``
                  (array of per-dimension KL values).
        title   : Figure title.
    """
    names = list(results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle(title, fontsize=14, fontweight='bold')

    cmap = plt.get_cmap('viridis')
    for k, name in enumerate(names):
        c = cmap(k / max(len(names) - 1, 1))
        axes[0].scatter(results[name]['kl'], results[name]['recon'],
                        s=110, color=c, edgecolors='black', zorder=5)
        axes[0].annotate(name, (results[name]['kl'], results[name]['recon']),
                         textcoords='offset points', xytext=(8, 6), fontsize=9)
    axes[0].set_xlabel('Rate: KL (nats)')
    axes[0].set_ylabel('Distortion: reconstruction loss')
    axes[0].set_title('Reconstruction vs. KL')
    axes[0].grid(True, alpha=0.3)

    n_dim = len(results[names[0]]['kl_dim'])
    width = 0.8 / len(names)
    for k, name in enumerate(names):
        axes[1].bar(np.arange(n_dim) + k * width,
                    results[name]['kl_dim'], width=width,
                    color=cmap(k / max(len(names) - 1, 1)),
                    alpha=0.85, label=name, edgecolor='white')
    axes[1].set_xlabel('Latent dimension')
    axes[1].set_ylabel('KL (nats)')
    axes[1].set_title('KL per dimension')
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.25, axis='y')

    plt.tight_layout()
    plt.show()


# =============================================================================
# 12.  Evaluation metrics
# =============================================================================

def evaluate_metrics(
    model,
    X:        torch.Tensor,
    labels:   Optional[np.ndarray] = None,
    recon:    str = 'mse',
    n_iw:     Optional[int] = None,
) -> dict:
    """
    Compute a battery of VAE evaluation metrics.

    Metrics computed
    ----------------
    - **recon_mse / recon_mae** : Per-feature error of the deterministic
      reconstruction.
    - **recon_loss**            : Per-sample reconstruction term of the loss
      selected by *recon*, from a stochastic forward pass.
    - **kl**                    : Mean KL(q(z|x) || p(z)).
    - **neg_elbo**              : ``recon_loss + kl`` (lower is better).
    - **active_units**          : Number of active latent dimensions.
    - **iw_bound**              : Importance-weighted bound on log p(x), if
      *n_iw* is given (higher is better).
    - **anomaly_auroc**         : ROC AUC of the reconstruction-error score, if
      binary *labels* (``1`` = anomaly) are given.

    Args:
        model  : Trained ``VAEModel``.
        X      : Data of shape ``(N, input_dim)``.
        labels : Optional binary anomaly labels of shape ``(N,)``.
        recon  : Reconstruction likelihood: ``'mse'``, ``'bce'``, ``'mae'``.
        n_iw   : Number of importance samples; ``None`` skips the bound.

    Returns:
        Dictionary mapping metric names to scalar float values.
    """
    from losses import compute_loss
    from vi import active_units, importance_weighted_bound

    X = _tensor(X)
    model.eval()
    metrics: dict = {}

    with torch.no_grad():
        x_det = model.reconstruct(X)
        metrics['recon_mse'] = float((X - x_det).pow(2).mean())
        metrics['recon_mae'] = float((X - x_det).abs().mean())

        x_hat, mu, logvar, z = model(X)
        _, rec, kl = compute_loss('elbo', X, x_hat, mu, logvar, z,
                                  beta=1.0, recon=recon)
        metrics['recon_loss'] = float(rec)
        metrics['kl']         = float(kl)
        metrics['neg_elbo']   = float(rec + kl)

    metrics['active_units'] = float(active_units(model, X)[0])

    if n_iw:
        metrics['iw_bound'] = float(
            importance_weighted_bound(model, X, k=n_iw, likelihood=recon).mean()
        )

    if labels is not None:
        from sklearn.metrics import roc_auc_score
        y = _np(labels).ravel().astype(int)
        if len(np.unique(y)) == 2:
            score = _np(model.reconstruction_error(X))
            metrics['anomaly_auroc'] = float(roc_auc_score(y, score))

    return metrics
