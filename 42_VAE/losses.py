# losses.py
"""
Loss functions for Variational Autoencoder (VAE) training.

Supported losses
----------------
elbo      : Negative ELBO = reconstruction + beta * KL  (beta = 1 by default)
beta_vae  : Same functional form with a user-chosen beta > 1 (Higgins et al.)
free_bits : Reconstruction + beta * sum_d max(KL_d, lambda)  (Kingma et al.)
infovae   : Reconstruction + (1 - alpha) * beta * KL
            + (alpha + lambda - 1) * MMD(q(z), p(z))  (Zhao et al.)

Conventions
-----------
- Reconstruction and KL terms are summed over feature / latent dimensions and
  averaged over the batch, so that both are expressed *per sample*.  This is
  the standard form of the negative ELBO and keeps ``beta`` interpretable.
- Every loss in the registry has the same signature and returns a tuple
  ``(total, recon, kl)`` of scalar tensors.  ``total`` is the quantity to
  back-propagate; ``recon`` and ``kl`` are the raw (unweighted) components,
  which are what one wants to monitor during training.

Reconstruction terms
--------------------
mse   : sum_d (x_d - x_hat_d)^2        (Gaussian likelihood, fixed variance)
mae   : sum_d |x_d - x_hat_d|          (Laplace likelihood, fixed scale)
bce   : -sum_d [x log x_hat + (1 - x) log(1 - x_hat)]   (Bernoulli likelihood;
        requires x in [0, 1] and a sigmoid output layer)
huber : Huber (smooth-L1) loss summed over features
"""

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Reconstruction terms
# ---------------------------------------------------------------------------

def reconstruction_loss(
    x_hat: torch.Tensor,
    x:     torch.Tensor,
    kind:  str = 'mse',
    **kwargs,
) -> torch.Tensor:
    """
    Per-sample reconstruction loss, summed over features and averaged over
    the batch.

    Args:
        x_hat : Reconstruction of shape ``(batch, input_dim)``.
        x     : Target of the same shape.
        kind  : One of ``'mse'``, ``'mae'``, ``'bce'``, ``'huber'``.
        **kwargs : ``delta`` for the Huber loss (default ``1.0``).

    Returns:
        Scalar reconstruction loss.

    Raises:
        ValueError: if *kind* is not recognized.
    """
    key = kind.lower()
    if key == 'mse':
        per = F.mse_loss(x_hat, x, reduction='none')
    elif key == 'mae':
        per = F.l1_loss(x_hat, x, reduction='none')
    elif key == 'bce':
        eps = 1e-7
        p   = x_hat.clamp(eps, 1.0 - eps)
        per = F.binary_cross_entropy(p, x, reduction='none')
    elif key == 'huber':
        per = F.huber_loss(x_hat, x, reduction='none',
                           delta=float(kwargs.get('delta', 1.0)))
    else:
        raise ValueError(
            f"Unknown reconstruction '{kind}'. "
            "Available: 'mse', 'mae', 'bce', 'huber'."
        )
    return per.sum(dim=-1).mean()


# ---------------------------------------------------------------------------
# KL divergence terms
# ---------------------------------------------------------------------------

def kl_per_dim(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    KL divergence from the posterior to the standard normal prior, per latent
    dimension and averaged over the batch:

        KL_d = -0.5 * mean_batch( 1 + logvar_d - mu_d^2 - exp(logvar_d) )

    Args:
        mu     : Posterior mean of shape ``(batch, latent_dim)``.
        logvar : Posterior log-variance of the same shape.

    Returns:
        Tensor of shape ``(latent_dim,)``.
    """
    return -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).mean(dim=0)


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Closed-form KL( N(mu, sigma^2) || N(0, I) ), summed over latent dimensions
    and averaged over the batch.

    Args:
        mu     : Posterior mean of shape ``(batch, latent_dim)``.
        logvar : Posterior log-variance of the same shape.

    Returns:
        Scalar KL divergence (non-negative).
    """
    return kl_per_dim(mu, logvar).sum()


# ---------------------------------------------------------------------------
# MMD (used by InfoVAE)
# ---------------------------------------------------------------------------

def _rbf_kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """RBF kernel matrix k(a, b) = exp(-mean_d (a_d - b_d)^2 / dim), following
    the reference InfoVAE implementation."""
    dim  = a.shape[1]
    diff = a.unsqueeze(1) - b.unsqueeze(0)
    return torch.exp(-diff.pow(2).mean(dim=-1) / float(dim))


def mmd_loss(z: torch.Tensor, prior_samples: torch.Tensor = None) -> torch.Tensor:
    """
    Maximum Mean Discrepancy between the aggregate posterior samples *z* and
    samples from the prior N(0, I), using an RBF kernel.

        MMD^2 = E[k(z, z')] + E[k(p, p')] - 2 E[k(z, p)]

    Args:
        z             : Latent samples of shape ``(batch, latent_dim)``.
        prior_samples : Optional samples from the prior; drawn if ``None``.

    Returns:
        Scalar (biased) MMD^2 estimate.
    """
    if prior_samples is None:
        prior_samples = torch.randn_like(z)
    return (
        _rbf_kernel(z, z).mean()
        + _rbf_kernel(prior_samples, prior_samples).mean()
        - 2.0 * _rbf_kernel(z, prior_samples).mean()
    )


# ---------------------------------------------------------------------------
# Composite losses -- all return (total, recon, kl)
# ---------------------------------------------------------------------------

def elbo_loss(
    x:      torch.Tensor,
    x_hat:  torch.Tensor,
    mu:     torch.Tensor,
    logvar: torch.Tensor,
    z:      torch.Tensor = None,
    recon:  str   = 'mse',
    beta:   float = 1.0,
    **kwargs,
):
    """
    Negative ELBO with an optional KL weight:

        L = recon(x, x_hat) + beta * KL(q(z|x) || p(z))

    With ``beta = 1`` this is the exact negative ELBO.  Values below 1 favor
    reconstruction; values above 1 favor a more factorized, regularized
    latent space.

    Args:
        x, x_hat : Input and reconstruction of shape ``(batch, input_dim)``.
        mu, logvar : Posterior parameters of shape ``(batch, latent_dim)``.
        z        : Unused (present for a uniform signature).
        recon    : Reconstruction term (see ``reconstruction_loss``).
        beta     : KL weight (default: ``1.0``).

    Returns:
        Tuple ``(total, recon_term, kl_term)``.
    """
    rec = reconstruction_loss(x_hat, x, recon, **kwargs)
    kl  = kl_divergence(mu, logvar)
    return rec + beta * kl, rec, kl


def beta_vae_loss(
    x:      torch.Tensor,
    x_hat:  torch.Tensor,
    mu:     torch.Tensor,
    logvar: torch.Tensor,
    z:      torch.Tensor = None,
    recon:  str   = 'mse',
    beta:   float = 4.0,
    **kwargs,
):
    """
    beta-VAE objective (Higgins et al., 2017).  Identical in form to
    ``elbo_loss`` but with a default ``beta = 4`` that encourages
    disentangled latent factors at the cost of reconstruction fidelity.

    Returns:
        Tuple ``(total, recon_term, kl_term)``.
    """
    return elbo_loss(x, x_hat, mu, logvar, z, recon=recon, beta=beta, **kwargs)


def free_bits_loss(
    x:         torch.Tensor,
    x_hat:     torch.Tensor,
    mu:        torch.Tensor,
    logvar:    torch.Tensor,
    z:         torch.Tensor = None,
    recon:     str   = 'mse',
    beta:      float = 1.0,
    free_bits: float = 0.5,
    **kwargs,
):
    """
    Free-bits objective (Kingma et al., 2016).

    Each latent dimension is allowed ``free_bits`` nats of KL at no cost; only
    the excess is penalized:

        L = recon + beta * sum_d max(KL_d, free_bits)

    This prevents *posterior collapse*, where the optimizer switches off latent
    dimensions (KL_d -> 0) to minimize the KL term.

    Returns:
        Tuple ``(total, recon_term, kl_term)``.  ``kl_term`` is the true,
        unclamped KL so that it remains comparable across losses.
    """
    rec    = reconstruction_loss(x_hat, x, recon, **kwargs)
    per    = kl_per_dim(mu, logvar)
    clamped = per.clamp(min=free_bits).sum()
    return rec + beta * clamped, rec, per.sum()


def infovae_loss(
    x:          torch.Tensor,
    x_hat:      torch.Tensor,
    mu:         torch.Tensor,
    logvar:     torch.Tensor,
    z:          torch.Tensor = None,
    recon:      str   = 'mse',
    beta:       float = 1.0,
    alpha:      float = 0.0,
    lambda_mmd: float = 10.0,
    **kwargs,
):
    """
    InfoVAE objective (Zhao et al., 2019):

        L = recon + (1 - alpha) * beta * KL + (alpha + lambda - 1) * MMD

    The MMD term matches the *aggregate* posterior q(z) to the prior, which
    avoids the over-regularization of per-sample KL and tends to keep the
    latent code informative.

    Args:
        z          : Latent samples; drawn from the posterior if ``None``.
        alpha      : Mixing weight (default: ``0``).
        lambda_mmd : MMD weight (default: ``10``).

    Returns:
        Tuple ``(total, recon_term, kl_term)``.
    """
    rec = reconstruction_loss(x_hat, x, recon, **kwargs)
    kl  = kl_divergence(mu, logvar)
    if z is None:
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
    mmd   = mmd_loss(z)
    total = rec + (1.0 - alpha) * beta * kl + (alpha + lambda_mmd - 1.0) * mmd
    return total, rec, kl


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

_LOSS_FN: dict = {
    'elbo':      elbo_loss,
    'beta_vae':  beta_vae_loss,
    'free_bits': free_bits_loss,
    'infovae':   infovae_loss,
}

LOSS_NAMES: list = list(_LOSS_FN.keys())


def compute_loss(
    loss_name: str,
    x:         torch.Tensor,
    x_hat:     torch.Tensor,
    mu:        torch.Tensor,
    logvar:    torch.Tensor,
    z:         torch.Tensor = None,
    **kwargs,
):
    """
    Compute a named VAE loss.

    Args:
        loss_name : One of ``'elbo'``, ``'beta_vae'``, ``'free_bits'``,
                    ``'infovae'``.
        x, x_hat  : Input and reconstruction.
        mu, logvar: Posterior parameters.
        z         : Latent samples (used only by ``'infovae'``).
        **kwargs  : Forwarded to the loss (e.g. ``recon='bce'``, ``beta=0.5``,
                    ``free_bits=0.25``).

    Returns:
        Tuple ``(total, recon, kl)`` of scalar tensors.

    Raises:
        ValueError: if *loss_name* is not registered.
    """
    key = loss_name.lower()
    if key not in _LOSS_FN:
        raise ValueError(
            f"Unknown loss '{loss_name}'. Available losses: {LOSS_NAMES}"
        )
    return _LOSS_FN[key](x, x_hat, mu, logvar, z, **kwargs)
