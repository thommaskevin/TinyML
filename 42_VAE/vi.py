# vi.py
"""
Variational-inference tools for Variational Autoencoder (VAE) models.

Contents
--------
- ``KLAnnealer``               : KL-weight schedules (constant, linear,
                                 cyclical, sigmoid) to mitigate posterior
                                 collapse.
- ``log_likelihood``           : log p(x | z) for the supported likelihoods.
- ``importance_weighted_bound``: Importance-weighted (IWAE) lower bound on
                                 log p(x), tighter than the standard ELBO.
- ``active_units``             : Number of active latent dimensions
                                 (Burda et al., 2016).
- ``per_dimension_kl``         : Average KL contributed by each latent
                                 dimension.

Background
----------
Training a VAE maximizes a lower bound on the marginal log-likelihood:

    log p(x)  >=  ELBO(x)  =  E_q[log p(x|z)] - KL(q(z|x) || p(z))

Two practical diagnostics matter at least as much as the loss value itself.

1. **Posterior collapse.**  A powerful decoder can learn to ignore z, in which
   case q(z|x) = p(z) for some dimensions, their KL is zero, and they carry no
   information.  KL annealing (Bowman et al., 2016; Fu et al., 2019) starts
   training with a small KL weight and increases it gradually, so that the
   encoder first learns to use the latent code.

2. **Bound tightness.**  The IWAE bound (Burda et al., 2016) averages K
   importance weights inside the logarithm,

       L_K = E[ log (1/K) sum_k p(x, z_k) / q(z_k | x) ],

   and satisfies  ELBO = L_1 <= L_K <= log p(x).  It is used here for
   evaluation, not for training.

References
----------
Bowman, S. R., et al. (2016). Generating Sentences from a Continuous Space.
    *CoNLL 2016*.
Fu, H., et al. (2019). Cyclical Annealing Schedule: A Simple Approach to
    Mitigating KL Vanishing. *NAACL 2019*.
Burda, Y., Grosse, R., & Salakhutdinov, R. (2016). Importance Weighted
    Autoencoders. *ICLR 2016*.
"""

import math
from typing import Tuple

import numpy as np
import torch


# ---------------------------------------------------------------------------
# KL annealing
# ---------------------------------------------------------------------------

class KLAnnealer:
    """
    Schedule for the KL weight beta(t).

    Supported schedules
    -------------------
    constant
        beta(t) = beta_max.
    linear
        beta(t) = beta_max * min(1, t / warmup_epochs).
    sigmoid
        beta(t) = beta_max * sigmoid(12 * (min(1, t / warmup_epochs) - 0.5)).
        A smooth S-shaped ramp.
    cyclical
        The training run is divided into ``n_cycles`` cycles.  Inside each
        cycle beta increases linearly from 0 to beta_max over the first
        ``ratio`` fraction of the cycle and stays at beta_max for the rest.

    Args:
        schedule      : Schedule name (default: ``'linear'``).
        beta_max      : Final KL weight (default: ``1.0``).
        n_epochs      : Total number of training epochs (needed by
                        ``'cyclical'``).
        warmup_epochs : Length of the ramp for ``'linear'`` / ``'sigmoid'``
                        (default: ``n_epochs // 4``).
        n_cycles      : Number of cycles for ``'cyclical'`` (default: ``4``).
        ratio         : Fraction of each cycle used for the ramp (default:
                        ``0.5``).

    Raises:
        ValueError: if *schedule* is not recognized.
    """

    SCHEDULES = ('constant', 'linear', 'sigmoid', 'cyclical')

    def __init__(
        self,
        schedule:      str   = 'linear',
        beta_max:      float = 1.0,
        n_epochs:      int   = 100,
        warmup_epochs: int   = None,
        n_cycles:      int   = 4,
        ratio:         float = 0.5,
    ) -> None:
        key = schedule.lower()
        if key not in self.SCHEDULES:
            raise ValueError(
                f"Unknown schedule '{schedule}'. Available: {list(self.SCHEDULES)}"
            )
        self.schedule      = key
        self.beta_max      = beta_max
        self.n_epochs      = max(int(n_epochs), 1)
        self.warmup_epochs = max(int(warmup_epochs if warmup_epochs is not None
                                     else self.n_epochs // 4), 1)
        self.n_cycles      = max(int(n_cycles), 1)
        self.ratio         = ratio

    def __call__(self, epoch: int) -> float:
        """
        Return beta for a 0-based epoch index.

        Args:
            epoch : Current epoch (0-based).

        Returns:
            KL weight in ``[0, beta_max]``.
        """
        if self.schedule == 'constant':
            return float(self.beta_max)

        if self.schedule == 'linear':
            return float(self.beta_max * min(1.0, epoch / self.warmup_epochs))

        if self.schedule == 'sigmoid':
            t = min(1.0, epoch / self.warmup_epochs)
            return float(self.beta_max / (1.0 + math.exp(-12.0 * (t - 0.5))))

        # cyclical
        period = max(self.n_epochs / self.n_cycles, 1.0)
        tau    = (epoch % period) / period
        return float(self.beta_max * min(1.0, tau / max(self.ratio, 1e-8)))


# ---------------------------------------------------------------------------
# Likelihood
# ---------------------------------------------------------------------------

def log_likelihood(
    x:     torch.Tensor,
    x_hat: torch.Tensor,
    kind:  str   = 'mse',
    sigma: float = math.sqrt(0.5),
) -> torch.Tensor:
    """
    Per-sample log p(x | z), summed over features.

    Args:
        x, x_hat : Data and reconstruction of shape ``(batch, input_dim)``.
        kind     : ``'mse'`` (Gaussian with fixed std *sigma*), ``'bce'``
                   (Bernoulli), or ``'mae'`` (Laplace with unit scale).
        sigma    : Gaussian standard deviation.  The default
                   ``sqrt(0.5)`` makes ``-log p`` equal to the training MSE
                   term up to an additive constant.

    Returns:
        Tensor of shape ``(batch,)``.

    Raises:
        ValueError: if *kind* is not supported.
    """
    key = kind.lower()
    d   = x.shape[-1]
    if key == 'mse':
        return (
            -0.5 * ((x - x_hat) / sigma).pow(2).sum(dim=-1)
            - d * (math.log(sigma) + 0.5 * math.log(2.0 * math.pi))
        )
    if key == 'bce':
        p = x_hat.clamp(1e-7, 1.0 - 1e-7)
        return (x * torch.log(p) + (1.0 - x) * torch.log(1.0 - p)).sum(dim=-1)
    if key == 'mae':
        return -(x - x_hat).abs().sum(dim=-1) - d * math.log(2.0)
    raise ValueError(f"Unsupported likelihood '{kind}'. Use 'mse', 'bce' or 'mae'.")


# ---------------------------------------------------------------------------
# Importance-weighted bound
# ---------------------------------------------------------------------------

@torch.no_grad()
def importance_weighted_bound(
    model,
    x:         torch.Tensor,
    k:         int   = 50,
    likelihood: str  = 'mse',
    sigma:     float = math.sqrt(0.5),
) -> torch.Tensor:
    """
    Importance-weighted lower bound on log p(x) with *k* samples.

        L_k(x) = log (1/k) sum_i exp( log p(x|z_i) + log p(z_i) - log q(z_i|x) )

    Args:
        model      : Trained ``VAEModel``.
        x          : Data of shape ``(batch, input_dim)``.
        k          : Number of importance samples (default: ``50``).  ``k = 1``
                     recovers a single-sample ELBO estimate.
        likelihood : ``'mse'``, ``'bce'`` or ``'mae'``.
        sigma      : Gaussian std for the ``'mse'`` likelihood.

    Returns:
        Tensor of shape ``(batch,)`` with the per-sample bound (in nats).
    """
    was_training = model.training
    model.eval()
    mu, logvar = model.encode(x)
    std        = torch.exp(0.5 * logvar)
    log_ws     = []

    for _ in range(k):
        eps   = torch.randn_like(std)
        z     = mu + std * eps
        x_hat = model.decode(z)

        log_px_z = log_likelihood(x, x_hat, likelihood, sigma)
        log_pz   = -0.5 * (z.pow(2) + math.log(2.0 * math.pi)).sum(dim=-1)
        log_qz   = (-0.5 * (eps.pow(2) + math.log(2.0 * math.pi) + logvar)).sum(dim=-1)
        log_ws.append(log_px_z + log_pz - log_qz)

    log_w = torch.stack(log_ws, dim=0)                      # (k, batch)
    model.train(was_training)
    return torch.logsumexp(log_w, dim=0) - math.log(k)


# ---------------------------------------------------------------------------
# Latent-space diagnostics
# ---------------------------------------------------------------------------

@torch.no_grad()
def per_dimension_kl(model, X: torch.Tensor) -> np.ndarray:
    """
    Average KL divergence contributed by each latent dimension.

    A dimension with KL close to zero is not being used by the model
    (posterior collapse).

    Args:
        model : Trained ``VAEModel``.
        X     : Data of shape ``(N, input_dim)``.

    Returns:
        NumPy array of shape ``(latent_dim,)``.
    """
    from losses import kl_per_dim
    was_training = model.training
    model.eval()
    mu, logvar = model.encode(X)
    model.train(was_training)
    return kl_per_dim(mu, logvar).cpu().numpy()


@torch.no_grad()
def active_units(
    model,
    X:         torch.Tensor,
    threshold: float = 0.01,
) -> Tuple[int, np.ndarray]:
    """
    Count active latent units (Burda et al., 2016).

    A latent dimension d is *active* if the variance across the data of the
    posterior mean, Var_x[ mu_d(x) ], exceeds *threshold*.  Inactive
    dimensions encode the same value for every input and carry no information.

    Args:
        model     : Trained ``VAEModel``.
        X         : Data of shape ``(N, input_dim)``.
        threshold : Variance threshold (default: ``0.01``).

    Returns:
        Tuple ``(n_active, variances)`` where ``variances`` has shape
        ``(latent_dim,)``.
    """
    was_training = model.training
    model.eval()
    mu, _ = model.encode(X)
    model.train(was_training)
    var = mu.var(dim=0).cpu().numpy()
    return int((var > threshold).sum()), var
