# layers.py
"""
Layer definitions for the Variational Autoencoder (VAE) framework.

Contents
--------
- Activation functions (with registry and factory helper)
- DenseLayer         : fully-connected layer with optional activation/dropout
- GaussianLatentHead : maps a hidden representation to the mean and log-variance
                       of a diagonal Gaussian posterior q(z | x)
- Reparameterize     : differentiable sampling layer implementing the
                       reparameterization trick

Background
----------
A Variational Autoencoder (Kingma & Welling, 2014) is a latent-variable
generative model.  It assumes that each observation x is generated from a
low-dimensional latent variable z through the process

    z ~ p(z) = N(0, I),        x ~ p_theta(x | z)

Exact posterior inference p(z | x) is intractable, so the VAE introduces an
*encoder* network that outputs the parameters of an approximate posterior

    q_phi(z | x) = N(z; mu_phi(x), diag(sigma_phi^2(x)))

and a *decoder* network that parameterizes p_theta(x | z).  Both networks are
trained jointly by maximizing the Evidence Lower BOund (ELBO):

    ELBO(x) = E_{q(z|x)}[ log p(x | z) ]  -  KL( q(z | x) || p(z) )

Sampling from q(z | x) is not differentiable with respect to the encoder
parameters.  The *reparameterization trick* rewrites the sample as a
deterministic function of the parameters and an independent noise source,

    z = mu + sigma * eps,        eps ~ N(0, I)

so that gradients flow through mu and sigma by ordinary backpropagation.

References
----------
Kingma, D. P., & Welling, M. (2014).
    Auto-Encoding Variational Bayes. *ICLR 2014*.
Rezende, D. J., Mohamed, S., & Wierstra, D. (2014).
    Stochastic Backpropagation and Approximate Inference in Deep Generative
    Models. *ICML 2014*.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Activation Functions
# =============================================================================

class Tanh(nn.Module):
    """Hyperbolic tangent activation."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(x)


class Sigmoid(nn.Module):
    """Logistic sigmoid activation."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)


class ReLU(nn.Module):
    """Rectified Linear Unit activation."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x)


class Softmax(nn.Module):
    """Softmax activation along a specified dimension."""
    def __init__(self, dim: int = -1) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.softmax(x, dim=self.dim)


class LeakyReLU(nn.Module):
    """Leaky ReLU activation (negative slope fixed at 0.01 for export parity)."""
    def __init__(self, negative_slope: float = 0.01) -> None:
        super().__init__()
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(x, self.negative_slope)


class GELU(nn.Module):
    """Gaussian Error Linear Unit activation (tanh approximation)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate='tanh')


class Swish(nn.Module):
    """Swish (SiLU) activation: x * sigmoid(x)."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class Linear(nn.Module):
    """Identity (linear) activation -- no-op."""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


# Registry mapping lowercase name -> class
ACTIVATIONS: dict = {
    'tanh':       Tanh,
    'sigmoid':    Sigmoid,
    'relu':       ReLU,
    'softmax':    Softmax,
    'leaky_relu': LeakyReLU,
    'gelu':       GELU,
    'swish':      Swish,
    'linear':     Linear,
}


def get_activation(name: str, **kwargs) -> nn.Module:
    """
    Instantiate and return an activation module by name (case-insensitive).

    Args:
        name    : Activation name, e.g. ``'relu'``, ``'tanh'``, ``'sigmoid'``.
        **kwargs: Keyword arguments forwarded to the activation constructor.

    Returns:
        An ``nn.Module`` implementing the requested activation.

    Raises:
        ValueError: if *name* is not found in the registry.
    """
    key = name.lower()
    if key not in ACTIVATIONS:
        raise ValueError(
            f"Unknown activation '{name}'. "
            f"Available activations: {sorted(ACTIVATIONS.keys())}"
        )
    return ACTIVATIONS[key](**kwargs)


# =============================================================================
# Dense (hidden) Layer
# =============================================================================

class DenseLayer(nn.Module):
    """
    Fully-connected layer with an optional activation function.

        y = activation(W x + b)

    Args:
        in_features  : Number of input features.
        out_features : Number of output features.
        activation   : Activation function name (default: ``'relu'``).
        bias         : Whether to include a bias term (default: ``True``).
        dropout      : Dropout probability applied after the activation during
                       training.  ``0.0`` disables dropout (default).
    """

    def __init__(
        self,
        in_features:  int,
        out_features: int,
        activation:   str   = 'relu',
        bias:         bool  = True,
        dropout:      float = 0.0,
    ) -> None:
        super().__init__()
        self.in_features     = in_features
        self.out_features    = out_features
        self.activation_name = activation.lower()

        self.linear  = nn.Linear(in_features, out_features, bias=bias)
        self.act     = get_activation(self.activation_name)
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else None

        self._init_weights()

    def _init_weights(self) -> None:
        """Kaiming-uniform initialization for ReLU-family activations;
        Xavier-uniform otherwise."""
        if self.activation_name in ('relu', 'leaky_relu', 'gelu', 'swish'):
            nn.init.kaiming_uniform_(self.linear.weight, nonlinearity='relu')
        else:
            nn.init.xavier_uniform_(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : Input tensor of shape ``(batch, in_features)``.

        Returns:
            Output tensor of shape ``(batch, out_features)``.
        """
        out = self.act(self.linear(x))
        if self.dropout is not None:
            out = self.dropout(out)
        return out


# =============================================================================
# Gaussian Latent Head
# =============================================================================

class GaussianLatentHead(nn.Module):
    """
    Maps a hidden representation to the parameters of a diagonal Gaussian
    posterior q(z | x) = N(mu, diag(exp(logvar))).

    The network predicts the *log-variance* rather than the variance or the
    standard deviation.  This keeps the output unconstrained (any real number
    is a valid log-variance) and avoids a positivity constraint.  The value is
    clamped to ``[logvar_min, logvar_max]`` for numerical stability, which
    prevents ``exp(logvar)`` from overflowing or collapsing to zero.

    Args:
        in_features : Dimensionality of the hidden representation.
        latent_dim  : Dimensionality of the latent space.
        logvar_min  : Lower clamp for the log-variance (default: ``-10``).
        logvar_max  : Upper clamp for the log-variance (default: ``10``).
    """

    def __init__(
        self,
        in_features: int,
        latent_dim:  int,
        logvar_min:  float = -10.0,
        logvar_max:  float = 10.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.latent_dim  = latent_dim
        self.logvar_min  = logvar_min
        self.logvar_max  = logvar_max

        self.mu     = nn.Linear(in_features, latent_dim)
        self.logvar = nn.Linear(in_features, latent_dim)

        nn.init.xavier_uniform_(self.mu.weight)
        nn.init.zeros_(self.mu.bias)
        # Small initial weights keep the initial posterior close to N(mu, 1)
        nn.init.xavier_uniform_(self.logvar.weight, gain=0.1)
        nn.init.zeros_(self.logvar.bias)

    def forward(self, h: torch.Tensor):
        """
        Args:
            h : Hidden representation of shape ``(batch, in_features)``.

        Returns:
            Tuple ``(mu, logvar)``, each of shape ``(batch, latent_dim)``.
        """
        mu     = self.mu(h)
        logvar = self.logvar(h).clamp(self.logvar_min, self.logvar_max)
        return mu, logvar


# =============================================================================
# Reparameterization Layer
# =============================================================================

class Reparameterize(nn.Module):
    """
    Differentiable sampling from N(mu, diag(exp(logvar))).

    Implements the reparameterization trick:

        z = mu + exp(0.5 * logvar) * eps,      eps ~ N(0, I)

    The noise eps does not depend on any learnable parameter, so the gradient
    of z with respect to mu is 1 and with respect to logvar is
    0.5 * exp(0.5 * logvar) * eps.
    """

    def forward(
        self,
        mu:            torch.Tensor,
        logvar:        torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """
        Args:
            mu            : Posterior mean of shape ``(batch, latent_dim)``.
            logvar        : Posterior log-variance of the same shape.
            deterministic : If ``True``, return ``mu`` without sampling
                            (used at inference time and on-device).

        Returns:
            Latent sample ``z`` of shape ``(batch, latent_dim)``.
        """
        if deterministic:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
