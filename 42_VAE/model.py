# model.py
"""
Variational Autoencoder (VAE) model.

Contents
--------
- VAEModel : Fully-connected VAE with a configurable encoder, a diagonal
             Gaussian latent space, and a configurable decoder.

Architecture
------------
    x  ->  Encoder (DenseLayer x L)  ->  GaussianLatentHead  ->  (mu, logvar)
                                                                     |
                                                  z = mu + sigma * eps  (training)
                                                  z = mu                (inference)
                                                                     |
    x_hat  <-  Output layer  <-  Decoder (DenseLayer x M)  <---------+

The encoder maps the input to the parameters of q(z | x).  The decoder maps a
latent code back to the data space.  The final decoder layer is created
automatically: it has ``input_dim`` outputs and uses ``output_activation``
(``'sigmoid'`` for data in [0, 1] with a BCE/MSE likelihood, ``'linear'``
for unbounded data).

Configuration format
--------------------
``encoder_layers`` and ``decoder_layers`` are lists of dicts, one per hidden
layer:

.. code-block:: python

    [
        {'out_features': 128, 'activation': 'relu'},
        {'out_features': 64,  'activation': 'relu', 'dropout': 0.1},
    ]

Required keys:

- ``out_features`` : Width of the layer.

Optional keys:

- ``activation`` : Activation name (default: ``'relu'``).
- ``bias``       : Whether to use a bias term (default: ``True``).
- ``dropout``    : Dropout probability during training (default: ``0.0``).

``in_features`` is inferred automatically from the previous layer.

Input / output shapes
---------------------
- ``forward(x)`` : x ``(batch, input_dim)`` ->
                   ``(x_hat, mu, logvar, z)`` with shapes
                   ``(batch, input_dim)``, ``(batch, latent_dim)`` (x3).
- ``encode(x)``  : ``(mu, logvar)``.
- ``decode(z)``  : ``(batch, input_dim)``.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from layers import DenseLayer, GaussianLatentHead, Reparameterize


class VAEModel(nn.Module):
    """
    Fully-connected Variational Autoencoder.

    Args
    ----
    input_dim         : Dimensionality of the data.
    latent_dim        : Dimensionality of the latent space.
    encoder_layers    : List of dicts configuring the encoder hidden layers.
                        May be empty (the latent head then reads the input
                        directly).
    decoder_layers    : List of dicts configuring the decoder hidden layers.
                        May be empty (the output layer then reads ``z``).
    output_activation : Activation of the final decoder layer
                        (default: ``'sigmoid'``).
    logvar_range      : ``(min, max)`` clamp for the posterior log-variance.

    Example
    -------
    .. code-block:: python

        model = VAEModel(
            input_dim=64, latent_dim=2,
            encoder_layers=[{'out_features': 128, 'activation': 'relu'}],
            decoder_layers=[{'out_features': 128, 'activation': 'relu'}],
            output_activation='sigmoid',
        )
        x_hat, mu, logvar, z = model(torch.rand(32, 64))
    """

    def __init__(
        self,
        input_dim:         int,
        latent_dim:        int,
        encoder_layers:    Optional[List[dict]] = None,
        decoder_layers:    Optional[List[dict]] = None,
        output_activation: str = 'sigmoid',
        logvar_range:      Tuple[float, float] = (-10.0, 10.0),
    ) -> None:
        super().__init__()
        if input_dim < 1 or latent_dim < 1:
            raise ValueError("'input_dim' and 'latent_dim' must be >= 1.")

        encoder_layers = list(encoder_layers or [])
        decoder_layers = list(decoder_layers or [])

        self.input_dim         = input_dim
        self.latent_dim        = latent_dim
        self.output_activation = output_activation.lower()

        # ----- Encoder -----
        self.encoder = nn.ModuleList()
        prev = input_dim
        for cfg in encoder_layers:
            self.encoder.append(DenseLayer(
                in_features=prev,
                out_features=cfg['out_features'],
                activation=cfg.get('activation', 'relu'),
                bias=cfg.get('bias', True),
                dropout=cfg.get('dropout', 0.0),
            ))
            prev = cfg['out_features']

        self.latent_head = GaussianLatentHead(
            prev, latent_dim,
            logvar_min=logvar_range[0], logvar_max=logvar_range[1],
        )
        self.reparam = Reparameterize()

        # ----- Decoder (hidden layers + output layer) -----
        self.decoder = nn.ModuleList()
        prev = latent_dim
        for cfg in decoder_layers:
            self.decoder.append(DenseLayer(
                in_features=prev,
                out_features=cfg['out_features'],
                activation=cfg.get('activation', 'relu'),
                bias=cfg.get('bias', True),
                dropout=cfg.get('dropout', 0.0),
            ))
            prev = cfg['out_features']

        self.decoder.append(DenseLayer(
            in_features=prev,
            out_features=input_dim,
            activation=self.output_activation,
            bias=True,
            dropout=0.0,
        ))

        # Stored for serialization
        self.encoder_configs = encoder_layers
        self.decoder_configs = decoder_layers

    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute the parameters of the approximate posterior q(z | x).

        Args:
            x : Input tensor of shape ``(batch, input_dim)``.

        Returns:
            Tuple ``(mu, logvar)``, each of shape ``(batch, latent_dim)``.
        """
        h = x
        for layer in self.encoder:
            h = layer(h)
        return self.latent_head(h)

    # ------------------------------------------------------------------
    def reparameterize(
        self,
        mu:            torch.Tensor,
        logvar:        torch.Tensor,
        deterministic: bool = False,
    ) -> torch.Tensor:
        """Sample z with the reparameterization trick (or return mu)."""
        return self.reparam(mu, logvar, deterministic=deterministic)

    # ------------------------------------------------------------------
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Map latent codes to the data space.

        Args:
            z : Latent tensor of shape ``(batch, latent_dim)``.

        Returns:
            Reconstruction of shape ``(batch, input_dim)``.
        """
        h = z
        for layer in self.decoder:
            h = layer(h)
        return h

    # ------------------------------------------------------------------
    def forward(
        self,
        x:             torch.Tensor,
        deterministic: bool = False,
    ):
        """
        Full forward pass.

        Args:
            x             : Input tensor of shape ``(batch, input_dim)``.
            deterministic : If ``True``, decode ``mu`` instead of a sample.

        Returns:
            Tuple ``(x_hat, mu, logvar, z)``.
        """
        mu, logvar = self.encode(x)
        z          = self.reparameterize(mu, logvar, deterministic)
        x_hat      = self.decode(z)
        return x_hat, mu, logvar, z

    # ------------------------------------------------------------------
    @torch.no_grad()
    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic reconstruction: decode the posterior mean."""
        was_training = self.training
        self.eval()
        mu, _ = self.encode(x)
        out   = self.decode(mu)
        self.train(was_training)
        return out

    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample(self, n: int, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Generate *n* new observations by decoding draws from the prior N(0, I).

        Returns:
            Tensor of shape ``(n, input_dim)``.
        """
        was_training = self.training
        self.eval()
        device = device or next(self.parameters()).device
        z   = torch.randn(n, self.latent_dim, device=device)
        out = self.decode(z)
        self.train(was_training)
        return out

    # ------------------------------------------------------------------
    @torch.no_grad()
    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Per-sample mean squared reconstruction error of the deterministic
        reconstruction.  This is the anomaly score computed on-device.

        Returns:
            Tensor of shape ``(batch,)``.
        """
        x_hat = self.reconstruct(x)
        return (x - x_hat).pow(2).mean(dim=-1)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def interpolate(
        self,
        x_a:   torch.Tensor,
        x_b:   torch.Tensor,
        steps: int = 10,
    ) -> torch.Tensor:
        """
        Linearly interpolate between the posterior means of two inputs and
        decode the path.

        Args:
            x_a, x_b : Single inputs of shape ``(input_dim,)`` or
                       ``(1, input_dim)``.
            steps    : Number of points along the path (default: ``10``).

        Returns:
            Tensor of shape ``(steps, input_dim)``.
        """
        was_training = self.training
        self.eval()
        mu_a, _ = self.encode(x_a.reshape(1, -1))
        mu_b, _ = self.encode(x_b.reshape(1, -1))
        ts  = torch.linspace(0.0, 1.0, steps, device=mu_a.device).unsqueeze(1)
        z   = (1.0 - ts) * mu_a + ts * mu_b
        out = self.decode(z)
        self.train(was_training)
        return out

    # ------------------------------------------------------------------
    def count_parameters(self) -> int:
        """Return the total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
