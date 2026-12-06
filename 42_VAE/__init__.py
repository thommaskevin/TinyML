# vae/__init__.py
"""
TinyML -- Variational Autoencoder (VAE)
========================================
A modular framework for training, evaluating, and deploying Variational
Autoencoders on microcontrollers (Arduino / ESP32).

Public API
----------
from model         import VAEModel
from layers        import DenseLayer, GaussianLatentHead, Reparameterize
from losses        import compute_loss, LOSS_NAMES
from vi            import KLAnnealer, importance_weighted_bound, active_units
from utils         import train_model, export_to_json, plot_latent_space, ...
from cpp_generator import generate_ino
"""
