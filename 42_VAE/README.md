# TinyML — Variational Autoencoder (VAE)

_From probabilistic latent representations to edge deployment_

**Social media:**

👨🏽‍💻 Github: [thommaskevin/TinyML](https://github.com/thommaskevin/TinyML)

👷🏾 Linkedin: [Thommas Kevin](https://www.linkedin.com/in/thommas-kevin-ab9810166/)

📽 Youtube: [Thommas Kevin](https://www.youtube.com/channel/UC7uazGXaMIE6MNkHg4ll9oA)

🧑‍🎓 Scholar: [Thommas K. S. Flores](https://scholar.google.com/citations?user=MqWV8JIAAAAJ&hl=pt-PT&authuser=2)

:pencil2: CV Lattes CNPq: [Thommas Kevin Sales Flores](http://lattes.cnpq.br/0630479458408181)


![Figure 0](./figures/fig00.png)



## SUMMARY

1 — Introduction

&nbsp;&nbsp;1.1 — From Autoencoders to Generative Latent-Variable Models

&nbsp;&nbsp;1.2 — The Probabilistic Model and Intractable Inference

&nbsp;&nbsp;1.3 — Why a VAE Fits TinyML

2 — Mathematical Foundations

&nbsp;&nbsp;2.1 — The Evidence Lower Bound (ELBO)

&nbsp;&nbsp;2.2 — The Gaussian Encoder and the Closed-Form KL Divergence

&nbsp;&nbsp;2.3 — The Reparameterization Trick

&nbsp;&nbsp;2.4 — Reconstruction Likelihoods

&nbsp;&nbsp;2.5 — The Beta-VAE and the Rate-Distortion View

&nbsp;&nbsp;2.6 — Posterior Collapse, KL Annealing, and Free Bits

&nbsp;&nbsp;2.7 — InfoVAE and the MMD Regularizer

&nbsp;&nbsp;2.8 — Diagnostics: Active Units and the Importance-Weighted Bound

&nbsp;&nbsp;2.9 — Anomaly Detection with a VAE

&nbsp;&nbsp;2.10 — Numerical Walkthrough

3 — TinyML Implementation

&nbsp;&nbsp;3.1 — Deployment Model: What Runs on the Device

&nbsp;&nbsp;3.2 — Memory and Compute Budget

&nbsp;&nbsp;3.3 — Jupyter Notebooks

&nbsp;&nbsp;3.4 — Arduino Code



## 1 — Introduction

The Variational Autoencoder (VAE), introduced by Kingma and Welling (2014) and, independently, by Rezende, Mohamed, and Wierstra (2014), is a generative latent-variable model trained with stochastic gradient descent. It couples two neural networks: an **encoder** that maps an observation $x$ to a probability distribution over a low-dimensional latent variable $z$, and a **decoder** that maps a latent code back to the data space. Unlike a conventional autoencoder, which learns a deterministic point in latent space for each input, a VAE learns a *distribution*, and it is trained so that these distributions stay close to a simple prior. The consequence is a latent space that is smooth and well-organized: nearby codes decode to similar observations, and any code drawn from the prior decodes to a plausible one *(Figure 01)*.

This tutorial develops the mathematics of the VAE from the variational lower bound, through the reparameterization trick and the closed-form KL divergence, to the practical issues that dominate real use: the trade-off between reconstruction and regularization (the beta-VAE), the failure mode known as posterior collapse, and the remedies for it (KL annealing, free bits, and InfoVAE). The final section explains how a trained VAE reduces to a handful of dense layers on a microcontroller and how to budget flash, SRAM, and compute.



![Figure 1](./figures/fig01.png)
*Figure 01 — The VAE as an encoder-decoder pair with a probabilistic bottleneck. The encoder maps an input x to the mean μ and log-variance log σ² of a diagonal Gaussian q(z|x). A latent code z is drawn from this distribution (training) or set to μ (inference), and the decoder maps z to a reconstruction x̂. A KL term keeps q(z|x) close to the prior N(0, I).*



### 1.1 — From Autoencoders to Generative Latent-Variable Models

A standard autoencoder minimizes the reconstruction error of a deterministic bottleneck:

$$
\min_{\phi, \theta} \;\; \frac{1}{N} \sum_{i=1}^{N} \bigl\| x_i - g_\theta\bigl(f_\phi(x_i)\bigr) \bigr\|^2
$$

where $f_\phi$ is the encoder and $g_\theta$ the decoder. This learns an effective compression, but the resulting latent space has no guaranteed structure. Regions between the codes of training points may decode to meaningless outputs, and there is no principled way to *generate* new data: one does not know which codes are valid.

A VAE fixes this by imposing a probabilistic model. It assumes that each observation was produced by first drawing a latent variable from a known prior and then drawing the observation from a distribution conditioned on it. The encoder and decoder become the inference and generative halves of that model, and the training objective becomes a lower bound on the data likelihood *(Figure 02)*.



![Figure 2](./figures/fig02.png)
*Figure 02 — Latent spaces of a deterministic autoencoder and a VAE. Left: an autoencoder places each input at an isolated point; the space between clusters is unconstrained and decodes to arbitrary outputs. Right: a VAE encodes each input as a region (an ellipse showing the posterior covariance) and regularizes all regions toward the prior N(0, I), producing a continuous, overlapping layout in which interpolation and sampling are meaningful.*



### 1.2 — The Probabilistic Model and Intractable Inference

The generative model is

$$
z \sim p(z) = \mathcal{N}(0, I), \qquad x \sim p_\theta(x \mid z)
$$

where $p_\theta(x \mid z)$ is parameterized by the decoder. Learning requires maximizing the marginal likelihood

$$
p_\theta(x) = \int p_\theta(x \mid z)\, p(z)\, dz
$$

and inference requires the posterior $p_\theta(z \mid x) = p_\theta(x \mid z)\, p(z) / p_\theta(x)$. Both involve the integral above, which has no closed form when the decoder is a neural network, and it cannot be approximated by sampling from the prior in any useful number of samples, because for most $z$ the likelihood $p_\theta(x \mid z)$ is negligible.

The VAE sidesteps the intractable posterior by introducing an *approximate* posterior $q_\phi(z \mid x)$ — the encoder — and optimizing a bound that involves only quantities that can be computed and differentiated.



### 1.3 — Why a VAE Fits TinyML

Three properties make the VAE attractive for microcontrollers.

**Deterministic, tiny inference.** The stochastic machinery (the variance head and the noise source) exists only for training. At inference the encoder returns the posterior mean $\mu(x)$, and the decoder is a plain feed-forward network. The generated Arduino code therefore contains only dense layers and simple activations — no random numbers (except when generating), no matrix inversions, no dynamic memory.

**Three useful on-device tasks from one model.** The same trained network supports (i) *anomaly detection*, by thresholding the reconstruction error of an input window; (ii) *feature extraction*, by transmitting or classifying the low-dimensional code $\mu(x)$ instead of the raw signal; and (iii) *generation*, by decoding a sample from the prior.

**Unsupervised training.** Anomaly detection with a VAE requires only normal data. In many embedded settings (machine health, sensor faults, intrusion detection) anomalies are rare, diverse, and unlabeled, which is exactly the regime where a model of normality is most useful.



## 2 — Mathematical Foundations

### 2.1 — The Evidence Lower Bound (ELBO)

For any distribution $q_\phi(z \mid x)$, the log-likelihood decomposes as

$$
\log p_\theta(x) \;=\; \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\!\left[\log p_\theta(x \mid z)\right]
- \mathrm{KL}\bigl(q_\phi(z \mid x) \,\|\, p(z)\bigr)}_{\mathrm{ELBO}(x)}
\;+\; \mathrm{KL}\bigl(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x)\bigr)
$$

Because the last KL divergence is non-negative, the first two terms form a lower bound on $\log p_\theta(x)$, the *evidence lower bound*:

$$
\log p_\theta(x) \;\geq\; \mathrm{ELBO}(x) \;=\; \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\!\left[\log p_\theta(x \mid z)\right]}_{\text{reconstruction}}
\;-\; \underbrace{\mathrm{KL}\bigl(q_\phi(z \mid x) \,\|\, p(z)\bigr)}_{\text{regularization}}
$$

The bound is tight exactly when $q_\phi(z \mid x) = p_\theta(z \mid x)$. Maximizing the ELBO with respect to both $\phi$ and $\theta$ therefore does two things at once: it increases the likelihood of the data, and it pushes the encoder toward the true posterior. The training loss is the negative ELBO, averaged over the data:

$$
\mathcal{L}(\theta, \phi) \;=\; \frac{1}{N} \sum_{i=1}^{N}
\Bigl[ -\mathbb{E}_{q_\phi(z \mid x_i)}\log p_\theta(x_i \mid z)
\;+\; \mathrm{KL}\bigl(q_\phi(z \mid x_i) \,\|\, p(z)\bigr) \Bigr]
$$

The two terms pull in opposite directions. The reconstruction term rewards codes that carry enough information to rebuild the input; the KL term rewards codes that carry *little* information, because it penalizes any departure of the posterior from the uninformative prior *(Figure 03)*.



![Figure 3](./figures/fig03.png)
*Figure 03 — The two competing terms of the ELBO. The reconstruction term (blue) is minimized by posteriors that are narrow and well separated, because each input must be identifiable from its code. The KL term (orange) is minimized when every posterior equals the prior. The trained model sits at the compromise between them; the weight β (Section 2.5) moves that compromise.*



### 2.2 — The Gaussian Encoder and the Closed-Form KL Divergence

The encoder outputs the parameters of a diagonal Gaussian:

$$
q_\phi(z \mid x) = \mathcal{N}\bigl(z;\, \mu_\phi(x),\, \mathrm{diag}(\sigma_\phi^2(x))\bigr)
$$

The network predicts the **log-variance** $\log \sigma^2$ rather than $\sigma$ or $\sigma^2$. This keeps the output unconstrained — every real number is a valid log-variance — and so avoids a positivity constraint. The implementation clamps it to $[-10, 10]$ so that $\exp(\log\sigma^2)$ can neither overflow nor collapse to zero.

With a standard normal prior, the KL divergence between two Gaussians has a closed form, so it needs no sampling. For each latent dimension $d$:

$$
\mathrm{KL}_d \;=\; \tfrac{1}{2}\left(\mu_d^2 + \sigma_d^2 - 1 - \log \sigma_d^2\right)
\;=\; -\tfrac{1}{2}\left(1 + \log\sigma_d^2 - \mu_d^2 - \sigma_d^2\right)
$$

and, since the dimensions are independent,

$$
\mathrm{KL}\bigl(q_\phi(z \mid x) \,\|\, p(z)\bigr) = \sum_{d=1}^{D_z} \mathrm{KL}_d
$$

Each term is non-negative and equals zero only when $\mu_d = 0$ and $\sigma_d = 1$, i.e. when that dimension of the posterior is identical to the prior. The gradients are simple: $\partial\,\mathrm{KL}_d/\partial\mu_d = \mu_d$ and $\partial\,\mathrm{KL}_d \partial\log\sigma_d^2 = \tfrac{1}{2}(\sigma_d^2 - 1)$. The first pulls the mean toward zero; the second pulls the variance toward one.

In the code, `kl_divergence` returns the sum over dimensions averaged over the batch, and `kl_per_dim` returns the per-dimension average that the diagnostics in Section 2.8 use.



### 2.3 — The Reparameterization Trick

The reconstruction term is an expectation over $q_\phi(z \mid x)$, which depends on $\phi$. Estimating it by sampling $z \sim q_\phi(z \mid x)$ and calling `backward()` fails, because sampling is not a differentiable operation: the gradient cannot flow through the random draw to the encoder.

The reparameterization trick moves the randomness out of the computation graph. Instead of sampling $z$ directly, sample a noise variable from a fixed distribution and transform it deterministically:

$$
z = \mu_\phi(x) + \sigma_\phi(x) \odot \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I)
$$

Now $z$ is a deterministic, differentiable function of $\phi$ and of an independent noise source, so the expectation can be estimated with a single sample and differentiated by ordinary backpropagation. With $\sigma = \exp(\tfrac{1}{2}\log\sigma^2)$:

$$
\frac{\partial z}{\partial \mu} = 1, \qquad
\frac{\partial z}{\partial \log\sigma^2} = \tfrac{1}{2}\,\sigma\,\varepsilon
$$

The estimator has low variance in practice, which is why a single sample per data point (one per mini-batch element) suffices for training *(Figure 04)*.



![Figure 4](./figures/fig04.png)
*Figure 04 — The reparameterization trick as a computation graph. Left: sampling z directly from q(z|x) places a stochastic node between the encoder and the loss, blocking gradients. Right: z = μ + σ ⊙ ε makes the randomness an external input ε; gradients flow from the loss through z to μ and σ and then into the encoder weights.*



### 2.4 — Reconstruction Likelihoods

The reconstruction term $-\log p_\theta(x \mid z)$ depends on the assumed noise model. This framework supports four, each summed over features and averaged over the batch.

**Gaussian (`mse`).** With a fixed variance $s^2$,

$$
-\log p(x \mid z) = \frac{\|x - \hat{x}\|^2}{2 s^2} + \text{const.}
$$

The implementation uses $\|x - \hat{x}\|^2$, which corresponds to $s^2 = 1/2$. This choice matters: the variance sets the *relative weight* of reconstruction and KL. Writing the loss as $\|x - \hat{x}\|^2/(2s^2) + \mathrm{KL}$ and multiplying through by $2s^2$ gives $\|x - \hat{x}\|^2 + 2s^2\,\mathrm{KL}$, which is a beta-VAE with $\beta = 2s^2$. Choosing a smaller noise variance is therefore equivalent to using $\beta < 1$.

**Bernoulli (`bce`).** For data in $[0, 1]$ and a sigmoid output,

$$
-\log p(x \mid z) = -\sum_j \bigl[x_j \log \hat{x}_j + (1 - x_j)\log(1 - \hat{x}_j)\bigr]
$$

This is the usual choice for normalized images. With a sigmoid output, its gradient with respect to the pre-activation is simply $\hat{x}_j - x_j$, which does not vanish when the sigmoid saturates, unlike the gradient of the MSE.

**Laplace (`mae`)** and **Huber (`huber`)** replace the quadratic penalty with an absolute or smooth-L1 penalty, which is more robust to outliers in the inputs.

For anomaly detection the mean squared error of the *deterministic* reconstruction is the score computed on the device (Section 2.9).



### 2.5 — The Beta-VAE and the Rate-Distortion View

Higgins et al. (2017) introduced a weight $\beta$ on the KL term:

$$
\mathcal{L}_\beta = \underbrace{-\mathbb{E}_q\log p_\theta(x \mid z)}_{\text{distortion } D}
\;+\; \beta\, \underbrace{\mathrm{KL}\bigl(q_\phi(z \mid x)\,\|\,p(z)\bigr)}_{\text{rate } R}
$$

The decomposition has an information-theoretic reading (Alemi et al., 2018). The *rate* $R$ is the average number of nats the encoder transmits about each input; it upper-bounds the mutual information between $x$ and $z$ under the encoder. The *distortion* $D$ measures how much is lost in reconstruction. The parameter $\beta$ selects a point on the rate-distortion curve:

- $\beta < 1$ favors reconstruction. The code carries more information, the reconstructions are sharper, and the latent space is less regularized.

- $\beta = 1$ is the standard ELBO.

- $\beta > 1$ favors a compact, regularized code. Reconstructions become less accurate, and the latent dimensions tend to be encouraged toward independence, which is the motivation for using $\beta > 1$ to learn disentangled factors (Higgins et al., 2017; Burgess et al., 2018).

The trade-off is not free: if $\beta$ is increased far enough, the cost of using a latent dimension exceeds its reconstruction benefit, and the optimizer turns the dimension off. The next section describes that failure mode *(Figure 05)*.



![Figure 5](./figures/fig05.png)
*Figure 05 — The rate-distortion plane. Each point is a model trained with a different β. Increasing β moves the model left (lower rate, i.e. lower KL) and up (higher distortion, i.e. higher reconstruction loss). Notebook Example 2 reproduces this plot for β ∈ {0.5, 1, 2, 4} on the Digits dataset.*



### 2.6 — Posterior Collapse, KL Annealing, and Free Bits

**Posterior collapse.** A latent dimension is *collapsed* when its posterior equals the prior for every input, so $\mathrm{KL}_d \approx 0$ and the dimension carries no information. This is a local optimum of the ELBO, not a bug in the code: if the decoder can model the data well enough without the latent code, or if the reconstruction gain from a dimension is smaller than its KL cost, switching the dimension off lowers the loss. Collapse is common when the decoder is powerful, when $\beta$ is large, and when the reconstruction signal is weak relative to the KL term (Lucas et al., 2019).

A collapsed model is easy to recognize: the KL is close to zero, the number of active units (Section 2.8) is zero, the decoder outputs nearly the same reconstruction for every input, and a classifier trained on the latent code performs no better than guessing the majority class. In our runs, the notebook (Examples 2 and 4) shows these symptoms, and it also shows that they depend on the loss and on $\beta$.

**KL annealing.** Bowman et al. (2016) start training with $\beta = 0$ and increase it gradually. While $\beta$ is small the encoder learns to use the latent code, because there is no penalty for doing so; as $\beta$ grows toward its target the posterior is regularized without the latent code being abandoned. `KLAnnealer` implements four schedules, with $t$ the epoch and $T_w$ the warm-up length:

$$
\beta_{\text{linear}}(t) = \beta_{\max}\,\min\!\left(1, \tfrac{t}{T_w}\right), \qquad
\beta_{\text{sigmoid}}(t) = \frac{\beta_{\max}}{1 + \exp\!\bigl(-12\,(\min(1, t/T_w) - \tfrac{1}{2})\bigr)}
$$

A *cyclical* schedule (Fu et al., 2019) repeats the ramp several times during training. Within each cycle $\beta$ rises linearly from 0 to $\beta_{\max}$ over the first fraction $r$ of the cycle and then stays constant, which gives the model repeated chances to re-use the latent code. A *constant* schedule is included as the baseline *(Figure 06)*.

**Free bits.** Instead of changing $\beta$ over time, free bits (Kingma et al., 2016) removes the incentive to collapse. Each latent dimension is allowed $\lambda$ nats of KL at no cost, and only the excess is penalized:

$$
\mathcal{L}_{\text{fb}} = -\mathbb{E}_q\log p_\theta(x \mid z) \;+\; \beta \sum_{d=1}^{D_z} \max\bigl(\mathrm{KL}_d,\; \lambda\bigr)
$$

Below the threshold the KL term has zero gradient, so the optimizer has no reason to push a dimension's KL toward zero. The implementation returns the true, un-clamped KL as the monitored quantity so that it stays comparable across losses.



![Figure 6](./figures/fig06.png)
*Figure 06 — KL annealing schedules for β_max = 1 over 100 epochs: constant, linear and sigmoid ramps (30-epoch warm-up), and a four-cycle cyclical schedule. Notebook Example 2 generates this plot.*



### 2.7 — InfoVAE and the MMD Regularizer

The per-sample KL term in the ELBO penalizes each posterior $q(z \mid x)$ individually. This can over-regularize: it favors posteriors that are wide and that overlap, even when a tighter aggregate match to the prior would suffice. InfoVAE (Zhao et al., 2019) separates the two concerns. It keeps a weight on the per-sample KL and adds a term that matches the *aggregate posterior* $q(z) = \mathbb{E}_{x}\,q_\phi(z \mid x)$ to the prior:

$$
\mathcal{L}_{\text{info}} = -\mathbb{E}_q\log p_\theta(x \mid z) \;+\; (1 - \alpha)\,\beta\,\mathrm{KL}\bigl(q(z \mid x)\,\|\,p(z)\bigr) \;+\; (\alpha + \lambda - 1)\,\mathrm{MMD}\bigl(q(z),\, p(z)\bigr)
$$

The Maximum Mean Discrepancy (Gretton et al., 2012) with a kernel $k$ is

$$
\mathrm{MMD}^2(q, p) = \mathbb{E}_{z, z' \sim q}[k(z, z')] + \mathbb{E}_{w, w' \sim p}[k(w, w')] - 2\,\mathbb{E}_{z \sim q,\, w \sim p}[k(z, w)]
$$

The implementation uses the Gaussian kernel

$$
k(a, b) = \exp\bigl(-\tfrac{1}{D_z}\cdot\tfrac{1}{D_z}\|a - b\|^2\bigr)
$$,


following the reference InfoVAE code, and estimates the three expectations from the mini-batch of posterior samples and an equal number of prior samples. Setting $\alpha = 0$ keeps the full per-sample KL and adds the MMD on top of it.



### 2.8 — Diagnostics: Active Units and the Importance-Weighted Bound

The loss value alone does not tell whether the latent code is being used, or how good the bound is. Two diagnostics are provided in `vi.py`.

**Active units** (Burda et al., 2016). A latent dimension $d$ is *active* if the posterior mean varies across the data:

$$
A_d = \mathrm{Var}_{x}\bigl[\mu_d(x)\bigr] > \epsilon, \qquad \epsilon = 0.01
$$

An inactive dimension encodes (nearly) the same value for every input. The number of active units is the primary indicator of collapse. It is complemented by the per-dimension KL, which shows how much information each dimension carries. The two measures can disagree near the threshold, because a small variance of $\mu_d$ implies a small, but not necessarily negligible, KL; the threshold is a convention, not a sharp boundary.

**Importance-weighted bound** (Burda et al., 2016). The ELBO is a loose bound whenever $q$ differs from the true posterior. Averaging $K$ importance weights inside the logarithm gives a tighter bound:

$$
\mathcal{L}_K(x) = \mathbb{E}\!\left[\log \frac{1}{K}\sum_{k=1}^{K} \frac{p_\theta(x, z_k)}{q_\phi(z_k \mid x)}\right], \qquad z_k \sim q_\phi(z \mid x)
$$

with $\mathrm{ELBO} = \mathcal{L}_1 \le \mathcal{L}_K \le \log p_\theta(x)$ in expectation. It is used here only for evaluation (`importance_weighted_bound`), not for training. For the Gaussian likelihood it is computed with the variance $s^2 = 1/2$ that corresponds to the training MSE, so that the bound and the loss refer to the same model.



### 2.9 — Anomaly Detection with a VAE

The VAE is trained on **normal** data only. It therefore learns the manifold on which normal inputs lie, and it reconstructs points on that manifold accurately. An anomalous input is, by definition, off the manifold: the encoder maps it to a code in the normal region, the decoder produces the *normal* signal closest to that code, and the reconstruction differs substantially from the input (An and Cho, 2015). The anomaly score is the mean squared error of the deterministic reconstruction:

$$
s(x) = \frac{1}{D}\left\| x - g_\theta\bigl(\mu_\phi(x)\bigr) \right\|^2, \qquad
\text{anomaly if } s(x) > \tau
$$

The threshold $\tau$ is chosen from the *training* data, for example as the 99th percentile of the scores of normal windows, so that no anomalous example is needed. The percentile directly sets the false-positive rate on data resembling the training set. The choice of $\beta$ matters: a small $\beta$ gives the model more capacity to reconstruct, which sharpens the contrast on normal inputs, but a model that reconstructs *too* well also reconstructs anomalies.

A limitation worth keeping in mind is that the score measures how well the model can reproduce an input, not how improbable the input is. Anomalies that happen to be easy to reconstruct — low-amplitude deviations, for example, which differ from normal by less than the noise level of the model — will score low. This is visible in the notebook (Example 3): the anomalies that fall below the threshold are the small ones *(Figure 07)*.



![Figure 7](./figures/fig07.png)
*Figure 07 — Reconstruction-error anomaly detection on sensor windows (notebook Example 3). Top: normal windows are reconstructed closely. Bottom: anomalous windows (a wrong frequency, a spike) are reconstructed as the nearest *normal* sinusoid, so the error is large. Right: the distribution of scores for normal and anomalous windows with the threshold chosen from the training data.*



### 2.10 — Numerical Walkthrough

We perform one complete forward pass and loss evaluation for a minimal VAE with $D = 2$ inputs, a 2-dimensional latent space, no hidden layers, and a sigmoid output. All numbers below were computed with the code and rounded to four decimals.

**Input:** $x = [0.8,\; 0.2]^\top$.

**Encoder.** The posterior-mean and log-variance heads are linear:

$$
W_\mu = \begin{bmatrix} 0.6 & 0.4 \\ -0.5 & 0.2 \end{bmatrix},\;
b_\mu = \begin{bmatrix} -0.06 \\ 0.06 \end{bmatrix}
\quad\Rightarrow\quad
\mu = W_\mu x + b_\mu = \begin{bmatrix} 0.5000 \\ -0.3000 \end{bmatrix}
$$

$$
W_{\ell} = \begin{bmatrix} -0.5 & 0.5 \\ 0.25 & -0.5 \end{bmatrix},\;
b_{\ell} = \begin{bmatrix} -0.2 \\ -0.1 \end{bmatrix}
\quad\Rightarrow\quad
\log\sigma^2 = \begin{bmatrix} -0.5000 \\ 0.0000 \end{bmatrix},\;
\sigma = e^{\frac{1}{2}\log\sigma^2} = \begin{bmatrix} 0.7788 \\ 1.0000 \end{bmatrix}
$$

**Reparameterized sample.** With $\varepsilon = [0.4,\; -1.2]^\top$:

$$
z = \mu + \sigma \odot \varepsilon = \begin{bmatrix} 0.5 + 0.7788 \times 0.4 \\ -0.3 + 1.0 \times (-1.2) \end{bmatrix} = \begin{bmatrix} 0.8115 \\ -1.5000 \end{bmatrix}
$$

**Decoder.** One linear layer followed by a sigmoid:

$$
W_d = \begin{bmatrix} 0.8 & -0.2 \\ -0.4 & 0.5 \end{bmatrix},\;
b_d = \begin{bmatrix} -0.35 \\ 0.25 \end{bmatrix}
\quad\Rightarrow\quad
W_d z + b_d = \begin{bmatrix} 0.5992 \\ -0.8246 \end{bmatrix},\;
\hat{x} = \sigma(\cdot) = \begin{bmatrix} 0.6455 \\ 0.3048 \end{bmatrix}
$$

**Reconstruction terms.**

$$
\text{MSE term} = (0.8 - 0.6455)^2 + (0.2 - 0.3048)^2 = 0.0239 + 0.0110 = 0.0349
$$

$$
\text{BCE term} = \sum_{j=1}^{2} -\bigl[x_j \ln\hat{x}_j + (1-x_j)\ln(1-\hat{x}_j)\bigr] = 0.5576 + 0.5285 = 1.0861
$$

(shown for comparison; the totals below use the MSE term).

**KL divergence**, per dimension:

$$
\mathrm{KL}_1 = -\tfrac{1}{2}\bigl(1 + (-0.5) - 0.5^2 - e^{-0.5}\bigr) = -\tfrac{1}{2}(-0.3565) = 0.1783
$$

$$
\mathrm{KL}_2 = -\tfrac{1}{2}\bigl(1 + 0 - (-0.3)^2 - e^{0}\bigr) = -\tfrac{1}{2}(-0.0900) = 0.0450
$$

$$
\mathrm{KL} = 0.1783 + 0.0450 = 0.2233
$$

**Total loss** (MSE likelihood):

$$
\beta = 1:\quad 0.0349 + 0.2233 = 0.2581 \qquad\qquad
\beta = 4:\quad 0.0349 + 4 \times 0.2233 = 0.9279
$$

Increasing $\beta$ from 1 to 4 raises the share of the loss due to the KL from about 87% to about 96%, which illustrates how a large $\beta$ can make the KL
dominate and favor collapse.

**Gradients through the sampling step.** The reparameterization gives
$\partial z/\partial\mu = [1,\,1]$ and
$\partial z/\partial\log\sigma^2 = \tfrac{1}{2}\sigma\varepsilon = [0.1558,\,-0.6000]$.
The direct gradients of the KL are $\partial\,\mathrm{KL}/\partial\mu = \mu = [0.5,\,-0.3]$ and $\partial\,\mathrm{KL}/\partial\log\sigma^2 = \tfrac{1}{2}(\sigma^2 - 1) = [-0.1967,\,0.0000]$
*(Figure 08)*.



![Figure 8](./figures/fig08.png)
*Figure 08 — Numerical walkthrough (D = 2, latent dimension 2). The input x is encoded to μ = (0.5, −0.3) and σ = (0.7788, 1.0); the noise ε = (0.4, −1.2) gives z = (0.8115, −1.5); the decoder reconstructs x̂ = (0.6455, 0.3048). The right panel shows the loss breakdown: reconstruction 0.0349 and KL 0.2233, for a total of 0.2581 at β = 1.*



## 3 — TinyML Implementation

With this example you can implement the VAE on ESP32, Arduino, Arduino Portenta H7 with Vision Shield, Raspberry Pi, and other microcontrollers or IoT.



### 3.1 — Deployment Model: What Runs on the Device

The generator supports three tasks, selected with the `task` argument of `generate_ino`:

| Task | On-device computation | Typical use |
|---|---|---|
| `anomaly` | `reconstruction_error(x)` = MSE of $g(\mu(x))$ vs. $x$; `is_anomaly(x, threshold)` | Fault and anomaly detection on sensor windows |
| `encode` | `encode(x, mu)` returns the posterior mean | Compact features for a downstream classifier or for transmission |
| `generate` | `decode(z, x_hat)`; `generate(x_hat)` decodes $z \sim \mathcal{N}(0, I)$ | Synthetic signal generation |

The log-variance head is not exported to the device, because it is not used at
inference. All three tasks share one header, `VAEModel.h`, that exposes
`encode`, `decode`, `reconstruct`, `reconstruction_error`, `is_anomaly`, and
`generate`.

The generated code uses plain row-major `float` arrays and no dynamic memory. Two stack buffers, each as wide as the widest hidden layer, are used in ping-pong fashion: layer $i$ always writes to buffer $i \bmod 2$ and reads from buffer $(i-1) \bmod 2$, which is resolved when the code is generated. The last decoder layer writes directly into the caller's output array. On AVR boards the weights are stored in PROGMEM and read with `pgm_read_float_near`; on ESP32 they remain ordinary `const` arrays in flash.

The generator was verified by compiling the generated header with `g++` and comparing its output with the NumPy reference and with PyTorch for several architectures (all supported activations, networks with no hidden layers, and layers without bias), on both the ESP32 and AVR/PROGMEM code paths. The largest differences observed were about $5\times10^{-7}$ in the latent code and $2\times10^{-6}$ in the reconstruction error, which is consistent with float32 rounding. This does not replace a test on the actual board: the sketch prints the Python reference values so that you can confirm them on the device, as in the verification guide at the top of each generated `sketch.ino`.



### 3.2 — Memory and Compute Budget

The flash required for the weights is determined by the architecture. For the deployed network (encoder, mean head, decoder; no log-variance head):

$$
\text{floats} = \sum_{\ell \in \text{encoder}} (n^{\text{in}}_\ell\, n^{\text{out}}_\ell + n^{\text{out}}_\ell)
\;+\; (n_{\text{last}}\, D_z + D_z)
\;+\; \sum_{\ell \in \text{decoder}} (n^{\text{in}}_\ell\, n^{\text{out}}_\ell + n^{\text{out}}_\ell)
$$

and the memory in bytes is four times this number. The number of multiply-accumulate operations per `reconstruct` call is the same sum without the bias terms.

For the anomaly-detection model of notebook Example 3 (input 32, one encoder layer of 24 units, latent dimension 3, one decoder layer of 24 units, sigmoid output), measured on the exported file:

| Quantity | Value |
|---|---|
| Deployed parameters | 1,763 floats = **7,052 bytes** of weights |
| Parameters omitted (log-variance head) | 75 floats |
| Multiply-accumulates per `reconstruct` | **1,680** |
| Scratch buffer width (`MAX_WIDTH`) | 24 floats per buffer (2 buffers) |

The weights occupy roughly 7 KB, which fits in the 32 KB of flash of an Arduino Uno when stored in PROGMEM, and a small fraction of the flash of an ESP32. The working memory is a few hundred bytes of stack (the two scratch buffers, the latent vector, and the reconstruction), well below the 2 KB of SRAM of the Uno, although the exact peak depends on the sketch that calls the model. Latency
depends on the board and compiler and should be measured on the target; the operation count above is the quantity that scales it.

If a model does not fit, the levers are, in order of effect: fewer or narrower hidden layers, a smaller input window, and a smaller latent dimension (which mainly shrinks the head). `count_parameters()` on the PyTorch model gives the training-time total, which includes the log-variance head.



### 3.3 — Jupyter Notebooks

- [![Jupyter](https://img.shields.io/badge/-Notebook-191A1B?style=flat-square&logo=jupyter)](https://github.com/thommaskevin/TinyML/blob/main/42_VAE/vae.ipynb) Variational Autoencoder Training and Evaluation

The notebook contains four examples, each ending with the export of a model and
the generation of Arduino code:

1. **Digits: generation and the latent manifold.** A VAE with a two-dimensional latent space, trained with a Bernoulli likelihood and linear KL warm-up. Shows reconstructions, the latent space, a decoded grid of the latent plane, samples from the prior, and a latent traversal.
2. **Beta-VAE and KL annealing.** Four models with $\beta \in \{0.5, 1, 2, 4\}$ compared in the rate-distortion plane, with per-dimension KL, active units, and the importance-weighted bound; plus a plot of the four annealing schedules.
3. **Anomaly detection on sensor windows.** Training on normal sinusoidal windows only, a threshold from the 99th percentile of training scores, and evaluation with AUROC, precision, recall, and false-positive rate on spikes, level shifts, and frequency changes.
4. **Wine: loss comparison and feature extraction.** The standard ELBO, free bits, and InfoVAE on a two-dimensional latent space, compared by active units and by the accuracy of a logistic-regression probe on the latent code. The notebook exports the model whose code stayed informative.

### 3.4 — Arduino Code

- [![Arduino](https://img.shields.io/badge/Arduino-00878F?logo=arduino&logoColor=fff&style=plastic)](https://github.com/thommaskevin/TinyML/tree/main/42_VAE/arduino_code/digits_ino) Example 1: Digits — Generation (ESP32)

- [![Arduino](https://img.shields.io/badge/Arduino-00878F?logo=arduino&logoColor=fff&style=plastic)](https://github.com/thommaskevin/TinyML/tree/main/42_VAE/arduino_code/beta_ino) Example 2: Beta-VAE — Generation (ESP32)

- [![Arduino](https://img.shields.io/badge/Arduino-00878F?logo=arduino&logoColor=fff&style=plastic)](https://github.com/thommaskevin/TinyML/tree/main/42_VAE/arduino_code/anomaly_ino) Example 3: Sensor Anomaly Detection (AVR, PROGMEM)

- [![Arduino](https://img.shields.io/badge/Arduino-00878F?logo=arduino&logoColor=fff&style=plastic)](https://github.com/thommaskevin/TinyML/tree/main/42_VAE/arduino_code/wine_ino) Example 4: Wine — Feature Extraction (ESP32)

## References

[1] Kingma, D. P., & Welling, M. (2014). Auto-Encoding Variational Bayes. *ICLR 2014*.

[2] Rezende, D. J., Mohamed, S., & Wierstra, D. (2014). Stochastic Backpropagation and Approximate Inference in Deep Generative Models. *ICML 2014*.

[3] Kingma, D. P., & Welling, M. (2019). An Introduction to Variational Autoencoders. *Foundations and Trends in Machine Learning*, 12(4), 307-392.

[4] Doersch, C. (2016). Tutorial on Variational Autoencoders. *arXiv:1606.05908*.

[5] Higgins, I., Matthey, L., Pal, A., Burgess, C., Glorot, X., Botvinick, M., Mohamed, S., & Lerchner, A. (2017). beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework. *ICLR 2017*.

[6] Burgess, C. P., Higgins, I., Pal, A., Matthey, L., Watters, N., Desjardins, G., & Lerchner, A. (2018). Understanding Disentangling in beta-VAE. *arXiv:1804.03599*.

[7] Alemi, A., Poole, B., Fischer, I., Dillon, J., Saurous, R. A., & Murphy, K. (2018). Fixing a Broken ELBO. *ICML 2018*.

[8] Bowman, S. R., Vilnis, L., Vinyals, O., Dai, A., Jozefowicz, R., & Bengio, S. (2016). Generating Sentences from a Continuous Space. *CoNLL 2016*.

[9] Fu, H., Li, C., Liu, X., Gao, J., Celikyilmaz, A., & Carin, L. (2019). Cyclical Annealing Schedule: A Simple Approach to Mitigating KL Vanishing. *NAACL 2019*.

[10] Kingma, D. P., Salimans, T., Jozefowicz, R., Chen, X., Sutskever, I., & Welling, M. (2016). Improved Variational Inference with Inverse Autoregressive Flow. *NeurIPS 29*.

[11] Zhao, S., Song, J., & Ermon, S. (2019). InfoVAE: Balancing Learning and Inference in Variational Autoencoders. *AAAI 2019*.

[12] Gretton, A., Borgwardt, K. M., Rasch, M. J., Scholkopf, B., & Smola, A. (2012). A Kernel Two-Sample Test. *Journal of Machine Learning Research*, 13, 723-773.

[13] Burda, Y., Grosse, R., & Salakhutdinov, R. (2016). Importance Weighted Autoencoders. *ICLR 2016*.

[14] Lucas, J., Tucker, G., Grosse, R., & Norouzi, M. (2019). Don't Blame the ELBO! A Linear VAE Perspective on Posterior Collapse. *NeurIPS 32*.

[15] An, J., & Cho, S. (2015). Variational Autoencoder based Anomaly Detection using Reconstruction Probability. *SNU Data Mining Center, Technical Report*.

[16] Warden, P., & Situnayake, D. (2019). *TinyML: Machine Learning with TensorFlow Lite on Arduino and Ultra-Low-Power Microcontrollers*. O'Reilly Media.
