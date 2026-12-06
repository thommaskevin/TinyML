# cpp_generator.py
"""
Arduino C++ code generator for Variational Autoencoder (VAE) models exported
via ``export_to_json``.

Design notes
------------
At inference time a VAE on a microcontroller needs only *deterministic*
operations:

    encode      : x  -> h -> mu                (the posterior mean)
    decode      : z  -> h -> x_hat
    reconstruct : x_hat = decode(encode(x))    (uses mu, no sampling)

The log-variance head and the noise source eps are needed only to *train*
the model.  The generated code therefore omits the log-variance head
entirely, which saves ``latent_dim * (hidden + 1)`` floats of flash.

Three deployment tasks are supported:

``'anomaly'``
    Compute the reconstruction error (MSE) of an input window and compare it
    with a threshold.  This is the standard TinyML use of a VAE: the model is
    trained on normal data only, so anomalous inputs reconstruct poorly.
``'encode'``
    Compute the latent code mu(x).  The code can be used as a compact feature
    vector for a downstream classifier or for transmission over a
    bandwidth-limited link.
``'generate'``
    Decode a latent vector drawn from N(0, I) to synthesize a new sample on
    the device (Box-Muller transform on top of Arduino ``random()``).

All layers use plain row-major ``float`` arrays; there is no dynamic memory
allocation.  Two stack buffers sized to the widest hidden layer are used in
ping-pong fashion.  On AVR boards the weights are stored in PROGMEM to keep
them out of the 2 KB SRAM.

Bug history and fixes
---------------------
FIX 1 -- Output layer written directly to the caller's buffer
    The decoder's last layer writes into ``x_hat`` instead of a scratch buffer,
    so no scratch buffer needs to be as wide as ``input_dim``.

FIX 2 -- Buffers never alias
    Layer ``i`` always writes to buffer ``i % 2`` and reads from buffer
    ``(i - 1) % 2`` (or the caller's input for ``i = 0``).  The buffer choice
    is resolved at generation time, so no run-time pointer swap is needed.

FIX 3 -- GELU parity with training
    The Python model uses the tanh approximation of GELU; the generated C code
    uses the same formula so that on-device outputs match the reference.

FIX 4 -- UTF-8 file encoding on Windows
    All output files are opened with ``encoding='utf-8'``.
"""

import json
import os
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# NumPy activation helpers (mirror the generated C exactly)
# ---------------------------------------------------------------------------

def _sigmoid(x):  return 1.0 / (1.0 + np.exp(-np.clip(x, -88, 88)))
def _relu(x):     return np.maximum(0.0, x)
def _leaky(x):    return np.where(x >= 0, x, 0.01 * x)
def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))
def _swish(x):    return x * _sigmoid(x)

_NP_ACT = {
    'tanh':       np.tanh,
    'sigmoid':    _sigmoid,
    'relu':       _relu,
    'leaky_relu': _leaky,
    'gelu':       _gelu,
    'swish':      _swish,
    'linear':     lambda x: x,
}


# ---------------------------------------------------------------------------
# NumPy reference forward pass (mirrors generated C exactly)
# ---------------------------------------------------------------------------

def _np_dense(params: dict, prefix: str, layer: dict, h: np.ndarray) -> np.ndarray:
    i   = layer['index']
    W   = np.array(params[f'{prefix}_{i}_weight'], dtype=np.float32)
    b   = np.array(params[f'{prefix}_{i}_bias'],   dtype=np.float32)
    act = layer.get('activation', 'linear')
    return _NP_ACT[act](W @ h + b).astype(np.float32)


def _np_encode(data: dict, x: np.ndarray) -> np.ndarray:
    """
    Deterministic encoder: returns the posterior mean mu(x).

    Args:
        data : Parsed JSON dict produced by ``export_to_json``.
        x    : Input vector of shape ``(input_dim,)``.

    Returns:
        Array of shape ``(latent_dim,)``.
    """
    p = data['parameters']
    h = np.asarray(x, dtype=np.float32)
    for layer in data['architecture']['encoder']:
        h = _np_dense(p, 'enc', layer, h)
    W = np.array(p['mu_weight'], dtype=np.float32)
    b = np.array(p['mu_bias'],   dtype=np.float32)
    return (W @ h + b).astype(np.float32)


def _np_decode(data: dict, z: np.ndarray) -> np.ndarray:
    """
    Decoder: maps a latent vector to the data space.

    Args:
        data : Parsed JSON dict produced by ``export_to_json``.
        z    : Latent vector of shape ``(latent_dim,)``.

    Returns:
        Array of shape ``(input_dim,)``.
    """
    p = data['parameters']
    h = np.asarray(z, dtype=np.float32)
    for layer in data['architecture']['decoder']:
        h = _np_dense(p, 'dec', layer, h)
    return h


def _np_predict(data: dict, x: np.ndarray):
    """
    Full deterministic pass for one sample.

    Returns:
        Tuple ``(mu, x_hat, mse)``.
    """
    x     = np.asarray(x, dtype=np.float32)
    mu    = _np_encode(data, x)
    x_hat = _np_decode(data, mu)
    mse   = float(np.mean((x - x_hat) ** 2))
    return mu, x_hat, mse


# ---------------------------------------------------------------------------
# Generator class
# ---------------------------------------------------------------------------

class ArduinoVAEGenerator:
    """
    Generates a two-file Arduino library (``VAEModel.h`` + ``sketch.ino``)
    from a JSON export of a trained ``VAEModel``.

    Args:
        json_path  : Path to the JSON file produced by ``export_to_json``.
        output_dir : Directory where the generated files are written.
        board      : ``'avr'`` (Uno / Mega) or ``'esp32'`` (ESP32 / ESP32-S3).
        use_flash  : If ``True`` and ``board='avr'``, store weights in PROGMEM.
        task       : ``'anomaly'``, ``'encode'`` or ``'generate'``.
        threshold  : Reconstruction-error threshold printed by the ``'anomaly'``
                     sketch (optional).
    """

    TASKS = ('anomaly', 'encode', 'generate')

    def __init__(
        self,
        json_path:  str,
        output_dir: str,
        board:      str   = 'avr',
        use_flash:  bool  = True,
        task:       str   = 'anomaly',
        threshold:  Optional[float] = None,
    ) -> None:
        if task.lower() not in self.TASKS:
            raise ValueError(f"task must be one of {self.TASKS}; got '{task}'.")
        self.json_path  = json_path
        self.output_dir = output_dir
        self.board      = board.lower()
        self.use_flash  = use_flash and (self.board == 'avr')
        self.task       = task.lower()
        self.threshold  = threshold
        self.model_data = None

    # ------------------------------------------------------------------
    def _load(self) -> None:
        with open(self.json_path, 'r', encoding='utf-8') as f:
            self.model_data = json.load(f)

    @property
    def _arch(self):   return self.model_data['architecture']
    @property
    def _p(self):      return self.model_data['parameters']
    @property
    def input_dim(self) -> int:  return self._arch['input_dim']
    @property
    def latent_dim(self) -> int: return self._arch['latent_dim']

    @property
    def max_width(self) -> int:
        """Width of the widest scratch buffer (hidden layers only)."""
        widths = [l['out_features'] for l in self._arch['encoder']]
        widths += [l['out_features'] for l in self._arch['decoder'][:-1]]
        return max(widths) if widths else 1

    # ------------------------------------------------------------------
    def generate(
        self,
        sample_x: Optional[np.ndarray] = None,
        sample_z: Optional[np.ndarray] = None,
    ) -> None:
        """
        Generate the Arduino library files and write them to ``output_dir``.

        Args:
            sample_x : Reference input of shape ``(input_dim,)`` for the
                       ``'anomaly'`` / ``'encode'`` verification sketch
                       (zeros if ``None``).
            sample_z : Reference latent vector of shape ``(latent_dim,)`` for
                       the ``'generate'`` verification sketch (zeros if
                       ``None``).
        """
        self._load()
        os.makedirs(self.output_dir, exist_ok=True)

        if sample_x is None:
            sample_x = np.zeros(self.input_dim, dtype=np.float32)
        if sample_z is None:
            sample_z = np.zeros(self.latent_dim, dtype=np.float32)
        sample_x = np.asarray(sample_x, dtype=np.float32)
        sample_z = np.asarray(sample_z, dtype=np.float32)

        header_path = os.path.join(self.output_dir, 'VAEModel.h')
        sketch_path = os.path.join(self.output_dir, 'sketch.ino')

        with open(header_path, 'w', encoding='utf-8') as f:
            f.write(self._header())
        with open(sketch_path, 'w', encoding='utf-8') as f:
            f.write(self._sketch(sample_x, sample_z))

        print(f"Header  -> {header_path}")
        print(f"Sketch  -> {sketch_path}")
        if self.task == 'generate':
            ref = _np_decode(self.model_data, sample_z)
            print(f"Reference decode(z) first values: {ref[:4].round(6)}")
        else:
            mu, _, mse = _np_predict(self.model_data, sample_x)
            print(f"Reference mu          : {mu.round(6)}")
            print(f"Reference recon. MSE  : {mse:.8f}")

    # ------------------------------------------------------------------
    # C helpers
    # ------------------------------------------------------------------
    def _rd1(self, arr: str, idx: str) -> str:
        """Read a 1-D float array element."""
        if self.use_flash:
            return f'pgm_read_float_near(&{arr}[{idx}])'
        return f'{arr}[{idx}]'

    def _rd2(self, arr: str, i: str, j: str) -> str:
        """Read a 2-D float array element."""
        if self.use_flash:
            return f'pgm_read_float_near(&{arr}[{i}][{j}])'
        return f'{arr}[{i}][{j}]'

    @staticmethod
    def _act_c(act: str, var: str) -> list:
        """C statements applying an in-place activation to *var*."""
        a = act.lower()
        if a == 'relu':
            return [f'if ({var} < 0.0f) {var} = 0.0f;']
        if a == 'sigmoid':
            return [f'{var} = 1.0f / (1.0f + expf(-{var}));']
        if a == 'tanh':
            return [f'{var} = tanhf({var});']
        if a == 'leaky_relu':
            return [f'if ({var} < 0.0f) {var} *= 0.01f;']
        if a == 'gelu':
            return [
                f'{var} = 0.5f * {var} * (1.0f + tanhf('
                f'0.79788456f * ({var} + 0.044715f * {var} * {var} * {var})));'
            ]
        if a == 'swish':
            return [f'{var} = {var} / (1.0f + expf(-{var}));']
        return []   # linear -> identity

    def _fmt_1d(self, name: str, values: list) -> str:
        pgm  = ' PROGMEM' if self.use_flash else ''
        vals = ', '.join(f'{float(v):.8f}f' for v in values)
        return f'const float{pgm} {name}[{len(values)}] = {{{vals}}};\n'

    def _fmt_2d(self, name: str, rows: list) -> str:
        pgm   = ' PROGMEM' if self.use_flash else ''
        lines = [f'const float{pgm} {name}[{len(rows)}][{len(rows[0])}] = {{']
        for row in rows:
            lines.append('  {' + ', '.join(f'{float(v):.8f}f' for v in row) + '},')
        lines.append('};\n')
        return '\n'.join(lines)

    def _dense_block(
        self, name: str, n_in: int, n_out: int, act: str,
        src: str, dst: str, indent: str = '    ',
    ) -> list:
        """C statements for one dense layer reading *src* and writing *dst*."""
        lines = [
            f'{indent}for (int k = 0; k < {n_out}; k++) {{',
            f'{indent}  float acc = {self._rd1(name + "_b", "k")};',
            f'{indent}  for (int j = 0; j < {n_in}; j++)',
            f'{indent}    acc += {self._rd2(name + "_w", "k", "j")} * {src}[j];',
        ]
        lines += [f'{indent}  {s}' for s in self._act_c(act, 'acc')]
        lines += [f'{indent}  {dst}[k] = acc;', f'{indent}}}']
        return lines

    # ------------------------------------------------------------------
    def _header(self) -> str:
        """Generate the full VAEModel.h content."""
        enc = self._arch['encoder']
        dec = self._arch['decoder']
        p   = self._p
        K   = self.latent_dim
        D   = self.input_dim

        lines = [
            '#pragma once',
            '/*',
            ' * VAEModel.h -- Variational Autoencoder (deterministic inference)',
            ' * Auto-generated by cpp_generator.py -- do not edit weights manually.',
            ' *',
            f' * Input dim    : {D}',
            f' * Latent dim   : {K}',
            f' * Encoder      : {len(enc)} hidden layer(s)',
            f' * Decoder      : {len(dec)} layer(s) (including the output layer)',
            f' * Output act.  : {self._arch["output_activation"]}',
            f' * Task         : {self.task}',
            f' * Board        : {self.board.upper()}',
            ' */',
            '',
            '#include <Arduino.h>',
            '#include <math.h>',
        ]
        if self.use_flash:
            lines.append('#include <avr/pgmspace.h>')
        lines.append('')

        # ---- Weights ----
        for layer in enc:
            i = layer['index']
            lines.append(self._fmt_2d(f'enc{i}_w', p[f'enc_{i}_weight']))
            lines.append(self._fmt_1d(f'enc{i}_b', p[f'enc_{i}_bias']))
        lines.append(self._fmt_2d('mu_w', p['mu_weight']))
        lines.append(self._fmt_1d('mu_b', p['mu_bias']))
        for layer in dec:
            i = layer['index']
            lines.append(self._fmt_2d(f'dec{i}_w', p[f'dec_{i}_weight']))
            lines.append(self._fmt_1d(f'dec{i}_b', p[f'dec_{i}_bias']))

        # ---- Class ----
        lines += [
            'class VAEModel {',
            'public:',
            f'  static const int INPUT_DIM  = {D};',
            f'  static const int LATENT_DIM = {K};',
            f'  static const int MAX_WIDTH  = {self.max_width};',
            '',
            '  /**',
            '   * Encode: compute the posterior mean mu(x).',
            '   * @param x   Input array of length INPUT_DIM.',
            '   * @param mu  Output array of length LATENT_DIM.',
            '   */',
            '  void encode(const float* x, float* mu) {',
            '    float buf_a[MAX_WIDTH];',
            '    float buf_b[MAX_WIDTH];',
            '    (void)buf_a; (void)buf_b;',
            '',
        ]

        src = 'x'
        for pos, layer in enumerate(enc):
            i   = layer['index']
            dst = 'buf_a' if pos % 2 == 0 else 'buf_b'
            lines.append(f'    // --- Encoder layer {i} ({layer["in_features"]} -> '
                         f'{layer["out_features"]}, {layer["activation"]}) ---')
            lines += self._dense_block(
                f'enc{i}', layer['in_features'], layer['out_features'],
                layer['activation'], src, dst,
            )
            lines.append('')
            src = dst

        head_in = enc[-1]['out_features'] if enc else D
        lines.append(f'    // --- Posterior mean head ({head_in} -> {K}) ---')
        lines += self._dense_block('mu', head_in, K, 'linear', src, 'mu')
        lines += ['  }', '']

        lines += [
            '  /**',
            '   * Decode: map a latent vector to the data space.',
            '   * @param z      Input array of length LATENT_DIM.',
            '   * @param x_hat  Output array of length INPUT_DIM.',
            '   */',
            '  void decode(const float* z, float* x_hat) {',
            '    float buf_a[MAX_WIDTH];',
            '    float buf_b[MAX_WIDTH];',
            '    (void)buf_a; (void)buf_b;',
            '',
        ]
        src = 'z'
        last = len(dec) - 1
        for pos, layer in enumerate(dec):
            i   = layer['index']
            dst = 'x_hat' if pos == last else ('buf_a' if pos % 2 == 0 else 'buf_b')
            lines.append(f'    // --- Decoder layer {i} ({layer["in_features"]} -> '
                         f'{layer["out_features"]}, {layer["activation"]}) ---')
            lines += self._dense_block(
                f'dec{i}', layer['in_features'], layer['out_features'],
                layer['activation'], src, dst,
            )
            lines.append('')
            src = dst
        lines += ['  }', '']

        lines += [
            '  /** Deterministic reconstruction x_hat = decode(encode(x)). */',
            '  void reconstruct(const float* x, float* x_hat) {',
            '    float mu[LATENT_DIM];',
            '    encode(x, mu);',
            '    decode(mu, x_hat);',
            '  }',
            '',
            '  /**',
            '   * Mean squared reconstruction error of x.  Use it as an anomaly',
            '   * score: it is small for inputs resembling the training data and',
            '   * large otherwise.',
            '   */',
            '  float reconstruction_error(const float* x) {',
            '    float x_hat[INPUT_DIM];',
            '    reconstruct(x, x_hat);',
            '    float sq = 0.0f;',
            '    for (int j = 0; j < INPUT_DIM; j++) {',
            '      float d = x[j] - x_hat[j];',
            '      sq += d * d;',
            '    }',
            '    return sq / (float)INPUT_DIM;',
            '  }',
            '',
            '  /** True if the reconstruction error of x exceeds *threshold*. */',
            '  bool is_anomaly(const float* x, float threshold) {',
            '    return reconstruction_error(x) > threshold;',
            '  }',
            '',
            '  /** Standard-normal sample (Box-Muller on top of Arduino random()). */',
            '  static float randn() {',
            '    float u1 = (float)random(1, 10001) / 10000.0f;   // (0, 1]',
            '    float u2 = (float)random(0, 10001) / 10000.0f;   // [0, 1]',
            '    return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);',
            '  }',
            '',
            '  /** Synthesize a new sample by decoding z ~ N(0, I). */',
            '  void generate(float* x_hat) {',
            '    float z[LATENT_DIM];',
            '    for (int k = 0; k < LATENT_DIM; k++) z[k] = randn();',
            '    decode(z, x_hat);',
            '  }',
            '};',
        ]
        return '\n'.join(lines)

    # ------------------------------------------------------------------
    @staticmethod
    def _c_array(values: np.ndarray) -> str:
        return ', '.join(f'{float(v):.8f}f' for v in values)

    def _sketch(self, sample_x: np.ndarray, sample_z: np.ndarray) -> str:
        """Generate the verification sketch content."""
        D, K = self.input_dim, self.latent_dim

        lines = [
            '/*',
            ' * VAEModel -- Arduino verification sketch',
            ' * Auto-generated -- do not edit the weights.',
            ' *',
            ' * VERIFICATION GUIDE',
            ' * -------------------',
            f' * Task        : {self.task}',
            f' * Input dim   : {D}',
            f' * Latent dim  : {K}',
        ]

        if self.task == 'generate':
            ref = _np_decode(self.model_data, sample_z)
            lines += [
                f' * Reference z : [{", ".join(f"{float(v):.6f}" for v in sample_z)}]',
                ' *',
                ' * Expected decode(z) (Python reference):',
            ]
            for j, v in enumerate(ref):
                lines.append(f' *   x_hat[{j}] = {float(v):.8f}')
            lines += [
                ' *',
                ' * Upload this sketch, open Serial Monitor at 115200 baud, and',
                ' * confirm that each printed value matches the reference to at',
                ' * least 5 decimal places (tolerance 1e-4, float32 rounding).',
                ' * After the check, a new random sample is printed every 2 s.',
                ' */',
                '',
                '#include "VAEModel.h"',
                '',
                'VAEModel model;',
                '',
                'void setup() {',
                '  Serial.begin(115200);',
                '  while (!Serial);',
                '  randomSeed(analogRead(0));',
                '',
                f'  float z[{K}] = {{ {self._c_array(sample_z)} }};',
                f'  float x_hat[{D}];',
                '  model.decode(z, x_hat);',
                '',
                f'  for (int j = 0; j < {D}; j++) {{',
                '    Serial.print("x_hat["); Serial.print(j);',
                '    Serial.print("] = ");   Serial.println(x_hat[j], 8);',
                '  }',
                '}',
                '',
                'void loop() {',
                f'  float x_hat[{D}];',
                '  model.generate(x_hat);',
                '  Serial.print("sample: ");',
                f'  for (int j = 0; j < {min(D, 8)}; j++) {{',
                '    Serial.print(x_hat[j], 4); Serial.print(" ");',
                '  }',
                '  Serial.println();',
                '  delay(2000);',
                '}',
            ]
            return '\n'.join(lines)

        mu, _, mse = _np_predict(self.model_data, sample_x)
        lines += [
            f' * Input       : [{", ".join(f"{float(v):.6f}" for v in sample_x)}]',
            ' *',
            ' * Expected outputs (Python reference):',
        ]
        for k, v in enumerate(mu):
            lines.append(f' *   mu[{k}] = {float(v):.8f}')
        if self.task == 'anomaly':
            lines.append(f' *   reconstruction error (MSE) = {mse:.8f}')
            if self.threshold is not None:
                verdict = 'ANOMALY' if mse > self.threshold else 'NORMAL'
                lines.append(
                    f' *   threshold = {self.threshold:.8f}  ->  {verdict}'
                )
        lines += [
            ' *',
            ' * Upload this sketch, open Serial Monitor at 115200 baud, and',
            ' * confirm that each printed value matches the reference to at',
            ' * least 5 decimal places (tolerance 1e-4, float32 rounding).',
            ' */',
            '',
            '#include "VAEModel.h"',
            '',
            'VAEModel model;',
            '',
            'void setup() {',
            '  Serial.begin(115200);',
            '  while (!Serial);',
            '',
            f'  float x[{D}] = {{ {self._c_array(sample_x)} }};',
            f'  float mu[{K}];',
            '  model.encode(x, mu);',
            '',
            f'  for (int k = 0; k < {K}; k++) {{',
            '    Serial.print("mu["); Serial.print(k);',
            '    Serial.print("] = "); Serial.println(mu[k], 8);',
            '  }',
        ]
        if self.task == 'anomaly':
            lines += [
                '',
                '  float err = model.reconstruction_error(x);',
                '  Serial.print("Reconstruction error : ");',
                '  Serial.println(err, 8);',
            ]
            if self.threshold is not None:
                lines += [
                    f'  const float THRESHOLD = {self.threshold:.8f}f;',
                    '  Serial.println(model.is_anomaly(x, THRESHOLD) ? "ANOMALY" : "NORMAL");',
                ]
        lines += [
            '}',
            '',
            'void loop() {',
            '  // Nothing to do here.',
            '}',
        ]
        return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Public convenience function
# ---------------------------------------------------------------------------

def generate_ino(
    json_path:  str,
    output_dir: str,
    board:      str   = 'avr',
    use_flash:  bool  = True,
    task:       str   = 'anomaly',
    threshold:  Optional[float] = None,
    sample_x:   Optional[np.ndarray] = None,
    sample_z:   Optional[np.ndarray] = None,
) -> None:
    """
    Generate Arduino VAE library files from a JSON model export.

    Args:
        json_path  : Path to the JSON file produced by ``export_to_json``.
        output_dir : Destination directory for the generated files.
        board      : ``'avr'`` or ``'esp32'``.
        use_flash  : If ``True`` and AVR board, store weights in PROGMEM.
        task       : ``'anomaly'``, ``'encode'`` or ``'generate'``.
        threshold  : Anomaly threshold on the reconstruction MSE (optional).
        sample_x   : Reference input of shape ``(input_dim,)``.
        sample_z   : Reference latent vector of shape ``(latent_dim,)``.
    """
    gen = ArduinoVAEGenerator(json_path, output_dir, board, use_flash,
                              task, threshold)
    gen.generate(sample_x, sample_z)
