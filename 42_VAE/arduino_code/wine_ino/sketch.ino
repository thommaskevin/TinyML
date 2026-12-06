/*
 * VAEModel -- Arduino verification sketch
 * Auto-generated -- do not edit the weights.
 *
 * VERIFICATION GUIDE
 * -------------------
 * Task        : encode
 * Input dim   : 13
 * Latent dim  : 2
 * Input       : [0.721053, 0.229249, 0.705882, 0.335052, 0.489130, 0.696552, 0.516878, 0.490566, 0.400631, 0.428328, 0.528455, 0.608059, 0.782454]
 *
 * Expected outputs (Python reference):
 *   mu[0] = -0.73283666
 *   mu[1] = 0.32141268
 *
 * Upload this sketch, open Serial Monitor at 115200 baud, and
 * confirm that each printed value matches the reference to at
 * least 5 decimal places (tolerance 1e-4, float32 rounding).
 */

#include "VAEModel.h"

VAEModel model;

void setup() {
  Serial.begin(115200);
  while (!Serial);

  float x[13] = { 0.72105265f, 0.22924902f, 0.70588237f, 0.33505154f, 0.48913044f, 0.69655174f, 0.51687765f, 0.49056605f, 0.40063092f, 0.42832765f, 0.52845526f, 0.60805863f, 0.78245366f };
  float mu[2];
  model.encode(x, mu);

  for (int k = 0; k < 2; k++) {
    Serial.print("mu["); Serial.print(k);
    Serial.print("] = "); Serial.println(mu[k], 8);
  }
}

void loop() {
  // Nothing to do here.
}