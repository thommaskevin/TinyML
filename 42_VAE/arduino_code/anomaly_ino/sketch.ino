/*
 * VAEModel -- Arduino verification sketch
 * Auto-generated -- do not edit the weights.
 *
 * VERIFICATION GUIDE
 * -------------------
 * Task        : anomaly
 * Input dim   : 32
 * Latent dim  : 3
 * Input       : [0.311550, 0.134574, 0.306869, 0.607780, 0.824823, 0.770866, 0.466048, 0.156087, 0.210028, 0.487626, 0.776632, 0.798286, 0.596735, 0.308507, 0.180472, 0.343342, 0.669000, 0.841706, 0.734821, 0.452504, 0.176082, 0.176564, 0.490380, 0.773983, 0.810731, 0.548305, 0.273415, 0.165446, 0.381835, 0.691630, 0.863188, 0.694543]
 *
 * Expected outputs (Python reference):
 *   mu[0] = -0.11876614
 *   mu[1] = -0.31116194
 *   mu[2] = 0.07795295
 *   reconstruction error (MSE) = 0.07037170
 *   threshold = 0.00967486  ->  ANOMALY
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

  float x[32] = { 0.31155041f, 0.13457365f, 0.30686885f, 0.60778004f, 0.82482260f, 0.77086610f, 0.46604803f, 0.15608728f, 0.21002762f, 0.48762617f, 0.77663213f, 0.79828602f, 0.59673512f, 0.30850706f, 0.18047211f, 0.34334245f, 0.66900009f, 0.84170616f, 0.73482060f, 0.45250410f, 0.17608231f, 0.17656352f, 0.49037978f, 0.77398252f, 0.81073129f, 0.54830474f, 0.27341488f, 0.16544554f, 0.38183522f, 0.69163048f, 0.86318845f, 0.69454306f };
  float mu[3];
  model.encode(x, mu);

  for (int k = 0; k < 3; k++) {
    Serial.print("mu["); Serial.print(k);
    Serial.print("] = "); Serial.println(mu[k], 8);
  }

  float err = model.reconstruction_error(x);
  Serial.print("Reconstruction error : ");
  Serial.println(err, 8);
  const float THRESHOLD = 0.00967486f;
  Serial.println(model.is_anomaly(x, THRESHOLD) ? "ANOMALY" : "NORMAL");
}

void loop() {
  // Nothing to do here.
}