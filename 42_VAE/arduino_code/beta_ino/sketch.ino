/*
 * VAEModel -- Arduino verification sketch
 * Auto-generated -- do not edit the weights.
 *
 * VERIFICATION GUIDE
 * -------------------
 * Task        : generate
 * Input dim   : 64
 * Latent dim  : 8
 * Reference z : [0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000, 0.000000]
 *
 * Expected decode(z) (Python reference):
 *   x_hat[0] = 0.03166818
 *   x_hat[1] = 0.08269468
 *   x_hat[2] = 0.37750271
 *   x_hat[3] = 0.71934342
 *   x_hat[4] = 0.67586166
 *   x_hat[5] = 0.38498163
 *   x_hat[6] = 0.11608093
 *   x_hat[7] = 0.03364528
 *   x_hat[8] = 0.03015713
 *   x_hat[9] = 0.19251904
 *   x_hat[10] = 0.70216089
 *   x_hat[11] = 0.68254465
 *   x_hat[12] = 0.54622257
 *   x_hat[13] = 0.54642296
 *   x_hat[14] = 0.16144133
 *   x_hat[15] = 0.02696002
 *   x_hat[16] = 0.02777944
 *   x_hat[17] = 0.21989377
 *   x_hat[18] = 0.62561607
 *   x_hat[19] = 0.37498623
 *   x_hat[20] = 0.37311703
 *   x_hat[21] = 0.48697674
 *   x_hat[22] = 0.18228900
 *   x_hat[23] = 0.03431595
 *   x_hat[24] = 0.01377920
 *   x_hat[25] = 0.19300795
 *   x_hat[26] = 0.57133842
 *   x_hat[27] = 0.58851135
 *   x_hat[28] = 0.66383940
 *   x_hat[29] = 0.50745326
 *   x_hat[30] = 0.16369958
 *   x_hat[31] = 0.02600027
 *   x_hat[32] = 0.02010365
 *   x_hat[33] = 0.19244511
 *   x_hat[34] = 0.50901264
 *   x_hat[35] = 0.62701231
 *   x_hat[36] = 0.62150067
 *   x_hat[37] = 0.54628891
 *   x_hat[38] = 0.22033578
 *   x_hat[39] = 0.02099251
 *   x_hat[40] = 0.03111289
 *   x_hat[41] = 0.17029582
 *   x_hat[42] = 0.52019083
 *   x_hat[43] = 0.42754939
 *   x_hat[44] = 0.40295625
 *   x_hat[45] = 0.59428710
 *   x_hat[46] = 0.27221072
 *   x_hat[47] = 0.05107800
 *   x_hat[48] = 0.03615026
 *   x_hat[49] = 0.13580209
 *   x_hat[50] = 0.59964067
 *   x_hat[51] = 0.52908891
 *   x_hat[52] = 0.48285115
 *   x_hat[53] = 0.53310841
 *   x_hat[54] = 0.23863326
 *   x_hat[55] = 0.04995097
 *   x_hat[56] = 0.02234137
 *   x_hat[57] = 0.08088244
 *   x_hat[58] = 0.38284224
 *   x_hat[59] = 0.76988053
 *   x_hat[60] = 0.74431604
 *   x_hat[61] = 0.44509208
 *   x_hat[62] = 0.14651835
 *   x_hat[63] = 0.04147436
 *
 * Upload this sketch, open Serial Monitor at 115200 baud, and
 * confirm that each printed value matches the reference to at
 * least 5 decimal places (tolerance 1e-4, float32 rounding).
 * After the check, a new random sample is printed every 2 s.
 */

#include "VAEModel.h"

VAEModel model;

void setup() {
  Serial.begin(115200);
  while (!Serial);
  randomSeed(analogRead(0));

  float z[8] = { 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f, 0.00000000f };
  float x_hat[64];
  model.decode(z, x_hat);

  for (int j = 0; j < 64; j++) {
    Serial.print("x_hat["); Serial.print(j);
    Serial.print("] = ");   Serial.println(x_hat[j], 8);
  }
}

void loop() {
  float x_hat[64];
  model.generate(x_hat);
  Serial.print("sample: ");
  for (int j = 0; j < 8; j++) {
    Serial.print(x_hat[j], 4); Serial.print(" ");
  }
  Serial.println();
  delay(2000);
}