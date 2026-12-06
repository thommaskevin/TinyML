/*
 * VAEModel -- Arduino verification sketch
 * Auto-generated -- do not edit the weights.
 *
 * VERIFICATION GUIDE
 * -------------------
 * Task        : generate
 * Input dim   : 64
 * Latent dim  : 2
 * Reference z : [0.000000, 0.000000]
 *
 * Expected decode(z) (Python reference):
 *   x_hat[0] = 0.00000001
 *   x_hat[1] = 0.09737426
 *   x_hat[2] = 0.64261997
 *   x_hat[3] = 0.83646023
 *   x_hat[4] = 0.86459172
 *   x_hat[5] = 0.77110940
 *   x_hat[6] = 0.25102171
 *   x_hat[7] = 0.00460096
 *   x_hat[8] = 0.00009548
 *   x_hat[9] = 0.33774534
 *   x_hat[10] = 0.92061973
 *   x_hat[11] = 0.74380380
 *   x_hat[12] = 0.53184885
 *   x_hat[13] = 0.50621289
 *   x_hat[14] = 0.16954890
 *   x_hat[15] = 0.00204932
 *   x_hat[16] = 0.00000058
 *   x_hat[17] = 0.37888387
 *   x_hat[18] = 0.83962637
 *   x_hat[19] = 0.27698940
 *   x_hat[20] = 0.15220775
 *   x_hat[21] = 0.17166704
 *   x_hat[22] = 0.05025642
 *   x_hat[23] = 0.00001836
 *   x_hat[24] = 0.00000001
 *   x_hat[25] = 0.23135290
 *   x_hat[26] = 0.78517580
 *   x_hat[27] = 0.72302115
 *   x_hat[28] = 0.47355649
 *   x_hat[29] = 0.21434142
 *   x_hat[30] = 0.03248034
 *   x_hat[31] = 0.00000025
 *   x_hat[32] = 0.00000001
 *   x_hat[33] = 0.09406389
 *   x_hat[34] = 0.49840051
 *   x_hat[35] = 0.75064343
 *   x_hat[36] = 0.64229774
 *   x_hat[37] = 0.19243610
 *   x_hat[38] = 0.02770818
 *   x_hat[39] = 0.00000002
 *   x_hat[40] = 0.00000002
 *   x_hat[41] = 0.02294004
 *   x_hat[42] = 0.14487581
 *   x_hat[43] = 0.55725956
 *   x_hat[44] = 0.70712274
 *   x_hat[45] = 0.22239161
 *   x_hat[46] = 0.01400515
 *   x_hat[47] = 0.00000008
 *   x_hat[48] = 0.00000513
 *   x_hat[49] = 0.04543639
 *   x_hat[50] = 0.36093870
 *   x_hat[51] = 0.72395307
 *   x_hat[52] = 0.65659839
 *   x_hat[53] = 0.11793380
 *   x_hat[54] = 0.00617165
 *   x_hat[55] = 0.00000088
 *   x_hat[56] = 0.00000874
 *   x_hat[57] = 0.08244831
 *   x_hat[58] = 0.72158504
 *   x_hat[59] = 0.88065529
 *   x_hat[60] = 0.30496877
 *   x_hat[61] = 0.03695114
 *   x_hat[62] = 0.00192451
 *   x_hat[63] = 0.00000447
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

  float z[2] = { 0.00000000f, 0.00000000f };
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