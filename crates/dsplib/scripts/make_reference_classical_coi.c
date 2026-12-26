/* SPDX-FileCopyrightText: 2026 Tariq Hattab
 * SPDX-FileContributor: Tariq Hattab
 * SPDX-License-Identifier: AGPL-3.0-or-later
 */

/* Writes periods and cones of influence (COI) from wavelib's cwavelet as JSON to stdout.
 *
 * Build with every C file in wavelib/src and the include paths wavelib/src and wavelib/header.
 * The arguments are the raw float64 sample file and its SHA-256 digest.
 * verify.ps1 checks the wavelib commit.
 *
 * The scales match 8, 30 and 90 Hz. The frequency labels of wavelib differ.
 */
#include "cwt.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    FILE *file = fopen(argv[1], "rb");
    if (!file)
        return 3;
    double input[1000];
    size_t count = fread(input, sizeof(double), 1000, file);
    fclose(file);
    if (count != 1000)
        return 4;
    const int mothers[] = {0, 0, 1, 1, 2, 2, 2};
    const double params[] = {6, 10, 4, 8, 2, 4, 5};
    const char *families[] = {
        "analytic_morlet",     "analytic_morlet",    "paul", "paul", "gaussian_derivative",
        "gaussian_derivative", "gaussian_derivative"};
    const double frequencies[] = {8, 30, 90};
    printf("{\"samples_sha256\":\"%s\",\"cases\":[", argv[2]);
    for (int c = 0; c < 14; ++c) {
        int k = c % 7, n = c < 7 ? 1000 : 999;
        double peak = mothers[k] == 0 ? params[k] : mothers[k] == 1 ? params[k] : sqrt(params[k]);
        double scales[3], periods[3], coi[1000], wave[6000];
        for (int j = 0; j < 3; ++j)
            scales[j] = peak / (2 * acos(-1.0) * frequencies[j]);
        cwavelet(input, n, 0.002, mothers[k], params[k], scales[0], 0, 3, 2048, wave, scales,
                 periods, coi);
        for (int j = 0; j < 6 * n; ++j)
            if (!isfinite(wave[j]))
                return 5;
        printf("%s{\"samples\":%d,\"wavelet\":{\"family\":\"%s\",\"%s\":%.17g},\"periods\":[",
               c ? "," : "", n, families[k], mothers[k] == 0 ? "omega0" : "order", params[k]);
        for (int j = 0; j < 3; ++j)
            printf("%s%.17g", j ? "," : "", periods[j]);
        printf("],\"boundary\":[");
        for (int j = 0; j < n; ++j)
            printf("%s%.17g", j ? "," : "", coi[j]);
        printf("]}");
    }
    printf("]}\n");
    return 0;
}
