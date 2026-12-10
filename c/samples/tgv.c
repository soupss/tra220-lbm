#include <math.h>
#include <stdio.h>
#include "lattice.h"
#include "constants.h"
#include "exporter.h"
#include "util.h"

typedef struct {
    double ma;
} TgvParams;

static void tgv_init(double *out_rho, double out_u[3], const size_t cell[3], const size_t n[3], const void *params) {
    TgvParams *p = (TgvParams*)params;
    const double v0 = p->ma *CS;
    const double L = n[0]/(2.0*M_PI);
    const double X = cell[0]/L + M_PI/2.0;
    const double Y = cell[1]/L + M_PI/2.0;
    const double Z = cell[2]/L + M_PI/2.0;

    *out_rho = 1.0;
    out_u[0] = v0 * sin(X) * cos(Y) * sin(Z);
    out_u[1] = -v0* cos(X) * sin(Y) * sin(Z);
    out_u[2] = 0.0;
}

int main() {
    const size_t N[3] = {128, 128, 128};
    Lattice *l = lattice_create(N);
    if (!l) {
        fprintf(stderr, "lattice with size %zu^3 could not be created\n", N[0]);
        return EXIT_FAILURE;
    }

    const double re = 800.0;
    const double ma = 0.1;
    const double L     = N[0] / (2.0 * M_PI);
    const double v0    = ma * CS;
    const double nu    = v0 * L / re;
    const double tau   = nu / CS2 + 0.5;
    const double omega = 1.0 / tau;

    TgvParams params = { .ma = ma };
    lattice_init(l, tgv_init, &params);

    const int steps = 100;
    for (int i = 0; i < steps; i++) {
        double t0 = util_time_ms();
        lattice_step(l, omega);
        double t = util_time_ms() - t0;
        printf("%f ms\n", t);
    }

}
