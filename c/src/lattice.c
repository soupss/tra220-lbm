#include <stdlib.h>
#include "lattice.h"
#include "stencil.h"
#include "constants.h"

static inline double _feq(int i, double rho, const double u[3]) {
    const double cu = STENCIL_C[i][0]*u[0] + STENCIL_C[i][1]*u[1] + STENCIL_C[i][2]*u[2]; // c_i·u
    const double uu = u[0]*u[0] + u[1]*u[1] + u[2]*u[2]; // u·u
    return STENCIL_W[i] * rho * (1.0 + INV_CS2*cu + 0.5*INV_CS4*cu*cu - 0.5*INV_CS2*uu);
}

static inline void _moments(double *out_rho, double out_u[3], const double fi[STENCIL_Q]) {
    double r = 0.0;
    double m[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < STENCIL_Q; i++) {
        r += fi[i];
        m[0] += STENCIL_C[i][0] * fi[i];
        m[1] += STENCIL_C[i][1] * fi[i];
        m[2] += STENCIL_C[i][2] * fi[i];
    }
    *out_rho = r;
    const double r_inv = 1.0/r;
    out_u[0] = m[0] * r_inv;
    out_u[1] = m[1] * r_inv;
    out_u[2] = m[2] * r_inv;
}


Lattice *lattice_create(const size_t n[3]) {
    Lattice *l = malloc(sizeof(*l));
    if (!l) {
        free(l);
        return NULL;
    }
    l->n[0] = n[0];
    l->n[1] = n[1];
    l->n[2] = n[2];
    l->N = n[0]*n[1]*n[2];
    size_t f_size = STENCIL_Q * l->N *sizeof(double);
    l->f = malloc(f_size);
    l->f_next = malloc(f_size);
    if (!l->f || !l->f_next) {
        free(l->f);
        free(l->f_next);
        free(l);
        return NULL;
    }
    return l;
}

void lattice_delete(Lattice *l) {
    free(l->f);
    free(l->f_next);
    free(l);
}

void lattice_init(Lattice *l, FnInit fn_init, const void *params) {
    const int nx = l->n[0];
    const int ny = l->n[1];
    const int nz = l->n[2];

    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < nz; z++)
    for (int y = 0; y < ny; y++)
    for (int x = 0; x < nx; x++) {
        double rho;
        double u[3];
        fn_init(&rho, u, (size_t[3]){x, y, z}, l->n, params);
        size_t cell = (z*ny + y)*nx + x;
        for (int i = 0; i < STENCIL_Q; i++)
            l->f[i*l->N + cell] = _feq(i, rho, u);
    }
}


void lattice_step(Lattice *l, const double omega) {
    const int nx = l->n[0];
    const int ny = l->n[1];
    const int nz = l->n[2];

    #pragma omp parallel for collapse(2) schedule(static)
    for (int z = 0; z < nz; z++)
    for (int y = 0; y < ny; y++)
    for (int x = 0; x < nx; x++) {
        double fi[STENCIL_Q];
        double rho;
        double u[3];

        for (int i = 0; i < STENCIL_Q; i++) {
            int xs = x - STENCIL_C[i][0]; if (xs < 0) xs += nx; else if (xs >= nx) xs -= nx;
            int ys = y - STENCIL_C[i][1]; if (ys < 0) ys += ny; else if (ys >= ny) ys -= ny;
            int zs = z - STENCIL_C[i][2]; if (zs < 0) zs += nz; else if (zs >= nz) zs -= nz;
            size_t cell_src = (zs*ny + ys)*nx + xs;
            fi[i] = l->f[i*l->N + cell_src];
        }

        _moments(&rho, u, fi);

        size_t cell = (z*ny + y)*nx + x;
        for (int i = 0; i < STENCIL_Q; i++) {
            l->f_next[i*l->N + cell] = fi[i] - omega * (fi[i] - _feq(i, rho, u));
        }
    }

    double *tmp = l->f;
    l->f = l->f_next;
    l->f_next = tmp;
}

void lattice_macroscopic(double *out_rho, double *out_u, const Lattice *l) {
    for (size_t cell = 0; cell < l->N; cell++) {
        double fi[STENCIL_Q], rho, u[3];
        for (int i = 0; i < STENCIL_Q; i++)
            fi[i] = l->f[i*l->N + cell];
        _moments(&rho, u, fi);
        out_rho[cell] = rho;
        out_u[3*cell + 0] = u[0];
        out_u[3*cell + 1] = u[1];
        out_u[3*cell + 2] = u[2];
    }
}
