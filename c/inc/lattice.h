#ifndef LATTICE_H
#define LATTICE_H

#include <stdlib.h>

typedef struct {
    size_t n[3];
    size_t N;
    double *f, *f_next;
} Lattice;

// set rho, u for a cell based on grid pos and params
typedef void (*FnInit)(double *out_rho, double out_u[3], const size_t cell[3], const size_t n[3], const void *params);

Lattice *lattice_create(const size_t n[3]);
void lattice_delete(Lattice *l);

// populates f based on rho, u
void lattice_init(Lattice *l, FnInit fn_init, const void *params);

// move the simulation forward
void lattice_step(Lattice *l, const double omega);

// extract rho, u from f
void lattice_macroscopic(double *out_rho, double *out_u, const Lattice *l);

#endif
