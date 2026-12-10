#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "exporter.h"

// Converts count doubles to big-endian float32 into buf (count * 4 bytes) and
// writes them, followed by a newline. Legacy VTK binary data is big-endian.
// Building the bytes with shifts makes this independent of the machine's endianness.
static void write_be_floats(FILE *fp, const double *src, size_t count, unsigned char *buf) {
    for (size_t k = 0; k < count; k++) {
        const float v = (float)src[k];
        uint32_t bits;
        memcpy(&bits, &v, sizeof bits);
        buf[4*k + 0] = (unsigned char)(bits >> 24);
        buf[4*k + 1] = (unsigned char)(bits >> 16);
        buf[4*k + 2] = (unsigned char)(bits >> 8);
        buf[4*k + 3] = (unsigned char)(bits);
    }
    fwrite(buf, 4, count, fp);
    fputc('\n', fp);
}

static int write_file(const Lattice *l, const char *filename,
                      const double *rho, const double *u, unsigned char *buf) {
    FILE *fp = fopen(filename, "wb");
    if (!fp)
        return -1;

    // Data is stored per cell, so there is one more point than cells per direction.
    // In 2D the grid is a single layer of points in z.
    const int is_2d = l->n[2] == 1;
    fprintf(fp, "# vtk DataFile Version 3.0\n");
    fprintf(fp, "lbm solver data\n");
    fprintf(fp, "BINARY\n");
    fprintf(fp, "DATASET STRUCTURED_POINTS\n");
    fprintf(fp, "DIMENSIONS %zu %zu %zu\n", l->n[0] + 1, l->n[1] + 1, is_2d ? (size_t)1 : l->n[2] + 1);
    fprintf(fp, "ORIGIN 0 0 0\n");
    fprintf(fp, "SPACING 1 1 1\n");

    // The lattice is stored with x fastest, which is also the order VTK expects,
    // so no reordering is needed (the NumPy version has to transpose here).
    fprintf(fp, "CELL_DATA %zu\n", l->N);
    fprintf(fp, "SCALARS density float 1\nLOOKUP_TABLE default\n");
    write_be_floats(fp, rho, l->N, buf);

    fprintf(fp, "VECTORS velocity float\n");   // always 3 components, u_z = 0 in 2D
    write_be_floats(fp, u, 3 * l->N, buf);

    const int write_error = ferror(fp);
    const int close_error = fclose(fp);
    return (write_error || close_error) ? -1 : 0;
}

int exporter_write_vtk(const Lattice *l, const char *filename) {
    double *rho = malloc(l->N * sizeof *rho);
    double *u = malloc(3 * l->N * sizeof *u);
    unsigned char *buf = malloc(3 * l->N * 4);   // big enough for the velocity block

    int ret = -1;
    if (rho && u && buf) {
        lattice_macroscopic(rho, u, l);
        ret = write_file(l, filename, rho, u, buf);
    }

    free(rho);
    free(u);
    free(buf);
    return ret;
}
