#ifndef EXPORTER_H
#define EXPORTER_H

#include "lattice.h"

// Writes density and velocity of the current state of l as a legacy binary VTK
// file (STRUCTURED_POINTS, one VTK cell per lattice cell, big-endian float32).
// Same format as numpy/lbm/exporter.py, so the files open the same way in ParaView.
// A lattice with n[2] == 1 is written as 2D.
// Returns 0 on success, -1 on error (out of memory, or the file could not be written).
int exporter_write_vtk(const Lattice *l, const char *filename);

#endif
