import numpy as np
from lbm.constants import inv_cs2, inv_cs4
from lbm.stencil import Stencil


class Lattice:
    """Optimized NumPy LBM (BGK collision, periodic boundaries).

    Differences to the naive version:
      - f is stored as structure of arrays, shape (q, nx, ny[, nz]): every
        population f[i] is one contiguous block in memory.
      - Two buffers (f, f_new). Streaming pulls every population, shifted by
        c_i, from f into f_new with slice copies (no np.roll allocations),
        then the buffers are swapped.
      - Step order is stream -> collide (pull), the same as the fused C/CUDA
        kernels, so f can be compared directly between those versions.
      - All moments (rho, rho*u) come from one matrix product M @ f, which
        reads f once.
      - The equilibrium is computed and applied one population plane at a
        time in preallocated work arrays; no full-size feq or temporaries.
      - rho and u are only written to self.rho / self.u by macroscopic(),
        i.e. when they are needed for output.

    Public interface (shared with the other versions):
      rho, u        macroscopic fields in [x, y(, z)] / [x, y(, z), d] layout.
                    Set them before init_data(); read them after macroscopic().
      init_data()   f = feq(rho, u)
      step(omega)   one time step
      macroscopic() update and return (rho, u) from the current f
    """

    def __init__(self, n, stencil: Stencil):
        self.n = tuple(n)
        self.stencil = stencil
        q, d = stencil.q, stencil.d
        self.num_cells = int(np.prod(self.n))

        # Distribution functions: current state and buffer for the next step
        self.f = np.zeros((q,) + self.n, dtype=np.float64)
        self.f_new = np.empty((q,) + self.n, dtype=np.float64)

        # Macroscopic fields in the user-facing [x, y(, z)(, d)] layout
        self.rho = np.ones(self.n, dtype=np.float64)
        self.u = np.zeros(self.n + (d,), dtype=np.float64)

        # Stencil as float arrays; moment matrix rows: [1, c_x, c_y(, c_z)]
        self.c = stencil.c.astype(np.float64)
        self.w = stencil.w
        self.M = np.vstack([np.ones(q), self.c.T])

        # Equilibrium coefficients: feq_i = w_i rho (1 + a uc + b uc^2 - c u.u)
        self._a = float(inv_cs2)
        self._b = float(0.5 * inv_cs4)
        self._c = float(0.5 * inv_cs2)

        # Preallocated work arrays, flat over all cells
        self._m = np.empty((d + 1, self.num_cells))  # rows: rho, then u (in place)
        self._base = np.empty(self.num_cells)        # 1 - c * u.u
        self._uc = np.empty(self.num_cells)          # c_i . u
        self._tmp = np.empty(self.num_cells)         # feq_i, then omega*(feq_i - f_i)

        # Slice pairs (dst, src) that implement the periodic shift by c_i
        self._shifts = [self._shift_slices(c_i) for c_i in stencil.c]

    # ------------------------------------------------------------------ interface

    def init_data(self):
        """Set f to the equilibrium of the current self.rho and self.u."""
        q, d = self.stencil.q, self.stencil.d
        rho = self._m[0]
        u = self._m[1:]
        rho[:] = self.rho.reshape(-1)
        u[:] = self.u.reshape(-1, d).T
        self._compute_base(u)
        f = self._flat(self.f)
        for i in range(q):
            self._feq_plane(i, rho, u, out=f[i])

    def step(self, omega):
        """One time step: pull streaming into f_new, swap, collide in place."""
        self.streaming()
        self.f, self.f_new = self.f_new, self.f
        self.collision(omega)

    def macroscopic(self):
        """Compute rho and u from the current f into self.rho / self.u."""
        d = self.stencil.d
        rho, u = self._moments(self._flat(self.f))
        self.rho[...] = rho.reshape(self.n)
        self.u[...] = u.T.reshape(self.n + (d,))
        return self.rho, self.u

    # ------------------------------------------------------------------ steps

    def streaming(self):
        """f_new[i](x) = f[i](x - c_i), periodic."""
        for i, pieces in enumerate(self._shifts):
            src = self.f[i]
            dst = self.f_new[i]
            for dst_sl, src_sl in pieces:
                dst[dst_sl] = src[src_sl]

    def collision(self, omega):
        """BGK collision, in place on self.f: f_i += omega * (feq_i - f_i)."""
        f = self._flat(self.f)
        rho, u = self._moments(f)
        self._compute_base(u)
        tmp = self._tmp
        for i in range(self.stencil.q):
            self._feq_plane(i, rho, u, out=tmp)
            np.subtract(tmp, f[i], out=tmp)
            tmp *= omega
            f[i] += tmp

    def feq(self):
        """Full equilibrium array (q, *n) of self.rho / self.u (for tests)."""
        q, d = self.stencil.q, self.stencil.d
        rho = self.rho.reshape(-1).copy()
        u = np.ascontiguousarray(self.u.reshape(-1, d).T)
        self._compute_base(u)
        feq = np.empty((q, self.num_cells))
        for i in range(q):
            self._feq_plane(i, rho, u, out=feq[i])
        return feq.reshape((q,) + self.n)

    # ------------------------------------------------------------------ helpers

    def _flat(self, f):
        """(q, *n) -> (q, num_cells) view (f is always contiguous)."""
        return f.reshape(self.stencil.q, self.num_cells)

    def _moments(self, f):
        """rho and u of flat f in one pass: M @ f gives rho and rho*u."""
        m = self._m
        np.matmul(self.M, f, out=m)
        rho = m[0]
        u = m[1:]
        u /= rho
        return rho, u

    def _compute_base(self, u):
        """self._base = 1 - c * u.u"""
        base = self._base
        np.einsum("dn,dn->n", u, u, out=base)
        base *= -self._c
        base += 1.0

    def _feq_plane(self, i, rho, u, out):
        """out = w_i rho (base + uc (a + b uc)),  uc = c_i . u"""
        uc = self._uc
        np.dot(self.c[i], u, out=uc)
        np.multiply(uc, self._b, out=out)
        out += self._a
        out *= uc
        out += self._base
        out *= rho
        out *= self.w[i]

    def _shift_slices(self, c_i):
        """(dst, src) slice tuples for dst(x) = src(x - c_i) with periodic wrap.

        Each axis with a non-zero shift splits the copy into a bulk part and a
        wrapped part, so a population needs 1, 2 or 4 (in 3D up to 8) copies.
        """
        per_axis = []
        for s, n in zip(c_i, self.n):
            s = int(s)
            if s == 0:
                per_axis.append([(slice(None), slice(None))])
            elif s > 0:
                per_axis.append([(slice(s, None), slice(None, n - s)),
                                 (slice(0, s), slice(n - s, None))])
            else:
                k = -s
                per_axis.append([(slice(None, n - k), slice(k, None)),
                                 (slice(n - k, None), slice(0, k))])

        pieces = [((), ())]
        for options in per_axis:
            pieces = [(dst + (d_sl,), src + (s_sl,))
                      for dst, src in pieces for d_sl, s_sl in options]
        return pieces

    # ------------------------------------------------------------------ debug

    def print_f(self):
        if self.stencil.d == 2:
            for j in range(self.n[1]):
                for i in range(self.n[0]):
                    ff = [f"{self.f[iq, i, j]}" for iq in range(self.stencil.q)]
                    print(f"[{i}, {j}] {ff}")
        elif self.stencil.d == 3:
            for k in range(self.n[2]):
                for j in range(self.n[1]):
                    for i in range(self.n[0]):
                        ff = [f"{self.f[iq, i, j, k]}" for iq in range(self.stencil.q)]
                        print(f"[{i}, {j}, {k}] {ff}")
