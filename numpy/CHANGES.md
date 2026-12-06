# Optimized NumPy version: changes compared to `numpy-naive`

This folder contains the optimized NumPy LBM (version 1.1). `numpy-naive` is kept
unchanged as the baseline (version 1.0). The algorithm (BGK collision, periodic
boundaries, D2Q9 / D3Q19) is the same; what changed is how the data is stored and
how many times each step moves it through memory.

## Why the naive version is slow

LBM is limited by memory bandwidth: the time per step is mostly the number of bytes
moved through memory. The naive step goes over `f`-sized data about 18 times:

| Step | What happens | Passes over f-sized data |
|---|---|---|
| `density()` | reads all of f | ~1 |
| `velocity()` | `np.dot(f, c[:, i])` once per dimension | ~3 (3D) |
| `feq()` | `zeros_like(f)`, then filled population by population | ~2 |
| `f -= omega * (f - feq)` | two full-size temporaries, then the update | ~8 |
| `streaming()` | `np.roll` allocates a new array per population, copied back | ~4 |
| **Total** | | **~18** |

On top of that, f was stored as `f[x, y, z, q]` (array of structures), so every
population `f[..., i]` is a strided view (stride 19) that uses cache lines poorly.

A fused kernel (Numba / C / CUDA, later versions) needs 2 passes: read f once, write f once.
NumPy can't fuse, because each NumPy operation is a separate compiled loop over whole
arrays. The goal here is to get as close as NumPy allows.

## Changes in `lbm/lattice.py`

### 1. Structure of arrays: `f[q, x, y(, z)]`
Each population `f[i]` is one contiguous block. Every operation on a population now
reads contiguous memory, and `f` can be viewed as a `(q, num_cells)` matrix without
copying.

### 2. Two buffers and `step()`
`f` (current state) and `f_new` (next state) are allocated once in `__init__`. One step:

```python
def step(self, omega):
    self.streaming()                          # f -> f_new, shifted (pull)
    self.f, self.f_new = self.f_new, self.f   # swap references, no copy
    self.collision(omega)                     # in place on self.f
```

The order is **stream -> collide**, the same as the fused pull kernels planned for
C/CUDA, so f can be compared directly between those versions. The naive version
does collide -> stream; both give the same rho and u (collision conserves them,
and the initial state is an equilibrium).

### 3. Streaming with slice copies instead of `np.roll`
`f_new[i](x) = f[i](x - c_i)` with periodic wrap. `np.roll` allocates a new array
for every population. Instead, each axis with a non-zero shift is split into a bulk
part and a wrapped part, e.g. for +1 along one axis:

```python
dst[1:] = src[:-1]
dst[0]  = src[-1]
```

A population needs 1, 2 or 4 slice copies (D3Q19 has no population with three
non-zero components). The slices are built once in `__init__` (`_shift_slices`).

### 4. All moments in one matrix product
rho and rho*u are linear in f, so they are one matrix product with
`M = [1, c_x, c_y(, c_z)]` (shape `(d+1, q)`):

```python
np.matmul(M, f.reshape(q, -1), out=m)   # rows: rho, rho*u_x, rho*u_y(, rho*u_z)
u = m[1:]; u /= m[0]
```

This reads f once instead of 1 + d times.

### 5. Equilibrium per population plane, no full-size `feq`
f^eq is computed and applied one population at a time into preallocated
plane-sized work arrays:

```
feq_i = w_i * rho * (base + uc * (3 + 4.5 * uc)),   uc = c_i . u,   base = 1 - 1.5 u.u
f_i  += omega * (feq_i - f_i)
```

All operations use `out=` or in-place operators, so nothing is allocated inside the
time loop. The plane-sized temporaries (e.g. 2 MB at 64^3) often stay in cache.

### 6. rho and u only on demand: `macroscopic()`
`self.rho` and `self.u` (user-facing layout `[x, y(, z)]` and `[x, y(, z), d]`) are
only computed by `macroscopic()`, i.e. when needed for output. Previously they were
written every step inside `collision()`, and the samples exported values that were
one step behind.

### Resulting pass count

| Phase | f reads | f writes |
|---|---|---|
| streaming | 1 | 1 |
| moments (`M @ f`) | 1 | - |
| update per plane | 1 | 1 |
| **Total** | **3** | **2** |

So about 5 passes over f-sized data instead of ~18, plus about 7 small plane-sized
operations per population inside the equilibrium loop. Those small operations now
dominate the run time; merging them into a single loop is what the Numba version
(1.2) will do.

## Interface

Shared with the other versions (the naive version still needs `step()` and
`macroscopic()` added as thin wrappers):

| Member | Meaning |
|---|---|
| `rho`, `u` | macroscopic fields; set before `init_data()`, read after `macroscopic()` |
| `init_data()` | `f = feq(rho, u)` |
| `step(omega)` | one time step |
| `macroscopic()` | compute and return `(rho, u)` from the current f |
| `f` | current distribution, shape `(q, *n)` |

`streaming()`, `collision()` and `feq()` remain as public methods so they can be tested
on their own.

## Other changes

- **`tests/test_lattice.py`** rewritten for the new layout (16 tests):
  - streaming checked for every cell, including the periodic wrap, and against `np.roll`
  - `macroscopic()`, `feq()` and `init_data()` checked against the formulas
  - collision checked for every cell against a per-cell reference, on a non-equilibrium
    state (the old test collided an equilibrium, which never changes, so it could not fail)
  - collision conserves mass and momentum
  - 3 full `step()`s compared with `np.roll` + per-cell collision
- **Samples:** the loop calls `lattice.step(omega)`, and `lattice.macroscopic()` is
  called before every VTK export.
- **`samples/isentropic_vortex.py`:** `Exporter((nx, nx))` changed to `Exporter((nx, ny))`.
- Removed the unused `numba` import and `gamma` attribute from `lattice.py`.

## Verification and first measurements

TGV, D3Q19, double precision, MacBook Air, a few steps each (rough numbers, to be
redone on the cluster):

| Grid | naive | optimized | speedup |
|---|---|---|---|
| 32^3 | 12.7 ms/step (2.6 MLUPS) | 2.6 ms/step (12.7 MLUPS) | 4.9x |
| 64^3 | 178 ms/step (1.5 MLUPS) | 18.9 ms/step (13.9 MLUPS) | 9.4x |
| 128^3 | 1476 ms/step (1.4 MLUPS) | 201 ms/step (10.4 MLUPS) | 7.3x |

After 30 steps at 32^3, rho and u of both versions differ by at most about 4e-15,
i.e. rounding error.
