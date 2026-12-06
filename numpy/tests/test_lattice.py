import pytest
from pytest import approx
import numpy as np
from lbm.constants import cs
from lbm.stencil import Stencil
from lbm.lattice import Lattice

# f is stored as f[q, x, y(, z)] (structure of arrays)


def make_lattice(d, q, size=4):
    stencil = Stencil(d, q)
    n = tuple([size for _ in range(d)])
    return Lattice(n, stencil), stencil, n


def setup_test_data(lattice: Lattice):
    """Same values as the naive tests: depend on the cell index and on q."""
    d = lattice.stencil.d
    n = lattice.n
    lattice.rho[:] = 0.88
    cell = np.arange(lattice.num_cells, dtype=np.float64).reshape(n, order="F")  # i + nx*(j + ny*k)
    for k in range(d):
        lattice.u[..., k] = cell * 0.1 + k * 0.01
    for iq in range(lattice.stencil.q):
        lattice.f[iq] = cell + iq * 0.01


def random_state(lattice: Lattice, seed=0):
    """Positive, non-equilibrium f with moderate velocities."""
    rng = np.random.default_rng(seed)
    lattice.f[:] = lattice.stencil.w.reshape((-1,) + (1,) * lattice.stencil.d) \
        * (1.0 + 0.1 * rng.standard_normal(lattice.f.shape))


def reference_feq(rho, u, stencil):
    """Equilibrium of a single cell, straight from the formula."""
    return np.array([w_i * rho * (1 + np.dot(u, c_i)/cs**2 + 0.5 * np.dot(u, c_i)**2/cs**4
                                  - 0.5 * np.dot(u, u)/cs**2)
                     for c_i, w_i in zip(stencil.c, stencil.w)])


@pytest.mark.parametrize("d,q", [(2, 9), (3, 19)])
def test_streaming(d, q):
    lattice, stencil, n = make_lattice(d, q)
    setup_test_data(lattice)
    f0 = lattice.f.copy()
    lattice.streaming()

    # every cell, including the periodic wrap at the borders
    for idx in np.ndindex(n):
        for iq, c_i in enumerate(stencil.c):
            idx_i = tuple((idx[k] - c_i[k]) % n[k] for k in range(d))
            assert lattice.f_new[(iq,) + idx] == f0[(iq,) + idx_i]


@pytest.mark.parametrize("d,q", [(2, 9), (3, 19)])
def test_streaming_matches_roll(d, q):
    lattice, stencil, n = make_lattice(d, q, size=5)
    random_state(lattice)
    f0 = lattice.f.copy()
    lattice.streaming()
    axes = tuple(range(d))
    for iq, c_i in enumerate(stencil.c):
        np.testing.assert_array_equal(lattice.f_new[iq], np.roll(f0[iq], c_i, axis=axes))


@pytest.mark.parametrize("d,q", [(2, 9), (3, 19)])
def test_macroscopic(d, q):
    lattice, stencil, n = make_lattice(d, q)
    setup_test_data(lattice)
    f0 = lattice.f.copy()
    rho, u = lattice.macroscopic()

    for idx in [tuple(ni // 2 for ni in n), (0,) * d, tuple(ni - 1 for ni in n)]:
        f_cell = f0[(slice(None),) + idx]
        density = np.sum(f_cell)
        velocity = stencil.c.T @ f_cell / density
        assert rho[idx] == approx(density)
        for k in range(d):
            assert u[idx + (k,)] == approx(velocity[k])


@pytest.mark.parametrize("d,q", [(2, 9), (3, 19)])
def test_equilibrium(d, q):
    lattice, stencil, n = make_lattice(d, q)
    setup_test_data(lattice)
    feq = lattice.feq()

    idx = tuple(ni // 2 for ni in n)
    expected = reference_feq(lattice.rho[idx], lattice.u[idx], stencil)
    assert feq[(slice(None),) + idx] == approx(expected)


@pytest.mark.parametrize("d,q", [(2, 9), (3, 19)])
def test_init_data(d, q):
    lattice, stencil, n = make_lattice(d, q)
    setup_test_data(lattice)
    lattice.u *= 0.01  # keep velocities small
    lattice.init_data()
    np.testing.assert_allclose(lattice.f, lattice.feq(), rtol=1e-14)


@pytest.mark.parametrize("d,q", [(2, 9), (3, 19)])
def test_collision(d, q):
    omega = 0.6
    lattice, stencil, n = make_lattice(d, q)
    random_state(lattice)
    f0 = lattice.f.copy()
    lattice.collision(omega)

    # compare every cell with a per-cell reference collision
    for idx in np.ndindex(n):
        f_cell = f0[(slice(None),) + idx]
        rho = np.sum(f_cell)
        u = stencil.c.T @ f_cell / rho
        expected = f_cell - omega * (f_cell - reference_feq(rho, u, stencil))
        assert lattice.f[(slice(None),) + idx] == approx(expected, rel=1e-12)


@pytest.mark.parametrize("d,q", [(2, 9), (3, 19)])
def test_collision_conserves_mass_and_momentum(d, q):
    lattice, stencil, n = make_lattice(d, q, size=5)
    random_state(lattice)
    rho0, u0 = (a.copy() for a in lattice.macroscopic())
    lattice.collision(1.3)
    rho1, u1 = lattice.macroscopic()
    np.testing.assert_allclose(rho1, rho0, rtol=1e-13)
    np.testing.assert_allclose(u1, u0, rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("d,q", [(2, 9), (3, 19)])
def test_step_matches_naive_algorithm(d, q):
    """step() = stream then collide. Compare with np.roll + per-cell collision."""
    omega = 1.2
    lattice, stencil, n = make_lattice(d, q, size=5)
    random_state(lattice)
    f = lattice.f.copy()
    axes = tuple(range(d))

    for _ in range(3):
        lattice.step(omega)
        # reference: roll every population, then collide every cell
        f = np.stack([np.roll(f[iq], c_i, axis=axes) for iq, c_i in enumerate(stencil.c)])
        for idx in np.ndindex(n):
            f_cell = f[(slice(None),) + idx]
            rho = np.sum(f_cell)
            u = stencil.c.T @ f_cell / rho
            f[(slice(None),) + idx] = f_cell - omega * (f_cell - reference_feq(rho, u, stencil))

    np.testing.assert_allclose(lattice.f, f, rtol=1e-12)
