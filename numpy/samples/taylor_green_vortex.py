import argparse
import os
import sys
import time
import numpy as np

# make the project root (where lbm/ lives) importable when run as a plain script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from lbm.stencil import Stencil
from lbm.lattice import Lattice
from lbm.constants import cs
from lbm.exporter import Exporter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_name", nargs="?", help="write VTK output to out/tgv/<run_name>/ (omit for no export)")
    ap.add_argument("--n", type=int, default=64, help="grid size per dimension (n^3 cells)")
    ap.add_argument("--steps", type=int, default=None, help="number of steps (default: 20 t_c)")
    args = ap.parse_args()

    out_dir = None
    if args.run_name:
        out_dir = os.path.join("out", "tgv", args.run_name)
        os.makedirs(out_dir, exist_ok=True)
        print(f"Writing output to {out_dir}/")

    d = 3
    q = 19
    n = args.n
    Ma = 0.1
    Re = 800
    L = n/(2 * np.pi)
    rho0 = 1.0
    p0 = rho0 * cs**2
    v0 = Ma * cs
    nu = L * v0 / Re
    q_criterion = Ma * (v0/L)**2
    t_c = L/v0
    tau = nu/cs**2 + 0.5
    omega = 1.0/tau

    print(f"Mach        = {Ma}")
    print(f"Re          = {Re}")
    print(f"v0          = {v0}")
    print(f"Tau         = {tau}")
    print(f"omega       = {omega}")
    print(f"Q-criterion = {q_criterion}")
    print(f"t_c         = {t_c} \t 20 * t_c = {20 * t_c}")
    sys.stdout.flush()

    stencil = Stencil(d, q)
    lattice = Lattice((n, n, n), stencil)
    # Initial data
    x, y, z = np.meshgrid(range(n), range(n), range(n), indexing="ij")
    x = x/L + np.pi/2
    y = y/L + np.pi/2
    z = z/L + np.pi/2
    lattice.u[:, :, :, 0] = +v0 * np.sin(x) * np.cos(y) * np.sin(z)
    lattice.u[:, :, :, 1] = -v0 * np.cos(x) * np.sin(y) * np.sin(z)
    lattice.u[:, :, :, 2] = 0
    lattice.rho[:] = p0 / cs**2
    lattice.init_data()

    mod_it = max(1, int(t_c/20))    # 5 output files per t_c
    max_it = args.steps if args.steps is not None else int(20*t_c)   # 20 t_c covers breakdown and peak turbulence (~9 t_c)
    print(f"max it {max_it} \t mod it {mod_it}")

    exporter = Exporter((n, n, n))
    if out_dir:
        filename = os.path.join(out_dir, f"tgv-{0}.vtk")
        exporter.write_vtk(filename, {"density": lattice.rho, "velocity": lattice.u})
    t0 = time.perf_counter()
    step_time = 0.0  # time spent in lattice.step only (no export)
    for it in range(max_it):
        ts = time.perf_counter()
        lattice.step(omega)
        dt = time.perf_counter() - ts
        step_time += dt
        elapsed = time.perf_counter() - t0
        remaining = elapsed / (it + 1) * (max_it - it - 1)
        print(f"step {it + 1}/{max_it}  {dt*1e3:.2f} ms/it (avg {step_time/(it + 1)*1e3:.2f})  "
              f"elapsed {elapsed/60:.1f} min  remaining ~{remaining/60:.1f} min", flush=True)
        if out_dir and np.mod(it + 1, mod_it) == 0:
            filename = os.path.join(out_dir, f"tgv-{it + 1}.vtk")
            lattice.macroscopic()
            exporter.write_vtk(filename, {"density": lattice.rho, "velocity": lattice.u})
            print(f"Time: {time.perf_counter() - t0}")
    print(f"Time: {time.perf_counter() - t0}")
    print(f"Average: {step_time/max_it*1e3:.3f} ms/it over {max_it} steps "
          f"({n**3 * max_it / step_time / 1e6:.2f} MLUPS, export excluded)")
    print(f"RESULT impl=numpy n={n} steps={max_it} time_s={step_time:.6f} "
          f"ms_per_step={step_time/max_it*1e3:.6f} mlups={n**3 * max_it / step_time / 1e6:.6f}")


if __name__ == '__main__':
    main()
