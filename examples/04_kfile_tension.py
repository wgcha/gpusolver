"""Tension test from an LS-DYNA keyword mesh (HEX8) with J2 plasticity.

    python 04_kfile_tension.py model.k --fix-set 1 --pull-set 2 --delta 0.5 --steps 20

The node set ``--fix-set`` is clamped, ``--pull-set`` is moved by ``delta`` along ``--dir``
(other components fixed). Without a file, a demo bar is written to out/demo_bar.k.
Prints the reaction-displacement curve and saves out/kfile_tension.npz.
"""
import argparse, os, time
import numpy as np
import gpusolver as gs
from _common import OUT

ap = argparse.ArgumentParser()
ap.add_argument("kfile", nargs="?")
ap.add_argument("--fix-set", type=int, default=1)
ap.add_argument("--pull-set", type=int, default=2)
ap.add_argument("--dir", type=int, default=2, help="pull direction 0/1/2 = x/y/z")
ap.add_argument("--delta", type=float, default=0.03)
ap.add_argument("--steps", type=int, default=10)
ap.add_argument("--params", type=float, nargs=6, default=[70e3, 0.3, 250.0, 500.0, 400.0, 30.0],
                help="E nu sig0 H sinf delta")
a = ap.parse_args()

if a.kfile is None:
    m = gs.box_hex8(6, 6, 18, 1.0, 1.0, 3.0)
    z = m.points[:, 2]
    a.kfile = os.path.join(OUT, "demo_bar.k")
    gs.write_k(a.kfile, m, node_sets={1: np.where(np.isclose(z, 0))[0],
                                      2: np.where(np.isclose(z, 3.0))[0]})

km = gs.read_k(a.kfile)
mesh = km.mesh
fix, pull = km.node_sets[a.fix_set], km.node_sets[a.pull_set]
fixed = np.zeros((mesh.num_nodes, 3), bool)
fixed[fix] = True
fixed[pull] = True
ubc = np.zeros((mesh.num_nodes, 3)); ubc[pull, a.dir] = a.delta
c = np.zeros((mesh.num_nodes, 3)); c[pull, a.dir] = 1.0

pb = gs.SolidProblem(mesh, gs.J2SmallStrain, a.params, fixed)
t0 = time.perf_counter()
u, hist = pb.solve_static(ubc, nsteps=a.steps, c=c, verbose=False)
gs.wp.synchronize()
print(f"{a.kfile}: nodes {mesh.num_nodes}, cells {mesh.num_cells}, "
      f"time {time.perf_counter() - t0:.2f}s, Newton its {[len(h) - 1 for h in hist]}")
d = a.delta * np.arange(1, a.steps + 1) / a.steps
for di, R in zip(d, pb.reactions):
    print(f"  u = {di:.5f}   F = {R:.5e}")
np.savez(os.path.join(OUT, "kfile_tension.npz"), disp=d, force=np.array(pb.reactions))
