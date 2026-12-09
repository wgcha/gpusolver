"""Compressible Neo-Hookean bar, 20 % stretch, Newton-Raphson on GPU. Saves out/warp_hyper.npz."""
import os, time
import numpy as np
import gpusolver as gs
from _common import OUT, bar_case

E, NU, DELTA, NSTEPS = 1.0e3, 0.3, 0.6, 4
mesh, fixed, ubc, c = bar_case(DELTA)
pb = gs.SolidProblem(mesh, gs.NeoHookean, [E, NU], fixed)
t0 = time.perf_counter()
u, hist = pb.solve_static(ubc, nsteps=NSTEPS)
gs.wp.synchronize()
f = pb.internal_force(u).numpy()
R = float((c * f).sum())
dRdp = pb.reaction_gradient(u, c)
print(f"nodes {mesh.num_nodes}, cells {mesh.num_cells}, time {time.perf_counter() - t0:.2f}s")
print(f"Newton iterations per step: {[len(h) - 1 for h in hist]}")
print(f"reaction Fz = {R:.6e},  dFz/dE = {dRdp[0]:.6e},  dFz/dnu = {dRdp[1]:.6e}")
np.savez(os.path.join(OUT, "warp_hyper.npz"), u=u.numpy(), reaction=R, grad=dRdp)
