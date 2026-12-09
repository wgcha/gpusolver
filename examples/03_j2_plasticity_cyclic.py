"""Small-strain J2 perfect plasticity bar: load -> unload -> reverse yield.
Same material/BC as JAX-FEM's plasticity benchmark. Saves out/warp_j2.npz."""
import os, time
import numpy as np
import gpusolver as gs
from _common import OUT, bar_case

PARAMS = [70.0e3, 0.3, 250.0, 0.0, 250.0, 1.0]      # E, nu, sig0, H, sinf, delta
DELTA = 0.03
SCALES = [0.2, 0.4, 0.6, 0.8, 1.0, 0.7, 0.4, 0.1, -0.2, -0.5]

mesh, fixed, ubc, c = bar_case(DELTA)
pb = gs.SolidProblem(mesh, gs.J2SmallStrain, PARAMS, fixed)
t0 = time.perf_counter()
u, hist = pb.solve_static(ubc, scales=SCALES, c=c, verbose=False)
gs.wp.synchronize()
print(f"nodes {mesh.num_nodes}, cells {mesh.num_cells}, time {time.perf_counter() - t0:.2f}s")
print(f"Newton iterations per step: {[len(h) - 1 for h in hist]}")
for s, R in zip(SCALES, pb.reactions):
    print(f"  delta = {s * DELTA:+.4f}   Fz = {R:+.6e}")
np.savez(os.path.join(OUT, "warp_j2.npz"), u=u.numpy(), reactions=np.array(pb.reactions),
         scales=np.array(SCALES))
