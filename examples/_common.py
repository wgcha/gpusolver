"""Shared setup for the static verification examples (box bar, clamped bottom, pulled top)."""
import os
import numpy as np
import gpusolver as gs

OUT = os.path.join(os.path.dirname(__file__), "..", "out")
os.makedirs(OUT, exist_ok=True)

# bar 1 x 1 x 3, clamped at z=0, top z=3 moved by (0, 0, delta)
NX, NY, NZ, LX, LY, LZ = 6, 6, 18, 1.0, 1.0, 3.0


def bar_case(delta):
    mesh = gs.box_hex8(NX, NY, NZ, LX, LY, LZ)
    mesh.save(os.path.join(OUT, "mesh.npz"))
    z = mesh.points[:, 2]
    bot, top = np.isclose(z, 0.0), np.isclose(z, LZ)
    fixed = np.zeros((mesh.num_nodes, 3), bool)
    fixed[bot | top] = True
    ubc = np.zeros((mesh.num_nodes, 3))
    ubc[top, 2] = delta
    c = np.zeros((mesh.num_nodes, 3))
    c[top, 2] = 1.0                    # reaction weight: total Fz on top face
    return mesh, fixed, ubc, c
