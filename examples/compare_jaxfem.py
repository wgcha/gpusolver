"""Compare Warp results (out/warp_*.npz) with JAX-FEM references (out/jaxfem_*.npz)."""
import os
import numpy as np
from _common import OUT

for tag in ["linear", "hyper"]:
    a = np.load(os.path.join(OUT, f"warp_{tag}.npz"))
    b = np.load(os.path.join(OUT, f"jaxfem_{tag}.npz"))
    du = np.abs(a["u"] - b["u"]).max() / np.abs(b["u"]).max()
    dR = abs(float(a["reaction"]) - float(b["reaction"])) / abs(float(b["reaction"]))
    print(f"[{tag:6s}] max|u_warp-u_jaxfem|/max|u| = {du:.2e}   reaction rel.err = {dR:.2e}"
          f"   (Fz warp {float(a['reaction']):.8e}, jax-fem {float(b['reaction']):.8e})")

a = np.load(os.path.join(OUT, "warp_j2.npz"))
b = np.load(os.path.join(OUT, "jaxfem_j2.npz"))
du = np.abs(a["u"] - b["u"]).max() / np.abs(b["u"]).max()
dR = np.abs(a["reactions"] - b["reactions"]).max() / np.abs(b["reactions"]).max()
print(f"[j2    ] final max|du|/max|u| = {du:.2e}   reaction history max rel.err = {dR:.2e}"
      f"   ({len(a['reactions'])} increments, load-unload-reverse)")
