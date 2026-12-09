"""J2 small-strain plasticity: consistent tangent vs FD at a plastic state."""
import numpy as np
import pytest

import gpusolver as gs

PARAMS = {"perfect": [70e3, 0.3, 250.0, 0.0, 250.0, 1.0],
          "voce": [70e3, 0.3, 250.0, 500.0, 400.0, 30.0]}


@pytest.mark.parametrize("case", list(PARAMS))
def test_j2_tangent_fd(case):
    mesh = gs.box_hex8(2, 2, 3, 1.0, 1.0, 3.0)
    z = mesh.points[:, 2]
    top = np.isclose(z, 3.0)
    fixed = np.zeros((mesh.num_nodes, 3), bool)
    fixed[np.isclose(z, 0.0) | top] = True
    ubc = np.zeros((mesh.num_nodes, 3)); ubc[top, 2] = 0.03
    pb = gs.SolidProblem(mesh, gs.J2SmallStrain, PARAMS[case], fixed)
    u, _ = pb.solve_static(ubc, scales=[0.3, 0.6], verbose=False)   # plastic, history != 0
    assert pb.state.numpy()[..., 6].max() > 0
    # trial state further along the loading path (plastic loading from committed history)
    rng = np.random.default_rng(1)
    u0 = u.numpy() * 1.3 + 1e-4 * rng.standard_normal(u.shape + (3,))
    du = rng.standard_normal(u0.shape)
    pb.assemble_tangent(gs.wp.array(u0, dtype=gs.wp.vec3d), apply_bc=False)
    Kdu = pb.to_scipy() @ du.reshape(-1)
    h = 1e-8
    fp = pb.internal_force(gs.wp.array(u0 + h * du, dtype=gs.wp.vec3d)).numpy()
    fm = pb.internal_force(gs.wp.array(u0 - h * du, dtype=gs.wp.vec3d)).numpy()
    fd = ((fp - fm) / (2 * h)).reshape(-1)
    assert np.linalg.norm(Kdu - fd) / np.linalg.norm(fd) < 1e-6
