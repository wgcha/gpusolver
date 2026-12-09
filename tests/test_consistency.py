"""Tangent vs finite-difference of internal force, and adjoint gradient vs FD."""
import numpy as np
import pytest

import gpusolver as gs


def _setup(mat):
    mesh = gs.box_hex8(2, 2, 3, 1.0, 1.0, 1.5)
    fixed = np.zeros((mesh.num_nodes, 3), bool)
    fixed[np.isclose(mesh.points[:, 2], 0.0)] = True
    return mesh, gs.SolidProblem(mesh, mat, [1.0e3, 0.3], fixed)


@pytest.mark.parametrize("mat", [gs.LinearElastic, gs.NeoHookean])
def test_tangent_fd(mat):
    mesh, pb = _setup(mat)
    rng = np.random.default_rng(0)
    u0 = 0.05 * rng.standard_normal((mesh.num_nodes, 3))
    du = rng.standard_normal((mesh.num_nodes, 3))
    u = gs.wp.array(u0, dtype=gs.wp.vec3d, device=pb.device)
    pb.assemble_tangent(u, apply_bc=False)
    Kdu = pb.to_scipy() @ du.reshape(-1)
    h = 1e-6
    fp = pb.internal_force(gs.wp.array(u0 + h * du, dtype=gs.wp.vec3d, device=pb.device)).numpy()
    fm = pb.internal_force(gs.wp.array(u0 - h * du, dtype=gs.wp.vec3d, device=pb.device)).numpy()
    fd = ((fp - fm) / (2 * h)).reshape(-1)
    assert np.linalg.norm(Kdu - fd) / np.linalg.norm(fd) < 1e-7


@pytest.mark.parametrize("mat", [gs.LinearElastic, gs.NeoHookean])
@pytest.mark.parametrize("solver", ["cg", "direct"])
def test_adjoint_reaction_gradient(mat, solver):
    mesh, pb = _setup(mat)
    top = np.isclose(mesh.points[:, 2], 1.5)
    fixed = pb.fixed_np.copy(); fixed[top] = True
    pb = gs.SolidProblem(mesh, mat, [1.0e3, 0.3], fixed)
    ubc = np.zeros((mesh.num_nodes, 3)); ubc[top, 2] = 0.15
    c = np.zeros((mesh.num_nodes, 3)); c[top, 2] = 1.0

    def reaction(p):
        pb.set_params(p)
        u, _ = pb.solve_static(ubc, nsteps=2, solver=solver, verbose=False)
        return float((c * pb.internal_force(u).numpy()).sum()), u

    p0 = np.array([1.0e3, 0.3])
    R0, u = reaction(p0)
    g = pb.reaction_gradient(u, c, solver=solver)
    for i, h in enumerate([1.0, 1e-5]):
        dp = np.zeros(2); dp[i] = h
        fd = (reaction(p0 + dp)[0] - reaction(p0 - dp)[0]) / (2 * h)
        assert abs(g[i] - fd) <= 1e-5 * abs(fd) + 1e-8, (i, g[i], fd)
