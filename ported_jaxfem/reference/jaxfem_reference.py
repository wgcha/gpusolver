# SPDX-License-Identifier: GPL-3.0-or-later
# Derived from JAX-FEM (https://github.com/deepmodeling/jax-fem, commit ed15498),
# tests/benchmarks/hyperelasticity/test_hyper_elasticity.py and
# tests/benchmarks/plasticity/test_plasticity.py. Copyright (c) JAX-FEM authors.
"""JAX-FEM reference solutions for examples/01 and 02 (run inside WSL env jax-fem-env).

Reads out/mesh.npz written by the Warp examples and writes out/jaxfem_{linear,hyper,j2}.npz.
"""
import os
import sys

import jax
import jax.numpy as np
import numpy as onp

jax.config.update("jax_enable_x64", True)

from jax_fem.generate_mesh import Mesh
from jax_fem.problem import Problem
from jax_fem.solver import solver

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "out")
LZ = 3.0


class LinearElasticity(Problem):
    def custom_init(self, E, nu):
        self.E, self.nu = E, nu

    def get_tensor_map(self):
        def stress(u_grad):
            mu = self.E / (2. * (1. + self.nu))
            lmbda = self.E * self.nu / ((1 + self.nu) * (1 - 2 * self.nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(eps) * np.eye(self.dim) + 2 * mu * eps
        return stress


class HyperElasticity(Problem):
    def custom_init(self, E, nu):
        self.E, self.nu = E, nu

    def get_tensor_map(self):
        E, nu = self.E, self.nu

        def psi(F):
            mu = E / (2. * (1. + nu))
            kappa = E / (3. * (1. - 2. * nu))
            J = np.linalg.det(F)
            Jinv = J**(-2. / 3.)
            I1 = np.trace(F.T @ F)
            return (mu / 2.) * (Jinv * I1 - 3.) + (kappa / 2.) * (J - 1.)**2.
        P_fn = jax.grad(psi)

        def first_PK_stress(u_grad):
            return P_fn(u_grad + np.eye(self.dim))
        return first_PK_stress


class Plasticity(Problem):
    """Small-strain J2 perfect plasticity (JAX-FEM benchmark, E=70e3, nu=0.3, sig0=250)."""
    def custom_init(self):
        self.fe = self.fes[0]
        self.epsilons_old = np.zeros((len(self.fe.cells), self.fe.num_quads, self.fe.vec, self.dim))
        self.sigmas_old = np.zeros_like(self.epsilons_old)
        self.internal_vars = [self.sigmas_old, self.epsilons_old]

    def get_tensor_map(self):
        return self.get_maps()[1]

    def get_maps(self):
        def safe_sqrt(x):
            return np.where(x > 0., np.sqrt(x), 0.)

        def safe_divide(x, y):
            return np.where(y == 0., 0., x / y)

        def strain(u_grad):
            return 0.5 * (u_grad + u_grad.T)

        def stress(epsilon):
            E, nu = 70.e3, 0.3
            mu = E / (2. * (1. + nu))
            lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
            return lmbda * np.trace(epsilon) * np.eye(self.dim) + 2 * mu * epsilon

        def stress_return_map(u_grad, sigma_old, epsilon_old):
            sig0 = 250.
            sigma_trial = stress(strain(u_grad) - epsilon_old) + sigma_old
            s_dev = sigma_trial - 1. / self.dim * np.trace(sigma_trial) * np.eye(self.dim)
            s_norm = safe_sqrt(3. / 2. * np.sum(s_dev * s_dev))
            f_yield = s_norm - sig0
            f_yield_plus = np.where(f_yield > 0., f_yield, 0.)
            return sigma_trial - safe_divide(f_yield_plus * s_dev, s_norm)
        return strain, stress_return_map

    def update_stress_strain(self, sol):
        u_grads = self.fe.sol_to_grad(sol)
        strain, srm = self.get_maps()
        self.sigmas_old = jax.vmap(jax.vmap(srm))(u_grads, self.sigmas_old, self.epsilons_old)
        self.epsilons_old = jax.vmap(jax.vmap(strain))(u_grads)
        self.internal_vars = [self.sigmas_old, self.epsilons_old]


def run_j2(delta, scales):
    m = onp.load(os.path.join(OUT, "mesh.npz"))
    mesh = Mesh(m["points"], m["cells"], ele_type="HEX8")
    bottom = lambda p: np.isclose(p[2], 0., atol=1e-5)
    top = lambda p: np.isclose(p[2], LZ, atol=1e-5)
    zero = lambda p: 0.
    bc = [[bottom] * 3 + [top] * 3, [0, 1, 2, 0, 1, 2], [zero] * 6]
    pb = Plasticity(mesh, vec=3, dim=3, ele_type="HEX8", dirichlet_bc_info=bc)
    is_top = onp.isclose(m["points"][:, 2], LZ)
    reactions, sol = [], None
    for s in scales:
        bc[2][-1] = (lambda d: (lambda p: d))(s * delta)
        pb.fe.update_Dirichlet_boundary_conditions(bc)
        opts = {"newton": {"linear": {"spsolve_solver": {}}, "tol": 1e-10}}
        if sol is not None:
            opts["newton"]["initial_guess"] = sol
        sol = solver(pb, opts)
        f = onp.asarray(pb.compute_residual(sol)[0])     # uses old history = same as converged
        reactions.append(float(f[is_top, 2].sum()))
        pb.update_stress_strain(sol[0])
    onp.savez(os.path.join(OUT, "jaxfem_j2.npz"), u=onp.asarray(sol[0]),
              reactions=onp.array(reactions))
    print("[j2] reactions", reactions)


def run(cls, E, nu, delta, nsteps, tag):
    m = onp.load(os.path.join(OUT, "mesh.npz"))
    mesh = Mesh(m["points"], m["cells"], ele_type="HEX8")
    bottom = lambda p: np.isclose(p[2], 0., atol=1e-5)
    top = lambda p: np.isclose(p[2], LZ, atol=1e-5)
    zero = lambda p: 0.
    sol = None
    for k in range(1, nsteps + 1):
        d = delta * k / nsteps
        bc = [[bottom] * 3 + [top] * 3, [0, 1, 2, 0, 1, 2], [zero] * 5 + [lambda p, d=d: d]]
        pb = cls(mesh, vec=3, dim=3, ele_type="HEX8", dirichlet_bc_info=bc,
                 additional_info=(E, nu))
        opts = {"newton": {"linear": {"spsolve_solver": {}}, "tol": 1e-10}}
        if sol is not None:
            opts["newton"]["initial_guess"] = sol
        sol = solver(pb, opts)
    u = onp.asarray(sol[0])
    f = onp.asarray(pb.compute_residual(sol)[0])
    is_top = onp.isclose(m["points"][:, 2], LZ)
    R = float(f[is_top, 2].sum())
    onp.savez(os.path.join(OUT, f"jaxfem_{tag}.npz"), u=u, reaction=R)
    print(f"[{tag}] reaction Fz = {R:.6e}")


if __name__ == "__main__":
    which = sys.argv[1:] or ["linear", "hyper", "j2"]
    if "linear" in which:
        run(LinearElasticity, 70.0e3, 0.3, 0.003, 1, "linear")
    if "hyper" in which:
        run(HyperElasticity, 1.0e3, 0.3, 0.6, 4, "hyper")
    if "j2" in which:
        run_j2(0.03, [0.2, 0.4, 0.6, 0.8, 1.0, 0.7, 0.4, 0.1, -0.2, -0.5])
