"""Material models as Warp functions (float64).

Each material provides two ``wp.func``:

* ``stress(F, p) -> P``            first Piola-Kirchhoff stress
* ``dstress(F, dF, p) -> dP``      directional derivative dP/dF : dF (consistent tangent)

``p`` is a ``wp.array(dtype=wp.float64)`` of material parameters. Parameters are read
inside the functions, so ``wp.Tape`` back-propagates residual sensitivities directly
into ``p.grad`` (used by the adjoint gradient).
"""
from dataclasses import dataclass

import warp as wp

f64 = wp.float64


@wp.func
def lame(E: f64, nu: f64):
    lam = E * nu / ((f64(1.0) + nu) * (f64(1.0) - f64(2.0) * nu))
    mu = E / (f64(2.0) * (f64(1.0) + nu))
    return lam, mu


# ---------------------------------------------------------------- linear elastic
@wp.func
def linear_stress(F: wp.mat33d, p: wp.array(dtype=f64)):
    lam, mu = lame(p[0], p[1])
    I = wp.identity(n=3, dtype=f64)
    eps = f64(0.5) * (F + wp.transpose(F)) - I
    return lam * wp.trace(eps) * I + f64(2.0) * mu * eps


@wp.func
def linear_dstress(F: wp.mat33d, dF: wp.mat33d, p: wp.array(dtype=f64)):
    lam, mu = lame(p[0], p[1])
    I = wp.identity(n=3, dtype=f64)
    return lam * wp.trace(dF) * I + mu * (dF + wp.transpose(dF))


# ------------------------------------------- compressible Neo-Hookean (JAX-FEM form)
# psi = mu/2 (J^{-2/3} I1 - 3) + kappa/2 (J - 1)^2
@wp.func
def nh_moduli(p: wp.array(dtype=f64)):
    E = p[0]
    nu = p[1]
    mu = E / (f64(2.0) * (f64(1.0) + nu))
    kappa = E / (f64(3.0) * (f64(1.0) - f64(2.0) * nu))
    return mu, kappa


@wp.func
def neohooke_stress(F: wp.mat33d, p: wp.array(dtype=f64)):
    mu, kappa = nh_moduli(p)
    J = wp.determinant(F)
    FiT = wp.transpose(wp.inverse(F))
    I1 = wp.ddot(F, F)
    Jm = wp.pow(J, f64(-2.0 / 3.0))
    return mu * Jm * (F - I1 / f64(3.0) * FiT) + kappa * (J - f64(1.0)) * J * FiT


@wp.func
def neohooke_dstress(F: wp.mat33d, dF: wp.mat33d, p: wp.array(dtype=f64)):
    mu, kappa = nh_moduli(p)
    J = wp.determinant(F)
    FiT = wp.transpose(wp.inverse(F))
    I1 = wp.ddot(F, F)
    Jm = wp.pow(J, f64(-2.0 / 3.0))
    tr = wp.ddot(FiT, dF)                       # tr(F^-1 dF) = dJ/J
    FdF = wp.ddot(F, dF)
    G = FiT * wp.transpose(dF) * FiT            # -(d F^-T)
    t1 = (f64(-2.0 / 3.0) * tr) * (F - I1 / f64(3.0) * FiT) + dF \
        - (f64(2.0 / 3.0) * FdF) * FiT + (I1 / f64(3.0)) * G
    t2 = (f64(2.0) * J * J - J) * tr * FiT - (J * J - J) * G
    return mu * Jm * t1 + kappa * t2


@dataclass(frozen=True)
class Material:
    name: str
    stress: object
    dstress: object
    param_names: tuple


LinearElastic = Material("linear_elastic", linear_stress, linear_dstress, ("E", "nu"))
NeoHookean = Material("neo_hookean", neohooke_stress, neohooke_dstress, ("E", "nu"))
