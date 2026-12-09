"""Material models as Warp functions (float64).

Each material provides three ``wp.func``:

* ``stress(F, s, p) -> P``          first Piola-Kirchhoff stress
* ``dstress(F, dF, s, p) -> dP``    directional derivative dP/dF : dF (consistent tangent)
* ``update(F, s, p) -> s_new``      history update after a converged increment

``s`` is the history (``State``, 16 float64) of the last converged increment;
``stress`` performs the return mapping from ``s`` internally (no side effects).

``p`` is a ``wp.array(dtype=wp.float64)`` of material parameters. Parameters are read
inside the functions, so ``wp.Tape`` back-propagates residual sensitivities directly
into ``p.grad`` (used by the adjoint gradient).
"""
from dataclasses import dataclass

import warp as wp

f64 = wp.float64

NSTATE = 16
State = wp.types.vector(length=NSTATE, dtype=wp.float64)   # per-quadrature-point history


@wp.func
def no_update(F: wp.mat33d, s: State, p: wp.array(dtype=f64)):
    return s


@wp.func
def lame(E: f64, nu: f64):
    lam = E * nu / ((f64(1.0) + nu) * (f64(1.0) - f64(2.0) * nu))
    mu = E / (f64(2.0) * (f64(1.0) + nu))
    return lam, mu


# ---------------------------------------------------------------- linear elastic
@wp.func
def linear_stress(F: wp.mat33d, s: State, p: wp.array(dtype=f64)):
    lam, mu = lame(p[0], p[1])
    I = wp.identity(n=3, dtype=f64)
    eps = f64(0.5) * (F + wp.transpose(F)) - I
    return lam * wp.trace(eps) * I + f64(2.0) * mu * eps


@wp.func
def linear_dstress(F: wp.mat33d, dF: wp.mat33d, s: State, p: wp.array(dtype=f64)):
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
def neohooke_stress(F: wp.mat33d, s: State, p: wp.array(dtype=f64)):
    mu, kappa = nh_moduli(p)
    J = wp.determinant(F)
    FiT = wp.transpose(wp.inverse(F))
    I1 = wp.ddot(F, F)
    Jm = wp.pow(J, f64(-2.0 / 3.0))
    return mu * Jm * (F - I1 / f64(3.0) * FiT) + kappa * (J - f64(1.0)) * J * FiT


@wp.func
def neohooke_dstress(F: wp.mat33d, dF: wp.mat33d, s: State, p: wp.array(dtype=f64)):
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


# ------------------------------------------------ small-strain J2 plasticity
# params: [E, nu, sig0, H, sinf, delta]
# yield stress  sy(a) = sig0 + H a + (sinf - sig0)(1 - exp(-delta a))   (linear + Voce)
# perfect plasticity: H = 0, sinf = sig0.
# state: s[0:6] plastic strain (xx, yy, zz, yz, xz, xy), s[6] equivalent plastic strain.
@wp.func
def sym_to_state(A: wp.mat33d, s: State):
    r = s
    r[0] = A[0, 0]
    r[1] = A[1, 1]
    r[2] = A[2, 2]
    r[3] = A[1, 2]
    r[4] = A[0, 2]
    r[5] = A[0, 1]
    return r


@wp.func
def state_to_sym(s: State):
    return wp.mat33d(s[0], s[5], s[4],
                     s[5], s[1], s[3],
                     s[4], s[3], s[2])


@wp.func
def j2_hardening(a: f64, p: wp.array(dtype=f64)):
    ex = wp.exp(-p[5] * a)
    y = p[2] + p[3] * a + (p[4] - p[2]) * (f64(1.0) - ex)
    dy = p[3] + (p[4] - p[2]) * p[5] * ex
    return y, dy


@wp.func
def j2_return(F: wp.mat33d, s: State, p: wp.array(dtype=f64)):
    """Radial return. Returns sigma, n_hat, dgamma, q_trial, H'(a_n+dgamma)."""
    lam, G = lame(p[0], p[1])
    K = lam + f64(2.0 / 3.0) * G
    I = wp.identity(n=3, dtype=f64)
    eps = f64(0.5) * (F + wp.transpose(F)) - I
    trE = wp.trace(eps)
    s_tr = f64(2.0) * G * (eps - trE / f64(3.0) * I - state_to_sym(s))
    nrm = wp.sqrt(wp.ddot(s_tr, s_tr))
    q_tr = wp.sqrt(f64(1.5)) * nrm
    a_n = s[6]
    y, dy = j2_hardening(a_n, p)
    dgam = f64(0.0)
    if q_tr - y > f64(0.0):
        for k in range(12):                      # local Newton, unrolled (differentiable)
            yk, dyk = j2_hardening(a_n + dgam, p)
            dgam = dgam + (q_tr - f64(3.0) * G * dgam - yk) / (f64(3.0) * G + dyk)
        y, dy = j2_hardening(a_n + dgam, p)
    n_hat = s_tr / wp.max(nrm, f64(1.0e-300))
    sig = K * trE * I + s_tr - (f64(2.0) * G * wp.sqrt(f64(1.5)) * dgam) * n_hat
    return sig, n_hat, dgam, q_tr, dy


@wp.func
def j2_stress(F: wp.mat33d, s: State, p: wp.array(dtype=f64)):
    sig, n_hat, dgam, q_tr, dy = j2_return(F, s, p)
    return sig


@wp.func
def j2_dstress(F: wp.mat33d, dF: wp.mat33d, s: State, p: wp.array(dtype=f64)):
    sig, n_hat, dgam, q_tr, dy = j2_return(F, s, p)
    lam, G = lame(p[0], p[1])
    K = lam + f64(2.0 / 3.0) * G
    I = wp.identity(n=3, dtype=f64)
    de = f64(0.5) * (dF + wp.transpose(dF))
    trd = wp.trace(de)
    dd = de - trd / f64(3.0) * I
    theta = f64(1.0)
    thb = f64(0.0)
    if dgam > f64(0.0):
        theta = f64(1.0) - f64(3.0) * G * dgam / q_tr
        thb = f64(3.0) * G / (f64(3.0) * G + dy) - (f64(1.0) - theta)
    return K * trd * I + (f64(2.0) * G * theta) * dd         - (f64(2.0) * G * thb * wp.ddot(n_hat, dd)) * n_hat


@wp.func
def j2_update(F: wp.mat33d, s: State, p: wp.array(dtype=f64)):
    sig, n_hat, dgam, q_tr, dy = j2_return(F, s, p)
    r = sym_to_state(state_to_sym(s) + (wp.sqrt(f64(1.5)) * dgam) * n_hat, s)
    r[6] = s[6] + dgam
    return r


@dataclass(frozen=True)
class Material:
    name: str
    stress: object
    dstress: object
    update: object
    param_names: tuple
    path_dependent: bool = False


LinearElastic = Material("linear_elastic", linear_stress, linear_dstress, no_update, ("E", "nu"))
NeoHookean = Material("neo_hookean", neohooke_stress, neohooke_dstress, no_update, ("E", "nu"))

J2SmallStrain = Material("j2_small_strain", j2_stress, j2_dstress, j2_update,
                         ("E", "nu", "sig0", "H", "sinf", "delta"), path_dependent=True)
