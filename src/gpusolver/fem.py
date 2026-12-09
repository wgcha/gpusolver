"""HEX8 total-Lagrangian solid FEM on Warp: residual / tangent assembly, Dirichlet BC,
Newton-Raphson static solver, adjoint gradient w.r.t. material parameters.

All device data are float64. Displacements and forces are ``wp.array(dtype=wp.vec3d)``
of length ``num_nodes``; the tangent is a 3x3-block BSR matrix (``wp.mat33d``).
"""
import numpy as np
import warp as wp
import warp.sparse as wps
from warp.optim.linear import cg, preconditioner

from .mesh import precompute_hex8
from .materials import State

f64 = wp.float64


# ------------------------------------------------------------------ kernel factory
_KERNEL_CACHE = {}


def make_kernels(material):
    if material.name in _KERNEL_CACHE:
        return _KERNEL_CACHE[material.name]
    stress = material.stress
    dstress = material.dstress
    update = material.update

    @wp.func
    def deformation_gradient(u: wp.array(dtype=wp.vec3d), cells: wp.array2d(dtype=wp.int32),
                             dNdX: wp.array3d(dtype=wp.vec3d), e: int, q: int):
        F = wp.identity(n=3, dtype=f64)
        for a in range(8):                       # unrolled -> differentiable
            F = F + wp.outer(u[cells[e, a]], dNdX[e, q, a])
        return F

    @wp.kernel(module="unique")
    def internal_force(u: wp.array(dtype=wp.vec3d), cells: wp.array2d(dtype=wp.int32),
                       dNdX: wp.array3d(dtype=wp.vec3d), JxW: wp.array2d(dtype=f64),
                       state: wp.array2d(dtype=State), p: wp.array(dtype=f64),
                       f: wp.array(dtype=wp.vec3d)):
        e, q = wp.tid()
        F = deformation_gradient(u, cells, dNdX, e, q)
        P = stress(F, state[e, q], p)
        w = JxW[e, q]
        for a in range(8):
            wp.atomic_add(f, cells[e, a], (P @ dNdX[e, q, a]) * w)

    @wp.kernel(module="unique", enable_backward=False)
    def tangent(u: wp.array(dtype=wp.vec3d), cells: wp.array2d(dtype=wp.int32),
                dNdX: wp.array3d(dtype=wp.vec3d), JxW: wp.array2d(dtype=f64),
                state: wp.array2d(dtype=State), p: wp.array(dtype=f64),
                blk: wp.array2d(dtype=wp.int32), K: wp.array(dtype=wp.mat33d)):
        e, q = wp.tid()
        F = deformation_gradient(u, cells, dNdX, e, q)
        s = state[e, q]
        w = JxW[e, q]
        e0 = wp.vec3d(f64(1.0), f64(0.0), f64(0.0))
        e1 = wp.vec3d(f64(0.0), f64(1.0), f64(0.0))
        e2 = wp.vec3d(f64(0.0), f64(0.0), f64(1.0))
        nb = int(8)
        for b in range(nb):                      # dynamic loops: keep code size small
            gb = dNdX[e, q, b]
            dP0 = dstress(F, wp.outer(e0, gb), s, p)
            dP1 = dstress(F, wp.outer(e1, gb), s, p)
            dP2 = dstress(F, wp.outer(e2, gb), s, p)
            for a in range(nb):
                ga = dNdX[e, q, a]
                Kab = wp.matrix_from_cols(dP0 @ ga, dP1 @ ga, dP2 @ ga) * w
                wp.atomic_add(K, blk[e, a * 8 + b], Kab)

    @wp.kernel(module="unique", enable_backward=False)
    def update_state(u: wp.array(dtype=wp.vec3d), cells: wp.array2d(dtype=wp.int32),
                     dNdX: wp.array3d(dtype=wp.vec3d), state_old: wp.array2d(dtype=State),
                     p: wp.array(dtype=f64), state_new: wp.array2d(dtype=State)):
        e, q = wp.tid()
        F = deformation_gradient(u, cells, dNdX, e, q)
        state_new[e, q] = update(F, state_old[e, q], p)

    @wp.kernel(module="unique", enable_backward=False)
    def stress_volume(u: wp.array(dtype=wp.vec3d), cells: wp.array2d(dtype=wp.int32),
                      dNdX: wp.array3d(dtype=wp.vec3d), JxW: wp.array2d(dtype=f64),
                      state: wp.array2d(dtype=State), p: wp.array(dtype=f64),
                      out: wp.array(dtype=wp.mat33d)):
        # reference-volume integral of the material stress output (1st PK; = sigma for
        # small-strain models)
        e, q = wp.tid()
        F = deformation_gradient(u, cells, dNdX, e, q)
        P = stress(F, state[e, q], p)
        wp.atomic_add(out, 0, P * JxW[e, q])

    k = (internal_force, tangent, update_state, stress_volume)
    _KERNEL_CACHE[material.name] = k
    return k


# ------------------------------------------------------------------ generic kernels
@wp.kernel
def _apply_dirichlet_K(K: wp.array(dtype=wp.mat33d), brow: wp.array(dtype=wp.int32),
                       bcol: wp.array(dtype=wp.int32), free: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    r = brow[i]
    c = bcol[i]
    B = wp.diag(free[r]) * K[i] * wp.diag(free[c])
    if r == c:
        one = wp.vec3d(f64(1.0), f64(1.0), f64(1.0))
        B = B + wp.diag(one - free[r])
    K[i] = B


@wp.kernel
def _mask(x: wp.array(dtype=wp.vec3d), m: wp.array(dtype=wp.vec3d), s: f64,
          y: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    y[i] = s * wp.cw_mul(x[i], m[i])


@wp.kernel
def _axpy(x: wp.array(dtype=wp.vec3d), a: f64, y: wp.array(dtype=wp.vec3d)):
    i = wp.tid()
    y[i] = y[i] + a * x[i]


# ------------------------------------------------------------------ problem
class SolidProblem:
    """Quasi-static solid problem on a HEX8 mesh.

    Parameters
    ----------
    mesh : gpusolver.mesh.Mesh
    material : gpusolver.materials.Material
    params : sequence of float, material parameters (see ``material.param_names``)
    fixed : (nn,3) bool, Dirichlet-constrained dofs
    """

    def __init__(self, mesh, material, params, fixed, device=None, quad_order=2):
        self.device = wp.get_device(device)
        self.mesh = mesh
        self.material = material
        nn, ne = mesh.num_nodes, mesh.num_cells
        self.nn = nn
        dNdX, JxW = precompute_hex8(mesh, quad_order)
        self.nq = JxW.shape[1]
        d = self.device
        self.cells = wp.array(mesh.cells, dtype=wp.int32, device=d)
        self.dNdX = wp.array(dNdX, dtype=wp.vec3d, device=d)
        self.JxW = wp.array(JxW, dtype=f64, device=d)
        self.params = wp.array(np.asarray(params, np.float64), dtype=f64, device=d,
                               requires_grad=True)
        self.fixed_np = np.asarray(fixed, bool)
        self.free = wp.array((~self.fixed_np).astype(np.float64), dtype=wp.vec3d, device=d)
        self.fixed = wp.array(self.fixed_np.astype(np.float64), dtype=wp.vec3d, device=d)
        self._kf, self._kK, self._kupd, self._ksig = make_kernels(material)
        self.state = wp.zeros((ne, self.nq), dtype=State, device=d)
        self._state_tmp = wp.zeros_like(self.state)
        self._build_sparsity()

    # ---------------------------------------------------------------- sparsity
    def _build_sparsity(self):
        c = self.mesh.cells.astype(np.int64)
        nn = self.nn
        key = (c[:, :, None] * nn + c[:, None, :]).reshape(-1)      # (ne*64) a-major
        uniq, inv = np.unique(key, return_inverse=True)
        rows = (uniq // nn).astype(np.int32)
        cols = (uniq % nn).astype(np.int32)
        d = self.device
        K = wps.bsr_zeros(nn, nn, wp.mat33d, device=d)
        wps.bsr_set_from_triplets(K, wp.array(rows, dtype=wp.int32, device=d),
                                  wp.array(cols, dtype=wp.int32, device=d),
                                  wp.zeros(len(uniq), dtype=wp.mat33d, device=d),
                                  prune_numerical_zeros=False)
        assert K.nnz == len(uniq)
        assert np.array_equal(K.columns.numpy()[:K.nnz], cols)
        self.K = K
        self.blk = wp.array(inv.reshape(-1, 64).astype(np.int32), dtype=wp.int32, device=d)
        self.brow = wp.array(rows, dtype=wp.int32, device=d)
        self.bcol = wp.array(cols, dtype=wp.int32, device=d)

    # ---------------------------------------------------------------- assembly
    def zeros(self, requires_grad=False):
        return wp.zeros(self.nn, dtype=wp.vec3d, device=self.device, requires_grad=requires_grad)

    def internal_force(self, u, f=None):
        if f is None:
            f = self.zeros()
        else:
            f.zero_()
        wp.launch(self._kf, dim=(self.mesh.num_cells, self.nq),
                  inputs=[u, self.cells, self.dNdX, self.JxW, self.state, self.params], outputs=[f],
                  device=self.device)
        return f

    def assemble_tangent(self, u, apply_bc=True):
        self.K.values.zero_()
        wp.launch(self._kK, dim=(self.mesh.num_cells, self.nq),
                  inputs=[u, self.cells, self.dNdX, self.JxW, self.state, self.params, self.blk],
                  outputs=[self.K.values], device=self.device)
        if apply_bc:
            self.apply_bc_to_K()
        return self.K

    def apply_bc_to_K(self):
        wp.launch(_apply_dirichlet_K, dim=self.K.nnz,
                  inputs=[self.K.values, self.brow, self.bcol, self.free], device=self.device)

    def mask_free(self, x, scale=1.0, out=None):
        out = self.zeros() if out is None else out
        wp.launch(_mask, dim=self.nn, inputs=[x, self.free, f64(scale)], outputs=[out],
                  device=self.device)
        return out

    # ---------------------------------------------------------------- linear solve
    def linear_solve(self, b, x, solver="cg", tol=1e-10, maxiter=20000):
        """Solve (BC-applied) K x = b."""
        if solver == "cg":
            x.zero_()
            M = preconditioner(self.K, "diag")
            it, err, atol = cg(self.K, b, x, tol=tol, maxiter=maxiter, M=M, use_cuda_graph=False)
            return int(it)
        if solver == "direct":                   # CPU reference path (small problems)
            import scipy.sparse as sp
            import scipy.sparse.linalg as spla
            A = self.to_scipy()
            x.assign(spla.spsolve(A.tocsc(), b.numpy().reshape(-1)).reshape(-1, 3))
            return 1
        raise ValueError(solver)

    def to_scipy(self):
        import scipy.sparse as sp
        K = self.K
        return sp.bsr_matrix((K.values.numpy()[:K.nnz], K.columns.numpy()[:K.nnz],
                              K.offsets.numpy()), shape=(3 * self.nn, 3 * self.nn))

    # ---------------------------------------------------------------- Newton
    def solve_static(self, u_bc, nsteps=1, tol=1e-9, maxit=25, solver="cg", u0=None,
                     verbose=True, scales=None, c=None):
        """Newton-Raphson with linear load stepping of prescribed displacements ``u_bc``.

        ``scales``: optional load-path factors (e.g. loading/unloading); default
        ``[1/nsteps, 2/nsteps, ..., 1]``. History variables are committed after every
        converged increment. If ``c`` (nn,3) is given, the weighted reaction sum(c*f_int)
        of each increment is returned in ``self.reactions``.

        Returns displacement ``u`` (wp.array vec3d) and a list of convergence histories.
        """
        if scales is None:
            scales = [k / nsteps for k in range(1, nsteps + 1)]
        nsteps = len(scales)
        self.reactions = []
        u_bc = np.asarray(u_bc, np.float64)
        u = self.zeros() if u0 is None else u0
        r = self.zeros()
        du = self.zeros()
        hist = []
        for step, sc in enumerate(scales, start=1):
            # consistent predictor: du_f = -K_ff^-1 K_fc du_c (tangent at converged state)
            un = u.numpy()
            dc = np.zeros_like(un)
            dc[self.fixed_np] = sc * u_bc[self.fixed_np] - un[self.fixed_np]
            dcw = wp.array(dc, dtype=wp.vec3d, device=self.device)
            self.assemble_tangent(u, apply_bc=False)
            self.mask_free(wps.bsr_mv(self.K, dcw), -1.0, out=r)
            self.apply_bc_to_K()
            self.linear_solve(r, du, solver=solver)
            u.assign(un + dc + du.numpy())
            h = []
            for it in range(maxit):
                f = self.internal_force(u)
                self.mask_free(f, -1.0, out=r)
                fn = f.numpy()
                rn = np.linalg.norm(r.numpy())
                ref = max(np.linalg.norm(fn[self.fixed_np]), 1e-30)
                h.append(rn / ref)
                if verbose:
                    print(f"  step {step}/{nsteps} it {it}: |r|/|f_c| = {rn / ref:.3e}")
                if rn / ref < tol:
                    break
                self.assemble_tangent(u)
                lit = self.linear_solve(r, du, solver=solver)
                wp.launch(_axpy, dim=self.nn, inputs=[du, f64(1.0)], outputs=[u],
                          device=self.device)
            else:
                raise RuntimeError(f"Newton did not converge at step {step}: {h[-3:]}")
            hist.append(h)
            if c is not None:
                self.reactions.append(float((np.asarray(c) * fn).sum()))
            self.commit_state(u)
        return u, hist

    # ---------------------------------------------------------------- adjoint
    def reaction_gradient(self, u, c, solver="cg"):
        """Gradient of the weighted reaction R = sum(c * f_int(u)) w.r.t. material params,
        at an equilibrium state u. ``c`` (nn,3) must be nonzero only on fixed dofs.

        dR/dθ = (c - λ)^T ∂f/∂θ  with  K_ff λ_f = K_fc c  (K symmetric).
        Path-independent materials only (history adjoint: see docs/design.md roadmap).
        """
        if self.material.path_dependent:
            raise NotImplementedError("reaction_gradient: path-dependent material")
        c = wp.array(np.asarray(c, np.float64), dtype=wp.vec3d, device=self.device)
        K = self.assemble_tangent(u, apply_bc=False)
        Kc = wps.bsr_mv(K, c)
        rhs = self.mask_free(Kc)
        self.apply_bc_to_K()
        lam = self.zeros()
        self.linear_solve(rhs, lam, solver=solver)
        v = c.numpy() - lam.numpy()
        # vector-Jacobian product v^T df/dθ via Warp reverse mode
        self.params.grad.zero_()
        f = self.zeros(requires_grad=True)
        tape = wp.Tape()
        with tape:
            wp.launch(self._kf, dim=(self.mesh.num_cells, self.nq),
                      inputs=[u, self.cells, self.dNdX, self.JxW, self.state, self.params], outputs=[f],
                      device=self.device)
        tape.backward(grads={f: wp.array(v, dtype=wp.vec3d, device=self.device)})
        g = self.params.grad.numpy().copy()
        tape.zero()
        return g

    # ---------------------------------------------------------------- history
    def commit_state(self, u):
        """Update history variables from converged u (state_old -> state_new)."""
        wp.launch(self._kupd, dim=(self.mesh.num_cells, self.nq),
                  inputs=[u, self.cells, self.dNdX, self.state, self.params],
                  outputs=[self._state_tmp], device=self.device)
        self.state, self._state_tmp = self._state_tmp, self.state

    def reset_state(self):
        self.state.zero_()

    def average_stress(self, u):
        """Reference-volume average of the material stress (1st PK; sigma for small-strain
        models) at u with the committed history. After ``commit_state(u)`` this returns the
        converged stress of that increment (the return map from the updated history is
        elastic)."""
        out = wp.zeros(1, dtype=wp.mat33d, device=self.device)
        wp.launch(self._ksig, dim=(self.mesh.num_cells, self.nq),
                  inputs=[u, self.cells, self.dNdX, self.JxW, self.state, self.params],
                  outputs=[out], device=self.device)
        return out.numpy()[0] / float(self.JxW.numpy().sum())

    def set_params(self, params):
        self.params.assign(np.asarray(params, np.float64))
