"""Mesh generation and reference-element precomputation (NumPy, float64).

HEX8 node ordering follows the usual VTK/Abaqus convention
(0,0,0),(1,0,0),(1,1,0),(0,1,0),(0,0,1),(1,0,1),(1,1,1),(0,1,1),
which is also what JAX-FEM's ``box_mesh`` produces, so meshes can be shared.
"""
from dataclasses import dataclass

import numpy as np

_HEX8_XI = np.array(
    [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], dtype=np.float64)


@dataclass
class Mesh:
    points: np.ndarray  # (nn, 3) float64
    cells: np.ndarray   # (ne, 8) int32

    @property
    def num_nodes(self):
        return self.points.shape[0]

    @property
    def num_cells(self):
        return self.cells.shape[0]

    def save(self, path):
        np.savez(path, points=self.points, cells=self.cells)

    @staticmethod
    def load(path):
        d = np.load(path)
        return Mesh(d["points"].astype(np.float64), d["cells"].astype(np.int32))


def box_hex8(nx, ny, nz, lx, ly, lz):
    """Structured HEX8 box mesh, identical to jax_fem.generate_mesh.box_mesh."""
    x = np.linspace(0, lx, nx + 1)
    y = np.linspace(0, ly, ny + 1)
    z = np.linspace(0, lz, nz + 1)
    xv, yv, zv = np.meshgrid(x, y, z, indexing="ij")
    points = np.stack((xv, yv, zv), axis=3).reshape(-1, 3)
    ids = np.arange(len(points)).reshape(nx + 1, ny + 1, nz + 1)
    c = np.stack((ids[:-1, :-1, :-1], ids[1:, :-1, :-1], ids[1:, 1:, :-1], ids[:-1, 1:, :-1],
                  ids[:-1, :-1, 1:], ids[1:, :-1, 1:], ids[1:, 1:, 1:], ids[:-1, 1:, 1:]),
                 axis=3).reshape(-1, 8)
    return Mesh(points.astype(np.float64), c.astype(np.int32))


def hex8_gauss(order=2):
    g, w = np.polynomial.legendre.leggauss(order)
    pts = np.array([[a, b, c] for a in g for b in g for c in g])
    wts = np.array([wa * wb * wc for wa in w for wb in w for wc in w])
    return pts, wts


def hex8_shape(xi):
    """Shape functions N (nq,8) and reference gradients dN/dxi (nq,8,3)."""
    xi = np.atleast_2d(xi)
    s = 1.0 + xi[:, None, :] * _HEX8_XI[None, :, :]          # (nq,8,3)
    N = 0.125 * s.prod(axis=2)
    dN = np.empty(s.shape)
    for d in range(3):
        o = [k for k in range(3) if k != d]
        dN[:, :, d] = 0.125 * _HEX8_XI[None, :, d] * s[:, :, o[0]] * s[:, :, o[1]]
    return N, dN


def precompute_hex8(mesh, order=2):
    """Physical shape-function gradients dN/dX (ne,nq,8,3) and JxW (ne,nq)."""
    xi, w = hex8_gauss(order)
    _, dNdxi = hex8_shape(xi)                                   # (nq,8,3)
    X = mesh.points[mesh.cells]                                 # (ne,8,3)
    J = np.einsum("eai,qaj->eqij", X, dNdxi)                    # dX_i/dxi_j
    detJ = np.linalg.det(J)
    if np.any(detJ <= 0):
        raise ValueError("non-positive Jacobian in mesh")
    Jinv = np.linalg.inv(J)
    dNdX = np.einsum("qaj,eqji->eqai", dNdxi, Jinv)
    return dNdX, detJ * w[None, :]
