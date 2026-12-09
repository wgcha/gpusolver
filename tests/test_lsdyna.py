"""LS-DYNA .k reader: round trip, non-contiguous ids, comma format, two-card solids, include."""
import numpy as np

import gpusolver as gs
from gpusolver.io_lsdyna import read_k, write_k


def _box():
    return gs.box_hex8(2, 3, 4, 1.0, 1.5, 2.0)


def test_roundtrip_fixed_width(tmp_path):
    m = _box()
    rng = np.random.default_rng(0)
    nid = rng.permutation(np.arange(1000, 1000 + 7 * m.num_nodes, 7))
    top = np.where(np.isclose(m.points[:, 2], 2.0))[0]
    write_k(tmp_path / "a.k", m, node_ids=nid, node_sets={5: top})
    km = read_k(tmp_path / "a.k")
    # reader sorts by node id -> compare through ids
    order = np.argsort(nid)
    assert np.allclose(km.mesh.points, m.points[order])
    inv = np.empty_like(order); inv[order] = np.arange(len(order))
    assert np.array_equal(km.mesh.cells, inv[m.cells])
    assert np.allclose(km.mesh.points[km.node_sets[5], 2], 2.0)
    assert len(km.node_sets[5]) == len(top)
    gs.precompute_hex8(km.mesh)            # positive Jacobians


def test_comma_two_card_and_include(tmp_path):
    m = _box()
    with open(tmp_path / "nodes.k", "w") as fh:
        fh.write("*NODE\n")
        for k, (x, y, z) in enumerate(m.points):
            fh.write(f"{k + 1}, {x}, {y}, {z}\n")
    with open(tmp_path / "main.k", "w") as fh:
        fh.write("*KEYWORD\n$ comment\n*INCLUDE\nnodes.k\n*ELEMENT_SOLID\n")
        for e, c in enumerate(m.cells):
            fh.write(f"{e + 1:8d}{2:8d}\n" + "".join(f"{n + 1:8d}" for n in c) + f"{0:8d}{0:8d}\n")
        fh.write("*END\n")
    km = read_k(tmp_path / "main.k")
    assert np.allclose(km.mesh.points, m.points)
    assert np.array_equal(km.mesh.cells, m.cells)
    assert set(km.elem_parts) == {2}
