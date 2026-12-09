"""LS-DYNA keyword (.k) mesh reader / writer.

Supported keywords
- ``*NODE``                         nid, x, y, z
- ``*ELEMENT_SOLID``                8-node hexahedra (one-card "eid pid n1..n8" or
                                    two-card "eid pid" / "n1..n10" layout)
- ``*SET_NODE_LIST[_TITLE]``        node sets
- ``*PART``                         part titles and ids
- ``*INCLUDE``                      relative / absolute include files
Fixed-width (standard and ``LONG=Y`` / ``+`` long format) and comma-separated free
format. Other keywords are ignored. Degenerate solids (tets/prisms written as hexes)
are rejected because only HEX8 is implemented.
"""
import os
from dataclasses import dataclass, field

import numpy as np

from .mesh import Mesh


@dataclass
class KModel:
    mesh: Mesh
    node_ids: np.ndarray            # (nn,) LS-DYNA node id of each mesh node
    elem_ids: np.ndarray            # (ne,)
    elem_parts: np.ndarray          # (ne,) part id
    node_sets: dict = field(default_factory=dict)   # sid -> 0-based node indices
    parts: dict = field(default_factory=dict)       # pid -> title

    def nodes_of_set(self, sid):
        return self.node_sets[sid]

    def part_mask(self, pid):
        return self.elem_parts == pid


def _fields(line, widths, long):
    if "," in line:
        return [s.strip() for s in line.split(",")]
    if long:
        widths = [20] * len(widths)
    out, pos = [], 0
    for w in widths:
        out.append(line[pos:pos + w].strip())
        pos += w
    return out


def _f(s, default=0.0):
    return float(s.replace("D", "E").replace("d", "e")) if s else default


def _i(s, default=0):
    return int(float(s)) if s else default


def _read_cards(path, long=False):
    """Yield (keyword, data lines, long_format) blocks, following *INCLUDE."""
    base = os.path.dirname(os.path.abspath(path))
    with open(path, "r", errors="replace") as fh:
        raw = fh.read().splitlines()
    kw, lines, blk_long = None, [], long
    for line in raw + ["*END_OF_FILE_SENTINEL"]:
        if not line.strip() or line.lstrip().startswith("$"):
            continue
        if not line.startswith("*"):
            lines.append(line)
            continue
        if kw == "*INCLUDE":
            for inc in lines:
                yield from _read_cards(os.path.join(base, inc.strip()), long)
        elif kw is not None:
            yield kw, lines, blk_long
        head = line.split()
        if head[0].upper() == "*KEYWORD" and any(t.upper().startswith("LONG=Y") for t in head[1:]):
            long = True
        blk_long = long or head[0].endswith("+")
        kw, lines = head[0].upper().rstrip("+%"), []


def read_k(path):
    nodes, elems, sets, parts = {}, [], {}, {}
    for kw, lines, long in _read_cards(path):
        if kw == "*NODE":
            for ln in lines:
                f = _fields(ln, [8, 16, 16, 16], long)
                nodes[_i(f[0])] = (_f(f[1]), _f(f[2]), _f(f[3]))
        elif kw == "*ELEMENT_SOLID":
            i = 0
            while i < len(lines):
                f = [s for s in _fields(lines[i], [8] * 10, long)]
                nonblank = [s for s in f if s]
                if len(nonblank) <= 2:                           # two-card format
                    g = _fields(lines[i + 1], [8] * 10, long)
                    eid, pid, conn = _i(f[0]), _i(f[1]), [_i(s) for s in g[:8]]
                    i += 2
                else:
                    eid, pid, conn = _i(f[0]), _i(f[1]), [_i(s) for s in f[2:10]]
                    i += 1
                elems.append((eid, pid, conn))
        elif kw.startswith("*ELEMENT_SOLID"):
            raise NotImplementedError(f"{kw} (extra element cards) not supported")
        elif kw in ("*SET_NODE_LIST", "*SET_NODE_LIST_TITLE", "*SET_NODE"):
            ls = lines[1:] if kw.endswith("_TITLE") else lines
            sid = _i(_fields(ls[0], [10] * 5, long)[0])
            ids = []
            for ln in ls[1:]:
                ids += [_i(s) for s in _fields(ln, [10] * 8, long) if s and _i(s) > 0]
            sets[sid] = ids
        elif kw == "*PART":
            for j in range(0, len(lines) - 1, 2):
                pid = _i(_fields(lines[j + 1], [10] * 8, long)[0])
                parts[pid] = lines[j].strip()
    if not nodes or not elems:
        raise ValueError(f"{path}: no *NODE or *ELEMENT_SOLID data")
    node_ids = np.array(sorted(nodes), dtype=np.int64)
    index = {nid: k for k, nid in enumerate(node_ids)}
    points = np.array([nodes[n] for n in node_ids], dtype=np.float64)
    conn = np.array([[index[n] for n in c] for _, _, c in elems], dtype=np.int32)
    ndistinct = np.array([len(set(r)) for r in conn])
    if np.any(ndistinct < 8):
        raise NotImplementedError(
            f"{np.sum(ndistinct < 8)} degenerate solids (tet/prism) found; only HEX8 supported")
    return KModel(mesh=Mesh(points, conn), node_ids=node_ids,
                  elem_ids=np.array([e for e, _, _ in elems]),
                  elem_parts=np.array([p for _, p, _ in elems]),
                  node_sets={s: np.array([index[n] for n in ids], dtype=np.int64)
                             for s, ids in sets.items()},
                  parts=parts)


def write_k(path, mesh, node_ids=None, elem_ids=None, pid=1, node_sets=None, title="gpusolver"):
    """Write HEX8 mesh as a standard fixed-width keyword file (for tests / exchange)."""
    nn, ne = mesh.num_nodes, mesh.num_cells
    nid = np.arange(1, nn + 1) if node_ids is None else np.asarray(node_ids)
    eid = np.arange(1, ne + 1) if elem_ids is None else np.asarray(elem_ids)
    with open(path, "w") as fh:
        fh.write(f"*KEYWORD\n*TITLE\n{title}\n*PART\npart {pid}\n{pid:10d}{1:10d}{1:10d}\n*NODE\n")
        for k in range(nn):
            x, y, z = mesh.points[k]
            fh.write(f"{nid[k]:8d}{x:16.9e}{y:16.9e}{z:16.9e}\n")
        fh.write("*ELEMENT_SOLID\n")
        for k in range(ne):
            fh.write(f"{eid[k]:8d}{pid:8d}" + "".join(f"{nid[n]:8d}" for n in mesh.cells[k]) + "\n")
        for sid, idx in (node_sets or {}).items():
            fh.write(f"*SET_NODE_LIST\n{sid:10d}\n")
            ids = nid[np.asarray(idx)]
            for j in range(0, len(ids), 8):
                fh.write("".join(f"{v:10d}" for v in ids[j:j + 8]) + "\n")
        fh.write("*END\n")
