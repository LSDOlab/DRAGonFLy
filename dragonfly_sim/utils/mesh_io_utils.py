"""
Mesh input: dolfinx meshes from XDMF files or from structured CGNS grids.

A structured multi-block CGNS grid of a 2D case is often stored as a 3D grid
one cell thick in span (e.g. ONERA's OAT15A grids). read_cgns_planar reads it
with PyVista (VTK's CGNS reader), keeps one span plane of every block as
quadrilaterals, merges the nodes the blocks share, and finds the wall and far
field edges from the CGNS boundary condition families. read_cgns_volume reads
a 3D grid (e.g. the Simple Transonic Wing's wing_vol_L*.cgns) into one
hexahedral mesh the same way. read_cgns_unstructured reads an unstructured
mixed-element zone (tetrahedra, pyramids, prisms, hexahedra) and splits every
cell into tetrahedra, conforming and without new nodes (split_cells_to_tets),
with its BC patches. cgns_to_dolfinx_mesh turns any of them into a
distributed dolfinx mesh in memory: no intermediate file.

Boundary tags: load_dolfinx_mesh also reads the boundary facet tags a mesh
file carries (an XDMF "Facet tags" grid, the physical groups of a gmsh .msh,
the Wall and Farfield families of a planar CGNS grid) and stores them on the
returned mesh with attach_facet_tags, where core/mesh_manager.py:Mesh finds
them. They can define the wall and symmetry boundaries in place of a function
of the facet midpoints (DG_windtunnel_model's wall_tags and symmetry_tags).

Block interface nodes are merged by EXACT coordinate match, which holds for
grids whose 1-to-1 interfaces were written point-matched (Pointwise exports
are); a grid that needs a tolerance merge fails the boundary check below.
"""
import os
import xml.etree.ElementTree as ET

import numpy as np
from mpi4py import MPI
import basix.ufl
import dolfinx


def _plane_points(grid, plane_index):
    """Points of k-plane `plane_index` of a StructuredGrid, shape (nj, ni, 3)."""
    ni, nj, nk = grid.dimensions
    if nk > 2:
        raise ValueError("block has {} nodes in its third index direction; only grids one cell "
                         "thick (or planar) can be reduced to 2D".format(nk))
    k = min(plane_index, nk - 1)
    # VTK structured points run i fastest, then j, then k
    return np.asarray(grid.points).reshape(nk, nj, ni, 3)[k]


def _block_quads(nj, ni, offset):
    """Quads of an nj x ni node block in dolfinx ordering [(i,j), (i+1,j), (i,j+1), (i+1,j+1)]."""
    idx = offset + np.arange(nj * ni).reshape(nj, ni)
    return np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]], axis=-1).reshape(-1, 4)


def _signed_areas(points, quads):
    """Signed areas of quads in dolfinx ordering (positive: counterclockwise)."""
    p0, p1, p2, p3 = (points[quads[:, i]] for i in range(4))
    d1, d2 = p3 - p0, p2 - p1
    return 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])


def _quad_edges(quads):
    """The four edges of every quad (dolfinx ordering), as sorted node pairs."""
    e = np.concatenate([quads[:, [0, 1]], quads[:, [1, 3]], quads[:, [3, 2]], quads[:, [2, 0]]])
    return np.sort(e, axis=1)


def _family_patch_lines(reader, family, plane_index):
    """Points of every boundary patch of `family`, cut at the span plane: a list
    of (n, 3) arrays, one node line per patch, in order along the line."""
    reader.disable_all_families()
    reader.reader.SetFamilyArrayStatus(family, 1)
    lines = []
    for zone in reader.read()["Base"]:
        if zone is None or "Patches" not in zone.keys():
            continue
        for patch in zone["Patches"]:
            pts = _plane_points(patch, plane_index)
            if min(pts.shape[:2]) != 1:
                raise ValueError("a {} patch is not a line at the span plane (node grid {} x {}): "
                                 "it lies in the plane itself".format(family, *pts.shape[:2]))
            lines.append(pts.reshape(-1, 3))
    return lines


def merge_structured_blocks(blocks):
    """
    Merge 2D structured node blocks into one quad mesh.

    blocks: list of (nj, ni, 2) node arrays. Returns (points (N, 2), quads
    (M, 4) in dolfinx ordering, counterclockwise). Nodes shared by blocks are
    merged by exact coordinate match; a block whose (i, j) axes are left-handed
    has its quads flipped.
    """
    quads, offset = [], 0
    raw = np.concatenate([b.reshape(-1, 2) for b in blocks])
    for b in blocks:
        nj, ni = b.shape[:2]
        q = _block_quads(nj, ni, offset)
        if _signed_areas(raw, q).sum() < 0:
            q = q[:, [1, 0, 3, 2]]
        quads.append(q)
        offset += nj * ni
    points, inverse = np.unique(raw, axis=0, return_inverse=True)
    quads = inverse.reshape(-1)[np.concatenate(quads)]
    return points, quads


def truncate_farfield(data, radius, center=(0.5, 0.0)):
    """
    Cut a planar grid (read_cgns_planar's dict, scaled to the chord) down to
    the cells whose nodes all lie within `radius` chords of `center` (mid-chord
    by default); the boundary this leaves outside the wall becomes the far
    field. Unused nodes are dropped. Returns a new dict, with the kept cells'
    indices in the original grid as "kept_cells".

    Grids such as ONERA's Rizzi grids reach ~5e4 chords: their outermost cells
    are so large that round-off in their residual rows (~eps |K| |U| / dt)
    puts a floor under the residual norm of a time step far above the
    accuracy the solution has elsewhere.
    """
    points, quads = data["points"], data["quads"]
    r = np.linalg.norm(points - np.asarray(center), axis=1)
    keep = np.all(r[quads] <= radius, axis=1)
    if not keep.any():
        raise ValueError("no cell lies within {} chords".format(radius))
    kept = quads[keep]
    used = np.unique(kept)
    new_index = -np.ones(len(points), dtype=np.int64)
    new_index[used] = np.arange(len(used))
    kept = new_index[kept]
    wall = new_index[data["wall_edges"]]
    if np.any(wall < 0):
        raise ValueError("the far-field radius {} cuts through wall cells".format(radius))
    edges, counts = np.unique(np.sort(_quad_edges(kept), axis=1), axis=0, return_counts=True)
    wall_set = {tuple(e) for e in np.sort(wall, axis=1)}
    farfield = np.array([e for e in edges[counts == 1] if tuple(e) not in wall_set], dtype=np.int64)
    out = dict(data, points=points[used], quads=kept, wall_edges=wall, farfield_edges=farfield,
               kept_cells=np.nonzero(keep)[0], farfield_radius=float(radius))
    return out


def read_cgns_planar(cgns_path, plane_index=0, wall_family="Wall", farfield_family="Farfield",
                     scale_to_chord=True, farfield_radius=None):
    """
    Read a structured multi-block CGNS grid that is one cell thick (or planar)
    and reduce it to a 2D quadrilateral mesh. Serial.

    plane_index: which span plane of every block to keep (0 or 1). The span
    direction is the coordinate axis that is constant on that plane; the other
    two, in ascending order, become (x, y) -- an X-Z airfoil grid maps
    (X, Z) -> (x, y).

    scale_to_chord: shift the points so the wall's leading edge (its smallest
    x) is at x = 0 and scale them by 1 / chord, the wall's x extent.

    farfield_radius: if given (in chords; needs scale_to_chord), keep only
    the cells within this distance of mid-chord (truncate_farfield).

    Returns a dict: points (N, 2), quads (M, 4) (dolfinx ordering,
    counterclockwise), wall_edges and farfield_edges (node index pairs),
    chord (in the file's units), n_raw_points (before merging).

    Raises ValueError if a cell has non-positive area, an edge has more than
    two cells, or the boundary edges are not exactly the wall and far field
    edges.
    """
    import pyvista as pv

    if not os.path.isfile(cgns_path):
        raise FileNotFoundError(cgns_path)
    reader = pv.get_reader(cgns_path)
    planes = [_plane_points(zone["Internal"], plane_index) for zone in reader.read()["Base"]]

    span_axes = [ax for ax in range(3) if all(np.ptp(p[..., ax]) == 0 for p in planes)]
    if len(span_axes) != 1 or len({p[0, 0, span_axes[0]] for p in planes}) != 1:
        raise ValueError("the span plane is not one coordinate plane shared by all blocks")
    in_plane = [ax for ax in range(3) if ax != span_axes[0]]
    points, quads = merge_structured_blocks([p[..., in_plane] for p in planes])
    n_raw = sum(p.shape[0] * p.shape[1] for p in planes)

    # boundary edges from the CGNS families, as merged node index pairs
    lookup = {tuple(x): i for i, x in enumerate(points)}
    reader.load_boundary_patch = True
    edges = {}
    for name, family in (("wall", wall_family), ("farfield", farfield_family)):
        pairs = []
        for line in _family_patch_lines(reader, family, plane_index):
            try:
                ids = np.array([lookup[tuple(x)] for x in line[:, in_plane]])
            except KeyError:
                raise ValueError("a {} patch node is not a grid node".format(family)) from None
            pairs.append(np.column_stack([ids[:-1], ids[1:]]))
        if not pairs:
            raise ValueError("no boundary patches of family '{}' in {}".format(family, cgns_path))
        edges[name] = np.concatenate(pairs)

    # checks
    areas = _signed_areas(points, quads)
    if not np.all(areas > 0):
        raise ValueError("{} cells have non-positive area".format(int(np.sum(areas <= 0))))
    all_edges, counts = np.unique(_quad_edges(quads), axis=0, return_counts=True)
    if counts.max() > 2:
        raise ValueError("{} edges have more than two cells".format(int(np.sum(counts > 2))))
    bdry = {tuple(e) for e in all_edges[counts == 1]}
    tagged = [{tuple(e) for e in np.sort(edges[k], axis=1)} for k in ("wall", "farfield")]
    if tagged[0] & tagged[1] or tagged[0] | tagged[1] != bdry:
        raise ValueError("the boundary edges are not exactly the {} and {} edges ({} boundary, {} "
                         "{}, {} {})".format(wall_family, farfield_family, len(bdry), len(tagged[0]),
                                             wall_family, len(tagged[1]), farfield_family))

    wall_x = points[np.unique(edges["wall"]), 0]
    chord = float(wall_x.max() - wall_x.min())
    if scale_to_chord:
        points = (points - np.array([wall_x.min(), 0.0])) / chord
    data = dict(points=points, quads=quads, wall_edges=edges["wall"],
                farfield_edges=edges["farfield"], chord=chord, n_raw_points=n_raw)
    if farfield_radius is not None:
        if not scale_to_chord:
            raise ValueError("farfield_radius is in chords: it needs scale_to_chord")
        data = truncate_farfield(data, farfield_radius)
    return data


# The six faces of a hexahedron in dolfinx ordering, as local node indices
_HEX_FACES = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 4, 5],
                       [2, 3, 6, 7], [0, 2, 4, 6], [1, 3, 5, 7]])


def _block_hexes(nk, nj, ni, offset):
    """Hexes of an nk x nj x ni node block in dolfinx ordering (i fastest, then
    j, then k: [(i,j,k), (i+1,j,k), (i,j+1,k), (i+1,j+1,k), the same at k+1])."""
    idx = offset + np.arange(nk * nj * ni).reshape(nk, nj, ni)
    bottom = [idx[:-1, :-1, :-1], idx[:-1, :-1, 1:], idx[:-1, 1:, :-1], idx[:-1, 1:, 1:]]
    top = [idx[1:, :-1, :-1], idx[1:, :-1, 1:], idx[1:, 1:, :-1], idx[1:, 1:, 1:]]
    return np.stack(bottom + top, axis=-1).reshape(-1, 8)


def _center_jacobians(points, hexes):
    """Jacobian determinants of the trilinear map at the cell centers, hexes in
    dolfinx ordering (positive: right-handed; 8x the volume for a parallelepiped)."""
    v = [points[hexes[:, i]] for i in range(8)]
    d_i = (v[1] - v[0]) + (v[3] - v[2]) + (v[5] - v[4]) + (v[7] - v[6])
    d_j = (v[2] - v[0]) + (v[3] - v[1]) + (v[6] - v[4]) + (v[7] - v[5])
    d_k = (v[4] - v[0]) + (v[5] - v[1]) + (v[6] - v[2]) + (v[7] - v[3])
    return np.einsum("ij,ij->i", d_i, np.cross(d_j, d_k)) / 64.0


def _hex_faces(hexes):
    """The six faces of every hex, as sorted node quadruples."""
    return np.sort(hexes[:, _HEX_FACES].reshape(-1, 4), axis=1)


def merge_structured_volume_blocks(blocks):
    """
    Merge 3D structured node blocks into one hexahedral mesh.

    blocks: list of (nk, nj, ni, 3) node arrays. Returns (points (N, 3), hexes
    (M, 8) in dolfinx ordering, right-handed). Nodes shared by blocks are
    merged by exact coordinate match; a block whose (i, j, k) axes are
    left-handed has its hexes mirrored in i.
    """
    hexes, offset = [], 0
    raw = np.concatenate([b.reshape(-1, 3) for b in blocks])
    for b in blocks:
        nk, nj, ni = b.shape[:3]
        h = _block_hexes(nk, nj, ni, offset)
        if _center_jacobians(raw, h).sum() < 0:
            h = h[:, [1, 0, 3, 2, 5, 4, 7, 6]]
        hexes.append(h)
        offset += nk * nj * ni
    points, inverse = np.unique(raw, axis=0, return_inverse=True)
    hexes = inverse.reshape(-1)[np.concatenate(hexes)]
    return points, hexes


def read_cgns_volume(cgns_path, interface_rel_tol=1e-10):
    """
    Read a structured multi-block 3D CGNS grid into one hexahedral mesh. Serial.

    The blocks' nodes are merged by exact coordinate match (see
    merge_structured_volume_blocks), in the file's units. The CGNS boundary
    conditions are not read -- VTK skips BC_t types such as BCWallViscous and
    BCFarfield -- so the solver finds its boundaries geometrically, as for an
    untagged XDMF mesh.

    interface_rel_tol: two boundary faces whose centroids are closer than this
    times the grid's bounding-box diagonal are an unmerged block interface.

    Returns a dict: points (N, 3), hexes (M, 8) (dolfinx ordering,
    right-handed), boundary_faces (node index quadruples), n_raw_points
    (before merging), n_blocks.

    Raises ValueError if a cell is inverted or degenerate at its center, a
    face has more than two cells, or block interfaces did not merge.
    """
    import pyvista as pv
    import vtk
    from scipy.spatial import cKDTree

    if not os.path.isfile(cgns_path):
        raise FileNotFoundError(cgns_path)
    reader = pv.get_reader(cgns_path)
    # VTK warns once per block and BC that it skips the BC_t node
    warnings_on = vtk.vtkObject.GetGlobalWarningDisplay()
    vtk.vtkObject.GlobalWarningDisplayOff()
    try:
        bases = reader.read()
    finally:
        vtk.vtkObject.SetGlobalWarningDisplay(warnings_on)
    blocks = []
    for base in bases:
        for zone in base:
            if zone is None:
                continue
            grid = zone["Internal"]
            ni, nj, nk = grid.dimensions
            if min(ni, nj, nk) < 2:
                raise ValueError("a block has {} x {} x {} nodes: not a volume grid".format(ni, nj, nk))
            # VTK structured points run i fastest, then j, then k
            blocks.append(np.asarray(grid.points, dtype=np.float64).reshape(nk, nj, ni, 3))
    if not blocks:
        raise ValueError("no structured blocks in {}".format(cgns_path))
    points, hexes = merge_structured_volume_blocks(blocks)
    n_raw = sum(b.shape[0] * b.shape[1] * b.shape[2] for b in blocks)

    jac = _center_jacobians(points, hexes)
    if not np.all(jac > 0):
        raise ValueError("{} cells are inverted or degenerate".format(int(np.sum(jac <= 0))))
    faces, counts = np.unique(_hex_faces(hexes), axis=0, return_counts=True)
    if counts.max() > 2:
        raise ValueError("{} faces have more than two cells".format(int(np.sum(counts > 2))))
    boundary_faces = faces[counts == 1]
    diagonal = np.linalg.norm(np.ptp(points, axis=0))
    pairs = cKDTree(points[boundary_faces].mean(axis=1)).query_pairs(interface_rel_tol * diagonal)
    if pairs:
        raise ValueError("{} pairs of boundary faces coincide: block interfaces whose nodes do not "
                         "match exactly".format(len(pairs)))
    return dict(points=points, hexes=hexes, boundary_faces=boundary_faces, n_raw_points=n_raw,
                n_blocks=len(blocks))


# ----------------------------------------------------------------------
# Unstructured (mixed-element) CGNS -> conforming tetrahedra
# ----------------------------------------------------------------------
# CGNS ElementType_t codes and node counts of the linear elements read here
CGNS_TRI_3, CGNS_QUAD_4 = 5, 7
CGNS_TETRA_4, CGNS_PYRA_5, CGNS_PENTA_6, CGNS_HEXA_8 = 10, 12, 14, 17
CGNS_MIXED = 20
_CGNS_NODES = {CGNS_TRI_3: 3, CGNS_QUAD_4: 4, CGNS_TETRA_4: 4, CGNS_PYRA_5: 5, CGNS_PENTA_6: 6,
               CGNS_HEXA_8: 8}
_CGNS_NAMES = {CGNS_TRI_3: "TRI_3", CGNS_QUAD_4: "QUAD_4", CGNS_TETRA_4: "TETRA_4",
               CGNS_PYRA_5: "PYRA_5", CGNS_PENTA_6: "PENTA_6", CGNS_HEXA_8: "HEXA_8"}
_CGNS_VOLUME_TYPES = (CGNS_TETRA_4, CGNS_PYRA_5, CGNS_PENTA_6, CGNS_HEXA_8)
_CGNS_SURFACE_TYPES = (CGNS_TRI_3, CGNS_QUAD_4)

# The faces of the CGNS volume elements in their local node numbering, each
# counter-clockwise seen from outside a right-handed cell (CGNS SIDS ordering:
# HEXA_8 bottom 0-3 / top 4-7, PENTA_6 triangle 0-2 / 3-5, PYRA_5 base 0-3 and
# apex 4, TETRA_4 base 0-2 and apex 3).
_CGNS_CELL_FACES = {
    CGNS_HEXA_8: ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)),
    CGNS_PENTA_6: ((0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)),
    CGNS_PYRA_5: ((0, 3, 2, 1), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)),
}
_TETRA_FACES = ((0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3))


def _cgns_string(node):
    """The character data of a CGNS node (an HDF5 group with a ' data' set)."""
    return bytes(np.asarray(node[" data"][()]).astype(np.uint8).ravel()).decode().strip()


def _cgns_children(group, label):
    """(name, group) of the children of an HDF5 CGNS group with the given CGNS label."""
    out = []
    for name, child in group.items():
        lab = child.attrs.get("label")
        if lab is not None and (lab.decode() if isinstance(lab, bytes) else str(lab)) == label:
            out.append((name, child))
    return out


def _cgns_unstructured_zones(cgns_path):
    """Names ('base/zone') of the unstructured zones of an HDF5 CGNS file; [] if
    the file is not HDF5 or h5py is missing (then it is read as structured)."""
    try:
        import h5py
    except ImportError:
        return []
    try:
        f = h5py.File(cgns_path, "r")
    except OSError:
        return []
    zones = []
    with f:
        for base_name, base in _cgns_children(f, "CGNSBase_t"):
            for zone_name, zone in _cgns_children(base, "Zone_t"):
                if "ZoneType" in zone and _cgns_string(zone["ZoneType"]) == "Unstructured":
                    zones.append("{}/{}".format(base_name, zone_name))
    return zones


def triangulate_quads(quads):
    """
    Two triangles per quadrilateral (n, 4), split along the diagonal through
    its lowest node index: the rule that makes the split of a face shared by
    two cells the same from both sides. Each triangle keeps the quad's
    orientation. Returns (2n, 3).
    """
    quads = np.asarray(quads, dtype=np.int64).reshape(-1, 4)
    even = (np.argmin(quads, axis=1) % 2 == 0)[:, None]
    # min at node 0 or 2: diagonal 0-2; at node 1 or 3: diagonal 1-3
    t1 = np.where(even, quads[:, [0, 1, 2]], quads[:, [1, 2, 3]])
    t2 = np.where(even, quads[:, [0, 2, 3]], quads[:, [1, 3, 0]])
    return np.concatenate([t1, t2])


def split_cells_to_tets(cells, cell_type):
    """
    Tetrahedra of CGNS volume elements (n, nodes) of one type, conforming
    across all cells and with no added nodes.

    Every quadrilateral face is split along the diagonal through its lowest
    node index (triangulate_quads), which depends only on the face, so two
    cells sharing it split it the same way. Each cell is then coned from its
    own lowest-index node v0 over its triangulated faces that do not contain
    v0. A face that does contain v0 has v0 as its lowest node, so its diagonal
    passes through v0 and its triangles are faces of the cone: the cone fills
    the cell exactly and matches every face's split. Hexahedron: 6
    tetrahedra, prism 3, pyramid 2, tetrahedron 1. Tetrahedra are
    (apex, face triangle) with the face's outward orientation, i.e. positive
    volume for a right-handed cell that is star-shaped from v0.
    (read_cgns_unstructured re-splits a cell that is not, from a node added
    inside its kernel.)
    """
    tets, _ = _cone_split(cells, cell_type)
    return tets


def _cone_split(cells, cell_type, apex_nodes=None):
    """
    (tetrahedra, parent cell of each) of cells of one CGNS type, coned from
    their lowest node over the faces without it (apex_nodes None; see
    split_cells_to_tets), or from apex_nodes (one new node per cell, e.g. its
    centroid) over all their faces. The faces are split by the lowest-index
    diagonal either way, so both conform to the neighbours.
    """
    cells = np.asarray(cells, dtype=np.int64)
    if cell_type == CGNS_TETRA_4 and apex_nodes is None:
        return cells.reshape(-1, 4).copy(), np.arange(len(cells))
    faces = _TETRA_FACES if cell_type == CGNS_TETRA_4 else _CGNS_CELL_FACES.get(cell_type)
    if faces is None:
        raise ValueError("no tetrahedral split for CGNS element type {}".format(cell_type))
    v0 = np.argmin(cells, axis=1)
    tets, parents = [], []
    for face in faces:
        f = np.asarray(face)
        if apex_nodes is None:
            sel = np.nonzero(~np.isin(v0, f))[0]
            apex = cells[sel, v0[sel]]
        else:
            sel = np.arange(len(cells))
            apex = np.asarray(apex_nodes, dtype=np.int64)
        if not len(sel):
            continue
        fv = cells[sel][:, f]
        if len(f) == 3:
            tris, apexes, par = fv, apex, sel
        else:
            tris, apexes, par = (triangulate_quads(fv), np.concatenate([apex, apex]),
                                 np.concatenate([sel, sel]))
        tets.append(np.column_stack([apexes, tris]))
        parents.append(par)
    if not tets:
        return np.empty((0, 4), dtype=np.int64), np.empty(0, dtype=np.int64)
    return np.concatenate(tets), np.concatenate(parents)


def _kernel_point(face_points):
    """
    A point strictly inside the kernel of a closed polyhedron given by its
    outward-oriented triangles (k, 3, 3): the centre of the largest ball
    inside all the triangles' half-spaces (a linear program), from which the
    polyhedron is star-shaped. None if the kernel is empty.
    """
    from scipy.optimize import linprog
    a, b, c = face_points[:, 0], face_points[:, 1], face_points[:, 2]
    n = np.cross(b - a, c - a)
    norm = np.linalg.norm(n, axis=1)
    keep = norm > 0
    n, a, norm = n[keep] / norm[keep, None], a[keep], norm[keep]
    # n . p + r <= n . a, maximise r; centred and scaled for conditioning
    centre = face_points.reshape(-1, 3).mean(axis=0)
    scale = np.ptp(face_points.reshape(-1, 3), axis=0).max()
    A = np.column_stack([n, np.ones(len(n))])
    rhs = np.einsum("ij,ij->i", n, (a - centre) / scale)
    res = linprog([0., 0., 0., -1.], A_ub=A, b_ub=rhs, bounds=[(None, None)] * 3 + [(None, 1.)],
                  method="highs")
    if res.status != 0 or res.x[3] <= 1e-9:
        return None
    return centre + scale * res.x[:3]


def tet_signed_volumes(points, tets, chunk=1 << 20):
    """Signed volumes of tetrahedra (n, 4): positive for right-handed node
    order. In chunks of `chunk` tetrahedra, so the gathered coordinates stay
    small for a large mesh."""
    tets = np.asarray(tets)
    out = np.empty(len(tets))
    for i0 in range(0, len(tets), chunk):
        p = points[tets[i0:i0 + chunk]]
        out[i0:i0 + chunk] = np.einsum("ij,ij->i", p[:, 1] - p[:, 0],
                                       np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0])) / 6.0
    return out


def _sorted_triangles(tris):
    """Triangles (n, 3) with their nodes in increasing order (int64)."""
    return np.sort(np.asarray(tris, dtype=np.int64).reshape(-1, 3), axis=1)


def check_tet_conformity(tets, n_points, boundary_tris=None, chunk=1 << 20):
    """
    Counts of the triangular faces of a tetrahedral mesh by the number of
    tetrahedra they belong to: dict(n_faces, interior (2 tets), boundary (1
    tet), over_shared (>2 tets)), and, with boundary_tris, missing_boundary:
    the given boundary triangles that are not a face of exactly one tetrahedron.
    A conforming mesh has over_shared == 0 and missing_boundary == 0.

    Memory: one int32 and one int64 per face (lowest node; the other two as
    one number), then the faces are counted in buckets of their lowest node,
    in each of which a face fits one int64 key -- no sort of all faces at once.
    """
    tets = np.asarray(tets)
    n_points = np.int64(n_points)
    n_tets = len(tets)
    low = np.empty(4 * n_tets, dtype=np.int32 if n_points < 2 ** 31 else np.int64)
    rest = np.empty(4 * n_tets, dtype=np.int64)
    for i0 in range(0, n_tets, chunk):
        t = np.asarray(tets[i0:i0 + chunk], dtype=np.int64)
        n = len(t)
        for k, cols in enumerate(([1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2])):
            f = np.sort(t[:, cols], axis=1)
            sl = slice(k * n_tets + i0, k * n_tets + i0 + n)
            low[sl] = f[:, 0]
            rest[sl] = f[:, 1] * n_points + f[:, 2]
    if boundary_tris is not None and len(boundary_tris):
        b = _sorted_triangles(boundary_tris)
        b_low, b_rest = b[:, 0], b[:, 1] * n_points + b[:, 2]
    else:
        b_low = None
    # buckets of the lowest node in which (low - start) * n^2 + rest fits an int64
    width = max(1, int((2 ** 62) // (int(n_points) ** 2)))
    out = dict(n_faces=0, interior=0, boundary=0, over_shared=0)
    missing = 0
    for start in range(0, int(n_points), width):
        sel = np.nonzero((low >= start) & (low < start + width))[0]
        keys = np.sort((low[sel].astype(np.int64) - start) * (n_points * n_points) + rest[sel])
        del sel
        if not len(keys):
            continue
        new = np.ones(len(keys), dtype=bool)
        new[1:] = keys[1:] != keys[:-1]
        starts = np.nonzero(new)[0]
        counts = np.diff(np.append(starts, len(keys)))
        out["n_faces"] += int(len(starts))
        out["interior"] += int(np.sum(counts == 2))
        out["boundary"] += int(np.sum(counts == 1))
        out["over_shared"] += int(np.sum(counts > 2))
        if b_low is not None:
            bs = (b_low >= start) & (b_low < start + width)
            bkeys = (b_low[bs] - start) * (n_points * n_points) + b_rest[bs]
            ukeys = keys[starts]
            j = np.minimum(np.searchsorted(ukeys, bkeys), len(ukeys) - 1)
            ok = (ukeys[j] == bkeys) & (counts[j] == 1)
            missing += int(np.sum(~ok))
    if b_low is not None:
        out["missing_boundary"] = missing
    return out


def _quad_triangles(quad, diagonal=None):
    """Two triangles of one quad (4 node ids, oriented), along `diagonal` (a
    frozenset of two opposite nodes) or, if None, the lowest-index diagonal;
    both keep the quad's orientation."""
    a, b, c, d = (int(v) for v in quad)
    if diagonal is None:
        use_ac = int(np.argmin(quad)) % 2 == 0
    else:
        use_ac = diagonal == frozenset((a, c))
    return [(a, b, c), (a, c, d)] if use_ac else [(b, c, d), (b, d, a)]


def _triangulate_quads_with(quads, overrides):
    """triangulate_quads, with the diagonals of the faces in `overrides`
    ({frozenset of the 4 nodes: frozenset of the 2 diagonal nodes}) replaced."""
    tris = triangulate_quads(quads)
    if not overrides or not len(quads):
        return tris
    n = len(quads)
    for i, q in enumerate(np.asarray(quads)):
        key = frozenset(int(v) for v in q)
        if key in overrides:
            tris[i], tris[n + i] = _quad_triangles(q, overrides[key])
    return tris


def _cell_triangles(cell, etype, overrides):
    """The outward triangles of one cell's surface (global node ids), its quads
    split by the lowest-index diagonal unless overridden."""
    faces = _TETRA_FACES if etype == CGNS_TETRA_4 else _CGNS_CELL_FACES[etype]
    tris = []
    for face in faces:
        nodes = cell[list(face)]
        if len(face) == 3:
            tris.append(tuple(int(v) for v in nodes))
        else:
            tris += _quad_triangles(nodes, overrides.get(frozenset(int(v) for v in nodes)))
    return np.array(tris, dtype=np.int64)


def _resplit_warped_cells(points, cells_by_type, bad_cells, volume_sign, max_cells=10000):
    """
    Kernel-point splits of the cells in bad_cells ({(type, index)}) whose cone
    from their lowest node has inverted tetrahedra.

    A cell is coned from a point of its kernel (_kernel_point) over its
    triangulated faces. If the lowest-index diagonals leave it no kernel, the
    diagonal choices of its quad faces are tried, fewest changes first, until
    some have a kernel, and of those the one that changes the cell's volume
    least is taken; each changed face is recorded as an override, and the
    neighbour across it (whose split now has to use the same diagonal) is
    re-split from its own kernel point too. Faces already overridden are kept.

    Returns ({(type, index): (apex point, triangles (k, 3))}, overrides
    {frozenset(face nodes): frozenset(diagonal nodes)}). Raises ValueError if a
    cell has no kernel for any allowed diagonal choice.
    """
    import itertools
    overrides = {}
    todo = sorted(bad_cells)
    done = {}

    def kernel(tris):
        oriented = tris if volume_sign > 0 else tris[:, ::-1]
        return _kernel_point(points[oriented])

    def enclosed_volume(tris):
        """Volume inside the closed triangulated surface (a cone from any point)."""
        p = points[tris]
        o = p.reshape(-1, 3).mean(axis=0)
        return abs(np.einsum("ij,ij->i", p[:, 0] - o, np.cross(p[:, 1] - o, p[:, 2] - o)).sum()) / 6.0

    def neighbours(face_nodes, exclude):
        out = []
        for etype, cells in cells_by_type.items():
            mask = np.ones(len(cells), dtype=bool)
            for v in face_nodes:
                mask &= (cells == v).any(axis=1)
            out += [(etype, int(i)) for i in np.nonzero(mask)[0] if (etype, int(i)) != exclude]
        return out

    while todo:
        if len(done) > max_cells:
            raise ValueError("re-splitting warped cells did not settle after {} cells".format(max_cells))
        key = todo.pop(0)
        etype, i = key
        cell = cells_by_type[etype][i]
        tris = _cell_triangles(cell, etype, overrides)
        q = kernel(tris)
        if q is None:
            faces = _TETRA_FACES if etype == CGNS_TETRA_4 else _CGNS_CELL_FACES[etype]
            free = [cell[list(f)] for f in faces if len(f) == 4
                    and frozenset(int(v) for v in cell[list(f)]) not in overrides]
            found = None
            volume0 = enclosed_volume(tris)
            for n_change in range(1, len(free) + 1):
                # of the choices with a kernel, the one that changes the cell's volume least:
                # the smallest pillow handed over to the neighbours
                best = None
                for change in itertools.combinations(range(len(free)), n_change):
                    trial = dict(overrides)
                    for j in change:
                        quad = free[j]
                        a, b, c, d = (int(v) for v in quad)
                        low_ac = int(np.argmin(quad)) % 2 == 0
                        trial[frozenset((a, b, c, d))] = frozenset((b, d) if low_ac else (a, c))
                    trial_tris = _cell_triangles(cell, etype, trial)
                    trial_q = kernel(trial_tris)
                    if trial_q is not None:
                        change_v = abs(enclosed_volume(trial_tris) - volume0)
                        if best is None or change_v < best[0]:
                            best = (change_v, change, trial, trial_tris, trial_q)
                if best is not None:
                    _, change, overrides, tris, q = best
                    found = [free[j] for j in change]
                    break
            if found is None:
                raise ValueError("a {} cell (nodes {}) is not star-shaped from any point for any "
                                 "split of its faces: an inverted or tangled input cell".format(
                                     _CGNS_NAMES[etype], cell.tolist()))
            for quad in found:
                for nb in neighbours(quad, key):
                    done.pop(nb, None)          # (re-)split with the new diagonal
                    if nb not in todo:
                        todo.append(nb)
        done[key] = (q, tris)
    return done, overrides


def read_cgns_unstructured(cgns_path, zone=None, check_conformity=True, interior_node_patches=None):
    """
    Read an unstructured CGNS zone of linear elements (TETRA_4, PYRA_5,
    PENTA_6, HEXA_8; MIXED or single-type sections) into a conforming
    tetrahedral mesh (split_cells_to_tets), with its boundary patches. Serial;
    reads the HDF5 file with h5py.

    zone: 'base/zone' (default: the file's only unstructured zone).

    Boundary patches are the zone's BC_t nodes (ZoneBC), named by the BC node,
    with a FaceCenter PointList (or ElementList/PointRange/ElementRange) of
    surface elements (TRI_3, QUAD_4); quads are split with the same diagonal
    rule as the cells, so their triangles are faces of the tetrahedra. The BC
    types are not used: a patch is wall, symmetry or far field by the tags the
    caller assigns it.

    interior_node_patches: names of patches (normally the walls) no
    tetrahedron may have all four nodes on. A field interpolated from the
    nodes, like the wall distance of RANS_model (zero on the wall nodes), is
    then zero in the whole tetrahedron; the SA destruction term (nu_t/d)^2 of
    such a cell blows up. A cell whose split has one -- at a concave corner of
    the walls, e.g. a wing-body junction -- is re-split from an added interior
    node like a warped cell (n_wall_resplit counts them). None: no check.

    check_conformity: count the faces shared by more than two tetrahedra and
    the boundary triangles that are not a face of exactly one tetrahedron
    (check_tet_conformity); raises if there are any. Costs a sort of all faces.

    Returns a dict: points (N, 3), tets (M, 4), patches {name: triangles (k,
    3)} in file order, patch_faces {name: number of surface elements},
    cell_counts {element name: count}, conformity (the check's counts or None),
    volume_sign (+1 right-handed cells, -1 left-handed), n_resplit (all cells
    split from an added node), n_wall_resplit.

    A cell whose cone from its lowest node has a tetrahedron of zero volume or
    of the opposite sign to the rest (not star-shaped from that node: strongly
    warped) is coned from a node added inside its kernel instead (_kernel_point),
    over all its faces; n_resplit counts them. If the lowest-index diagonals
    leave such a cell no kernel, the diagonals of some of its quad faces are
    changed, and the neighbours across those faces re-split the same way
    (_resplit_warped_cells); n_face_overrides counts the faces. The added nodes follow the file's nodes.

    Raises ValueError for element types other than the above, a tetrahedron
    that is still inverted after that (an inverted input cell), or a
    non-conforming result.
    """
    import h5py
    if not os.path.isfile(cgns_path):
        raise FileNotFoundError(cgns_path)
    with h5py.File(cgns_path, "r") as f:
        zones = {}
        for base_name, base in _cgns_children(f, "CGNSBase_t"):
            for zone_name, z in _cgns_children(base, "Zone_t"):
                if "ZoneType" in z and _cgns_string(z["ZoneType"]) == "Unstructured":
                    zones["{}/{}".format(base_name, zone_name)] = z
        if zone is None:
            if len(zones) != 1:
                raise ValueError("{} has {} unstructured zones ({}); pass zone='base/zone'".format(
                    cgns_path, len(zones), sorted(zones)))
            zone = next(iter(zones))
        if zone not in zones:
            raise ValueError("no unstructured zone '{}' in {} (zones: {})".format(
                zone, cgns_path, sorted(zones)))
        z = zones[zone]
        gc = z["GridCoordinates"]
        points = np.column_stack([np.asarray(gc["Coordinate" + c][" data"][()], dtype=np.float64)
                                  for c in "XYZ"])

        # every element of the zone, by its 1-based CGNS element number
        sections = []
        for name, sec in _cgns_children(z, "Elements_t"):
            etype = int(np.asarray(sec[" data"][()]).ravel()[0])
            first, last = (int(v) for v in np.asarray(sec["ElementRange"][" data"][()]).ravel())
            conn = np.asarray(sec["ElementConnectivity"][" data"][()], dtype=np.int64).ravel()
            n = last - first + 1
            if etype == CGNS_MIXED:
                offsets = np.asarray(sec["ElementStartOffset"][" data"][()], dtype=np.int64).ravel()
                types = conn[offsets[:-1]]
                nodes = conn
                starts = offsets[:-1] + 1
            elif etype in _CGNS_NODES:
                k = _CGNS_NODES[etype]
                types = np.full(n, etype, dtype=np.int64)
                nodes = conn
                starts = np.arange(n, dtype=np.int64) * k
            else:
                raise ValueError("section '{}': CGNS element type {} is not supported (linear "
                                 "TRI/QUAD/TETRA/PYRA/PENTA/HEXA only)".format(name, etype))
            if len(types) != n:
                raise ValueError("section '{}': {} elements for ElementRange {}-{}".format(
                    name, len(types), first, last))
            sections.append((first, last, types, nodes, starts, name))
        sections.sort(key=lambda s: s[0])

        def elements_of(etype, numbers=None):
            """(element numbers, node array (n, k), 0-based) of one type, optionally only `numbers`."""
            k = _CGNS_NODES[etype]
            nums, conns = [], []
            for first, last, types, nodes, starts, _ in sections:
                sel = np.nonzero(types == etype)[0]
                if numbers is not None:
                    sel = sel[np.isin(sel + first, numbers)]
                if len(sel):
                    nums.append(sel + first)
                    conns.append(nodes[starts[sel][:, None] + np.arange(k)] - 1)
            if not nums:
                return np.empty(0, dtype=np.int64), np.empty((0, k), dtype=np.int64)
            return np.concatenate(nums), np.concatenate(conns)

        all_types = np.concatenate([s[2] for s in sections]) if sections else np.empty(0)
        unknown = set(np.unique(all_types).tolist()) - set(_CGNS_NODES)
        if unknown:
            raise ValueError("unsupported CGNS element types in the zone: {}".format(sorted(unknown)))
        cell_counts = {_CGNS_NAMES[t]: int(np.sum(all_types == t)) for t in _CGNS_NODES
                       if np.any(all_types == t)}

        # boundary patches
        patch_numbers = {}
        if "ZoneBC" in z:
            for bc_name, bc in _cgns_children(z["ZoneBC"], "BC_t"):
                loc = _cgns_string(bc["GridLocation"]) if "GridLocation" in bc else "Vertex"
                if "PointList" in bc or "ElementList" in bc:
                    key = "PointList" if "PointList" in bc else "ElementList"
                    nums = np.asarray(bc[key][" data"][()], dtype=np.int64).ravel()
                elif "PointRange" in bc or "ElementRange" in bc:
                    key = "PointRange" if "PointRange" in bc else "ElementRange"
                    lo_, hi_ = (int(v) for v in np.asarray(bc[key][" data"][()]).ravel())
                    nums = np.arange(lo_, hi_ + 1, dtype=np.int64)
                else:
                    raise ValueError("BC '{}' has no point or element list".format(bc_name))
                if key.startswith("Point") and loc not in ("FaceCenter", "CellCenter"):
                    raise ValueError("BC '{}': GridLocation {} is not supported (FaceCenter "
                                     "element lists only)".format(bc_name, loc))
                patch_numbers[bc_name] = nums

    tets, parent_type, parent = [], [], []
    cells_by_type = {}
    for etype in _CGNS_VOLUME_TYPES:
        _, cells = elements_of(etype)
        if len(cells):
            cells_by_type[etype] = cells
            t, par = _cone_split(cells, etype)
            tets.append(t)
            parent_type.append(np.full(len(t), etype, dtype=np.int8))
            parent.append(par)
    if not tets:
        raise ValueError("zone '{}' has no volume elements".format(zone))
    tets = np.concatenate(tets)
    parent_type, parent = np.concatenate(parent_type), np.concatenate(parent)
    vol = tet_signed_volumes(points, tets)
    volume_sign = 1 if np.sum(vol > 0) >= np.sum(vol < 0) else -1
    bad = vol * volume_sign <= 0
    del vol
    wall_nodes = None
    n_wall_resplit = 0
    if interior_node_patches is not None:
        unknown = set(interior_node_patches) - set(patch_numbers)
        if unknown:
            raise ValueError("interior_node_patches {} are not BC patches of the zone ({})".format(
                sorted(unknown), sorted(patch_numbers)))
        wall_nodes = np.zeros(len(points), dtype=bool)
        for name in interior_node_patches:
            for etype in _CGNS_SURFACE_TYPES:
                wall_nodes[elements_of(etype, patch_numbers[name])[1].ravel()] = True
        on_wall = wall_nodes[tets].all(axis=1)
        n_wall_resplit = len({(int(et), int(i)) for et, i in zip(parent_type[on_wall & ~bad],
                                                                  parent[on_wall & ~bad])})
        bad |= on_wall
        del on_wall
    # Cells not star-shaped from their lowest node (strongly warped ones): coned
    # from a node added inside their kernel instead, over all their faces
    # (_resplit_warped_cells; it may override the diagonal of a few faces)
    n_resplit, overrides = 0, {}
    if np.any(bad):
        bad_cells = {(int(et), int(i)) for et, i in zip(parent_type[bad], parent[bad])}
        resplit, overrides = _resplit_warped_cells(points, cells_by_type, bad_cells, volume_sign)
        keep = np.ones(len(tets), dtype=bool)
        for etype in cells_by_type:
            idx = [i for et, i in resplit if et == etype]
            if idx:
                keep &= ~((parent_type == etype) & np.isin(parent, idx))
        new_points, new_tets = [], []
        for k, ((etype, i), (apex_point, tris)) in enumerate(resplit.items()):
            apex = len(points) + k
            new_points.append(apex_point)
            new_tets.append(np.column_stack([np.full(len(tris), apex), tris]))
        n_resplit = len(resplit)
        points = np.concatenate([points, np.array(new_points)])
        tets = np.concatenate([tets[keep]] + new_tets)
        vol = tet_signed_volumes(points, tets)
        bad = vol * volume_sign <= 0
        if np.any(bad):
            raise ValueError("{} of {} tetrahedra have zero volume or the opposite orientation "
                             "to the rest, also after re-splitting {} cells from a kernel point"
                             .format(int(np.sum(bad)), len(tets), n_resplit))
        del vol
        if wall_nodes is not None:
            wall_nodes = np.concatenate([wall_nodes, np.zeros(len(new_points), dtype=bool)])
            if np.any(wall_nodes[tets].all(axis=1)):
                raise ValueError("tetrahedra with all nodes on {} remain after re-splitting".format(
                    sorted(interior_node_patches)))
    del parent_type, parent

    patches, patch_faces = {}, {}
    for name, nums in patch_numbers.items():
        tri_nums, tris = elements_of(CGNS_TRI_3, nums)
        quad_nums, quads = elements_of(CGNS_QUAD_4, nums)
        if len(tri_nums) + len(quad_nums) != len(np.unique(nums)):
            raise ValueError("BC '{}': {} of its {} elements are not TRI_3/QUAD_4 surface "
                             "elements".format(name, len(np.unique(nums)) - len(tri_nums) - len(quad_nums),
                                               len(np.unique(nums))))
        patches[name] = np.concatenate([tris, _triangulate_quads_with(quads, overrides)])
        patch_faces[name] = len(tri_nums) + len(quad_nums)

    conformity = None
    if check_conformity:
        boundary = np.concatenate(list(patches.values())) if patches else None
        conformity = check_tet_conformity(tets, len(points), boundary)
        if conformity["over_shared"] or conformity.get("missing_boundary", 0):
            raise ValueError("the tetrahedral split does not conform: {}".format(conformity))
    return dict(points=points, tets=tets, patches=patches, patch_faces=patch_faces,
                cell_counts=cell_counts, conformity=conformity, volume_sign=volume_sign,
                n_resplit=n_resplit, n_wall_resplit=n_wall_resplit,
                n_face_overrides=len(overrides))


def attach_facet_tags(mesh, facet_tags, tag_names=None):
    """
    Store boundary facet tags on a dolfinx mesh, where core/mesh_manager.py:Mesh
    looks for them: `mesh.facet_tags`, a dolfinx MeshTags of the facets (or
    None), and `mesh.facet_tag_names`, a dict {name: tag value} of the tags that
    have a name (gmsh physical groups, CGNS families). Returns the mesh.
    """
    if facet_tags is not None and facet_tags.dim != mesh.topology.dim - 1:
        raise ValueError("facet tags are defined on entities of dimension {}, not on facets "
                         "(dimension {})".format(facet_tags.dim, mesh.topology.dim - 1))
    mesh.facet_tags = facet_tags
    mesh.facet_tag_names = dict(tag_names or {})
    return mesh


def _cgns_facet_tags(mesh, edge_sets, comm, dim=1):
    """
    MeshTags of the facets (entities of dimension `dim`) of a CGNS mesh from
    their node indices, one array per tag value ({value: (n, nodes) array on
    rank 0, empty elsewhere}); the nodes are in the input node numbering. Planar
    meshes: edges (dim 1); volume meshes: triangles (dim 2).
    """
    import dolfinx.io.gmsh
    entities = np.concatenate([e for e in edge_sets.values()]).astype(np.int64)
    values = np.concatenate([np.full(len(e), v, dtype=np.int32) for v, e in edge_sets.items()])
    local_entities, local_values = dolfinx.io.gmsh.distribute_entity_data(mesh, dim, entities, values)
    mesh.topology.create_connectivity(dim, mesh.topology.dim)
    tags = dolfinx.mesh.meshtags_from_entities(
        mesh, dim, dolfinx.graph.adjacencylist(local_entities), local_values.astype(np.int32, copy=False))
    tags.name = "facet_tags"
    return tags


def _scatter_rows(array, comm, width, dtype):
    """Rows of `array` (on rank 0) split into contiguous, nearly equal chunks
    over the ranks, in rank order."""
    if comm.size == 1:
        return np.ascontiguousarray(array, dtype=dtype)
    chunks = np.array_split(array, comm.size) if comm.rank == 0 else None
    return np.ascontiguousarray(comm.scatter(chunks, root=0), dtype=dtype).reshape(-1, width)


def unstructured_cgns_to_dolfinx_mesh(cgns_path, comm=MPI.COMM_WORLD, **kwargs):
    """
    A distributed tetrahedral dolfinx mesh from an unstructured (mixed-element)
    CGNS zone: rank 0 reads and splits it (read_cgns_unstructured, kwargs
    passed on), the cells and nodes are spread evenly over the ranks before
    dolfinx partitions them (shared-facet ghosting), and the boundary patches
    become the mesh's facet tags, named by their BC nodes, values 1, 2, ... in
    file order (attach_facet_tags). Collective.

    Returns (mesh, info): info holds n_points, n_cells (tetrahedra),
    cell_counts (input elements by type), patches {name: (tag value, input
    faces, triangles)}, conformity, volume_sign and n_resplit (cells split
    from an added interior node); the same on every rank.
    """
    if comm.rank == 0:
        try:
            data, error = read_cgns_unstructured(cgns_path, **kwargs), None
        except Exception as e:  # raise on every rank, not only rank 0
            data, error = None, e
    else:
        data, error = None, None
    error = comm.bcast(error, root=0)
    if error is not None:
        raise error
    if comm.rank == 0:
        names = list(data["patches"])
        info = dict(n_points=len(data["points"]), n_cells=len(data["tets"]),
                    cell_counts=data["cell_counts"],
                    patches={n: (i + 1, data["patch_faces"][n], len(data["patches"][n]))
                             for i, n in enumerate(names)},
                    conformity=data["conformity"], volume_sign=data["volume_sign"],
                    n_resplit=data["n_resplit"], n_wall_resplit=data["n_wall_resplit"])
    else:
        info = None
    info = comm.bcast(info, root=0)
    cells = _scatter_rows(data["tets"] if comm.rank == 0 else None, comm, 4, np.int64)
    x = _scatter_rows(data["points"] if comm.rank == 0 else None, comm, 3, np.float64)
    if comm.rank == 0:
        tri_sets = {i + 1: data["patches"][n] for i, n in enumerate(names)}
        del data
    else:
        tri_sets = {v: np.empty((0, 3), dtype=np.int64) for v, _, _ in info["patches"].values()}
    element = basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,))
    partitioner = dolfinx.mesh.create_cell_partitioner(dolfinx.mesh.GhostMode.shared_facet, 2)
    mesh = dolfinx.mesh.create_mesh(comm, cells, element, x, partitioner=partitioner)
    del cells, x
    tag_names = {n: v for n, (v, _, _) in info["patches"].items()}
    if tri_sets:
        attach_facet_tags(mesh, _cgns_facet_tags(mesh, tri_sets, comm, dim=2), tag_names)
    else:
        attach_facet_tags(mesh, None)
    return mesh, info


def cgns_to_dolfinx_mesh(cgns_path, comm=MPI.COMM_WORLD, tdim=2, **kwargs):
    """
    A distributed dolfinx mesh from a structured CGNS grid: rank 0 reads it
    and dolfinx partitions it, ghosting cells across shared facets as
    XDMFFile.read_mesh does (the interior-facet forms need it). Collective.

    tdim=2: a grid one cell thick, reduced to quadrilaterals (read_cgns_planar,
    kwargs passed on). info holds chord, n_points, n_cells, n_raw_points,
    n_wall_edges and n_farfield_edges.
    tdim=3: a volume grid, as hexahedra (read_cgns_volume, kwargs passed on).
    info holds n_points, n_cells, n_raw_points, n_blocks and n_boundary_faces.
    A file with an unstructured zone goes to unstructured_cgns_to_dolfinx_mesh
    instead: tetrahedra, with its boundary patches as named facet tags.

    Returns (mesh, info), info being the same on every rank.
    """
    if tdim not in (2, 3):
        raise ValueError("tdim must be 2 (planar grid) or 3 (volume grid), got {}".format(tdim))
    if tdim == 3 and comm.bcast(bool(_cgns_unstructured_zones(cgns_path)) if comm.rank == 0
                                else None, root=0):
        return unstructured_cgns_to_dolfinx_mesh(cgns_path, comm, **kwargs)
    if comm.rank == 0:
        try:
            data = (read_cgns_planar if tdim == 2 else read_cgns_volume)(cgns_path, **kwargs)
            error = None
        except Exception as e:  # raise on every rank, not only rank 0
            data, error = None, e
    else:
        data, error = None, None
    error = comm.bcast(error, root=0)
    if error is not None:
        raise error
    cells_key, nodes_per_cell, cell_name = (("quads", 4, "quadrilateral") if tdim == 2
                                            else ("hexes", 8, "hexahedron"))
    if comm.rank == 0:
        cells, x = data[cells_key].astype(np.int64), data["points"]
        if tdim == 2:
            info = dict(chord=data["chord"], n_points=len(x), n_cells=len(cells),
                        n_raw_points=data["n_raw_points"], n_wall_edges=len(data["wall_edges"]),
                        n_farfield_edges=len(data["farfield_edges"]))
        else:
            info = dict(n_points=len(x), n_cells=len(cells), n_raw_points=data["n_raw_points"],
                        n_blocks=data["n_blocks"], n_boundary_faces=len(data["boundary_faces"]))
    else:
        cells, x, info = (np.empty((0, nodes_per_cell), dtype=np.int64), np.empty((0, tdim)),
                          None)
    info = comm.bcast(info, root=0)
    element = basix.ufl.element("Lagrange", cell_name, 1, shape=(tdim,))
    partitioner = dolfinx.mesh.create_cell_partitioner(dolfinx.mesh.GhostMode.shared_facet, 2)
    mesh = dolfinx.mesh.create_mesh(comm, cells, element, x, partitioner=partitioner)
    if tdim == 2:
        # the families the planar reader found are the boundary tags: wall 1, far field 2
        empty = np.empty((0, 2), dtype=np.int64)
        edge_sets = {1: data["wall_edges"] if comm.rank == 0 else empty,
                     2: data["farfield_edges"] if comm.rank == 0 else empty}
        names = {kwargs.get("wall_family", "Wall"): 1, kwargs.get("farfield_family", "Farfield"): 2}
        attach_facet_tags(mesh, _cgns_facet_tags(mesh, edge_sets, comm), names)
    else:
        attach_facet_tags(mesh, None)
    return mesh, info


def _xdmf_grid_names(path):
    """The names of the Grid nodes of an XDMF file (read by every rank)."""
    return [g.get("Name") for g in ET.parse(path).getroot().iter("Grid")]


def _read_xdmf(path, comm, mesh_name, facet_tags_name):
    with dolfinx.io.XDMFFile(comm, path, "r") as xdmf:
        mesh = xdmf.read_mesh(name=mesh_name)
        mesh.topology.create_entities(mesh.topology.dim - 1)
        grids = _xdmf_grid_names(path)
        if facet_tags_name is not None and facet_tags_name not in grids:
            raise ValueError("{} has no grid '{}' of facet tags (grids: {})".format(
                path, facet_tags_name, grids))
        name = facet_tags_name if facet_tags_name is not None else (
            "Facet tags" if "Facet tags" in grids else None)
        tags = xdmf.read_meshtags(mesh, name) if name is not None else None
    return attach_facet_tags(mesh, tags)


def _read_msh(path, comm, tdim):
    import dolfinx.io.gmsh
    partitioner = dolfinx.mesh.create_cell_partitioner(dolfinx.mesh.GhostMode.shared_facet, 2)
    data = dolfinx.io.gmsh.read_from_msh(path, comm, rank=0, gdim=tdim, partitioner=partitioner)
    names = {name: group.tag for name, group in data.physical_groups.items()
             if group.dim == data.mesh.topology.dim - 1}
    return attach_facet_tags(data.mesh, data.facet_tags, names)


def load_dolfinx_mesh(path, comm=MPI.COMM_WORLD, mesh_name="mesh", tdim=2, facet_tags_name=None,
                      **cgns_kwargs):
    """
    A dolfinx mesh from an XDMF file (grid `mesh_name`), a gmsh .msh file or a
    structured CGNS grid (cgns_to_dolfinx_mesh with `tdim`, cgns_kwargs passed
    on), by file extension. Returns (mesh, info); info is
    cgns_to_dolfinx_mesh's dict, or {} for the others. Collective.

    The boundary facet tags the file carries are stored on the mesh
    (attach_facet_tags): mesh.facet_tags is a MeshTags or None, mesh.facet_tag_names
    maps tag names to values where the format has names. XDMF: the grid named
    `facet_tags_name` (default: "Facet tags" if the file has it); .msh: the
    physical groups of facets, `tdim` being the mesh dimension; CGNS: the Wall
    (1) and Farfield (2) families of a planar grid, none for a structured
    volume grid, the BC patches (by name) of an unstructured volume grid.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".cgns":
        return cgns_to_dolfinx_mesh(path, comm, tdim=tdim, **cgns_kwargs)
    if ext == ".xdmf":
        return _read_xdmf(path, comm, mesh_name, facet_tags_name), {}
    if ext == ".msh":
        return _read_msh(path, comm, tdim), {}
    raise ValueError("unsupported mesh file '{}': expected .xdmf, .msh or .cgns".format(path))
