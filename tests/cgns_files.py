"""
Small structured CGNS grids for the tests of utils/mesh_io_utils, written at test time: the tests need no mesh
files.

write_structured_cgns writes the CGNS/HDF5 node layout that VTK's CGNS reader (behind pyvista) reads. Every node
is an HDF5 group with label, name, type and flags attributes, and its data is in a " data" dataset. Arrays are in
Fortran index order, so (ni, nj, nk) node coordinates are stored as (nk, nj, ni) arrays. Boundary conditions are
FamilySpecified BC_t nodes, as in Pointwise's exports of the OAT15A grids.
"""
import numpy as np


def _text(s):
    return np.frombuffer(s.encode(), dtype=np.int8)


def _string_attribute(obj, name, value, size):
    """A null-terminated fixed-size string attribute: CGNS stores node names and labels in 33 bytes and the
    data type in 3, and VTK's reader reads exactly those sizes."""
    import h5py
    file_type = h5py.h5t.C_S1.copy()
    file_type.set_size(size)
    file_type.set_strpad(h5py.h5t.STR_NULLTERM)
    attribute = h5py.h5a.create(obj.id, name.encode(), file_type, h5py.h5s.create(h5py.h5s.SCALAR))
    attribute.write(np.array(value.encode().ljust(size, b"\0"), dtype="S{}".format(size)))


def _node(parent, name, label, kind="MT", data=None):
    group = parent.create_group(name)
    _string_attribute(group, "name", name, 33)
    _string_attribute(group, "label", label, 33)
    _string_attribute(group, "type", kind, 3)
    group.attrs.create("flags", np.array([1], dtype=np.int32))
    if data is not None:
        group.create_dataset(" data", data=data)
    return group


def write_structured_cgns(path, zones, families):
    """
    Write a structured multi-block CGNS file.

    zones: list of (name, xyz, bcs): xyz the (ni, nj, nk, 3) node coordinates, bcs a list of
        (BC name, family name, ((i0, j0, k0), (i1, j1, k1))) with 1-based, inclusive vertex ranges.
    families: {family name: CGNS BC type, e.g. "BCWallViscous"}.
    """
    import h5py
    with h5py.File(path, "w") as f:
        _string_attribute(f, "label", "Root Node of HDF5 File", 33)
        _string_attribute(f, "name", "HDF5 MotherNode", 33)
        _string_attribute(f, "type", "MT", 3)
        f.create_dataset(" format", data=_text("IEEE_LITTLE_32\0"))
        f.create_dataset(" hdf5version", data=np.frombuffer(b"HDF5 Version 1.8.20".ljust(33, b"\0"), dtype=np.int8))
        _node(f, "CGNSLibraryVersion", "CGNSLibraryVersion_t", "R4", np.array([3.4], dtype=np.float32))
        base = _node(f, "Base", "CGNSBase_t", "I4", np.array([3, 3], dtype=np.int32))
        for family, bc_type in families.items():
            _node(_node(base, family, "Family_t"), "FamBC", "FamilyBC_t", "C1", _text(bc_type))
        for name, xyz, bcs in zones:
            ni, nj, nk = xyz.shape[:3]
            size = np.array([[ni, nj, nk], [ni - 1, nj - 1, nk - 1], [0, 0, 0]], dtype=np.int64)
            zone = _node(base, name, "Zone_t", "I8", size)
            _node(zone, "ZoneType", "ZoneType_t", "C1", _text("Structured"))
            coordinates = _node(zone, "GridCoordinates", "GridCoordinates_t")
            for axis, coordinate in enumerate(("CoordinateX", "CoordinateY", "CoordinateZ")):
                _node(coordinates, coordinate, "DataArray_t", "R8",
                      np.ascontiguousarray(xyz[..., axis].transpose(2, 1, 0)))
            zone_bc = _node(zone, "ZoneBC", "ZoneBC_t")
            for bc_name, family, (lo, hi) in bcs:
                bc = _node(zone_bc, bc_name, "BC_t", "C1", _text("FamilySpecified"))
                _node(bc, "FamilyName", "FamilyName_t", "C1", _text(family))
                _node(bc, "GridLocation", "GridLocation_t", "C1", _text("Vertex"))
                _node(bc, "PointRange", "IndexRange_t", "I8", np.array([lo, hi], dtype=np.int64))


def ellipse_o_grid(n_loop=16, n_radial=5, span=(0.0, 10.0), a=115.0, b=10.0, outer=2000.0):
    """
    The two blocks of an O-grid in the X-Z plane, between the ellipse (a cos t, b sin t) (the wall) and the
    circle of radius `outer` (the far field), split at t = 0 and t = pi, with one span plane y = s per entry of
    `span`. Returns two (ni, nj, nk, 3) node arrays: i around the loop, j from the wall outward, k along the
    span. Both blocks take their cut lines from the same loop points, so their nodes coincide exactly there.
    """
    t = 2.0 * np.pi * np.arange(n_loop + 1) / n_loop
    wall = np.column_stack([a * np.cos(t), b * np.sin(t)])
    far = np.column_stack([outer * np.cos(t), outer * np.sin(t)])
    wall[-1], far[-1] = wall[0], far[0]                      # the loop closes exactly
    s = np.linspace(0.0, 1.0, n_radial) ** 2                 # clustered at the wall
    xz = (1.0 - s)[None, :, None] * wall[:, None, :] + s[None, :, None] * far[:, None, :]
    span = np.asarray(span, dtype=float)

    def block(columns):
        p = xz[columns]
        out = np.empty(p.shape[:2] + (len(span), 3))
        out[..., 0] = p[:, :, None, 0]
        out[..., 1] = span[None, None, :]
        out[..., 2] = p[:, :, None, 1]
        return out

    half = n_loop // 2
    return block(slice(0, half + 1)), block(slice(half, n_loop + 1))


def write_ellipse_o_grid(path, planar=True, n_loop=16, n_radial=5):
    """The O-grid of ellipse_o_grid as a CGNS file: one cell thick (two span planes) with Wall, Farfield and
    Symmetry families when planar, else three span planes (a volume grid). Returns the two blocks."""
    span = (0.0, 10.0) if planar else (0.0, 5.0, 10.0)
    blocks = ellipse_o_grid(n_loop=n_loop, n_radial=n_radial, span=span)
    zones = []
    for z, xyz in enumerate(blocks):
        ni, nj, nk = xyz.shape[:3]
        bcs = [("wall", "Wall", ((1, 1, 1), (ni, 1, nk))),
               ("farfield", "Farfield", ((1, nj, 1), (ni, nj, nk)))]
        if planar:
            bcs += [("symmetry_1", "Symmetry", ((1, 1, 1), (ni, nj, 1))),
                    ("symmetry_2", "Symmetry", ((1, 1, nk), (ni, nj, nk)))]
        zones.append(("block{}".format(z + 1), xyz, bcs))
    write_structured_cgns(path, zones, {"Wall": "BCWallViscous", "Farfield": "BCFarfield",
                                        "Symmetry": "BCSymmetryPlane"})
    return blocks
