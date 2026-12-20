#!/usr/bin/env python3
"""Dr.PICZA3's editing and export commands, redone with today's tools.

What each command does was taken from Dr.PICZA3's help (DrPICZA.chm):

  ポリゴンメッシュを生成  "infer the object's shape from the scan points and make
                        new polygons; leave sparse parts open or fill holes along
                        the surrounding shape", sliders 隙間 (open .. close) and
                        細部の再現力 (high .. low), and ソリッド化 (closed solid).
      -> screened Poisson reconstruction (Open3D) with normals that point away
         from the turntable axis, which a rotary scan knows exactly; 隙間 trims
         the surface where the points are sparse, 細部 sets the octree depth and
         a quadric decimation; ソリッド化 keeps the closed Poisson surface.
  不正面を除去          "remove faces whose normal is nearly at right angles to the
                        scan direction, and faces with an edge longer than a
                        length; points that stay do not move".
  ノイズ除去            "lower the height difference to neighbouring points" ->
                        spikes out first, then edge-preserving smoothing
                        (picza_filters: remove_spikes + bilateral).
  凹凸反転 / ミラー      flip Z / flip X.
  エクスポート          STL (binary / text), DXF (3DFACE), points as text
                        (comma / space / tab, mm), PLY.

Units: mm. A scan is a picza_filters.Cloud (radius grid); a mesh is a
trimesh.Trimesh.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import picza_filters as pf  # noqa: E402


# ---------------------------------------------------------------- scan grid as a mesh
def grid_xyz(c: pf.Cloud) -> np.ndarray:
    """(rows, cols, 3) positions; NaN where there is no point."""
    nz, na = c.G.shape
    th = np.radians(np.arange(na) * c.step)
    X = c.G * np.cos(th)[None, :]
    Y = c.G * np.sin(th)[None, :]
    Z = np.repeat((np.arange(nz) * c.dz)[:, None], na, 1).astype(float)
    Z[np.isnan(c.G)] = np.nan
    return np.stack([X, Y, Z], -1)


def grid_faces(c: pf.Cloud, keep: np.ndarray | None = None):
    """Triangles of the simple scan mesh ("スキャンデータ" view): two per grid
    quad whose corners all have points. keep: optional (rows-1, cols) bool of
    quads to keep. Returns vertices (N, 3) and faces (M, 3) indexing them."""
    nz, na = c.G.shape
    ok = ~np.isnan(c.G)
    i, j = np.meshgrid(np.arange(nz - 1), np.arange(na), indexing="ij")
    j2 = (j + 1) % na
    quad = ok[i, j] & ok[i, j2] & ok[i + 1, j] & ok[i + 1, j2]
    far = c.G < 0                                # across the axis: a face never joins the two sides
    if far.any():
        quad &= (far[i, j] == far[i, j2]) & (far[i, j] == far[i + 1, j]) & (far[i, j] == far[i + 1, j2])
    if keep is not None:
        quad &= keep
    a, b, cc, d = (i * na + j)[quad], (i * na + j2)[quad], ((i + 1) * na + j)[quad], ((i + 1) * na + j2)[quad]
    F = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, cc], 1)])
    V = grid_xyz(c).reshape(-1, 3)
    return np.nan_to_num(V), F


# ---------------------------------------------------------------- 不正面を除去
def abnormal_quads(c: pf.Cloud, angle_deg: float = 80.0, max_edge_mm: float | None = None) -> np.ndarray:
    """(rows-1, cols) bool: quads to remove.

    angle: between the face normal and the reverse scan direction. In a rotary
    scan the laser points at the axis, so the reverse scan direction at a point
    is the outward radial direction. Faces past angle_deg are seen nearly
    edge-on by the sensor (the help: "near the dead zone, vertical walls,
    overhang borders") and are not trustworthy.
    max_edge_mm: faces with any edge longer than this go too (bridges over gaps).
    """
    P = grid_xyz(c)
    nz, na = c.G.shape
    p00, p01 = P[:-1], np.roll(P[:-1], -1, 1)
    p10, p11 = P[1:], np.roll(P[1:], -1, 1)
    n = np.cross(p11 - p00, p10 - p01)                   # quad normal (diagonals)
    nn = np.linalg.norm(n, axis=-1)
    centre = (p00 + p01 + p10 + p11) / 4
    radial = centre.copy(); radial[..., 2] = 0
    rn = np.linalg.norm(radial, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = np.abs(np.sum(n * radial, -1)) / (nn * rn)
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    bad = ang > angle_deg
    if max_edge_mm is not None:
        edges = [p01 - p00, p10 - p00, p11 - p01, p11 - p10]
        longest = np.max([np.linalg.norm(e, axis=-1) for e in edges], axis=0)
        bad |= longest > max_edge_mm
    return np.nan_to_num(bad).astype(bool)


def remove_abnormal_faces(c: pf.Cloud, angle_deg: float = 80.0, max_edge_mm: float | None = None):
    """Drop abnormal quads; a point that no longer belongs to any quad is dropped
    too. Points that stay keep their positions. Returns (new cloud, report)."""
    bad = abnormal_quads(c, angle_deg, max_edge_mm)
    nz, na = c.G.shape
    ok = ~np.isnan(c.G)
    i, j = np.meshgrid(np.arange(nz - 1), np.arange(na), indexing="ij")
    j2 = (j + 1) % na
    quad = ok[i, j] & ok[i, j2] & ok[i + 1, j] & ok[i + 1, j2]
    far = c.G < 0
    if far.any():                                # as grid_faces: no faces across the axis
        quad &= (far[i, j] == far[i, j2]) & (far[i, j] == far[i + 1, j]) & (far[i, j] == far[i + 1, j2])
    good = quad & ~bad
    used = np.zeros_like(ok)
    for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1)):
        ii, jj = i[good] + di, (j[good] + dj) % na
        used[ii, jj] = True
    G = np.where(used, c.G, np.nan)
    return pf.Cloud(G, c.dz, c.step, c.name), {
        "faces_before": int(quad.sum()), "faces_removed": int((quad & bad).sum()),
        "points_before": c.points, "points_after": int(used.sum())}


# ---------------------------------------------------------------- ノイズ除去
def remove_noise(c: pf.Cloud, strength: float = 1.0):
    """Spikes out, then smooth while keeping steps. strength scales the
    smoothing width (1.0 = 0.6 mm)."""
    out, rep = pf.apply(c, [{"filter": "remove_spikes"},
                            {"filter": "bilateral", "sigma_mm": 0.6 * strength}])
    return out, rep


# ---------------------------------------------------------------- 凹凸反転 / ミラー
def invert(c: pf.Cloud) -> pf.Cloud:
    """Flip the height (Z): the top of the scan becomes the bottom."""
    rows = np.where(~np.isnan(c.G).all(1))[0]
    G = np.full_like(c.G, np.nan)
    if len(rows):
        lo, hi = rows.min(), rows.max()
        G[lo:hi + 1] = c.G[lo:hi + 1][::-1]
    return pf.Cloud(G, c.dz, c.step, c.name)


def mirror(c: pf.Cloud) -> pf.Cloud:
    """Flip left and right (X): angle theta -> 180 - theta."""
    na = c.G.shape[1]
    idx = (int(round(180 / c.step)) - np.arange(na)) % na
    return pf.Cloud(c.G[:, idx], c.dz, c.step, c.name)


def invert_mesh(m):
    m = m.copy(); z = m.vertices[:, 2]
    m.vertices[:, 2] = z.max() + z.min() - z
    m.invert()                                  # keep the faces pointing outward
    return m


def mirror_mesh(m):
    m = m.copy(); m.vertices[:, 0] *= -1; m.invert()
    return m


# ---------------------------------------------------------------- ポリゴンメッシュを生成
def _cap_points(c: pf.Cloud, cell: float):
    """Points (and normals) filling the top and bottom rings, so the solid closes."""
    pts, nrm = [], []
    rows = np.where((~np.isnan(c.G)).sum(1) > c.G.shape[1] * 0.5)[0]
    if not len(rows):
        return np.zeros((0, 3)), np.zeros((0, 3))
    th = np.radians(np.arange(c.G.shape[1]) * c.step)
    for row, nz in ((rows.max(), 1.0), (rows.min(), -1.0)):
        r = c.G[row]
        ok = ~np.isnan(r)
        x, y = r[ok] * np.cos(th[ok]), r[ok] * np.sin(th[ok])
        from matplotlib.path import Path
        ring = Path(np.c_[x, y])
        R = float(np.nanmax(np.abs(r)))
        g = np.arange(-R, R + cell, cell)
        X, Y = np.meshgrid(g, g)
        inside = ring.contains_points(np.c_[X.ravel(), Y.ravel()], radius=-cell)
        q = np.c_[X.ravel()[inside], Y.ravel()[inside], np.full(inside.sum(), row * c.dz)]
        pts.append(q); nrm.append(np.tile([0, 0, nz], (len(q), 1)))
    return np.concatenate(pts), np.concatenate(nrm).astype(float)


def make_mesh(c: pf.Cloud, gap: float = 0.5, detail: float = 0.7, solid: bool = False,
              progress=lambda s: None):
    """Screened Poisson surface from the scan points.

    gap 0 (開ける) .. 1 (塞ぐ): the surface is kept up to 1.5 .. 8 scan cells
        away from the nearest scan point, so holes up to about twice that close.
    detail 0 (低い) .. 1 (高い): octree depth 7..10 and how far to decimate.
    solid (ソリッド化): a rotary scan has no top or bottom, so the top and
        bottom rings are filled with cap points first; the Poisson surface is
        then closed (watertight).
    Returns a trimesh.Trimesh and a report.
    """
    import open3d as o3d
    import trimesh
    from scipy.spatial import cKDTree

    P = grid_xyz(c).reshape(-1, 3)
    P = P[~np.isnan(P).any(1)]
    if len(P) < 100:
        raise ValueError("点が少なすぎます")
    progress("法線を推定しています")
    cell = max(c.dz, float(np.nanmedian(np.abs(c.G))) * np.radians(c.step))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=cell * 4, max_nn=30))
    N = np.asarray(pc.normals).copy()
    radial = P.copy(); radial[:, 2] = 0
    N[np.sum(N * radial, 1) < 0] *= -1                 # a rotary scan sees the outside: normals point away from the axis
    if solid:
        cp, cn = _cap_points(c, cell)
        P2, N2 = np.r_[P, cp], np.r_[N, cn]
    else:
        P2, N2 = P, N
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P2))
    pc.normals = o3d.utility.Vector3dVector(N2)
    depth = int(round(7 + 3 * np.clip(detail, 0, 1)))
    progress(f"面を再構成しています（深さ {depth}）")
    # a solid needs room around it, or the surface is cut open at the solver's box (scale 1.1 left 98 open edges)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth,
                                                                        scale=1.5 if solid else 1.1,
                                                                        linear_fit=True)
    V = np.asarray(mesh.vertices); F = np.asarray(mesh.triangles)
    if not solid:
        # keep only surface near the data; Poisson closes everything otherwise
        d, _ = cKDTree(P2).query(V, k=1)
        reach = cell * (1.5 + 6.5 * np.clip(gap, 0, 1))
        keepf = (d[F] <= reach).all(1)
        zlo, zhi = P[:, 2].min() - cell * 0.5, P[:, 2].max() + cell * 0.5   # nothing above or below the scan
        keepf &= ((V[F][:, :, 2] >= zlo) & (V[F][:, :, 2] <= zhi)).all(1)
        mesh.remove_triangles_by_mask(~keepf)
        mesh.remove_unreferenced_vertices()
    n0 = len(mesh.triangles)
    target = int(n0 * (0.25 + 0.75 * np.clip(detail, 0, 1)))
    if target < n0:
        progress("形を保ったまま面を減らしています")
        mesh = mesh.simplify_quadric_decimation(target)
    mesh.remove_degenerate_triangles(); mesh.remove_duplicated_triangles()
    if not solid:                       # on a closed surface this would open holes
        mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    def closed(Vx):
        t = trimesh.Trimesh(Vx, np.asarray(mesh.triangles), process=True)
        parts = t.split(only_watertight=False)       # Poisson can leave small bubbles
        if len(parts) > 1:
            t = max(parts, key=lambda m: len(m.faces))
        trimesh.repair.fill_holes(t)
        trimesh.repair.fix_normals(t)
        return t

    V0 = np.asarray(mesh.vertices)
    if solid:
        tm = closed(V0)
        # Poisson bulges the caps into domes: flatten them to the scanned top and
        # bottom, but only keep that if the solid stays closed (sharp corners can fold)
        Vf = V0.copy()
        Vf[:, 2] = np.clip(Vf[:, 2], P[:, 2].min(), P[:, 2].max())
        flat = closed(Vf)
        if flat.is_watertight or not tm.is_watertight:
            tm = flat
    else:
        tm = trimesh.Trimesh(V0, np.asarray(mesh.triangles), process=True)
    report = {"points": int(len(P)), "depth": depth, "faces": int(len(tm.faces)),
              "vertices": int(len(tm.vertices)), "watertight": bool(tm.is_watertight)}
    if tm.is_watertight:
        report["volume_mm3"] = round(float(tm.volume), 1)
    return tm, report


# ---------------------------------------------------------------- エクスポート
def scan_as_mesh(c: pf.Cloud):
    import trimesh
    V, F = grid_faces(c)
    m = trimesh.Trimesh(V, F, process=False)
    m.remove_unreferenced_vertices()
    return m


def export_stl(mesh, path, binary: bool = True):
    data = mesh.export(file_type="stl" if binary else "stl_ascii")
    pathlib.Path(path).write_bytes(data if isinstance(data, bytes) else data.encode())


def export_dxf(mesh, path):
    """Triangles as DXF 3DFACE entities (mm)."""
    import ezdxf
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    msp = doc.modelspace()
    for tri in mesh.vertices[mesh.faces]:
        msp.add_3dface([tuple(tri[0]), tuple(tri[1]), tuple(tri[2]), tuple(tri[2])])
    doc.saveas(str(path))


def export_points(P, path, sep: str = ","):
    """Points as text, one per line, mm: <X><sep><Y><sep><Z> (CR LF)."""
    sep = {"comma": ", ", "space": " ", "tab": "\t"}.get(sep, sep)
    P = np.asarray(P, float).reshape(-1, 3)
    P = P[~np.isnan(P).any(1)]
    with open(path, "w", newline="\r\n") as f:
        for x, y, z in P:
            f.write(f"{x:.3f}{sep}{y:.3f}{sep}{z:.3f}\n")
