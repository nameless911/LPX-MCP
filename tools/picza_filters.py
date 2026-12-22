#!/usr/bin/env python3
"""Point-cloud filters for rotary scans, applied to a chosen region.

A rotary scan is a grid: one row per height step, one column per angle step,
each cell a radius (NaN where the laser got no return). Filters work on that
grid, so "neighbours" are the cells around a point on the surface.

  cloud = load("scans/x.ply")                      # or a Dr.PICZA3 .pij
  cloud, report = apply(cloud, [
      {"filter": "remove_spikes", "threshold_mm": 0.5},
      {"filter": "bilateral", "sigma_mm": 0.6, "range_mm": 0.15,
       "region": {"z_min": 0, "z_max": 20}},
  ])
  save(cloud, "scans/x_filtered.ply")

Region keys (all optional, mm and degrees): z_min, z_max, angle_from,
angle_to (may wrap past 360), r_min, r_max. A filter changes only cells inside
its region; it may read the cells around them.

A cell may hold a negative radius: a point on the far side of the axis from
the laser (picza_sensei.radius; only when 軸の向こう側の点 is on). Those cells
form a second surface in the same grid, so every filter runs on each side on
its own (_by_side) and never mixes a point with one across the axis.
"""
from __future__ import annotations

import pathlib
import sys
import functools
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter
from scipy.signal import savgol_filter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from picza_sensei import write_ply  # noqa: E402

# Laser-to-normal angles (deg, the sign of incidence()) at which a glossy surface
# mirrors the laser into the receiver. See docs/protocol_notes.md.
BAND_DEG = (1.5, 6.5)


@dataclass
class Cloud:
    G: np.ndarray        # radius in mm, rows = height, columns = angle; NaN = no point
    dz: float            # mm between rows
    step: float          # degrees between columns
    name: str = ""
    faces: list | None = None    # a plane scan's own faces (picza_merge.Face); G is then only for display.
                                 # Any edit makes a new Cloud without them: they are the untouched measurement.
    own_angle: bool = False      # every column really is the laser angle its points were seen from
                                 # (a rotary scan, filtered or not; never a merge or a plane scan's G)

    @property
    def points(self) -> int:
        return int(np.sum(~np.isnan(self.G)))

    def xyz(self) -> np.ndarray:
        nz, na = self.G.shape
        th = np.radians(np.arange(na) * self.step)
        z = np.repeat((np.arange(nz) * self.dz)[:, None], na, 1)
        ok = ~np.isnan(self.G)
        r = self.G[ok]
        return np.c_[r * np.cos(th[None, :].repeat(nz, 0)[ok]), r * np.sin(th[None, :].repeat(nz, 0)[ok]), z[ok]]

    def cell_mm(self) -> tuple[float, float]:
        """Size of a cell on the surface: (height, along the circumference) in mm."""
        r = float(np.nanmedian(np.abs(self.G))) if self.points else 1.0
        return self.dz, r * np.radians(self.step)


# ---------------------------------------------------------------- reading / writing
def read_ply(path, with_kind: bool = False):
    """Points as x y z. with_kind: (points, kind), with the columns vx vy vz too if the file has them."""
    kind, props = "", []
    with open(path) as f:
        n = 0
        for line in f:
            if line.startswith("comment picza "):
                kind = line.split()[2]
            if line.startswith("property"):
                props.append(line.split()[-1])
            if line.startswith("element vertex"):
                n = int(line.split()[2])
            if line.strip() == "end_header":
                break
        # in pieces: one loadtxt over a big file holds the GIL until it is done, freezing the screen
        # when it runs on a worker thread
        parts, left = [], n
        while left > 0:
            part = np.loadtxt(f, max_rows=min(left, 20000), ndmin=2)
            if not len(part):
                break
            parts.append(part); left -= len(part)
    P = np.concatenate(parts) if parts else np.zeros((0, max(3, len(props))))
    if not with_kind:
        return P[:, :3]
    return P[:, :6 if props[:6] == ["x", "y", "z", "vx", "vy", "vz"] else 3], kind


def read_pij_scans(path) -> list[np.ndarray]:
    """Every scan in a Dr.PICZA3 project (.pij), each as points in mm.

    A scan's data follows a "{TRV" tag and a uint32 count. It is a run of
    little-endian int32 tokens: 'S' (0x53) starts a ring, 'V' (0x56) angle z r
    is a point, 'I' (0x49) angle z -32768 a point without a return. Angle in
    0.2 deg, z in 0.2 mm, r in 1/1016 in, the scanner's own units. A project
    can hold several scans (Dr.PICZA3's scan list), each with its own
    "{CSRS" header and "{TRV" block (2026-12-17).
    """
    b = pathlib.Path(path).read_bytes()
    scans = []
    pos = 0
    while True:
        k = b.find(b"{TRV", pos)
        if k < 0:
            break
        st = k + 8                                       # tag + uint32 count
        w = np.frombuffer(b[st:st + 4 * ((len(b) - st) // 4)], dtype="<i4")
        pts, i = [], 0
        while i < len(w):
            if w[i] == 0x53:
                i += 1
            elif w[i] in (0x56, 0x49) and i + 3 < len(w):
                a, z, r = w[i + 1:i + 4]
                if w[i] == 0x56 and 0 < r < 32768:
                    th = np.radians(a * 0.2)
                    rm = r * 25.4 / 1016
                    pts.append((rm * np.cos(th), rm * np.sin(th), z * 0.2))
                i += 4
            else:
                break
        if pts:
            scans.append(np.array(pts, float))
        pos = st + 4 * i
    if not scans:
        raise ValueError("no rotary scan data in this .pij")
    return scans


def read_pij(path) -> np.ndarray:
    """The first scan of a .pij (see read_pij_scans for all of them)."""
    return read_pij_scans(path)[0]


def read_points(path) -> np.ndarray:
    return read_pij(path) if str(path).lower().endswith(".pij") else read_ply(path)


def to_grid(P, name: str = "", negative: bool = False) -> Cloud:
    """Points of a rotary scan -> radius grid (height step x angle step, NaN = no return).

    negative: the file may hold points from across the axis (negative radii). A
    point's own angle then lands it in the cell of the laser angle half a turn
    away, which already has a point; it goes back to its own cell as a negative
    radius. Without negative, the later point wins the cell, as always.
    """
    P = np.asarray(P, float).reshape(-1, 3)
    zs = np.unique(np.round(P[:, 2], 3))
    dz = float(np.median(np.diff(zs))) if len(zs) > 1 else 1.0
    zi = np.round(P[:, 2] / dz).astype(int)
    ang = np.degrees(np.arctan2(P[:, 1], P[:, 0])) % 360
    # angle step: the finest spacing inside the fullest ring, snapped to 0.2 deg
    ring = ang[zi == np.bincount(zi).argmax()]
    d = np.diff(np.sort(ring))
    step = max(0.2, round(float(np.median(d[d > 1e-3])) / 0.2) * 0.2) if len(d) else 1.0
    nb = int(round(360 / step))
    ai = np.round(ang / step).astype(int) % nb
    G = np.full((zi.max() + 1, nb), np.nan)
    r = np.hypot(P[:, 0], P[:, 1])
    if not negative:
        G[zi, ai] = r
        return Cloud(G, dz, step, name)
    # first come first served; a point whose cell is taken moves across the axis (negative radius)
    _, first = np.unique(zi * nb + ai, return_index=True)
    taken = np.zeros(len(P), bool); taken[first] = True
    G[zi[taken], ai[taken]] = r[taken]
    zo, ao, ro = zi[~taken], (ai[~taken] + nb // 2) % nb, -r[~taken]
    free = np.isnan(G[zo, ao])
    G[zo[free], ao[free]] = ro[free]
    return Cloud(G, dz, step, name)


def to_grid_by_laser(P, V, name: str = "") -> Cloud:
    """Like to_grid for a rotary scan whose file says where the laser was: nothing to guess,
    points from across the axis go back to their own cell as negative radii."""
    zs = np.unique(np.round(P[:, 2], 3))
    dz = float(np.median(np.diff(zs))) if len(zs) > 1 else 1.0
    a = np.round(np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 360 / 0.2).astype(int) % 1800
    used = np.unique(a)
    k = int(np.gcd.reduce(np.append(used - used[0], 1800))) if len(used) > 1 else 5
    k = int(np.gcd(k, used[0])) or k
    zi = np.round(P[:, 2] / dz).astype(int)
    G = np.full((zi.max() + 1, 1800 // k), np.nan)
    G[zi, a // k] = (P[:, :2] * V[:, :2]).sum(1)
    return Cloud(G, dz, k * 0.2, name, own_angle=True)


def from_rings(rings, pitch_a: int, pitch_z: int, negative: bool = False, name: str = "") -> Cloud:
    """The grid straight from the scanner's rings: each value stays in the cell of the
    laser angle it was measured at, so a negative radius never meets another point."""
    from picza_sensei import radius
    na = 1800 // pitch_a
    G = np.full((len(rings), na), np.nan)
    for i, (start, vals) in enumerate(rings):
        for k, v in enumerate(vals):
            r = radius(v, negative)
            if r is not None:
                G[i, (round(start / pitch_a) + k) % na] = r
    return Cloud(G, pitch_z * 0.2, pitch_a * 0.2, name, own_angle=True)


def faces_file(path) -> pathlib.Path:
    """Where a plane scan's faces are kept: next to its PLY, which only holds the points."""
    return pathlib.Path(path).with_suffix(".faces.npz")


def load(path, negative: bool = False) -> Cloud:
    name = pathlib.Path(path).stem
    P, kind = (read_pij(path), "") if str(path).lower().endswith(".pij") else read_ply(path, True)
    if kind == "rotary" and P.shape[1] == 6 and len(P):
        c = to_grid_by_laser(P[:, :3], P[:, 3:], name)
    else:
        c = to_grid(P[:, :3], name, negative)
    if faces_file(path).exists():
        from picza_merge import Face
        with np.load(faces_file(path)) as z:
            c.faces = [Face(z[f"D{k}"], *map(float, m)) for k, m in enumerate(z["meta"])]
    return c


def save(cloud: Cloud, path) -> pathlib.Path:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if cloud.faces or cloud.own_angle:         # as measured: every point with the direction it was seen from
        from picza_merge import seen_from
        P, V = seen_from(cloud)
        write_ply(path, P.tolist(), V.tolist(), "plane" if cloud.faces else "rotary")
    else:
        write_ply(path, cloud.xyz().tolist())
    save_faces(cloud, path)
    return path


def save_faces(cloud: Cloud, path) -> None:
    """The faces that go with a PLY (load reads them back); removes a stale file if there are none."""
    if cloud.faces:
        np.savez_compressed(faces_file(path), meta=np.array([(f.angle, f.dx, f.dz) for f in cloud.faces]),
                            **{f"D{k}": f.D for k, f in enumerate(cloud.faces)})
    else:
        faces_file(path).unlink(missing_ok=True)      # of an older scan saved under this name


# ---------------------------------------------------------------- regions
def region_mask(cloud: Cloud, region: dict | None) -> np.ndarray:
    nz, na = cloud.G.shape
    z = np.arange(nz)[:, None] * cloud.dz
    a = np.arange(na)[None, :] * cloud.step
    m = np.ones((nz, na), bool)
    region = region or {}
    unknown = set(region) - {"z_min", "z_max", "angle_from", "angle_to", "r_min", "r_max"}
    if unknown:
        raise ValueError(f"unknown region keys: {sorted(unknown)}")
    if "z_min" in region:
        m &= z >= region["z_min"] - 1e-6
    if "z_max" in region:
        m &= z <= region["z_max"] + 1e-6
    if "angle_from" in region or "angle_to" in region:
        a0 = region.get("angle_from", 0.0) % 360
        a1 = region.get("angle_to", 360.0) % 360 or 360.0
        m &= ((a >= a0) & (a <= a1)) if a0 <= a1 else ((a >= a0) | (a <= a1))
    if "r_min" in region:                        # distance from the axis, either side
        m &= ~(np.abs(cloud.G) < region["r_min"])
    if "r_max" in region:
        m &= ~(np.abs(cloud.G) > region["r_max"])
    return m


# ---------------------------------------------------------------- helpers
def _by_side(fn):
    """Run fn(cloud, ...) -> per-cell array on each side of the axis on its own.

    The far side is handed over as positive radii and given back negative, so the
    filters never see a sign. A cell that was empty takes the near side's result
    if it has one (fill_holes). With no negative radii fn runs as it always did.
    """
    @functools.wraps(fn)
    def run(c, *a, **k):
        G = c.G
        far = G < 0
        if not far.any():
            return fn(c, *a, **k)
        near_c = Cloud(np.where(far, np.nan, G), c.dz, c.step, c.name)
        far_c = Cloud(np.where(far, -G, np.nan), c.dz, c.step, c.name)
        out_near, out_far = fn(near_c, *a, **k), fn(far_c, *a, **k)
        if fn.__name__.startswith("f_"):          # a new grid: the far side goes back negative
            out_far = -out_far
            empty = np.isnan(G)
            pick_far = far | (empty & np.isnan(out_near))
        else:                                      # a measure per cell: keep each cell's own side
            pick_far = far
        return np.where(pick_far, out_far, out_near)
    return run


def _cells(cloud: Cloud, mm: float) -> tuple[float, float]:
    cz, ca = cloud.cell_mm()
    return mm / cz, mm / ca


def _nan_gauss(G, sz, sa):
    """Gaussian smoothing that ignores NaN cells (wraps around the angle)."""
    ok = ~np.isnan(G)
    num = gaussian_filter(np.where(ok, G, 0.0), (sz, sa), mode=("nearest", "wrap"))
    den = gaussian_filter(ok.astype(float), (sz, sa), mode=("nearest", "wrap"))
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den, den


def _nan_median(G, kz, ka):
    """Median of the neighbourhood, NaN cells filled from the row median first."""
    fill = np.where(np.isnan(G), np.nanmedian(G), G)
    pad = ka // 2 + 1
    A = np.concatenate([fill[:, -pad:], fill, fill[:, :pad]], 1)   # wrap the angle by hand
    return median_filter(A, size=(kz, ka), mode="nearest")[:, pad:-pad]


def _odd(n: float) -> int:
    n = max(3, int(round(n)))          # at least 3 cells, or a median is a no-op
    return n if n % 2 else n + 1


def roughness(cloud: Cloud, mask: np.ndarray | None = None) -> float:
    """Std of the radius about a 9-cell running mean along each ring (mm): a noise gauge."""
    far = cloud.G < 0
    if far.any():                                 # each side about its own mean
        res = np.where(far, _residual(np.where(far, -cloud.G, np.nan)), _residual(np.where(far, np.nan, cloud.G)))
        if mask is not None:
            res = np.where(mask, res, np.nan)
        v = float(np.nanstd(res)) if np.isfinite(res).any() else float("nan")
        return v if np.isfinite(v) else None
    G = cloud.G
    k = 4
    P = np.concatenate([G[:, -k:], G, G[:, :k]], 1)
    from numpy.lib.stride_tricks import sliding_window_view as sw
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(sw(P, 2 * k + 1, axis=1), axis=2)
        res = G - mean
        if mask is not None:
            res = np.where(mask, res, np.nan)
        v = float(np.nanstd(res))
    return v if np.isfinite(v) else None


def _residual(G):
    k = 4
    P = np.concatenate([G[:, -k:], G, G[:, :k]], 1)
    from numpy.lib.stride_tricks import sliding_window_view as sw
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return G - np.nanmean(sw(P, 2 * k + 1, axis=1), axis=2)


# ---------------------------------------------------------------- filters
@_by_side
def spike_deviation(c: Cloud, size_mm: float = 1.0) -> np.ndarray:
    """How sharp each point is: |radius - median of its size_mm neighbourhood| (mm)."""
    kz, ka = _cells(c, size_mm)
    med = _nan_median(c.G, _odd(max(3, kz)), _odd(max(3, ka)))
    return np.abs(c.G - med)


def _in_span(dev, threshold_mm, max_mm):
    with np.errstate(invalid="ignore"):
        sel = dev > threshold_mm
        if max_mm is not None:
            sel &= dev <= max_mm
    return sel


@_by_side
def f_remove_spikes(c: Cloud, m, threshold_mm: float = 0.5, size_mm: float = 1.0,
                    max_mm: float | None = None):
    bad = m & _in_span(spike_deviation(c, size_mm), threshold_mm, max_mm)
    G = c.G.copy(); G[bad] = np.nan
    return G


@_by_side
def incidence(c: Cloud, normal_mm: float = 1.0) -> np.ndarray:
    """Signed horizontal angle (deg) between the laser ray and the surface normal.

    The laser points at the table axis, so a ray meets the surface at angle
    atan(dr/dtheta / r): 0 when the surface faces the sensor squarely, positive
    when the surface turns one way. The surface is median-filtered and smoothed
    over normal_mm first, or the scanner noise would swamp the derivative.
    """
    kz, ka = _cells(c, normal_mm)
    M = _nan_median(c.G, _odd(kz), _odd(ka))
    S, _ = _nan_gauss(M, *_cells(c, normal_mm * 1.5))
    dth = np.radians(c.step)
    drdth = (np.roll(S, -1, 1) - np.roll(S, 1, 1)) / (2 * dth)
    return np.degrees(np.arctan2(drdth, S))


def _ring_reference(c: Cloud, size_mm: float) -> np.ndarray:
    """Expected radius along each ring that follows curves: a median (to ignore
    spikes and streaks) then a quadratic Savitzky-Golay fit over size_mm.
    A plain median sits inside a curved surface and flags good points there."""
    _, ka = _cells(c, size_mm / 2)
    med = _nan_median(c.G, 1, _odd(ka))
    _, kw = _cells(c, size_mm)
    w = _odd(max(5, kw))
    pad = w // 2 + 1
    A = np.concatenate([med[:, -pad:], med, med[:, :pad]], 1)
    return savgol_filter(A, w, 2, axis=1)[:, pad:-pad]


@_by_side
def specular_deviation(c: Cloud, band_min_deg: float = BAND_DEG[0], band_max_deg: float = BAND_DEG[1],
                       size_mm: float = 4.0, normal_mm: float = 3.0) -> np.ndarray:
    """|radius - curve-following reference| (mm) where the surface faces the
    mirror angle (band_min_deg..band_max_deg); NaN elsewhere."""
    s = incidence(c, normal_mm)
    dev = np.abs(c.G - _ring_reference(c, size_mm))
    dev[~((s >= band_min_deg) & (s <= band_max_deg))] = np.nan
    return dev


@_by_side
def f_remove_specular(c: Cloud, m, band_min_deg: float = BAND_DEG[0], band_max_deg: float = BAND_DEG[1],
                      threshold_mm: float = 0.3, size_mm: float = 4.0, normal_mm: float = 3.0,
                      max_mm: float | None = None):
    """Drop points that sit where a glossy surface mirrors the laser into the camera.

    On the LPX-250 the spikes on glossy faces come when the face turns +2..+6.5 deg
    from the laser, worst at +4 (charger, 2026-12-22, docs/protocol_notes.md): the face
    then bisects laser and camera. Inside that band a point is dropped if it is more than
    threshold_mm off the median of a window size_mm wide along the ring (wide,
    because a mirror streak runs the full height and is several columns wide);
    outside the band nothing is touched.

    Measured on the charger faces (z 3-24 mm, 2026-12-16), face std / good points lost:
      raw 0.232 / -;  remove_spikes 0.3: 0.154 / 51;  remove_specular: 0.167 / 111;
      remove_specular then remove_spikes 0.5: 0.141 / 183.
    So on flat faces it is not better than remove_spikes at the same threshold:
    good points there are rarely 0.3 mm off anyway. The band only helps where
    the surface has real fine detail that remove_spikes would cut. Normals come
    from the surface itself, so a wide mirror streak can still shift the band.
    """
    dev = specular_deviation(c, band_min_deg, band_max_deg, size_mm, normal_mm)
    bad = m & _in_span(dev, threshold_mm, max_mm)
    G = c.G.copy(); G[bad] = np.nan
    return G


# filter name -> (deviation function, the params it takes) for showing the distribution
DEVIATION = {
    "remove_spikes": (lambda c, size_mm=1.0, **_: spike_deviation(c, size_mm), ("size_mm",)),
    "remove_specular": (lambda c, band_min_deg=BAND_DEG[0], band_max_deg=BAND_DEG[1], size_mm=4.0, normal_mm=3.0, **_:
                        specular_deviation(c, band_min_deg, band_max_deg, size_mm, normal_mm),
                        ("band_min_deg", "band_max_deg", "size_mm", "normal_mm")),
}


@_by_side
def f_median(c: Cloud, m, size_mm: float = 0.6):
    kz, ka = _cells(c, size_mm)
    med = _nan_median(c.G, _odd(kz), _odd(ka))
    return np.where(m & ~np.isnan(c.G), med, c.G)


@_by_side
def f_gaussian(c: Cloud, m, sigma_mm: float = 0.5):
    sz, sa = _cells(c, sigma_mm)
    sm, _ = _nan_gauss(c.G, sz, sa)
    return np.where(m & ~np.isnan(c.G), sm, c.G)


@_by_side
def f_bilateral(c: Cloud, m, sigma_mm: float = 0.6, range_mm: float | None = None):
    """Edge-preserving: neighbours count less the more their radius differs.

    range_mm defaults to 2.5 x the roughness in the region, so the scanner's
    own noise is smoothed but steps well above it are kept.
    """
    if range_mm is None:
        range_mm = 2.5 * (roughness(c, m) or 0.1)
    sz, sa = _cells(c, sigma_mm)
    rz, ra = int(np.ceil(2 * sz)), int(np.ceil(2 * sa))
    G = c.G
    ok = ~np.isnan(G)
    num = np.zeros_like(G); den = np.zeros_like(G)
    Gp = np.pad(np.where(ok, G, 0.0), ((rz, rz), (0, 0)), mode="edge")
    okp = np.pad(ok, ((rz, rz), (0, 0)), mode="edge")
    nz = G.shape[0]
    for dzc in range(-rz, rz + 1):
        rows = Gp[rz + dzc:rz + dzc + nz]
        okr = okp[rz + dzc:rz + dzc + nz]
        for dac in range(-ra, ra + 1):
            ws = np.exp(-0.5 * ((dzc / sz) ** 2 + (dac / sa) ** 2))
            nb = np.roll(rows, -dac, 1)
            okn = np.roll(okr, -dac, 1)
            with np.errstate(invalid="ignore"):
                wr = np.exp(-0.5 * ((nb - G) / range_mm) ** 2)
            w = np.where(okn & ok, ws * wr, 0.0)
            num += w * nb; den += w
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    return np.where(m & ok, out, G)


@_by_side
def f_fill_holes(c: Cloud, m, max_gap_mm: float = 1.0):
    sz, sa = _cells(c, max_gap_mm / 2)
    sm, den = _nan_gauss(c.G, max(sz, 0.5), max(sa, 0.5))
    # fill only cells that have real points nearby (den well above zero)
    fill = m & np.isnan(c.G) & (den > 0.2)
    return np.where(fill, sm, c.G)


def f_remove_bad_faces(c: Cloud, m, band_min_deg: float = BAND_DEG[0], band_max_deg: float = BAND_DEG[1],
                       evidence: float = 0.25):
    """Drop the patches the scanner could not see properly (picza_merge.assess)."""
    from picza_merge import suspect_mask
    G = c.G.copy(); G[m & suspect_mask(c, (band_min_deg, band_max_deg), evidence)] = np.nan
    return G


def f_delete(c: Cloud, m):
    G = c.G.copy(); G[m] = np.nan
    return G


FILTERS = {
    "remove_spikes": (f_remove_spikes, "Drop points farther than threshold_mm from the median of their size_mm neighbourhood (spikes, grazing-angle streaks). A point is dropped only up to max_mm if given (keep huge outliers, or pick a band of sharpness). Params: threshold_mm=0.5, size_mm=1.0, max_mm=none"),
    "remove_specular": (f_remove_specular, "Drop mirror-reflection spikes on glossy surfaces: only where the surface turns band_min_deg..band_max_deg from the laser (measured on a glossy charger: +2..+6.5 deg, worst at +4), a point more than threshold_mm off the median along the ring is dropped. Only acts inside that band, so real detail elsewhere is left alone; on flat faces it is not better than remove_spikes (charger test 2026-12-16). Params: band_min_deg=1.5, band_max_deg=6.5, threshold_mm=0.3, size_mm=4.0, normal_mm=3.0, max_mm=none"),
    "remove_bad_faces": (f_remove_bad_faces, "Drop whole patches the scanner could not see properly: the surface turns band_min_deg..band_max_deg from the laser AND at least the share `evidence` of the cells there are missing or jumping. Unlike remove_specular it takes the good-looking points among them too, so follow it with a re-scan (plan_rescans) and merge_clouds. Params: band_min_deg, band_max_deg (default: the measured band), evidence=0.25"),
    "median": (f_median, "Replace each point by the median of a size_mm square around it (at least 3 x 3 cells). Params: size_mm=0.6"),
    "gaussian": (f_gaussian, "Gaussian smoothing over the surface (NaN-aware). Rounds edges too. Params: sigma_mm=0.5"),
    "bilateral": (f_bilateral, "Edge-preserving smoothing: like gaussian, but neighbours whose radius differs by much more than range_mm barely count, so steps and engraved lines survive. Params: sigma_mm=0.6, range_mm=auto (2.5 x the roughness in the region)"),
    "fill_holes": (f_fill_holes, "Fill missing points whose gap is up to about max_gap_mm, from the points around them. Params: max_gap_mm=1.0"),
    "delete": (f_delete, "Delete every point in the region (e.g. the table, a stand, plug blades). No params."),
}


def apply(cloud: Cloud, steps: list[dict]) -> tuple[Cloud, list[dict]]:
    """Run filters in order. Each step: {"filter": name, "region": {...}, **params}."""
    report = []
    G = cloud.G.copy()
    for i, st in enumerate(steps):
        st = dict(st)
        name = st.pop("filter", None)
        region = st.pop("region", None)
        if name not in FILTERS:
            raise ValueError(f"step {i + 1}: unknown filter {name!r}; known: {', '.join(FILTERS)}")
        cur = Cloud(G, cloud.dz, cloud.step, cloud.name)
        m = region_mask(cur, region)
        before_pts, before_rough = cur.points, roughness(cur, m)
        new = FILTERS[name][0](cur, m, **st)
        moved = np.abs(np.nan_to_num(new) - np.nan_to_num(G))
        after = Cloud(new, cloud.dz, cloud.step, cloud.name)
        report.append({
            "step": i + 1, "filter": name, "params": st, "region": region or "all",
            "cells_in_region": int(m.sum()),
            "points_before": before_pts, "points_after": after.points,
            "changed_points": int(np.sum((moved > 1e-9) & ~np.isnan(new) & ~np.isnan(G))),
            "max_change_mm": round(float(np.max(np.where(~np.isnan(new) & ~np.isnan(G), moved, 0))), 4),
            "roughness_mm_before": None if before_rough is None else round(before_rough, 4),
            "roughness_mm_after": None if (ra := roughness(after, m)) is None else round(ra, 4),
        })
        G = new
    return Cloud(G, cloud.dz, cloud.step, cloud.name, own_angle=cloud.own_angle), report


def info(cloud: Cloud) -> dict:
    ok = ~np.isnan(cloud.G)
    rows = np.where(ok.any(1))[0]
    cz, ca = cloud.cell_mm()
    return {
        "points": cloud.points,
        "rows": int(cloud.G.shape[0]), "columns": int(cloud.G.shape[1]),
        "z_step_mm": round(cloud.dz, 3), "angle_step_deg": round(cloud.step, 3),
        "cell_mm": {"height": round(cz, 3), "circumference": round(ca, 3)},
        "z_range_mm": [round(float(rows.min() * cloud.dz), 2), round(float(rows.max() * cloud.dz), 2)] if len(rows) else None,
        "r_range_mm": [round(float(np.nanmin(cloud.G)), 2), round(float(np.nanmax(cloud.G)), 2)] if ok.any() else None,
        "r_median_mm": round(float(np.nanmedian(np.abs(cloud.G))), 2) if ok.any() else None,
        "points_across_axis": int(np.sum(cloud.G < 0)),
        "roughness_mm": None if (rg := roughness(cloud)) is None else round(rg, 4),
    }
