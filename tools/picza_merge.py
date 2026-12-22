#!/usr/bin/env python3
"""Which faces a scan cannot be trusted on, what to scan again, and merging several scans.

The LPX-250 measures badly where a glossy surface mirrors the laser straight into
the receiver. The receiver sits beside the laser, so that happens at one small
range of horizontal angles between the laser and the surface normal (BAND_DEG,
measured on a glossy charger, docs/protocol_notes.md). The same place is fine
seen from another angle, which is what the other scan mode gives.

  views(cloud)            the measurement as grids that know where the laser was
  assess(view)            per cell: incidence angle, trust 0..1, suspect or not
  plan(cloud)             suspect clusters and the scans that would re-take them
  merge([cloud, ...])     one cloud from several scans of an object that did not move

Angles: laser and normal are azimuths in the table's frame, incidence = laser - normal
(the sign of picza_filters.incidence).
"""
from __future__ import annotations

import math
import pathlib
import sys
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_closing, label, maximum_filter, minimum_filter, uniform_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import picza_filters as pf  # noqa: E402
from picza_sensei import LATERAL_MM, radius  # noqa: E402

BAND_DEG = pf.BAND_DEG


@dataclass
class Face:
    """One face of a plane scan: depth along the laser, rows = height, columns = lateral."""
    D: np.ndarray        # mm from the axis towards the laser; NaN = no return
    angle: float         # table angle = laser azimuth, deg
    dx: float            # mm between columns; the middle column is on the axis
    dz: float

    @property
    def u(self) -> np.ndarray:
        n = self.D.shape[1]
        return (np.arange(n) - (n - 1) / 2) * self.dx


def faces_from_scan(got, pitch_x: int, pitch_z: int, negative: bool = True) -> list[Face]:
    """picza_sensei.plane_scan's result -> faces, thinned to the lateral pitch asked for."""
    out = []
    for angle, _, rows in got:
        if not rows:
            continue
        n = len(rows[0][1])
        cols = np.arange((n // 2) % pitch_x, n, pitch_x)        # keeps the column on the axis
        cols = cols[:len(cols) - (1 - len(cols) % 2)]           # and as many on both sides of it
        cols = cols - (cols[len(cols) // 2] - n // 2)
        D = np.array([[radius(v[k], negative) if 0 <= k < n else None for k in cols]
                      for _, v in rows], float)
        out.append(Face(D, angle * 0.2 % 360, pitch_x * LATERAL_MM, pitch_z * 0.2))
    return out


def plane_cloud(faces: list[Face], name: str = "") -> pf.Cloud:
    """A Cloud for a plane scan: a rotary grid to look at, and the faces themselves."""
    P = np.concatenate([_xyz(v)[np.isfinite(v.D)] for v in (_view_of(f) for f in faces)])
    c = pf.to_grid(P, name)
    c.faces = faces
    return c


# ---------------------------------------------------------------- views
@dataclass
class View:
    """Depth grid seen by a laser whose azimuth is known for every column."""
    D: np.ndarray        # signed depth from the axis, NaN = no return
    laser: np.ndarray    # azimuth per column, deg
    u: np.ndarray        # lateral position per column, mm (0 in a rotary scan)
    dz: float
    pitch: float         # deg (rotary) or mm (plane) between columns
    rotary: bool

    def col_mm(self) -> float:
        if not self.rotary:
            return self.pitch
        r = np.nanmedian(np.abs(self.D)) if np.isfinite(self.D).any() else 1.0
        return max(1e-3, float(r) * math.radians(self.pitch))


def _view_of(f: Face) -> View:
    return View(f.D, np.full(f.D.shape[1], f.angle), f.u, f.dz, f.dx, False)


def views(c: pf.Cloud) -> list[View]:
    if c.faces:
        return [_view_of(f) for f in c.faces]
    n = c.G.shape[1]
    out = []
    for side in (1, -1):                       # points across the axis are another surface
        D = np.where(c.G * side > 0, c.G, np.nan)
        if np.isfinite(D).sum() > 20:
            out.append(View(D, np.arange(n) * c.step, np.zeros(n), c.dz, c.step, True))
    return out


def _xyz(v: View) -> np.ndarray:
    a = np.radians(v.laser); c, s = np.cos(a), np.sin(a)
    z = np.repeat(np.arange(len(v.D))[:, None] * v.dz, v.D.shape[1], 1)
    return np.stack([v.D * c - v.u * s, v.D * s + v.u * c, z], -1)


def seen_from(c: pf.Cloud) -> tuple[np.ndarray, np.ndarray]:
    """Every measured point, and for each the unit vector from it towards the laser that saw it.

    Only for a scan as measured: in a merge a point comes from several directions.
    """
    P, V = [], []
    if c.faces:
        for v in views(c):
            ok = np.isfinite(v.D)
            a = np.radians(np.broadcast_to(v.laser[None, :], v.D.shape)[ok])
            P.append(_xyz(v)[ok]); V.append(np.column_stack([np.cos(a), np.sin(a), np.zeros(len(a))]))
    elif c.own_angle:
        a = np.radians(np.broadcast_to(np.arange(c.G.shape[1])[None, :] * c.step, c.G.shape)[np.isfinite(c.G)])
        P.append(c.xyz()); V.append(np.column_stack([np.cos(a), np.sin(a), np.zeros(len(a))]))
    else:
        raise ValueError("this cloud does not know where its points were seen from")
    return np.concatenate(P), np.concatenate(V)


def _pad(v: View, A, k):
    """k columns more on each side: round the turn for a rotary scan, else nothing there."""
    if v.rotary:
        return np.concatenate([A[:, -k:], A, A[:, :k]], 1)
    return np.pad(A, ((0, 0), (k, k)), constant_values=np.nan)


def _nanmed(A, size, most=(5, 9)):
    """Median over a (rows, columns) window, NaN left out. A wide window is sampled at
    up to `most` rows x columns: enough for a median, and a fine scan stays quick."""
    kz, kx = size[0] // 2, size[1] // 2
    dz, dx = (np.unique(np.round(np.linspace(-k, k, min(2 * k + 1, m))).astype(int)) for k, m in zip((kz, kx), most))
    P = np.pad(A, ((kz, kz), (kx, kx)), constant_values=np.nan).astype(np.float32)
    out = np.empty(A.shape)
    nz, nx = A.shape
    for a in range(0, nz, 64):                 # in blocks of rows, to keep the sorted copy small
        b = min(nz, a + 64)
        W = np.sort(np.stack([P[a + kz + i:b + kz + i, kx + j:kx + j + nx] for i in dz for j in dx], -1), axis=-1)
        n = np.isfinite(W).sum(-1)             # NaN sort last
        lo = np.take_along_axis(W, np.maximum((n - 1) // 2, 0)[..., None], -1)[..., 0]
        hi = np.take_along_axis(W, np.minimum(n // 2, W.shape[-1] - 1)[..., None], -1)[..., 0]
        out[a:b] = np.where(n > 0, (lo + hi) / 2, np.nan)
    return out


def _cols(v: View, mm: float, most: int = 15) -> int:
    return int(min(most, max(1, round(mm / v.col_mm()))))


# ---------------------------------------------------------------- how far to trust each cell
@dataclass
class Assessment:
    incidence: np.ndarray    # laser - normal, horizontal, deg
    noisy: np.ndarray        # share of missing or jumping cells around each cell, 0..1
    suspect: np.ndarray      # bool, on cells with or without a point
    trust: np.ndarray        # 0..1, 0 where there is no point


NOISE_MM = 0.15              # a jump from the neighbours' median that good data rarely makes


def assess(v: View, band=BAND_DEG, evidence: float = 0.25) -> Assessment:
    """Angle, noise and trust of every cell.

    A cell is suspect when its surface is inside the band AND at least `evidence` of
    the cells about 1 mm around it are missing or jump by more than NOISE_MM, and
    2.5 times as many as on the same scan's surfaces well away from the band. The angle alone is not enough: a matt
    surface measures well in the band too.
    """
    lag, half = _cols(v, 1.2), _cols(v, 1.6)
    k = lag + half + 1
    P = _pad(v, v.D, k)
    # slope from differences across 2 x lag, then their median over about 3 mm: a streak
    # narrower than that cannot turn the angle
    dif = np.full(P.shape, np.nan)
    span = np.radians(v.pitch) if v.rotary else v.pitch
    dif[:, lag:-lag] = (P[:, 2 * lag:] - P[:, :-2 * lag]) / (2 * lag * span)
    if v.rotary:
        dif /= np.where(np.abs(P) > 0.5, P, np.nan)
    rows = 2 * int(min(3, max(1, round(1.0 / v.dz)))) + 1
    slope = _nanmed(dif, (rows, 2 * half + 1))
    inc = np.degrees(np.arctan(slope))[:, k:-k]

    kj = _cols(v, 0.6, 5)
    J = P - _nanmed(P, (rows, 2 * kj + 1))
    on = np.isfinite(inc)                      # on the object, whether a point came back or not
    jump = np.abs(J[:, k:-k]) > NOISE_MM * np.sqrt(1 + np.nan_to_num(np.tan(np.radians(inc))) ** 2)
    miss = ~np.isfinite(v.D) & _inside(v)
    bad = np.where(on & (np.isfinite(v.D) | miss), (jump | miss).astype(float), np.nan)
    q = _cols(v, 1.0)
    B = _pad(v, bad, q)
    ok = np.isfinite(B)
    num = uniform_filter(np.where(ok, B, 0.0), (rows, 2 * q + 1), mode="nearest")
    den = uniform_filter(ok.astype(float), (rows, 2 * q + 1), mode="nearest")
    noisy = np.where(den > 0, num / np.maximum(den, 1e-9), 0.0)[:, q:-q]

    # what this object does where it cannot mirror: a rough surface is noisy at every angle
    away = on & (np.abs(inc) < 40) & ((inc < band[0] - 8) | (inc > band[1] + 8))
    lim = max(evidence, 2.5 * float(noisy[away].mean())) if away.any() else evidence
    # round a tight corner the angle sweeps through the band within a millimetre: count a
    # cell when the angles within 1 mm of it reach the band
    I = _pad(v, inc, q)
    lo = minimum_filter(np.where(np.isfinite(I), I, np.inf), (1, 2 * q + 1))[:, q:-q]
    hi = maximum_filter(np.where(np.isfinite(I), I, -np.inf), (1, 2 * q + 1))[:, q:-q]
    suspect = on & (lo <= band[1]) & (hi >= band[0]) & (noisy >= lim)
    trust = np.cos(np.radians(np.nan_to_num(inc, nan=80.0))) ** 2 * np.clip(1 - noisy, 0.05, 1) ** 2
    trust = np.where(suspect, 0.02, trust)
    trust = np.where(np.isfinite(v.D), np.maximum(trust, 0.01), 0.0)
    return Assessment(inc, noisy, suspect, trust)


def _inside(v: View) -> np.ndarray:
    """Cells between points of the same row no more than about 4 mm apart: a hole, not the outside."""
    w = _cols(v, 4.0, 60)
    ok = _pad(v, np.where(np.isfinite(v.D), 1.0, 0.0), w)
    ok = np.nan_to_num(ok) > 0
    return binary_closing(ok, np.ones((1, w + 1), bool))[:, w:-w]


def suspect_mask(c: pf.Cloud, band=BAND_DEG, evidence: float = 0.25) -> np.ndarray:
    """Suspect cells of a cloud's own grid (as a rotary scan), for the filter and for showing."""
    m = np.zeros(c.G.shape, bool)
    for v in views(pf.Cloud(c.G, c.dz, c.step)):
        m |= assess(v, band, evidence).suspect
    return m


def drop_suspect(c: pf.Cloud, band=BAND_DEG, evidence: float = 0.25) -> tuple[pf.Cloud, int]:
    """The cloud without its suspect points: (cloud, points dropped). A plane scan keeps its faces."""
    if c.faces:
        faces, n = [], 0
        for f in c.faces:
            s = assess(_view_of(f), band, evidence).suspect & np.isfinite(f.D)
            n += int(s.sum())
            faces.append(Face(np.where(s, np.nan, f.D), f.angle, f.dx, f.dz))
        return (plane_cloud(faces, c.name) if any(np.isfinite(f.D).any() for f in faces)
                else pf.Cloud(np.full_like(c.G, np.nan), c.dz, c.step, c.name)), n
    s = suspect_mask(c, band, evidence) & np.isfinite(c.G)
    return pf.Cloud(np.where(s, np.nan, c.G), c.dz, c.step, c.name), int(s.sum())


# ---------------------------------------------------------------- what to scan again
CLEAR_DEG = 5.0          # keep a re-scan this far outside the band: the noise spreads past its ends
MAX_TILT_DEG = 45.0      # and not flatter to the laser than this
STREAK_MM = 2.0          # how far a streak spreads from the spot that mirrors
PART_DEG = 18.0          # the most the normals may spread within one face's share of a patch
MIN_AREA_MM2 = 5.0       # smaller suspect specks are left to the spike filter


def _circ_mean(deg) -> float:
    a = np.radians(deg)
    return float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360)


def _wrap(d):
    return (np.asarray(d) + 180) % 360 - 180


def clusters(c: pf.Cloud, band=BAND_DEG, evidence: float = 0.25) -> list[dict]:
    """The suspect patches of a scan, biggest first: where they are and which way they face."""
    out = []
    for k, v in enumerate(views(c)):
        a = assess(v, band, evidence)
        m = binary_closing(np.pad(a.suspect, 2), np.ones((3, 3), bool))[2:-2, 2:-2] | a.suspect
        lab, n = label(m, np.ones((3, 3)))
        if v.rotary:                           # join patches cut by the 0 / 360 seam
            for i, j in zip(lab[:, 0], lab[:, -1]):
                if i and j and i != j:
                    lab[lab == j] = i
        # where a cell has no point, its row's nearest point stands in
        fill = _nanmed(v.D, (3, 2 * _cols(v, 2.0) + 1))
        X = _xyz(View(np.where(np.isfinite(v.D), v.D, fill), v.laser, v.u, v.dz, v.pitch, v.rotary))
        normal = v.laser[None, :] - a.incidence
        for i in np.unique(lab[lab > 0]):
            sel = (lab == i) & np.isfinite(normal) & np.isfinite(X).all(-1)
            area = float(sel.sum()) * v.dz * v.col_mm()
            if area < MIN_AREA_MM2:
                continue
            mid = _circ_mean(normal[sel])
            lo, hi = np.percentile(_wrap(normal[sel] - mid), [10, 90])
            P = X[sel]
            out.append({"view": k, "rotary": v.rotary, "laser_deg": None if v.rotary else float(v.laser[0]),
                        "area_mm2": area, "normal_deg": mid, "normal_span": (float(lo), float(hi)),
                        "z": (float(P[:, 2].min()), float(P[:, 2].max())), "center": P.mean(0), "points": P,
                        "normals": normal[sel],
                        "missing": int((~np.isfinite(v.D[sel])).sum()), "cells": int(sel.sum())})
    out.sort(key=lambda q: -q["area_mm2"])
    return out


def _parts(q: dict, i: int) -> list[dict]:
    """Patch i as pieces one table angle can each show: round a corner the normals spread too far for one."""
    d = _wrap(q["normals"] - q["normal_deg"])
    lo, hi = np.percentile(d, [2, 98])
    n = max(1, math.ceil((hi - lo) / PART_DEG))
    edge = np.linspace(lo, hi, n + 1)
    out = []
    for k in range(n):
        m = (d >= edge[k] if k else d >= -180) & (d < edge[k + 1] if k < n - 1 else d <= 180)
        if m.any():
            a = np.percentile(d[m], [10, 90])
            mid = float(a.mean())
            # round a tight corner the re-scan has a streak of its own on the normals inside the
            # band, and it is a millimetre or two wide: turn that much further away
            t = math.radians(q["normal_deg"] + mid)
            across = np.percentile(q["points"][m][:, :2] @ [-math.sin(t), math.cos(t)], [10, 90])
            bend = float(a[1] - a[0]) / max(0.5, float(across[1] - across[0]))
            out.append({"patch": i, "clear": min(24.0, CLEAR_DEG + STREAK_MM * bend), "normal_deg": q["normal_deg"] + mid, "normal_span": (float(a[0]) - mid, float(a[1]) - mid),
                        "points": q["points"][m], "area_mm2": q["area_mm2"] * float(m.mean())})
    big = [x for x in out if x["area_mm2"] >= MIN_AREA_MM2]      # a sliver is not worth a scan
    return big or [max(out, key=lambda x: x["area_mm2"])]


def _angle_score(A: np.ndarray, q: dict, band) -> np.ndarray:
    """How well table angles A would show patch q: 0 = inside the band or too flat, else cos^2."""
    i0 = _wrap(A - q["normal_deg"]) - q["normal_span"][1]
    i1 = _wrap(A - q["normal_deg"]) - q["normal_span"][0]
    clear = (i1 <= band[0] - q["clear"]) | (i0 >= band[1] + q["clear"])
    worst = np.maximum(np.abs(i0), np.abs(i1))
    return np.where(clear & (worst <= MAX_TILT_DEG), np.cos(np.radians(worst)) ** 2, 0.0)


def plan(c: pf.Cloud, band=BAND_DEG, evidence: float = 0.25, mode: str = "other") -> dict:
    """Suspect patches of a scan and the scans that would re-take them.

    mode "other": a rotary scan's patches go to plane faces, a plane scan's to a rotary
    scan over their heights. "plane": plane faces either way. A plane face is not turned
    square to the patch: square (0 deg) is only just outside the band, so the table
    angle keeps every normal of the patch CLEAR_DEG away from it, more round a corner. One face takes as many
    patches as it can.
    """
    found = clusters(c, band, evidence)
    if mode not in ("other", "plane", "rotary"):
        raise ValueError("mode must be other, plane or rotary")
    src_plane = bool(c.faces)
    want_rotary = mode == "rotary" or (mode == "other" and src_plane)
    dz = round(c.dz, 1)
    scans, left = [], list(range(len(found)))
    if want_rotary and found:
        z0, z1 = min(q["z"][0] for q in found), max(q["z"][1] for q in found)
        scans.append({"mode": "rotary", "z_min_mm": round(float(max(0.0, z0 - 1)), 1), "z_max_mm": round(float(z1 + 1), 1),
                      "angle_pitch_deg": 0.4, "z_pitch_mm": dz, "patches": left})
        left = []
    A = np.arange(0, 360, 1.0)
    todo = [part for i in left for part in _parts(found[i], i)]
    area = np.array([t["area_mm2"] for t in todo])
    S = np.array([_angle_score(A, t, band) for t in todo])
    open_ = np.ones(len(todo), bool)
    while open_.any():
        # the angle that takes the most area still open, then the squarest of those
        k = int(np.argmax((area[open_, None] * (S[open_] > 0) + 0.5 * area[open_, None] * S[open_]).sum(0)))
        got = open_ & (S[:, k] > 0)
        ang = float(A[k])
        if not got.any():                      # no angle is clear of the band for all of it: its best side
            b = int(np.where(open_)[0][0]); got[b] = True
            ang = (todo[b]["normal_deg"] + todo[b]["normal_span"][0] + band[0] - todo[b]["clear"]) % 360
        P = np.concatenate([todo[b]["points"] for b in np.where(got)[0]])
        t = math.radians(ang)
        half = float(np.abs(-P[:, 0] * math.sin(t) + P[:, 1] * math.cos(t)).max()) + 2.0
        scans.append({"mode": "plane", "angle_deg": round(ang * 5) / 5, "width_mm": round(2 * half, 1),
                      "z_min_mm": round(float(max(0.0, P[:, 2].min() - 1)), 1), "z_max_mm": round(float(P[:, 2].max() + 1), 1),
                      "x_pitch_mm": round(float(max(LATERAL_MM, min(0.5, c.cell_mm()[1]))), 3), "z_pitch_mm": dz,
                      "patches": sorted({todo[b]["patch"] for b in np.where(got)[0]})})
        open_ &= ~got
    return {"patches": found, "scans": scans, "source": "plane" if src_plane else "rotary", "band_deg": tuple(band)}


# ---------------------------------------------------------------- merging
@dataclass
class _Samples:
    P: np.ndarray        # xyz
    n: np.ndarray        # normal azimuth, deg
    w: np.ndarray        # trust
    bad: np.ndarray      # suspect
    du: np.ndarray       # spacing along the surface, mm
    dz: np.ndarray
    az: np.ndarray       # laser azimuth, deg
    noisy: np.ndarray    # share of bad cells around it


FIELDS = ("P", "n", "w", "bad", "du", "dz", "az", "noisy")


def _samples(c: pf.Cloud, band, evidence) -> _Samples:
    parts = []
    for v in views(c):
        a = assess(v, band, evidence)
        ok = np.isfinite(v.D) & np.isfinite(a.incidence)
        col = np.radians(v.pitch) * np.abs(v.D) if v.rotary else np.full(v.D.shape, v.pitch)
        du = col / np.maximum(np.cos(np.radians(np.nan_to_num(a.incidence))), 0.2)
        parts.append((_xyz(v)[ok], (v.laser[None, :] - a.incidence)[ok], a.trust[ok], a.suspect[ok], du[ok],
                      np.full(int(ok.sum()), v.dz), np.broadcast_to(v.laser[None, :], v.D.shape)[ok], a.noisy[ok]))
    return _Samples(*(np.concatenate(x) for x in zip(*parts)))


def _turn(V, a):
    c, s = math.cos(a), math.sin(a)
    return np.column_stack([V[:, 0] * c - V[:, 1] * s, V[:, 0] * s + V[:, 1] * c])


# A plane scan against a rotary one, as the machine makes them: turn (deg) and shift across the laser (mm).
PLANE_OFFSET = (-1.35, 0.25)


def _align(S: _Samples, T: _Samples, sideways: bool = False, max_mm: float = 3.0, max_deg: float = 4.0) -> dict:
    """Small turn about the axis and shift that lay S on T (point to plane, trusted points only).

    sideways (between a rotary and a plane scan) also fits one shift across the laser,
    the same on every face: the two modes disagree by about -1.5 deg and 0.2 mm that way
    (docs/protocol_notes.md), which no shift of the object can take up. The fit starts from that
    and is held near it: a flat plate slides along itself without the gap showing it.
    """
    s, t = S.w > 0.5, T.w > 0.5
    if s.sum() < 100 or t.sum() < 100:
        return {"used": False, "why": "too few trusted points"}
    P0, Q = S.P[s], T.P[t]
    az = np.radians(S.az)
    across = np.column_stack([-np.sin(az), np.cos(az), np.zeros(len(az))])
    A0 = across[s]
    N = np.column_stack([np.cos(np.radians(T.n[t])), np.sin(np.radians(T.n[t]))])
    NS = np.column_stack([np.cos(np.radians(S.n[s])), np.sin(np.radians(S.n[s]))])
    tree = cKDTree(Q)

    def move(p, P, A):
        P = P + p[3] * A
        c, q = math.cos(p[0]), math.sin(p[0])
        return np.column_stack([P[:, 0] * c - P[:, 1] * q + p[1], P[:, 0] * q + P[:, 1] * c + p[2], P[:, 2]])

    def residual(p, reach):
        M = move(p, P0, A0)
        d, i = tree.query(M, distance_upper_bound=reach)
        ok = np.isfinite(d)
        ok[ok] = (_turn(NS[ok], p[0]) * N[i[ok]]).sum(1) > 0.7      # not the other side of a thin plate
        return ok, M[ok], i[ok], ((M[ok, :2] - Q[i[ok], :2]) * N[i[ok]]).sum(1)

    home = np.array([math.radians(PLANE_OFFSET[0]), 0.0, 0.0, PLANE_OFFSET[1]]) if sideways else np.zeros(4)
    p = home.copy()
    *_, r0 = residual(p, 3.0)
    if len(r0) < 50:
        return {"used": False, "why": "the scans do not overlap"}
    for reach in [3.0] * 5 + [1.5] * 10:
        ok, M, i, r = residual(p, reach)
        if len(r) < 50:
            return {"used": False, "why": "the scans do not overlap"}
        n = N[i]
        J = np.column_stack([n[:, 1] * M[:, 0] - n[:, 0] * M[:, 1], n[:, 0], n[:, 1],
                             (n * _turn(A0[ok, :2], p[0])).sum(1) * sideways])
        h = max(0.03, 1.5 * float(np.median(np.abs(r))))
        w = 1 / np.maximum(1, np.abs(r) / h)
        # a round object cannot say how far it turned: the small damping keeps that at 0
        hold = np.array([400.0, 3.0, 3.0, 3.0] if sideways else [10.0, 1.0, 1.0, 1.0]) * len(r) * (1e-2 if sideways else 1e-3)
        pull = hold * (p - home) if sideways else 0.0
        step = np.linalg.solve(J.T @ (J * w[:, None]) + np.diag(hold), -J.T @ (w * r) - pull)
        c, q = math.cos(step[0]), math.sin(step[0])
        p = np.array([p[0] + step[0], c * p[1] - q * p[2] + step[1], q * p[1] + c * p[2] + step[2], p[3] + step[3]])
        if np.abs(step).max() < 1e-6:
            break
    *_, r1 = residual(p, 1.5)
    rep = {"turn_deg": round(math.degrees(p[0]), 3), "shift_mm": [round(float(x), 3) for x in p[1:3]],
           "sideways_mm": round(float(p[3]), 3),
           "gap_mm_before": round(float(np.median(np.abs(r0))), 4), "gap_mm_after": round(float(np.median(np.abs(r1))), 4)}
    if abs(math.degrees(p[0])) > max_deg or np.hypot(p[1], p[2]) > max_mm:
        return {"used": False, "why": "it would have to move too far: was the object moved between scans?", **rep}
    if np.median(np.abs(r1)) > np.median(np.abs(r0)):
        return {"used": False, "why": "no better than as measured", **rep}
    S.P = move(p, S.P, across); S.n = S.n + math.degrees(p[0]); S.az = S.az + math.degrees(p[0])
    return {"used": True, **rep}


def _align_all(S: list[_Samples], clouds: list[pf.Cloud]) -> list[dict]:
    """Fit the scans to each other, in place."""
    moved = []

    def stack(ks):
        return _Samples(*(np.concatenate([getattr(S[k], f) for k in ks]) for f in FIELDS))
    # A single plane face cannot say how far it turned, but all of them share the table's
    # frame: they move as one. Each rotary scan goes all the way round and is fitted alone.
    planes = [k for k, c in enumerate(clouds) if c.faces]
    rots = [k for k in range(len(S)) if k not in planes]
    placed = rots[:1] or planes            # a rotary scan stays put if there is one
    for ks in ([planes] if rots and planes else []) + [[k] for k in rots[1:]]:
        G = stack(ks)
        rep = _align(G, stack(placed), sideways=ks == planes)
        moved.append({"scans": ks, **rep})
        at = 0
        for k in ks:
            n = len(S[k].P)
            for f in ("P", "n", "az"):
                setattr(S[k], f, getattr(G, f)[at:at + n])
            at += n
        placed = placed + ks
    return moved


def _fuse(S: list[_Samples], dz: float, step: float, nz: int, nb: int):
    """Weighted radius of every grid cell: (cell numbers, radii, total weight, each scan's share)."""
    cell, val, wt, src = [], [], [], []
    for k, s in enumerate(S):
        r = np.hypot(s.P[:, 0], s.P[:, 1])
        phi = np.degrees(np.arctan2(s.P[:, 1], s.P[:, 0])) % 360
        lean = _wrap(phi - s.n)                # the surface against the radius direction
        ok = (np.abs(lean) < 80) & (r > 0.5)
        r, phi, lean, w, z, du, sdz = (x[ok] for x in (r, phi, lean, s.w, s.P[:, 2], s.du, s.dz))
        slope = np.tan(np.radians(lean))
        reach = np.degrees(0.5 * du * np.cos(np.radians(lean)) / r) + step / 2      # half its spacing, as angle
        kmax = int(min(20, math.ceil(np.percentile(reach, 99) / step)))
        j0, i0 = np.round(phi / step), np.round(z / dz)
        for a in range(-kmax, kmax + 1):
            dth = (j0 + a) * step - phi
            for b in range(-int(math.ceil(sdz.max() / dz / 2)), int(math.ceil(sdz.max() / dz / 2)) + 1):
                m = (np.abs(dth) <= reach) & (np.abs((i0 + b) * dz - z) <= sdz / 2 + 1e-6) & (i0 + b >= 0) & (i0 + b < nz)
                near = np.exp(-0.5 * (dth[m] / np.maximum(reach[m], 1e-6)) ** 2)
                cell.append(((i0[m] + b) * nb + (j0[m] + a) % nb).astype(np.int64))
                val.append(r[m] * (1 + slope[m] * np.radians(dth[m]))); wt.append(w[m] * near)
                src.append(np.full(int(m.sum()), k))
    cell, val, wt, src = map(np.concatenate, (cell, val, wt, src))
    o = np.lexsort((val, cell)); cell, val, wt, src = cell[o], val[o], wt[o], src[o]
    uq, first, inv = np.unique(cell, return_index=True, return_inverse=True)
    cum = np.cumsum(wt); base = np.concatenate([[0], cum])[first]
    total = np.bincount(inv, wt)
    past = (cum - base[inv]) >= total[inv] / 2
    at = np.minimum.reduceat(np.where(past, np.arange(len(val)), len(val) - 1), first)
    med = val[at]
    w2 = wt * (np.abs(val - med[inv]) <= 0.2)
    R = np.bincount(inv, w2 * val) / np.maximum(np.bincount(inv, w2), 1e-12)
    share = [round(float(np.sum(w2 * (src == k)) / max(w2.sum(), 1e-12)), 3) for k in range(len(S))]
    return uq, R, total, share


def merge(clouds: list[pf.Cloud], band=BAND_DEG, evidence: float = 0.25, align: bool = True,
          keep_suspect: bool = False, name: str = "") -> tuple[pf.Cloud, dict]:
    """One cloud from several scans of the same object, left where it was on the table.

    Every point votes for the radius of the cells it covers, with its trust as weight:
    the weighted median picks the surface, and the points within 0.2 mm of it are averaged.
    A suspect point has next to no weight, so another scan's good point replaces it;
    where nobody saw the place well the cell stays empty unless keep_suspect.
    The result is a rotary grid (radius over angle and height), so of an overhang only
    the best-supported layer survives.
    """
    if len(clouds) < 2:
        raise ValueError("merging needs at least two scans")
    S = [_samples(c, band, evidence) for c in clouds]
    moved = _align_all(S, clouds) if align else []
    dz = min(c.dz for c in clouds)
    rot = [c.step for c in clouds if not c.faces]
    r_med = float(np.median(np.hypot(*S[0].P[:, :2].T)))
    step = min(rot) if rot else next(s for s in (0.4, 1.0, 2.0) if s >= 2.0 or
                                     math.radians(s) * r_med >= min(f.dx for c in clouds for f in c.faces))
    nb, nz = int(round(360 / step)), int(round(max(s.P[:, 2].max() for s in S) / dz)) + 1

    # Round 1 knows the angles only from each scan itself, and a mirror streak on a corner
    # bends those. Round 2 takes them from round 1's shape, which the other scans have
    # already put right, and weighs every point again.
    for x in S:
        x.w = np.where(x.bad, 0.02, x.w * (1 - x.noisy).clip(0.05) ** 2)
    uq, R, total, share = _fuse(S, dz, step, nz, nb)
    G = np.full(nz * nb, np.nan); G[uq] = R
    first = View(G.reshape(nz, nb), np.arange(nb) * step, np.zeros(nb), dz, step, True)
    inc = assess(first, band, evidence).incidence
    for x in S:
        i = np.clip(np.round(x.P[:, 2] / dz).astype(int), 0, nz - 1)
        j = np.round(np.degrees(np.arctan2(x.P[:, 1], x.P[:, 0])) / step).astype(int) % nb
        known = np.isfinite(inc[i, j])
        x.n = np.where(known, j * step - np.nan_to_num(inc[i, j]), x.n)
        a = _wrap(x.az - x.n)
        x.bad = (a >= band[0] - 1) & (a <= band[1] + 1) & (x.noisy >= evidence)
        w = np.cos(np.radians(np.clip(a, -80, 80))) ** 2 * (1 - x.noisy).clip(0.05) ** 4
        x.w = np.where(x.bad, 0.02, np.maximum(w, 0.01))
    uq, R, total, share = _fuse(S, dz, step, nz, nb)
    good = total > 0.03                        # a suspect point's trust is 0.02
    G = np.full(nz * nb, np.nan)
    use = good | keep_suspect
    G[uq[use]] = R[use]
    out = pf.Cloud(G.reshape(nz, nb), dz, step, name)
    return out, {"points": out.points, "z_step_mm": dz, "angle_step_deg": step, "weight_share": share,
                 "suspect_points_in": [int(s.bad.sum()) for s in S], "cells_nobody_saw_well": int((~good).sum()),
                 "alignment": moved}


# ---------------------------------------------------------------- running planned scans
def scan_units(s: dict) -> dict:
    """A planned scan in the scanner's units; the bottom sits on a whole number of z pitches."""
    pz = max(1, round(s["z_pitch_mm"] / 0.2))
    bottom = int(s["z_min_mm"] / 0.2 // pz) * pz
    u = {"pz": pz, "bottom": bottom, "height": max(bottom + pz, math.ceil(round(s["z_max_mm"] / 0.2, 6)))}
    if s["mode"] == "rotary":
        u["pa"] = max(1, round(s["angle_pitch_deg"] / 0.2))
        if 1800 % u["pa"]:
            raise ValueError("angle_pitch_deg must divide 360")
    else:
        from picza_sensei import plane_units
        u["w"], u["px"] = plane_units(s["width_mm"], s["x_pitch_mm"] + 1e-3)
        u["angle"] = round(s["angle_deg"] / 0.2) % 1800
    return u


def _lift(A: np.ndarray, u: dict) -> np.ndarray:
    """Rows from the table up: the ones below the scan's bottom are empty."""
    return np.concatenate([np.full((u["bottom"] // u["pz"], A.shape[1]), np.nan), A])


def run_scan(lpx, s: dict, progress=print, should_stop=lambda: False, on_points=None,
             negative: bool = False) -> pf.Cloud | None:
    """Run one planned scan on the scanner -> its cloud (None if nothing came back).

    on_points(row, xyz) is called as rows arrive, from this thread.
    """
    from picza_sensei import plane_points, plane_scan, ring_points, rotary_scan
    u = scan_units(s)
    z0 = u["bottom"] * 0.2

    def show(i, pts):
        if on_points:
            P = np.asarray(pts, np.float32).reshape(-1, 3)
            P[:, 2] += z0
            on_points(i, P)

    if s["mode"] == "rotary":
        _, rings = rotary_scan(lpx, u["height"], u["pa"], u["pz"], progress, should_stop, bottom=u["bottom"],
                               on_ring=lambda i, st, v: show(i, ring_points(i, st, v, u["pa"], u["pz"], negative)))
        if not rings:
            return None
        c = pf.from_rings(rings, u["pa"], u["pz"], negative)
        c.G = _lift(c.G, u)
        return c if c.points else None

    def row(f, i, st, v):
        pts = np.asarray(plane_points(u["angle"], [(st, v)], u["px"], u["pz"]), np.float32).reshape(-1, 3)
        pts[:, 2] += i * u["pz"] * 0.2
        show(i, pts)
    got = plane_scan(lpx, u["w"], u["height"], u["px"], u["pz"], (u["angle"],), progress, should_stop, row, u["bottom"])
    faces = [Face(_lift(f.D, u), f.angle, f.dx, f.dz) for f in faces_from_scan(got, u["px"], u["pz"])]
    return plane_cloud(faces) if any(np.isfinite(f.D).any() for f in faces) else None


def describe(s: dict) -> str:
    """One planned scan in words (Japanese, for the GUI)."""
    z = f"高さ {s['z_min_mm']:g}〜{s['z_max_mm']:g} mm"
    if s["mode"] == "rotary":
        return f"回転スキャン：{z}、{s['angle_pitch_deg']:g}°・{s['z_pitch_mm']:g} mm ごと"
    return f"平面スキャン：台 {s['angle_deg']:g}°、幅 {s['width_mm']:g} mm、{z}"


# ---------------------------------------------------------------- merging without a grid
def merge_points(clouds: list[pf.Cloud], band=BAND_DEG, evidence: float = 0.25, voxel_mm: float = 0.4,
                 align: bool = True, trace: bool = False) -> tuple[np.ndarray, np.ndarray, dict]:
    """Merge scans into points with normals: (P, N, report). For any shape.

    merge() keeps one radius per angle and height, so of a thin plate or a stand behind
    it only one layer survives. Here every point stays where it is: normals point back
    to the laser that saw them, points of low trust that contradict better ones nearby
    are dropped, and the rest are averaged along their normal, by trust, one per voxel.
    trace: the report also holds every measured point, its weight and whether it was kept
    (picza_holes.explain turns that into reasons).
    """
    import open3d as o3d
    S = [_samples(c, band, evidence) for c in clouds]
    moved = _align_all(S, clouds) if align and len(S) > 1 else []
    A = _Samples(*(np.concatenate([getattr(s, f) for s in S]) for f in FIELDS))
    src = np.concatenate([np.full(len(s.P), k) for k, s in enumerate(S)])
    w = np.where(A.bad, 0.02, np.maximum(A.w * (1 - A.noisy).clip(0.05) ** 2, 0.01))

    # normals from the trusted points around, turned towards the laser
    trusted = w > 0.35
    if trusted.sum() < 100:
        raise ValueError("too few trusted points to merge")
    cell = float(max(voxel_mm, np.median(A.du), np.median(A.dz)))
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(A.P[trusted]))
    pc.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * cell, max_nn=40))
    Nt = np.asarray(pc.normals).copy()
    az = np.radians(A.az); L = np.column_stack([np.cos(az), np.sin(az), np.zeros(len(az))])
    Nt[(Nt * L[trusted]).sum(1) < 0] *= -1
    tree = cKDTree(A.P[trusted])

    # a doubtful point is judged by the good surface facing the same laser within 3 mm of it
    N = np.zeros_like(A.P); N[trusted] = Nt
    keep = trusted.copy()
    q = np.where(~trusted)[0]
    d, i = tree.query(A.P[q], k=12, distance_upper_bound=3.0)
    near = np.isfinite(d)
    j = np.where(near, i, 0)
    face = (Nt[j] * L[q][:, None, :]).sum(-1) > 0.1
    near &= face
    off = np.abs(((A.P[q][:, None, :] - A.P[trusted][j]) * Nt[j]).sum(-1))
    count = near.sum(1)
    ranked = np.sort(np.where(near, off, np.inf), axis=1)      # the middle one of those that count
    dist = np.where(count > 0, ranked[np.arange(len(q)), np.maximum(count - 1, 0) // 2], np.inf)
    first = np.argmax(near, 1)
    N[q] = np.where(count[:, None] > 0, Nt[j[np.arange(len(q)), first]], L[q])
    alone = (count == 0) & ~A.bad[q] & (A.noisy[q] < 0.5)      # the only view of a steep or small part
    keep[q] = ((count >= 3) & (dist < 0.25)) | alone
    every = {"P": A.P, "src": src, "w": w, "az": A.az, "inc": _wrap(A.az - A.n), "noisy": A.noisy, "bad": A.bad}
    idx = np.where(keep)[0]
    P, N, w, src = A.P[keep], N[keep], w[keep], src[keep]

    # then everybody against everybody: out goes a point that the weight of its neighbours denies
    tree = cKDTree(P)
    fine = np.ones(len(P), bool)
    for a in range(0, len(P), 200000):
        b = min(len(P), a + 200000)
        d, i = tree.query(P[a:b], k=32, distance_upper_bound=2.0 * cell)
        ok = np.isfinite(d); i = np.where(ok, i, 0)
        same = ok & ((N[i] * N[a:b, None, :]).sum(-1) > 0.5)
        off = np.abs(((P[a:b, None, :] - P[i]) * N[i]).sum(-1))
        g = np.where(same, w[i] ** 2, 0.0)
        # its own weight counts among those for it, so a lone good point stays
        fine[a:b] = (g * (off < 0.2)).sum(1) >= 0.5 * g.sum(1)
    P, N, w, src = P[fine], N[fine], w[fine], src[fine]
    every["kept"] = np.zeros(len(A.P), bool); every["kept"][idx[fine]] = True

    # average along the normal over the points facing the same way, then one point per voxel
    tree = cKDTree(P)
    out = P.copy()
    for a in range(0, len(P), 200000):
        b = min(len(P), a + 200000)
        d, i = tree.query(P[a:b], k=24, distance_upper_bound=1.5 * cell)
        ok = np.isfinite(d); i = np.where(ok, i, 0)
        same = ok & ((N[i] * N[a:b, None, :]).sum(-1) > 0.8)
        h = ((P[i] - P[a:b, None, :]) * N[a:b, None, :]).sum(-1)
        g = np.where(same & (np.abs(h) < 0.6), w[i] * np.exp(-0.5 * (np.where(ok, d, 0) / cell) ** 2), 0.0)
        out[a:b] += N[a:b] * ((g * h).sum(1) / np.maximum(g.sum(1), 1e-12))[:, None]
    side = np.round(N * 0.9).astype(np.int64) + 1             # opposite faces of a thin wall never share a voxel
    key = np.column_stack([np.floor(out / voxel_mm).astype(np.int64), side])
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel(); tot = np.bincount(inv, w)
    Q = np.column_stack([np.bincount(inv, w * out[:, k]) / tot for k in range(3)])
    M = np.column_stack([np.bincount(inv, w * N[:, k]) / tot for k in range(3)])
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
    return Q, M, {"points": len(Q), "used": [int((src == k).sum()) for k in range(len(S))],
                  "measured": [len(s.P) for s in S], "suspect_points_in": [int(s.bad.sum()) for s in S],
                  "alignment": moved, **({"trace": every} if trace else {})}


def mesh_points(P: np.ndarray, N: np.ndarray, reach_mm: float = 1.5, depth: int = 10):
    """Screened Poisson surface through merged points, cut off reach_mm from the nearest point."""
    import open3d as o3d
    import trimesh
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P))
    pc.normals = o3d.utility.Vector3dVector(N)
    m, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pc, depth=depth, scale=1.1, linear_fit=True)
    V, F = np.asarray(m.vertices), np.asarray(m.triangles)
    d, _ = cKDTree(P).query(V)
    F = F[(d[F] <= reach_mm).all(1)]
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(V), o3d.utility.Vector3iVector(F))
    which, size, _ = m.cluster_connected_triangles()           # crumbs: under 1 % of the biggest piece
    size = np.asarray(size)
    if len(size):
        F = F[size[np.asarray(which)] >= 0.01 * size.max()]
    t = trimesh.Trimesh(V, F, process=True)
    t.remove_unreferenced_vertices()
    return t
