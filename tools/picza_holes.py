#!/usr/bin/env python3
"""Holes of a merged mesh, the table angles that see into them, and why the merge chose what it chose.

  holes(mesh)                      where the surface is open: [Hole], biggest first
  group_holes(mesh, holes, ...)    those holes as a few decisions: one table angle each, with causes
  explain(Q, M, trace, names)      the merged surface in patches, each with every scan's
                                   part in it and the reason, in words (Japanese, for the GUI)

Seeing takes two clear lines: from the laser to the spot and from the spot to the receiver.
The receiver is taken to sit RECEIVER_DEG to one side: a mirror sends the beam into it when
the surface is turned +4 deg (measured, docs/protocol_notes.md), so it is about twice that away.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import picza_merge as mg

RECEIVER_DEG = -8.0
MIN_HOLE_MM2 = 2.0


@dataclass
class Hole:
    points: np.ndarray        # the rim
    inside: np.ndarray        # points across the opening
    center: np.ndarray
    normal: np.ndarray        # the way the surface around it faces
    area_mm2: float
    drawn: bool = False       # a region the user drew, not a hole found
    cause: str = ""           # a key of CAUSES
    id: str = ""              # H1, H2... by size; A1... for drawn regions


# ---------------------------------------------------------------- finding them
def _area(P, n) -> float:
    """Area of the rim's outline seen along n (points in any order: by angle round the middle)."""
    n = n / max(np.linalg.norm(n), 1e-9)
    a = np.cross(n, [0, 0, 1.0]) if abs(n[2]) < 0.9 else np.cross(n, [1.0, 0, 0])
    a /= np.linalg.norm(a); b = np.cross(n, a)
    q = np.column_stack([(P - P.mean(0)) @ a, (P - P.mean(0)) @ b])
    q = q[np.argsort(np.arctan2(q[:, 1], q[:, 0]))]
    return 0.5 * abs(float(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - q[:, 1] * np.roll(q[:, 0], -1))))


def _across(P, c, step=0.8) -> np.ndarray:
    """Points between the middle and the rim."""
    n = int(np.clip(math.ceil(np.linalg.norm(P - c, axis=1).max() / step), 1, 6))
    rim = P[:: max(1, len(P) // 60)]
    return np.concatenate([c[None]] + [c + (rim - c) * (k / (n + 1)) for k in range(1, n + 1)])


def holes(mesh, min_mm2: float = MIN_HOLE_MM2) -> list[Hole]:
    V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    E = np.sort(F[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    face = np.repeat(np.arange(len(F)), 3)
    key = E[:, 0].astype(np.int64) * len(V) + E[:, 1]
    _, first, count = np.unique(key, return_index=True, return_counts=True)
    open_ = first[count == 1]
    if not len(open_):
        return []
    B, FN = E[open_], np.asarray(mesh.face_normals)[face[open_]]
    ids, inv = np.unique(B, return_inverse=True); inv = inv.reshape(B.shape)
    n, lab = connected_components(coo_matrix((np.ones(len(B)), (inv[:, 0], inv[:, 1])), shape=(len(ids),) * 2), False)
    el = lab[inv[:, 0]]
    order = np.argsort(el, kind="stable"); cut = np.searchsorted(el[order], np.arange(n + 1))
    out = []
    for k in range(n):
        e = order[cut[k]:cut[k + 1]]
        if len(e) < 6:
            continue
        P = V[np.unique(B[e])]; nrm = FN[e].mean(0)
        if np.linalg.norm(nrm) < 0.2:                 # a rim that goes round the object: use its flattest direction
            nrm = np.linalg.svd(P - P.mean(0), full_matrices=False)[2][2]
        a = _area(P, nrm)
        if a >= min_mm2:
            c = P.mean(0)
            out.append(Hole(P, _across(P, c), c, nrm / np.linalg.norm(nrm), a))
    out.sort(key=lambda h: -h.area_mm2)
    for k, h in enumerate(out):
        h.id = f"H{k + 1}"
    return out


def region(P, N, spacing: float = 1.5) -> Hole:
    """A drawn region: the surface points inside it, thinned out."""
    P, N = np.asarray(P, float), np.asarray(N, float)
    _, i = np.unique(np.floor(P / spacing).astype(int), axis=0, return_index=True)
    n = N.mean(0); L = np.linalg.norm(n)
    n = n / L if L > 0.2 else N[0]
    return Hole(P[i], P[i], P.mean(0), n, len(i) * spacing ** 2, True)


# ---------------------------------------------------------------- which way to look
def _dirs(deg):
    a = np.radians(deg)
    return np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], -1)


def _clear(scene, P, d) -> np.ndarray:
    """No surface between each point and the outside along d. The first 0.6 mm do not count: the rim itself."""
    import open3d as o3d
    R = np.concatenate([P + 0.6 * d, np.broadcast_to(d, P.shape)], 1).astype(np.float32)
    return ~np.isfinite(scene.cast_rays(o3d.core.Tensor(R))["t_hit"].numpy())


def _scene(mesh):
    import open3d as o3d
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(o3d.core.Tensor(np.asarray(mesh.vertices, np.float32)),
                     o3d.core.Tensor(np.asarray(mesh.faces, np.uint32)))
    return sc


def in_sight(mesh, P, eye, scene=None) -> np.ndarray:
    """Which surface points the eye sees (nothing in front of them)."""
    import open3d as o3d
    d = P - eye
    R = np.concatenate([np.broadcast_to(eye, P.shape), d], 1).astype(np.float32)
    t = (scene or _scene(mesh)).cast_rays(o3d.core.Tensor(R))["t_hit"].numpy()
    return t > 1 - 0.5 / np.linalg.norm(d, axis=1)


def visibility(mesh, P, normal, angles, band=mg.BAND_DEG) -> np.ndarray:
    """(angles, points) 0..1: 0 hidden, else how squarely the surface there is likely met."""
    sc = _scene(mesh)
    S = np.zeros((len(angles), len(P)))
    normal = np.broadcast_to(normal, P.shape)
    az_n = np.degrees(np.arctan2(normal[:, 1], normal[:, 0]))
    for k, a in enumerate(angles):
        d = _dirs(float(a))
        see = _clear(sc, P, d) & _clear(sc, P, _dirs(float(a) + RECEIVER_DEG))
        c = (normal * d).sum(1)
        inc = mg._wrap(a - az_n)
        mirror = (inc > band[0] - 3) & (inc < band[1] + 3) & (np.abs(normal[:, 2]) < 0.3)
        # inside a hole the real surface may face another way than its rim: even a slanting look counts
        S[k] = see * np.where(c > 0, 0.25 + 0.75 * c, 0.15) * np.where(mirror, 0.3, 1.0)
    return S


def _looks(mesh, chosen, clouds):
    """(angles, seeing[angle, point], the points across the holes, whose each is, mm2 each).

    An angle within 8 deg of a plane face already taken over the same heights counts for
    nothing: that look has had its chance.
    """
    A = np.arange(0, 360, 5.0)
    P = np.concatenate([h.inside for h in chosen])
    N = np.concatenate([np.repeat(h.normal[None], len(h.inside), 0) for h in chosen])
    who = np.concatenate([np.full(len(h.inside), k) for k, h in enumerate(chosen)])
    W = np.concatenate([np.full(len(h.inside), h.area_mm2 / len(h.inside)) for h in chosen])
    S = visibility(mesh, P, N, A)
    for c in clouds:
        for f in c.faces or []:
            S[np.ix_(np.abs(mg._wrap(A - f.angle)) <= 8, _covers(f, P))] = 0
    return A, S, P, who, W


def _covers(f, P) -> np.ndarray:
    """Which points lie within the rows and the width a plane face scanned."""
    rows = np.where(np.isfinite(f.D).any(1))[0]
    if not len(rows):
        return np.zeros(len(P), bool)
    t = math.radians(f.angle); u = -P[:, 0] * math.sin(t) + P[:, 1] * math.cos(t)
    return (P[:, 2] >= rows[0] * f.dz) & (P[:, 2] <= rows[-1] * f.dz) & (np.abs(u) <= np.abs(f.u).max())


def _faces_for(angle, P, z_pitch, x_pitch) -> list[dict]:
    """Plane scans at one angle over the heights of P; empty height between is left out (a face costs about 7 rows)."""
    if not len(P):
        return []
    t = math.radians(angle); P = P[np.argsort(P[:, 2])]; out = []
    for Q in np.split(P, np.where(np.diff(P[:, 2]) > max(8.0, 10 * z_pitch))[0] + 1):
        half = float(np.abs(-Q[:, 0] * math.sin(t) + Q[:, 1] * math.cos(t)).max()) + 4.0
        out.append({"mode": "plane", "angle_deg": float(angle), "width_mm": round(2 * half, 1),
                    "z_min_mm": round(max(0.0, float(Q[:, 2].min()) - 2), 1),
                    "z_max_mm": round(float(Q[:, 2].max()) + 2, 1), "x_pitch_mm": x_pitch, "z_pitch_mm": z_pitch})
    return out


@dataclass
class Group:
    """Holes that one table angle shows: one decision."""
    id: str                   # G1, G2...; "" for those no scan would help
    kind: str                 # "scan", "hidden" (no angle sees them) or "open" (nothing missing there)
    holes: list               # the Holes
    angle: float = 0.0
    seen: float = 0.0         # 0..1, the part of them likely seen from there
    looks: list = None        # per hole, the points that angle shows

    def scans(self, z_pitch=0.4, x_pitch=0.16, only=None) -> list[dict]:
        """only: indices of the holes wanted (default all)."""
        P = [q for k, q in enumerate(self.looks or []) if (only is None or k in only) and len(q)]
        return _faces_for(self.angle, np.concatenate(P), z_pitch, x_pitch) if P else []


def causes(mesh, found: list[Hole], clouds, trace, scene=None) -> list[str]:
    """Why each hole is there: one of CAUSES, from the measured points and the lines of sight."""
    if not found:
        return []
    scene = scene or _scene(mesh)
    P = np.concatenate([h.inside for h in found]); who = np.repeat(np.arange(len(found)), [len(h.inside) for h in found])
    N = np.concatenate([np.repeat(h.normal[None], len(h.inside), 0) for h in found])
    T, src, az = trace["P"], trace["src"], trace["az"]
    through = np.zeros(len(P), bool); clear = np.zeros(len(P), bool); square = np.zeros(len(P), bool)

    def look(d, had):
        """The beams that covered these points: were they free, and how squarely did they come?"""
        see = had & _clear(scene, P, d)
        clear[see] = True
        square[see & (np.abs((N * d).sum(1)) > 0.5)] = True
    for k, c in enumerate(clouds):
        S = T[src == k]; a = az[src == k]
        if not len(S):
            continue
        if c.faces:                            # each face: parallel beams
            near = np.argmin(np.abs(mg._wrap(a[:, None] - np.array([f.angle for f in c.faces]))), 1)
            for i, f in enumerate(c.faces):
                Q = S[near == i]
                if not len(Q):
                    continue
                d = _dirs(float(np.median(a[near == i]))); u = np.array([-d[1], d[0], 0])
                dist, at = cKDTree(np.column_stack([Q @ u, Q[:, 2]])).query(np.column_stack([P @ u, P[:, 2]]))
                through |= (dist < 0.6) & (((P - Q[at]) @ d) > 1.5)
                look(d, _covers(f, P))
        else:                                  # a turning table: beams towards the axis
            ap = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
            def key(b, z):
                b = np.radians(b); return np.column_stack([np.cos(b) * 30, np.sin(b) * 30, z])
            d = _dirs(ap)
            dist, at = cKDTree(key(a, S[:, 2])).query(key(ap, P[:, 2]))
            through |= (dist < 0.8) & (((P - S[at]) * d).sum(1) > 1.5)
            look(d, (P[:, 2] >= S[:, 2].min()) & (P[:, 2] <= S[:, 2].max()))
    dist, at = cKDTree(T).query(P)
    near = dist < 1.0; bad = near & trace["bad"][at]; kept = near & trace["kept"][at]
    n = np.bincount(who, minlength=len(found)).astype(float)
    share = {k: np.bincount(who, v, minlength=len(found)) / n for k, v in
             dict(through=through & ~near, near=near & ~kept, bad=bad & ~kept, clear=clear, square=square).items()}
    out = []
    for k in range(len(found)):
        s = {q: v[k] for q, v in share.items()}
        out.append("open" if s["through"] > 0.5 else
                   "mirror" if s["bad"] > 0.2 else "thrown" if s["near"] > 0.4 else
                   "shadow" if s["clear"] < 0.4 else "slant" if s["square"] < 0.4 else "silent")
    return out


CAUSES = {"open": "もともと開いている", "mirror": "跳ね返りで捨てた", "thrown": "測ったが信用できず捨てた",
          "shadow": "影になっていた", "slant": "斜めすぎた", "silent": "光は届くのに測れなかった"}


def group_drawn(mesh, h: Hole, clouds) -> Group | None:
    """A drawn region as a group of its own, from the angle that shows it best."""
    A, S, P, _, _ = _looks(mesh, [h], clouds)
    k = int(np.argmax(S.sum(1))); see = S[k] > 0.05
    if S[k].mean() < 0.08:
        return None
    return Group(h.id, "scan", [h], float(A[k]), float(see.mean()), [P[see]])


def group_holes(mesh, found: list[Hole], clouds, trace, most: int = 3, scene=None) -> list[Group]:
    """The holes as a few decisions: up to `most` table angles, best first, then what no scan would help.

    Each hole goes to the taken angle that shows it best, and gets its cause.
    """
    scene = scene or _scene(mesh)
    for h, why in zip(found, causes(mesh, found, clouds, trace, scene)):
        h.cause = why
    todo = [h for h in found if h.cause != "open"]
    groups, rest = [], todo
    if todo:
        A, S, P, who, W = _looks(mesh, todo, clouds)
        mean = np.stack([np.bincount(who, s, minlength=len(todo)) for s in S]) / np.bincount(who)
        size = np.array([h.area_mm2 for h in todo])
        taken, best = [], np.zeros(len(P))
        while len(taken) < most:
            gain = (np.maximum(S - best, 0) * W).sum(1); k = int(np.argmax(gain))
            if gain[k] < 0.03 * W.sum():
                break
            taken.append(k); best = np.maximum(best, S[k])
        if taken:
            to = np.argmax(mean[taken], 0); some = mean[taken].max(0) >= 0.08
            rest = [h for h, ok in zip(todo, some) if not ok]
            for i, k in enumerate(taken):
                mine = np.where((to == i) & some)[0]
                if len(mine):
                    see = [S[k][who == m] > 0.05 for m in mine]
                    seen = float(np.sum([v.mean() * size[m] for v, m in zip(see, mine)]) / size[mine].sum())
                    groups.append(Group("", "scan", [todo[m] for m in mine], float(A[k]), seen,
                                        [P[who == m][v] for v, m in zip(see, mine)]))
    groups.sort(key=lambda g: -g.seen * sum(h.area_mm2 for h in g.holes))
    for i, g in enumerate(groups):
        g.id = f"G{i + 1}"
    if rest:
        groups.append(Group("", "hidden", rest))
    if len(todo) < len(found):
        groups.append(Group("", "open", [h for h in found if h.cause == "open"]))
    return groups


# ---------------------------------------------------------------- why this one
@dataclass
class Patch:
    points: np.ndarray
    center: np.ndarray
    area_mm2: float
    normal: np.ndarray
    winner: int
    rows: list            # one dict per scan: name, share, verdict, why
    text: str
    id: str = ""          # F1, F2... by size


def _why(s: dict, best: bool) -> tuple[str, str]:
    """(what is done with this scan here, the reasons), from the same numbers that made the weights.

    Worded as the user asked: 「＊＊は＊＊します。＊＊だからです。」, one after another.
    """
    if s["n"] < 5 and s["share"] < 0.02:
        return "使いません", "ここには点がないからです。"
    if s["share"] < 0.02:
        if s["bad"] > 0.3:
            why = f"点の {s['bad'] * 100:.0f}% が、レーザーの跳ね返る角度（{mg.BAND_DEG[0]:+g}〜{mg.BAND_DEG[1]:+g}°）で荒れている"
        elif s["off"] > 0.2:
            why = f"重みの大きい測定と {s['off']:.2f} mm 食い違っている"
        elif s["inc"] > 50:
            why = f"平均 {s['inc']:.0f}° と、斜めすぎる"
        elif s["noisy"] > 0.25:
            why = f"まわりの {s['noisy'] * 100:.0f}% が欠けたり飛んだりしている"
        else:
            why = "点が少なくて、重みがほとんどつかない"
        return "使いません", why + "からです。"
    good, weak = [], []
    if s["inc"] <= 35:
        good.append(f"正面に近い（平均 {s['inc']:.0f}°）")
    else:
        weak.append(f"斜めから見ている（平均 {s['inc']:.0f}°）")
    if s["noisy"] <= 0.12:
        good.append(f"荒れが少ない（{s['noisy'] * 100:.0f}%）")
    else:
        weak.append(f"荒れがある（{s['noisy'] * 100:.0f}%）")
    if s["bad"] > 0.1:
        weak.append(f"点の {s['bad'] * 100:.0f}% が跳ね返りで使えない")
    if s["kept"] < 0.6:
        weak.append(f"点の {(1 - s['kept']) * 100:.0f}% を捨てた")
    if best:
        return "主に使います", "".join(x + "からです。" for x in good or ["ほかの測定がもっと悪いか、ない"])
    # what holds it back; a scan with nothing against it simply has fewer or less square points here
    return "混ぜます" if s["share"] >= 0.2 else "少しだけ混ぜます", "".join(x + "からです。" for x in weak or ["主に使う測定のほうが、点が多いか信用できる"])


def explain(Q: np.ndarray, M: np.ndarray, trace: dict, names: list[str], voxel_mm: float = 0.4,
            cell_mm: float = 4.0, patch_mm: float = 24.0) -> tuple[list[Patch], np.ndarray]:
    """(patches, patch number of every merged point). trace comes from merge_points(..., trace=True).

    The merge has no single winner per point: what is kept is averaged by weight. A patch is
    a stretch of surface, patch_mm at most, where the same scan carries the most weight; its
    rows say how much each scan put in, and why not more. Specks with hardly a point get number -1.
    """
    n = len(names)
    side = np.argmax(np.abs(M), 1) * 2 + (np.take_along_axis(M, np.argmax(np.abs(M), 1)[:, None], 1)[:, 0] > 0)
    key = np.column_stack([np.floor(Q / cell_mm).astype(np.int64), side])
    cells, cell = np.unique(key, axis=0, return_inverse=True); cell = cell.ravel(); nc = len(cells)

    # every measured point goes to the merged surface it was looking at
    P, src = trace["P"], trace["src"]
    L = _dirs(trace["az"])
    d, i = cKDTree(Q).query(P, k=6, distance_upper_bound=2.0)
    ok = np.isfinite(d); i = np.where(ok, i, 0)
    ok &= (M[i] * L[:, None, :]).sum(-1) > 0.05
    has = ok.any(1); j = i[np.arange(len(P)), np.argmax(ok, 1)]
    off = np.abs(((P - Q[j]) * M[j]).sum(1))
    at = cell[j][has] * n + src[has]

    def total(x):
        return np.bincount(at, np.asarray(x, float)[has], minlength=nc * n).reshape(nc, n)
    T = {"n": total(np.ones(len(P))), "w": total(np.where(trace["kept"], trace["w"], 0)), "kept": total(trace["kept"]),
         "bad": total(trace["bad"]), "noisy": total(trace["noisy"]), "inc": total(np.abs(trace["inc"])), "off": total(off)}
    size = np.bincount(cell, minlength=nc)
    win = np.where(T["w"].sum(1) > 0, T["w"].argmax(1), -1)

    # smooth single cells away, then join neighbours with the same main scan
    C = cKDTree(cells[:, :3] + 0.0)
    pairs = C.query_pairs(1.8, output_type="ndarray")
    opposite = (cells[pairs[:, 0], 3] // 2 == cells[pairs[:, 1], 3] // 2) & (cells[pairs[:, 0], 3] != cells[pairs[:, 1], 3])
    pairs = pairs[~opposite]
    vote = np.zeros((nc, n)); sw = T["w"] / np.maximum(T["w"].sum(1, keepdims=True), 1e-12) * size[:, None]
    vote += 2 * sw
    np.add.at(vote, pairs[:, 0], sw[pairs[:, 1]]); np.add.at(vote, pairs[:, 1], sw[pairs[:, 0]])
    win = np.where(vote.sum(1) > 0, vote.argmax(1), win)
    block = cells[:, :3] // max(1, round(patch_mm / cell_mm))
    same = pairs[(win[pairs[:, 0]] == win[pairs[:, 1]]) & (block[pairs[:, 0]] == block[pairs[:, 1]]).all(1)]
    _, lab = connected_components(coo_matrix((np.ones(len(same)), (same[:, 0], same[:, 1])), shape=(nc, nc)), False)
    # specks join the biggest patch they touch
    area = np.bincount(lab, size)
    for a, b in pairs[lab[pairs[:, 0]] != lab[pairs[:, 1]]]:
        s, t = (a, b) if area[lab[a]] < area[lab[b]] else (b, a)
        if area[lab[s]] * voxel_mm ** 2 < 25:
            lab[s] = lab[t]
    _, lab = np.unique(lab, return_inverse=True); lab = lab.ravel()

    def fold(x):
        return np.stack([np.bincount(lab, x[:, k]) for k in range(n)], 1)
    T = {k: fold(v) for k, v in T.items()}
    of = lab[cell]; order = np.argsort(of, kind="stable"); cut = np.searchsorted(of[order], np.arange(lab.max() + 2))
    out = []
    for p in range(lab.max() + 1):
        q = order[cut[p]:cut[p + 1]]
        share = T["w"][p] / max(T["w"][p].sum(), 1e-12)
        w = int(share.argmax()); rows = []
        for k in range(n):
            m = max(T["n"][p, k], 1)
            s = {"id": f"S{k + 1}", "name": names[k], "n": int(T["n"][p, k]), "share": float(share[k]),
                 **{f: float(T[f][p, k] / m) for f in ("kept", "bad", "noisy", "inc", "off")}}
            s["verdict"], s["why"] = _why(s, k == w)
            rows.append(s)
        rows.sort(key=lambda s: (-s["share"], s["n"] == 0))
        c = Q[q].mean(0); at = q[np.argmin(((Q[q] - c) ** 2).sum(1))]; c = Q[at]
        cand = [s for s in rows if s["n"] >= 5]
        if not cand or len(q) * voxel_mm ** 2 < 3:
            out.append(None); continue
        head = f"候補は {len(cand)} 件あります。" + "".join(
            f"{x['id']}「{x['name']}」は{x['verdict']}。{x['why']}" for x in rows)
        out.append(Patch(Q[q], c, len(q) * voxel_mm ** 2, M[at], w, rows, head))
    rank = sorted((k for k, x in enumerate(out) if x is not None), key=lambda k: -out[k].area_mm2)
    back = np.full(len(out), -1); back[rank] = np.arange(len(rank))
    for n_, k in enumerate(rank):
        out[k].id = f"F{n_ + 1}"
    return [out[k] for k in rank], back[of]
