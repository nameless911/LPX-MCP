#!/usr/bin/env python3
"""The 3D view of PICZA先生 (Dr.PICZA3's main view, redone with OpenGL shaders).

Display modes as in Dr.PICZA3: 点群 (points), ワイヤーフレーム (wireframe),
隠線消去 (hidden lines removed), レンダリング (shaded), plus エッジ (the
borders of the data). Selection by rectangle / ellipse / polygon (Shift adds,
right click clears), point picking for 座標値と距離, left-drag tools
回転 / 移動 / ズーム, parallel or perspective projection, and the
"ここやで～" marks that show what a filter would change.

A scene is a list of entries, one per visible object:
  {"V": (N, 3) vertices, "F": (M, 3) faces or None, "P": (K, 3) points,
   "sel": (S, 3) selected points or None}
"""
from __future__ import annotations

import math
import time

import numpy as np
import pyqtgraph.opengl as gl
from OpenGL import GL
from pyqtgraph.opengl import shaders
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetrics, QLinearGradient, QMatrix4x4, QPainter,
                           QPainterPath, QPen, QPolygonF, QVector3D, QVector4D)

DEG_PER_PX = 0.4             # mouse rotation speed

# Light at the camera, both sides lit, a little shine (pyqtgraph's "shaded"
# lights one fixed side and leaves the rest nearly black).
HEADLIGHT = shaders.ShaderProgram("headlight", [
    shaders.VertexShader("""
        uniform mat4 u_mvp;
        uniform mat3 u_normal;
        attribute vec4 a_position;
        attribute vec3 a_normal;
        attribute vec4 a_color;
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            v_normal = normalize(u_normal * a_normal);
            v_color = a_color;
            gl_Position = u_mvp * a_position;
        }
    """),
    shaders.FragmentShader("""
        #ifdef GL_ES
        precision mediump float;
        #endif
        varying vec4 v_color;
        varying vec3 v_normal;
        void main() {
            float p = abs(dot(normalize(v_normal), normalize(vec3(-0.3, 0.4, 1.0))));
            vec3 rgb = v_color.rgb * (0.30 + 0.75 * p) + vec3(0.25) * pow(p, 24.0);
            gl_FragColor = vec4(rgb, v_color.a);
        }
    """),
])

DEFAULT_COLORS = {          # Dr.PICZA3's オプション: wireframe / points, rendering, background top / bottom, edges
    "wire": "#202020", "render": "#4d99f2", "bg_top": "#a9a9ab", "bg_bottom": "#f4f4f4", "edge": "#e0218a",
    "select": "#ff2020",
}
NO_DEPTH = {GL.GL_DEPTH_TEST: False, GL.GL_BLEND: True,
            "glBlendFunc": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)}


def _rgba(hexcol, a=1.0):
    c = QColor(hexcol)
    return (c.redF(), c.greenF(), c.blueF(), a)


def boundary_segments(V, F):
    """Edges used by one face only (the borders of the data) as (2E, 3) points."""
    if F is None or not len(F):
        return np.zeros((0, 3), np.float32)
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    key = E[:, 0].astype(np.int64) * (len(V) + 1) + E[:, 1]
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    B = E[cnt[inv] == 1]
    return V[B].reshape(-1, 3).astype(np.float32)


class View3D(gl.GLViewWidget):
    clicked = Signal(float, float)               # a click without a drag (rotate tool)
    picked = Signal(float, float)                # a click with the 座標値と距離 tool
    hovered = Signal(float, float)               # mouse moves with the 座標値と距離 tool
    selected = Signal(str, object, bool)         # shape kind, screen geometry, additive
    selection_cleared = Signal()

    MARK_COLORS = {"remove": (255, 40, 200), "move": (255, 140, 0), "add": (30, 170, 90),
                   "keep": (30, 170, 90)}        # as in kokoyade-solidcraft

    def __init__(self):
        super().__init__()
        self.items = []
        self.center = QVector3D(0, 0, 0)
        self.extent = 100.0
        self.ortho = False
        self.mode = "render"                    # points / wire / hidden / render
        self.show_edges = False
        self.backfaces = True
        self.colors = dict(DEFAULT_COLORS)
        self.tool = "rotate"                    # rotate / pan / zoom / rect / ellipse / polygon / measure
        self.shape = None                       # selection being drawn: (kind, points)
        self.measure = []                       # up to two picked 3D points
        self.preview = None
        self._live = None                       # points of a scan in progress (set_live)
        self.pulse_timer = QTimer(self)
        self.pulse_timer.setInterval(40)
        self.pulse_timer.timeout.connect(self._pulse)
        self.setMouseTracking(True)
        self.reset_view()

    # ------------------------------------------------------------ scene
    def set_scene(self, entries, keep_view=True):
        for it in self.items:
            self.removeItem(it)
        self.items = []
        lo, hi = None, None
        wire, render = _rgba(self.colors["wire"]), _rgba(self.colors["render"])
        for e in entries:
            V, F, P = e.get("V"), e.get("F"), e.get("P")
            if P is not None and len(P):
                plo, phi = P.min(0), P.max(0)
                lo = plo if lo is None else np.minimum(lo, plo)
                hi = phi if hi is None else np.maximum(hi, phi)
            if self.mode == "points" or F is None or not len(F):
                if P is not None and len(P):
                    self._add(gl.GLScatterPlotItem(pos=P.astype(np.float32), color=wire, size=2, pxMode=True,
                                                   glOptions="translucent"))   # "additive" (the default) washes dark points out
            else:
                md = gl.MeshData(vertexes=V.astype(np.float32), faces=F.astype(np.uint32))
                if self.mode == "render":
                    opts = "opaque" if self.backfaces else {GL.GL_DEPTH_TEST: True, GL.GL_BLEND: False,
                                                            GL.GL_CULL_FACE: True, "glCullFace": (GL.GL_BACK,)}
                    self._add(gl.GLMeshItem(meshdata=md, smooth=True, shader=HEADLIGHT, color=render,
                                            glOptions=opts))
                elif self.mode == "wire":
                    self._add(gl.GLMeshItem(meshdata=md, drawFaces=False, drawEdges=True,
                                            edgeColor=wire, glOptions="translucent"))
                else:                           # hidden lines: faces in the background colour hide the back
                    c = QColor(self.colors["bg_bottom"])
                    cen = (V[F.ravel()].min(0) + V[F.ravel()].max(0)) / 2
                    Vin = cen + (V - cen) * 0.997          # pulled in a hair so the lines win the depth test
                    md2 = gl.MeshData(vertexes=Vin.astype(np.float32), faces=F.astype(np.uint32))
                    self._add(gl.GLMeshItem(meshdata=md2, color=(c.redF(), c.greenF(), c.blueF(), 1.0),
                                            shader=None, smooth=False, glOptions="opaque"))
                    self._add(gl.GLMeshItem(meshdata=md, drawFaces=False, drawEdges=True,
                                            edgeColor=wire, glOptions="opaque"))
                if self.show_edges:
                    seg = boundary_segments(V, F)
                    if len(seg):
                        self._add(gl.GLLinePlotItem(pos=seg, mode="lines", color=_rgba(self.colors["edge"]),
                                                    width=2, antialias=True))
            sel = e.get("sel")
            if sel is not None and len(sel):
                self._add(gl.GLScatterPlotItem(pos=sel.astype(np.float32), color=_rgba(self.colors["select"], 0.9),
                                               size=4, pxMode=True, glOptions=NO_DEPTH))
        if lo is not None and not keep_view:
            self.center = QVector3D(0, 0, float(lo[2] + hi[2]) / 2)
            self.extent = float(max(hi - lo))
            self.reset_view()
        self.update()

    def _add(self, it):
        self.addItem(it)
        self.items.append(it)

    # ------------------------------------------------------------ scan in progress
    def set_live(self, P, newest=None, frame=None):
        """Points received so far in a running scan (P), the ring that just arrived
        in the accent colour (newest), outside the scene so set_scene leaves them.
        frame=(height_mm,) centres the view on the scan range the first time."""
        if self._live is None:
            g = tuple(v / 255 for v in self.MARK_COLORS["add"]) + (1.0,)   # the green of SCAN
            self._live = (gl.GLScatterPlotItem(pos=np.zeros((0, 3), np.float32), color=_rgba(self.colors["wire"]),
                                               size=2, pxMode=True, glOptions="translucent"),
                          gl.GLScatterPlotItem(pos=np.zeros((0, 3), np.float32), color=g,
                                               size=4, pxMode=True, glOptions=NO_DEPTH))
            for it in self._live:
                self.addItem(it)
            if frame:
                self.center = QVector3D(0, 0, frame[0] / 2)
                self.extent = max(frame[0], 150.0)
                self.reset_view()
        old, new = self._live
        old.setData(pos=np.asarray(P, np.float32).reshape(-1, 3))
        new.setData(pos=np.asarray(newest if newest is not None else [], np.float32).reshape(-1, 3))
        self.update()

    def clear_live(self):
        if self._live:
            for it in self._live:
                if it in self.items:           # set_scene empties the scene, these included
                    self.removeItem(it)
        self._live = None
        self.update()

    # ------------------------------------------------------------ "ここやで～" marks
    def set_preview(self, groups, notice, tags=(), in_sight=None):
        """groups: [(kind, Nx3 points, [(xyz, text), ...] balloons)]; kind remove / move / add / keep,
        or an (r, g, b) of its own.
        tags: [(xyz, normal or None, "F12", strong)], short names written on the thing itself, most
        important first: one that would cover another is left out until there is room (zoom in).
        in_sight(points, eye) -> mask hides those behind something."""
        self.clear_preview()
        items, balloons = [], []
        for kind, pts, bl in groups:
            if len(pts):
                r, g, b = (v / 255 for v in self._mark(kind))
                it = gl.GLScatterPlotItem(pos=np.asarray(pts, np.float32), color=(r, g, b, 0.9),
                                          size=4, pxMode=True, glOptions=NO_DEPTH)
                it.kind = kind
                self.addItem(it)
                items.append(it)
            balloons += [(kind, xyz, text) for xyz, text in bl]
        self.preview = {"items": items, "balloons": balloons, "notice": notice,
                        "tags": list(tags), "in_sight": in_sight, "seen": None}
        self.pulse_timer.start()
        self.update()

    def _mark(self, kind):
        return kind if isinstance(kind, tuple) else self.MARK_COLORS[kind]

    def clear_preview(self):
        if self.preview:
            for it in self.preview["items"]:
                if it in self.items:           # set_scene empties the scene, these included
                    self.removeItem(it)
        self.preview = None
        self.pulse_timer.stop()
        self.update()

    def _pulse(self):
        a = 0.55 + 0.45 * math.sin(time.time() * 6)
        for it in self.preview["items"] if self.preview else []:
            if isinstance(it.kind, tuple):     # a colour of its own is a map, not a mark: it stays still
                continue
            r, g, b = (v / 255 for v in self.MARK_COLORS[it.kind])
            it.setData(color=(r, g, b, a))
        self.update()

    # ------------------------------------------------------------ projection
    def project(self, P):
        """Nx3 points -> Nx2 widget pixels (NaN behind the camera)."""
        vp = self.getViewport()
        m = self.projectionMatrix(vp, vp) * self.viewMatrix()
        M = np.array(m.data(), float).reshape(4, 4).T
        P = np.asarray(P, float).reshape(-1, 3)
        h = np.c_[P, np.ones(len(P))] @ M.T
        w = h[:, 3]
        with np.errstate(invalid="ignore", divide="ignore"):
            x = (h[:, 0] / w + 1) / 2 * self.width()
            y = (1 - h[:, 1] / w) / 2 * self.height()
        x[w <= 0] = np.nan
        return np.c_[x, y]

    def to_screen(self, xyz):
        s = self.project(np.asarray(xyz, float)[None])[0]
        return None if np.isnan(s[0]) else QPointF(s[0], s[1])

    def set_ortho(self, on):
        self.ortho = on
        self.update()

    def projectionMatrix(self, region, viewport):
        """Perspective as pyqtgraph draws it, or a parallel projection of the same size at the centre."""
        if not self.ortho:
            return super().projectionMatrix(region, viewport)
        x0, y0, w, h = viewport
        dist = self.opts["distance"]
        r = dist * np.tan(0.5 * np.radians(self.opts["fov"]))
        t = r * h / w
        left = r * ((region[0] - x0) * (2.0 / w) - 1)
        right = r * ((region[0] + region[2] - x0) * (2.0 / w) - 1)
        bottom = t * ((region[1] - y0) * (2.0 / h) - 1)
        top = t * ((region[1] + region[3] - y0) * (2.0 / h) - 1)
        tr = QMatrix4x4()
        tr.ortho(left, right, bottom, top, dist * 0.001 - dist * 10, dist * 10)
        return tr

    def look_from(self, elev, azim):
        self.setCameraPosition(elevation=elev, azimuth=azim)

    def reset_view(self, elev=25, azim=-60):
        self.setCameraPosition(pos=self.center, distance=self.extent * 2.2, elevation=elev, azimuth=azim)

    def fit(self):
        self.setCameraPosition(pos=self.center, distance=self.extent * 2.2)

    # ------------------------------------------------------------ mouse
    def set_tool(self, tool):
        self.tool = tool
        self.shape = None
        self.setCursor(Qt.CrossCursor if tool in ("rect", "ellipse", "polygon", "measure") else Qt.ArrowCursor)
        self.update()

    def mousePressEvent(self, ev):
        pos = ev.position()
        self._press = pos
        self.mousePos = pos
        if ev.button() == Qt.MouseButton.RightButton and self.tool in ("rect", "ellipse", "polygon"):
            self.shape = None
            self.selection_cleared.emit()
            self.update()
            return
        if ev.button() == Qt.MouseButton.LeftButton and self.tool in ("rect", "ellipse"):
            self.shape = (self.tool, [pos, pos])
            return
        if ev.button() == Qt.MouseButton.LeftButton and self.tool == "polygon":
            if self.shape is None:
                self.shape = ("polygon", [pos, pos])
            else:
                self.shape[1].insert(-1, pos)
            self.update()
            return
        super().mousePressEvent(ev)

    def mouseDoubleClickEvent(self, ev):
        if self.tool == "polygon" and self.shape and len(self.shape[1]) >= 4:
            pts = self.shape[1][:-1]
            self.selected.emit("polygon", [(p.x(), p.y()) for p in pts],
                               bool(ev.modifiers() & Qt.ShiftModifier))
            self.shape = None
            self.update()
            return
        super().mouseDoubleClickEvent(ev)

    def mouseMoveEvent(self, ev):
        pos = ev.position()
        if self.shape is not None:
            self.shape[1][-1] = pos
            self.update()
            return
        if self.tool == "measure" and not ev.buttons():
            self.hovered.emit(pos.x(), pos.y())
        if ev.buttons() == Qt.MouseButton.LeftButton and not ev.modifiers() and self.tool in ("rotate", "pan", "zoom", "measure"):
            diff = pos - getattr(self, "mousePos", pos)
            self.mousePos = pos
            if self.tool == "pan":
                self.pan(diff.x(), diff.y(), 0, relative="view-upright")
            elif self.tool == "zoom":
                self.opts["distance"] *= 1.01 ** diff.y()
                self.update()
            else:
                self.orbit(-diff.x() * DEG_PER_PX, diff.y() * DEG_PER_PX)
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        pos = ev.position()
        if self.shape is not None and self.shape[0] in ("rect", "ellipse") and ev.button() == Qt.MouseButton.LeftButton:
            a, b = self.shape[1]
            if abs(a.x() - b.x()) + abs(a.y() - b.y()) > 3:
                self.selected.emit(self.shape[0], (a.x(), a.y(), b.x(), b.y()),
                                   bool(ev.modifiers() & Qt.ShiftModifier))
            self.shape = None
            self.update()
            return
        p0 = getattr(self, "_press", None)
        if p0 is not None and ev.button() == Qt.MouseButton.LeftButton:
            d = pos - p0
            if abs(d.x()) + abs(d.y()) < 5:
                if self.tool == "measure":
                    self.picked.emit(pos.x(), pos.y())
                elif self.tool == "rotate":
                    self.clicked.emit(pos.x(), pos.y())
        super().mouseReleaseEvent(ev)

    # ------------------------------------------------------------ painting
    def paint(self, *, region, viewport, useItemNames=False):
        self.setProjection(region, viewport)
        self.setModelview()
        GL.glClearColor(0.9, 0.9, 0.9, 1)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT | GL.GL_COLOR_BUFFER_BIT)
        p = QPainter(self)
        g = QLinearGradient(0, 0, 0, self.height())
        g.setColorAt(0, QColor(self.colors["bg_top"]))
        g.setColorAt(1, QColor(self.colors["bg_bottom"]))
        p.fillRect(self.rect(), g)
        p.end()
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        self.drawItemTree(useItemNames=useItemNames)
        self.draw_overlay()

    def draw_overlay(self):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        self._draw_triad(p)
        self._draw_shape(p)
        self._draw_measure(p)
        self._draw_preview(p)
        p.end()

    def _draw_triad(self, p):
        m = self.viewMatrix()
        o = QPointF(40, self.height() - 40)
        f = QFont(self.font()); f.setPointSizeF(8); p.setFont(f)
        for vec, col, name in ((QVector3D(1, 0, 0), "#d03030", "X"),
                               (QVector3D(0, 1, 0), "#20a040", "Y"),
                               (QVector3D(0, 0, 1), "#3050d0", "Z")):
            v = m.mapVector(vec)
            tip = o + QPointF(v.x() * 26, -v.y() * 26)
            p.setPen(QPen(QColor(col), 2.0))
            p.drawLine(o, tip)
            p.drawText(o + QPointF(v.x() * 34 - 4, -v.y() * 34 + 4), name)

    def _draw_shape(self, p):
        if not self.shape:
            return
        kind, pts = self.shape
        pen = QPen(QColor(self.colors["select"]), 1.6, Qt.DashLine)
        p.setPen(pen)
        p.setBrush(QColor(255, 32, 32, 30))
        if kind in ("rect", "ellipse"):
            r = QRectF(pts[0], pts[1]).normalized()
            p.drawRect(r) if kind == "rect" else p.drawEllipse(r)
        else:
            p.drawPolygon(QPolygonF(pts))

    def _draw_measure(self, p):
        if not self.measure:
            return
        scr = [self.to_screen(q) for q in self.measure]
        col = QColor(self.colors["select"])
        if len(scr) == 2 and None not in scr:
            p.setPen(QPen(col, 2))
            p.drawLine(scr[0], scr[1])
        p.setPen(QPen(Qt.white, 1.5))
        p.setBrush(col)
        for i, s in enumerate(scr):
            if s is not None:
                p.drawEllipse(s, 5, 5)
                p.drawText(s + QPointF(8, -8), f"{i + 1}")

    def _draw_preview(self, p):
        if not self.preview:
            return
        pulse = 0.5 + 0.5 * math.sin(time.time() * 6)
        f = QFont("Yu Gothic UI", 11, QFont.Bold)
        fm = QFontMetrics(f)
        self._draw_tags(p)
        p.setFont(f)
        placed = []
        anchors = [(k, self.to_screen(xyz), t) for k, xyz, t in self.preview["balloons"]]
        anchors = [a for a in anchors if a[1] is not None]
        anchors.sort(key=lambda a: a[1].y())
        for kind, a, text in anchors:
            col = QColor(*self._mark(kind))
            lines = text.split("\n")
            w = max(fm.horizontalAdvance(t) for t in lines) + 24
            h = fm.height() * len(lines) + 14
            side = 1 if a.x() < self.width() * 0.6 else -1
            box = QRectF(a.x() + side * 60 - (0 if side > 0 else w), a.y() - 70 - h / 2, w, h)
            for b in placed:
                if box.adjusted(-6, -6, 6, 6).intersects(b):
                    box.moveTop(b.bottom() + 10)
            box.moveLeft(min(max(box.left(), 8), self.width() - w - 8))
            box.moveTop(min(max(box.top(), 8), self.height() - h - 8))
            placed.append(box)
            glow = QColor(col); glow.setAlphaF(0.45 + 0.45 * pulse)
            p.setPen(QPen(glow, 3 + 2 * pulse)); p.setBrush(Qt.NoBrush)
            p.drawEllipse(a, 9 + 3 * pulse, 9 + 3 * pulse)
            end = QPointF(box.left() if side > 0 else box.right(), box.center().y())
            p.setPen(QPen(col, 2)); p.drawLine(a, end)
            bg = QColor(col); bg.setAlphaF(0.94)
            p.setPen(Qt.NoPen); p.setBrush(bg)
            p.drawRoundedRect(box, 10, 10)
            p.setPen(Qt.white)
            p.drawText(box, Qt.AlignCenter, "\n".join(lines))
        if self.preview["notice"]:
            text = self.preview["notice"]
            box = QRectF(16, 16, fm.horizontalAdvance(text) + 24, fm.height() + 12)
            bg = QColor(40, 110, 220); bg.setAlphaF(0.92)
            p.setPen(Qt.NoPen); p.setBrush(bg); p.drawRoundedRect(box, 8, 8)
            p.setPen(Qt.white); p.drawText(box, Qt.AlignCenter, text)


    def _draw_tags(self, p):
        tags = self.preview["tags"]
        if not tags:
            return
        c = self.cameraPosition(); eye = np.array([c.x(), c.y(), c.z()])
        P = np.array([t[0] for t in tags], float)
        if self.preview["seen"] is None or not np.allclose(self.preview["seen"][0], eye):
            ok = np.array([n is None or float((eye - q) @ n) > 0 for q, n, *_ in tags])
            if self.preview["in_sight"] is not None:
                ok &= self.preview["in_sight"](P, eye)
            self.preview["seen"] = (eye, ok)
        S = self.project(P)
        f = QFont("Consolas", 9, QFont.Bold); fm = QFontMetrics(f)
        p.setFont(f)
        placed = []
        for k, (_, _, text, strong) in enumerate(tags):
            if not (strong or self.preview["seen"][1][k]) or np.isnan(S[k, 0]):
                continue
            w = fm.horizontalAdvance(text) + 8
            box = QRectF(S[k, 0] - w / 2, S[k, 1] - fm.height() / 2, w, fm.height())
            if any(box.intersects(b) for b in placed):
                continue
            placed.append(box)
            p.setPen(Qt.NoPen); p.setBrush(QColor(255, 255, 255, 240) if strong else QColor(20, 24, 30, 190))
            p.drawRoundedRect(box, 3, 3)
            p.setPen(QColor(20, 24, 30) if strong else Qt.white)
            p.drawText(box, Qt.AlignCenter, text)


def inside(shape: str, geom, S):
    """Which screen points S (N x 2) fall inside a selection shape."""
    x, y = S[:, 0], S[:, 1]
    ok = ~np.isnan(x)
    if shape == "rect":
        x0, y0, x1, y1 = geom
        return ok & (x >= min(x0, x1)) & (x <= max(x0, x1)) & (y >= min(y0, y1)) & (y <= max(y0, y1))
    if shape == "ellipse":
        x0, y0, x1, y1 = geom
        cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, abs(x1 - x0) / 2, abs(y1 - y0) / 2
        with np.errstate(invalid="ignore", divide="ignore"):
            return ok & (((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1)
    from matplotlib.path import Path
    res = np.zeros(len(S), bool)
    res[ok] = Path(np.asarray(geom)).contains_points(S[ok])
    return res
