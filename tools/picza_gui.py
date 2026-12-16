#!/usr/bin/env python3
"""PICZA先生の画面：LPX-250 の回転スキャンを、Dr.PICZA3 のような画面で動かす。

並びは Dr.PICZA3 に似せる（上にメニューとツールバー、まんなかは大きな立体表示、
スキャンの範囲とピッチは別ウィンドウ）。見た目と操作は Seiton UI
（https://github.com/nameless911/seiton-ui）の決まりに従う。

  py -3.12 tools/picza_gui.py

Seiton UI は ~/seiton-ui に置く（別の場所なら環境変数 SEITON_UI で指定）。
立体表示に pyqtgraph と PyOpenGL を使う。
"""
from __future__ import annotations

import datetime
import inspect
import math
import time
import os
import pathlib
import re
import sys
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, os.environ.get("SEITON_UI", str(pathlib.Path.home() / "seiton-ui")))

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
import pyqtgraph.opengl as gl  # noqa: E402
from pyqtgraph.opengl import shaders  # noqa: E402
from OpenGL import GL  # noqa: E402
from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QColor, QFont, QFontMetrics, QIcon, QLinearGradient, QPainter, QPen, QVector3D, QVector4D  # noqa: E402
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QListWidget, QListWidgetItem, QDoubleSpinBox, QFileDialog,  # noqa: E402
                               QFormLayout, QFrame, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QToolBar, QToolButton, QVBoxLayout)

from seiton import build_menus, create_app  # noqa: E402
from seiton.theme import COLORS  # noqa: E402

from lpxlog import CaptureLog  # noqa: E402
from picza_sensei import HEADER_WORDS, LPX, rings_to_points, rotary_scan, write_ply  # noqa: E402
import picza_filters as pf  # noqa: E402
import picza_icons  # noqa: E402

PORT = "COM9"
SEC_PER_TURN = 4.05          # one table turn, whatever the angle pitch (measured 2026-12-15)
MAX_HEIGHT_MM = 406.4
DEG_PER_PX = 0.4             # mouse rotation speed of the 3D view

# (name, shortcut, elevation, azimuth): pyqtgraph puts the camera at azimuth 0 on +X, -90 on -Y
VIEWS = [
    ("正面", "Ctrl+1", 0, -90),
    ("背面", "Ctrl+2", 0, 90),
    ("左", "Ctrl+3", 0, 180),
    ("右", "Ctrl+4", 0, 0),
    ("天面", "Ctrl+5", 90, -90),
    ("底面", "Ctrl+6", -90, -90),
]

# よくあるパターン（名詞）：角度ピッチ deg、高さピッチ mm
PRESETS = [
    ("下見（2°・2mm）", 2.0, 2.0),
    ("ふつう（1°・1mm）", 1.0, 1.0),
    ("細かく（0.4°・0.4mm）", 0.4, 0.4),
    ("最高（0.2°・0.2mm）", 0.2, 0.2),
]

SCREEN_HINT = ("立体表示：左ドラッグで回す、ホイールで寄る・離れる、中ボタンのドラッグで動かす。"
               "スキャンはツールバーの「スキャン」から。")


def units(height_mm, ang_deg, z_mm):
    """mm / deg -> the scanner's 0.2 mm / 0.2 deg units."""
    return round(height_mm * 5), max(1, round(ang_deg * 5)), max(1, round(z_mm * 5))


def estimate(height, pa, pz):
    n_rings = -(-height // pz) + 1
    n_packets = -(-(HEADER_WORDS + n_rings * (1800 // pa + 1)) // 63)
    return n_rings, n_packets, n_rings * SEC_PER_TURN + 10


def fmt_time(sec):
    m = round(sec / 60)
    return f"約 {sec:.0f} 秒" if sec < 90 else (f"約 {m} 分" if m < 90 else f"約 {m // 60} 時間 {m % 60} 分")


def grid_mesh(G, dz, step):
    """Radius grid -> vertices and triangles (a quad wherever all four corners have data)."""
    nz, na = G.shape
    th = np.radians(np.arange(na) * step)
    R = np.nan_to_num(G)
    V = np.stack([R * np.cos(th), R * np.sin(th),
                  np.repeat((np.arange(nz) * dz)[:, None], na, 1)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(nz - 1), np.arange(na), indexing="ij")
    a = i * na + j
    b = i * na + (j + 1) % na
    c = (i + 1) * na + j
    d = (i + 1) * na + (j + 1) % na
    ok = ~np.isnan(G)
    good = (ok[:-1, :] & np.roll(ok[:-1, :], -1, 1) & ok[1:, :] & np.roll(ok[1:, :], -1, 1)).ravel()
    a, b, c, d = (x.ravel()[good] for x in (a, b, c, d))
    F = np.concatenate([np.stack([a, b, d], 1), np.stack([a, d, c], 1)])
    return V.astype(np.float32), F.astype(np.uint32)


# Dr.PICZA3-like lighting: a light at the camera, both sides lit, a little shine.
# (pyqtgraph's "shaded" lights from one fixed side and leaves the rest nearly black.)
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


class Bridge(QObject):
    message = Signal(str)
    progress = Signal(int, int)
    finished = Signal(object)      # dict or Exception


class View3D(gl.GLViewWidget):
    clicked = Signal(float, float)        # a click without a drag, in widget pixels

    """Dr.PICZA3 のような立体表示：明るい灰色のグラデーションの上に青い面、左下に XYZ の矢印。目盛りは出さない。"""

    def __init__(self):
        super().__init__()
        self.mesh = None
        self.center = QVector3D(0, 0, 0)
        self.extent = 100.0
        self.ortho = False
        self.preview = None            # {"items": [GLScatterPlotItem...], "balloons": [...], "notice": str}
        self.pulse_timer = QTimer(self)
        self.pulse_timer.setInterval(40)
        self.pulse_timer.timeout.connect(self._pulse)
        self.reset_view()

    # ---- "ここやで～": marks for what a filter would do (look borrowed from kokoyade-solidcraft)
    MARK_COLORS = {"remove": (255, 40, 200), "move": (255, 140, 0), "add": (30, 170, 90),
                   "keep": (30, 170, 90)}   # pink, orange, green (as in kokoyade)

    def set_preview(self, groups, notice):
        """groups: [(kind, Nx3 points, [(xyz, text), ...] balloons)]; kind is remove / move / add."""
        self.clear_preview()
        items, balloons = [], []
        no_depth = {GL.GL_DEPTH_TEST: False, GL.GL_BLEND: True,
                    "glBlendFunc": (GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)}
        for kind, pts, bl in groups:
            if len(pts):
                r, g, b = (v / 255 for v in self.MARK_COLORS[kind])
                it = gl.GLScatterPlotItem(pos=np.asarray(pts, np.float32), color=(r, g, b, 0.9),
                                          size=4, pxMode=True, glOptions=no_depth)
                it.kind = kind
                self.addItem(it)
                items.append(it)
            balloons += [(kind, xyz, text) for xyz, text in bl]
        self.preview = {"items": items, "balloons": balloons, "notice": notice}
        self.pulse_timer.start()
        self.update()

    def clear_preview(self):
        if self.preview:
            for it in self.preview["items"]:
                self.removeItem(it)
        self.preview = None
        self.pulse_timer.stop()
        self.update()

    def _pulse(self):
        a = 0.55 + 0.45 * math.sin(time.time() * 6)
        for it in self.preview["items"] if self.preview else []:
            r, g, b = (v / 255 for v in self.MARK_COLORS[it.kind])
            it.setData(color=(r, g, b, a))
        self.update()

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

    def mousePressEvent(self, ev):
        self._press = ev.position()
        super().mousePressEvent(ev)

    def mouseReleaseEvent(self, ev):
        p0 = getattr(self, "_press", None)
        if p0 is not None and ev.button() == Qt.MouseButton.LeftButton:
            d = ev.position() - p0
            if abs(d.x()) + abs(d.y()) < 5:
                self.clicked.emit(ev.position().x(), ev.position().y())
        super().mouseReleaseEvent(ev)

    def to_screen(self, xyz):
        vp = self.getViewport()
        m = self.projectionMatrix(vp, vp) * self.viewMatrix()
        v = m.map(QVector4D(float(xyz[0]), float(xyz[1]), float(xyz[2]), 1.0))
        if v.w() <= 0:
            return None
        return QPointF((v.x() / v.w() + 1) / 2 * self.width(), (1 - v.y() / v.w()) / 2 * self.height())

    def draw_preview(self):
        if not self.preview:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        pulse = 0.5 + 0.5 * math.sin(time.time() * 6)
        f = QFont("Yu Gothic UI", 11, QFont.Bold)
        fm = QFontMetrics(f)
        p.setFont(f)
        placed = []
        anchors = [(k, self.to_screen(xyz), t) for k, xyz, t in self.preview["balloons"]]
        anchors = [a for a in anchors if a[1] is not None]
        anchors.sort(key=lambda a: a[1].y())
        for kind, a, text in anchors:
            col = QColor(*self.MARK_COLORS[kind])
            lines = text.split("\n")
            w = max(fm.horizontalAdvance(t) for t in lines) + 24
            h = fm.height() * len(lines) + 14
            side = 1 if a.x() < self.width() * 0.6 else -1
            box = QRectF(a.x() + side * 60 - (0 if side > 0 else w), a.y() - 70 - h / 2, w, h)
            for b in placed:                    # no two balloons on top of each other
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
        p.end()

    def set_ortho(self, on):
        self.ortho = on
        self.update()

    def projectionMatrix(self, region, viewport):
        """Perspective as pyqtgraph draws it, or a parallel projection of the same size at the centre."""
        if not self.ortho:
            return super().projectionMatrix(region, viewport)
        x0, y0, w, h = viewport
        dist = self.opts["distance"]
        r = dist * np.tan(0.5 * np.radians(self.opts["fov"]))   # half-width seen at the centre
        t = r * h / w
        left = r * ((region[0] - x0) * (2.0 / w) - 1)
        right = r * ((region[0] + region[2] - x0) * (2.0 / w) - 1)
        bottom = t * ((region[1] - y0) * (2.0 / h) - 1)
        top = t * ((region[1] + region[3] - y0) * (2.0 / h) - 1)
        from PySide6.QtGui import QMatrix4x4
        tr = QMatrix4x4()
        tr.ortho(left, right, bottom, top, dist * 0.001 - dist * 10, dist * 10)
        return tr

    def look_from(self, elev, azim):
        """Turn to a view along an axis, keeping the distance (zoom)."""
        self.setCameraPosition(elevation=elev, azimuth=azim)

    def show_grid(self, G, dz, step, keep_view=False):
        if self.mesh is not None:
            self.removeItem(self.mesh)
            self.mesh = None
        V, F = grid_mesh(G, dz, step)          # the measured points as they are (true scale)
        if len(F):
            md = gl.MeshData(vertexes=V, faces=F)
            self.mesh = gl.GLMeshItem(meshdata=md, smooth=True, shader=HEADLIGHT,
                                      color=(0.30, 0.60, 0.95, 1.0), glOptions="opaque")
            self.addItem(self.mesh)
            lo, hi = V[F.ravel()].min(0), V[F.ravel()].max(0)
            self.center = QVector3D(0, 0, float(lo[2] + hi[2]) / 2)
            self.extent = float(max(hi - lo))
        if not keep_view:
            self.reset_view()

    def reset_view(self, elev=25, azim=-60):
        self.setCameraPosition(pos=self.center, distance=self.extent * 2.2, elevation=elev, azimuth=azim)

    # slower, turntable-like rotation (pyqtgraph turns 1 deg per pixel)
    def mouseMoveEvent(self, ev):
        if ev.buttons() == Qt.MouseButton.LeftButton and not ev.modifiers():
            pos = ev.position()
            diff = pos - getattr(self, "mousePos", pos)
            self.mousePos = pos
            self.orbit(-diff.x() * DEG_PER_PX, diff.y() * DEG_PER_PX)
        else:
            super().mouseMoveEvent(ev)

    def paint(self, *, region, viewport, useItemNames=False):
        self.setProjection(region, viewport)
        self.setModelview()
        GL.glClearColor(0.9, 0.9, 0.9, 1)
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT | GL.GL_COLOR_BUFFER_BIT)
        p = QPainter(self)
        g = QLinearGradient(0, 0, 0, self.height())
        g.setColorAt(0, QColor("#a9a9ab"))
        g.setColorAt(1, QColor("#f4f4f4"))
        p.fillRect(self.rect(), g)
        p.end()
        GL.glClear(GL.GL_DEPTH_BUFFER_BIT)
        self.drawItemTree(useItemNames=useItemNames)
        self.draw_triad()
        self.draw_preview()

    def draw_triad(self):
        m = self.viewMatrix()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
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
        p.end()


def extra_css(c):
    return f"""
    QPushButton, QToolBar QToolButton {{ background:{c['menu']}; color:{c['fg']}; border:1px solid {c['line']}; border-radius:2px; padding:3px 10px; }}
    QPushButton:hover, QToolBar QToolButton:hover {{ background:{c['bar']}; }}
    QToolBar QToolButton:checked {{ background:{c['acc']}; color:#ffffff; border-color:{c['acc']}; }}
    QPushButton[primary="true"], QToolBar QToolButton[primary="true"] {{ background:{c['acc']}; color:#ffffff; border-color:{c['acc']}; font-weight:600; }}
    QPushButton[primary="true"]:hover, QToolBar QToolButton[primary="true"]:hover {{ background:{c['acchover']}; }}
    QPushButton:disabled, QPushButton[primary="true"]:disabled,
    QToolBar QToolButton:disabled, QToolBar QToolButton[primary="true"]:disabled {{ background:{c['bar']}; color:#888888; border-color:{c['line']}; }}
    QToolBar QToolButton[iconbtn="true"] {{ background:#d4d0c8; border:1px solid #9a9a9a; padding:3px 6px; }}
    QToolBar QToolButton[iconbtn="true"]:hover {{ background:#e6e3dc; }}
    QToolBar QToolButton[iconbtn="true"]:pressed {{ background:#bfbab0; }}
    QPushButton#scanbtn, QPushButton#scanbtn:hover, QPushButton#scanbtn:disabled {{ background:transparent; border:none; padding:0; }}
    QPushButton#scanbtn:pressed {{ padding:2px 0 0 2px; }}
    QToolBar {{ background:{c['bar']}; border:none; border-bottom:1px solid {c['line']}; spacing:4px; padding:3px 6px; }}
    QToolBar::separator {{ background:{c['line']}; width:1px; margin:3px 6px; }}
    QFrame#haze {{ background:rgba(128,128,128,0.10); border:none; border-radius:6px; }}
    QLabel#head {{ font-weight:600; }}
    QPlainTextEdit {{ background:{c['menu']}; color:{c['fg']}; border:1px solid {c['line']}; border-radius:2px; }}
    QProgressBar {{ border:1px solid {c['line']}; border-radius:2px; background:{c['menu']}; text-align:center; color:{c['fg']}; }}
    QProgressBar::chunk {{ background:{c['acc']}; }}
    """


class ScanDialog(QDialog):
    """スキャンの設定（別ウィンドウ）：方式・ピッチ・範囲・見積もり・進み具合。"""

    def __init__(self, main):
        super().__init__(main)
        self.main, self.st = main, main.st
        self.setWindowTitle("スキャンの設定")
        self.setModal(False)
        self.resize(340, 560)
        lay = QVBoxLayout(self)

        lay.addWidget(self.heading("方式"))
        mode = QLabel("回転スキャン（台を回し、センサーが上へ進む）")
        mode.setWordWrap(True)
        lay.addWidget(self.haze(mode))

        lay.addWidget(self.heading("ピッチ"))
        self.preset = QComboBox()
        for name, *_ in PRESETS:
            self.preset.addItem(name)
        self.preset.addItem("自分で決めたもの")
        self.ang = self.spin(0.2, 18.0, 0.2, " °")
        self.zp = self.spin(0.2, 20.0, 0.2, " mm")
        form = QFormLayout()
        form.addRow("組み合わせ", self.preset)
        form.addRow("角度", self.ang)
        form.addRow("高さ", self.zp)
        lay.addLayout(form)

        lay.addWidget(self.heading("範囲"))
        self.height_mm = self.spin(1.0, MAX_HEIGHT_MM, 0.2, " mm")
        form2 = QFormLayout()
        form2.addRow("台から", self.height_mm)
        lay.addLayout(form2)
        note = QLabel("台の上（0 mm）から、この高さまで測ります。")
        note.setWordWrap(True)
        lay.addWidget(note)

        lay.addWidget(self.heading("見積もり"))
        self.lbl_est = QLabel("")
        lay.addWidget(self.haze(self.lbl_est))

        lay.addWidget(self.heading("進み具合"))
        self.bar = QProgressBar()
        lay.addWidget(self.bar)
        self.logbox = QPlainTextEdit()
        self.logbox.setReadOnly(True)
        self.logbox.setMinimumHeight(100)
        lay.addWidget(self.logbox, 1)

        row = QHBoxLayout()
        self.b_start = QPushButton("スキャンを始める")
        self.b_start.setProperty("primary", True)
        self.b_stop = QPushButton("中止")
        self.b_close = QPushButton("閉じる")
        for b in (self.b_start, self.b_stop):
            row.addWidget(b)
        row.addStretch(1)
        row.addWidget(self.b_close)
        lay.addLayout(row)
        self.hint = QLabel("")
        self.hint.setWordWrap(True)
        self.hint.setObjectName("head")
        lay.addWidget(self.hint)

        tips = {
            self.preset: "よく使うピッチの組み合わせ。下の数値を変えると「自分で決めたもの」になる",
            self.ang: "角度のピッチ：1 周を何度ごとに測るか（0.2° 単位）",
            self.zp: "高さのピッチ：何 mm ごとに 1 周測るか（0.2 mm 単位）",
            self.height_mm: "台の上から、どの高さまで測るか（最大 406.4 mm）",
            self.lbl_est: "周の数・点の数・かかる時間の見込み（台が 1 周するのに約 4 秒として計算）",
            self.bar: "受け取ったパケットの数",
            self.logbox: "スキャナーとのやりとりの記録（全部は captures フォルダに残る）",
            self.b_close: "この窓を閉じる（スキャン中でも、スキャンは続く）",
        }
        for w, t in tips.items():
            w.setToolTip("")
            w.installEventFilter(self)
            w.setProperty("hint", t)

        self.b_start.clicked.connect(main.do_scan)
        self.b_stop.clicked.connect(main.do_stop)
        self.b_close.clicked.connect(self.close)

        self.ang.setValue(float(self.st.value("angle", 1.0)))
        self.zp.setValue(float(self.st.value("zpitch", 1.0)))
        self.height_mm.setValue(float(self.st.value("height", 126.4)))
        self.sync_preset()
        self.preset.currentIndexChanged.connect(self.on_preset)
        for w in (self.ang, self.zp, self.height_mm):
            w.valueChanged.connect(self.on_values)
        self.on_values()

    # the dialog has no status bar: show the hint of the hovered item at the bottom
    def eventFilter(self, obj, ev):
        if ev.type() == ev.Type.Enter and obj.property("hint"):
            self.hint.setText(obj.property("hint"))
        elif ev.type() == ev.Type.Leave:
            self.hint.setText(self.idle_hint())
        return False

    def idle_hint(self):
        return self.main.scan_hint()

    def heading(self, text):
        lab = QLabel(text); lab.setObjectName("head")
        return lab

    def haze(self, w):
        f = QFrame(); f.setObjectName("haze")
        lay = QHBoxLayout(f); lay.setContentsMargins(10, 6, 10, 6); lay.addWidget(w)
        return f

    def spin(self, lo, hi, step, suffix):
        s = QDoubleSpinBox()
        s.setRange(lo, hi); s.setSingleStep(step); s.setDecimals(1); s.setSuffix(suffix)
        return s

    def on_preset(self, i):
        if i < len(PRESETS):
            _, a, z = PRESETS[i]
            for w, v in ((self.ang, a), (self.zp, z)):
                w.blockSignals(True); w.setValue(v); w.blockSignals(False)
            self.on_values()

    def sync_preset(self):
        a, z = self.ang.value(), self.zp.value()
        idx = next((i for i, (_, pa, pz) in enumerate(PRESETS)
                    if abs(pa - a) < 1e-6 and abs(pz - z) < 1e-6), len(PRESETS))
        self.preset.blockSignals(True); self.preset.setCurrentIndex(idx); self.preset.blockSignals(False)

    def settings_units(self):
        return units(self.height_mm.value(), self.ang.value(), self.zp.value())

    def on_values(self):
        self.sync_preset()
        h, pa, pz = self.settings_units()
        if 1800 % pa:
            self.lbl_est.setText(f"角度 {pa * 0.2:.1f}° では 1 周が割り切れません。\n360 を割り切れる角度にしてください。")
        else:
            n_rings, n_packets, sec = estimate(h, pa, pz)
            self.lbl_est.setText(f"{n_rings} 周 × {1800 // pa} 点 = {n_rings * (1800 // pa):,} 点\n"
                                 f"{n_packets:,} パケット、{fmt_time(sec)}")
        self.st.setValue("angle", self.ang.value())
        self.st.setValue("zpitch", self.zp.value())
        self.st.setValue("height", self.height_mm.value())
        self.main.set_busy(self.main.busy)

    def set_busy(self, busy, can_scan):
        self.b_start.setEnabled(can_scan)
        self.b_stop.setEnabled(busy)
        for w in (self.ang, self.zp, self.height_mm, self.preset):
            w.setEnabled(not busy)
        self.hint.setText(self.idle_hint())


FILTER_NAMES = {
    "remove_spikes": "トゲを外す",
    "remove_specular": "鏡面反射のトゲを外す",
    "median": "中央値でならす",
    "gaussian": "ガウスでならす",
    "bilateral": "段差を残してならす",
    "fill_holes": "穴を埋める",
    "delete": "範囲を消す",
}
FILTER_DOCS = {
    "remove_spikes": "まわり（比べる幅）の中央値から、しきい値より外れた点を外します。トゲや縁のスジに。ならす前にかけます。",
    "remove_specular": "ツヤ面が、レーザーと受光部のちょうど中間を向く角度（疑う角度の範囲）でだけ、外れた点を外します。それ以外の所の細かい形は触りません。平らな面では「トゲを外す」と大差ありません。",
    "median": "それぞれの点を、まわりの中央値に置きかえます。",
    "gaussian": "まわりの点と平均して、なめらかにします。いちばん静かになりますが、角や筋も丸まります。",
    "bilateral": "平らな所だけならして、段差や意匠の筋は残します。段差とみなす差は「自動」なら、その場のざらつきの 2.5 倍です。先に「トゲを外す」をかけてください。",
    "fill_holes": "抜けている小さな穴を、まわりの点から埋めます。",
    "delete": "範囲の中の点をすべて消します。台、粘土、刃などを取るときに。",
}
PARAM_NAMES = {
    "threshold_mm": ("しきい値", " mm"), "size_mm": ("比べる幅", " mm"), "sigma_mm": ("ならす幅", " mm"),
    "range_mm": ("段差とみなす差", " mm"), "max_gap_mm": ("埋める穴の大きさ", " mm"),
    "band_min_deg": ("疑う角度（から）", " °"), "band_max_deg": ("疑う角度（まで）", " °"),
    "normal_mm": ("面の向きを見る幅", " mm"),
    "max_mm": ("上限", " mm"),
}
REGION_KEYS = [("z_min", "高さ（から）", " mm"), ("z_max", "高さ（まで）", " mm"),
               ("angle_from", "角度（から）", " °"), ("angle_to", "角度（まで）", " °"),
               ("r_min", "半径（から）", " mm"), ("r_max", "半径（まで）", " mm")]
MOVE_MARK_MM = 0.1          # smoothing: mark points that move at least this much


def _clusters(mask, cloud, label, kind, top=3):
    """Group marked cells into connected patches; balloons for the biggest few."""
    from scipy.ndimage import label as cc_label
    lab, n = cc_label(mask, structure=np.ones((3, 3)))
    if not n:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    out = []
    G = cloud.G
    th = np.radians(np.arange(G.shape[1]) * cloud.step)
    for k in np.argsort(sizes)[::-1][:top]:
        zi, ai = np.where(lab == k + 1)
        r = np.nanmedian(G[zi, ai])
        t = np.arctan2(np.sin(th[ai]).mean(), np.cos(th[ai]).mean())
        xyz = (r * np.cos(t), r * np.sin(t), zi.mean() * cloud.dz)
        verb = {"remove": "消えるで", "move": "動くで", "add": "埋めるで"}[kind]
        out.append((xyz, f"ここやで～　{verb}\n{label} {sizes[k]:,} 点"))
    return out


class FilterDialog(QDialog):
    """フィルター（別ウィンドウ）：選んで、「ここやで」で下見して、かける。"""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("フィルター")
        self.setModal(False)
        self.resize(400, 900)
        lay = QVBoxLayout(self)
        lay.addWidget(self.heading("フィルター"))
        self.kind = QComboBox()
        for key, name in FILTER_NAMES.items():
            self.kind.addItem(name, key)
        lay.addWidget(self.kind)
        self.doc = QLabel(""); self.doc.setWordWrap(True); self.doc.setObjectName("sub")
        lay.addWidget(self.doc)
        lay.addWidget(self.heading("設定"))
        self.params_form = QFormLayout()
        lay.addLayout(self.params_form)
        self.params = {}
        # ---- distribution of sharpness: drag the pink band to choose what goes
        self.dist_box = QFrame()
        dl = QVBoxLayout(self.dist_box); dl.setContentsMargins(0, 0, 0, 0)
        dl.addWidget(self.heading("とんがり具合の分布（ピンクの帯で消す範囲を選ぶ）"))
        self.plot = pg.PlotWidget(background=COLORS.get("menu", "#2b2d31"))
        self.plot.setMinimumHeight(230)
        self.plot.setLogMode(x=True, y=True)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.hideButtons()
        self.plot.setMenuEnabled(False)
        self.plot.setLabel("bottom", "mm")
        self.plot.setLabel("left", "点の数")
        self.hist = pg.PlotDataItem(stepMode="center", fillLevel=0, brush=(110, 140, 170, 160),
                                    pen=pg.mkPen((150, 180, 210), width=1))
        self.plot.addItem(self.hist)
        self.band = pg.LinearRegionItem(values=(np.log10(0.5), 0.0), brush=(255, 40, 200, 60),
                                        pen=pg.mkPen((255, 40, 200), width=2))
        self.band.setZValue(10)
        self.plot.addItem(self.band)
        dl.addWidget(self.plot)
        self.dist_note = QLabel(""); self.dist_note.setWordWrap(True)
        dl.addWidget(self.dist_note)
        self.band.sigRegionChanged.connect(self.band_moved)
        dl.addWidget(self.heading("トゲの固まり（チェック＝消す、外す＝残す。立体の上のクリックでも切り替え）"))
        self.blobs = QListWidget()
        self.blobs.setMinimumHeight(130)
        self.blobs.itemChanged.connect(self.blob_checked)
        self.blobs.currentRowChanged.connect(lambda *_: self.live_timer.start())
        dl.addWidget(self.blobs)
        lay.addWidget(self.dist_box)
        self.kept = None                 # cells the person chose to keep
        self.sel = None                  # cells inside the band
        self.lab = None                  # connected patches of self.sel
        self.blob_ids = []               # list row -> patch label
        self.main.view3d.clicked.connect(self.view_clicked)
        self.dev = None                  # cached sharpness of every point for the current settings
        self.xmax = 1.0
        self._syncing = False
        self.dev_timer = QTimer(self); self.dev_timer.setSingleShot(True); self.dev_timer.setInterval(300)
        self.dev_timer.timeout.connect(self.compute_distribution)
        self.live_timer = QTimer(self); self.live_timer.setSingleShot(True); self.live_timer.setInterval(120)
        self.live_timer.timeout.connect(self.live_preview)
        lay.addWidget(self.heading("範囲（空欄＝制限なし）"))
        rform = QFormLayout()
        self.region = {}
        for key, name, suffix in REGION_KEYS:
            sp = QDoubleSpinBox()
            sp.setRange(-1, 999); sp.setDecimals(1); sp.setSingleStep(1.0); sp.setSuffix(suffix)
            sp.setSpecialValueText("なし"); sp.setValue(-1)
            rform.addRow(name, sp)
            self.region[key] = sp
            sp.valueChanged.connect(lambda *_: self.dev_timer.start())
        lay.addLayout(rform)
        self.result = QLabel(""); self.result.setWordWrap(True)
        lay.addWidget(self.haze(self.result))
        lay.addStretch(1)
        row = QHBoxLayout()
        self.b_preview = QPushButton("ここやで（下見）")
        self.b_apply = QPushButton("かける"); self.b_apply.setProperty("primary", True)
        self.b_clear = QPushButton("下見を消す")
        self.b_close = QPushButton("閉じる")
        for b in (self.b_preview, self.b_apply, self.b_clear):
            row.addWidget(b)
        row.addStretch(1); row.addWidget(self.b_close)
        lay.addLayout(row)
        self.b_preview.clicked.connect(self.preview)
        self.b_apply.clicked.connect(self.apply)
        self.b_clear.clicked.connect(self.main.view3d.clear_preview)
        self.b_close.clicked.connect(self.close)
        self.kind.currentIndexChanged.connect(self.rebuild)
        self.rebuild()

    def heading(self, text):
        lab = QLabel(text); lab.setObjectName("head")
        return lab

    def haze(self, w):
        f = QFrame(); f.setObjectName("haze")
        lay = QHBoxLayout(f); lay.setContentsMargins(10, 6, 10, 6); lay.addWidget(w)
        return f

    def rebuild(self):
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        self.params = {}
        key = self.kind.currentData()
        fn, doc = pf.FILTERS[key]
        self.doc.setText(FILTER_DOCS.get(key, ""))
        for name, prm in inspect.signature(fn).parameters.items():
            if name in ("c", "m"):
                continue
            label, suffix = PARAM_NAMES.get(name, (name, ""))
            sp = QDoubleSpinBox()
            sp.setRange(0, 999); sp.setDecimals(2); sp.setSingleStep(0.05); sp.setSuffix(suffix)
            if prm.default is None:
                sp.setSpecialValueText("なし" if name == "max_mm" else "自動"); sp.setValue(0)
            else:
                sp.setValue(float(prm.default))
            self.params_form.addRow(label, sp)
            self.params[name] = (sp, prm.default)
            if key in pf.DEVIATION and name in pf.DEVIATION[key][1]:
                sp.valueChanged.connect(lambda *_: self.dev_timer.start())
            elif name in ("threshold_mm", "max_mm"):
                sp.valueChanged.connect(self.spins_moved)
        self.main.view3d.clear_preview()
        self.result.setText("「ここやで（下見）」で、変わる所を画面で示します。")
        self.dist_box.setVisible(key in pf.DEVIATION)
        self.dev = None
        self.kept = None
        if key in pf.DEVIATION:
            self.compute_distribution()

    # ---- the distribution and its band
    def compute_distribution(self):
        key = self.kind.currentData()
        c = self.main.cloud
        if key not in pf.DEVIATION or c is None:
            return
        fn, names = pf.DEVIATION[key]
        kw = {n: self.params[n][0].value() for n in names if n in self.params}
        dev = fn(c, **kw)
        reg = {k: sp.value() for k, sp in self.region.items() if sp.value() >= 0}
        dev = np.where(pf.region_mask(c, reg), dev, np.nan)
        self.dev = dev
        vals = dev[~np.isnan(dev)]
        if not len(vals):
            self.hist.setData([0, 1], [0]); self.dist_note.setText("この範囲には点がありません。")
            return
        # log axis: sharpness runs from the scanner noise (~0.05 mm) to spikes of tens of mm
        self.xmin = 0.02             # the radius comes in 0.025 mm counts: finer bins would only comb
        self.xmax = float(max(1.0, np.max(vals)) * 1.05)
        edges = np.logspace(np.log10(self.xmin), np.log10(self.xmax), 91)
        counts, _ = np.histogram(np.clip(vals, self.xmin, self.xmax), bins=edges)
        self.hist.setData(edges, counts + 1)          # +1 so empty bins sit on the log axis
        lo, hi = np.log10(self.xmin), np.log10(self.xmax)
        self.plot.setXRange(lo, hi, padding=0.02)
        self.band.setBounds((lo, hi))
        self.over = 0
        self.spins_moved()

    def span(self):
        a, b = (10 ** v for v in self.band.getRegion())
        return a, (None if b >= self.xmax * 0.995 else b)

    def band_moved(self):
        if self._syncing:
            return
        a, b = self.span()
        self._syncing = True
        if "threshold_mm" in self.params:
            self.params["threshold_mm"][0].setValue(round(a, 2))
        if "max_mm" in self.params:
            self.params["max_mm"][0].setValue(0 if b is None else round(b, 2))
        self._syncing = False
        self.live_timer.start()

    def spins_moved(self, *_):
        if self._syncing or "threshold_mm" not in self.params:
            return
        a = self.params["threshold_mm"][0].value()
        b = self.params["max_mm"][0].value() if "max_mm" in self.params else 0
        self._syncing = True
        a = min(max(a, self.xmin), self.xmax)
        b = self.xmax if b <= 0 else min(max(b, a), self.xmax)
        self.band.setRegion((np.log10(a), np.log10(b)))
        self._syncing = False
        self.live_timer.start()

    def live_preview(self):
        """Mark what the band would remove, straight from the cached sharpness;
        patches the person chose to keep are shown green and spared."""
        from scipy.ndimage import label as cc_label
        c = self.main.cloud
        if self.dev is None or c is None:
            return
        if self.kept is None or self.kept.shape != c.G.shape:
            self.kept = np.zeros(c.G.shape, bool)
        a, b = self.span()
        sel = pf._in_span(self.dev, a, b) & ~np.isnan(c.G)
        lab, n = cc_label(sel, structure=np.ones((3, 3)))
        self.sel, self.lab = sel, lab
        sizes = np.bincount(lab.ravel())[1:] if n else np.array([], int)
        order = np.argsort(sizes)[::-1]
        th = np.radians(np.arange(c.G.shape[1]) * c.step)
        cur = self.blobs.currentRow()
        focus = self.blob_ids[cur] if 0 <= cur < len(self.blob_ids) else None
        # list (biggest first)
        self.blobs.blockSignals(True)
        self.blobs.clear()
        self.blob_ids = []
        info = {}
        for k in order[:150]:
            lid = int(k) + 1
            zi, ai = np.where(lab == lid)
            kept = self.kept[zi, ai].mean() > 0.5
            r = np.nanmedian(c.G[zi, ai])
            t = np.arctan2(np.sin(th[ai]).mean(), np.cos(th[ai]).mean())
            xyz = (r * np.cos(t), r * np.sin(t), zi.mean() * c.dz)
            info[lid] = (zi, ai, kept, xyz, int(sizes[k]))
            it = QListWidgetItem(f"{sizes[k]:,} 点　最大 {np.nanmax(self.dev[zi, ai]):.2f} mm　"
                                 f"高さ {zi.mean() * c.dz:.1f} mm　角度 {np.degrees(t) % 360:.0f}°")
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked if kept else Qt.Checked)
            self.blobs.addItem(it)
            self.blob_ids.append(lid)
        if focus in self.blob_ids:
            self.blobs.setCurrentRow(self.blob_ids.index(focus))
        self.blobs.blockSignals(False)
        remove, keep = sel & ~self.kept, sel & self.kept
        name = FILTER_NAMES[self.kind.currentData()]
        groups = []
        rem_ids = [lid for lid in self.blob_ids if not info[lid][2]]
        keep_ids = [lid for lid in self.blob_ids if info[lid][2]]
        def balloons(ids, verb):
            out = []
            for lid in ids:
                zi, ai, kept, xyz, sz = info[lid]
                out.append((xyz, f"ここやで～　{verb}\n{name} {sz:,} 点"))
            return out
        show_rem = rem_ids[:3] + ([focus] if focus in rem_ids[3:] else [])
        show_keep = keep_ids[:2] + ([focus] if focus in keep_ids[2:] else [])
        if remove.any():
            groups.append(("remove", pf.Cloud(np.where(remove, c.G, np.nan), c.dz, c.step).xyz(),
                           balloons(show_rem, "消えるで")))
        if keep.any():
            groups.append(("keep", pf.Cloud(np.where(keep, c.G, np.nan), c.dz, c.step).xyz(),
                           balloons(show_keep, "残すで")))
        nr, nk = int(remove.sum()), int(keep.sum())
        upper = "上限なし" if b is None else f"{b:.2f} mm まで"
        notice = (f"{name}：{a:.2f} mm より外れた点（{upper}）　消える {nr:,} 点（{100 * nr / max(c.points, 1):.1f}%）"
                  + (f"　残す {nk:,} 点" if nk else ""))
        self.main.view3d.set_preview(groups, notice)
        self.dist_note.setText(f"選んだ範囲：{a:.2f}〜{'最大' if b is None else f'{b:.2f}'} mm　"
                               f"固まり {n:,} 個、消える {nr:,} 点" + (f"、残す {nk:,} 点" if nk else ""))
        self.result.setText(notice)

    def toggle_blob(self, lid, keep=None):
        cells = self.lab == lid
        if keep is None:
            keep = not self.kept[cells].any()
        self.kept[cells] = keep
        self.live_preview()

    def blob_checked(self, item):
        row = self.blobs.row(item)
        if 0 <= row < len(self.blob_ids):
            self.toggle_blob(self.blob_ids[row], keep=item.checkState() != Qt.Checked)

    def view_clicked(self, x, y):
        """Click a pink (or green) patch on the model to keep it (or delete it again)."""
        if not self.isVisible() or self.sel is None or not self.sel.any():
            return
        c = self.main.cloud
        zi, ai = np.where(self.sel)
        th = np.radians(ai * c.step)
        r = c.G[zi, ai]
        P = np.c_[r * np.cos(th), r * np.sin(th), zi * c.dz]
        S = self.main.view3d.project(P)
        d = np.hypot(S[:, 0] - x, S[:, 1] - y)
        if np.all(np.isnan(d)):
            return
        k = int(np.nanargmin(d))
        if d[k] > 14:
            return
        lid = int(self.lab[zi[k], ai[k]])
        if lid in self.blob_ids:
            self.blobs.blockSignals(True)
            self.blobs.setCurrentRow(self.blob_ids.index(lid))
            self.blobs.blockSignals(False)
        self.toggle_blob(lid)

    def step(self):
        st = {"filter": self.kind.currentData()}
        for name, (sp, default) in self.params.items():
            if default is None and sp.value() == 0:
                continue
            st[name] = sp.value()
        reg = {k: sp.value() for k, sp in self.region.items() if sp.value() >= 0}
        if reg:
            st["region"] = reg
        return st

    def run(self):
        c = self.main.cloud
        if c is None:
            self.result.setText("先に点群を開いてください。")
            return None
        out, rep = pf.apply(c, [self.step()])
        return c, out, rep[0]

    def preview(self):
        if self.kind.currentData() in pf.DEVIATION:
            if self.dev is None:
                self.compute_distribution()
            self.live_preview()
            return
        r = self.run()
        if not r:
            return
        before, after, rep = r
        name = FILTER_NAMES[self.kind.currentData()]
        nb, na_ = ~np.isnan(before.G), ~np.isnan(after.G)
        removed, added = nb & ~na_, ~nb & na_
        moved = nb & na_ & (np.abs(np.nan_to_num(after.G) - np.nan_to_num(before.G)) >= MOVE_MARK_MM)
        groups = []
        for kind, mask, src in (("remove", removed, before), ("move", moved, after), ("add", added, after)):
            if mask.any():
                keep = np.where(mask, src.G, np.nan)
                groups.append((kind, pf.Cloud(keep, src.dz, src.step).xyz(), _clusters(mask, src, name, kind)))
        total = before.points
        parts = []
        if removed.any(): parts.append(f"消える {removed.sum():,} 点（{100 * removed.sum() / total:.1f}%）")
        if moved.any(): parts.append(f"{MOVE_MARK_MM} mm 以上動く {moved.sum():,} 点")
        if added.any(): parts.append(f"埋まる {added.sum():,} 点")
        notice = f"{name}：" + ("、".join(parts) if parts else "変わる点はありません")
        self.main.view3d.set_preview(groups, notice)
        rb, ra = rep["roughness_mm_before"], rep["roughness_mm_after"]
        self.result.setText(notice + (f"\nざらつき {rb} → {ra} mm" if rb is not None else ""))

    def apply(self):
        if self.kind.currentData() in pf.DEVIATION and self.sel is not None and self.main.cloud is not None:
            c = self.main.cloud
            gone = self.sel & ~self.kept & ~np.isnan(c.G)
            G = c.G.copy(); G[gone] = np.nan
            kept = int((self.sel & self.kept).sum())
            self.main.push_cloud(pf.Cloud(G, c.dz, c.step, c.name),
                                 f"{FILTER_NAMES[self.kind.currentData()]}：{int(gone.sum()):,} 点を消しました"
                                 + (f"（{kept:,} 点は残しました）" if kept else ""))
            self.main.view3d.clear_preview()
            self.dev = None; self.sel = None; self.kept = None
            self.compute_distribution()
            self.result.setText("かけました。「編集 → 元に戻す」（Ctrl+Z）で戻せます。")
            return
        r = self.run()
        if not r:
            return
        before, after, rep = r
        self.main.push_cloud(after, f"{FILTER_NAMES[self.kind.currentData()]}をかけました"
                                    f"（{rep['points_before']:,} → {rep['points_after']:,} 点）")
        self.main.view3d.clear_preview()
        self.result.setText("かけました。「編集 → 元に戻す」（Ctrl+Z）で戻せます。")


class Main(QMainWindow):
    def __init__(self, app):
        super().__init__()
        self.app, self.st = app, app.seiton_settings
        self.busy = False
        self.stop_flag = threading.Event()
        self.bridge = Bridge()
        self.bridge.message.connect(self.log)
        self.bridge.progress.connect(self.on_progress)
        self.bridge.finished.connect(self.on_finished)
        self.setWindowTitle("PICZA先生 — LPX-250")
        self.resize(1100, 760)

        self.acts = build_menus(self, [
            ("ファイル", [
                ("開く…", "保存した点群（PLY）を開いて表示する"),
                ("名前を付けて保存…", "いま表示している点群（フィルターをかけた後）を PLY で保存する"),
                ("スキャンのフォルダを開く", "scans フォルダをエクスプローラーで開く"),
                None,
                ("終了", "PICZA先生を終了する"),
            ]),
            ("編集", [
                ("元に戻す", "最後にかけたフィルターを取り消す"),
                None,
                ("フィルター…", "トゲ取りやならしを選び、変わる所を「ここやで」で下見してからかける"),
            ]),
            ("表示", [
                ("視点を戻す", "斜め上から見る、はじめの視点に戻す"),
                ("視点", [(f"{n}から", f"{n}から見る") for n, *_ in VIEWS]),
                None,
                ("平行投影", "平行投影と遠近（パース）を切り替える。平行投影では、奥の物も同じ大きさに見える"),
            ]),
            ("スキャナー", [
                ("スキャンの設定…", "範囲とピッチを決めてスキャンする窓を開く"),
                ("状態を確認", "LPX-250 を探して 9600 bps の待機に戻し、機種と状態を見る"),
                ("中止", "スキャンを止める（ESC C を送って待機に戻す）"),
            ]),
            ("ヘルプ", [("使い方", "画面の読み方を下に出す")]),
        ], shortcuts={"スキャンの設定…": "F5", "状態を確認": "F6", "中止": "Esc",
                      "視点を戻す": "Home", "フィルター…": "F7", "平行投影": "T",
                      **{f"{n}から": k for n, k, *_ in VIEWS}}, handlers={
            "開く…": self.open_ply,
            "名前を付けて保存…": self.save_as,
            "元に戻す": self.undo,
            "フィルター…": self.open_filters,
            "スキャンのフォルダを開く": lambda: os.startfile(ROOT / "scans"),
            "視点を戻す": lambda: self.view3d.reset_view(),
            **{f"{n}から": (lambda *_, e=e, a=a: self.view3d.look_from(e, a)) for n, _, e, a in VIEWS},
            "平行投影": lambda *_: self.toggle_ortho(),
            "スキャンの設定…": self.open_dialog,
            "状態を確認": self.do_status,
            "中止": self.do_stop,
            "使い方": lambda: self.statusBar().showMessage(SCREEN_HINT, 15000),
        })

        # ---- toolbar (as in Dr.PICZA3; its own icons, read from the installed DrPICZA.exe) ----
        self.icons = picza_icons.load()
        tb = QToolBar("ツールバー")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
        if self.icons:
            tb.setIconSize(QSize(*self.icons["size"]))
        self.addToolBar(tb)
        self.b_open = self.tool(tb, "開く", "保存した点群（PLY）や Dr.PICZA3 の .pij を開いて表示する（Ctrl+O）",
                                self.open_ply, icon="open")
        self.tool(tb, "名前を付けて保存", "いま表示している点群を PLY で保存する（Ctrl+Shift+S）", self.save_as, icon="save")
        self.tool(tb, "元に戻す", "最後にかけたフィルターを取り消す（Ctrl+Z）", self.undo, icon="undo")
        tb.addSeparator()
        self.tool(tb, "フィルター", "トゲ取りやならしを選び、変わる所を「ここやで」で下見する（F7）", self.open_filters, icon="noise")
        tb.addSeparator()
        if self.icons:
            # the green SCAN image is the button; a QPushButton keeps its own icon size
            # (a QToolButton in a toolbar is resized to the toolbar's icon size)
            sw, sh = self.icons["scan_size"]
            self.b_scan = QPushButton()
            self.b_scan.setObjectName("scanbtn")
            self.b_scan.setAccessibleName("スキャン")
            self.b_scan.setIcon(self.icons["scan"])
            self.b_scan.setIconSize(QSize(sw, sh))
            self.b_scan.setFixedSize(sw + 6, sh + 4)
            self.b_scan.setFlat(True)
            self.b_scan.setStatusTip("範囲とピッチを決めてスキャンする窓を開く（F5）")
            self.b_scan.clicked.connect(self.open_dialog)
            tb.addWidget(self.b_scan)
        else:
            self.b_scan = self.tool(tb, "スキャン", "範囲とピッチを決めてスキャンする窓を開く（F5）", self.open_dialog)
            self.b_scan.setProperty("primary", True)
        self.b_stop = self.tool(tb, "中止", "スキャンを止める（Esc）", self.do_stop)
        self.b_status = self.tool(tb, "状態", "LPX-250 を探して 9600 bps の待機に戻し、状態を見る（F6）", self.do_status)
        tb.addSeparator()
        self.tool(tb, "視点を戻す", "斜め上から見る、はじめの視点に戻す（Home）", lambda: self.view3d.reset_view(), icon="fit")
        for n, k, e, a in VIEWS:
            self.tool(tb, n, f"{n}から見る（{k}）", lambda _=False, e=e, a=a: self.view3d.look_from(e, a))
        tb.addSeparator()
        self.b_ortho = self.tool(tb, "平行投影", "平行投影と遠近（パース）を切り替える（T）", self.toggle_ortho)
        self.b_ortho.setCheckable(True)
        for act, key in (("開く…", "open"), ("名前を付けて保存…", "save"), ("元に戻す", "undo"),
                         ("フィルター…", "noise"), ("視点を戻す", "fit")):
            ic = self.icons.get("tool", {}).get(key)
            if ic is not None and act in self.acts:
                self.acts[act].setIcon(ic)
        if self.icons and "スキャンの設定…" in self.acts:
            self.acts["スキャンの設定…"].setIcon(self.icons["tool"].get("scan_dialog", QIcon()))

        # ---- the view ----
        self.cloud = None
        self.cloud_name = ""
        self.history = []
        self.view3d = View3D()
        self.view3d.setStatusTip(SCREEN_HINT)
        self.setCentralWidget(self.view3d)

        self.lbl_now = QLabel("")
        self.statusBar().addPermanentWidget(self.lbl_now)
        self.statusBar().messageChanged.connect(lambda m: m or self.statusBar().showMessage(SCREEN_HINT))
        self.statusBar().showMessage(SCREEN_HINT)

        self.dialog = ScanDialog(self)
        self.set_busy(False)

    def toggle_ortho(self, *_):
        on = not self.view3d.ortho
        self.view3d.set_ortho(on)
        self.b_ortho.setChecked(on)
        self.statusBar().showMessage("平行投影にしました" if on else "遠近（パース）にしました", 3000)

    def tool(self, tb, text, tip, fn, icon=None):
        b = QToolButton()
        b.setText(text)
        b.setAccessibleName(text)
        b.setStatusTip(tip)
        b.clicked.connect(fn)
        ic = self.icons.get("tool", {}).get(icon) if icon else None
        if ic is not None:
            b.setIcon(ic)
            b.setIconSize(QSize(*self.icons["size"]))
            b.setToolButtonStyle(Qt.ToolButtonIconOnly)
            b.setProperty("iconbtn", True)       # Dr.PICZA3's icons are drawn for a light grey toolbar
        tb.addWidget(b)
        return b

    def scan_hint(self):
        if self.busy:
            return "スキャン中です。止めるには「中止」。"
        h, pa, pz = self.dialog.settings_units() if hasattr(self, "dialog") else (1, 5, 5)
        if 1800 % pa:
            return "角度のピッチが 1 周を割り切れないので、まだ始められません。"
        return "台の上に測るものを置いたら「スキャンを始める」。実機が動きます。"

    # ---- state ----
    def set_busy(self, busy):
        self.busy = busy
        if not hasattr(self, "dialog"):
            return
        h, pa, pz = self.dialog.settings_units()
        can_scan = not busy and 1800 % pa == 0
        self.dialog.set_busy(busy, can_scan)
        self.b_stop.setEnabled(busy)
        self.b_stop.setStatusTip("スキャンを止める（Esc）" if busy else "スキャン中だけ押せます")
        self.b_status.setEnabled(not busy)
        self.b_status.setStatusTip("LPX-250 を探して 9600 bps の待機に戻し、状態を見る（F6）" if not busy else
                                   "スキャン中は押せません（スキャナーとは 1 つずつ話す）")
        self.acts["中止"].setEnabled(busy)
        self.acts["状態を確認"].setEnabled(not busy)

    def log(self, text):
        self.dialog.logbox.appendPlainText(text)
        self.statusBar().showMessage(text, 8000)

    # ---- actions ----
    def open_dialog(self):
        self.dialog.show(); self.dialog.raise_(); self.dialog.activateWindow()

    def _run(self, work):
        self.set_busy(True)

        def target():
            try:
                self.bridge.finished.emit(work())
            except Exception as e:  # noqa: BLE001
                self.bridge.finished.emit(e)
        threading.Thread(target=target, daemon=True).start()

    def _open(self, tag):
        stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        cap = ROOT / "captures" / f"{stamp}_gui_{tag}.jsonl"
        log = CaptureLog(cap)
        return stamp, cap, log, LPX(PORT, log)

    def do_status(self):
        if self.busy:
            return
        self.log("状態を確認しています…")

        def work():
            stamp, cap, log, lpx = self._open("status")
            try:
                link = lpx.recover()
                return {"kind": "status", "link": link, "ident": lpx.query(b"F;"), "status": lpx.status()}
            finally:
                lpx.close(); log.close()
        self._run(work)

    def do_scan(self):
        if self.busy:
            return
        h, pa, pz = self.dialog.settings_units()
        if 1800 % pa:
            return
        n_rings, n_packets, sec = estimate(h, pa, pz)
        if QMessageBox.question(
                self.dialog, "スキャン",
                f"台の上に測るものを置きましたか？\n\n高さ {h * 0.2:.1f} mm、角度 {pa * 0.2:.1f}°、"
                f"高さ {pz * 0.2:.1f} mm ごと\n{n_rings} 周、{fmt_time(sec)}。実機が動きます。",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes) != QMessageBox.Yes:
            return
        self.stop_flag.clear()
        self.dialog.bar.setRange(0, n_packets); self.dialog.bar.setValue(0)
        self.log(f"スキャンを始めます：{n_rings} 周、{n_packets} パケット")
        msg = self.bridge.message

        def progress(text):
            m = re.match(r"packet (\d+)/(\d+)\s+(\d+)s\s+\(~(\d+)s left\)", text)
            if m:
                i, n, el, left = map(int, m.groups())
                self.bridge.progress.emit(i, n)
                if i % 250 == 0 or i == n:
                    msg.emit(f"{i}/{n} パケット（残り {fmt_time(left)}）")
            else:
                msg.emit(text)

        def work():
            stamp, cap, log, lpx = self._open("scan")
            try:
                header, rings = rotary_scan(lpx, h, pa, pz, progress=progress,
                                            should_stop=self.stop_flag.is_set)
            finally:
                lpx.close(); log.close()
            pts = rings_to_points(rings, pa, pz)
            out = ROOT / "scans" / f"{stamp}_rotary.ply"
            out.parent.mkdir(exist_ok=True)
            write_ply(out, pts)
            return {"kind": "scan", "ply": out, "pts": pts, "rings": len(rings),
                    "stopped": self.stop_flag.is_set(), "log": cap}
        self._run(work)

    def do_stop(self):
        if self.busy:
            self.stop_flag.set()
            self.log("中止します（今のパケットを受け取ったら ESC C を送ります）…")

    def on_progress(self, i, n):
        self.dialog.bar.setRange(0, n); self.dialog.bar.setValue(i)
        self.lbl_now.setText(f"スキャン中 {i * 100 // n}%")

    def on_finished(self, r):
        self.set_busy(False)
        self.lbl_now.setText("")
        if isinstance(r, Exception):
            self.log(f"うまくいきませんでした：{r}")
            self.statusBar().showMessage("うまくいきませんでした。「状態」で LPX-250 を待機に戻せます", 15000)
            return
        if r["kind"] == "status":
            self.log(f"{r['ident']}　状態 {r['status']}（{'待機' if r['status'] == 0 else '待機ではない'}）")
        else:
            self.log(f"{'中止しました' if r['stopped'] else 'スキャンが終わりました'}："
                     f"{r['rings']} 周、{len(r['pts']):,} 点　保存：{r['ply'].name}")
            self.show_points(r["pts"], r["ply"].stem)

    def show_points(self, pts, name):
        if not len(pts):
            return
        self.history = []
        self.show_cloud(pf.to_grid(pts, name), name)

    def show_cloud(self, cloud, name, keep_view=False):
        self.cloud, self.cloud_name = cloud, name
        self.view3d.clear_preview()
        self.view3d.show_grid(cloud.G, cloud.dz, cloud.step, keep_view=keep_view)
        mark = "（編集あり）" if self.history else ""
        self.setWindowTitle(f"{name}{mark} — PICZA先生")

    def push_cloud(self, cloud, message):
        self.history.append(self.cloud)
        self.show_cloud(cloud, self.cloud_name, keep_view=True)
        self.statusBar().showMessage(message, 8000)

    def undo(self):
        if not self.history:
            self.statusBar().showMessage("元に戻せるものはありません", 4000)
            return
        prev = self.history.pop()
        self.show_cloud(prev, self.cloud_name, keep_view=True)
        self.statusBar().showMessage("ひとつ前に戻しました", 4000)

    def open_filters(self):
        if not hasattr(self, "filter_dialog"):
            self.filter_dialog = FilterDialog(self)
        self.filter_dialog.show(); self.filter_dialog.raise_(); self.filter_dialog.activateWindow()

    def save_as(self):
        if self.cloud is None:
            self.statusBar().showMessage("保存する点群がありません", 4000)
            return
        default = str(ROOT / "scans" / f"{self.cloud_name}{'_edited' if self.history else ''}.ply")
        path, _ = QFileDialog.getSaveFileName(self, "名前を付けて保存", default, "点群 (*.ply)")
        if path:
            pf.save(self.cloud, path)
            self.statusBar().showMessage(f"保存しました：{pathlib.Path(path).name}", 6000)

    def open_ply(self):
        path, _ = QFileDialog.getOpenFileName(self, "点群を開く", str(ROOT / "scans"), "点群 (*.ply *.pij)")
        if path:
            self.load(path)

    def load(self, path):
        try:
            pts = pf.read_points(path)
            self.show_points(pts, pathlib.Path(path).stem)
            self.statusBar().showMessage(f"開きました：{pathlib.Path(path).name}", 6000)
        except Exception as e:  # noqa: BLE001
            self.statusBar().showMessage(f"開けませんでした：{e}", 10000)

    def closeEvent(self, e):
        if self.busy:
            QMessageBox.information(self, "PICZA先生", "スキャン中は閉じられません。先に「中止」を押してください。")
            e.ignore()
        else:
            e.accept()


def main():
    app = create_app("picza-sensei", extra_css=extra_css)
    win = Main(app)
    app.seiton_apply()
    win.show()
    if len(sys.argv) > 1:
        win.load(sys.argv[1])
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
