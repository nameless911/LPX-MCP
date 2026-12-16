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
import os
import pathlib
import re
import sys
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, os.environ.get("SEITON_UI", str(pathlib.Path.home() / "seiton-ui")))

import numpy as np  # noqa: E402
import pyqtgraph.opengl as gl  # noqa: E402
from pyqtgraph.opengl import shaders  # noqa: E402
from OpenGL import GL  # noqa: E402
from PySide6.QtCore import QObject, QPointF, Qt, Signal  # noqa: E402
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QVector3D  # noqa: E402
from PySide6.QtWidgets import (QComboBox, QDialog, QDoubleSpinBox, QFileDialog,  # noqa: E402
                               QFormLayout, QFrame, QHBoxLayout, QLabel, QMainWindow,
                               QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QToolBar, QToolButton, QVBoxLayout)

from seiton import build_menus, create_app  # noqa: E402
from seiton.theme import COLORS  # noqa: E402

from lpxlog import CaptureLog  # noqa: E402
from picza_sensei import HEADER_WORDS, LPX, rings_to_points, rotary_scan, write_ply  # noqa: E402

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


def read_pij(path):
    """Scan data from a Dr.PICZA3 project (.pij), as points in mm.

    After the "TRV8" tag the data is a run of little-endian int32 tokens:
    'S' (0x53) starts a ring, 'V' (0x56) angle z r is a point, 'I' (0x49)
    angle z -32768 a point without a return. Angle in 0.2 deg, z in 0.2 mm,
    r in 1/1016 in, the same units as the scanner sends (2026-12-15).
    """
    b = pathlib.Path(path).read_bytes()
    st = b.index(b"TRV8") + 4
    for off in range(8):
        w = np.frombuffer(b[st + off:st + off + 4 * ((len(b) - st - off) // 4)], dtype="<i4")
        if len(w) > 1 and w[0] == 0x53 and w[1] in (0x56, 0x49):
            break
    else:
        raise ValueError("回転スキャンのデータが見つかりません")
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
    return np.array(pts, float)


def read_ply(path):
    with open(path) as f:
        n = 0
        for line in f:
            if line.startswith("element vertex"):
                n = int(line.split()[2])
            if line.strip() == "end_header":
                break
        return np.loadtxt(f, max_rows=n).reshape(-1, 3)


def to_grid(P):
    """Points of a rotary scan -> radius grid (height step x angle step, NaN = no return)."""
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
    G[zi, ai] = np.hypot(P[:, 0], P[:, 1])
    return G, dz, step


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
    """Dr.PICZA3 のような立体表示：明るい灰色のグラデーションの上に青い面、左下に XYZ の矢印。目盛りは出さない。"""

    def __init__(self):
        super().__init__()
        self.mesh = None
        self.center = QVector3D(0, 0, 0)
        self.extent = 100.0
        self.ortho = False
        self.reset_view()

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

    def show_grid(self, G, dz, step):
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
                ("スキャンのフォルダを開く", "scans フォルダをエクスプローラーで開く"),
                None,
                ("終了", "PICZA先生を終了する"),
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
                      "視点を戻す": "Home", "平行投影": "T",
                      **{f"{n}から": k for n, k, *_ in VIEWS}}, handlers={
            "開く…": self.open_ply,
            "スキャンのフォルダを開く": lambda: os.startfile(ROOT / "scans"),
            "視点を戻す": lambda: self.view3d.reset_view(),
            **{f"{n}から": (lambda *_, e=e, a=a: self.view3d.look_from(e, a)) for n, _, e, a in VIEWS},
            "平行投影": lambda *_: self.toggle_ortho(),
            "スキャンの設定…": self.open_dialog,
            "状態を確認": self.do_status,
            "中止": self.do_stop,
            "使い方": lambda: self.statusBar().showMessage(SCREEN_HINT, 15000),
        })

        # ---- toolbar (as in Dr.PICZA3) ----
        tb = QToolBar("ツールバー")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextOnly)
        self.addToolBar(tb)
        self.b_open = self.tool(tb, "開く", "保存した点群（PLY）を開いて表示する（Ctrl+O）", self.open_ply)
        tb.addSeparator()
        self.b_scan = self.tool(tb, "スキャン", "範囲とピッチを決めてスキャンする窓を開く（F5）", self.open_dialog)
        self.b_scan.setProperty("primary", True)
        self.b_stop = self.tool(tb, "中止", "スキャンを止める（Esc）", self.do_stop)
        self.b_status = self.tool(tb, "状態", "LPX-250 を探して 9600 bps の待機に戻し、状態を見る（F6）", self.do_status)
        tb.addSeparator()
        self.tool(tb, "視点を戻す", "斜め上から見る、はじめの視点に戻す（Home）", lambda: self.view3d.reset_view())
        for n, k, e, a in VIEWS:
            self.tool(tb, n, f"{n}から見る（{k}）", lambda _=False, e=e, a=a: self.view3d.look_from(e, a))
        tb.addSeparator()
        self.b_ortho = self.tool(tb, "平行投影", "平行投影と遠近（パース）を切り替える（T）", self.toggle_ortho)
        self.b_ortho.setCheckable(True)

        # ---- the view ----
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

    def tool(self, tb, text, tip, fn):
        b = QToolButton()
        b.setText(text)
        b.setStatusTip(tip)
        b.clicked.connect(fn)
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
        G, dz, step = to_grid(pts)
        self.view3d.show_grid(G, dz, step)
        self.setWindowTitle(f"{name} — PICZA先生")

    def open_ply(self):
        path, _ = QFileDialog.getOpenFileName(self, "点群を開く", str(ROOT / "scans"), "点群 (*.ply *.pij)")
        if path:
            self.load(path)

    def load(self, path):
        try:
            pts = read_pij(path) if str(path).lower().endswith(".pij") else read_ply(path)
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
