#!/usr/bin/env python3
"""The windows of PICZA先生 (Dr.PICZA3's dialogs, plus the filter window).

  ScanDialog       スキャン設定 (range, pitch, estimate, progress)
  FilterDialog     フィルター with the "ここやで" preview, the sharpness histogram
                   and per-patch keep / remove
  MeshDialog       ポリゴン化オプション (隙間, 細部の再現力, ソリッド化)
  AbnormalDialog   不正面を除去 (angle to the scan direction, edge length)
  BadFacesDialog   あかん面 (patches the scanner could not see, what to re-scan)
  HolesDialog      穴を撮り足す (pick holes or draw a region, see what can show it, scan it)
  WhyDialog        選んだ理由 (per patch of a solid: every scan's part in it, and why)
  OptionsDialog    オプション (colours, back faces)
  PortDialog       環境設定 (the scanner's serial port)
  CoordWindow      座標値と距離
  ScanListDock     スキャンリスト
  ask_format       ファイル形式 (binary / text) and the point separator
"""
from __future__ import annotations

import html
import inspect
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402
import pyqtgraph as pg  # noqa: E402
from PySide6.QtCore import QSettings, Qt, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QColor  # noqa: E402
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QColorDialog, QComboBox, QDialog,  # noqa: E402
                               QDialogButtonBox, QDockWidget, QDoubleSpinBox, QFormLayout, QFrame,
                               QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
                               QPlainTextEdit, QProgressBar, QPushButton, QRadioButton, QSlider,
                               QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget)

from seiton.theme import COLORS  # noqa: E402

import picza_filters as pf  # noqa: E402
import picza_holes as ph  # noqa: E402
import picza_merge as mg  # noqa: E402
import picza_mesh as pm  # noqa: E402
from picza_sensei import HEADER_WORDS, plane_units  # noqa: E402
from PySide6.QtWidgets import QSpinBox  # noqa: E402
from picza_view import DEFAULT_COLORS  # noqa: E402

SEC_PER_TURN = 4.05          # one table turn, whatever the angle pitch (measured 2026-12-15)
MAX_HEIGHT_MM = 406.4

# よくあるパターン（名詞）：角度ピッチ deg、高さピッチ mm
PRESETS = [
    ("下見（2°・2mm）", 2.0, 2.0),
    ("ふつう（1°・1mm）", 1.0, 1.0),
    ("細かく（0.4°・0.4mm）", 0.4, 0.4),
    ("最高（0.2°・0.2mm）", 0.2, 0.2),
]


def units(height_mm, ang_deg, z_mm):
    """mm / deg -> the scanner's 0.2 mm / 0.2 deg units."""
    return round(height_mm * 5), max(1, round(ang_deg * 5)), max(1, round(z_mm * 5))


def estimate(height, pa, pz):
    n_rings = -(-height // pz) + 1
    n_packets = -(-(HEADER_WORDS + n_rings * (1800 // pa + 1)) // 63)
    return n_rings, n_packets, n_rings * SEC_PER_TURN + 10


SEC_PER_PLANE_ROW = 1.45     # one row of a plane scan (Dr.PICZA3 and PICZA先生 2026-12-21: 16 rows in 26 s, 31 in 41 s)
SEC_PER_FACE = 5.0           # turning the table, BS and AC1 around each face
MAX_PLANE_WIDTH_MM = 230.0   # Dr.PICZA3's default (widest) plane width


def plane_estimate(height, half_width, pitch_x, pitch_z, faces):
    """(rows, points per row after thinning, packets per face, seconds) of a plane scan."""
    n_rows = -(-height // pitch_z) + 1
    per_row = 2 * half_width + 1
    n_packets = -(-(HEADER_WORDS + n_rows * (per_row + 1)) // 63)
    return n_rows, -(-per_row // pitch_x), n_packets, faces * (n_rows * SEC_PER_PLANE_ROW + SEC_PER_FACE)


def fmt_time(sec):
    m = round(sec / 60)
    return f"約 {sec:.0f} 秒" if sec < 90 else (f"約 {m} 分" if m < 90 else f"約 {m // 60} 時間 {m % 60} 分")


def heading(text):
    lab = QLabel(text); lab.setObjectName("head")
    return lab


def haze(w):
    f = QFrame(); f.setObjectName("haze")
    lay = QHBoxLayout(f); lay.setContentsMargins(10, 6, 10, 6); lay.addWidget(w)
    return f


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
    QCheckBox::indicator {{ width:14px; height:14px; border:1px solid {c['line']}; border-radius:2px; background:{c['menu']}; }}
    QCheckBox::indicator:checked {{ background:{c['acc']}; border-color:{c['acc']}; image:none; }}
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
        self.resize(380, 820)
        lay = QVBoxLayout(self)

        lay.addWidget(self.heading("方式"))
        self.r_rotary = QRadioButton("回転スキャン（台を回し、センサーが上へ進む）")
        self.r_plane = QRadioButton("平面スキャン（台を止めて面ごとに、センサーが上へ進む）")
        self.mode_group = QButtonGroup(self)
        mbox = QWidget(); mlay = QVBoxLayout(mbox); mlay.setContentsMargins(0, 0, 0, 0)
        for i, b in enumerate((self.r_rotary, self.r_plane)):
            self.mode_group.addButton(b, i); mlay.addWidget(b)
        lay.addWidget(self.haze(mbox))

        # plane scan only: width, lateral pitch, faces and the first face's angle
        self.plane_box = QWidget()
        pform = QFormLayout(self.plane_box); pform.setContentsMargins(0, 0, 0, 0)
        self.width_mm = self.spin(2.0, MAX_PLANE_WIDTH_MM, 1.0, " mm")
        self.xp = self.spin(0.2, 20.0, 0.2, " mm")
        self.faces = QSpinBox(); self.faces.setRange(1, 6)
        self.face_angle = self.spin(0.0, 359.8, 0.2, " °")
        pform.addRow("幅", self.width_mm)
        pform.addRow("横のピッチ", self.xp)
        pform.addRow("面の数", self.faces)
        pform.addRow("最初の面の角度", self.face_angle)
        lay.addWidget(self.plane_box)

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
        self.b_preview = QPushButton("プレビュー")
        prow = QHBoxLayout(); prow.addWidget(self.height_mm, 1); prow.addWidget(self.b_preview)
        form2 = QFormLayout()
        form2.addRow("台から", prow)
        lay.addLayout(form2)
        # side view of the preview (x across, z up) with the top of the scan range as a line to drag
        self.profile = pg.PlotWidget()
        self.profile.setMinimumHeight(220)
        self.profile.setBackground(COLORS["menu"])
        self.profile.setMenuEnabled(False)
        self.profile.setMouseEnabled(False, False)
        self.profile.hideButtons()
        self.profile.setAspectLocked(True)
        self.profile.showGrid(x=True, y=True, alpha=0.15)
        self.profile.setLabel("left", "高さ", units="mm")
        self.profile.setYRange(0, MAX_HEIGHT_MM)
        self.profile.setXRange(-60, 60)
        self.cloud_dots = pg.ScatterPlotItem(size=2, pen=None, brush=pg.mkBrush(COLORS["fg"]))
        self.profile.addItem(self.cloud_dots)
        self.range_fill = pg.LinearRegionItem(values=(0, 100), orientation="horizontal", movable=False,
                                              brush=pg.mkBrush(30, 170, 90, 40), pen=pg.mkPen(None))
        self.profile.addItem(self.range_fill)
        self.top_line = pg.InfiniteLine(angle=0, movable=True, pen=pg.mkPen((30, 170, 90), width=2),
                                        hoverPen=pg.mkPen((60, 210, 120), width=3), bounds=(1.0, MAX_HEIGHT_MM),
                                        label="{value:.1f} mm", labelOpts={"position": 0.8, "color": (30, 170, 90)})
        self.profile.addItem(self.top_line)
        lay.addWidget(self.profile, 2)
        self.note = QLabel("台の上（0 mm）から緑の線の高さまで測ります。「プレビュー」で形を見ると、高さを合わせてくれます。線はドラッグで動かせます。")
        self.note.setWordWrap(True)
        lay.addWidget(self.note)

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
            self.b_preview: "粗く速いスキャンで形と高さを見る（Dr.PICZA3 のプレビューと同じ。実機が動く。物の上を過ぎると自動で止まる）",
            self.profile: "プレビューで見えた形（横から見たところ）。緑の線をドラッグして、測る高さを決める",
            self.lbl_est: "周の数・点の数・かかる時間の見込み（台が 1 周するのに約 4 秒として計算）",
            self.bar: "受け取ったパケットの数",
            self.logbox: "スキャナーとのやりとりの記録（全部は captures フォルダに残る）",
            self.b_close: "この窓を閉じる（スキャン中でも、スキャンは続く）",
        }
        for w, t in tips.items():
            w.setToolTip("")
            w.installEventFilter(self)
            w.setProperty("hint", t)

        tips.update({
            self.r_rotary: "台を回しながら 1 周ずつ測る（球や円筒に近いもの向き）",
            self.r_plane: "台を止めて、正面から 1 面ずつ測る（Dr.PICZA3 の平面スキャン。形の制限が少ない）",
            self.width_mm: "平面スキャンで測る横の幅（台の中心から左右に半分ずつ。最大 230 mm）",
            self.xp: "平面スキャンの横のピッチ（スキャナーは 0.16 mm ごとに測り、このピッチに間引く）",
            self.faces: "何面から測るか。面と面のあいだは台を 360°÷面の数 ずつ回す",
            self.face_angle: "最初の面を測るときの台の角度",
        })
        for w in (self.r_rotary, self.r_plane, self.width_mm, self.xp, self.faces, self.face_angle):
            w.installEventFilter(self)
            w.setProperty("hint", tips[w])

        self.b_start.clicked.connect(main.do_scan)
        self.b_stop.clicked.connect(main.do_stop)
        self.b_close.clicked.connect(self.close)
        self.b_preview.clicked.connect(main.do_preview)
        self.top_line.sigPositionChanged.connect(self.on_line)
        self.height_mm.valueChanged.connect(self.show_range)

        self.ang.setValue(float(self.st.value("angle", 1.0)))
        self.zp.setValue(float(self.st.value("zpitch", 1.0)))
        self.height_mm.setValue(float(self.st.value("height", 126.4)))
        self.width_mm.setValue(float(self.st.value("plane/width", 100.0)))
        self.xp.setValue(float(self.st.value("plane/xpitch", 1.0)))
        self.faces.setValue(int(self.st.value("plane/faces", 4)))
        self.face_angle.setValue(float(self.st.value("plane/angle", 0.0)))
        (self.r_plane if self.st.value("mode", "rotary") == "plane" else self.r_rotary).setChecked(True)
        self.sync_preset()
        self.preset.currentIndexChanged.connect(self.on_preset)
        for w in (self.ang, self.zp, self.height_mm, self.width_mm, self.xp, self.faces, self.face_angle):
            w.valueChanged.connect(self.on_values)
        self.mode_group.idToggled.connect(lambda *_: self.on_values())
        self.on_values()
        self.show_range()

    # ------------------------------------------------------------ preview / range
    def on_line(self):
        """The green line was dragged: snap to the scanner's 0.2 mm and put it in the box."""
        v = round(self.top_line.value() / 0.2) * 0.2
        if abs(v - self.height_mm.value()) > 1e-6:
            self.height_mm.setValue(v)

    def show_range(self, *_):
        h = self.height_mm.value()
        self.top_line.setValue(h)              # on_line sees the same value and leaves the box alone
        self.range_fill.setRegion((0, h))

    def clear_preview(self):
        self.cloud_dots.setData(x=[], y=[])

    def add_preview_points(self, P):
        """Points of the preview as they arrive (x, y, z mm): shown from the front (x, z)."""
        if len(P):
            pts = self.cloud_dots.data
            xs = np.concatenate([pts["x"], P[:, 0]]) if len(pts) else P[:, 0]
            ys = np.concatenate([pts["y"], P[:, 2]]) if len(pts) else P[:, 2]
            self.cloud_dots.setData(x=xs, y=ys)
            r = max(60.0, float(np.abs(xs).max()) * 1.15)
            self.profile.setXRange(-r, r, padding=0)
            self.profile.setYRange(0, max(float(ys.max()) * 1.25, self.height_mm.value() * 1.05, 40.0), padding=0)

    def preview_done(self, top_mm, step_mm):
        """Set the height to just above the object the preview found."""
        if top_mm is None:
            self.note.setText("プレビューでは何も見えませんでした。台の上に物があるか、置き場所を確かめてください。")
            return
        h = min(MAX_HEIGHT_MM, round((top_mm + step_mm) / 0.2) * 0.2)
        self.height_mm.setValue(h)
        self.note.setText(f"物のてっぺんは {top_mm:.0f}〜{top_mm + step_mm:.0f} mm のあたり。高さを {h:.1f} mm にしました。"
                          "緑の線をドラッグして変えられます。")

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

    def is_plane(self):
        return self.r_plane.isChecked()

    def plane_settings(self):
        """(half width W, lateral pitch P, height, z pitch, table angles) in the scanner's units."""
        h, _, pz = self.settings_units()
        w, p = plane_units(self.width_mm.value(), self.xp.value())
        n = self.faces.value()
        a0 = round(self.face_angle.value() * 5)
        return w, p, h, pz, [(a0 + k * 1800 // n) % 1800 for k in range(n)]

    def on_values(self):
        self.sync_preset()
        h, pa, pz = self.settings_units()
        plane = self.is_plane()
        self.plane_box.setVisible(plane)
        for w in (self.ang, self.preset):
            w.setEnabled(not plane and not self.main.busy)
        if plane:
            w, p, h, pz, angles = self.plane_settings()
            n_rows, per_row, n_packets, sec = plane_estimate(h, w, p, pz, len(angles))
            self.lbl_est.setText(f"{len(angles)} 面 × {n_rows} 行 × {per_row} 点 = {len(angles) * n_rows * per_row:,} 点\n"
                                 f"1 面 {n_packets:,} パケット、{fmt_time(sec)}")
        elif 1800 % pa:
            self.lbl_est.setText(f"角度 {pa * 0.2:.1f}° では 1 周が割り切れません。\n360 を割り切れる角度にしてください。")
        else:
            n_rings, n_packets, sec = estimate(h, pa, pz)
            self.lbl_est.setText(f"{n_rings} 周 × {1800 // pa} 点 = {n_rings * (1800 // pa):,} 点\n"
                                 f"{n_packets:,} パケット、{fmt_time(sec)}")
        self.st.setValue("angle", self.ang.value())
        self.st.setValue("zpitch", self.zp.value())
        self.st.setValue("height", self.height_mm.value())
        self.st.setValue("plane/width", self.width_mm.value())
        self.st.setValue("plane/xpitch", self.xp.value())
        self.st.setValue("plane/faces", self.faces.value())
        self.st.setValue("plane/angle", self.face_angle.value())
        self.st.setValue("mode", "plane" if plane else "rotary")
        self.main.set_busy(self.main.busy)

    def set_busy(self, busy, can_scan):
        self.b_start.setEnabled(can_scan)
        self.b_stop.setEnabled(busy)
        self.b_preview.setEnabled(not self.main.busy)
        self.top_line.setMovable(not self.main.busy)
        for w in (self.zp, self.height_mm, self.r_rotary, self.r_plane, self.width_mm, self.xp,
                  self.faces, self.face_angle):
            w.setEnabled(not busy)
        for w in (self.ang, self.preset):
            w.setEnabled(not busy and not self.is_plane())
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




def _slider(lo_text, hi_text, value=50):
    """A Dr.PICZA3-style slider with words at both ends (0..100)."""
    w = QWidget()
    lay = QHBoxLayout(w); lay.setContentsMargins(0, 0, 0, 0)
    s = QSlider(Qt.Horizontal); s.setRange(0, 100); s.setValue(value)
    lay.addWidget(QLabel(lo_text)); lay.addWidget(s, 1); lay.addWidget(QLabel(hi_text))
    w.slider = s
    return w


class MeshDialog(QDialog):
    """ポリゴン化オプション."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("ポリゴン化オプション")
        st = QSettings("seiton-ui", "picza-sensei")
        lay = QVBoxLayout(self)
        lay.addWidget(heading("隙間"))
        self.gap = _slider("開ける", "塞ぐ", int(st.value("mesh/gap", 50)))
        lay.addWidget(self.gap)
        note = QLabel("点がまばらな所に面を張るかどうか。塞ぐほど、大きな穴まで周りの形に沿って埋めます。")
        note.setWordWrap(True); note.setObjectName("sub"); lay.addWidget(note)
        lay.addWidget(heading("細部の再現力"))
        self.detail = _slider("高い", "低い", 100 - int(st.value("mesh/detail", 70)))
        lay.addWidget(self.detail)
        note = QLabel("高いほど小さな凹凸まで残ります（面の数が増えます）。低いほど面を減らして軽くします。")
        note.setWordWrap(True); note.setObjectName("sub"); lay.addWidget(note)
        self.solid = QCheckBox("ソリッド化（穴を埋めて、閉じた立体にする。上と下にふたをします）")
        self.solid.setChecked(st.value("mesh/solid", "false") == "true")
        lay.addWidget(self.solid)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("作る"); bb.button(QDialogButtonBox.Cancel).setText("キャンセル")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def values(self):
        gap = self.gap.slider.value() / 100
        detail = 1 - self.detail.slider.value() / 100
        st = QSettings("seiton-ui", "picza-sensei")
        st.setValue("mesh/gap", int(gap * 100)); st.setValue("mesh/detail", int(detail * 100))
        st.setValue("mesh/solid", "true" if self.solid.isChecked() else "false")
        return gap, detail, self.solid.isChecked()


class AbnormalDialog(QDialog):
    """不正面を除去: shows what goes ("ここやで") while the sliders move."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("不正面を除去")
        lay = QVBoxLayout(self)
        self.use_angle = QCheckBox("スキャン方向と面の角度"); self.use_angle.setChecked(True)
        lay.addWidget(self.use_angle)
        self.angle = _slider("小さく", "大きく", 70); lay.addWidget(self.angle)
        self.angle_lab = QLabel(""); self.angle_lab.setObjectName("sub"); lay.addWidget(self.angle_lab)
        self.use_edge = QCheckBox("稜線の長さ"); self.use_edge.setChecked(True)
        lay.addWidget(self.use_edge)
        self.edge = _slider("短く", "長く", 40); lay.addWidget(self.edge)
        self.edge_lab = QLabel(""); self.edge_lab.setObjectName("sub"); lay.addWidget(self.edge_lab)
        note = QLabel("センサーから見て真横に近い面（壁の縁、張り出しの境目など）と、点の間を長く渡る面を取り除きます。"
                      "残る点の位置は変わりません。")
        note.setWordWrap(True); lay.addWidget(note)
        self.result = QLabel(""); self.result.setWordWrap(True); lay.addWidget(haze(self.result))
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("除去する"); bb.button(QDialogButtonBox.Cancel).setText("キャンセル")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(150)
        self.timer.timeout.connect(self.preview)
        for w in (self.angle.slider, self.edge.slider):
            w.valueChanged.connect(lambda *_: self.timer.start())
        for w in (self.use_angle, self.use_edge):
            w.toggled.connect(lambda *_: self.timer.start())
        self.finished.connect(lambda *_: self.main.view3d.clear_preview())
        self.preview()

    def values(self):
        ang = 45 + 44 * self.angle.slider.value() / 100            # 45 .. 89 deg
        edge = 0.3 * (40 ** (self.edge.slider.value() / 100))        # 0.3 .. 12 mm, log
        self.angle_lab.setText(f"{ang:.0f}° より真横に近い面を除去")
        self.edge_lab.setText(f"{edge:.2f} mm より長い稜線を持つ面を除去")
        return (ang if self.use_angle.isChecked() else 90.0), (edge if self.use_edge.isChecked() else None)

    def preview(self):
        ang, edge = self.values()
        groups, total = [], 0
        for i, o in self.main.doc.visible():
            if o.cloud is None:
                continue
            new, rep = pm.remove_abnormal_faces(o.cloud, ang, edge)
            gone = ~np.isnan(o.cloud.G) & np.isnan(new.G)
            total += int(gone.sum())
            if gone.any():
                P = pm.grid_xyz(pf.Cloud(np.where(gone, o.cloud.G, np.nan), o.cloud.dz, o.cloud.step)).reshape(-1, 3)
                P = P[~np.isnan(P).any(1)]
                groups.append(("remove", P, _clusters(gone, o.cloud, "不正面", "remove", top=2)))
        self.main.view3d.set_preview(groups, f"不正面を除去：消える点 {total:,} 点")
        self.result.setText(f"消える点 {total:,} 点（どの面にも残らない点）")


class BadFacesDialog(QDialog):
    """あかん面: where the current scan cannot be trusted, and the scans that would re-take it."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.result_plan = None
        self.src = None                        # the Obj the plan was made for
        self.setWindowTitle("あかん面を調べる")
        self.resize(520, 560)
        lay = QVBoxLayout(self)
        note = QLabel("つやのある面は、レーザーに対して決まった角度になると、光が受光部にまっすぐ跳ね返って、"
                      "点が欠けたり飛んだりします。その面を見つけて、別の撮り方で撮り直します。")
        note.setWordWrap(True); lay.addWidget(note)
        form = QFormLayout()
        self.lo, self.hi = QDoubleSpinBox(), QDoubleSpinBox()
        row = QHBoxLayout()
        for w, v in ((self.lo, mg.BAND_DEG[0]), (self.hi, mg.BAND_DEG[1])):
            w.setRange(-30, 30); w.setSingleStep(0.5); w.setDecimals(1); w.setSuffix("°"); w.setValue(v)
            w.valueChanged.connect(lambda *_: self.timer.start())
        row.addWidget(self.lo); row.addWidget(QLabel("〜")); row.addWidget(self.hi); row.addStretch(1)
        form.addRow("跳ね返る角度", row)
        self.evid = _slider("少しの荒れでも", "ひどい所だけ", 25)
        self.evid.slider.valueChanged.connect(lambda *_: self.timer.start())
        form.addRow("荒れ具合", self.evid)
        self.mode = QComboBox()
        for text, key in (("もう片方の撮り方で（おすすめ）", "other"), ("平面スキャンで", "plane"), ("回転スキャンで", "rotary")):
            self.mode.addItem(text, key)
        self.mode.currentIndexChanged.connect(lambda *_: self.refresh())
        form.addRow("撮り直し方", self.mode)
        lay.addLayout(form)
        lay.addWidget(heading("撮り直すスキャン（チェックした分だけ撮る）"))
        self.list = QListWidget(); lay.addWidget(self.list, 1)
        self.list.itemChanged.connect(lambda *_: self.update_total())
        self.result = QLabel(""); self.result.setWordWrap(True); lay.addWidget(haze(self.result))
        btns = QHBoxLayout()
        self.b_drop = QPushButton("この面の点を消す"); self.b_drop.clicked.connect(self.drop)
        self.b_go = QPushButton("撮り直して重ねる"); self.b_go.setProperty("primary", True); self.b_go.clicked.connect(self.go)
        close = QPushButton("閉じる"); close.clicked.connect(self.close)
        btns.addWidget(self.b_drop); btns.addStretch(1); btns.addWidget(close); btns.addWidget(self.b_go)
        lay.addLayout(btns)
        self.timer = QTimer(self); self.timer.setSingleShot(True); self.timer.setInterval(400)
        self.timer.timeout.connect(self.refresh)
        self.finished.connect(lambda *_: self.main.view3d.clear_preview())

    def band(self):
        return min(self.lo.value(), self.hi.value()), max(self.lo.value(), self.hi.value())

    def evidence(self):
        return 0.05 + 0.8 * self.evid.slider.value() / 100

    def refresh(self):
        """Work the plan out again and show it in the 3D view."""
        self.src = o = self.main.doc.cur
        self.list.blockSignals(True); self.list.clear()
        if o is None or o.cloud is None:
            self.result_plan = None
            self.result.setText("調べるスキャンを、スキャンリストで選んでください。")
        else:
            QApplication.setOverrideCursor(Qt.WaitCursor)      # some seconds on a fine, tall scan
            try:
                r = mg.plan(o.cloud, self.band(), self.evidence(), self.mode.currentData())
            finally:
                QApplication.restoreOverrideCursor()
            self.result_plan = r
            for s in r["scans"]:
                it = QListWidgetItem(f"{mg.describe(s)}\n　あかん面 {len(s['patches'])} か所、{fmt_time(mg_seconds(s))}")
                it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(Qt.Checked)
                it.setData(Qt.UserRole, s); self.list.addItem(it)
            q = r["patches"]
            P = np.concatenate([x["points"] for x in q]) if q else np.zeros((0, 3))
            tips = [(x["center"], f"ここ、あかんで\n{x['area_mm2']:.0f} mm²") for x in q[:4]]
            self.main.view3d.set_preview([("remove", P, tips)] if q else [],
                                         f"あかん面：{len(q)} か所、合わせて {sum(x['area_mm2'] for x in q):.0f} mm²")
        self.list.blockSignals(False)
        self.update_total()

    def chosen(self):
        items = [self.list.item(i) for i in range(self.list.count())]
        return [it.data(Qt.UserRole) for it in items if it.checkState() == Qt.Checked]

    def update_total(self):
        r, todo = self.result_plan, self.chosen()
        if r is not None:
            if not r["patches"]:
                self.result.setText("あかん面は見つかりませんでした。")
            else:
                self.result.setText(f"{len(r['patches'])} か所見つかりました。撮り直すのは {len(todo)} 回、"
                                    f"{fmt_time(sum(map(mg_seconds, todo)))}。物は動かさないでください。")
        self.b_drop.setEnabled(bool(r and r["patches"]))
        self.b_go.setEnabled(bool(todo) and not self.main.busy)

    def drop(self):
        if self.src is None or self.main.doc.cur is not self.src:
            return self.refresh()
        c, n = mg.drop_suspect(self.src.cloud, self.band(), self.evidence())
        self.main.push_cloud(c, f"あかん面の点を {n:,} 点消しました")
        self.refresh()

    def go(self):
        if self.src is None or self.main.doc.cur is not self.src:
            return self.refresh()
        if self.main.do_rescan(self.src, self.chosen(), self.band(), self.evidence()):
            self.close()


def mg_seconds(s):
    """About how long a planned scan takes."""
    u = mg.scan_units(s)
    rows = -(-(u["height"] - u["bottom"]) // u["pz"]) + 1
    return rows * SEC_PER_TURN + 10 if s["mode"] == "rotary" else rows * SEC_PER_PLANE_ROW + SEC_PER_FACE + 5


def _where(P) -> str:
    """A place in words: height and which way from the axis (the 正面 view looks along +Y)."""
    x, y, z = P
    side = "軸のそば" if math.hypot(x, y) < 5 else f"{math.degrees(math.atan2(y, x)) % 360:.0f}° の向き"
    return f"高さ {z:.0f} mm・{side}"


class HolesDialog(QDialog):
    """穴を撮り足す: the holes as a few groups, one table angle each, to tick and scan. The single
    holes only show when a group is opened; a place drawn in the view is a group of its own."""

    MIN_MM2 = 10.0

    def __init__(self, main):
        super().__init__(main)
        self.main, self.src, self.groups, self.drawn_groups = main, None, [], []
        self.setWindowTitle("穴を撮り足す")
        self.resize(580, 600)
        lay = QVBoxLayout(self)
        note = QLabel("同じ向きの 1 回で撮れる穴をまとめました。撮るグループにチェックを入れます。"
                      "立体の上の穴をクリックすると、その穴のグループが開きます。")
        note.setWordWrap(True); lay.addWidget(note)
        row = QHBoxLayout()
        self.b_draw = QPushButton("気になる所を囲む"); self.b_draw.setCheckable(True)
        self.b_draw.toggled.connect(lambda on: self.main.choose_tool("rect" if on else "rotate"))
        row.addWidget(self.b_draw); row.addStretch(1)
        row.addWidget(QLabel("高さ"))
        self.pitch = QDoubleSpinBox(); self.pitch.setRange(0.2, 2.0); self.pitch.setSingleStep(0.2)
        self.pitch.setDecimals(1); self.pitch.setValue(0.4); self.pitch.setSuffix(" mm ごと")
        self.pitch.valueChanged.connect(lambda *_: self.changed())
        row.addWidget(self.pitch); lay.addLayout(row)
        self.tree = QTreeWidget(); self.tree.setHeaderHidden(True); lay.addWidget(self.tree, 3)
        self.tree.itemChanged.connect(lambda *_: self.changed())
        self.tree.currentItemChanged.connect(lambda *_: self.changed())
        self.reason = QLabel(""); self.reason.setWordWrap(True); lay.addWidget(haze(self.reason))
        self.result = QLabel(""); self.result.setWordWrap(True); lay.addWidget(self.result)
        btns = QHBoxLayout(); btns.addStretch(1)
        close = QPushButton("閉じる"); close.clicked.connect(self.close)
        self.b_go = QPushButton("撮って重ねる"); self.b_go.setProperty("primary", True); self.b_go.clicked.connect(self.go)
        btns.addWidget(close); btns.addWidget(self.b_go); lay.addLayout(btns)
        self.finished.connect(self.leave)
        main.view3d.clicked.connect(self.view_clicked)

    def leave(self, *_):
        self.b_draw.setChecked(False)
        self.main.view3d.clear_preview()

    def refresh(self):
        self.src = o = self.main.doc.cur
        self.scene = ph._scene(o.mesh)
        found = ph.holes(o.mesh)
        self.small = sum(h.area_mm2 < self.MIN_MM2 for h in found)
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.groups = ph.group_holes(o.mesh, [h for h in found if h.area_mm2 >= self.MIN_MM2],
                                         [c for _, c in o.parts], o.why.trace, scene=self.scene)
        finally:
            QApplication.restoreOverrideCursor()
        self.drawn_groups = []
        self.fill()

    def fill(self):
        self.tree.blockSignals(True); self.tree.clear()
        for g in self.drawn_groups + self.groups:
            top = QTreeWidgetItem([""]); top.setData(0, Qt.UserRole, g)
            if g.kind == "scan":
                top.setFlags(top.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsAutoTristate)
            self.tree.addTopLevelItem(top)
            on = Qt.Checked if g in self.drawn_groups or (not self.drawn_groups and g.id == "G1") else Qt.Unchecked
            for h in g.holes:
                it = QTreeWidgetItem([f"{h.id}　約 {h.area_mm2:.0f} mm²　{_where(h.center)}"
                                      + (f"　{ph.CAUSES[h.cause]}" if h.cause and g.kind != "open" else "")])
                if g.kind == "scan":
                    it.setFlags(it.flags() | Qt.ItemIsUserCheckable); it.setCheckState(0, on)
                top.addChild(it)
        self.tree.setCurrentItem(self.tree.topLevelItem(0))
        self.tree.blockSignals(False)
        self.changed()

    def rows(self):
        """(item, group, indices of the ticked holes) for every group."""
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i); g = top.data(0, Qt.UserRole)
            yield top, g, [k for k in range(top.childCount()) if g.kind == "scan" and top.child(k).checkState(0) == Qt.Checked]

    def stale(self):
        return self.src is None or self.main.doc.cur is not self.src

    def current(self):
        """(group, index of the hole chosen in it or None)"""
        it = self.tree.currentItem()
        if it is None:
            return None, None
        top = it.parent() or it
        return top.data(0, Qt.UserRole), None if it is top else top.indexOfChild(it)

    def view_clicked(self, x, y):
        """A click on a hole on screen opens its group."""
        if not self.isVisible() or self.stale():
            return
        best = None
        for top, g, _ in self.rows():
            for k, h in enumerate(g.holes):
                S = self.main.view3d.project(np.vstack([h.center[None], h.points]))
                if not np.isfinite(S).all():
                    continue
                d = math.hypot(*(S[0] - (x, y)))
                if d <= max(12.0, float(np.median(np.hypot(*(S[1:] - S[0]).T)))) and (best is None or d < best[0]):
                    best = (d, top, k)
        if best:
            best[1].setExpanded(True)
            self.tree.setCurrentItem(best[1].child(best[2]))

    def drawn(self, shape, geom):
        """A shape drawn in the view: the surface seen there becomes a group, scanned from its best angle."""
        if self.stale():
            return
        from picza_view import inside
        view, m = self.main.view3d, self.src.mesh
        V, N = np.asarray(m.vertices), np.asarray(m.vertex_normals)
        eye = view.cameraPosition(); eye = np.array([eye.x(), eye.y(), eye.z()])
        hit = np.where(inside(shape, geom, view.project(V)))[0]
        hit = hit[((eye - V[hit]) * N[hit]).sum(1) > 0]
        hit = hit[ph.in_sight(m, V[hit], eye, self.scene)] if len(hit) else hit
        if len(hit) < 10:
            self.result.setText("そこには面が見えていません。面の上を囲んでください。")
            return
        h = ph.region(V[hit], N[hit]); h.id = f"A{len(self.drawn_groups) + 1}"
        g = ph.group_drawn(m, h, [c for _, c in self.src.parts])
        self.b_draw.setChecked(False)
        if g is None:
            self.result.setText("台を回しても、そこが見える向きは見つかりませんでした。物の置き方を変えると見えるかもしれません。")
            return
        self.drawn_groups.insert(0, g)
        self.fill()

    def scans(self, g, only):
        return g.scans(self.pitch.value(), only=set(only)) if g.kind == "scan" else []

    def changed(self):
        if self.stale():
            self.b_go.setEnabled(False)
            self.result.setText("別のデータに替わりました。この窓を開き直してください。")
            return
        self.tree.blockSignals(True)
        for top, g, on in self.rows():
            n = len(g.holes)
            if g.kind == "scan":
                t = sum(map(mg_seconds, self.scans(g, on or range(n))))
                what = "囲んだ所" if g.holes[0].drawn else f"穴 {n} か所"
                top.setText(0, f"{g.id}　台 {g.angle:.0f}° から　{what}　{fmt_time(t)}")
            else:
                top.setText(0, f"撮っても埋まらない　{n} か所（どの向きからも見えない）" if g.kind == "hidden"
                            else f"もともと開いている　{n} か所（光が通り抜けた）")
        self.tree.blockSignals(False)
        self.explain(); self.mark(); self.update_total()

    def explain(self):
        """What the current group is about: 「＊＊は＊＊します。＊＊だからです。」"""
        g, _ = self.current()
        if g is None:
            return self.reason.setText("穴は見つかりませんでした。気になる所は、囲んで指定できます。")
        n = len(g.holes)
        if g.kind == "hidden":
            return self.reason.setText(f"この {n} か所は撮りません。台をどう回しても、手前の形に隠れるからです。"
                                       "物を寝かせるなど、置き方を変えると撮れるかもしれません。")
        if g.kind == "open":
            return self.reason.setText(f"この {n} か所は撮りません。光が通り抜けて、奥の面が測れているからです。")
        if g.holes[0].drawn:
            return self.reason.setText(f"{g.id} は台 {g.angle:.0f}° から撮ります。囲んだ所の {g.seen * 100:.0f}% が見える見込みだからです。")
        count = {}
        for h in g.holes:
            count[h.cause] = count.get(h.cause, 0) + 1
        why = "、".join(f"{ph.CAUSES[c]} {k} か所" for c, k in sorted(count.items(), key=lambda x: -x[1]))
        self.reason.setText(f"{g.id} は台 {g.angle:.0f}° から撮ります。{n} か所がまとめて見えるからです"
                            f"（面積の {g.seen * 100:.0f}% が見える見込み）。\n抜けた原因：{why}。")

    def mark(self):
        """Ticked holes green, the group looked at pink, the others only faintly."""
        cur, one = self.current()
        green, pink, faint, tags, tip = [], [], [], [], []
        for top, g, on in self.rows():
            if g.kind == "scan":
                big = max(g.holes, key=lambda h: h.area_mm2)
                (tags.insert if g is cur else lambda _, t: tags.append(t))(0, (big.center, None, g.id, True))
            for k, h in enumerate(g.holes):
                (green if k in on else pink if g is cur else faint).append(h.points)
                if g is cur and (top.isExpanded() or k == one):
                    tags.append((h.center, None, h.id, k == one))
                if g is cur and k == one:
                    tip = [(h.center, f"{h.id}　約 {h.area_mm2:.0f} mm²" + (f"\n{ph.CAUSES[h.cause]}" if h.cause else ""))]

        def join(x):
            return np.concatenate(x) if x else np.zeros((0, 3))
        n = sum(g.kind == "scan" for _, g, _ in self.rows())
        self.main.view3d.set_preview([((150, 155, 165), join(faint), []), ("remove", join(pink), []), ("add", join(green), tip)],
                                     f"穴を {n} グループにまとめました" if n else "", tags, self.sight)

    def sight(self, P, eye):
        """A tag sits in the opening, a little in front of whatever is behind it."""
        return ph.in_sight(self.src.mesh, P + 2 * (eye - P) / np.linalg.norm(eye - P, axis=1, keepdims=True), eye, self.scene)

    def chosen(self):
        return [s for _, g, on in self.rows() if on for s in self.scans(g, on)]

    def update_total(self):
        todo = self.chosen()
        small = f"{self.MIN_MM2:.0f} mm² より小さい穴 {self.small} か所は、一覧に出していません。" if self.small else ""
        self.result.setText((f"選んだ分で {fmt_time(sum(map(mg_seconds, todo)))}。物は動かさないでください。" if todo
                             else "撮るグループを選んでください。") + small)
        self.b_go.setEnabled(bool(todo) and not self.main.busy)

    def go(self):
        if self.stale():
            return self.changed()
        if self.main.do_rescan(self.src, self.chosen(), mg.BAND_DEG, 0.25):
            self.close()


# one colour per scan, in this order (the categorical palette, checked for colour blindness)
SCAN_COLORS = [(37, 125, 224), (244, 114, 48), (0, 184, 148), (242, 166, 0), (238, 127, 172), (0, 138, 23), (106, 76, 226), (236, 70, 71)]


class WhyDialog(QDialog):
    """選んだ理由: which scans competed for each patch of a solid, which one carries it, and why."""

    def __init__(self, main):
        super().__init__(main)
        self.main, self.src = main, None
        self.setWindowTitle("選んだ理由")
        self.resize(600, 640)
        lay = QVBoxLayout(self)
        note = QLabel("立体の上をクリックすると、その辺りの面をどのスキャンから作ったかと、その理由が出ます。"
                      "1 つだけを選ぶのではなく、信用度で重みをつけて平均しています。")
        note.setWordWrap(True); lay.addWidget(note)
        row = QHBoxLayout()
        self.colors = QCheckBox("主に使ったスキャンで色分け"); self.colors.setChecked(True)
        self.colors.toggled.connect(lambda *_: self.show_patch())
        self.ids = QCheckBox("ID"); self.ids.setChecked(True); self.ids.toggled.connect(lambda *_: self.show_patch())
        self.ids.setToolTip("面の番号を立体の上に書く。重なる番号は、寄ると出てくる")
        self.only = QComboBox(); self.only.currentIndexChanged.connect(lambda *_: self.fill())
        row.addWidget(self.colors); row.addWidget(self.ids); row.addStretch(1); row.addWidget(self.only); lay.addLayout(row)
        self.legend = QLabel(""); self.legend.setWordWrap(True); lay.addWidget(self.legend)
        self.list = QListWidget(); lay.addWidget(self.list, 2)
        self.list.currentRowChanged.connect(lambda *_: self.show_patch())
        self.text = QLabel(""); self.text.setWordWrap(True); self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.text.setAlignment(Qt.AlignTop); lay.addWidget(haze(self.text), 3)
        close = QPushButton("閉じる"); close.clicked.connect(self.close)
        btns = QHBoxLayout(); btns.addStretch(1); btns.addWidget(close); lay.addLayout(btns)
        self.finished.connect(lambda *_: self.main.view3d.clear_preview())
        main.view3d.clicked.connect(self.view_clicked)

    def color(self, k):
        return SCAN_COLORS[k] if k < len(SCAN_COLORS) else (140, 140, 140)

    def refresh(self):
        self.src = o = self.main.doc.cur
        self.scene = ph._scene(o.mesh)
        used = sorted({p.winner for p in o.why.patches})
        self.only.blockSignals(True); self.only.clear()
        self.only.addItem("全部の面", None)
        for k in used:
            self.only.addItem(f"S{k + 1}「{o.why.names[k]}」の面だけ", k)
        self.only.addItem("迷った面だけ（いちばんの重みが 60% 未満）", "close")
        self.only.blockSignals(False)
        self.legend.setText("　".join(f"<span style='color:rgb{self.color(k)}'>■</span> S{k + 1} {html.escape(o.why.names[k])}" for k in range(len(o.why.names))))
        self.fill()

    def fill(self):
        want = self.only.currentData()
        self.list.blockSignals(True); self.list.clear()
        for k, p in enumerate(self.src.why.patches):
            if want is None or (p.rows[0]["share"] < 0.6 if want == "close" else p.winner == want):
                it = QListWidgetItem(f"{p.id}　{_where(p.center)}　{p.area_mm2:.0f} mm²　→ {p.rows[0]['id']} {p.rows[0]['name']}（{p.rows[0]['share'] * 100:.0f}%）")
                it.setData(Qt.UserRole, k); self.list.addItem(it)
        self.list.blockSignals(False)
        self.list.setCurrentRow(0 if self.list.count() else -1)
        self.show_patch()

    def view_clicked(self, x, y):
        if not self.isVisible() or self.src is None or self.main.doc.cur is not self.src:
            return
        P = self.main.pick_surface(self.src.mesh, x, y)
        if P is None:
            return
        w = self.src.why
        k = int(w.of[int(np.argmin(((w.points - P) ** 2).sum(1)))])
        if k < 0:
            return self.text.setText("ここは点が少なすぎて、理由を出せません。")
        for tries in (0, 1):
            for i in range(self.list.count()):
                if self.list.item(i).data(Qt.UserRole) == k:
                    return self.list.setCurrentRow(i)
            self.only.setCurrentIndex(0)                 # it was filtered out: show them all

    def show_patch(self):
        if self.src is None:
            return
        w, it = self.src.why, self.list.currentItem()
        groups = []
        if self.colors.isChecked():
            for k in sorted({p.winner for p in w.patches}):
                groups.append((self.color(k), np.concatenate([p.points for p in w.patches if p.winner == k]), []))
        if it is None:
            self.text.setText("当てはまる面はありません。")
        else:
            p = w.patches[it.data(Qt.UserRole)]
            r = p.rows[0]
            groups.append(("remove", p.points, [(p.center, f"{p.id}：{r['id']}「{r['name']}」\n重み {r['share'] * 100:.0f}%")]))
            cand = sum(x["n"] >= 5 for x in p.rows)
            lines = [f"<b>{p.id}</b>　<b>{_where(p.center)}、{p.area_mm2:.0f} mm² の面</b>　候補は {cand} 件あります。"]
            for x in p.rows:
                share = f"（重み {x['share'] * 100:.0f}%）" if x["share"] >= 0.005 else ""
                lines.append(f"<span style='color:rgb{self.color(w.names.index(x['name']))}'>■</span> "
                             f"<b>{x['id']}「{html.escape(x['name'])}」は{x['verdict']}{share}。</b><br>{html.escape(x['why'])}")
            self.text.setText("<br><br>".join(lines))
        self.main.view3d.set_preview(groups, f"{len(w.patches)} 個の面に分けて説明しています", self.tags(),
                                     lambda P, eye: ph.in_sight(self.src.mesh, P, eye, self.scene))

    def tags(self):
        """The IDs of the listed faces, the chosen one first."""
        if not self.ids.isChecked():
            return []
        cur = self.list.currentItem(); cur = cur.data(Qt.UserRole) if cur else -1
        ks = [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]
        P = self.src.why.patches
        return [(P[k].center, P[k].normal, P[k].id, k == cur) for k in sorted(ks, key=lambda k: k != cur)]


class OptionsDialog(QDialog):
    """オプション: colours of the view, back faces."""

    NAMES = [("wire", "ワイヤフレーム・点群"), ("render", "レンダリング"), ("bg_top", "背景［上］"),
             ("bg_bottom", "背景［下］"), ("edge", "エッジ")]

    def __init__(self, view):
        super().__init__(view.window())
        self.view = view
        self.setWindowTitle("オプション")
        self.colors = dict(view.colors)
        lay = QVBoxLayout(self)
        grid = QGridLayout()
        self.buttons = {}
        for r, (key, name) in enumerate(self.NAMES):
            grid.addWidget(QLabel(name), r, 0)
            b = QPushButton(); b.setFixedSize(60, 24)
            b.clicked.connect(lambda _=False, k=key: self.pick(k))
            grid.addWidget(b, r, 1)
            self.buttons[key] = b
        lay.addLayout(grid)
        self.back = QCheckBox("裏面を表示（オフにすると、穴の奥が見やすくなります）")
        self.back.setChecked(view.backfaces)
        lay.addWidget(self.back)
        row = QHBoxLayout()
        reset = QPushButton("はじめの色に戻す"); reset.clicked.connect(self.reset)
        row.addWidget(reset); row.addStretch(1)
        lay.addLayout(row)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Cancel).setText("キャンセル")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.paint()

    def paint(self):
        for k, b in self.buttons.items():
            b.setStyleSheet(f"background:{self.colors[k]}; border:1px solid #888; border-radius:2px;")

    def pick(self, key):
        c = QColorDialog.getColor(QColor(self.colors[key]), self, "色")
        if c.isValid():
            self.colors[key] = c.name()
            self.paint()

    def reset(self):
        self.colors = dict(DEFAULT_COLORS)
        self.paint()

    def apply(self):
        self.view.colors = dict(self.colors)
        self.view.backfaces = self.back.isChecked()
        st = QSettings("seiton-ui", "picza-sensei")
        for k, v in self.colors.items():
            st.setValue(f"view/{k}", v)
        st.setValue("view/backfaces", "true" if self.view.backfaces else "false")


DEFAULT_PORT = "COM9"


def load_port() -> str:
    """The scanner's serial port: the one chosen in 環境設定, else LPX_PORT, else COM9."""
    import os
    v = QSettings("seiton-ui", "picza-sensei").value("scanner/port")
    return str(v) if v else os.environ.get("LPX_PORT", DEFAULT_PORT)


def load_negative() -> bool:
    """環境設定 → 軸の向こう側の点（負の半径）を使うか. Off unless turned on."""
    return QSettings("seiton-ui", "picza-sensei").value("scan/negative_radius", "false") == "true"


def list_ports() -> list[tuple[str, str]]:
    """(device, description) of the serial ports Windows knows about, in COM-number order."""
    try:
        from serial.tools import list_ports as lp
    except ImportError:
        return []

    def key(p):
        d = p.device.upper()
        return (0, int(d[3:])) if d.startswith("COM") and d[3:].isdigit() else (1, d)
    return [(p.device, p.description or "") for p in sorted(lp.comports(), key=key)]


class PortDialog(QDialog):
    """環境設定: the serial port the LPX-250 is on (Dr.PICZA3's 通信ポート)."""

    def __init__(self, parent, current):
        super().__init__(parent)
        self.setWindowTitle("環境設定")
        lay = QVBoxLayout(self)
        form = QFormLayout()
        row = QHBoxLayout()
        self.combo = QComboBox(); self.combo.setEditable(True); self.combo.setMinimumWidth(320)
        self.combo.setToolTip("一覧にないポートも、COM12 のように打ち込めます")
        row.addWidget(self.combo, 1)
        again = QPushButton("探し直す"); again.setToolTip("つないだばかりの USB シリアルを一覧に出す")
        again.clicked.connect(lambda: self.fill(self.port()))
        row.addWidget(again)
        form.addRow("通信ポート", row)
        lay.addLayout(form)
        self.note = QLabel(); self.note.setWordWrap(True)
        lay.addWidget(self.note)
        self.negative = QCheckBox("軸の向こう側の点も使う（負の半径）")
        self.negative.setChecked(load_negative())
        self.negative.setToolTip(
            "スキャナーは、回転軸をはさんでレーザーの反対側にある面も 30 mm まで測って、負の半径で送ってきます"
            "（点の 2 割ほど）。オフなら今までどおり捨てます。\n"
            "オンにすると、これから取るスキャンと、開く PLY に入ります。Dr.PICZA3 の結果とはまだ比べていません。")
        lay.addWidget(self.negative)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Cancel).setText("キャンセル")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.fill(current)

    def fill(self, keep):
        ports = list_ports()
        self.combo.clear()
        for dev, desc in ports:
            self.combo.addItem(f"{dev}  —  {desc}" if desc and desc != dev else dev, dev)
        i = self.combo.findData(keep)
        if i >= 0:
            self.combo.setCurrentIndex(i)
        else:
            self.combo.setEditText(keep)
        found = ", ".join(d for d, _ in ports) or "なし"
        self.note.setText(f"このパソコンで見つかったポート：{found}\n"
                          "通信速度などは PICZA先生が自動で合わせます（9600 / 115200 bps）。")

    def port(self) -> str:
        i = self.combo.currentIndex()
        if i >= 0 and self.combo.currentText() == self.combo.itemText(i):
            return self.combo.itemData(i)
        return self.combo.currentText().split()[0].strip().upper() if self.combo.currentText().strip() else ""

    def apply(self) -> str:
        st = QSettings("seiton-ui", "picza-sensei")
        st.setValue("scan/negative_radius", "true" if self.negative.isChecked() else "false")
        p = self.port()
        if p:
            st.setValue("scanner/port", p)
        return p


def load_view_options(view):
    st = QSettings("seiton-ui", "picza-sensei")
    for k in DEFAULT_COLORS:
        v = st.value(f"view/{k}")
        if v:
            view.colors[k] = v
    view.backfaces = st.value("view/backfaces", "true") == "true"


class CoordWindow(QDialog):
    """座標値と距離: the point under the mouse, two picked points, their distance."""

    def __init__(self, main):
        super().__init__(main)
        self.main = main
        self.setWindowTitle("座標値と距離")
        self.setModal(False)
        g = QGridLayout(self)
        self.cells = {}
        for r, name in enumerate(("現在", "座標１", "座標２", "距離")):
            g.addWidget(QLabel(name + "："), r, 0)
            for c, ax in enumerate("XYZ"):
                g.addWidget(QLabel(ax + "："), r, 1 + 2 * c)
                lab = QLabel("-"); lab.setMinimumWidth(70); lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                g.addWidget(lab, r, 2 + 2 * c)
                self.cells[(name, ax)] = lab
        g.addWidget(QLabel("長さ："), 4, 0)
        self.length = QLabel("-"); g.addWidget(self.length, 4, 1, 1, 3)
        g.addWidget(QLabel("単位：mm"), 4, 5, 1, 2)
        note = QLabel("立体の上をクリックして点を選びます（座標１ → 座標２ → また座標１…）。"
                      "測るのはスキャンした点どうしの距離です。")
        note.setWordWrap(True); note.setObjectName("sub")
        g.addWidget(note, 5, 0, 1, 7)
        self.points = []

    def show_row(self, name, p):
        for i, ax in enumerate("XYZ"):
            self.cells[(name, ax)].setText("-" if p is None else f"{p[i]:.3f}")

    def hover(self, p):
        self.show_row("現在", p)

    def pick(self, p):
        if len(self.points) >= 2:
            self.points = []
        self.points.append(np.asarray(p, float))
        self.show_row("座標１", self.points[0])
        self.show_row("座標２", self.points[1] if len(self.points) > 1 else None)
        if len(self.points) == 2:
            d = self.points[1] - self.points[0]
            self.show_row("距離", d)
            self.length.setText(f"{np.linalg.norm(d):.3f}")
        else:
            self.show_row("距離", None); self.length.setText("-")
        self.main.view3d.measure = list(self.points)
        self.main.view3d.update()


class ScanListDock(QDockWidget):
    """スキャンリスト: show / hide, rename, conditions, delete."""

    def __init__(self, main):
        super().__init__("スキャンリスト", main)
        self.main = main
        self.setObjectName("scanlist")
        w = QWidget(); lay = QVBoxLayout(w); lay.setContentsMargins(6, 6, 6, 6)
        self.list = QListWidget()
        self.list.itemChanged.connect(self.changed)
        self.list.currentRowChanged.connect(self.current)
        lay.addWidget(self.list)
        self.info = QLabel(""); self.info.setWordWrap(True); self.info.setObjectName("sub")
        lay.addWidget(self.info)
        row = QHBoxLayout()
        self.b_del = QPushButton("削除"); self.b_del.clicked.connect(self.delete)
        row.addStretch(1); row.addWidget(self.b_del)
        lay.addLayout(row)
        self.setWidget(w)
        self._sync = False

    def refresh(self):
        self._sync = True
        self.list.clear()
        for o in self.main.doc.objs:
            kind = "スキャンデータ" + ("＋ポリゴンメッシュ" if o.mesh is not None else "") if o.cloud is not None else "ポリゴンメッシュ"
            it = QListWidgetItem(o.name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            it.setCheckState(Qt.Checked if o.visible else Qt.Unchecked)
            it.setToolTip(f"{kind}\n{o.info}")
            self.list.addItem(it)
        if 0 <= self.main.doc.current < self.list.count():
            self.list.setCurrentRow(self.main.doc.current)
        self._sync = False
        self.current(self.list.currentRow())

    def changed(self, it):
        if self._sync:
            return
        i = self.list.row(it)
        o = self.main.doc.objs[i]
        if (it.checkState() == Qt.Checked) != o.visible:
            self.main.doc.set_visible(i, it.checkState() == Qt.Checked)
            self.main.refresh_view()
        if it.text() != o.name:
            self.main.doc.rename(i, it.text())

    def current(self, row):
        if self._sync:
            return
        if 0 <= row < len(self.main.doc.objs):
            self.main.doc.current = row
            o = self.main.doc.objs[row]
            parts = [o.info] if o.info else []
            if o.cloud is not None:
                parts.append(f"点 {o.cloud.points:,}、角度 {o.cloud.step:g}° ごと、高さ {o.cloud.dz:g} mm ごと")
            if o.mesh is not None:
                parts.append(f"ポリゴン {len(o.mesh.faces):,} 面" + ("（閉じた立体）" if o.mesh.is_watertight else ""))
            self.info.setText("\n".join(parts))
        else:
            self.info.setText("")

    def delete(self):
        row = self.list.currentRow()
        if 0 <= row < len(self.main.doc.objs):
            name = self.main.doc.objs[row].name
            self.main.doc.remove(row, f"{name} を削除")
            self.main.after_edit(f"{name} を削除しました（元に戻す：Ctrl+Z）")


def ask_format(parent, title, choices):
    """A small ファイル形式 window: one choice of several. Returns the key or None."""
    d = QDialog(parent); d.setWindowTitle(title)
    lay = QVBoxLayout(d)
    grp = QButtonGroup(d)
    for k, (key, label) in enumerate(choices):
        rb = QRadioButton(label); rb.setProperty("key", key)
        grp.addButton(rb); lay.addWidget(rb)
        if k == 0:
            rb.setChecked(True)
    bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    bb.button(QDialogButtonBox.Cancel).setText("キャンセル")
    bb.accepted.connect(d.accept); bb.rejected.connect(d.reject)
    lay.addWidget(bb)
    if d.exec() != QDialog.Accepted:
        return None
    return grp.checkedButton().property("key")
