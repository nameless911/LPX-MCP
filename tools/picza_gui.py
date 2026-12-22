#!/usr/bin/env python3
"""PICZA先生の画面：Roland LPX-250 を、Dr.PICZA3 と同じ並びの画面で使う。

メニューとツールバーは Dr.PICZA3 と同じ並び（ファイル・編集・表示・選択、
ツールバーは 標準・編集／選択・表示）。中の処理は今の手法で作り直している
（picza_mesh: ポリゴン化・不正面・ノイズ除去・反転・書き出し、picza_filters:
フィルター、picza_view: 表示と選択、picza_doc: スキャンリストと元に戻す）。
見た目と操作は Seiton UI（https://github.com/nameless911/seiton-ui）の決まりに従う。

  py -3.12 tools/picza_gui.py [開くファイル ...]

Seiton UI は ~/seiton-ui に置く（別の場所なら環境変数 SEITON_UI で指定）。
"""
from __future__ import annotations

import datetime
import os
import pathlib
import queue
import re
import sys
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, os.environ.get("SEITON_UI", str(pathlib.Path.home() / "seiton-ui")))

import numpy as np  # noqa: E402
from PySide6.QtCore import QObject, QSize, Qt, QTimer, Signal  # noqa: E402
from PySide6.QtGui import QAction, QActionGroup  # noqa: E402
from PySide6.QtWidgets import (QDialog, QFileDialog, QLabel, QMainWindow, QMenu,  # noqa: E402
                               QMessageBox, QPushButton, QToolBar, QToolButton)

from seiton import build_menus, create_app  # noqa: E402
from seiton.theme import COLORS  # noqa: E402

from lpxlog import CaptureLog  # noqa: E402
from picza_sensei import (LPX, PREVIEW_PITCH, plane_points, plane_scan, preview_scan, ring_points, rings_to_points,  # noqa: E402
                          rotary_scan, write_ply)
import picza_autosave as autosave  # noqa: E402
import picza_filters as pf  # noqa: E402
import picza_holes as ph  # noqa: E402
import picza_icons as icons  # noqa: E402
import picza_merge as mg  # noqa: E402
import picza_mesh as pm  # noqa: E402
from picza_doc import Document, Obj, Why  # noqa: E402
from picza_dialogs import (AbnormalDialog, BadFacesDialog, CoordWindow, FilterDialog, HolesDialog, MeshDialog, OptionsDialog,  # noqa: E402
                           PortDialog, ScanDialog, plane_estimate, ScanListDock, ask_format, WhyDialog, estimate, extra_css,
                           fmt_time, load_negative, load_port, load_view_options)
from picza_monitor import SerialMonitor  # noqa: E402
from picza_view import View3D, inside  # noqa: E402

# (name, shortcut, elevation, azimuth, icon): pyqtgraph puts the camera at azimuth 0 on +X, -90 on -Y
VIEWS = [
    ("正面", "Ctrl+1", 0, -90, "view_front"),
    ("背面", "Ctrl+2", 0, 90, "view_back"),
    ("左", "Ctrl+3", 0, 180, "view_left"),
    ("右", "Ctrl+4", 0, 0, "view_right"),
    ("天面", "Ctrl+5", 90, -90, "view_top"),
    ("底面", "Ctrl+6", -90, -90, "view_bottom"),
]
MODES = [("点群", "points", "points"), ("ワイヤーフレーム", "wire", "wireframe"),
         ("隠線消去", "hidden", "hidden_lines"), ("レンダリング", "render", "rendering")]
TOOLS = [("回転", "rotate", "rotate"), ("移動", "pan", "move"), ("ズーム", "zoom", "zoom"),
         ("矩形で範囲を選択", "rect", "select_rect"), ("楕円形で範囲を選択", "ellipse", "select_ellipse"),
         ("多角形で範囲を選択", "polygon", "select_polygon"), ("座標値と距離", "measure", "distance")]

SCREEN_HINT = ("左ドラッグで回す（ツールバーで移動・ズームにも）、ホイールで寄る・離れる、中ボタンのドラッグで動かす。"
               "スキャンは緑の SCAN から。")


class Bridge(QObject):
    message = Signal(str)
    progress = Signal(int, int)
    ring = Signal(int, object)     # ring index, its points (N x 3 mm) as they arrive
    finished = Signal(object)      # dict or Exception
    loaded = Signal(object, object)  # path, (objects, faces, kind) or Exception: a file read off the GUI thread


class Main(QMainWindow):
    def __init__(self, app):
        super().__init__()
        self.app, self.st = app, app.seiton_settings
        self.busy = False
        self.scanning = False                  # 中止 only means something while the scanner runs
        self.stop_flag = threading.Event()
        self.bridge = Bridge()
        self.bridge.message.connect(self.log)
        self.bridge.progress.connect(self.on_progress)
        self.bridge.ring.connect(self.on_ring)
        self.bridge.finished.connect(self.on_finished)
        self.bridge.loaded.connect(self.on_loaded)
        self.loading = 0                       # files still being read
        self._load_q = None                    # files to read, in order, by one worker thread
        self.live = []                         # rings received so far in the running scan
        self.live_info = None                  # (n_rings, height_mm, z_pitch_mm) of the running scan
        self.live_kind = "scan"                # scan / preview
        self.doc = Document()
        self.view_kind = "scan"                # スキャンデータ / ポリゴンメッシュ
        self.sel = {}                          # uid -> selected cells (scan) or vertices (mesh)
        self.entries = []                      # what is on screen, for picking
        self._faces = {}                       # cache of scan meshes
        self.port = load_port()                # 環境設定 → 通信ポート
        self.resize(1280, 860)
        self.setWindowTitle("PICZA先生")

        self.view3d = View3D()
        load_view_options(self.view3d)
        self.view3d.setStatusTip(SCREEN_HINT)
        self.setCentralWidget(self.view3d)
        self.view3d.selected.connect(self.on_select)
        self.view3d.selection_cleared.connect(self.clear_selection)
        self.view3d.picked.connect(self.on_pick)
        self.view3d.hovered.connect(self.on_hover)

        self.acts = build_menus(self, [
            ("ファイル", [
                ("新規作成", "開いているデータを閉じて、空の状態にする"),
                ("開く…", "Dr.PICZA3 の .pij、点群の .ply、ポリゴンの .stl / .obj を開く"),
                ("名前を付けて保存…", "選んでいるスキャンを点群（PLY）で保存する"),
                None,
                ("エクスポート", [
                    ("STL…", "表示しているデータを STL に書き出す（選んだ範囲があればその部分だけ）"),
                    ("DXF…", "表示しているデータを DXF（3D 面）に書き出す"),
                    ("点群…", "表示している点の座標をテキストに書き出す（mm、区切り文字を選べる）"),
                    ("PLY…", "表示している点を PLY に書き出す"),
                ]),
                None,
                ("スキャン…", "範囲とピッチを決めてスキャンする窓を開く（実機が動く）"),
                ("状態を確認", "LPX-250 を探して 9600 bps の待機に戻し、状態を見る"),
                ("中止", "スキャンを止める（ESC C を送って待機に戻す）"),
                ("環境設定…", "LPX-250 をつないだ通信ポート（COM）を選ぶ"),
                None,
                ("終了", "PICZA先生を終了する"),
            ]),
            ("編集", [
                ("元に戻す", "直前の変更を取り消す"),
                ("やり直し", "取り消した変更をもう一度する"),
                None,
                ("ポリゴンメッシュを生成…", "スキャンの点から形を推し量って、なめらかなポリゴンを作る"),
                ("ポリゴンメッシュを削除", "表示しているデータのポリゴンメッシュを捨てる"),
                ("ノイズ除去", "トゲを外してから、段差を残してならす（選んだ範囲があればその部分だけ）"),
                ("凹凸反転", "高さ（Z）を反転する"),
                ("ミラー", "左右（X）を反転する"),
                ("不正面を除去…", "センサーから見て真横に近い面や、長く渡る面を取り除く"),
                None,
                ("あかん面を調べる…", "レーザーが跳ね返って測れていない面を見つけて、別の撮り方で撮り直す"),
                ("スキャンを重ねる", "表示しているスキャンを、点ごとの信用度で重みをつけて 1 つにまとめる"),
                ("重ねて立体にする", "表示しているスキャンを重ねて、裏表のある薄い物もそのままポリゴンメッシュにする"),
                ("穴を撮り足す…", "立体の穴や気になる所を選んで、そこが見える向きからだけ撮り足す"),
                ("選んだ理由を見る…", "立体のどの面を、どのスキャンから、なぜ選んで作ったかを見る"),
                None,
                ("フィルター…", "トゲ取りやならしを選び、変わる所を「ここやで」で下見してからかける"),
            ]),
            ("表示", [
                ("上面図", "真上から見る"),
                ("正面図", "正面から見る"),
                ("画面フィット", "データ全体が画面に入るようにする"),
                ("視点", [(f"{n}から", f"{n}から見る") for n, *_ in VIEWS]),
                ("平行投影", "平行投影と遠近（パース）を切り替える"),
                None,
                ("座標値と距離", "点の座標と、2 点のあいだの距離を測る"),
                ("エッジ", "データの縁（穴や継ぎ目）を表示する"),
                None,
                *[(n, f"{n}で表示する") for n, *_ in MODES],
                None,
                ("スキャンデータ", "スキャンした点（と点をつないだだけの面）を表示する"),
                ("ポリゴンメッシュ", "作ったポリゴンメッシュを表示する"),
                None,
                ("スキャンリスト", "スキャンリストを表示する・隠す"),
                ("シリアルモニタ", "スキャナーとやりとりしているバイトを、その場で流して見せる"),
                ("オプション…", "表示の色と、裏面を表示するかを決める"),
            ]),
            ("選択", [
                *[(n, f"{n}（Shift で追加、右クリックで解除）") for n, k, _ in TOOLS if k in ("rect", "ellipse", "polygon")],
                None,
                ("選択を解除", "選んだ範囲を解除する"),
                ("選んだ点を削除", "選んだ範囲の点（ポリゴンなら面）を消す"),
            ]),
            ("ヘルプ", [("使い方", "画面の読み方を下に出す")]),
        ], shortcuts={"スキャン…": "F5", "状態を確認": "F6", "中止": "Esc", "フィルター…": "F7", "あかん面を調べる…": "F9", "穴を撮り足す…": "F10", "選んだ理由を見る…": "F11", "シリアルモニタ": "F8",
                      "やり直し": "Ctrl+Y", "画面フィット": "Home", "平行投影": "T", "選んだ点を削除": "Del",
                      **{f"{n}から": k for n, k, *_ in VIEWS}}, handlers={
            "新規作成": self.new_doc,
            "開く…": self.open_file,
            "名前を付けて保存…": self.save_as,
            "STL…": lambda: self.export("stl"),
            "DXF…": lambda: self.export("dxf"),
            "点群…": lambda: self.export("points"),
            "PLY…": lambda: self.export("ply"),
            "スキャン…": self.open_dialog,
            "状態を確認": self.do_status,
            "中止": self.do_stop,
            "環境設定…": self.open_port_settings,
            "元に戻す": self.undo,
            "やり直し": self.redo,
            "ポリゴンメッシュを生成…": self.make_mesh,
            "ポリゴンメッシュを削除": self.delete_mesh,
            "ノイズ除去": self.remove_noise,
            "凹凸反転": lambda: self.transform("invert"),
            "ミラー": lambda: self.transform("mirror"),
            "不正面を除去…": self.remove_abnormal,
            "あかん面を調べる…": self.open_bad_faces,
            "スキャンを重ねる": self.merge_scans,
            "重ねて立体にする": self.merge_solid,
            "穴を撮り足す…": lambda *_: self.open_solid_dialog("holes_dialog", HolesDialog),
            "選んだ理由を見る…": lambda *_: self.open_solid_dialog("why_dialog", WhyDialog),
            "フィルター…": self.open_filters,
            "上面図": lambda: self.view3d.look_from(90, -90),
            "正面図": lambda: self.view3d.look_from(0, -90),
            "画面フィット": lambda: self.view3d.fit(),
            **{f"{n}から": (lambda *_, e=e, a=a: self.view3d.look_from(e, a)) for n, _, e, a, _i in VIEWS},
            "平行投影": lambda *_: self.toggle_ortho(),
            "座標値と距離": lambda *_: self.choose_tool("measure"),
            "エッジ": lambda *_: self.toggle_edges(),
            **{n: (lambda *_, k=k: self.set_mode(k)) for n, k, _ in MODES},
            "スキャンデータ": lambda *_: self.set_kind("scan"),
            "ポリゴンメッシュ": lambda *_: self.set_kind("mesh"),
            "スキャンリスト": lambda *_: self.scanlist.setVisible(not self.scanlist.isVisible()),
            "シリアルモニタ": self.open_monitor,
            "オプション…": self.open_options,
            **{n: (lambda *_, k=k: self.choose_tool(k)) for n, k, _ in TOOLS if k in ("rect", "ellipse", "polygon")},
            "選択を解除": self.clear_selection,
            "選んだ点を削除": self.delete_selection,
            "使い方": lambda: self.statusBar().showMessage(SCREEN_HINT, 15000),
        })
        # tool actions that are not in the menus
        for n, k, _ in TOOLS:
            if n not in self.acts:
                a = QAction(n, self); a.setStatusTip(f"左ドラッグで{n}する")
                a.triggered.connect(lambda *_, k=k: self.choose_tool(k))
                self.acts[n] = a
        # checkable groups (as in Dr.PICZA3's 表示 menu)
        self.grp_mode = self._group([n for n, *_ in MODES])
        self.grp_kind = self._group(["スキャンデータ", "ポリゴンメッシュ"])
        self.grp_tool = self._group([n for n, *_ in TOOLS])
        for n in ("平行投影", "エッジ", "スキャンリスト"):
            self.acts[n].setCheckable(True)
        self.acts["レンダリング"].setChecked(True)
        self.acts["スキャンデータ"].setChecked(True)
        self.acts["回転"].setChecked(True)

        self.build_toolbars()
        self.scanlist = ScanListDock(self)
        self.addDockWidget(Qt.RightDockWidgetArea, self.scanlist)
        self.scanlist.visibilityChanged.connect(lambda v: self.acts["スキャンリスト"].setChecked(v))
        self.dialog = ScanDialog(self)
        self.monitor = SerialMonitor(self)     # fed by every capture log, shown with 表示 → シリアルモニタ
        self.coord = None
        self.lbl_now = QLabel("")
        self.statusBar().addPermanentWidget(self.lbl_now)
        self.lbl_port = QLabel(self.port)
        self.lbl_port.setToolTip("スキャナーの通信ポート（ファイル → 環境設定… で変える）")
        self.statusBar().addPermanentWidget(self.lbl_port)
        self.statusBar().messageChanged.connect(lambda m: m or self.statusBar().showMessage(SCREEN_HINT))
        self.statusBar().showMessage(SCREEN_HINT)
        self.hover_timer = QTimer(self); self.hover_timer.setSingleShot(True); self.hover_timer.setInterval(40)
        self.hover_timer.timeout.connect(self._hover_now)
        self._hover_at = None
        app.styleHints().colorSchemeChanged.connect(lambda *_: self.apply_icons())
        self.apply_icons()
        # 自動保存: the scan list is written to autosave/ whenever it changes (a scan read in, an edit)
        self.autosave_path = pathlib.Path(os.environ.get("PICZA_AUTOSAVE", ROOT / "autosave" / "session.npz"))
        self._saved_sig = self._doc_sig()
        self._saving = threading.Lock()
        self._autosave_on = False              # off until the restore question at start is answered
        self.set_busy(False)
        self.after_edit(None)

    # ------------------------------------------------------------ 自動保存
    def _doc_sig(self):
        """Objects are never changed in place, so their ids say whether anything changed."""
        return tuple(id(o) for o in self.doc.objs), self.doc.current

    def autosave_now(self):
        sig = self._doc_sig()
        if not self._autosave_on or sig == self._saved_sig:
            return
        if not self._saving.acquire(blocking=False):   # still writing the last one: catch up afterwards
            QTimer.singleShot(500, self.autosave_now)
            return
        self._saved_sig = sig
        objs, cur = list(self.doc.objs), self.doc.current
        if not objs:                           # nothing open: nothing to bring back
            self.autosave_path.unlink(missing_ok=True)
            self._saving.release()
            return
        arrays = autosave.snapshot(objs, cur)

        def work():
            try:
                autosave.write(self.autosave_path, arrays)
            except Exception as e:  # noqa: BLE001
                self._saved_sig = None         # write again on the next change
                self.bridge.message.emit(f"自動保存できませんでした：{e}")
            finally:
                self._saving.release()
        threading.Thread(target=work, daemon=True).start()

    def offer_restore(self):
        """At start: bring back what was open when PICZA先生 last stopped without closing normally."""
        p = self.autosave_path
        if p.exists():
            when = datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%m/%d %H:%M")
            try:
                objs, cur = autosave.read(p)
            except Exception as e:  # noqa: BLE001
                objs, cur = [], -1
                self.log(f"自動保存を読めませんでした：{e}")
            if objs and QMessageBox.question(
                    self, "自動保存から戻す",
                    f"前回閉じる前の作業が自動保存されています（{when}、{len(objs)} 件）。\n"
                    "スキャンリストに戻しますか？\n\n「いいえ」なら、その自動保存は session.prev.npz に移します。") \
                    == QMessageBox.Yes:
                for o in objs:
                    self.doc.add(o, "自動保存から戻す")
                self.doc.current = cur
                self._saved_sig = self._doc_sig()
                kind = "scan" if any(o.cloud is not None for o in objs) else "mesh"
                self.view_kind = kind
                self.acts["スキャンデータ" if kind == "scan" else "ポリゴンメッシュ"].setChecked(True)
                self.after_edit(f"自動保存（{when}）から {len(objs)} 件戻しました", keep_view=False)
            else:
                os.replace(p, p.with_name("session.prev.npz"))
        self._autosave_on = True
        self.autosave_now()                    # files opened from the command line
        self.autosave_timer = QTimer(self)     # also every 30 s, for changes that skip after_edit (rename, show / hide)
        self.autosave_timer.timeout.connect(self.autosave_now)
        self.autosave_timer.start(autosave.INTERVAL_S * 1000)

    # ------------------------------------------------------------ building
    def _group(self, names):
        g = QActionGroup(self); g.setExclusive(True)
        for n in names:
            self.acts[n].setCheckable(True); g.addAction(self.acts[n])
        return g

    ICON_OF = {"新規作成": "new", "開く…": "open", "名前を付けて保存…": "save", "元に戻す": "undo", "やり直し": "redo",
               "ポリゴンメッシュを生成…": "polygon", "ノイズ除去": "noise", "凹凸反転": "invert", "ミラー": "mirror",
               "不正面を除去…": "abnormal", "フィルター…": "filter", "選んだ点を削除": "delete",
               "スキャンデータ": "show_scan", "ポリゴンメッシュ": "show_mesh", "画面フィット": "fit",
               "エッジ": "edges", "スキャンリスト": "scan_list", "平行投影": "ortho", "中止": "stop",
               "状態を確認": "status", "スキャン…": "scan_dialog", "上面図": "view_top", "正面図": "view_front",
               **{n: ic for n, _, ic in MODES}, **{n: ic for n, _, ic in TOOLS},
               **{f"{n}から": ic for n, *_, ic in VIEWS}}

    def build_toolbars(self):
        def bar(title, names):
            tb = QToolBar(title); tb.setObjectName(title); tb.setIconSize(QSize(24, 24))
            tb.setToolButtonStyle(Qt.ToolButtonIconOnly)
            for n in names:
                if n is None:
                    tb.addSeparator()
                else:
                    tb.addAction(self.acts[n])
            self.addToolBar(tb)
            return tb
        tb = bar("標準", ["新規作成", "開く…", "名前を付けて保存…", None, "元に戻す", "やり直し", None])
        exp = QToolButton(); exp.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(exp)
        for n in ("STL…", "DXF…", "点群…", "PLY…"):
            menu.addAction(self.acts[n])
        exp.setMenu(menu); exp.setStatusTip("表示しているデータを書き出す（STL / DXF / 点群 / PLY）")
        self.b_export = exp
        tb.addWidget(exp)
        tb.addSeparator()
        self.b_scan = QPushButton(); self.b_scan.setObjectName("scanbtn"); self.b_scan.setFlat(True)
        self.b_scan.setIconSize(icons.SCAN_SIZE)
        self.b_scan.setFixedSize(icons.SCAN_SIZE.width() + 6, icons.SCAN_SIZE.height() + 4)
        self.b_scan.setStatusTip("範囲とピッチを決めてスキャンする窓を開く（F5）")
        self.b_scan.clicked.connect(self.open_dialog)
        tb.addWidget(self.b_scan)
        tb.addAction(self.acts["中止"]); tb.addAction(self.acts["状態を確認"])
        bar("編集／選択", ["ポリゴンメッシュを生成…", "ノイズ除去", "凹凸反転", "ミラー", "不正面を除去…", None,
                       "矩形で範囲を選択", "楕円形で範囲を選択", "多角形で範囲を選択", "選んだ点を削除", None,
                       "フィルター…"])
        self.addToolBarBreak()
        bar("表示", ["スキャンデータ", "ポリゴンメッシュ", None, "回転", "移動", "ズーム", "画面フィット", None,
                   *[n for n, *_ in MODES], None, "座標値と距離", "エッジ", "スキャンリスト"])
        bar("視点", [*[f"{n}から" for n, *_ in VIEWS], None, "平行投影"])

    def apply_icons(self):
        dark = bool(COLORS.get("dark", True))
        for n, key in self.ICON_OF.items():
            if n in self.acts:
                self.acts[n].setIcon(icons.icon(key, dark))
        self.b_export.setIcon(icons.icon("export", dark))
        self.b_scan.setIcon(icons.scan_icon(dark))

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == e.Type.PaletteChange and hasattr(self, "b_scan"):
            self.apply_icons()

    # ------------------------------------------------------------ the scene
    def _scan_faces(self, o):
        key = (o.uid, id(o.cloud))
        if key not in self._faces:
            V, F = pm.grid_faces(o.cloud)
            self._faces = {k: v for k, v in self._faces.items() if k[0] != o.uid}
            self._faces[key] = (V, F)
        return self._faces[key]

    def refresh_view(self, keep_view=True):
        entries = []
        for i, o in self.doc.visible():
            if self.view_kind == "mesh":
                if o.mesh is None:
                    continue
                V = np.asarray(o.mesh.vertices); F = np.asarray(o.mesh.faces)
                P, idx = V, np.arange(len(V))
                mask = self.sel.get(o.uid)
                sel = V[mask] if mask is not None and mask.shape == (len(V),) else None
            else:
                if o.cloud is None:
                    continue
                V, F = self._scan_faces(o)
                ok = ~np.isnan(o.cloud.G).ravel()
                idx = np.where(ok)[0]
                P = V[idx]
                mask = self.sel.get(o.uid)
                sel = V[mask.ravel()] if mask is not None and mask.shape == o.cloud.G.shape else None
            entries.append({"V": V, "F": F, "P": P, "idx": idx, "sel": sel, "uid": o.uid, "i": i})
        self.entries = entries
        self.view3d.set_scene(entries, keep_view=keep_view)
        n_sel = sum(int(m.sum()) for m in self.sel.values())
        pts = sum(len(e["P"]) for e in entries)
        self.lbl_now.setText((f"選んだ点 {n_sel:,}　" if n_sel else "") + (f"表示 {pts:,} 点" if entries else ""))
        if self.view_kind == "mesh" and not entries and self.doc.objs:
            self.statusBar().showMessage("ポリゴンメッシュはまだありません。「編集 → ポリゴンメッシュを生成」で作ります", 8000)

    def after_edit(self, message, keep_view=True):
        self.sel = {}
        self.scanlist.refresh()
        self.refresh_view(keep_view=keep_view)
        mark = "（変更あり）" if self.doc.dirty else ""
        cur = self.doc.cur
        self.setWindowTitle(f"{cur.name if cur else '無題'}{mark} — PICZA先生")
        self.acts["元に戻す"].setEnabled(bool(self.doc.undo_stack))
        self.acts["やり直し"].setEnabled(bool(self.doc.redo_stack))
        if message:
            self.statusBar().showMessage(message, 8000)
        self.autosave_now()

    # for the filter window: the current scan
    @property
    def cloud(self):
        o = self.doc.cur
        return o.cloud if o else None

    def push_cloud(self, cloud, message):
        o = self.doc.cur
        if o is None:
            return
        self.doc.set(self.doc.current, o.changed(cloud=cloud), message)
        self.after_edit(message)

    # ------------------------------------------------------------ files
    def new_doc(self):
        if self.doc.dirty and QMessageBox.question(self, "新規作成", "保存していない変更があります。閉じて新しく始めますか？") != QMessageBox.Yes:
            return
        self.doc.clear()
        self.after_edit("新しく始めました")

    def open_file(self):
        paths, _ = QFileDialog.getOpenFileNames(self, "開く", str(ROOT / "scans"),
                                                "対応するファイル (*.pij *.ply *.stl *.obj);;すべて (*.*)")
        for p in paths:
            self.load(p)

    def load(self, path):
        """Read a file on a worker thread (big scans took a second with the screen frozen); add it when read."""
        path = pathlib.Path(path)
        self._neg_on_load = load_negative()      # read here: QSettings belongs to the GUI thread
        self.loading += 1
        self._loading_text()

        if self._load_q is None:
            self._load_q = queue.Queue()

            def work():                        # one thread, so files land in the scan list in the order opened
                while True:
                    p = self._load_q.get()
                    try:
                        self.bridge.loaded.emit(p, self._read_file(p))
                    except Exception as e:  # noqa: BLE001
                        self.bridge.loaded.emit(p, e)
            threading.Thread(target=work, daemon=True).start()
        self._load_q.put(path)

    def _read_file(self, path):
        """Worker thread: the objects in a file, and the display faces of its scans (the slow part)."""
        ext = path.suffix.lower()
        if ext == ".pij":
            scans = pf.read_pij_scans(path)
            objs = []
            for k, P in enumerate(scans):
                name = path.stem + (f" #{k + 1}" if len(scans) > 1 else "")
                objs.append(Obj(name, cloud=pf.to_grid(P, name),
                                info=f"Dr.PICZA3 のファイル {path.name}（{k + 1}/{len(scans)}）"))
            kind = "scan"
        elif ext in (".stl", ".obj") or (ext == ".ply" and self._ply_has_faces(path)):
            import trimesh
            objs, kind = [Obj(path.stem, mesh=trimesh.load(path, force="mesh"), info=f"ファイル {path.name}")], "mesh"
        else:
            objs, kind = [Obj(path.stem, cloud=pf.load(path, self._neg_on_load), info=f"ファイル {path.name}")], "scan"
        faces = {(o.uid, id(o.cloud)): pm.grid_faces(o.cloud) for o in objs if o.cloud is not None}
        return objs, faces, kind

    def on_loaded(self, path, r):
        self.loading -= 1
        if isinstance(r, Exception):
            self.statusBar().showMessage(f"開けませんでした：{path.name}（{r}）", 12000)
            self._loading_text()
            return
        objs, faces, kind = r
        first = not self.doc.objs
        was_dirty = self.doc.dirty
        for o in objs:
            self.doc.add(o, f"{o.name} を開く")
        self.doc.dirty = was_dirty             # opening a file is not an unsaved change
        self._faces.update(faces)
        if kind == "mesh":
            self.view_kind = "mesh"
            self.acts["ポリゴンメッシュ"].setChecked(True)
        self.after_edit(f"開きました：{path.name}", keep_view=not first)
        self._loading_text()

    def _loading_text(self):
        if self.loading:
            self.lbl_now.setText(f"読み込み中…（あと {self.loading} 件）")
        elif self.lbl_now.text().startswith("読み込み中"):
            self.lbl_now.setText("")

    @staticmethod
    def _ply_has_faces(path):
        with open(path, "rb") as f:
            head = f.read(2048).decode("latin-1")
        m = re.search(r"element face (\d+)", head)
        return bool(m and int(m.group(1)) > 0)

    def save_as(self):
        o = self.doc.cur
        if o is None or o.cloud is None:
            self.statusBar().showMessage("保存するスキャンを、スキャンリストで選んでください", 6000)
            return
        path, _ = QFileDialog.getSaveFileName(self, "名前を付けて保存", str(ROOT / "scans" / f"{o.name}.ply"), "点群 (*.ply)")
        if path:
            pf.save(o.cloud, path)
            self.doc.dirty = False
            self.after_edit(f"保存しました：{pathlib.Path(path).name}")

    # ------------------------------------------------------------ export (visible data, selection only if any)
    def _export_geometry(self):
        import trimesh
        meshes, points = [], []
        for i, o in self.doc.visible():
            mask = self.sel.get(o.uid)
            if self.view_kind == "mesh" and o.mesh is not None:
                m = o.mesh
                if mask is not None:
                    keep = mask[m.faces].all(1)
                    m = m.submesh([np.where(keep)[0]], append=True) if keep.any() else None
                if m is not None:
                    meshes.append(m); points.append(np.asarray(m.vertices))
            elif self.view_kind == "scan" and o.cloud is not None:
                c = o.cloud
                if mask is not None:
                    c = pf.Cloud(np.where(mask, c.G, np.nan), c.dz, c.step, c.name)
                meshes.append(pm.scan_as_mesh(c))
                P = pm.grid_xyz(c).reshape(-1, 3)
                points.append(P[~np.isnan(P).any(1)])
        mesh = trimesh.util.concatenate(meshes) if meshes else None
        P = np.concatenate(points) if points else np.zeros((0, 3))
        return mesh, P

    def export(self, kind):
        mesh, P = self._export_geometry()
        if not len(P):
            self.statusBar().showMessage("書き出すデータがありません（表示しているデータが対象です）", 6000)
            return
        name = self.doc.cur.name if self.doc.cur else "export"
        path = None
        if kind == "stl":
            fmt = ask_format(self, "ファイル形式", [("bin", "バイナリ（容量が小さい。ふつうはこちら）"), ("text", "テキスト")])
            if not fmt:
                return
            path, _ = QFileDialog.getSaveFileName(self, "STL に書き出す", str(ROOT / "scans" / f"{name}.stl"), "STL (*.stl)")
            if path:
                pm.export_stl(mesh, path, binary=(fmt == "bin"))
        elif kind == "dxf":
            path, _ = QFileDialog.getSaveFileName(self, "DXF に書き出す", str(ROOT / "scans" / f"{name}.dxf"), "DXF (*.dxf)")
            if path:
                pm.export_dxf(mesh, path)
        elif kind == "points":
            sep = ask_format(self, "区切り文字", [("comma", "カンマ"), ("space", "スペース"), ("tab", "タブ")])
            if not sep:
                return
            path, _ = QFileDialog.getSaveFileName(self, "点群を書き出す", str(ROOT / "scans" / f"{name}.txt"), "テキスト (*.txt *.csv)")
            if path:
                pm.export_points(P, path, sep)
        else:
            path, _ = QFileDialog.getSaveFileName(self, "PLY に書き出す", str(ROOT / "scans" / f"{name}.ply"), "PLY (*.ply)")
            if path:
                write_ply(pathlib.Path(path), P.tolist())
        if path:
            what = "選んだ範囲" if self.sel else "表示しているデータ"
            self.statusBar().showMessage(f"{what}を書き出しました：{pathlib.Path(path).name}（点 {len(P):,}）", 8000)

    # ------------------------------------------------------------ edit commands
    def _targets(self, need="cloud"):
        out = [(i, o) for i, o in self.doc.visible() if getattr(o, need) is not None]
        if not out:
            self.statusBar().showMessage("対象のデータがありません（スキャンリストで表示しているものが対象です）", 6000)
        return out

    def undo(self):
        what = self.doc.undo()
        self.after_edit(f"元に戻しました：{what}" if what else "元に戻せるものはありません")

    def redo(self):
        what = self.doc.redo()
        self.after_edit(f"やり直しました：{what}" if what else "やり直せるものはありません")

    def make_mesh(self):
        tg = self._targets("cloud")
        if not tg:
            return
        d = MeshDialog(self)
        if d.exec() != QDialog.Accepted:
            return
        gap, detail, solid = d.values()
        self.statusBar().showMessage("ポリゴンメッシュを作っています…")

        def work():
            out = {}
            for i, o in tg:
                m, rep = pm.make_mesh(o.cloud, gap, detail, solid,
                                      progress=lambda s, n=o.name: self.bridge.message.emit(f"{n}：{s}"))
                out[i] = (o.changed(mesh=m), rep)
            return {"kind": "mesh", "out": out, "solid": solid}
        self._run(work, doing="ポリゴンメッシュを作っています…")

    def delete_mesh(self):
        tg = self._targets("mesh")
        if tg:
            self.doc.replace_many({i: o.changed(mesh=None) for i, o in tg}, "ポリゴンメッシュを削除")
            self.view_kind = "scan"
            self.acts["スキャンデータ"].setChecked(True)
            self.after_edit("ポリゴンメッシュを削除しました")

    def remove_noise(self):
        tg = self._targets("cloud")
        if not tg:
            return
        new = {}
        for i, o in tg:
            out, rep = pm.remove_noise(o.cloud)
            mask = self.sel.get(o.uid)
            if mask is not None and mask.shape == o.cloud.G.shape:
                out = pf.Cloud(np.where(mask, out.G, o.cloud.G), out.dz, out.step, out.name)
            new[i] = o.changed(cloud=out)
        before = sum(pf.roughness(o.cloud) or 0 for _, o in tg) / len(tg)
        after = sum(pf.roughness(n.cloud) or 0 for n in new.values()) / len(new)
        part = "選んだ範囲の" if self.sel else ""
        self.doc.replace_many(new, "ノイズ除去")
        self.after_edit(f"{part}ノイズを除去しました（ざらつき {before:.3f} → {after:.3f} mm）")

    def transform(self, kind):
        tg = [(i, o) for i, o in self.doc.visible()]
        if not tg:
            return
        fc = pm.invert if kind == "invert" else pm.mirror
        fm = pm.invert_mesh if kind == "invert" else pm.mirror_mesh
        new = {i: o.changed(cloud=fc(o.cloud) if o.cloud is not None else None,
                            mesh=fm(o.mesh) if o.mesh is not None else None) for i, o in tg}
        label = "凹凸反転" if kind == "invert" else "ミラー"
        self.doc.replace_many(new, label)
        self.after_edit(f"{label}しました")

    def remove_abnormal(self):
        if not self._targets("cloud"):
            return
        d = AbnormalDialog(self)
        if d.exec() != QDialog.Accepted:
            return
        ang, edge = d.values()
        new, gone = {}, 0
        for i, o in self._targets("cloud"):
            c, rep = pm.remove_abnormal_faces(o.cloud, ang, edge)
            new[i] = o.changed(cloud=c)
            gone += rep["points_before"] - rep["points_after"]
        self.doc.replace_many(new, "不正面を除去")
        self.after_edit(f"不正面を除去しました（点 {gone:,} 個が消えました）")

    def open_filters(self):
        if self.doc.cur is None or self.doc.cur.cloud is None:
            self.statusBar().showMessage("フィルターをかけるスキャンを、スキャンリストで選んでください", 6000)
            return
        if not hasattr(self, "filter_dialog"):
            self.filter_dialog = FilterDialog(self)
        self.filter_dialog.rebuild()
        self.filter_dialog.show(); self.filter_dialog.raise_(); self.filter_dialog.activateWindow()

    def open_bad_faces(self):
        if self.doc.cur is None or self.doc.cur.cloud is None:
            self.statusBar().showMessage("調べるスキャンを、スキャンリストで選んでください", 6000)
            return
        if not hasattr(self, "bad_faces_dialog"):
            self.bad_faces_dialog = BadFacesDialog(self)
        d = self.bad_faces_dialog
        d.refresh(); d.show(); d.raise_(); d.activateWindow()

    def merge_scans(self):
        """The visible scans -> one new object; the current one is the reference."""
        if self.busy:
            return
        objs = [o for _, o in self.doc.visible() if o.cloud is not None]
        if len(objs) < 2:
            self.statusBar().showMessage("重ねるスキャンを、スキャンリストで 2 つ以上表示してください", 8000)
            return
        if self.doc.cur in objs:
            objs.sort(key=lambda o: o is not self.doc.cur)
        self._run(lambda: self._merged(objs), doing="スキャンを重ねています…")

    @staticmethod
    def _merged(objs, band=mg.BAND_DEG, evidence=0.25):
        name = f"{objs[0].name} ＋{len(objs) - 1}"
        cloud, rep = mg.merge([o.cloud for o in objs], band, evidence, name=name)
        return {"kind": "merge", "from": objs, "cloud": cloud, "rep": rep}

    def merge_solid(self):
        """The visible scans -> one solid with both sides of thin parts, that remembers what it came from."""
        if self.busy:
            return
        objs = [o for _, o in self.doc.visible() if o.cloud is not None]
        if not objs:
            self.statusBar().showMessage("重ねるスキャンを、スキャンリストで表示してください", 8000)
            return
        objs.sort(key=lambda o: (bool(o.cloud.faces), o is not self.doc.cur))      # a rotary scan is the reference
        self._run(lambda: self._solid([(o.name, o.cloud) for o in objs], [o.uid for o in objs], self.bridge.message.emit),
                  doing="重ねて立体にしています…")

    @staticmethod
    def _solid(parts, hide=(), say=lambda t: None, band=mg.BAND_DEG, evidence=0.25):
        names, seen = [], {}
        for n, _ in parts:                     # the reasons go by name: no two alike
            seen[n] = seen.get(n, 0) + 1
            names.append(n if seen[n] == 1 else f"{n} ({seen[n]})")
        say(f"{len(parts)} 件を重ねています…")
        Q, M, rep = mg.merge_points([c for _, c in parts], band, evidence, trace=True)
        say("ポリゴンメッシュを作っています…")
        mesh = mg.mesh_points(Q, M, depth=9)
        say("選んだ理由をまとめています…")
        trace = rep.pop("trace")
        patches, of = ph.explain(Q, M, trace, names)
        parts = tuple(zip(names, (c for _, c in parts)))
        return {"kind": "solid", "hide": hide, "rep": rep, "obj": Obj(
            f"立体：{names[0]}" + (f" ＋{len(parts) - 1}" if len(parts) > 1 else ""), mesh=mesh, parts=parts,
            why=Why(patches, Q, of, tuple(names), trace), info="重ねたスキャン：" + "、".join(names))}

    def open_solid_dialog(self, attr, cls):
        o = self.doc.cur
        if o is None or o.mesh is None or not o.parts:
            self.statusBar().showMessage("先に、もとのスキャンを表示して「編集 → 重ねて立体にする」。できた立体を選んで開きます", 10000)
            return
        for other in ("holes_dialog", "why_dialog"):       # one at a time: both draw marks in the view
            if other != attr and hasattr(self, other):
                getattr(self, other).close()
        if not o.visible:
            self.doc.set_visible(self.doc.current, True); self.scanlist.refresh()
        if self.view_kind != "mesh":
            self.set_kind("mesh")
        if not hasattr(self, attr):
            setattr(self, attr, cls(self))
        d = getattr(self, attr)
        d.refresh(); d.show(); d.raise_(); d.activateWindow()

    def pick_surface(self, mesh, x, y):
        """The point of a mesh in front under a pixel, or None."""
        V, N = np.asarray(mesh.vertices), np.asarray(mesh.vertex_normals)
        S = self.view3d.project(V)
        eye = self.view3d.cameraPosition(); eye = np.array([eye.x(), eye.y(), eye.z()])
        near = np.where(np.hypot(S[:, 0] - x, S[:, 1] - y) < 8)[0]
        near = near[((eye - V[near]) * N[near]).sum(1) > 0]
        return V[near[np.argmin(((V[near] - eye) ** 2).sum(1))]] if len(near) else None

    # ------------------------------------------------------------ view
    def set_mode(self, mode):
        self.view3d.mode = mode
        for n, k, _ in MODES:
            self.acts[n].setChecked(k == mode)
        self.refresh_view()

    def set_kind(self, kind):
        self.view_kind = kind
        self.acts["スキャンデータ" if kind == "scan" else "ポリゴンメッシュ"].setChecked(True)
        self.sel = {}
        self.refresh_view()

    def toggle_edges(self):
        self.view3d.show_edges = not self.view3d.show_edges
        self.acts["エッジ"].setChecked(self.view3d.show_edges)
        self.refresh_view()

    def toggle_ortho(self):
        self.view3d.set_ortho(not self.view3d.ortho)
        self.acts["平行投影"].setChecked(self.view3d.ortho)
        self.statusBar().showMessage("平行投影にしました" if self.view3d.ortho else "遠近（パース）にしました", 3000)

    def open_options(self):
        d = OptionsDialog(self.view3d)
        if d.exec() == QDialog.Accepted:
            d.apply()
            self.refresh_view()

    def choose_tool(self, tool):
        self.view3d.set_tool(tool)
        for n, k, _ in TOOLS:
            self.acts[n].setChecked(k == tool)
        if tool == "measure":
            if self.coord is None:
                self.coord = CoordWindow(self)
                self.coord.finished.connect(lambda *_: self.choose_tool("rotate"))
            self.coord.show(); self.coord.raise_()
        else:
            self.view3d.measure = []
            if self.coord is not None and self.coord.isVisible():
                self.coord.hide()
        tips = {"rect": "ドラッグで四角く選ぶ。Shift で追加、右クリックで解除",
                "ellipse": "ドラッグで楕円に選ぶ。Shift で追加、右クリックで解除",
                "polygon": "クリックで角を置き、ダブルクリックで閉じる。Shift で追加、右クリックで解除",
                "measure": "立体の上をクリックして点を選ぶ（座標１ → 座標２）"}
        if tool in tips:
            self.statusBar().showMessage(tips[tool], 10000)

    # ------------------------------------------------------------ selection
    def on_select(self, shape, geom, additive):
        if hasattr(self, "holes_dialog") and self.holes_dialog.isVisible():
            self.holes_dialog.drawn(shape, geom)
            return
        if not additive:
            self.sel = {}
        for e in self.entries:
            S = self.view3d.project(e["P"])
            hit = inside(shape, geom, S)
            o = self.doc.objs[e["i"]]
            if self.view_kind == "mesh":
                mask = np.zeros(len(e["V"]), bool); mask[e["idx"][hit]] = True
            else:
                mask = np.zeros(o.cloud.G.size, bool); mask[e["idx"][hit]] = True
                mask = mask.reshape(o.cloud.G.shape)
            if o.uid in self.sel:
                mask |= self.sel[o.uid]
            if mask.any():
                self.sel[o.uid] = mask
        self.refresh_view()
        self.statusBar().showMessage("選びました。Del で消す。エクスポートとノイズ除去も、選んだ範囲だけにかかります", 8000)

    def clear_selection(self):
        self.sel = {}
        self.refresh_view()

    def delete_selection(self):
        if not self.sel:
            self.statusBar().showMessage("消す範囲を、選択ツールで先に選んでください", 6000)
            return
        new, n = {}, 0
        for i, o in enumerate(self.doc.objs):
            mask = self.sel.get(o.uid)
            if mask is None:
                continue
            if self.view_kind == "mesh" and o.mesh is not None:
                keep = ~mask[o.mesh.faces].any(1)
                m = o.mesh.submesh([np.where(keep)[0]], append=True) if keep.any() else None
                new[i] = o.changed(mesh=m); n += int(mask.sum())
            elif o.cloud is not None:
                G = o.cloud.G.copy(); G[mask] = np.nan
                new[i] = o.changed(cloud=pf.Cloud(G, o.cloud.dz, o.cloud.step, o.cloud.name)); n += int(mask.sum())
        self.doc.replace_many(new, "選んだ点を削除")
        self.after_edit(f"選んだ点 {n:,} 個を消しました（元に戻す：Ctrl+Z）")

    # ------------------------------------------------------------ 座標値と距離
    def _nearest(self, x, y, radius=15):
        best = None
        for e in self.entries:
            S = self.view3d.project(e["P"])
            d = np.hypot(S[:, 0] - x, S[:, 1] - y)
            if np.all(np.isnan(d)):
                continue
            k = int(np.nanargmin(d))
            if d[k] <= radius and (best is None or d[k] < best[0]):
                best = (d[k], e["P"][k])
        return None if best is None else best[1]

    def on_pick(self, x, y):
        p = self._nearest(x, y)
        if p is not None and self.coord is not None:
            self.coord.pick(p)

    def on_hover(self, x, y):
        self._hover_at = (x, y)
        if not self.hover_timer.isActive():
            self.hover_timer.start()

    def _hover_now(self):
        if self._hover_at and self.coord is not None:
            self.coord.hover(self._nearest(*self._hover_at, radius=25))

    # ------------------------------------------------------------ scanning (unchanged in substance)
    def scan_hint(self):
        if self.busy:
            return "スキャン中です。止めるには「中止」。"
        h, pa, pz = self.dialog.settings_units() if hasattr(self, "dialog") else (1, 5, 5)
        if 1800 % pa:
            return "角度のピッチが 1 周を割り切れないので、まだ始められません。"
        return "台の上に測るものを置いたら「スキャンを始める」。実機が動きます。"

    def set_busy(self, busy):
        self.busy = busy
        if not hasattr(self, "dialog"):
            return
        h, pa, pz = self.dialog.settings_units()
        can_scan = not busy and 1800 % pa == 0
        self.dialog.set_busy(busy and self.scanning, can_scan)
        self.acts["中止"].setEnabled(busy and self.scanning)
        self.acts["状態を確認"].setEnabled(not busy)
        self.b_scan.setEnabled(not busy)

    def log(self, text):
        self.dialog.logbox.appendPlainText(text)
        self.statusBar().showMessage(text, 8000)

    def open_dialog(self):
        self.dialog.show(); self.dialog.raise_(); self.dialog.activateWindow()

    def _run(self, work, scanning=False, doing=""):
        self.scanning = scanning
        self.set_busy(True)
        if doing:
            self.lbl_now.setText(doing)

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
        log.listeners.append(self.monitor.feed)
        log.write("open", port=self.port, label=tag)
        return stamp, cap, log, LPX(self.port, log)

    def open_monitor(self):
        self.monitor.show(); self.monitor.raise_(); self.monitor.activateWindow()

    def open_port_settings(self):
        if self.busy:
            self.statusBar().showMessage("スキャナーとやりとりしている間は、ポートを変えられません", 6000)
            return
        d = PortDialog(self, self.port)
        if d.exec() == QDialog.Accepted:
            was = load_negative()
            p = d.apply()
            if p and p != self.port:
                self.port = p
                self.lbl_port.setText(p)
                self.log(f"通信ポートを {p} にしました")
            if load_negative() != was:
                self.log("軸の向こう側の点（負の半径）を" + ("使います" if load_negative() else "使いません（今までどおり）")
                         + "。これから取るスキャンと開くファイルから変わります")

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
        if self.dialog.is_plane():
            return self.do_plane_scan()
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
        self.live, self.live_info, self.live_kind = [], (n_rings, h * 0.2, pz * 0.2), "scan"
        self.view3d.clear_live()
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

        neg = load_negative()

        def on_ring(i, start, vals):        # scanner thread -> main thread
            self.bridge.ring.emit(i, np.asarray(ring_points(i, start, vals, pa, pz, neg), np.float32).reshape(-1, 3))

        def work():
            stamp, cap, log, lpx = self._open("scan")
            try:
                header, rings = rotary_scan(lpx, h, pa, pz, progress=progress,
                                            should_stop=self.stop_flag.is_set, on_ring=on_ring)
            finally:
                lpx.close(); log.close()
            pts = rings_to_points(rings, pa, pz, neg)
            out = ROOT / "scans" / f"{stamp}_rotary.ply"
            out.parent.mkdir(exist_ok=True)
            pf.save(pf.from_rings(rings, pa, pz, neg), out)      # with the laser direction of every point
            return {"kind": "scan", "ply": out, "pts": pts, "rings": len(rings), "stamp": stamp,
                    "cond": f"回転スキャン：高さ 0〜{h * 0.2:.1f} mm、角度 {pa * 0.2:g}°・高さ {pz * 0.2:g} mm ごと",
                    "stopped": self.stop_flag.is_set(), "log": cap,
                    # with negative radii the grid comes from the rings (each value at its own laser angle)
                    "cloud": pf.from_rings(rings, pa, pz, True) if neg else None}
        self._run(work, scanning=True, doing="スキャン中…")

    def do_plane_scan(self):
        """Dr.PICZA3's 平面スキャン: the table stops at each face's angle and the sensor climbs."""
        w, px, h, pz, angles = self.dialog.plane_settings()
        n_rows, per_row, n_packets, sec = plane_estimate(h, w, px, pz, len(angles))
        if QMessageBox.question(
                self.dialog, "平面スキャン",
                f"台の上に測るものを置きましたか？\n\n幅 {self.dialog.width_mm.value():.0f} mm、高さ 0〜{h * 0.2:.1f} mm、"
                f"横 {px * 25.4 / 160:.2f} mm・高さ {pz * 0.2:.1f} mm ごと\n"
                f"{len(angles)} 面（台 {'、'.join(f'{a * 0.2:g}°' for a in angles)}）、{fmt_time(sec)}。実機が動きます。",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes) != QMessageBox.Yes:
            return
        self.stop_flag.clear()
        self.live, self.live_info, self.live_kind = [], (n_rows * len(angles), h * 0.2, pz * 0.2), "plane"
        self.view3d.clear_live()
        total = n_packets * len(angles)
        self.dialog.bar.setRange(0, total); self.dialog.bar.setValue(0)
        self.log(f"平面スキャンを始めます：{len(angles)} 面、1 面 {n_rows} 行・{n_packets} パケット")
        msg = self.bridge.message

        def progress(text):
            m = re.match(r"face (\d+): packet (\d+)/(\d+)\s+(\d+)s\s+\(~(\d+)s left\)", text)
            if m:
                f, i, n, el, left = map(int, m.groups())
                self.bridge.progress.emit((f - 1) * n + i, total)
            else:
                msg.emit(text)

        def on_row(f, i, start, vals):
            pts = plane_points(angles[f], [(start, vals)], px, pz)
            P = np.asarray(pts, np.float32).reshape(-1, 3)
            P[:, 2] += i * pz * 25.4 / 127           # plane_points numbered this single row 0
            self.bridge.ring.emit(i, P)

        def work():
            stamp, cap, log, lpx = self._open("plane")
            try:
                faces = plane_scan(lpx, w, h, px, pz, angles, progress=progress,
                                   should_stop=self.stop_flag.is_set, on_row=on_row)
            finally:
                lpx.close(); log.close()
            pts = []
            for a, _, rows in faces:
                pts += plane_points(a, rows, px, pz)
            out = ROOT / "scans" / f"{stamp}_plane.ply"
            out.parent.mkdir(exist_ok=True)
            cloud = mg.plane_cloud(mg.faces_from_scan(faces, px, pz)) if pts else None
            if cloud is not None:
                pf.save(cloud, out)            # points with their laser direction; the faces next to the PLY
            else:
                write_ply(out, pts)
            return {"kind": "scan", "ply": out, "pts": pts, "rings": sum(len(r) for _, _, r in faces),
                    "unit": "行", "stamp": stamp,
                    "cond": (f"平面スキャン：{len(faces)} 面、幅 {2 * w * 25.4 / 160:.0f} mm、高さ 0〜{h * 0.2:.1f} mm、"
                             f"横 {px * 25.4 / 160:.2f} mm・高さ {pz * 0.2:g} mm ごと"),
                    "stopped": self.stop_flag.is_set(), "log": cap, "cloud": cloud}
        self._run(work, scanning=True, doing="平面スキャン中…")

    def do_rescan(self, src, scans, band, evidence):
        """Take the planned scans, add each to the scan list, and lay them all on src. True once started."""
        if self.busy or not scans:
            return False
        if QMessageBox.question(
                self, "撮り直して重ねる",
                f"「{src.name}」を撮ったときから、物を動かしていませんか？\n動かしていると、うまく重なりません。\n\n"
                + "\n".join(mg.describe(s) for s in scans) + "\n\n実機が動きます。",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes) != QMessageBox.Yes:
            return False
        self.stop_flag.clear()
        rows = [-(-(u["height"] - u["bottom"]) // u["pz"]) + 1 for u in map(mg.scan_units, scans)]
        self.live, self.live_info, self.live_kind = [], (sum(rows), 0.0, scans[0]["z_pitch_mm"]), "plane"
        self.view3d.clear_live()
        self.dialog.bar.setRange(0, sum(rows)); self.dialog.bar.setValue(0)
        msg, neg = self.bridge.message, load_negative()

        def work():
            stamp, cap, log, lpx = self._open("rescan")
            new = []
            try:
                for k, s in enumerate(scans):
                    if self.stop_flag.is_set():
                        break
                    msg.emit(f"撮り直し {k + 1}/{len(scans)}　{mg.describe(s)}")
                    done = sum(rows[:k])

                    def on_points(i, P, done=done):
                        self.bridge.ring.emit(i, P)
                        self.bridge.progress.emit(done + i + 1, sum(rows))
                    c = mg.run_scan(lpx, s, lambda t: None if "packet " in t else msg.emit(t),
                                    self.stop_flag.is_set, on_points, neg)
                    if c is None:
                        continue
                    c.name = f"撮り直し {stamp[9:11]}:{stamp[11:13]} #{k + 1}"
                    pf.save(c, ROOT / "scans" / f"{stamp}_rescan{k + 1}.ply")
                    new.append(Obj(c.name, cloud=c, info=mg.describe(s), visible=False))
            finally:
                lpx.close(); log.close()
            if not new:
                raise RuntimeError("撮り直しでは何も見えませんでした")
            if src.parts:                      # a solid is made again from all its scans
                r = self._solid(list(src.parts) + [(o.name, o.cloud) for o in new], [src.uid], msg.emit, band, evidence)
            else:
                r = self._merged([src] + new, band, evidence)
            r["new"], r["stopped"] = new, self.stop_flag.is_set()
            return r
        self._run(work, scanning=True, doing="撮り直し中…")
        return True

    def do_preview(self):
        """Dr.PICZA3's プレビュー: a coarse scan of the whole height that stops above the object."""
        if self.busy:
            return
        if QMessageBox.question(
                self.dialog, "プレビュー",
                "台の上に測るものを置きましたか？\n\n粗いスキャン（1.8°・8 mm ごと）で形と高さを見ます。"
                "物の上を過ぎると自動で止まります（高さ 120 mm の物で 1 分半ほど）。実機が動きます。",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Yes) != QMessageBox.Yes:
            return
        pa, pz = PREVIEW_PITCH
        self.stop_flag.clear()
        self.live, self.live_info, self.live_kind = [], (52, 406.4, pz * 0.2), "preview"
        self.view3d.clear_live()
        self.dialog.clear_preview()
        self.dialog.bar.setRange(0, 0)               # unknown length: it stops at the object's top
        self.log("プレビューを始めます")
        msg = self.bridge.message

        neg = load_negative()

        def on_ring(i, start, vals):
            self.bridge.ring.emit(i, np.asarray(ring_points(i, start, vals, pa, pz, neg), np.float32).reshape(-1, 3))

        def work():
            stamp, cap, log, lpx = self._open("preview")
            try:
                rings, top = preview_scan(lpx, progress=lambda t: None if t.startswith("packet ") else msg.emit(t),
                                          should_stop=self.stop_flag.is_set, on_ring=on_ring)
            finally:
                lpx.close(); log.close()
            return {"kind": "preview", "top": top, "rings": len(rings), "stopped": self.stop_flag.is_set(),
                    "log": cap}
        self._run(work, scanning=True, doing="プレビュー中…")

    def do_stop(self):
        if self.busy:
            self.stop_flag.set()
            self.log("中止します（今のパケットを受け取ったら ESC C を送ります）…")

    def on_progress(self, i, n):
        self.dialog.bar.setRange(0, n); self.dialog.bar.setValue(i)
        self.lbl_now.setText(f"スキャン中 {i * 100 // n}%" + self._live_text())

    def _live_text(self):
        if not self.live or not self.live_info:
            return ""
        unit = "行" if self.live_kind == "plane" else "周"
        rings = f"{len(self.live)} 周" if self.live_kind == "preview" else f"{len(self.live)}/{self.live_info[0]} {unit}"
        return f"　{rings}・{sum(len(p) for p in self.live):,} 点"

    def on_ring(self, i, pts):
        """A ring has arrived: show everything received so far, the new ring in green."""
        if not self.scanning:
            return
        self.live.append(pts)
        first = len(self.live) == 1 and not self.doc.objs
        preview = self.live_kind == "preview"
        self.view3d.set_live(np.vstack(self.live), newest=pts,
                             frame=(150.0 if preview else self.live_info[1],) if first else None)
        if preview:
            self.dialog.add_preview_points(pts)
        z = i * self.live_info[2]
        self.lbl_now.setText(f"{'プレビュー' if preview else 'スキャン'}中　高さ {z:.1f} mm" + self._live_text())

    def on_finished(self, r):
        self.set_busy(False)
        self.scanning = False
        self.lbl_now.setText("")
        if self.dialog.bar.maximum() == 0:     # the preview's busy bar: stop the animation
            self.dialog.bar.setRange(0, 1); self.dialog.bar.setValue(1)
        if not (isinstance(r, dict) and r.get("kind") == "preview"):
            self.view3d.clear_live()           # a preview stays on screen until the next scan
        self.live, self.live_info = [], None
        if isinstance(r, dict) and r.get("kind") == "preview":
            self.dialog.preview_done(r["top"], PREVIEW_PITCH[1] * 0.2)
            self.log("プレビューを中止しました" if r["stopped"] else
                     (f"プレビューが終わりました：物のてっぺんは {r['top']:.0f} mm あたり" if r["top"] is not None
                      else "プレビューが終わりました：何も見えませんでした"))
            return
        if isinstance(r, Exception):
            self.log(f"うまくいきませんでした：{r}")
            self.statusBar().showMessage(f"うまくいきませんでした：{r}", 15000)
            return
        if r["kind"] == "status":
            self.log(f"{r['ident']}　状態 {r['status']}（{'待機' if r['status'] == 0 else '待機ではない'}）")
        elif r["kind"] == "merge":
            for o in r.get("new", []):
                self.doc.add(o, "撮り直し")
            rep, c = r["rep"], r["cloud"]
            for i, o in list(enumerate(self.doc.objs)):      # show the result, not what went into it
                if any(o.uid == s.uid for s in r["from"]):
                    self.doc.set_visible(i, False)
            self.doc.add(Obj(c.name, cloud=c, info="重ねたスキャン：" + "、".join(o.name for o in r["from"])), "スキャンを重ねる")
            self.view_kind = "scan"
            self.acts["スキャンデータ"].setChecked(True)
            off = [a["why"] for a in rep["alignment"] if not a["used"]]
            self.log(f"{len(r['from'])} 件を重ねました：{rep['points']:,} 点"
                     + ("（途中で中止した分まで）" if r.get("stopped") else "")
                     + (f"。位置合わせなしで重ねたもの {len(off)} 件（{off[0]}）" if off else ""))
            self.after_edit(f"重ねました：{c.name}")
        elif r["kind"] == "solid":
            for o in r.get("new", []):
                self.doc.add(o, "撮り足し")
            for i, o in list(enumerate(self.doc.objs)):
                if o.uid in r["hide"]:
                    self.doc.set_visible(i, False)
            first, o = not any(x.visible for x in self.doc.objs), r["obj"]
            self.doc.add(o, "重ねて立体にする")
            self.view_kind = "mesh"
            self.acts["ポリゴンメッシュ"].setChecked(True)
            off = [a["why"] for a in r["rep"]["alignment"] if not a["used"]]
            self.log(f"{len(o.parts)} 件を重ねて立体にしました：{len(o.mesh.faces):,} 面"
                     + ("（途中で中止した分まで）" if r.get("stopped") else "")
                     + (f"。位置合わせなしで重ねたもの {len(off)} 件（{off[0]}）" if off else ""))
            self.after_edit("立体ができました。穴を撮り足すのは F10 キー、選んだ理由は F11 キー", keep_view=not first)
        elif r["kind"] == "mesh":
            new = {i: o for i, (o, rep) in r["out"].items()}
            self.doc.replace_many(new, "ポリゴンメッシュを生成")
            self.view_kind = "mesh"
            self.acts["ポリゴンメッシュ"].setChecked(True)
            faces = sum(rep["faces"] for o, rep in r["out"].values())
            closed = all(rep["watertight"] for o, rep in r["out"].values())
            self.after_edit(f"ポリゴンメッシュを作りました（{faces:,} 面" + ("、閉じた立体" if r["solid"] and closed else "") + "）")
        else:
            self.log(f"{'中止しました' if r['stopped'] else 'スキャンが終わりました'}："
                     f"{r['rings']} {r.get('unit', '周')}、{len(r['pts']):,} 点　保存：{r['ply'].name}")
            if len(r["pts"]):
                name = f"スキャン {r['stamp'][9:11]}:{r['stamp'][11:13]}:{r['stamp'][13:15]}"
                first = not self.doc.objs
                cloud = r["cloud"] if r.get("cloud") is not None else pf.to_grid(r["pts"], name)
                cloud.name = name
                self.doc.add(Obj(name, cloud=cloud, info=r["cond"]), "スキャン")
                self.view_kind = "scan"
                self.acts["スキャンデータ"].setChecked(True)
                self.after_edit(f"スキャンをスキャンリストに加えました：{name}", keep_view=not first)

    def closeEvent(self, e):
        if self.busy:
            QMessageBox.information(self, "PICZA先生", "処理中は閉じられません。スキャンなら先に「中止」を押してください。")
            e.ignore()
            return
        if self.doc.dirty and QMessageBox.question(self, "PICZA先生", "保存していない変更があります。閉じますか？") != QMessageBox.Yes:
            e.ignore()
            return
        self._autosave_on = False              # closed on purpose: nothing to bring back next time
        with self._saving:
            self.autosave_path.unlink(missing_ok=True)
        e.accept()


def main():
    app = create_app("picza-sensei", extra_css=extra_css)
    win = Main(app)
    app.seiton_apply()
    win.show()
    for p in sys.argv[1:]:
        win.load(p)
    QTimer.singleShot(0, win.offer_restore)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
