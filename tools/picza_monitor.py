#!/usr/bin/env python3
"""シリアルモニタ: every byte between PICZA先生 and the LPX-250, as it happens.

Green on black, like the rain in The Matrix: what the PC sends in bright green,
what the scanner answers in a darker green, settings changes (baud, open,
close) in white. Fed by CaptureLog.listeners, so it shows exactly what goes to
captures/ — from any thread.
"""
from __future__ import annotations

import collections
import threading

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (QCheckBox, QDialog, QFrame, QHBoxLayout, QLabel, QPlainTextEdit,
                               QPushButton, QVBoxLayout)

BLACK = "#000000"
RAIN = "#00ff41"          # the Matrix code green
DIM = "#008f11"           # its darker shade
DARK = "#003b00"          # darkest, for timestamps
WHITE = "#d8ffd8"

MAX_LINES = 5000
MAX_BYTES_SHOWN = 96      # a 128-byte scan packet would fill the screen


def _fmt(color, bold=False):
    f = QTextCharFormat()
    f.setForeground(QColor(color))
    if bold:
        f.setFontWeight(QFont.Bold)
    return f


class SerialMonitor(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("シリアルモニタ")
        self.setModal(False)
        self.resize(820, 520)
        self._q = collections.deque()
        self._lock = threading.Lock()
        self.paused = False
        self.counts = {"host>dev": 0, "dev>host": 0}

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0); lay.setSpacing(0)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(MAX_LINES)
        self.text.setLineWrapMode(QPlainTextEdit.NoWrap)
        font = QFont("Consolas"); font.setStyleHint(QFont.Monospace); font.setPointSize(10)
        self.text.setFont(font)
        self.text.setStyleSheet(f"QPlainTextEdit {{ background:{BLACK}; color:{RAIN}; border:none;"
                                f" selection-background-color:{DIM}; selection-color:{BLACK}; padding:6px; }}")
        lay.addWidget(self.text, 1)

        bar = QHBoxLayout(); bar.setContentsMargins(8, 4, 8, 4)
        self.hex = QCheckBox("16進"); self.hex.setToolTip("バイトを 16 進で並べる（オフなら文字で）")
        self.pause = QCheckBox("一時停止"); self.pause.setToolTip("止めている間に来たものは、再開したときにまとめて出す")
        self.pause.toggled.connect(self._on_pause)
        self.lbl = QLabel("")
        clear = QPushButton("消す"); clear.clicked.connect(self.text.clear)
        for w in (self.hex, self.pause):
            bar.addWidget(w)
        bar.addStretch(1); bar.addWidget(self.lbl); bar.addWidget(clear)
        footer = QFrame(); footer.setObjectName("foot"); footer.setLayout(bar)
        footer.setStyleSheet(f"QFrame#foot {{ background:{BLACK}; border-top:1px solid {DARK}; }}"
                             f" QLabel, QCheckBox {{ background:{BLACK}; color:{DIM}; }}"
                             f" QPushButton {{ background:{BLACK}; color:{RAIN}; border:1px solid {DIM};"
                             f" padding:2px 10px; }}")
        footer.setMinimumHeight(32)
        lay.addWidget(footer)
        self.setStyleSheet(f"QDialog {{ background:{BLACK}; }}")

        self.f_time = _fmt(DARK)
        self.f_tx = _fmt(RAIN, bold=True)
        self.f_rx = _fmt(DIM)
        self.f_note = _fmt(WHITE)
        self.timer = QTimer(self); self.timer.setInterval(60); self.timer.timeout.connect(self._drain)
        self.timer.start()
        self._line("PICZA先生 シリアルモニタ — wake up, LPX-250...", self.f_note)

    # ------------------------------------------------------------ feeding (any thread)
    def feed(self, rec: dict) -> None:
        """A CaptureLog listener: queue the record, drawn by the GUI thread."""
        with self._lock:
            self._q.append(rec)

    def _on_pause(self, on):
        self.paused = on

    # ------------------------------------------------------------ drawing (GUI thread)
    def _drain(self):
        if self.paused:
            return
        with self._lock:
            recs = list(self._q); self._q.clear()
        if not recs:
            return
        bottom = self.text.verticalScrollBar().value() >= self.text.verticalScrollBar().maximum() - 2
        for r in recs[-MAX_LINES:]:
            self._record(r)
        if bottom:
            self.text.verticalScrollBar().setValue(self.text.verticalScrollBar().maximum())
        self.lbl.setText(f"PC→ {self.counts['host>dev']:,} B　← スキャナー {self.counts['dev>host']:,} B")

    def _record(self, r):
        t = r.get("wall", "")[11:23]
        kind = r.get("kind")
        if kind == "data":
            out = r["dir"] == "host>dev"
            raw = bytes.fromhex(r["hex"])
            self.counts[r["dir"]] += len(raw)
            body = raw[:MAX_BYTES_SHOWN]
            shown = body.hex(" ") if self.hex.isChecked() else r["ascii"][:MAX_BYTES_SHOWN * 4]
            if self.hex.isChecked() and len(raw) > MAX_BYTES_SHOWN:
                shown += f" …(+{len(raw) - MAX_BYTES_SHOWN})"
            elif not self.hex.isChecked() and len(raw) > MAX_BYTES_SHOWN:
                shown = r["ascii"][:MAX_BYTES_SHOWN * 2] + f" …(+{len(raw) - MAX_BYTES_SHOWN} B)"
            self._line(f"{t}  {'PC ▶' if out else '◀ LPX'} [{len(raw):4d}]  {shown}",
                       self.f_tx if out else self.f_rx, t)
        elif kind == "baud":
            self._line(f"{t}  ── {r.get('previous')} → {r.get('device_baud')} bps  ({r.get('cmd', '')})", self.f_note, t)
        elif kind in ("open", "close", "error", "marker"):
            extra = {k: v for k, v in r.items() if k not in ("t", "wall", "kind")}
            self._line(f"{t}  ── {kind} {extra if extra else ''}", self.f_note, t)

    def _line(self, text, fmt, stamp=None):
        cur = self.text.textCursor()
        cur.movePosition(QTextCursor.End)
        if not self.text.document().isEmpty():
            cur.insertBlock()
        if stamp:
            cur.insertText(text[:len(stamp)], self.f_time)
            cur.insertText(text[len(stamp):], fmt)
        else:
            cur.insertText(text, fmt)
