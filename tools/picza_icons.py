#!/usr/bin/env python3
"""Toolbar icons of the user's installed Dr.PICZA3, read at run time.

The icons belong to Roland DG. They are read from DrPICZA.exe on this
computer each time the GUI starts and are never written to disk or put in
the repository. Without DrPICZA.exe the GUI falls back to text buttons.

Resources (found 2026-12-16): toolbars 200 / 201 / 214 are strips of 18 x 19
icons on a (192, 192, 192) background, in the order of the RT_TOOLBAR
resource of the same id; bitmaps 189 / 190 / 202 are the green SCAN button
(normal / pressed / disabled, 76 x 25) and 203 is its 1-bit mask.
"""
from __future__ import annotations

import ctypes
import os
import struct
import sys
from ctypes import wintypes as W

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap

DEFAULT_EXE = r"C:\Program Files (x86)\Dr.PICZA3\Program\DrPICZA.exe"
RT_BITMAP, RT_TOOLBAR = 2, 241
KEY = QColor(192, 192, 192)

# command ids of Dr.PICZA3 (from its menu resource)
CMD = {
    "new": 57600, "open": 57601, "save": 57603, "undo": 57643, "redo": 57644,
    "export": 33000, "scan_dialog": 32867, "rescan": 33100,
    "polygon": 32876, "noise": 32810, "invert": 32788, "mirror": 32789, "bad_faces": 32778,
    "select_rect": 32796, "select_ellipse": 32797, "select_polygon": 32798,
    "show_scan": 32874, "show_mesh": 32875, "rotate": 32790, "move": 32791, "zoom": 32792,
    "fit": 32855, "points": 32820, "wireframe": 32821, "hidden_lines": 32822,
    "rendering": 32823, "distance": 32793, "edges": 32781,
}


class _Res:
    def __init__(self, exe: str):
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.LoadLibraryExW.restype = W.HMODULE
        k.LoadLibraryExW.argtypes = [W.LPCWSTR, W.HANDLE, W.DWORD]
        k.FindResourceW.restype = W.HANDLE
        k.FindResourceW.argtypes = [W.HMODULE, W.LPVOID, W.LPVOID]
        k.LoadResource.restype = W.HANDLE
        k.LoadResource.argtypes = [W.HMODULE, W.HANDLE]
        k.LockResource.restype = W.LPVOID
        k.LockResource.argtypes = [W.HANDLE]
        k.SizeofResource.restype = W.DWORD
        k.SizeofResource.argtypes = [W.HMODULE, W.HANDLE]
        k.FreeLibrary.argtypes = [W.HMODULE]
        self.k = k
        # data file only: nothing in DrPICZA.exe runs
        self.h = k.LoadLibraryExW(exe, None, 0x2 | 0x20)
        if not self.h:
            raise OSError(f"cannot read {exe}")

    def raw(self, rtype: int, rid: int) -> bytes:
        r = self.k.FindResourceW(self.h, rid, rtype)
        if not r:
            raise KeyError(rid)
        return ctypes.string_at(self.k.LockResource(self.k.LoadResource(self.h, r)),
                                self.k.SizeofResource(self.h, r))

    def bitmap(self, rid: int) -> QImage:
        b = self.raw(RT_BITMAP, rid)
        hs, w, h, planes, bpp = struct.unpack_from("<IiiHH", b, 0)
        ncol = struct.unpack_from("<I", b, 32)[0] or ((1 << bpp) if bpp <= 8 else 0)
        off = 14 + hs + ncol * 4
        bmp = b"BM" + struct.pack("<IHHI", 14 + len(b), 0, 0, off) + b
        img = QImage.fromData(bmp, "BMP")
        if img.isNull():
            raise ValueError(f"bitmap {rid} did not decode")
        return img.convertToFormat(QImage.Format_ARGB32)

    def close(self):
        self.k.FreeLibrary(self.h)


def _keyed(img: QImage, key: QColor = KEY) -> QImage:
    img = img.copy()
    kr = key.rgb() & 0xFFFFFF
    for y in range(img.height()):
        for x in range(img.width()):
            if img.pixel(x, y) & 0xFFFFFF == kr:
                img.setPixel(x, y, 0)
    return img


def _masked(img: QImage, mask: QImage) -> QImage:
    img = img.copy()
    for y in range(img.height()):
        for x in range(img.width()):
            if mask.pixel(x, y) & 0xFFFFFF:       # white in the mask = outside the button
                img.setPixel(x, y, 0)
    return img


def _icon(img: QImage, disabled: QImage | None = None) -> QIcon:
    """Crisp pixel art at 1x / 2x / 3x (nearest neighbour), so high-DPI screens do not blur it."""
    icon = QIcon()
    for k in (1, 2, 3):
        icon.addPixmap(QPixmap.fromImage(img.scaled(img.width() * k, img.height() * k,
                                                    Qt.IgnoreAspectRatio, Qt.FastTransformation)))
        if disabled is not None:
            icon.addPixmap(QPixmap.fromImage(disabled.scaled(disabled.width() * k, disabled.height() * k,
                                                             Qt.IgnoreAspectRatio, Qt.FastTransformation)),
                           QIcon.Disabled)
    return icon


def load(exe: str | None = None) -> dict:
    """{"tool": {name: QIcon}, "scan": QIcon, "size": (w, h), "scan_size": (w, h)} or {} if unavailable."""
    exe = exe or os.environ.get("DRPICZA_EXE", DEFAULT_EXE)
    if sys.platform != "win32" or not os.path.isfile(exe):
        return {}
    try:
        res = _Res(exe)
    except OSError:
        return {}
    try:
        by_cmd = {}
        size = (18, 19)
        for tb in (200, 201, 214):
            data = res.raw(RT_TOOLBAR, tb)
            _, w, h, n = struct.unpack_from("<HHHH", data, 0)
            ids = [i for i in struct.unpack_from(f"<{n}H", data, 8) if i]   # 0 = separator
            strip = _keyed(res.bitmap(tb))
            size = (w, h)
            for k, cid in enumerate(ids):
                by_cmd[cid] = _icon(strip.copy(k * w, 0, w, h))
        tool = {name: by_cmd[cid] for name, cid in CMD.items() if cid in by_cmd}
        mask = res.bitmap(203)
        scan = _icon(_masked(res.bitmap(189), mask), _masked(res.bitmap(202), mask))
        return {"tool": tool, "scan": scan, "size": size, "scan_size": (76, 25)}
    except (KeyError, ValueError, struct.error):
        return {}
    finally:
        res.close()
