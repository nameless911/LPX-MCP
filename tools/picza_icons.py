#!/usr/bin/env python3
"""Toolbar icons for PICZA先生, drawn as SVG.

Redrawn after Dr.PICZA3's toolbar (the same motifs: yellow folder, blue
arrows, cyan surfaces, red selection frames, the green SCAN pill), but as
vectors, so they stay sharp at any size, and with an "ink" colour that
follows the light / dark theme. Nothing of Dr.PICZA3 is read or copied.

  icon("open", dark=True) -> QIcon
"""
from __future__ import annotations

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

CYAN, CYAN_D = "#22b8cf", "#0e7f92"
RED, BLUE, YELLOW, GREEN, PINK = "#ef4b4b", "#3d8bfd", "#f2c230", "#2fbf55", "#e64fc4"

# Each icon is SVG body on a 24 x 24 grid. {ink} = line colour, {paper} = fill
# that contrasts with the ink, other colours are fixed.
SHAPES = {
    "new": '<path d="M6 3h8l4 4v14H6z" fill="{paper}" stroke="{ink}" stroke-width="1.5" stroke-linejoin="round"/>'
           '<path d="M14 3v4h4" fill="none" stroke="{ink}" stroke-width="1.5" stroke-linejoin="round"/>',
    "open": '<path d="M3 7h6l2 2h9v10H3z" fill="' + YELLOW + '" stroke="{ink}" stroke-width="1.4" stroke-linejoin="round"/>'
            '<path d="M3 19l3-7h17l-3 7z" fill="#ffd95e" stroke="{ink}" stroke-width="1.4" stroke-linejoin="round"/>',
    "save": '<rect x="4" y="4" width="16" height="16" rx="1.5" fill="{paper}" stroke="{ink}" stroke-width="1.5"/>'
            '<rect x="8" y="4" width="8" height="5" fill="{ink}"/><rect x="7" y="13" width="10" height="7" fill="' + BLUE + '" opacity="0.85"/>',
    "undo": '<path d="M9 7H15a5 5 0 0 1 0 10H8" fill="none" stroke="' + BLUE + '" stroke-width="2.2" stroke-linecap="round"/>'
            '<path d="M10 3L5 7l5 4z" fill="' + BLUE + '"/>',
    "redo": '<path d="M15 7H9a5 5 0 0 0 0 10h7" fill="none" stroke="' + BLUE + '" stroke-width="2.2" stroke-linecap="round"/>'
            '<path d="M14 3l5 4-5 4z" fill="' + BLUE + '"/>',
    "export": '<path d="M5 3h9l3 3v15H5z" fill="{paper}" stroke="{ink}" stroke-width="1.4" stroke-linejoin="round"/>'
              '<path d="M10 13h11M17 9l4 4-4 4" fill="none" stroke="' + BLUE + '" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>',
    "scan_dialog": '<path d="M12 12m-1 0a1 1 0 1 1 2 0a3 3 0 1 1-6 0a5 5 0 1 1 10 0a7 7 0 1 1-14 0a9 9 0 1 1 18 0" fill="none" stroke="' + PINK + '" stroke-width="1.8" stroke-linecap="round"/>',
    "polygon": '<path d="M3 18L8 6l6 4 7-5-2 14z" fill="' + CYAN + '" stroke="{ink}" stroke-width="1.2" stroke-linejoin="round"/>'
               '<path d="M8 6l1 12M14 10l-5 8M14 10l5 9M3 18h16" fill="none" stroke="{ink}" stroke-width="1"/>',
    "noise": '<path d="M2 12l2-5 2 8 2-9 2 10 2-7 2 6 2-8 2 9 2-6 2 4" fill="none" stroke="{ink}" stroke-width="1.2" stroke-linejoin="round"/>'
             '<path d="M2 17c5-4 15-4 20 0" fill="none" stroke="' + RED + '" stroke-width="2.2" stroke-linecap="round"/>',
    "invert": '<path d="M3 11c3 0 4-6 9-6s6 6 9 6" fill="none" stroke="{ink}" stroke-width="1.6"/>'
              '<path d="M3 14c3 0 4 6 9 6s6-6 9-6" fill="none" stroke="' + RED + '" stroke-width="1.8"/>'
              '<path d="M12 8v9M9.5 14.5L12 17l2.5-2.5" fill="none" stroke="' + RED + '" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>',
    "mirror": '<path d="M12 3v18" stroke="{ink}" stroke-width="1.2" stroke-dasharray="2 2"/>'
              '<path d="M10 6L3 18h7z" fill="{paper}" stroke="{ink}" stroke-width="1.4" stroke-linejoin="round"/>'
              '<path d="M14 6l7 12h-7z" fill="' + RED + '" stroke="' + RED + '" stroke-width="1.4" stroke-linejoin="round"/>',
    "abnormal": '<path d="M3 19L7 5l7 3 7 11z" fill="' + CYAN + '" stroke="{ink}" stroke-width="1.2" stroke-linejoin="round"/>'
                '<path d="M7 5l3 14M14 8l-4 11" fill="none" stroke="{ink}" stroke-width="1"/>'
                '<path d="M15 3l6 6M21 3l-6 6" stroke="' + RED + '" stroke-width="2.2" stroke-linecap="round"/>',
    "select_rect": '<rect x="3" y="4" width="15" height="12" fill="none" stroke="' + RED + '" stroke-width="1.8" stroke-dasharray="3 2"/>'
                   '<path d="M14 12l7 4-3 1 2 4-2 1-2-4-2 2z" fill="{ink}"/>',
    "select_ellipse": '<ellipse cx="10.5" cy="10" rx="8" ry="6" fill="none" stroke="' + RED + '" stroke-width="1.8" stroke-dasharray="3 2"/>'
                      '<path d="M14 12l7 4-3 1 2 4-2 1-2-4-2 2z" fill="{ink}"/>',
    "select_polygon": '<path d="M3 9l6-6 8 3-3 5 3 6-11 0z" fill="none" stroke="' + RED + '" stroke-width="1.8" stroke-dasharray="3 2" stroke-linejoin="round"/>'
                      '<path d="M14 12l7 4-3 1 2 4-2 1-2-4-2 2z" fill="{ink}"/>',
    "show_scan": '<g fill="' + CYAN + '" stroke="{ink}" stroke-width="0.8"><path d="M3 9l9-5 9 5-9 5z"/><path d="M3 9v6l9 5v-6z" fill="' + CYAN_D + '"/><path d="M21 9v6l-9 5v-6z"/></g>'
                 '<path d="M7.5 6.5l9 5M12 4v10M16.5 6.5l-9 5" stroke="{ink}" stroke-width="0.7" fill="none"/>',
    "show_mesh": '<g stroke="{ink}" stroke-width="0.9" fill="#9aa4ad"><path d="M3 9l9-5 9 5-9 5z"/><path d="M3 9v6l9 5v-6z" fill="#6f7a84"/><path d="M21 9v6l-9 5v-6z" fill="#b8c0c8"/></g>',
    "rotate": '<path d="M5 13a7 7 0 0 0 13 3M19 11A7 7 0 0 0 6 8" fill="none" stroke="{ink}" stroke-width="2" stroke-linecap="round"/>'
              '<path d="M3 6l4 3 1-5zM21 18l-4-3-1 5z" fill="{ink}"/>',
    "move": '<path d="M12 3v18M3 12h18" stroke="{ink}" stroke-width="2"/>'
            '<path d="M12 1l3 4H9zM12 23l3-4H9zM1 12l4-3v6zM23 12l-4-3v6z" fill="{ink}"/>',
    "zoom": '<circle cx="10" cy="10" r="6" fill="{paper}" stroke="{ink}" stroke-width="2"/>'
            '<path d="M14.5 14.5L21 21" stroke="{ink}" stroke-width="3" stroke-linecap="round"/>',
    "fit": '<rect x="8" y="8" width="8" height="8" fill="none" stroke="{ink}" stroke-width="1.6"/>'
           '<path d="M3 7V3h4M17 3h4v4M21 17v4h-4M7 21H3v-4M3 3l4 4M21 3l-4 4M21 21l-4-4M3 21l4-4" fill="none" stroke="' + BLUE + '" stroke-width="1.8" stroke-linecap="round"/>',
    "points": ''.join(f'<circle cx="{12 + 8 * __import__("math").cos(a)}" cy="{12 + 8 * __import__("math").sin(a)}" r="1.1" fill="{{ink}}"/>'
                      for a in [i * 0.5236 for i in range(12)])
              + ''.join(f'<circle cx="{12 + 4 * __import__("math").cos(a)}" cy="{12 + 4 * __import__("math").sin(a)}" r="1.1" fill="{{ink}}"/>'
                        for a in [i * 1.0472 for i in range(6)]) + '<circle cx="12" cy="12" r="1.1" fill="{ink}"/>',
    "wireframe": '<circle cx="12" cy="12" r="8.5" fill="none" stroke="{ink}" stroke-width="1.4"/>'
                 '<ellipse cx="12" cy="12" rx="3.5" ry="8.5" fill="none" stroke="{ink}" stroke-width="1.1"/>'
                 '<ellipse cx="12" cy="12" rx="8.5" ry="3.2" fill="none" stroke="{ink}" stroke-width="1.1"/>',
    "hidden_lines": '<circle cx="12" cy="12" r="8.5" fill="{paper}" stroke="{ink}" stroke-width="1.4"/>'
                    '<path d="M12 3.5a3.5 8.5 0 0 0 0 17M3.5 12a8.5 3.2 0 0 0 17 0" fill="none" stroke="{ink}" stroke-width="1.1"/>',
    "rendering": '<defs><radialGradient id="g" cx="0.35" cy="0.3" r="0.8"><stop offset="0" stop-color="#d8fbff"/>'
                 '<stop offset="0.45" stop-color="' + CYAN + '"/><stop offset="1" stop-color="' + CYAN_D + '"/></radialGradient></defs>'
                 '<circle cx="12" cy="12" r="8.5" fill="url(#g)"/>',
    "distance": '<path d="M4 18L18 4" stroke="' + RED + '" stroke-width="1.6" stroke-dasharray="2.5 2"/>'
                '<circle cx="4" cy="18" r="2.5" fill="' + RED + '"/><circle cx="18" cy="4" r="2.5" fill="' + RED + '"/>'
                '<path d="M10 20h11M21 15v6" stroke="{ink}" stroke-width="1.4"/>',
    "edges": '<path d="M4 8l8-4 8 4v9l-8 4-8-4z" fill="none" stroke="' + PINK + '" stroke-width="2" stroke-linejoin="round"/>'
             '<path d="M4 8l8 4 8-4M12 12v9" fill="none" stroke="{ink}" stroke-width="1" opacity="0.7"/>',
    "scan_list": '<rect x="3" y="4" width="18" height="16" rx="1.5" fill="{paper}" stroke="{ink}" stroke-width="1.4"/>'
                 '<path d="M7 9h10M7 13h10M7 17h7" stroke="{ink}" stroke-width="1.4"/>'
                 '<circle cx="5.5" cy="9" r="0.9" fill="' + CYAN_D + '"/><circle cx="5.5" cy="13" r="0.9" fill="' + CYAN_D + '"/>',
    "filter": '<path d="M3 4h18l-7 8v6l-4 3v-9z" fill="' + CYAN + '" stroke="{ink}" stroke-width="1.3" stroke-linejoin="round"/>',
    "stop": '<rect x="5" y="5" width="14" height="14" rx="2" fill="' + RED + '"/>',
    "status": '<path d="M4 18a10 10 0 0 1 16 0" fill="none" stroke="{ink}" stroke-width="1.6"/>'
              '<path d="M7 18a6 6 0 0 1 10 0" fill="none" stroke="{ink}" stroke-width="1.6"/>'
              '<circle cx="12" cy="18" r="2" fill="' + GREEN + '"/>',
    "ortho": '<path d="M4 9h11v11H4zM9 4h11v11" fill="none" stroke="{ink}" stroke-width="1.4"/>'
             '<path d="M4 9l5-5M15 9l5-5M15 20l5-5" stroke="{ink}" stroke-width="1.4"/>',
    "delete": '<path d="M6 7h12l-1 14H7z" fill="{paper}" stroke="{ink}" stroke-width="1.4" stroke-linejoin="round"/>'
              '<path d="M4 7h16M10 4h4" stroke="{ink}" stroke-width="1.6" stroke-linecap="round"/>'
              '<path d="M10 11v6M14 11v6" stroke="' + RED + '" stroke-width="1.6"/>',
}

# a cube seen from front-right-top, with the face the view looks from coloured
_CUBE = ('<path d="M5 9l7-4 7 4v8l-7 4-7-4z" fill="{paper}" stroke="{ink}" stroke-width="1.2" stroke-linejoin="round"/>'
         '<path d="M5 9l7 4 7-4M12 13v8" fill="none" stroke="{ink}" stroke-width="1.1"/>')
_FACE = {
    "view_front": '<path d="M5 9l7 4v8l-7-4z" fill="' + BLUE + '" opacity="0.85"/>',
    "view_right": '<path d="M19 9l-7 4v8l7-4z" fill="' + BLUE + '" opacity="0.85"/>',
    "view_top": '<path d="M5 9l7-4 7 4-7 4z" fill="' + BLUE + '" opacity="0.85"/>',
    "view_back": '<path d="M12 5l7 4v8l-7-4z" fill="none" stroke="' + BLUE + '" stroke-width="1.6" stroke-dasharray="2 1.5"/>',
    "view_left": '<path d="M12 5L5 9v8l7-4z" fill="none" stroke="' + BLUE + '" stroke-width="1.6" stroke-dasharray="2 1.5"/>',
    "view_bottom": '<path d="M5 17l7-4 7 4-7 4z" fill="none" stroke="' + BLUE + '" stroke-width="1.6" stroke-dasharray="2 1.5"/>',
}
for _k, _f in _FACE.items():
    SHAPES[_k] = _CUBE + _f

SCAN_PILL = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 76 25">'
             '<rect x="1" y="1" width="74" height="23" rx="11.5" fill="{body}" stroke="{edge}" stroke-width="1.5"/>'
             '<rect x="6" y="3.5" width="64" height="7" rx="3.5" fill="#ffffff" opacity="{gloss}"/>'
             '<text x="38" y="17.8" font-family="Segoe UI, Arial" font-size="12.5" font-weight="800" '
             'text-anchor="middle" fill="{text}" letter-spacing="1">SCAN</text></svg>')


def _svg(name: str, dark: bool) -> bytes:
    ink = "#e8eaed" if dark else "#202124"
    paper = "#3a3d42" if dark else "#ffffff"
    body = SHAPES[name].replace("{ink}", ink).replace("{paper}", paper)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{body}</svg>'.encode()


def _render(data: bytes, w: int, h: int) -> QPixmap:
    img = QImage(w, h, QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    QSvgRenderer(QByteArray(data)).render(p, QRectF(0, 0, w, h))
    p.end()
    return QPixmap.fromImage(img)


def icon(name: str, dark: bool) -> QIcon:
    """A QIcon with pixmaps from 16 to 96 px, so any size and screen scale stays sharp."""
    if name not in SHAPES:
        return QIcon()
    data = _svg(name, dark)
    ic = QIcon()
    for s in (16, 20, 24, 32, 40, 48, 64, 96):
        ic.addPixmap(_render(data, s, s))
    return ic


def scan_icon(dark: bool) -> QIcon:
    """The green SCAN pill (and a grey one for 'cannot scan now')."""
    on = SCAN_PILL.format(body=GREEN, edge="#14732f" if not dark else "#7ee29a", gloss=0.35, text="#0b2914")
    off = SCAN_PILL.format(body="#9aa0a6" if not dark else "#55595e", edge="#6b7075", gloss=0.2,
                           text="#5f6368" if not dark else "#8a8f94")
    ic = QIcon()
    for k in (1, 2, 3):
        ic.addPixmap(_render(on.encode(), 76 * k, 25 * k))
        ic.addPixmap(_render(off.encode(), 76 * k, 25 * k), QIcon.Disabled)
    return ic


SCAN_SIZE = QSize(76, 25)
