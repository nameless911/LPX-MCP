#!/usr/bin/env python3
"""PICZA先生 (picza-sensei): talk to a Roland LPX-250 directly, without Dr.PICZA3.

This is the core that the MCP server will wrap. It replays the command
sequence Dr.PICZA3 uses for a rotary scan (taken from captures/), receives
the data packets, checks them and writes a point cloud.

  py -3.12 tools/picza_sensei.py status --port COM9
  py -3.12 tools/picza_sensei.py scan   --port COM9 --height 632 --pitch 5 5

Units (from the captures): height and z pitch in 0.2 mm (1/127 in),
angle in 0.2 deg (1800 per turn), radius in 1/1016 in.
"""
from __future__ import annotations

import argparse
import datetime
import math
import pathlib
import struct
import sys
import time

import serial

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import picza_faults as faults  # noqa: E402
from lpxlog import DEV2HOST, HOST2DEV, CaptureLog  # noqa: E402

ESC = b"\x1b"
NO_DATA = 32768          # radius value meaning "no laser return"
PACKET = 128             # 63 big-endian u16 words + 1 checksum word
HEADER_WORDS = 28        # first packet: 'MMMM' + 13 int32 settings
RING_WORDS = 361         # start angle + 360 radius values (at 1 deg pitch)


class LPXError(RuntimeError):
    pass


class LPX:
    def __init__(self, port: str, log: CaptureLog | None = None):
        self.log = log
        self.packets = self.faults = 0       # for captures/faults.jsonl (picza_faults)
        faults.watch_port_errors()
        self.p = serial.Serial(port, 9600, timeout=0.2, rtscts=True, dsrdtr=True,
                               write_timeout=3)
        time.sleep(0.2)
        junk = self.p.read(65536)
        if junk and self.log:
            self.log.data(DEV2HOST, junk)

    def close(self) -> None:
        if self.packets:
            faults.append({"kind": "scan", "capture": self.log.path.name if self.log else None,
                           "packets": self.packets, "faults": self.faults,
                           "flags": faults.take_flags(self.p), "lines": faults.lines(self.p)})
        self.p.close()

    # -- low level ---------------------------------------------------------
    def _send(self, data: bytes) -> None:
        self.p.write(data)
        if self.log:
            self.log.data(HOST2DEV, data)

    def _read_until(self, end: bytes, timeout: float) -> bytes:
        t0 = time.time(); buf = b""
        while time.time() - t0 < timeout:
            b = self.p.read(1)
            if b:
                buf += b
                if buf.endswith(end):
                    break
        if buf and self.log:
            self.log.data(DEV2HOST, buf)
        return buf

    def _read_n(self, n: int, timeout: float) -> bytes:
        t0 = time.time(); buf = b""
        while time.time() - t0 < timeout and len(buf) < n:
            buf += self.p.read(n - len(buf))
        if buf and self.log:
            self.log.data(DEV2HOST, buf)
        return buf

    # -- protocol ----------------------------------------------------------
    def query(self, cmd: bytes, timeout: float = 2.0) -> str:
        """Send a query that answers with text ending in ';'."""
        self._send(cmd)
        r = self._read_until(b";", timeout)
        if not r.endswith(b";"):
            raise LPXError(f"no reply to {cmd!r} (got {r!r})")
        return r[:-1].decode("ascii", "replace")

    def status(self) -> int:
        return int(self.query(ESC + b"S"))

    def command(self, cmd: bytes) -> None:
        """Send a command, then check ESC S like Dr.PICZA3 does."""
        self._send(cmd)
        st = self.status()
        if st != 0:
            raise LPXError(f"status {st} after {cmd!r}")

    def set_baud(self, baud: int, packet: int, mode: int) -> None:
        cmd = f"PC{mode},{packet},{baud};".encode()
        old = self.p.baudrate
        self._send(cmd)
        self.p.flush()
        # USB-serial chips keep bytes in their FIFO after flush(): wait for the
        # command (plus a FIFO's worth) to leave at the old speed.
        time.sleep((len(cmd) + 32) * 10 / old + 0.01)
        self.p.baudrate = baud
        if self.log:
            self.log.write("baud", device_baud=baud, previous=old, cmd=cmd.decode())
        st = self.status()
        if st != 0:
            raise LPXError(f"status {st} after switching to {baud}")

    def end_scan(self, timeout: float = 10.0) -> int:
        """Send ESC C (end/stop scan) and wait until the scanner is no longer busy.

        After the last packet it is 0 within about 0.5 s. Stopped in the middle
        (the preview stops above the object) it stays busy (1) for about 4 s and
        then reports 32: Dr.PICZA3's preview sees the same and just switches back
        to 9600 with PC0, after which the status is 0 (2026-12-15 and 2026-12-21
        captures). So 32 here is the normal end of a stopped scan, not an error.
        """
        self._send(ESC + b"C")
        t0 = time.time()
        while time.time() - t0 < timeout:
            time.sleep(0.2)
            st = self.status()
            if st in (0, 32):
                return st
        raise LPXError(f"status {st} after ESC C")

    def recover(self) -> str:
        """Find the scanner at 9600 or 115200 and leave it at 9600.

        After an aborted scan the LPX-250 can stay at 115200 (even across a
        power cycle, seen 2026-12-15). PC0,50,9600; sent at 115200 brings it back.
        """
        for baud in (9600, 115200):
            self.p.baudrate = baud
            time.sleep(0.05); self.p.read(65536)
            try:
                st = self.status()
            except (LPXError, ValueError):   # wrong speed: silence or garbage
                continue
            if baud != 9600:
                if st == 1:          # left mid-scan: end it before switching
                    self.end_scan()
                self.set_baud(9600, 50, 0)
            return f"found at {baud} (status {st}), now 9600"
        raise LPXError("scanner does not answer ESC S at 9600 or 115200")

    def packet(self, timeout: float = 15.0, retries: int = 3) -> list[int]:
        """Ask for the next packet. One that arrives short or damaged is asked for again with
        ESC D (the same packet once more): a cable without RTS/CTS loses a few bytes now
        and then, which used to end a half-hour scan (2026-12-22: 123 of 128 bytes)."""
        faults.take_flags(self.p)
        self._send(ESC + b"G")
        broken = None                                # the record of a bad packet, until the right one is here
        for left in range(retries, -1, -1):
            # after the first bytes the rest follow at once; do not wait out the whole time for lost ones
            t0 = last = time.time(); pk = b""; came = []
            while len(pk) < PACKET and time.time() - last < (1.0 if pk else timeout):
                got = self.p.read(PACKET - len(pk))
                if got:
                    pk += got; last = time.time()
                    came.append([round(1000 * (last - t0)), len(got)])
            if pk and self.log:
                self.log.data(DEV2HOST, pk)
            why = "no answer" if not pk else f"short packet: {len(pk)} bytes" if len(pk) != PACKET else ""
            if not why:
                w = struct.unpack(">64H", pk)
                if (sum(w[:63]) + w[63]) & 0xFFFF != 0xFFFF:
                    why = "packet checksum mismatch"
            if not why:
                self.packets += 1
                if broken:
                    broken.update(good=pk.hex(" "), gap=faults.gap(bytes.fromhex(broken["got"]), pk), resent=True)
                    faults.append(broken)
                return list(w[:63])
            if broken:                               # the resend was bad too: its own line
                faults.append(broken)
            self.faults += 1
            broken = {"kind": "fault", "wall": datetime.datetime.now().isoformat(timespec="milliseconds"),
                      "capture": self.log.path.name if self.log else None, "packet": self.packets + 1, "why": why,
                      "n": len(pk), "got": pk.hex(" "), "baud": self.p.baudrate, "flags": faults.take_flags(self.p),
                      "lines": faults.lines(self.p), "came_ms": came,
                      "stall_ms": max((b[0] - a[0] for a, b in zip(came, came[1:])), default=0), "resent": False}
            if not left or not pk:
                faults.append(broken)
                raise LPXError(why)
            time.sleep(0.1); self.p.read(65536)      # nothing of the broken one may stay behind
            if self.log:
                self.log.write("resend", why=why)
            self._send(ESC + b"D")

def rotary_scan(lpx: LPX, height: int, pitch_a: int, pitch_z: int,
                progress=print, should_stop=lambda: False, on_ring=None, sd: int = 1,
                bottom: int = 0) -> tuple[list[int], list[tuple[int, list[int]]]]:
    """Run a rotary scan with Dr.PICZA3's sequence. Returns (header, rings).

    on_ring(index, start, values) is called from this thread as soon as each
    ring has fully arrived, bottom ring first (for showing the scan as it grows).
    bottom, height: the first and last ring's height, 0.2 mm units.
    """
    progress(lpx.recover())
    ident = lpx.query(b"F;")
    if "LPX-250" not in ident:
        raise LPXError(f"unexpected device: {ident!r}")
    if lpx.status() != 0:
        raise LPXError("scanner not ready (ESC S != 0)")
    lpx.set_baud(115200, 128, 1)
    try:
        lpx.command(b"AC0;")
        lpx.command(f"IW2,0,{bottom},-1200,1800,{height},5120;".encode())
        lpx.command(f"PT{pitch_a},{pitch_z};".encode())
        lpx.command(f"SD{sd};".encode())
        if lpx.status() != 0:
            raise LPXError("scanner not ready before BS")
        lpx._send(b"BS;")
        per_ring = 1800 // pitch_a
        layout = ring_layout(sd, per_ring)
        lead, ring_words, step = layout
        n_rings = -(-(height - bottom) // pitch_z) + 1     # the scanner rounds the top up (632/5 -> 128 rings)
        total = HEADER_WORDS + lead + n_rings * ring_words
        n_packets = -(-total // 63)
        progress(f"scan started: {n_rings} rings x {per_ring} points, {n_packets} packets")
        words: list[int] = []
        t0 = time.time()
        delivered = 0
        for i in range(n_packets):
            if should_stop():
                progress(f"stopped after {i} packets")
                break
            words += lpx.packet()
            if on_ring is not None:
                while (delivered < n_rings
                       and len(words) >= HEADER_WORDS + lead + (delivered + 1) * ring_words):
                    on_ring(delivered, *split_ring(words[HEADER_WORDS:], delivered, layout))
                    delivered += 1
            if (i + 1) % 25 == 0 or i + 1 == n_packets:
                el = time.time() - t0
                progress(f"packet {i + 1}/{n_packets}  {el:.0f}s  "
                         f"(~{el / (i + 1) * (n_packets - i - 1):.0f}s left)")
        # After the last packet the scanner stays busy (1) until the host ends
        # the scan with ESC C; it is then 0 within about 0.5 s (2026-12-15).
        # Waiting alone never ends it (5 min seen). Status 32 is not "finished"
        # but an error bit: it appears when bytes arrive at the wrong speed.
        st = lpx.end_scan()
        progress(f"scan ended (ESC C), status {st}")
    finally:
        lpx.recover()   # back to 9600 whatever state the scan was left in
    header = words[:HEADER_WORDS]
    data = words[HEADER_WORDS:]
    rings = [split_ring(data, r, layout) for r in range(n_rings)
             if len(data) >= lead + (r + 1) * ring_words]
    return header, rings


# Plane scan (平面スキャン), as Dr.PICZA3 4.80 does it (Frida capture
# captures/20261221-081002_tap_plane.jsonl, docs/protocol_notes.md):
#   PC1 ; then per face: AC1; IW2,-W,0,-1200,W,Z,5120; PT P,Q; SD1; RO1,A,0;
#   wait ESC S 0 (table turning) ; BS; ESC G ...; AC1; wait ESC S 0
# W, P in 1/160 in (0.15875 mm), Z, Q in 0.2 mm, A in 0.2 deg.
# Each row (bottom first) is its start word (-W) and then 2W+1 depth words, one
# every 1/160 in whatever P is: the host thins them out.
LATERAL_MM = 25.4 / 160


def plane_units(width_mm: float, pitch_mm: float) -> tuple[int, int]:
    """(W, P) for a scan width and lateral pitch in mm, rounded down like Dr.PICZA3."""
    return int(width_mm / 2 / LATERAL_MM), max(1, int(pitch_mm / LATERAL_MM))


def wait_ready(lpx: LPX, timeout: float = 60.0) -> None:
    """Poll ESC S until 0 (the table is turning, or a face is finishing, while it is 1)."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = lpx.status()
        if st == 0:
            return
        if st != 1:
            raise LPXError(f"status {st} while waiting")
        time.sleep(0.05)
    raise LPXError("scanner stayed busy")


def plane_scan(lpx: LPX, half_width: int, height: int, pitch_x: int, pitch_z: int,
               angles=(0,), progress=print, should_stop=lambda: False, on_row=None, bottom: int = 0):
    """Plane scan of one or more faces. Returns [(angle, header, rows)], rows = [(start, values)].

    angles are table angles in 0.2 deg (450 = 90 deg). on_row(face, index, start, values)
    is called as each row arrives. bottom, height: first and last row, 0.2 mm units.
    """
    progress(lpx.recover())
    ident = lpx.query(b"F;")
    if "LPX-250" not in ident:
        raise LPXError(f"unexpected device: {ident!r}")
    if lpx.status() != 0:
        raise LPXError("scanner not ready (ESC S != 0)")
    per_row = 2 * half_width + 1
    layout = (0, per_row + 1, per_row)
    n_rows = -(-(height - bottom) // pitch_z) + 1
    n_packets = -(-(HEADER_WORDS + n_rows * (per_row + 1)) // 63)
    faces = []
    lpx.set_baud(115200, 128, 1)
    try:
        for f, angle in enumerate(angles):
            if should_stop():
                break
            lpx.command(b"AC1;")
            lpx.command(f"IW2,{-half_width},{bottom},-1200,{half_width},{height},5120;".encode())
            lpx.command(f"PT{pitch_x},{pitch_z};".encode())
            lpx.command(b"SD1;")
            lpx._send(f"RO1,{angle},0;".encode())
            progress(f"face {f + 1}/{len(angles)}: turning the table to {angle * 0.2:g} deg")
            wait_ready(lpx)
            lpx._send(b"BS;")
            progress(f"face {f + 1}/{len(angles)}: {n_rows} rows x {per_row} points, {n_packets} packets")
            words: list[int] = []
            t0 = time.time(); delivered = 0
            for i in range(n_packets):
                if should_stop():
                    progress(f"stopped after {i} packets")
                    break
                words += lpx.packet()
                while (delivered < n_rows
                       and len(words) >= HEADER_WORDS + (delivered + 1) * (per_row + 1)):
                    if on_row is not None:
                        on_row(f, delivered, *split_ring(words[HEADER_WORDS:], delivered, layout))
                    delivered += 1
                if (i + 1) % 25 == 0 or i + 1 == n_packets:
                    el = time.time() - t0
                    progress(f"face {f + 1}: packet {i + 1}/{n_packets}  {el:.0f}s  "
                             f"(~{el / (i + 1) * (n_packets - i - 1):.0f}s left)")
            # Dr.PICZA3 asks once more after the last packet (ESC G that gets no
            # answer; it gives up after 1 s), then sends AC1 and the scanner is 0
            # within 1-3 s. Without that extra ESC G it stays busy (1) for good
            # (2026-12-21: 60 s, then 32). No ESC C as in the rotary scan.
            if not should_stop():
                lpx._send(ESC + b"G")
                extra = lpx._read_n(PACKET, 1.0)
                if extra:
                    progress(f"face {f + 1}: {len(extra)} bytes after the last packet")
            lpx._send(b"AC1;")
            wait_ready(lpx)
            data = words[HEADER_WORDS:]
            rows = [split_ring(data, r, layout) for r in range(n_rows)
                    if len(data) >= (r + 1) * (per_row + 1)]
            faces.append((angle, words[:HEADER_WORDS], rows))
    finally:
        lpx.recover()   # PC0,50,9600 like Dr.PICZA3 after the last face
    return faces


def plane_points(angle: int, rows, pitch_x: int, pitch_z: int, negative: bool = True):
    """(x, y, z) mm points of one face, every pitch_x-th column.

    A depth word is measured along the laser like a rotary radius (1/1016 in from
    the axis; above NO_DATA = behind the axis plane, which on a plane face is just
    farther along the same line, so negative is on by default). The column runs
    across the laser: lateral = (start + k) / 160 in. The face is turned by the
    table angle the same way a rotary ring is.
    """
    th = math.radians(angle * 0.2)
    c, s = math.cos(th), math.sin(th)
    pts = []
    for i, (start, vals) in enumerate(rows):
        z = i * pitch_z * 25.4 / 127
        for k in range(0, len(vals), pitch_x):
            d = radius(vals[k], negative)
            if d is None:
                continue
            u = ((start - 65536 if start > NO_DATA else start) + k) * LATERAL_MM
            pts.append((d * c - u * s, d * s + u * c, z))
    return pts


def ring_layout(sd: int, per_ring: int) -> tuple[int, int, int]:
    """How the rings sit in the data: (words before the first ring, words per ring, values in a ring).

    SD1 (the normal scan): every ring is its start angle and then its values (1 + 360 at PT5).
    SD4 (the preview): one start angle for the whole scan, then the values ring after ring
    with no start word between them (200 a ring at PT9; Dr.PICZA3's preview of
    2026-12-15 and PICZA先生's of 2026-12-21 both repeat every 200 words).
    """
    return (1, per_ring, per_ring) if sd == 4 else (0, per_ring + 1, per_ring)


def split_ring(data, r: int, layout) -> tuple[int, list[int]]:
    """(start, values) of ring r in the data words after the header."""
    lead, ring_words, n = layout
    if lead:                                    # one start angle for every ring
        a = lead + r * ring_words
        return data[0], data[a:a + n]
    a = r * ring_words
    return data[a], data[a + 1:a + 1 + n]


# Dr.PICZA3's プレビュー (captures/20261215-182130_preview.jsonl): the same rotary
# sequence over the whole height with PT9,40 (1.8 deg, 8 mm) and SD4; once rings
# come back empty above the object it sends ESC C. That took 84 s for 120 mm.
PREVIEW_PITCH = (9, 40)
PREVIEW_SD = 4
PREVIEW_EMPTY_RINGS = 2        # empty rings in a row that mean "above the object"


def preview_scan(lpx: LPX, progress=print, should_stop=lambda: False, on_ring=None):
    """A quick coarse rotary scan of the whole height that stops above the object.

    Returns (rings, top_mm): top_mm is the height of the highest ring that saw
    anything (None if no ring did).
    """
    pa, pz = PREVIEW_PITCH
    state = {"empty": 0, "top": None}

    def ring(i, start, vals):
        hit = any(0 < v < NO_DATA for v in vals)
        if hit:
            state["top"] = i * pz * 0.2
            state["empty"] = 0
        elif state["top"] is not None:
            state["empty"] += 1
        if on_ring:
            on_ring(i, start, vals)

    def stop():
        return should_stop() or state["empty"] >= PREVIEW_EMPTY_RINGS

    full = round(406.4 / 0.2)
    _, rings = rotary_scan(lpx, full, pa, pz, progress=progress, should_stop=stop,
                           on_ring=ring, sd=PREVIEW_SD)
    return rings, state["top"]


def radius(v: int, negative: bool = False) -> float | None:
    """A radius word -> mm from the axis, or None for no point.

    Words above NO_DATA are negative radii (two's complement, 0..-30 mm: the
    -1200 of IW2 is the window's near end). They are points on the far side of
    the axis from the laser, the object's other face (2026-12-21 scans: about a
    quarter of all words, and they line up with the surface only when put
    across the axis). Not yet compared with Dr.PICZA3, so they are used only
    when negative is True (GUI: 環境設定 → 軸の向こう側の点).
    """
    if v == 0 or v == NO_DATA:
        return None
    if v > NO_DATA:
        return (v - 65536) * 25.4 / 1016 if negative else None
    return v * 25.4 / 1016


def ring_points(i: int, start: int, vals, pitch_a: int, pitch_z: int, negative: bool = False):
    """The (x, y, z) mm points of ring i (0 = bottom). A negative radius lands across the axis."""
    pts = []
    z = i * pitch_z * 25.4 / 127
    for k, v in enumerate(vals):
        r = radius(v, negative)
        if r is None:
            continue
        th = math.radians((start + k * pitch_a) * 0.2)
        pts.append((r * math.cos(th), r * math.sin(th), z))
    return pts


def rings_to_points(rings, pitch_a: int, pitch_z: int, negative: bool = False):
    pts = []
    for i, (start, vals) in enumerate(rings):
        pts += ring_points(i, start, vals, pitch_a, pitch_z, negative)
    return pts


def write_ply(path: pathlib.Path, pts, towards=None, kind: str = "") -> None:
    """towards: per point, the unit vector from it to the laser that saw it (vx vy vz in the file).
    kind: "rotary" or "plane", kept as a comment so that a reader knows how it was scanned."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n" + (f"comment picza {kind}\n" if kind else "") +
                f"element vertex {len(pts)}\nproperty float x\nproperty float y\n"
                "property float z\n" +
                ("" if towards is None else "property float vx\nproperty float vy\nproperty float vz\n") +
                "end_header\n")
        if towards is not None:
            for (x, y, z), (a, b, c) in zip(pts, towards):
                f.write(f"{x:.3f} {y:.3f} {z:.3f} {a:.5f} {b:.5f} {c:.5f}\n")
            return
        for x, y, z in pts:
            f.write(f"{x:.3f} {y:.3f} {z:.3f}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "scan"])
    ap.add_argument("--port", default="COM9")
    ap.add_argument("--height", type=int, default=632, help="top of scan, 0.2 mm units")
    ap.add_argument("--pitch", type=int, nargs=2, default=[5, 5],
                    metavar=("ANGLE", "Z"), help="0.2 deg and 0.2 mm units")
    ap.add_argument("--outdir", default=str(pathlib.Path(__file__).resolve().parent.parent / "scans"))
    a = ap.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    cap = pathlib.Path(__file__).resolve().parent.parent / "captures" / f"{stamp}_sensei_{a.action}.jsonl"
    log = CaptureLog(cap)
    lpx = LPX(a.port, log)
    try:
        if a.action == "status":
            print("link  :", lpx.recover())
            print("ident :", lpx.query(b"F;"))
            print("status:", lpx.status())
            return 0
        if 1800 % a.pitch[0]:
            ap.error("angle pitch must divide 1800")
        header, rings = rotary_scan(lpx, a.height, a.pitch[0], a.pitch[1])
        pts = rings_to_points(rings, *a.pitch)
        out = pathlib.Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
        ply = out / f"{stamp}_rotary.ply"
        write_ply(ply, pts)
        print(f"header {header[:6]} ...  rings {len(rings)}  points {len(pts)}")
        print(f"saved {ply}")
        return 0
    finally:
        lpx.close()
        log.write("close")
        log.close()
        print(f"log {cap}")


if __name__ == "__main__":
    sys.exit(main())
