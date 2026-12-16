#!/usr/bin/env python3
"""picza-sensei (PICZA先生): MCP server for the Roland LPX-250 3D laser scanner.

Wraps tools/picza_sensei.py. Tools:
  status   - find the scanner, bring it back to 9600 if needed, report its state
  scan     - rotary scan; writes a PLY point cloud and a capture log

Run (stdio):  py -3.12 tools/picza_sensei_mcp.py
Env: LPX_PORT (default COM9)
"""
from __future__ import annotations

import asyncio
import datetime
import os
import pathlib
import sys
import threading

from mcp.server.mcpserver import Context, MCPServer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from lpxlog import CaptureLog  # noqa: E402
from picza_sensei import LPX, LPXError, rings_to_points, rotary_scan, write_ply  # noqa: E402

DEFAULT_PORT = os.environ.get("LPX_PORT", "COM9")
HEIGHT_MAX_MM = 406.4
_busy = threading.Lock()

server = MCPServer(
    name="picza-sensei",
    title="PICZA先生 (Roland LPX-250)",
    instructions=(
        "Controls a Roland PICZA LPX-250 3D laser scanner over RS-232C. "
        "scan moves real hardware (the table turns, the sensor moves) and takes "
        "about 10 minutes at 1 deg / 1 mm pitch, much longer at finer pitch: "
        "confirm with the user that an object is on the table before calling it. "
        "Only one call talks to the scanner at a time."
    ),
)


def _open(port: str, tag: str) -> tuple[LPX, CaptureLog, pathlib.Path]:
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    cap = ROOT / "captures" / f"{stamp}_mcp_{tag}.jsonl"
    log = CaptureLog(cap)
    return LPX(port, log), log, cap


@server.tool()
def status(port: str = DEFAULT_PORT) -> dict:
    """Find the LPX-250 (at 9600 or 115200), leave it at 9600 and report its identity and status (0 = ready, 1 = busy, 32 = communication error bit)."""
    if not _busy.acquire(blocking=False):
        return {"error": "the scanner is busy with another call"}
    try:
        lpx, log, cap = _open(port, "status")
        try:
            link = lpx.recover()
            return {"port": port, "link": link, "ident": lpx.query(b"F;"),
                    "status": lpx.status(), "log": str(cap)}
        finally:
            lpx.close(); log.close()
    except (LPXError, OSError) as e:
        return {"error": str(e)}
    finally:
        _busy.release()


@server.tool()
async def scan(height_mm: float = 126.4, angle_pitch_deg: float = 1.0,
               z_pitch_mm: float = 1.0, port: str = DEFAULT_PORT,
               ctx: Context | None = None) -> dict:
    """Rotary scan from the table up to height_mm (max 406.4).

    angle_pitch_deg and z_pitch_mm are rounded to the scanner's 0.2 deg / 0.2 mm
    steps; 360 / angle pitch must be a whole number. Moves real hardware.
    Returns the PLY path, point count and the settings actually used.
    """
    h = round(height_mm / 0.2)
    pa = round(angle_pitch_deg / 0.2)
    pz = round(z_pitch_mm / 0.2)
    if not (1 <= h <= round(HEIGHT_MAX_MM / 0.2)):
        return {"error": f"height_mm must be 0.2..{HEIGHT_MAX_MM}"}
    if pa < 1 or 1800 % pa:
        return {"error": "angle_pitch_deg must be a multiple of 0.2 that divides 360 (e.g. 0.2, 0.4, 1, 2, 3.6)"}
    if pz < 1:
        return {"error": "z_pitch_mm must be at least 0.2"}
    if not _busy.acquire(blocking=False):
        return {"error": "the scanner is busy with another call"}

    lines: list[str] = []

    def work():
        lpx, log, cap = _open(port, "scan")
        try:
            header, rings = rotary_scan(lpx, h, pa, pz, progress=lines.append)
            pts = rings_to_points(rings, pa, pz)
            out = ROOT / "scans" / f"{cap.stem.split('_')[0]}_rotary.ply"
            out.parent.mkdir(exist_ok=True)
            write_ply(out, pts)
            return {"ply": str(out), "points": len(pts), "rings": len(rings),
                    "settings": {"height_mm": h * 0.2, "angle_pitch_deg": pa * 0.2,
                                 "z_pitch_mm": pz * 0.2},
                    "log": str(cap)}
        finally:
            lpx.close(); log.close()

    try:
        task = asyncio.create_task(asyncio.to_thread(work))
        sent = 0
        while not task.done():
            await asyncio.sleep(2)
            if ctx and len(lines) > sent:
                for msg in lines[sent:]:
                    await ctx.info(msg)
                sent = len(lines)
                last = lines[-1]
                if last.startswith("packet "):
                    done, total = last.split()[1].split("/")
                    await ctx.report_progress(float(done), float(total), last)
        result = task.result()
        result["messages"] = lines[-3:]
        return result
    except (LPXError, OSError) as e:
        return {"error": str(e), "messages": lines[-5:]}
    finally:
        _busy.release()


if __name__ == "__main__":
    server.run()
