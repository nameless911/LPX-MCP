#!/usr/bin/env python3
"""picza-sensei (PICZA先生): MCP server for the Roland LPX-250 3D laser scanner.

Wraps tools/picza_sensei.py and tools/picza_filters.py. Tools:
  status        - find the scanner, bring it back to 9600 if needed, report its state
  scan          - rotary scan; writes a PLY point cloud and a capture log
  cloud_info    - size, ranges and roughness of a point cloud (.ply or Dr.PICZA3 .pij)
  list_filters  - the filters and the region keys filter_cloud understands
  filter_cloud  - run filters, each on a chosen region, and save a new PLY
  check_faces   - the patches a scan cannot be trusted on, and the scans that would re-take them
  rescan        - run those scans (moves the scanner) and merge them with the first one
  merge_clouds  - merge several scans of one object, weighted by how far each point can be trusted
  make_mesh     - polygon mesh from a scan (Dr.PICZA3's ポリゴンメッシュを生成), saved as STL

Run (stdio):  py -3.12 tools/picza_sensei_mcp.py [--com COM9]
Run (HTTP, for other PCs on the LAN):
              py -3.12 tools/picza_sensei_mcp.py --http [--host 0.0.0.0] [--port 8765] [--com COM9]
              Clients connect to http://<this PC>:8765/mcp with "Authorization: Bearer <token>".
              The token is --token, else PICZA_TOKEN, else one made once and kept in .picza_token.
Serial port: --com, else LPX_PORT, else the one chosen in the GUI's 環境設定, else COM9.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import hmac
import os
import pathlib
import secrets
import sys
import threading

from mcp.server.mcpserver import Context, MCPServer

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from lpxlog import CaptureLog  # noqa: E402
from picza_sensei import (LPX, LATERAL_MM, LPXError, plane_points, plane_scan, plane_units,  # noqa: E402
                          rings_to_points, rotary_scan, write_ply)
import picza_filters as pf  # noqa: E402
import picza_mesh as pm  # noqa: E402
import picza_merge as mg  # noqa: E402



def _gui_port() -> str | None:
    """The port chosen in the GUI's 環境設定 (QSettings seiton-ui/picza-sensei, scanner/port)."""
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\seiton-ui\picza-sensei\scanner") as k:
            return str(winreg.QueryValueEx(k, "port")[0]) or None
    except OSError:
        return None
    except ImportError:          # not Windows
        return None


def _negative() -> bool:
    """環境設定 → 軸の向こう側の点 (QSettings scan/negative_radius), read each time: off unless the GUI turned it on."""
    if os.environ.get("PICZA_NEGATIVE_RADIUS"):
        return os.environ["PICZA_NEGATIVE_RADIUS"].lower() in ("1", "true", "on", "yes")
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\seiton-ui\picza-sensei\scan") as k:
            return str(winreg.QueryValueEx(k, "negative_radius")[0]).lower() == "true"
    except (OSError, ImportError):
        return False


def _args(argv=None):
    ap = argparse.ArgumentParser(description="PICZA先生 MCP server")
    ap.add_argument("--com", help="serial port of the LPX-250 (default: LPX_PORT, the GUI's choice, COM9)")
    ap.add_argument("--http", action="store_true", help="serve over HTTP (Streamable HTTP) instead of stdio")
    ap.add_argument("--host", default="0.0.0.0", help="address to listen on with --http (default 0.0.0.0 = every network)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PICZA_HTTP_PORT", 8765)),
                    help="TCP port to listen on with --http (default 8765, or PICZA_HTTP_PORT)")
    ap.add_argument("--token", help="bearer token clients must send (default PICZA_TOKEN, else .picza_token)")
    return ap.parse_args(argv)


ARGS = _args() if __name__ == "__main__" else _args([])
DEFAULT_PORT = ARGS.com or os.environ.get("LPX_PORT") or _gui_port() or "COM9"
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
        "plane_scan is Dr.PICZA3's 平面スキャン: the table stops at each face's angle; "
        "a coarse 4-face scan of a 60 mm square takes about 2 minutes. "
        "Only one call talks to the scanner at a time. "
        "cloud_info, list_filters and filter_cloud only read and write point-cloud "
        "files (never the scanner) and never overwrite their input. For noisy scans, "
        "run remove_spikes before any smoothing: smoothing filters keep spikes. "
        "Glossy objects: check_faces finds the patches where the surface mirrors the laser into the "
        "receiver and proposes scans in the other mode; rescan runs them (real hardware, and the object "
        "must not have been moved since the first scan) and merges everything."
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
            pts = rings_to_points(rings, pa, pz, _negative())
            out = ROOT / "scans" / f"{cap.stem.split('_')[0]}_rotary.ply"
            out.parent.mkdir(exist_ok=True)
            pf.save(pf.from_rings(rings, pa, pz, _negative()), out)     # with every point's laser direction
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


async def _run_scan(work, lines, ctx):
    """Run work() in a thread, relaying its progress lines to the client."""
    task = asyncio.create_task(asyncio.to_thread(work))
    sent = 0
    while not task.done():
        await asyncio.sleep(2)
        if ctx and len(lines) > sent:
            for msg in lines[sent:]:
                await ctx.info(msg)
            sent = len(lines)
    return task.result()


@server.tool()
async def plane_scan_faces(width_mm: float = 100.0, height_mm: float = 60.0, x_pitch_mm: float = 1.0,
                           z_pitch_mm: float = 1.0, faces: int = 4, first_angle_deg: float = 0.0,
                           port: str = DEFAULT_PORT, ctx: Context | None = None) -> dict:
    """Plane scan (Dr.PICZA3's 平面スキャン): for each face the table turns to its angle
    and stops, and the sensor climbs from the table to height_mm.

    width_mm (max 230) is centred on the table's axis; faces are spread evenly round
    the table starting at first_angle_deg. x_pitch_mm is rounded down to 1/160 in
    (0.159 mm), z_pitch_mm to 0.2 mm. Moves real hardware. Returns the PLY path
    (all faces in the table's frame) and the settings actually used.
    """
    w, px = plane_units(width_mm, x_pitch_mm)
    h = round(height_mm / 0.2); pz = round(z_pitch_mm / 0.2)
    if not (1 <= w <= plane_units(230.0, 1)[0]):
        return {"error": "width_mm must be 1..230"}
    if not (1 <= h <= round(HEIGHT_MAX_MM / 0.2)) or pz < 1:
        return {"error": f"height_mm must be 0.2..{HEIGHT_MAX_MM}, z_pitch_mm at least 0.2"}
    if not 1 <= faces <= 6:
        return {"error": "faces must be 1..6"}
    a0 = round(first_angle_deg / 0.2)
    angles = [(a0 + k * 1800 // faces) % 1800 for k in range(faces)]
    if not _busy.acquire(blocking=False):
        return {"error": "the scanner is busy with another call"}
    lines: list[str] = []

    def work():
        lpx, log, cap = _open(port, "plane")
        try:
            got = plane_scan(lpx, w, h, px, pz, angles, progress=lines.append)
        finally:
            lpx.close(); log.close()
        pts = []
        for a, _, rows in got:
            pts += plane_points(a, rows, px, pz)
        out = ROOT / "scans" / f"{cap.stem.split('_')[0]}_plane.ply"
        out.parent.mkdir(exist_ok=True)
        if pts:                                # with laser directions, and the faces for check_faces and merge_clouds
            pf.save(mg.plane_cloud(mg.faces_from_scan(got, px, pz)), out)
        else:
            write_ply(out, pts)
        return {"ply": str(out), "points": len(pts), "faces": len(got),
                "settings": {"width_mm": round(2 * w * LATERAL_MM, 2), "height_mm": h * 0.2,
                             "x_pitch_mm": round(px * LATERAL_MM, 3), "z_pitch_mm": pz * 0.2,
                             "table_angles_deg": [a * 0.2 for a in angles]},
                "log": str(cap)}

    try:
        result = await _run_scan(work, lines, ctx)
        result["messages"] = lines[-3:]
        return result
    except (LPXError, OSError) as e:
        return {"error": str(e), "messages": lines[-5:]}
    finally:
        _busy.release()


def _cloud_path(path: str) -> pathlib.Path:
    p = pathlib.Path(path)
    for cand in (p, ROOT / p, ROOT / "scans" / p):
        if cand.is_file():
            return cand.resolve()
    raise FileNotFoundError(f"no such point cloud: {path}")


@server.tool()
def cloud_info(path: str) -> dict:
    """Describe a point cloud: points, grid size, z and radius ranges (mm), cell size, roughness.

    path: a .ply or Dr.PICZA3 .pij file, absolute, relative to the project, or a
    name inside scans/. Roughness is the std of the radius about a 9-cell running
    mean along each ring, a gauge of the scanner noise.
    """
    try:
        p = _cloud_path(path)
        return {"path": str(p), **pf.info(pf.load(p, _negative()))}
    except (OSError, ValueError) as e:
        return {"error": str(e)}


@server.tool()
def list_filters() -> dict:
    """The filters filter_cloud can run, their parameters, and the region keys."""
    return {
        "filters": {name: doc for name, (_, doc) in pf.FILTERS.items()},
        "region": ("optional per step: z_min, z_max (mm above the table), angle_from, "
                   "angle_to (degrees, may wrap past 360), r_min, r_max (mm from the axis). "
                   "Only cells inside the region change; cells around them may be read."),
        "tips": ["run remove_spikes first: bilateral and median keep spikes as 'edges'",
                 "gaussian lowers roughness most but rounds edges and engraved lines; "
                 "bilateral keeps them",
                 "use delete with a region to cut away the table, a stand or plug blades"],
    }


@server.tool()
def filter_cloud(path: str, steps: list[dict], output_name: str | None = None) -> dict:
    """Run filters in order and save the result as a new PLY in scans/ (the input is kept).

    steps: e.g. [{"filter": "remove_spikes", "threshold_mm": 0.5},
                 {"filter": "bilateral", "sigma_mm": 0.6, "region": {"z_min": 3, "z_max": 24}}]
    Each step reports points before/after, how many points moved and by how much,
    and the roughness (mm) inside its region before and after.
    output_name: file name for the result (default: <input>_<filters>.ply).
    """
    try:
        p = _cloud_path(path)
        cloud = pf.load(p, _negative())
        out, report = pf.apply(cloud, steps)
        if output_name:
            name = pathlib.Path(output_name).with_suffix(".ply").name
        else:
            name = f"{p.stem}_" + "+".join(s.get("filter", "?") for s in steps) + ".ply"
        dest = ROOT / "scans" / name
        k = 2
        while dest.exists():
            dest = ROOT / "scans" / f"{pathlib.Path(name).stem}-{k}.ply"
            k += 1
        pf.save(out, dest)
        return {"input": str(p), "output": str(dest), "steps": report, "result": pf.info(out)}
    except (OSError, ValueError, TypeError) as e:
        return {"error": str(e)}


def _free(name: str) -> pathlib.Path:
    """A path in scans/ that does not exist yet."""
    dest = ROOT / "scans" / pathlib.Path(name).with_suffix(".ply").name
    k = 2
    while dest.exists():
        dest = ROOT / "scans" / f"{pathlib.Path(name).stem}-{k}.ply"
        k += 1
    return dest


def _plan_report(r: dict) -> dict:
    return {"source": r["source"], "band_deg": list(r["band_deg"]),
            "patches": [{"id": i, "area_mm2": round(q["area_mm2"], 1), "facing_deg": round(q["normal_deg"], 1),
                         "z_mm": [round(z, 1) for z in q["z"]], "center_mm": [round(float(x), 1) for x in q["center"]],
                         "cells": q["cells"], "missing": q["missing"]} for i, q in enumerate(r["patches"])],
            "scans": r["scans"]}


@server.tool()
def check_faces(path: str, mode: str = "other", band_min_deg: float = mg.BAND_DEG[0],
                band_max_deg: float = mg.BAND_DEG[1], evidence: float = 0.25) -> dict:
    """Find the patches a scan cannot be trusted on and propose scans that would re-take them. Never moves the scanner.

    A patch is suspect where the surface turns band_min_deg..band_max_deg from the laser
    (there a glossy surface mirrors it into the receiver) and at least the share
    `evidence` of the points are missing or jumping. mode: "other" (rotary scan -> plane
    faces, plane scan -> rotary), "plane" or "rotary". Give the scans to rescan as they are.
    A plane scan needs the .faces.npz saved with it; without it, it is read as a rotary scan.
    """
    try:
        c = pf.load(_cloud_path(path), _negative())
        return _plan_report(mg.plan(c, (band_min_deg, band_max_deg), evidence, mode))
    except (OSError, ValueError) as e:
        return {"error": str(e)}


@server.tool()
def merge_clouds(paths: list[str], align: bool = True, keep_suspect: bool = False,
                 output_name: str | None = None) -> dict:
    """Merge scans of one object that was not moved between them, into a new PLY in scans/.

    Each point counts by its trust (angle to the laser, noise around it); suspect
    points give way to another scan's good ones, and places nobody saw well stay empty
    unless keep_suspect. align takes up small offsets between the scans (reported).
    The first rotary scan stays where it is; the others are fitted to it.
    """
    try:
        ps = [_cloud_path(p) for p in paths]
        out, rep = mg.merge([pf.load(p, _negative()) for p in ps], align=align, keep_suspect=keep_suspect)
        dest = _free(output_name or f"{ps[0].stem}_merged")
        pf.save(out, dest)
        return {"inputs": [str(p) for p in ps], "output": str(dest), **rep}
    except (OSError, ValueError) as e:
        return {"error": str(e)}


@server.tool()
async def rescan(path: str, scans: list[dict] | None = None, port: str = DEFAULT_PORT,
                 ctx: Context | None = None) -> dict:
    """Run the scans check_faces proposed for `path` and merge them with it. Moves real hardware.

    The object must still stand exactly where it stood for `path`: ask the user first.
    scans: all or some of check_faces' "scans" (default: plan them now). Every new scan is
    saved in scans/ on its own, then the merged cloud.
    """
    try:
        p = _cloud_path(path)
        base = pf.load(p, _negative())
        todo = scans if scans is not None else mg.plan(base)["scans"]
        for s in todo:
            mg.scan_units(s)
    except (OSError, ValueError, KeyError) as e:
        return {"error": f"{type(e).__name__}: {e}"}
    if not todo:
        return {"message": "nothing to re-scan: no suspect patches"}
    if not _busy.acquire(blocking=False):
        return {"error": "the scanner is busy with another call"}
    lines: list[str] = []

    def work():
        lpx, log, cap = _open(port, "rescan")
        got, files = [], []
        try:
            for i, s in enumerate(todo):
                lines.append(f"scan {i + 1}/{len(todo)}: {s['mode']}")
                c = mg.run_scan(lpx, s, lines.append, negative=_negative())
                if c is not None:
                    dest = _free(f"{cap.stem.split('_')[0]}_rescan{i + 1}")
                    pf.save(c, dest); got.append(c); files.append(str(dest))
        finally:
            lpx.close(); log.close()
        if not got:
            return {"error": "the re-scans saw nothing", "log": str(cap)}
        out, rep = mg.merge([base] + got)
        dest = _free(f"{p.stem}_merged")
        pf.save(out, dest)
        return {"rescans": files, "output": str(dest), **rep, "log": str(cap)}

    try:
        return await _run_scan(work, lines, ctx)
    except (LPXError, OSError, ValueError) as e:
        return {"error": str(e), "messages": lines[-5:]}
    finally:
        _busy.release()


@server.tool()
def make_mesh(path: str, gap: float = 0.5, detail: float = 0.7, solid: bool = False,
              binary: bool = True, output_name: str | None = None) -> dict:
    """Polygon mesh from a scan (.ply or Dr.PICZA3 .pij), saved as STL in scans/.

    Screened Poisson reconstruction with normals pointing away from the turntable
    axis. gap 0 (leave sparse parts open) .. 1 (close holes along the shape);
    detail 0 (light, fewer faces) .. 1 (keeps fine relief); solid closes the
    mesh top and bottom (watertight, with its volume reported).
    """
    try:
        p = _cloud_path(path)
        m, rep = pm.make_mesh(pf.load(p, _negative()), gap, detail, solid)
        name = pathlib.Path(output_name).with_suffix(".stl").name if output_name else \
            f"{p.stem}_mesh{'_solid' if solid else ''}.stl"
        dest = ROOT / "scans" / name
        k = 2
        while dest.exists():
            dest = ROOT / "scans" / f"{pathlib.Path(name).stem}-{k}.stl"
            k += 1
        pm.export_stl(m, dest, binary=binary)
        return {"input": str(p), "output": str(dest), **rep}
    except (OSError, ValueError) as e:
        return {"error": str(e)}


TOKEN_FILE = ROOT / ".picza_token"


def _token(given: str | None) -> str:
    tok = given or os.environ.get("PICZA_TOKEN")
    if tok:
        return tok
    if TOKEN_FILE.is_file():
        tok = TOKEN_FILE.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    tok = secrets.token_urlsafe(24)
    TOKEN_FILE.write_text(tok + "\n", encoding="utf-8")
    return tok


class BearerAuth:
    """ASGI middleware: every HTTP request needs "Authorization: Bearer <token>"."""

    def __init__(self, app, token: str):
        self.app, self.expected = app, f"Bearer {token}".encode()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            got = dict(scope.get("headers") or []).get(b"authorization", b"")
            if not hmac.compare_digest(got, self.expected):
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"text/plain; charset=utf-8"),
                                        (b"www-authenticate", b"Bearer")]})
                await send({"type": "http.response.body", "body": "token required\n".encode()})
                return
        await self.app(scope, receive, send)


def serve_http(host: str, port: int, token: str) -> None:
    import socket
    import uvicorn
    app = BearerAuth(server.streamable_http_app(host=host), token)
    names = {socket.gethostname()}
    try:
        names |= {a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)}
    except OSError:
        pass
    print(f"PICZA先生 (MCP over HTTP) — scanner on {DEFAULT_PORT}", file=sys.stderr)
    for n in sorted(names):
        print(f"  http://{n}:{port}/mcp", file=sys.stderr)
    print(f"  token: {token}", file=sys.stderr)
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    if ARGS.http:
        serve_http(ARGS.host, ARGS.port, _token(ARGS.token))
    else:
        server.run()
