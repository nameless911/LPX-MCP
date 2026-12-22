#!/usr/bin/env python3
"""A log of every packet that arrived short or damaged, kept to find out why.

captures/faults.jsonl gets one line per event, from every program that uses
picza_sensei.LPX (GUI, MCP, command line):
  kind "fault"  which packet, the bytes that came and (after ESC D) the right ones, where bytes
                are missing, Windows' own error flags for the port, the RTS/CTS lines, and how
                the bytes trickled in
  kind "scan"   one per scan with packets: how many went well, to get a rate

  py -3.12 tools/picza_faults.py             the table, with what Windows logged around each fault
  py -3.12 tools/picza_faults.py --backfill  first add the faults found in older captures

How to read the flags: "overrun" = the port's small hardware buffer filled up because Windows
was late to empty it (busy PC, a driver holding interrupts); "rx-full" = the program was late;
"framing" / "parity" = the signal itself was damaged (cable, noise, wrong speed); none, with bytes
missing = lost before the port, or the flag was not reported.

Found on 2026-12-22: all 13 faults so far came while a failing SSD in the same PC was throwing
errors (12 within 2 s; the 13th waited out a 15 s timeout that began among them): 12 of 507 packets
near such errors, 1 of 42539 away from them. So look at the "disk 7" events first.
"""
from __future__ import annotations

import collections
import datetime
import json
import os
import pathlib
import subprocess
import sys
import threading

ROOT = pathlib.Path(__file__).resolve().parent.parent
FILE = pathlib.Path(os.environ.get("PICZA_FAULTS", ROOT / "captures" / "faults.jsonl"))
FLAGS = {0x01: "rx-full", 0x02: "overrun", 0x04: "parity", 0x08: "framing", 0x10: "break"}
_lock = threading.Lock()
_seen: collections.Counter = collections.Counter()      # flags seen per port handle since take_flags


def watch_port_errors() -> None:
    """Keep the error flags that pyserial reads and throws away at every read (Windows only)."""
    try:
        from serial import serialwin32
    except ImportError:
        return
    api = serialwin32.win32
    real = api.ClearCommError
    if getattr(real, "_picza", False):
        return

    def clear(handle, flags, stat):
        ok = real(handle, flags, stat)
        v = flags._obj.value if flags is not None else 0
        for bit in FLAGS:
            if v & bit:
                _seen[(int(handle), bit)] += 1
        return ok
    clear._picza = True
    api.ClearCommError = clear


def take_flags(port) -> dict:
    """{name: times} for this port since the last call."""
    h = getattr(port, "_port_handle", None)
    if h is None:
        return {}
    out = {}
    for bit, name in FLAGS.items():
        n = _seen.pop((int(h), bit), 0)
        if n:
            out[name] = n
    return out


def lines(port) -> dict:
    out = {}
    for n in ("cts", "dsr", "cd", "ri"):
        try:
            out[n] = int(getattr(port, n))
        except Exception:  # noqa: BLE001  (a port that cannot say)
            pass
    return out


def gap(got: bytes, good: bytes) -> dict:
    """Where bytes went missing: the longest start and end that agree with the right packet."""
    a = 0
    while a < min(len(got), len(good)) and got[a] == good[a]:
        a += 1
    b = 0
    while b < min(len(got), len(good)) - a and got[-1 - b] == good[-1 - b]:
        b += 1
    lost = len(good) - len(got)
    return {"lost": lost, "same_start": a, "same_end": b, "one_gap": lost > 0 and a + b >= len(got),
            "changed": 0 if lost else sum(x != y for x, y in zip(got, good))}


def append(rec: dict) -> None:
    """Never lets a logging problem stop a scan."""
    try:
        with _lock:
            FILE.parent.mkdir(parents=True, exist_ok=True)
            with open(FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps({"kind": rec["kind"], "wall": datetime.datetime.now().isoformat(timespec="milliseconds"), **rec},
                                   ensure_ascii=False) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------- reading it back
def load() -> list[dict]:
    if not FILE.exists():
        return []
    out = []
    for line in open(FILE, encoding="utf-8"):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def backfill() -> int:
    """Faults in captures from before this log. The reply to a request (ESC G, or ESC D for the
    same packet again) is everything up to the next thing the host sends: some logs hold it in pieces."""
    import struct
    old = load()
    known = {(r.get("capture"), r.get("packet"), r.get("got")) for r in old if r["kind"] == "fault"}
    counted = {r.get("capture") for r in old if r["kind"] == "scan"}
    added = 0
    for f in sorted((ROOT / "captures").glob("*.jsonl")):
        if f == FILE:
            continue
        good = bad = 0
        ask, buf, broken, last = None, b"", None, None

        def finish():
            nonlocal good, bad, broken, added
            if ask is None or not buf:
                return
            why = "" if len(buf) >= 128 else f"short packet: {len(buf)} bytes"
            if len(buf) == 128:
                w = struct.unpack(">64H", buf)
                why = "" if (sum(w[:63]) + w[63]) & 0xFFFF == 0xFFFF else "packet checksum mismatch"
            if len(buf) < 100 and not good:
                return                                     # not a data packet
            rec = broken
            if rec is not None and not why:
                rec.update(good=buf.hex(" "), gap=gap(bytes.fromhex(rec["got"]), buf), resent=True)
            if rec is not None and (rec["capture"], rec["packet"], rec["got"]) not in known:
                append(rec); added += 1
            broken = None
            if why:
                bad += 1
                broken = {"kind": "fault", "wall": last, "capture": f.name, "packet": good + 1, "why": why,
                          "n": len(buf), "got": buf.hex(" "), "resent": False, "source": "backfill"}
            else:
                good += 1
        for line in open(f, encoding="utf-8", errors="replace"):
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("kind") != "data":
                continue
            if d["dir"] == "host>dev":
                finish()
                ask, buf = (d if d["hex"] in ("1b 47", "1b 44") else None), b""
            elif ask is not None:
                buf += bytes.fromhex(d["hex"]); last = d["wall"]
        finish()
        if broken is not None and (f.name, broken["packet"], broken["got"]) not in known:
            append(broken); added += 1
        if good and f.name not in counted:
            append({"kind": "scan", "wall": last, "capture": f.name, "packets": good, "faults": bad, "source": "backfill"})
    return added


def windows_events(whens: list[str], before_s: int = 20, after_s: int = 5) -> list[dict]:
    """What Windows' System log says around each moment: {"provider id": count} per moment."""
    if not whens:
        return []
    ts = [datetime.datetime.fromisoformat(w) for w in whens]
    a = (min(ts) - datetime.timedelta(seconds=before_s)).isoformat(timespec="seconds")
    b = (max(ts) + datetime.timedelta(seconds=after_s)).isoformat(timespec="seconds")
    ps = (f"Get-WinEvent -FilterHashtable @{{LogName='System';StartTime='{a}';EndTime='{b}'}} -ErrorAction SilentlyContinue"
          " | ForEach-Object { $_.TimeCreated.ToString('yyyy-MM-ddTHH:mm:ss.fff') + '|' + $_.ProviderName + ' ' + $_.Id }")
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                           errors="replace", timeout=300)
    except (OSError, subprocess.TimeoutExpired):
        return [{} for _ in ts]
    ev = [(datetime.datetime.fromisoformat(t), n) for t, _, n in (x.partition("|") for x in r.stdout.splitlines()) if n]
    return [dict(collections.Counter(n for e, n in ev if -before_s <= (e - t).total_seconds() <= after_s)) for t in ts]


def main() -> int:
    if "--backfill" in sys.argv:
        print("added from older captures:", backfill())
    recs = load()
    scans = [r for r in recs if r["kind"] == "scan"]
    faults = [r for r in recs if r["kind"] == "fault"]
    good = sum(s["packets"] for s in scans)
    print(f"{len(faults)} faults; {good} packets in {len(scans)} logged scans")
    if len(faults) > 20:
        print("the last 20:")
    shown = faults[-20:]
    for r, ev in zip(shown, windows_events([r["wall"] for r in shown])):
        print(f"\n{r['wall']}  {r.get('capture')}  packet {r['packet']}  {r['why']}")
        if r.get("gap"):
            g = r["gap"]
            print(f"  missing {g['lost']} bytes" + (f", one gap after byte {g['same_start']}" if g["one_gap"] else
                  f", {g['changed']} bytes changed" if not g["lost"] else ", in more than one place"))
        print(f"  port flags {r.get('flags', 'not recorded')}  lines {r.get('lines', 'not recorded')}"
              f"  longest silence inside the packet {r.get('stall_ms', '?')} ms")
        print("  Windows events, 20 s before to 5 s after:", ", ".join(f"{k} x{v}" for k, v in ev.items()) or "none")
    return 0


if __name__ == "__main__":
    sys.exit(main())
