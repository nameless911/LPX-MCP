"""Shared helpers for LPX-250 serial capture logs (JSON Lines).

Each line of a capture file is one JSON object:
  {"t": 1.234567, "wall": "2026-12-15T09:00:00.123", "kind": "data",
   "dir": "host>dev" | "dev>host", "hex": "1b 2e ...", "ascii": "..."}
Other kinds: "open", "close", "modem", "marker", "error".
"""
from __future__ import annotations

import datetime
import json
import pathlib
import threading
import time
from dataclasses import dataclass, field
from typing import Iterable, Iterator

HOST2DEV = "host>dev"
DEV2HOST = "dev>host"


def escape_ascii(data: bytes) -> str:
    """Printable ASCII as-is, common controls as \\r \\n \\t, the rest as \\xNN."""
    out = []
    for b in data:
        if b == 0x0D:
            out.append("\\r")
        elif b == 0x0A:
            out.append("\\n")
        elif b == 0x09:
            out.append("\\t")
        elif b == 0x5C:
            out.append("\\\\")
        elif 0x20 <= b < 0x7F:
            out.append(chr(b))
        else:
            out.append(f"\\x{b:02x}")
    return "".join(out)


def printable_ratio(data: bytes) -> float:
    if not data:
        return 0.0
    ok = sum(1 for b in data if 0x20 <= b < 0x7F or b in (0x09, 0x0A, 0x0D))
    return ok / len(data)


class CaptureLog:
    """Thread-safe JSONL writer."""

    def __init__(self, path: pathlib.Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._f = open(path, "a", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()
        self._t0 = time.perf_counter()
        self.listeners = []          # callables given each record as it is written (e.g. a serial monitor)

    def write(self, kind: str, **fields) -> None:
        rec = {
            "t": round(time.perf_counter() - self._t0, 6),
            "wall": datetime.datetime.now().isoformat(timespec="milliseconds"),
            "kind": kind,
            **fields,
        }
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            self._f.write(line + "\n")
        for fn in self.listeners:
            fn(rec)

    def data(self, direction: str, chunk: bytes) -> None:
        self.write("data", dir=direction, n=len(chunk), hex=chunk.hex(" "),
                   ascii=escape_ascii(chunk))

    def close(self) -> None:
        with self._lock:
            self._f.close()


def read_log(path: pathlib.Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{n}: bad JSON ({e})")


@dataclass
class Message:
    """Consecutive same-direction chunks merged into one logical message."""
    dir: str
    t_start: float
    t_end: float
    data: bytearray = field(default_factory=bytearray)

    @property
    def ascii(self) -> str:
        return escape_ascii(bytes(self.data))

    @property
    def hex(self) -> str:
        return bytes(self.data).hex(" ")


def merge_messages(records: Iterable[dict], gap: float = 0.02) -> list[Message | dict]:
    """Merge data chunks of the same direction separated by < gap seconds.

    Non-data records (marker, modem, ...) are passed through as dicts and
    always break a message.
    """
    out: list[Message | dict] = []
    cur: Message | None = None
    for r in records:
        if r.get("kind") != "data":
            cur = None
            out.append(r)
            continue
        chunk = bytes.fromhex(r["hex"])
        if cur is not None and cur.dir == r["dir"] and r["t"] - cur.t_end < gap:
            cur.data.extend(chunk)
            cur.t_end = r["t"]
        else:
            cur = Message(r["dir"], r["t"], r["t"], bytearray(chunk))
            out.append(cur)
    return out
