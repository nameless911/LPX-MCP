#!/usr/bin/env python3
"""View / summarize / diff LPX-250 capture logs.

  py -3.12 tools/log_view.py captures/X.jsonl              # timeline
  py -3.12 tools/log_view.py captures/X.jsonl --hex        # with hex
  py -3.12 tools/log_view.py captures/X.jsonl --summary    # stats only
  py -3.12 tools/log_view.py --diff A.jsonl B.jsonl        # what changed between two runs

Chunks of the same direction closer than --gap seconds are merged into one
message. --max-bytes trims long messages (scan data) in the timeline.
"""
from __future__ import annotations

import argparse
import difflib
import pathlib
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lpxlog import DEV2HOST, HOST2DEV, Message, escape_ascii, merge_messages, printable_ratio, read_log  # noqa: E402


def fmt_msg(m: Message, show_hex: bool, max_bytes: int) -> str:
    arrow = "->" if m.dir == HOST2DEV else "<-"
    data = bytes(m.data)
    cut = len(data) > max_bytes > 0
    shown = data[:max_bytes] if cut else data
    s = f"{m.t_start:10.4f} {arrow} [{len(data):5d}B] {escape_ascii(shown)}"
    if cut:
        s += f" ...(+{len(data) - max_bytes}B)"
    if show_hex:
        s += "\n" + " " * 21 + shown.hex(" ")
    return s


def timeline(path: pathlib.Path, gap: float, show_hex: bool, max_bytes: int) -> None:
    for item in merge_messages(read_log(path), gap):
        if isinstance(item, Message):
            print(fmt_msg(item, show_hex, max_bytes))
        else:
            k = item.get("kind")
            if k == "marker":
                print(f"{item['t']:10.4f} ## {item['note']}")
            elif k == "modem":
                bits = " ".join(f"{a}={int(b)}" for a, b in item.items()
                                if a not in ("t", "wall", "kind"))
                print(f"{item['t']:10.4f} ~~ {bits}")
            elif k in ("open", "close", "error"):
                rest = {a: b for a, b in item.items() if a not in ("t", "wall", "kind")}
                print(f"{item['t']:10.4f} [{k}] {rest}")


def summary(path: pathlib.Path, gap: float) -> None:
    msgs = [m for m in merge_messages(read_log(path), gap) if isinstance(m, Message)]
    for d in (HOST2DEV, DEV2HOST):
        ms = [m for m in msgs if m.dir == d]
        total = b"".join(bytes(m.data) for m in ms)
        print(f"{d}: {len(ms)} messages, {len(total)} bytes, "
              f"printable {printable_ratio(total):.0%}")
        if total:
            top = Counter(total).most_common(8)
            print("   top bytes: " + ", ".join(f"{b:02x}({escape_ascii(bytes([b]))})x{n}" for b, n in top))
        starts = Counter(bytes(m.data[:2]) for m in ms)
        if starts:
            print("   common 2-byte heads: " + ", ".join(
                f"{escape_ascii(h)}x{n}" for h, n in starts.most_common(8)))


def diff(a: pathlib.Path, b: pathlib.Path, gap: float, max_bytes: int) -> None:
    def lines(p):
        return [("-> " if m.dir == HOST2DEV else "<- ") + escape_ascii(bytes(m.data[:max_bytes]))
                for m in merge_messages(read_log(p), gap) if isinstance(m, Message)]
    for line in difflib.unified_diff(lines(a), lines(b), str(a), str(b), lineterm="", n=2):
        print(line)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", nargs="?", type=pathlib.Path)
    ap.add_argument("--diff", nargs=2, type=pathlib.Path, metavar=("A", "B"))
    ap.add_argument("--gap", type=float, default=0.02)
    ap.add_argument("--hex", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--max-bytes", type=int, default=120)
    a = ap.parse_args()
    if a.diff:
        diff(*a.diff, a.gap, a.max_bytes)
    elif a.log is None:
        ap.error("give a log file or --diff A B")
    elif a.summary:
        summary(a.log, a.gap)
    else:
        timeline(a.log, a.gap, a.hex, a.max_bytes)
    return 0


if __name__ == "__main__":
    sys.exit(main())
