#!/usr/bin/env python3
"""Replay host->device messages from a capture straight to the LPX-250.

Safety first: by default every message is shown and needs y/n before it is
sent, and replies are logged to captures/*_replay.jsonl. If the scanner goes
into its error state (orange blink) on bad data, stop and reset it before
continuing.

  py -3.12 tools/replay.py captures/X.jsonl --list
  py -3.12 tools/replay.py captures/X.jsonl --port COM9 --rtscts --dsrdtr --only 0 1 2
  py -3.12 tools/replay.py captures/X.jsonl --port COM9 --rtscts --dsrdtr --yes   # no prompts
"""
from __future__ import annotations

import argparse
import datetime
import pathlib
import sys
import time

import serial

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lpxlog import DEV2HOST, HOST2DEV, CaptureLog, Message, escape_ascii, merge_messages, read_log  # noqa: E402

PARITY = {"N": serial.PARITY_NONE, "E": serial.PARITY_EVEN, "O": serial.PARITY_ODD}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log", type=pathlib.Path)
    ap.add_argument("--list", action="store_true", help="list host->dev messages and exit")
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--parity", default="N", choices=list(PARITY))
    ap.add_argument("--rtscts", action="store_true", help="RTS/CTS hardware flow control")
    ap.add_argument("--dsrdtr", action="store_true", help="DTR/DSR hardware flow control (Dr.PICZA3 uses both)")
    ap.add_argument("--gap", type=float, default=0.02)
    ap.add_argument("--only", type=int, nargs="*", help="indexes to send (from --list)")
    ap.add_argument("--wait", type=float, default=0.5, help="seconds to collect replies")
    ap.add_argument("--keep-timing", action="store_true", help="reproduce original delays")
    ap.add_argument("--yes", action="store_true", help="send without asking each time")
    a = ap.parse_args()

    msgs = [m for m in merge_messages(read_log(a.log), a.gap)
            if isinstance(m, Message) and m.dir == HOST2DEV]
    if a.list or not a.port:
        for i, m in enumerate(msgs):
            print(f"[{i:3d}] t={m.t_start:9.4f} {len(m.data):5d}B  {escape_ascii(bytes(m.data[:100]))}")
        if not a.port and not a.list:
            print("\n(--port not given: listing only)")
        return 0

    picked = [(i, msgs[i]) for i in (a.only if a.only is not None else range(len(msgs)))]
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    out = a.log.parent / f"{stamp}_{a.log.stem}_replay.jsonl"
    log = CaptureLog(out)
    port = serial.Serial(a.port, a.baud, parity=PARITY[a.parity], timeout=0.01,
                         rtscts=a.rtscts, dsrdtr=a.dsrdtr, write_timeout=2)
    log.write("open", device=a.port, baud=a.baud, parity=a.parity,
              rtscts=a.rtscts, dsrdtr=a.dsrdtr, source=str(a.log))
    print(f"replaying {len(picked)} message(s) to {a.port} @ {a.baud}; log: {out}")

    prev_t = None
    try:
        for i, m in picked:
            data = bytes(m.data)
            print(f"\n[{i}] -> {escape_ascii(data[:200])}")
            if not a.yes:
                ans = input("send? [y/N/q] ").strip().lower()
                if ans == "q":
                    break
                if ans != "y":
                    continue
            if a.keep_timing and prev_t is not None:
                time.sleep(max(0.0, m.t_start - prev_t))
            prev_t = m.t_start
            log.write("marker", note=f"replay #{i}")
            port.write(data)
            log.data(HOST2DEV, data)
            deadline = time.time() + a.wait
            got = bytearray()
            while time.time() < deadline:
                chunk = port.read(port.in_waiting or 1)
                if chunk:
                    got.extend(chunk)
                    log.data(DEV2HOST, chunk)
                    deadline = time.time() + a.wait
            print(f"    <- [{len(got)}B] {escape_ascii(bytes(got[:200]))}")
    except KeyboardInterrupt:
        pass
    finally:
        log.write("close")
        port.close()
        log.close()
        print(f"saved: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
