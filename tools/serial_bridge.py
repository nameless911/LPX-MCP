#!/usr/bin/env python3
"""Man-in-the-middle serial bridge for sniffing Dr.PICZA3 <-> LPX-250.

  Dr.PICZA3 --(COM20)== com0com pair ==(COM21)-- this script --(COM9)-- LPX-250

Every byte in both directions is forwarded and logged to captures/*.jsonl.
Modem lines are mirrored across the bridge (com0com default wiring:
RTS->CTS, DTR->DSR/DCD), and every change is logged, so hardware flow
control keeps working and shows up in the log.

While running, type a note and press Enter to drop a "marker" into the log
(e.g. "SCAN pressed"). Ctrl+C to stop.

Baud following: Dr.PICZA3 talks at 9600 and, around a scan, sends
"PC0,128,115200;" / "PC0,50,9600;" to change the scanner's speed, then changes
its own port. When such a command passes host->dev, the bridge forwards it up
to the ';', waits until it has left COM9, and then switches COM9 to the new
speed (the com0com side has no real speed, so it is left alone). Each switch is
logged as kind "baud". Turn it off with --no-follow-baud.

Example:
  py -3.12 tools/serial_bridge.py --host COM21 --device COM9 --baud 9600 --label connect
"""
from __future__ import annotations

import argparse
import datetime
import pathlib
import re
import sys
import threading
import time

import serial

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lpxlog import DEV2HOST, HOST2DEV, CaptureLog, escape_ascii  # noqa: E402

PARITY = {"N": serial.PARITY_NONE, "E": serial.PARITY_EVEN, "O": serial.PARITY_ODD,
          "M": serial.PARITY_MARK, "S": serial.PARITY_SPACE}
STOPBITS = {"1": serial.STOPBITS_ONE, "1.5": serial.STOPBITS_ONE_POINT_FIVE,
            "2": serial.STOPBITS_TWO}

stop = threading.Event()

PC_CMD = re.compile(rb"PC(-?\d+),(\d+),(\d+);")
VALID_BAUDS = {300, 600, 1200, 2400, 4800, 9600, 19200, 38400, 57600, 115200}


class BaudFollower:
    """Watches the host->dev stream for "PCa,packet,baud;" and finds where it ends."""

    def __init__(self) -> None:
        self.tail = b""  # unmatched bytes kept so a command split across reads is still seen

    def feed(self, chunk: bytes) -> list[tuple[int, int, bytes]]:
        """Return (end offset in chunk, baud, command) for every complete PC command."""
        buf = self.tail + chunk
        hits = []
        last_end = 0
        for m in PC_CMD.finditer(buf):
            end = m.end() - len(self.tail)
            if end <= 0:
                continue
            hits.append((end, int(m.group(3)), m.group(0)))
            last_end = m.end()
        rest = buf[last_end:]
        self.tail = rest[-32:]
        return hits


def open_port(name: str, a: argparse.Namespace) -> serial.Serial:
    return serial.Serial(
        port=name,
        baudrate=a.baud,
        bytesize=a.bytesize,
        parity=PARITY[a.parity],
        stopbits=STOPBITS[a.stopbits],
        timeout=0.005,
        write_timeout=2,
        rtscts=False,   # lines are mirrored manually below
        dsrdtr=False,
        xonxoff=False,
    )


def switch_baud(dev: serial.Serial, baud: int, cmd: bytes, delay: float,
                log: CaptureLog) -> None:
    if baud not in VALID_BAUDS:
        log.write("error", where="baud", msg=f"ignored unusual baud {baud} in {cmd!r}")
        print(f"[warn] ignored unusual baud {baud} in {cmd!r}", file=sys.stderr, flush=True)
        return
    old = dev.baudrate
    dev.flush()          # wait until the PC command has left the driver
    # USB-serial chips (CH340 etc.) still hold bytes in their own FIFO after
    # flush() returns. Wait for the whole command (plus a FIFO's worth) to go
    # out on the wire at the old speed, or its tail is sent at the new speed.
    wire = (len(cmd) + 32) * 10 / old
    time.sleep(wire + delay)
    log.write("baud_wait", seconds=round(wire + delay, 4))
    if baud != old:
        dev.baudrate = baud
    log.write("baud", device_baud=baud, previous=old, cmd=cmd.decode("ascii"))
    print(f"[baud] COM side {old} -> {baud} after {cmd.decode('ascii')}", flush=True)


def pump(src: serial.Serial, dst: serial.Serial, direction: str,
         log: CaptureLog, echo: bool, follower: BaudFollower | None = None,
         switch_delay: float = 0.0) -> None:
    arrow = "->" if direction == HOST2DEV else "<-"
    while not stop.is_set():
        try:
            chunk = src.read(src.in_waiting or 1)
            if not chunk:
                continue
            hits = follower.feed(chunk) if follower else []
            pos = 0
            for end, baud, cmd in hits:
                dst.write(chunk[pos:end])
                pos = end
                switch_baud(dst, baud, cmd, switch_delay, log)
            if pos < len(chunk):
                dst.write(chunk[pos:])
            log.data(direction, chunk)
            if echo:
                print(f"{arrow} {escape_ascii(chunk)}", flush=True)
        except serial.SerialException as e:
            log.write("error", where=direction, msg=str(e))
            print(f"[error] {direction}: {e}", file=sys.stderr)
            stop.set()


def mirror_lines(host: serial.Serial, dev: serial.Serial, log: CaptureLog,
                 echo: bool) -> None:
    """host.cts = Dr.PICZA's RTS, host.dsr = Dr.PICZA's DTR (com0com wiring)."""
    last = None
    while not stop.is_set():
        try:
            state = {
                "host_rts": host.cts, "host_dtr": host.dsr,
                "dev_cts": dev.cts, "dev_dsr": dev.dsr,
                "dev_cd": dev.cd, "dev_ri": dev.ri,
            }
        except (serial.SerialException, OSError) as e:
            # Some drivers can't report modem lines; keep forwarding data anyway.
            log.write("error", where="modem", msg=f"modem line mirroring disabled: {e}")
            print(f"[warn] modem line mirroring disabled: {e}", file=sys.stderr)
            return
        if state != last:
            dev.rts = state["host_rts"]
            dev.dtr = state["host_dtr"]
            host.rts = state["dev_cts"]
            host.dtr = state["dev_dsr"]
            log.write("modem", **state)
            if echo:
                print("[modem] " + " ".join(f"{k}={int(v)}" for k, v in state.items()),
                      flush=True)
            last = state
        time.sleep(0.002)


def marker_input(log: CaptureLog) -> None:
    for line in sys.stdin:
        note = line.strip()
        if note:
            log.write("marker", note=note)
            print(f"[marker] {note}", flush=True)
        if stop.is_set():
            return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True, help="com0com side the script opens (e.g. COM21)")
    ap.add_argument("--device", required=True, help="real port of LPX-250 (e.g. COM9)")
    ap.add_argument("--baud", type=int, default=9600)
    ap.add_argument("--bytesize", type=int, default=8, choices=[5, 6, 7, 8])
    ap.add_argument("--parity", default="N", choices=list(PARITY))
    ap.add_argument("--stopbits", default="1", choices=list(STOPBITS))
    ap.add_argument("--label", default="capture", help="used in the log file name")
    ap.add_argument("--outdir", default=str(pathlib.Path(__file__).resolve().parent.parent / "captures"))
    ap.add_argument("--quiet", action="store_true", help="do not echo traffic to the console")
    ap.add_argument("--no-follow-baud", action="store_true",
                    help="keep COM9 at --baud even when a PC command changes the scanner's speed")
    ap.add_argument("--switch-delay", type=float, default=0.01,
                    help="seconds to wait after a PC command has been sent before switching COM9")
    a = ap.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    path = pathlib.Path(a.outdir) / f"{stamp}_{a.label}.jsonl"
    log = CaptureLog(path)

    try:
        dev = open_port(a.device, a)
        host = open_port(a.host, a)
    except serial.SerialException as e:
        print(f"[error] cannot open port: {e}", file=sys.stderr)
        log.write("error", where="open", msg=str(e))
        log.close()
        return 1

    log.write("open", host=a.host, device=a.device, baud=a.baud, bytesize=a.bytesize,
              parity=a.parity, stopbits=a.stopbits, label=a.label,
              follow_baud=not a.no_follow_baud, switch_delay=a.switch_delay)
    print(f"bridging {a.host} <-> {a.device} @ {a.baud} {a.bytesize}{a.parity}{a.stopbits}")
    print(f"log: {path}")
    print("type a note + Enter to add a marker, Ctrl+C to stop")

    echo = not a.quiet
    threads = [
        threading.Thread(target=pump, args=(host, dev, HOST2DEV, log, echo,
                                            None if a.no_follow_baud else BaudFollower(),
                                            a.switch_delay), daemon=True),
        threading.Thread(target=pump, args=(dev, host, DEV2HOST, log, echo), daemon=True),
        threading.Thread(target=mirror_lines, args=(host, dev, log, echo), daemon=True),
        threading.Thread(target=marker_input, args=(log,), daemon=True),
    ]
    for t in threads:
        t.start()
    try:
        while not stop.is_set():
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    stop.set()
    time.sleep(0.05)
    log.write("close")
    host.close()
    dev.close()
    log.close()
    print(f"saved: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
