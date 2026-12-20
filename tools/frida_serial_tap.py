#!/usr/bin/env python3
"""Record Dr.PICZA3 <-> LPX-250 from inside Dr.PICZA3 (no virtual COM pair needed).

  Dr.PICZA3 --(COM1, as usual)-- LPX-250
       |
       +-- Frida hooks KernelBase's CreateFileW/A, ReadFile, WriteFile,
           GetOverlappedResult, SetCommState, EscapeCommFunction, CloseHandle

serial_bridge.py needs a com0com pair; on a PC with Secure Boot on, Windows
refuses com0com's driver (CodeIntegrity 3004, 2026-12-21). This records the
same bytes from inside the program instead, in the same JSON Lines format
(captures/*.jsonl, readable by log_view.py / replay.py / the decoders):
  kind "open"  : the COM port the program opened
  kind "data"  : dir host>dev (WriteFile) / dev>host (ReadFile), hex, ascii
  kind "baud"  : SetCommState with a new speed (device_baud, previous)
  kind "modem" : EscapeCommFunction (host_rts / host_dtr)
  kind "marker": a line typed here while it runs (e.g. "平面スキャン開始")

  py -3.12 tools/frida_serial_tap.py --label plane          # start Dr.PICZA3 and record
  py -3.12 tools/frida_serial_tap.py --attach --label plane # Dr.PICZA3 is already running

Type a note + Enter to drop a marker. Ctrl+C (or closing Dr.PICZA3) stops.
"""
from __future__ import annotations

import argparse
import datetime
import pathlib
import sys
import threading

import frida

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from lpxlog import DEV2HOST, HOST2DEV, CaptureLog  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DRPICZA = r"C:\Program Files (x86)\Dr.PICZA3\Program\DrPICZA.exe"

AGENT = r"""
const kb = Process.getModuleByName('kernelbase.dll');
const fn = n => kb.getExportByName(n);
const coms = new Map();             // handle -> port name
const notCom = new Set();           // handles already found not to be a serial port
const pending = new Map();          // OVERLAPPED* -> {h, buf} of a ReadFile still in flight
const P = Process.pointerSize;
const key = p => p.toString();
const GetCommState = new NativeFunction(fn('GetCommState'), 'int', ['pointer', 'pointer']);
const dcbBuf = Memory.alloc(64);

// Attached after the port was opened: a handle that GetCommState accepts is a serial port.
function known(h) {
  const k = key(h);
  if (coms.has(k)) return true;
  if (notCom.has(k)) return false;
  dcbBuf.writeU32(28);
  if (GetCommState(h, dcbBuf) !== 0) {
    coms.set(k, 'COM?');
    send({kind: 'open', port: 'COM? (opened before attach)', handle: k});
    send({kind: 'dcb', baud: dcbBuf.add(4).readU32(), flags: dcbBuf.add(8).readU32(),
          bytesize: dcbBuf.add(18).readU8(), parity: dcbBuf.add(19).readU8(), stopbits: dcbBuf.add(20).readU8()});
    return true;
  }
  notCom.add(k);
  return false;
}

function bytes(p, n) { return n > 0 ? p.readByteArray(n) : null; }
function isCom(path) { return /^(\\\\\.\\)?COM\d+$/i.test(path); }

function hookCreate(name, read) {
  Interceptor.attach(fn(name), {
    onEnter(a) { this.path = a[0].isNull() ? '' : read(a[0]); },
    onLeave(r) {
      if (!isCom(this.path) || r.equals(ptr(-1)) || coms.has(key(r))) return;
      const port = this.path.replace(/^\\\\\.\\/, '').toUpperCase();
      coms.set(key(r), port);
      send({kind: 'open', port: port, handle: key(r)});
    }
  });
}
hookCreate('CreateFileW', p => p.readUtf16String());
hookCreate('CreateFileA', p => p.readAnsiString());

Interceptor.attach(fn('WriteFile'), {
  onEnter(a) {
    if (!known(a[0])) return;
    const n = a[2].toUInt32();
    send({kind: 'data', dir: 'host>dev'}, bytes(a[1], n));
  }
});

Interceptor.attach(fn('ReadFile'), {
  onEnter(a) {
    this.h = key(a[0]);
    if (!known(a[0])) { this.h = null; return; }
    this.buf = a[1]; this.pn = a[3]; this.ov = a[4];
  },
  onLeave(r) {
    if (!this.h) return;
    if (r.toInt32() !== 0) {
      // done now: the count is in *lpNumberOfBytesRead, or OVERLAPPED.InternalHigh
      let n = 0;
      if (!this.pn.isNull()) n = this.pn.readU32();
      else if (!this.ov.isNull()) n = this.ov.add(P).readPointer().toUInt32();
      if (n) send({kind: 'data', dir: 'dev>host'}, bytes(this.buf, n));
    } else if (!this.ov.isNull()) {
      pending.set(key(this.ov), {h: this.h, buf: this.buf});   // ERROR_IO_PENDING: finished later
    }
  }
});

Interceptor.attach(fn('GetOverlappedResult'), {
  onEnter(a) { this.ov = key(a[1]); this.pn = a[2]; },
  onLeave(r) {
    const p = pending.get(this.ov);
    if (!p || r.toInt32() === 0) return;
    pending.delete(this.ov);
    const n = this.pn.isNull() ? 0 : this.pn.readU32();
    if (n) send({kind: 'data', dir: 'dev>host'}, bytes(p.buf, n));
  }
});

Interceptor.attach(fn('SetCommState'), {
  onEnter(a) {
    if (!known(a[0])) return;
    const d = a[1];                 // DCB: DCBlength, BaudRate, flags, ..., ByteSize@18, Parity@19, StopBits@20
    send({kind: 'dcb', baud: d.add(4).readU32(), flags: d.add(8).readU32(),
          bytesize: d.add(18).readU8(), parity: d.add(19).readU8(), stopbits: d.add(20).readU8()});
  }
});

const ESC = {3: ['rts', true], 4: ['rts', false], 5: ['dtr', true], 6: ['dtr', false]};
Interceptor.attach(fn('EscapeCommFunction'), {
  onEnter(a) {
    if (!known(a[0])) return;
    const e = ESC[a[1].toUInt32()];
    if (e) send({kind: 'modem', line: e[0], on: e[1]});
  }
});

Interceptor.attach(fn('CloseHandle'), {
  onEnter(a) {
    const k = key(a[0]);
    notCom.delete(k);
    if (coms.has(k)) { send({kind: 'close', port: coms.get(k)}); coms.delete(k); }
  }
});
send({kind: 'ready', arch: Process.arch});
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="drpicza", help="name part of the capture file")
    ap.add_argument("--attach", action="store_true", help="attach to a running DrPICZA.exe instead of starting it")
    ap.add_argument("--exe", default=DRPICZA)
    a = ap.parse_args()

    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    cap = ROOT / "captures" / f"{stamp}_tap_{a.label}.jsonl"
    log = CaptureLog(cap)
    done = threading.Event()
    state = {"baud": None, "rts": None, "dtr": None}

    def on_message(msg, data):
        if msg["type"] == "error":
            log.write("error", where="agent", text=msg.get("description", ""))
            print("agent error:", msg.get("description"), file=sys.stderr)
            return
        m = msg["payload"]
        k = m.pop("kind")
        if k == "data":
            if data:
                log.data(HOST2DEV if m["dir"] == "host>dev" else DEV2HOST, bytes(data))
        elif k == "dcb":
            if m["baud"] != state["baud"]:
                log.write("baud", device_baud=m["baud"], previous=state["baud"], via="SetCommState",
                          bytesize=m["bytesize"], parity=m["parity"], stopbits=m["stopbits"])
                print(f"  baud {state['baud']} -> {m['baud']}")
                state["baud"] = m["baud"]
        elif k == "modem":
            state[m["line"]] = m["on"]
            log.write("modem", host_rts=state["rts"], host_dtr=state["dtr"])
        elif k == "ready":
            print(f"hooked ({m['arch']}); recording to {cap.name}")
        else:
            log.write(k, **m)
            print(f"  {k} {m.get('port', '')}")

    dev = frida.get_local_device()
    if a.attach:
        pid = next((p.pid for p in dev.enumerate_processes() if p.name.lower() == "drpicza.exe"), None)
        if pid is None:
            print("DrPICZA.exe is not running", file=sys.stderr)
            return 1
        session = dev.attach(pid)
    else:
        pid = dev.spawn([a.exe], cwd=str(pathlib.Path(a.exe).parent))
        session = dev.attach(pid)
    session.on("detached", lambda reason, *_: (log.write("close", reason=str(reason)), done.set()))
    script = session.create_script(AGENT)
    script.on("message", on_message)
    script.load()
    if not a.attach:
        dev.resume(pid)
    log.write("open", program=pathlib.Path(a.exe).name, pid=pid, label=a.label, via="frida")

    def markers():
        for line in sys.stdin:
            if line.strip():
                log.write("marker", text=line.strip())
                print(f"  marker: {line.strip()}")
    threading.Thread(target=markers, daemon=True).start()
    try:
        while not done.wait(0.5):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        try:
            session.detach()
        except frida.InvalidOperationError:
            pass
        log.close()
    print("saved", cap)
    return 0


if __name__ == "__main__":
    sys.exit(main())
