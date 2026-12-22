#!/usr/bin/env python3
"""自動保存：開いているスキャンリストを、ときどき autosave/ に書いておく。

PICZA先生が落ちても、次に起動したときに前の作業へ戻れるようにするためのもの。
ふつうに閉じたら消す。中身はスキャンリストの全部（点群の格子とポリゴン、名前、
スキャン条件、表示するか）で、1 つの .npz に入れる。
"""
from __future__ import annotations

import json
import os
import pathlib

import numpy as np

from picza_doc import Obj
from picza_filters import Cloud

INTERVAL_S = 30                                   # how often to look for changes


def snapshot(objs, current) -> dict:
    """The arrays to write (call on the GUI thread: objects are immutable, so this is cheap)."""
    meta, arrays = [], {}
    for k, o in enumerate(objs):
        m = {"name": o.name, "info": o.info, "visible": o.visible}
        if o.cloud is not None:
            arrays[f"G{k}"] = o.cloud.G
            m["cloud"] = {"dz": o.cloud.dz, "step": o.cloud.step, "name": o.cloud.name, "own": o.cloud.own_angle}
            if o.cloud.faces:
                m["cloud"]["faces"] = [(f.angle, f.dx, f.dz) for f in o.cloud.faces]
                arrays.update({f"D{k}_{i}": f.D for i, f in enumerate(o.cloud.faces)})
        if o.mesh is not None:
            arrays[f"V{k}"] = np.asarray(o.mesh.vertices)
            arrays[f"F{k}"] = np.asarray(o.mesh.faces)
        meta.append(m)
    arrays["meta"] = np.frombuffer(json.dumps({"objs": meta, "current": current}).encode(), np.uint8)
    return arrays


def write(path: pathlib.Path, arrays: dict):
    """Write next to the old file, then swap: a crash mid-write leaves the old one whole."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def read(path: pathlib.Path) -> tuple[list[Obj], int]:
    with np.load(path) as z:
        meta = json.loads(bytes(z["meta"]).decode())
        objs = []
        for k, m in enumerate(meta["objs"]):
            cloud = mesh = None
            if "cloud" in m:
                c = m["cloud"]
                cloud = Cloud(z[f"G{k}"], c["dz"], c["step"], c.get("name", ""), own_angle=c.get("own", False))
                if c.get("faces"):
                    from picza_merge import Face
                    cloud.faces = [Face(z[f"D{k}_{i}"], *f) for i, f in enumerate(c["faces"])]
            if f"V{k}" in z:
                import trimesh
                mesh = trimesh.Trimesh(z[f"V{k}"], z[f"F{k}"], process=False)
            objs.append(Obj(m["name"], cloud=cloud, mesh=mesh, visible=m["visible"], info=m["info"]))
    return objs, meta["current"]
