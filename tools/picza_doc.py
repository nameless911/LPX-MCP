#!/usr/bin/env python3
"""What is open in PICZA先生: Dr.PICZA3's スキャンリスト, with undo / redo.

Each object is one scan (a radius grid, picza_filters.Cloud) and, once made,
its polygon mesh (a trimesh.Trimesh). Objects are never changed in place:
an edit makes a new object, so an undo step is just the earlier list.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace

_uid = itertools.count(1)


@dataclass(frozen=True)
class Obj:
    name: str
    cloud: object = None                 # picza_filters.Cloud or None
    mesh: object = None                  # trimesh.Trimesh or None
    visible: bool = True
    info: str = ""                       # スキャン条件 (shown in the scan list)
    parts: tuple = field(default=(), compare=False)   # of a solid made from several scans: ((name, cloud), ...)
    why: object = field(default=None, compare=False)  # and what each scan had to do with it (Why)
    uid: int = field(default_factory=lambda: next(_uid))

    def changed(self, **kw) -> "Obj":
        """A new object with these fields changed (same uid: it is the same scan)."""
        return replace(self, **kw)


@dataclass(frozen=True)
class Why:
    patches: list                        # picza_holes.Patch, biggest first
    points: object                       # the merged points, N x 3
    of: object                           # each point's patch number, -1 for none
    names: tuple                         # the scans, in the order the patches count them
    trace: dict                          # every measured point and what became of it (merge_points)


class Document:
    def __init__(self, undo_limit: int = 30):
        self.objs: list[Obj] = []
        self.current = -1
        self.undo_stack: list[tuple[list[Obj], int, str]] = []
        self.redo_stack: list[tuple[list[Obj], int, str]] = []
        self.undo_limit = undo_limit
        self.dirty = False

    # ---- history
    def _push(self, what: str):
        self.undo_stack.append((list(self.objs), self.current, what))
        del self.undo_stack[:-self.undo_limit]
        self.redo_stack.clear()
        self.dirty = True

    def undo(self) -> str | None:
        if not self.undo_stack:
            return None
        objs, cur, what = self.undo_stack.pop()
        self.redo_stack.append((list(self.objs), self.current, what))
        self.objs, self.current = objs, cur
        return what

    def redo(self) -> str | None:
        if not self.redo_stack:
            return None
        objs, cur, what = self.redo_stack.pop()
        self.undo_stack.append((list(self.objs), self.current, what))
        self.objs, self.current = objs, cur
        return what

    # ---- edits (each one undoable)
    def add(self, obj: Obj, what: str = "追加"):
        self._push(what)
        self.objs.append(obj)
        self.current = len(self.objs) - 1

    def remove(self, i: int, what: str = "削除"):
        self._push(what)
        del self.objs[i]
        self.current = min(self.current, len(self.objs) - 1)

    def replace_many(self, new: dict[int, Obj], what: str):
        """new: {index: object}."""
        self._push(what)
        for i, o in new.items():
            self.objs[i] = o

    def set(self, i: int, obj: Obj, what: str):
        self.replace_many({i: obj}, what)

    def clear(self):
        self.objs, self.current = [], -1
        self.undo_stack.clear(); self.redo_stack.clear()
        self.dirty = False

    # ---- views (no history: showing and hiding is not an edit)
    def set_visible(self, i: int, on: bool):
        self.objs[i] = self.objs[i].changed(visible=on)

    def rename(self, i: int, name: str):
        self.objs[i] = self.objs[i].changed(name=name)

    @property
    def cur(self) -> Obj | None:
        return self.objs[self.current] if 0 <= self.current < len(self.objs) else None

    def visible(self):
        return [(i, o) for i, o in enumerate(self.objs) if o.visible]
