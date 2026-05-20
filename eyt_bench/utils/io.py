"""IO + small helpers shared by the pipeline."""
from __future__ import annotations
import json
import threading
from pathlib import Path
from typing import Any, Iterable, Iterator


import yaml


def read_yaml(p: str | Path) -> dict:
    with open(p, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(p: str | Path) -> Iterator[dict]:
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(p: str | Path, rows: Iterable[dict]) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(p: str | Path, obj: Any) -> None:
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


class JsonlAppender:
    """Thread-safe append-one-row-at-a-time writer.

    Designed for resume: every completed task is fsync'd to disk
    immediately, so a Ctrl-C / OOM / gateway storm can't lose more than
    the in-flight tasks. ``done_ids`` exposes the seed_ids already on
    disk so the caller can skip them on a re-run.
    """

    def __init__(self, path: str | Path, id_field: str = "seed_id"):
        self.path = Path(path)
        self.id_field = id_field
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done_ids: set[str] = set()
        if self.path.exists():
            with open(self.path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        # An interrupted write may have left a partial last
                        # line. Truncate it on next open by rewriting only
                        # the valid prefix.
                        continue
                    sid = obj.get(id_field)
                    if sid is not None:
                        self.done_ids.add(sid)
            self._rewrite_valid_only()

    def _rewrite_valid_only(self) -> None:
        """Re-emit only the cleanly-parsable rows, so any partial trailing
        line from an interrupted process is dropped. Cheap because we
        already loaded them into ``done_ids``.
        """
        rows: list[dict] = []
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            try:
                import os
                os.fsync(f.fileno())
            except Exception:  # noqa: BLE001
                pass
        tmp.replace(self.path)

    def append(self, row: dict) -> None:
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                try:
                    import os
                    os.fsync(f.fileno())
                except Exception:  # noqa: BLE001
                    pass
            sid = row.get(self.id_field)
            if sid is not None:
                self.done_ids.add(sid)


def deep_update(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(p: str | Path) -> dict:
    """YAML loader with single-level `_base_:` include for composition."""
    cfg = read_yaml(p)
    if "_base_" in cfg:
        base = load_config(Path(p).parent / cfg.pop("_base_"))
        cfg = deep_update(base, cfg)
    return cfg
