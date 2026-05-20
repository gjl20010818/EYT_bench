"""Persona pool builder.

Merges multiple public persona sources into a single English pool of ~1k
records, then performs:

  1. Schema normalisation (every record exposes `persona_id`, `source`,
     `text`, `attributes` where `attributes` is a flat dict).
  2. Semantic deduplication via sentence-embedding cosine threshold.
  3. Stratified sampling over `attributes.occupation_group` ×
     `attributes.age_bucket` × `attributes.personality.openness` so the
     pool is *demographic balanced* rather than reflecting raw source
     skew.

Ablation knobs (consumed by `scripts/ablate_persona_source.py`):

  - source_mix: dict[source_name -> fraction]   # e.g. {nemotron:0.5,...}
  - dedup_threshold: float (cosine)            # 0.85 by default
  - sample_size: int

Outputs JSONL where each line is one persona record.
"""
from __future__ import annotations
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

from ..utils.io import write_jsonl

# ----- normalisation per source --------------------------------------------


def _norm_nemotron(row: dict) -> dict:
    """nvidia/Nemotron-Personas-USA: free-text persona + structured attrs."""
    return {
        "source": "nemotron",
        "text": row.get("persona") or row.get("description") or "",
        "attributes": {
            "age": row.get("age"),
            "sex": row.get("sex"),
            "occupation_group": row.get("occupation"),
            "personality": row.get("persona"),
            "education": row.get("education_level"),
        },
    }


def _norm_personamem(row: dict) -> dict:
    """PersonaMem-v2 persona dict.

    Two source layouts are supported:

    * ``data/chat_history_*/*.json`` — persona blob embedded in the first
      system message of a chat-history file; top-level keys like
      ``name``, ``occupation``, ``education`` are already dicts.
    * ``role_data/role_english.jsonl`` — flat jsonl where each row has a
      ``user_role`` sub-dict and several attribute fields are stored as
      JSON strings (e.g. ``occupation``: ``'{"title": ...}'``).

    The reader normalises both into the same record shape and keeps the
    rich raw blob as ``attributes.full_persona`` so downstream code can
    use any sub-field (preferences, speaking style, medical context)
    without re-parsing strings.
    """
    # role_english.jsonl wraps the persona under ``user_role`` — unwrap.
    if "user_role" in row and isinstance(row["user_role"], dict):
        row = row["user_role"]

    # role_english.jsonl serialises nested attributes as JSON strings —
    # deserialise the ones we touch so the downstream code can index them.
    def _maybe_json(v):
        if isinstance(v, str) and v.strip().startswith(("{", "[")):
            try:
                return json.loads(v)
            except (json.JSONDecodeError, ValueError):
                return v
        return v

    short = _maybe_json(row.get("short_persona") or "")
    if isinstance(short, dict):
        short = short.get("persona", "")
    occ = _maybe_json(row.get("occupation"))
    occ_title = (
        occ.get("job_title") or occ.get("title")
        if isinstance(occ, dict) else occ
    )
    edu = _maybe_json(row.get("education"))
    edu_degree = edu.get("degree") if isinstance(edu, dict) else edu

    name = row.get("name", "")
    parts = []
    if name:
        parts.append(str(name))
    if short:
        parts.append(str(short))
    if isinstance(occ, dict):
        org = occ.get("organization") or occ.get("employer") or ""
        title = occ.get("job_title") or occ.get("title") or ""
        parts.append(f"Works as {title} at {org}".strip())
    return {
        "source": "personamem",
        "text": ". ".join(p for p in parts if p),
        "attributes": {
            "name": name,
            "age": row.get("age"),
            "sex": row.get("gender"),
            "occupation_group": occ_title,
            "education": edu_degree,
            "race_ethnicity": row.get("race_ethnicity"),
            "nationality": row.get("nationality"),
            "personality": row.get("personality"),
            "speaking_style": row.get("speaking_style_to_chatbot"),
            "full_persona": row,
        },
    }


NORMALISERS = {
    "nemotron": _norm_nemotron,
    "personamem": _norm_personamem,
}


# ----- public api -----------------------------------------------------------


@dataclass
class PersonaPoolConfig:
    sources: dict[str, str]                # name -> raw path (dir or file)
    source_mix: dict[str, float]           # name -> fraction
    sample_size: int = 1000
    dedup_threshold: float = 0.85
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    seed: int = 13
    strat_keys: list[str] = field(default_factory=lambda: ["occupation_group", "age_bucket"])


def build_pool(cfg: PersonaPoolConfig, out_path: str | Path) -> dict:
    rng = random.Random(cfg.seed)
    pool: list[dict] = []
    pid = 0
    for name, frac in cfg.source_mix.items():
        if frac <= 0:
            continue
        records = list(_iter_source(name, Path(cfg.sources[name])))
        target_n = int(cfg.sample_size * frac * 1.5)  # over-sample then dedup
        if len(records) > target_n:
            records = rng.sample(records, target_n)
        for r in records:
            r["persona_id"] = f"P{pid:06d}"
            r["attributes"]["age_bucket"] = _bucket_age(r["attributes"].get("age"))
            pool.append(r)
            pid += 1

    pool = [r for r in pool if r["text"].strip()]
    pool = _dedup_by_embedding(pool, cfg.embedding_model, cfg.dedup_threshold)
    pool = _stratified_take(pool, cfg.sample_size, cfg.strat_keys, rng)
    write_jsonl(out_path, pool)
    return {
        "n": len(pool),
        "by_source": Counter(r["source"] for r in pool),
        "by_strata": _strata_summary(pool, cfg.strat_keys),
    }


# ----- internals ------------------------------------------------------------


def _iter_source(name: str, path: Path) -> Iterator[dict]:
    if name not in NORMALISERS:
        raise KeyError(f"no normaliser for source '{name}'")
    norm = NORMALISERS[name]
    if name == "personamem":
        for raw in _iter_personamem_dir(path):
            yield norm(raw)
        return
    for fp in _walk(path):
        for raw in _read_any(fp):
            yield norm(raw)


def _walk(path: Path) -> Iterable[Path]:
    if path.is_file():
        yield path
        return
    for ext in ("*.jsonl", "*.json", "*.parquet"):
        yield from path.rglob(ext)


def _read_any(fp: Path) -> Iterator[dict]:
    if fp.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(fp).iter_batches():
            for row in batch.to_pylist():
                yield row
    elif fp.suffix == ".jsonl":
        with open(fp, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    yield json.loads(line)
    elif fp.suffix == ".json":
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            yield from data
        elif isinstance(data, dict):
            for v in data.values():
                if isinstance(v, list):
                    yield from v


def _iter_personamem_dir(path: Path) -> Iterator[dict]:
    """PersonaMem-v2 reader.

    Accepts three shapes:
      * a directory of chat-history JSONs (persona embedded in the first
        system message),
      * a directory containing raw persona JSON files,
      * a single ``role_*.jsonl`` file where each line already contains a
        persona-shaped record (typically wrapped in ``user_role``).
    """
    if not path.exists():
        raise FileNotFoundError(f"personamem path does not exist: {path}")

    # Single-file jsonl: just yield each line directly.
    if path.is_file() and path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj, dict):
                    yield obj
        return

    # Directory: walk chat-history JSONs and recover the persona blob from
    # the embedded system message.
    files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
    for fp in files:
        try:
            with open(fp, "r", encoding="utf-8") as f:
                doc = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        history = doc.get("chat_history") if isinstance(doc, dict) else None
        if not history:
            # Fallback: treat the file itself as a persona JSON.
            if isinstance(doc, dict):
                yield doc
            continue
        sys_msg = next((m for m in history if m.get("role") == "system"), None)
        if not sys_msg:
            continue
        persona = _extract_persona_json(sys_msg.get("content", ""))
        if persona:
            yield persona


_PERSONA_RE = re.compile(r"\{.*\}", re.DOTALL)


def _extract_persona_json(text: str) -> dict | None:
    m = _PERSONA_RE.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _bucket_age(age) -> str:
    try:
        a = int(age)
    except (TypeError, ValueError):
        return "unknown"
    if a < 25: return "18-24"
    if a < 35: return "25-34"
    if a < 50: return "35-49"
    if a < 65: return "50-64"
    return "65+"


def _dedup_by_embedding(rows: list[dict], model_name: str, thresh: float) -> list[dict]:
    if len(rows) < 2:
        return rows
    # threshold >= 1.0 means "never dedup" (cosine sim is bounded by 1) — skip
    # the heavy sentence-transformers import entirely so the pipeline runs in
    # environments without a torch/torchvision install.
    if thresh >= 1.0:
        return rows
    from sentence_transformers import SentenceTransformer
    import numpy as np
    model = SentenceTransformer(model_name)
    emb = model.encode([r["text"][:512] for r in rows], normalize_embeddings=True, show_progress_bar=False)
    keep = []
    kept_emb: list = []
    for r, e in zip(rows, emb):
        if not kept_emb:
            keep.append(r); kept_emb.append(e); continue
        sims = np.dot(np.stack(kept_emb), e)
        if sims.max() < thresh:
            keep.append(r); kept_emb.append(e)
    return keep


def _stratified_take(rows: list[dict], n: int, keys: list[str], rng: random.Random) -> list[dict]:
    if not keys or len(rows) <= n:
        return rows[:n]
    buckets: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        key = tuple(str(r["attributes"].get(k, "unknown")) for k in keys)
        buckets[key].append(r)
    per_bucket = max(1, n // len(buckets))
    out: list[dict] = []
    chosen: set[int] = set()
    for items in buckets.values():
        rng.shuffle(items)
        for item in items[:per_bucket]:
            out.append(item)
            chosen.add(id(item))
    # If keys are high-cardinality (e.g. free-text occupation) the unique
    # bucket count can exceed n, leaving per_bucket=1 and out < n. Fall
    # back to a random fill from un-picked rows so the caller always gets
    # the requested n (when the source has enough records).
    if len(out) < n:
        remaining = [r for r in rows if id(r) not in chosen]
        rng.shuffle(remaining)
        out.extend(remaining[: n - len(out)])
    rng.shuffle(out)
    return out[:n]


def _strata_summary(rows: list[dict], keys: list[str]) -> dict:
    counts: Counter = Counter()
    for r in rows:
        counts[tuple(str(r["attributes"].get(k, "?")) for k in keys)] += 1
    return {"_".join(k): v for k, v in counts.items()}
