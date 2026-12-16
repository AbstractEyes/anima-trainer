#!/usr/bin/env python3
"""
scene_buckets.py — Scene Bucketing orchestration for geolip_anima_trainer.

Evolves Subject Bucketing (dominant noun only) into multi-structural Scene Bucketing
for UnifiedFlowDiT (lucia-diffusion), Anima, and Sana:
  - Extracts scene features from structured Lucia scene documents, VLM/COCO JSON,
    plain-English captions, or folder-based `.txt` sidecars.
  - Builds deterministic, cross-rank-safe (blake2b, zero salted `hash()`) Scene Bucket
    manifests (`.parquet` or `.json`) carrying:
      `key`, `bucket`, `num_repeats`, `scene_type`, `complexity_tier`, `depth_layout`.
  - Delegates directly to the AbstractEyes `diffusion-pipe/utils/scene_bucket.py` engine
    when available, so trainer and orchestrator share one single source of truth.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .launch import find_diffusion_pipe


@dataclass
class SceneBucketConfig:
    """Configuration for building an offline Scene Bucketing manifest."""
    source_path: str                         # local parquet file/glob or folder of images+.txt
    out_manifest: str                        # output .parquet or .json path
    caption_column: str = "caption"          # parquet caption column (or JSON column)
    key_column: str | None = None            # optional explicit key column; defaults to row index / filename
    min_bucket_size: int = 8
    max_bucket_size: int = 512
    sim_threshold: float = 0.58
    balance_alpha: float = 0.5
    max_repeats: int = 4
    caption_extension: str = ".txt"


def _load_dp_scene_bucket_module(repo_root: str | Path | None = None):
    """Import diffusion-pipe's `utils/scene_bucket.py` cleanly without importing GPU deps."""
    train_py = find_diffusion_pipe(repo_root)
    mod_path = train_py.parent / "utils" / "scene_bucket.py"
    if not mod_path.is_file():
        raise FileNotFoundError(
            f"utils/scene_bucket.py not found under {train_py.parent}; "
            "update AbstractEyes/diffusion-pipe to a commit that includes Scene Bucketing."
        )
    dp_root = str(train_py.parent)
    if dp_root not in sys.path:
        sys.path.insert(0, dp_root)
    spec = importlib.util.spec_from_file_location("_dp_scene_bucket", str(mod_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_dp_scene_bucket"] = mod
    spec.loader.exec_module(mod)
    return mod


def _iter_source_records(cfg: SceneBucketConfig) -> list[dict[str, Any]]:
    """Read `(key, caption, optional metadata)` tuples from Parquet glob(s) or an image folder."""
    import glob

    src = Path(cfg.source_path).expanduser()
    records: list[dict[str, Any]] = []

    if src.is_dir():
        img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in img_exts)
        for p in files:
            cap_p = p.with_suffix(cfg.caption_extension)
            caption = cap_p.read_text(encoding="utf-8", errors="replace").strip() if cap_p.is_file() else ""
            records.append({"key": str(p.resolve()), "caption": caption})
        return records

    paths = sorted(glob.glob(str(src))) if any(ch in str(src) for ch in "*?[") else [str(src)]
    if not paths:
        raise FileNotFoundError(f"No source files matched: {cfg.source_path}")

    import pyarrow.parquet as pq

    for p_str in paths:
        pf = pq.ParquetFile(p_str)
        schema_names = set(pf.schema_arrow.names)
        cols = [c for c in (cfg.caption_column, cfg.key_column, "scene_doc", "lucia_scene", "coco_boxes", "boxes", "source") if c and c in schema_names]
        if cfg.caption_column not in schema_names:
            raise KeyError(f"Caption column {cfg.caption_column!r} missing in {p_str}; available={sorted(schema_names)}")
        row_idx = 0
        for batch in pf.iter_batches(batch_size=2048, columns=list(dict.fromkeys(cols))):
            d = batch.to_pydict()
            n = len(d[cfg.caption_column])
            for i in range(n):
                if cfg.key_column and cfg.key_column in d:
                    key = str(d[cfg.key_column][i])
                else:
                    key = f"{Path(p_str).name}#{row_idx}"
                rec: dict[str, Any] = {
                    "key": key,
                    "caption": d[cfg.caption_column][i] or "",
                }
                for opt in ("scene_doc", "lucia_scene", "coco_boxes", "boxes", "source"):
                    if opt in d and d[opt][i] is not None:
                        rec[opt] = d[opt][i]
                records.append(rec)
                row_idx += 1
    return records


def build_scene_manifest(
    cfg: SceneBucketConfig,
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic Scene Bucketing manifest via diffusion-pipe's `utils/scene_bucket.py`."""
    sb = _load_dp_scene_bucket_module(repo_root)
    records = _iter_source_records(cfg)
    if not records:
        raise ValueError(f"Zero records discovered from {cfg.source_path}")

    out_path = Path(cfg.out_manifest).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sb_cfg = sb.SceneBucketConfig(
        min_bucket_size=cfg.min_bucket_size,
        max_bucket_size=cfg.max_bucket_size,
        sim_threshold=cfg.sim_threshold,
        balance_alpha=cfg.balance_alpha,
        max_repeats=cfg.max_repeats,
    )
    manifest = sb.build_scene_manifest(records, sb_cfg)
    sb.write_scene_manifest(manifest, out_path)
    return {
        "manifest_path": str(out_path),
        "total_items": len(records),
        "num_buckets": manifest.get("num_buckets", 0),
        "bucket_summary": manifest.get("bucket_summary", {}),
    }


def summarize_scene_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Read a `.parquet` or `.json` Scene Bucketing manifest and return compact summary stats."""
    p = Path(manifest_path).expanduser().resolve()
    if p.suffix.lower() == ".json":
        raw = json.loads(p.read_text(encoding="utf-8"))
        rows_obj = raw.get("rows") if isinstance(raw, dict) else raw
        rows = list(rows_obj.values()) if isinstance(rows_obj, dict) else list(rows_obj)
    else:
        import pyarrow.parquet as pq
        rows = pq.read_table(str(p)).to_pylist()

    buckets = Counter(r.get("bucket", "unknown") for r in rows)
    tiers = Counter(r.get("complexity") or r.get("complexity_tier") or "unknown" for r in rows)
    layouts = Counter(r.get("depth_layout", "unknown") for r in rows)
    repeats = [int(r.get("num_repeats", 1)) for r in rows]
    return {
        "manifest_path": str(p),
        "num_rows": len(rows),
        "num_buckets": len(buckets),
        "top_buckets": buckets.most_common(12),
        "complexity_tiers": dict(tiers),
        "depth_layouts": dict(layouts),
        "min_repeats": min(repeats) if repeats else 0,
        "max_repeats": max(repeats) if repeats else 0,
        "effective_samples": sum(repeats),
    }
