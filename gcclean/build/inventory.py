"""The athlete roster: one row per athlete zip, with its SHA-256 so a later reader can check it
has the same source files."""

from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from gcclean.common import halt

ORIGINAL_KEY_SCHEMA = {"athlete_id": pl.Utf8, "filename": pl.Utf8, "file_hash": pl.Utf8}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_original_key(gcod_path: Path) -> pl.DataFrame:
    """Hash every athlete zip, in sorted file-name order. The athlete id is the zip's stem."""
    zips = sorted(gcod_path.glob("*.zip"))
    if not zips:
        halt(f"no zip files found in {gcod_path}")
    rows = []
    for i, z in enumerate(zips, 1):
        if i % 500 == 0:
            print(f"  hashing {i}/{len(zips)}")
        rows.append({"athlete_id": z.stem, "filename": z.name, "file_hash": _sha256(z)})
    df = pl.DataFrame(rows, schema=ORIGINAL_KEY_SCHEMA)
    # A brace in an id would make two spellings of one athlete downstream.
    if df.filter(pl.col("athlete_id").str.contains(r"[{}]")).height:
        halt("athlete zip names contain braces")
    return df
