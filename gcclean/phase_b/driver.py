"""Runs one phase B step: its READS projection, transform (per batch of athletes when the step
is batched) and finish. A batched step's transform sees each batch's rows only (every input that
carries the DECOMPOSES_BY column, filtered to the batch's athletes; the others whole), batches in
sorted athlete order. finish sees each frame output re-read from files of FINISH_CHUNK_ROWS rows.
Chunk sizes and batch order are fixed because floating-point sums accumulate over them and the
last bit of a result depends on them. An output that comes back lazy (from finish, or a batched
step's parts) is returned lazy, held in memory, and is written with sink_parquet, so a later step
reading the file sees fixed row groups."""

from __future__ import annotations

import inspect
import shutil
from pathlib import Path

import polars as pl

from gcclean.common import halt

FINISH_CHUNK_ROWS = 1_000_000
RECEIPT_KEY = "_receipt"


class PerAthlete:
    """The deposit's partitions as a step input, read per batch of athletes (ride_idx restored)."""

    def __init__(self, parts, columns: list[str]):
        self.parts, self.columns = parts, list(columns)

    def keys(self) -> list[str]:
        return list(self.parts.ids)

    def for_keys(self, keys: list[str]) -> pl.LazyFrame:
        frames = [self.parts.read(a, self.columns) for a in keys]
        return (pl.concat(frames, how="vertical") if frames
                else pl.DataFrame(schema=self.columns)).lazy()


def _by(step) -> str | None:
    by = getattr(step, "DECOMPOSES_BY", None)
    if by is None:
        return None
    if not isinstance(by, str):
        halt(f"{step.__name__}: DECOMPOSES_BY {by!r} is not one column")
    return by


def _collect(value):
    return value.collect() if isinstance(value, pl.LazyFrame) else value


def _held(value):
    """A lazy output, collected now (its files are about to go) but kept lazy."""
    return value.collect().lazy() if isinstance(value, pl.LazyFrame) else value


def _frame_names(step) -> list[str]:
    return [n for n, p in step.OUTPUTS.items() if p.endswith(".parquet")]


def run_step(step, inputs: dict, workdir: Path, batch_size: int | None = None) -> dict:
    """{output name: DataFrame or value} for one step. inputs: {READS name: LazyFrame or
    PerAthlete}; workdir is emptied and removed afterwards."""
    if set(inputs) != set(step.READS):
        halt(f"{step.__name__}: inputs {sorted(inputs)} differ from READS {sorted(step.READS)}")
    proj = {n: (v if isinstance(v, PerAthlete) else v.select(step.READS[n]))
            for n, v in inputs.items()}
    by = _by(step)
    keyed = {n for n in proj if by and by in step.READS[n]}
    frames = _frame_names(step)
    shutil.rmtree(workdir, ignore_errors=True)
    workdir.mkdir(parents=True)
    try:
        if batch_size:
            keys = set()
            for n in keyed:
                v = proj[n]
                keys |= set(v.keys() if isinstance(v, PerAthlete)
                            else v.select(by).unique().collect()[by].to_list())
            keys = sorted(keys)
            sources = {n: [] for n in frames}
            for i in range(0, len(keys), batch_size):
                chunk = keys[i:i + batch_size]
                batch = {n: (v.for_keys(chunk) if isinstance(v, PerAthlete)
                             else v.filter(pl.col(by).is_in(chunk)) if n in keyed else v)
                         for n, v in proj.items()}
                result = step.transform(batch)
                for n in frames:
                    p = workdir / "parts" / n / f"{i // batch_size:06d}.parquet"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    _collect(result[n]).write_parquet(p)
                    sources[n].append(p)
        else:
            whole = {n: (v.for_keys(v.keys()) if isinstance(v, PerAthlete) else v)
                     for n, v in proj.items()}
            result = {n: _collect(v) for n, v in step.transform(whole).items()}
            if not getattr(step, "finish", None):
                return {n: v for n, v in result.items() if n != RECEIPT_KEY}
            sources = {n: [result[n]] for n in frames}
        if not getattr(step, "finish", None):
            return {n: _held(pl.scan_parquet(ps)) for n, ps in sources.items()}
        chunks = {}
        for n, parts in sources.items():
            target = workdir / "finish" / n
            target.mkdir(parents=True)
            files, buffer = [], None

            def emit(frame) -> None:
                p = target / f"{len(files):06d}.parquet"
                frame.rechunk().write_parquet(p, row_group_size=max(1, FINISH_CHUNK_ROWS))
                files.append(p)

            for part in parts:
                frame = pl.read_parquet(part) if isinstance(part, Path) else part
                buffer = frame if buffer is None else pl.concat([buffer, frame], how="vertical")
                while buffer.height >= FINISH_CHUNK_ROWS:
                    emit(buffer.slice(0, FINISH_CHUNK_ROWS))
                    buffer = buffer.slice(FINISH_CHUNK_ROWS)
            if buffer is not None and (buffer.height or not files):
                emit(buffer)
            chunks[n] = pl.scan_parquet(files)
        params = [p for p in inspect.signature(step.finish).parameters.values()
                  if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
        whole_inputs = {n: v for n, v in proj.items() if not isinstance(v, PerAthlete)}
        out = step.finish(chunks, whole_inputs) if len(params) >= 2 else step.finish(chunks)
        return {n: _held(v) for n, v in out.items() if n != RECEIPT_KEY}
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
