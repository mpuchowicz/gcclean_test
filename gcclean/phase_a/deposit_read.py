"""Reading the deposit for phase A: one athlete partition at a time, with each activity's
ride_idx restored from the build's ride -> activity map, so the per-ride math runs in ride_idx
order and breaks ties on ride_idx (its results depend on that order). Phase A's per-ride tables
carry activity_id."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from gcclean.build.deposit import activity_map
from gcclean.common import deposit_table, halt, timeseries_part


def athlete_ids(data: Path) -> list[str]:
    """The deposit's athletes, in sorted order (the order the per-athlete outputs are written)."""
    ids = pl.read_parquet(deposit_table(data, "manifest"), columns=["athlete_id"])["athlete_id"]
    if ids.n_unique() != ids.len():
        halt("manifest has duplicate athlete_id rows")
    return sorted(ids.to_list())


# Athletes per worker process in Partitions.map. A process keeps the memory of the largest
# partition it has read (about 9 GB for the 48M-row one); a fresh process per chunk gives it back.
ATHLETES_PER_PROCESS = 25

_WORKER_PARTS: Partitions | None = None


def _worker_init(data: Path, build: Path) -> None:
    global _WORKER_PARTS
    _WORKER_PARTS = Partitions(data, build)


def _worker_call(fn, aid: str, columns: list[str], args: tuple):
    return fn(_WORKER_PARTS.read(aid, columns), *args)


class Partitions:
    """The deposit's partitions, read per athlete, with ride_idx put back from the build map."""

    def __init__(self, data: Path, build: Path):
        self.data, self.build = data, build
        amap = activity_map(build)
        self.amap = amap.partition_by("athlete_id", as_dict=True)
        self.ids = athlete_ids(data)
        missing = set(self.ids) - {k[0] for k in self.amap}
        if missing:
            halt(f"{len(missing)} deposited athlete(s) have no rides in the activity map")

    def read(self, aid: str, columns: list[str]) -> pl.DataFrame:
        """columns of one athlete's partition, in file row order, with ride_idx looked up from
        activity_id. athlete_id and activity_id are read dictionary-encoded: the largest
        partition has 48M rows, and as plain strings those two columns alone take several GB."""
        import numpy as np
        import pyarrow.compute as pc
        import pyarrow.parquet as pq

        p = timeseries_part(self.data, aid)
        # partitioning=None: the file's own athlete_id, not the one in its folder name.
        keys = pq.read_table(p, columns=["athlete_id", "activity_id"],
                             read_dictionary=["athlete_id", "activity_id"], partitioning=None)
        ids = keys.column("athlete_id")
        if ids.null_count or pc.unique(ids.cast("large_string")).to_pylist() != [aid]:
            halt(f"partition {p} does not hold athlete {aid} alone")
        m = self.amap[(aid,)]
        lookup = dict(zip(m["activity_id"].to_list(),
                          zip(m["ride_idx"].to_list(), m["year"].to_list())))
        ride_idx, ride_year = [], []
        for chunk in keys.column("activity_id").chunks:
            hit = [lookup.get(v) for v in chunk.dictionary.to_pylist()]
            if chunk.null_count or None in hit:
                halt(f"{aid}: a deposited activity is missing from the activity map or its "
                     "year differs")
            codes = chunk.indices.to_numpy()
            ride_idx.append(np.array([h[0] for h in hit], dtype=np.int64)[codes])
            ride_year.append(np.array([h[1] for h in hit], dtype=np.int64)[codes])
        del keys
        n = sum(len(r) for r in ride_idx)
        rest = [c for c in dict.fromkeys([*columns, "year"]) if c not in ("athlete_id", "ride_idx")]
        df = pl.read_parquet(p, columns=rest)
        if df.height != n or (df["year"].to_numpy() != np.concatenate(ride_year)).any():
            halt(f"{aid}: a deposited activity is missing from the activity map or its year "
                 "differs")
        return df.with_columns(
            pl.Series("ride_idx", np.concatenate(ride_idx), dtype=m.schema["ride_idx"]),
            pl.repeat(aid, n, dtype=pl.String, eager=True).alias("athlete_id"),
        ).select(columns)

    def map(self, fn, columns: list[str], *args):
        """Yields fn(self.read(aid, columns), *args) for each athlete, in self.ids order. Each
        call runs in a worker process, one at a time, with a fresh process every
        ATHLETES_PER_PROCESS athletes. Workers inherit this process's environment, so polars
        runs at the stage's thread count. fn must be a module-level function."""
        from concurrent.futures import ProcessPoolExecutor

        for start in range(0, len(self.ids), ATHLETES_PER_PROCESS):
            chunk = self.ids[start : start + ATHLETES_PER_PROCESS]
            with ProcessPoolExecutor(max_workers=1, initializer=_worker_init,
                                     initargs=(self.data, self.build)) as ex:
                yield from ex.map(_worker_call, [fn] * len(chunk), chunk,
                                  [columns] * len(chunk), [args] * len(chunk))

    def ride_to_activity(self, aid: str) -> pl.DataFrame:
        """(athlete_id, year, ride_idx, activity_id) for one athlete."""
        return self.amap[(aid,)].select(["athlete_id", "year", "ride_idx", "activity_id"])

    def activity_map(self) -> pl.DataFrame:
        return pl.concat([self.amap[(a,)] for a in self.ids]).select(
            ["athlete_id", "year", "ride_idx", "activity_id"])


def with_activity_id(per_ride: pl.DataFrame, amap: pl.DataFrame) -> pl.DataFrame:
    """per_ride with its ride_idx column replaced, in place and in row order, by activity_id."""
    cols = per_ride.columns
    out = per_ride.join(amap, on=["athlete_id", "year", "ride_idx"], how="left",
                        validate="m:1", maintain_order="left")
    if out["activity_id"].null_count():
        halt("a per-ride row has no activity_id")
    return out.select([("activity_id" if c == "ride_idx" else c) for c in cols])
