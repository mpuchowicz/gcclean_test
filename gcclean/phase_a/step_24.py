"""Step 24: the build's cut ledger re-deposited unchanged as cohort_status_athlete_years (one
row per athlete-year with its status, cut stage and reason), after its schema and its
surviving AY set are checked against the deposit."""
from __future__ import annotations

import shutil
from pathlib import Path

import polars as pl


EXPECTED_SCHEMA: dict[str, pl.DataType] = {
    "athlete_id": pl.String,
    "year": pl.Int64,
    "status": pl.String,
    "cut_at": pl.String,
    "cut_reason": pl.String,
    "n_qualifying_rides": pl.Int64,
    "n_total_rides": pl.Int64,
}


def validate_schema(schema: pl.DataFrame) -> None:
    """HALT unless the ledger's full schema (a frame of column, dtype: one row per column
    of the checked file) carries exactly EXPECTED_SCHEMA's names and dtypes."""
    got_schema = dict(zip(schema["column"].to_list(), schema["dtype"].to_list()))
    want = {name: str(dtype) for name, dtype in EXPECTED_SCHEMA.items()}
    if schema.height != len(got_schema) or got_schema != want:
        missing = set(want) - set(got_schema)
        extra = set(got_schema) - set(want)
        retyped = {
            k: (want[k], got_schema[k])
            for k in (set(want) & set(got_schema))
            if want[k] != got_schema[k]
        }
        raise SystemExit(
            f"\n[step_24] HALT: source schema no longer matches the expected "
            f"cohort-status schema. missing={sorted(missing)} "
            f"extra={sorted(extra)} retyped={retyped}. The build's cut-ledger "
            f"schema changed upstream -- update EXPECTED_SCHEMA (and this "
            f"stage's contract) deliberately before re-running, rather than "
            f"silently re-depositing a changed shape under an unchanged "
            f"name.\n")


def check_terminus(ledger: pl.DataFrame, ay_meta: pl.DataFrame) -> None:
    """HALT if the ledger's surviving AY SET disagrees with the delivered cohort's AY
    set, not only the count."""
    surviving = (ledger.filter(pl.col("status") == "surviving")
                 .select(["athlete_id", "year"]).unique())
    delivered = ay_meta.select(["athlete_id", "year"]).unique()
    only_in_ledger = surviving.join(delivered, on=["athlete_id", "year"], how="anti")
    only_in_delivered = delivered.join(surviving, on=["athlete_id", "year"], how="anti")
    if only_in_ledger.height or only_in_delivered.height:
        raise SystemExit(
            f"\n[step_24] HALT: re-deposited ledger's surviving AY set "
            f"disagrees with the delivered cohort (ay_meta) -- "
            f"{only_in_ledger.height:,} AY(s) marked surviving in the ledger "
            f"but absent from ay_meta; {only_in_delivered.height:,} AY(s) in "
            f"ay_meta but not marked surviving in the ledger. Aggregate "
            f"counts alone ({surviving.height:,} vs {delivered.height:,}) "
            f"would not catch a one-for-one substitution.\n")


def run(tk_ay_path: Path, ay_meta: pl.DataFrame, out: Path) -> None:
    schema = pl.read_parquet_schema(tk_ay_path)
    validate_schema(pl.DataFrame({"column": list(schema),
                                  "dtype": [str(d) for d in schema.values()]}))
    check_terminus(pl.read_parquet(tk_ay_path, columns=list(EXPECTED_SCHEMA)), ay_meta)
    shutil.copyfile(tk_ay_path, out)
