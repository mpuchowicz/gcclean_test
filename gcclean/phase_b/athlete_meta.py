"""athlete_meta -- the checks every reader of the deposit's athletes table runs.

The athletes table (athlete_id, sex, yob) carries one row per athlete, and every consumer
left-joins it by athlete_id to stratify by sex. The frame arrives as a step input (READS);
this module checks it before any join.

# Failure modes this code guards against (each would otherwise give a plausible-looking wrong value):
# - Duplicate athlete_id row fans out every downstream left-join undetected
#   (silent double-count via join fan-out).
#   Handling: require_unique_athlete_ids RAISES, naming the duplicate count and example
#   athlete_ids, before a caller can join on the frame.
# - athletes table bytes read without verification against the deliverable stamp.
#   Handling: not in this module, which checks the frame it is given, not the file's bytes.
# - A ride or cohort athlete with a missing or unknown sex landing in pooled only.
#   Handling: check_sex_known RAISES naming the athletes.
"""
from __future__ import annotations

import polars as pl


def require_unique_athlete_ids(df: pl.DataFrame) -> pl.DataFrame:
    """Return df unchanged after asserting athlete_id is unique. RAISES ValueError on a
    duplicate, naming the count and up to five example athlete_ids."""
    n_dupes = df.height - df["athlete_id"].n_unique()
    if n_dupes > 0:
        dupe_ids = (
            df.group_by("athlete_id")
            .agg(pl.len().alias("n"))
            .filter(pl.col("n") > 1)
            .sort("n", descending=True)
        )
        example_ids = dupe_ids["athlete_id"].to_list()[:5]
        raise ValueError(
            f"athlete_meta carries {n_dupes} duplicate athlete_id row(s) across "
            f"{dupe_ids.height} distinct athlete_id(s) -- every downstream join is by "
            f"athlete_id, so a duplicate would silently fan out into a double-count. "
            f"Example duplicated athlete_id(s): {example_ids}"
        )
    return df


def check_sex_known(athletes: pl.DataFrame, cohort: pl.DataFrame,
                    metadata: pl.DataFrame) -> None:
    """RAISE unless every athlete in ``athletes`` (an athlete_id column, e.g. the ride
    deposits' athletes) or in the cohort has a male / female sex in the athletes table. The
    stratified tables split pooled / male / female on sex; a missing or unknown sex would
    land in pooled only."""
    ids = (athletes.select("athlete_id").unique()
           .join(cohort.select("athlete_id").unique(), on="athlete_id", how="full",
                 coalesce=True))
    bad = (ids.join(metadata.select(["athlete_id", "sex"]), on="athlete_id", how="left")
           .filter(pl.col("sex").is_null() | ~pl.col("sex").is_in(["male", "female"]))
           .select("athlete_id").unique().sort("athlete_id"))
    if bad.height:
        raise ValueError(
            f"{bad.height} ride or cohort athlete(s) have no known male/female sex in "
            f"athlete_meta; the pooled/male/female split would keep them in pooled only. "
            f"e.g. {bad.head(5)['athlete_id'].to_list()}")
