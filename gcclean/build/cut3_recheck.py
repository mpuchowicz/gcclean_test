"""Cut 3 recheck: the leave-one-out volatility cut of step 09, run again on the rides left after
the plausibility, ceiling and other exclusions."""

from __future__ import annotations

import polars as pl
from gcclean.build.config import LOO_VOLATILITY_THRESHOLD_PCT


MANIFEST_SCHEMA = {
    "athlete_id": pl.Utf8,
    "year": pl.Int64,
    "cut_number": pl.Utf8,
    "cut_name": pl.Utf8,
    "reason": pl.Utf8,
    "details": pl.Utf8,
}


def build_manifest(flagged):
    if flagged.height == 0:
        return pl.DataFrame(schema=MANIFEST_SCHEMA)
    rows = []
    for r in flagged.iter_rows(named=True):
        rows.append(
            {
                "athlete_id": r["athlete_id"],
                "year": r["year"],
                "cut_number": "3",
                "cut_name": "volatility_recheck",
                "reason": "low_volatility_after_phase2",
                "details": f"max_influence={r['max_influence']:.3f}%<{LOO_VOLATILITY_THRESHOLD_PCT}%",
            }
        )
    return pl.DataFrame(rows, schema=MANIFEST_SCHEMA)
