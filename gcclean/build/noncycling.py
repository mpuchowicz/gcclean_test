"""Non-cycling rides: rides whose sport label names another activity (running, swimming and so on) are excluded. Every label with enough rides must be classified as cut or kept, so no new label passes unreviewed."""

from __future__ import annotations

import polars as pl

from gcclean.build.metadata import GC_DATA_FLAG_KEY


NON_CYCLING_FLAG: str = "non_cycling_label"
STEP_LABEL: str = "step_03d"
RIDE_KEY: list[str] = ["athlete_id", "year", "ride_idx"]
STATUS_CUT = "cut"
STATUS_KEEP = "reviewed_keep"
STATUS_UNREVIEWED = "unreviewed"
STATUS_MISSING = "missing"
STATUS_BLANK = "blank"
REVIEWED_KEEP_NON_EXERCISE_LABELS: tuple[str, ...] = (
    "rest",
    "day off",
    "pause",
    "ruhetag",
    "ld-ruhe",
    "manutenzione",
    "hrv",
)
REVIEWED_KEEP_NO_ACTIVITY_LABELS: tuple[str, ...] = (
    "workout",
    "training",
    "other",
    "race",
    "test",
    "0",
    "none",
    "end",
    "alternative",
    "metric",
    "recovery",
    "warm up",
    "cool down",
    "easy",
    "morning activity",
    "afternoon activity",
    "evening activity",
    "night activity",
)
RUN_R_FLAG_LABELS: tuple[str, ...] = ("run",)
HAS_JSON_MMP_COL: str = "has_json_mmp"


def normalize_sport_label(col: pl.Expr) -> pl.Expr:
    return col.str.strip_chars().str.to_lowercase()


def identify_noncycling(rides: pl.DataFrame, labels: tuple[str, ...]) -> pl.DataFrame:
    norm = normalize_sport_label(pl.col("sport_type"))
    return (
        rides.filter(norm.is_in(list(labels)).fill_null(False))
        .select(
            RIDE_KEY
            + [
                pl.lit(NON_CYCLING_FLAG).alias("flag"),
                pl.lit(STEP_LABEL).alias("excluded_at"),
                pl.struct(pl.col("sport_type").alias("sport_type"))
                .struct.json_encode()
                .alias("details"),
            ]
        )
        .sort(RIDE_KEY)
    )


def label_tally(rides: pl.DataFrame, cut: tuple[str, ...], keep: tuple[str, ...]) -> pl.DataFrame:
    lab = pl.col("label")
    return (
        rides.with_columns(normalize_sport_label(pl.col("sport_type")).alias("label"))
        .group_by("label")
        .agg(
            pl.len().alias("n_rides"),
            pl.col("athlete_id").n_unique().alias("n_athletes"),
        )
        .with_columns(lab.is_in(list(cut)).fill_null(False).alias("cut"))
        .with_columns(
            pl.when(lab.is_null())
            .then(pl.lit(STATUS_MISSING))
            .when(lab == "")
            .then(pl.lit(STATUS_BLANK))
            .when(pl.col("cut"))
            .then(pl.lit(STATUS_CUT))
            .when(lab.is_in(list(keep)))
            .then(pl.lit(STATUS_KEEP))
            .otherwise(pl.lit(STATUS_UNREVIEWED))
            .alias("review_status")
        )
        .sort(["cut", "n_rides"], descending=[True, True])
    )


def unreviewed_labels(tally: pl.DataFrame, min_rides: int) -> pl.DataFrame:
    return tally.filter(
        (pl.col("review_status") == STATUS_UNREVIEWED) & (pl.col("n_rides") >= min_rides)
    )


def _has_json_mmp() -> pl.Expr:
    return pl.col(HAS_JSON_MMP_COL)


def _has_flag(letter: str) -> pl.Expr:
    pos = GC_DATA_FLAG_KEY.index(letter)
    return (pl.col("gc_data_flags").str.slice(pos, 1) == letter).fill_null(False)


def keep_label_disclosure(rides: pl.DataFrame) -> dict:
    lab = rides.with_columns(
        normalize_sport_label(pl.col("sport_type")).alias("_l"), _has_json_mmp().alias("_p")
    )
    out = {}
    for name, grp in (
        ("non_exercise", REVIEWED_KEEP_NON_EXERCISE_LABELS),
        ("no_activity", REVIEWED_KEEP_NO_ACTIVITY_LABELS),
    ):
        g = lab.filter(pl.col("_l").is_in(list(grp)))
        per = {lbl: {"rides": 0, "rides_with_json_mmp": 0} for lbl in grp}
        for lbl, n, p in g.group_by("_l").agg(pl.len(), pl.col("_p").sum()).iter_rows():
            per[lbl] = {"rides": int(n), "rides_with_json_mmp": int(p)}
        out[name] = {
            "n_labels": len(grp),
            "rides": int(g.height),
            "rides_with_json_mmp": int(g["_p"].sum()),
            "by_label": per,
        }
    return out


def r_flag_rate(rides: pl.DataFrame, labels: tuple[str, ...] = RUN_R_FLAG_LABELS) -> dict:
    r = rides.filter(
        normalize_sport_label(pl.col("sport_type")).is_in(list(labels)).fill_null(False)
    )
    p = r.filter(_has_json_mmp())

    def n_r(d: pl.DataFrame) -> int:
        return int(d.select(_has_flag("R").sum()).item()) if d.height else 0

    return {
        "labels": list(labels),
        "n_all": r.height,
        "n_r_all": n_r(r),
        "rate_all": n_r(r) / r.height if r.height else None,
        "n_with_json_mmp": p.height,
        "n_r_with_json_mmp": n_r(p),
        "rate_with_json_mmp": n_r(p) / p.height if p.height else None,
    }


def const_weight_athletes(
    rides: pl.DataFrame, weight: float, json_mmp_only: bool = True
) -> pl.DataFrame:
    if json_mmp_only:
        rides = rides.filter(_has_json_mmp())
    return (
        rides.group_by("athlete_id")
        .agg(
            pl.col("athlete_weight_kg").drop_nulls().eq(weight).all().alias("_c"),
            pl.col("athlete_weight_kg").drop_nulls().len().alias("_n"),
        )
        .filter(pl.col("_c") & (pl.col("_n") > 0))
        .select("athlete_id")
        .sort("athlete_id")
    )
