"""A fingerprint of each CSV channel (SHA-256 of values and null mask, count of non-null values, sum), recorded per ride so the substrate can be traced to its source. A ride whose power channel is empty or sums to zero has no usable power."""

from __future__ import annotations

import hashlib

import numpy as np
import polars as pl


def channel_fingerprint(series: pl.Series) -> dict:
    mask = series.is_null().to_numpy().astype(np.uint8)
    vals = np.ascontiguousarray(series.to_numpy(), dtype=np.float64)
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(mask).tobytes())
    h.update(vals.tobytes())
    nn_count = int(series.len() - series.null_count())
    value_sum = float(np.nansum(np.where(mask == 1, 0.0, vals)))
    return {"sha": h.hexdigest(), "nn_count": nn_count, "value_sum": value_sum}


def frame_fingerprint(df: pl.DataFrame, channels: list[str]) -> dict:
    out: dict = {}
    n = df.height
    for c in channels:
        if c in df.columns:
            s = df.get_column(c).cast(pl.Float64, strict=False)
        else:
            s = pl.Series(c, [None] * n, dtype=pl.Float64)
        out[c] = channel_fingerprint(s)
    return out


def has_usable_power(fp: dict, power_channel: str = "power") -> bool:
    p = fp.get(power_channel)
    if p is None:
        return False
    return p["nn_count"] > 0 and p["value_sum"] != 0.0
