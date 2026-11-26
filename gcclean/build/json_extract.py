"""Read each athlete's Golden Cheetah JSON into ride-level rows.

Each zip holds one JSON file with an ATHLETE block and a RIDES array. Every ride gets a
parse_status naming the first problem found in its fields, or "ok"; a bad value is set to null,
never read as a measurement. The build stops on any status it has no rule for.

Golden Cheetah sometimes writes JSON with unescaped quotes inside a sport label or a stray comma
after "METRICS":{. Those files are read through a text repair, and the repair is accepted only
when a second, separately written reader of the original text parses to exactly the same
document, so no recorded value can change.
"""

import json
import math
import re
import threading
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import polars as pl

PARSE_STATUS_VALUES = (
    "ok",
    "date_missing",
    "year_parse_error",
    "bool_value",
    "nonfinite_literal",
    "nonfinite_value",
    "number_format_error",
    "weight_parse_error",
    "workout_time_parse_error",
    "sport_parse_error",
    "data_flags_parse_error",
    "mmp_parse_error",
    "secs_parse_error",
    "mmp_len_mismatch",
    "data_missing",
    "both_empty",
    "workout_time_missing",
    "weight_missing",
    "sport_missing",
)
YOB_STATUS_VALUES = ("ok", "yob_missing", "yob_parse_error")
ID_STATUS_VALUES = ("ok", "absent", "parse_error")
GENDER_STATUS_VALUES = ("ok", "missing", "parse_error")
RIDES_STATUS_VALUES = ("ok", "rides_missing", "rides_parse_error")
MISSING_KEY_FIELDS = (
    "date",
    "athlete_weight",
    "workout_time",
    "sport",
    "data",
    "power_mmp",
    "power_mmp_secs",
)
JSON_REPAIR_COUNT_UNIT = "lines"
_KIND_STATUS = {
    "bool": "bool_value",
    "literal": "nonfinite_literal",
    "nonfinite": "nonfinite_value",
    "format": "number_format_error",
}


class _NonFiniteLiteral(float):
    pass


def _parse_constant(name: str) -> float:
    return _NonFiniteLiteral(float(name))


def _json_loads(text: str, strict: bool = True):
    return json.loads(text, strict=strict, parse_constant=_parse_constant)


_STRICT_NUMBER_RE = re.compile(
    "[+-]?(?:[0-9]+(?:\\.[0-9]*)?|\\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII
)
_NONFINITE_TOKEN_RE = re.compile("[+-]?(?:nan|inf|infinity)", re.ASCII | re.IGNORECASE)


def _coerce_number(raw) -> tuple[float | None, str | None]:
    if isinstance(raw, bool):
        return (None, "bool")
    if isinstance(raw, _NonFiniteLiteral):
        return (None, "literal")
    if isinstance(raw, str):
        if _NONFINITE_TOKEN_RE.fullmatch(raw):
            return (None, "nonfinite")
        if not _STRICT_NUMBER_RE.fullmatch(raw):
            try:
                float(raw)
            except ValueError:
                return (None, "type")
            return (None, "format")
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return (None, "type")
    except OverflowError:
        return (None, "nonfinite")
    if not math.isfinite(v):
        return (None, "nonfinite")
    return (v, None)


def _coerce_float_list(raw) -> tuple[list[float] | None, bool, str | None]:
    if raw is None:
        return ([], False, None)
    if not isinstance(raw, list):
        return (None, True, "type")
    if not raw:
        return ([], False, None)
    out: list[float] = []
    for v in raw:
        x, kind = _coerce_number(v)
        if kind is not None:
            return (None, True, kind)
        out.append(x)
    return (out, True, None)


def _parse_yob(raw) -> tuple[int | None, str]:
    if raw is None:
        return (None, "yob_missing")
    if isinstance(raw, bool):
        return (None, "yob_parse_error")
    if isinstance(raw, int):
        return (raw, "ok")
    if isinstance(raw, float):
        if math.isfinite(raw) and raw.is_integer():
            return (int(raw), "ok")
        return (None, "yob_parse_error")
    if isinstance(raw, str):
        body = raw[1:] if raw.startswith("-") else raw
        if body and body.isascii() and body.isdigit():
            return (int(raw), "ok")
    return (None, "yob_parse_error")


_SPORT_LINE_RE = re.compile('^(\\s*"sport":")(.*)(",\\s*)$')
_METRICS_COMMA_RE = re.compile("^\\s*,\\s*$")


def _repair_gc_json_text(text: str) -> tuple[str, dict[str, int]]:
    lines = text.split("\n")
    counts = {"sport_inner_quotes": 0, "metrics_leading_comma": 0}
    out: list[str] = []
    for i, line in enumerate(lines):
        m = _SPORT_LINE_RE.match(line)
        if m and re.search('(?<!\\\\)"', m.group(2)):
            inner = re.sub('(?<!\\\\)"', '\\\\"', m.group(2))
            out.append(m.group(1) + inner + m.group(3))
            counts["sport_inner_quotes"] += 1
            continue
        if (
            _METRICS_COMMA_RE.match(line)
            and i > 0
            and lines[i - 1].rstrip().endswith('"METRICS":{')
        ):
            counts["metrics_leading_comma"] += 1
            continue
        out.append(line)
    return ("\n".join(out), {k: v for k, v in counts.items() if v})


_SPORT_KEY = '"sport":"'
_WITNESS_LOCK = threading.Lock()


def _witness_decode_label(raw: str) -> str:
    buf: list[str] = []
    i, n = (0, len(raw))
    while i < n:
        c = raw[i]
        if c == "\\" and i + 1 < n:
            buf.append(raw[i : i + 2])
            i += 2
            continue
        buf.append('\\"' if c == '"' else c)
        i += 1
    try:
        return json.loads('"' + "".join(buf) + '"', strict=False)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"JSON repair witness cannot decode sport label {raw[:80]!r}") from e


def _skip_ws(line: str, j: int) -> int:
    while j < len(line) and line[j] in " \t\r":
        j += 1
    return j


def _starts_key(line: str, j: int) -> bool:
    if j >= len(line) or line[j] != '"':
        return False
    k = j + 1
    while k < len(line):
        if line[k] == "\\":
            k += 2
            continue
        if line[k] == '"':
            k = _skip_ws(line, k + 1)
            return k < len(line) and line[k] == ":"
        k += 1
    return False


def _value_ends_at(line: str, i: int) -> bool:
    j = _skip_ws(line, i + 1)
    if j == len(line) or line[j] == "}":
        return True
    if line[j] != ",":
        return False
    j = _skip_ws(line, j + 1)
    return j == len(line) or _starts_key(line, j)


def _witness_sport_line(line: str) -> str | None:
    stripped = line.lstrip()
    if not stripped.startswith(_SPORT_KEY):
        return None
    start = len(line) - len(stripped) + len(_SPORT_KEY)
    i, n = (start, len(line))
    while i < n:
        c = line[i]
        if c == "\\":
            i += 2
            continue
        if c == '"':
            if _value_ends_at(line, i):
                label = _witness_decode_label(line[start:i])
                return line[: start - 1] + json.dumps(label, ensure_ascii=False) + line[i + 1 :]
        i += 1
    return None


def _witness_parse(text: str):
    return json.loads(
        text,
        strict=False,
        parse_int=lambda s: "\x00int:" + s,
        parse_float=lambda s: "\x00float:" + s,
        parse_constant=lambda s: "\x00const:" + s,
    )


def _check_repair(original: str, repaired: str) -> None:
    out: list[str] = []
    prev = ""
    for line in original.split("\n"):
        if line.strip() == "," and prev.rstrip().endswith("{"):
            continue
        w = _witness_sport_line(line)
        out.append(line if w is None else w)
        if line.strip():
            prev = line
    with _WITNESS_LOCK:
        try:
            expected = _witness_parse("\n".join(out))
        except json.JSONDecodeError as e:
            raise RuntimeError(
                f"JSON repair witness: the independently re-derived text does not parse ({e}) -- refusing the repair"
            ) from e
        try:
            got = _witness_parse(repaired)
        except json.JSONDecodeError as e:
            raise RuntimeError(f"JSON repair witness: repaired text does not parse ({e})") from e
        if expected != got:
            raise RuntimeError(
                "JSON repair witness: the repaired document differs from the independent re-derivation (a key, structure, label or number changed) -- refusing the repair"
            )


_JSON_STRING_RE = re.compile('"(?:[^"\\\\]|\\\\.)*"', re.DOTALL)
_CONTROL_RE = re.compile("[\\x00-\\x1f]")


def _count_control_char_lines(text: str) -> int:
    lines: set[int] = set()
    for m in _JSON_STRING_RE.finditer(text):
        for c in _CONTROL_RE.finditer(m.group(0)):
            pos = m.start() + c.start()
            lines.add(text.count("\n", 0, pos))
    return len(lines)


def _load_gc_json(raw: bytes) -> tuple[dict | None, dict[str, int], str | None]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        return (None, {}, "utf8_decode_error")
    try:
        return (_json_loads(text), {}, None)
    except json.JSONDecodeError:
        pass
    try:
        data = _json_loads(text, strict=False)
        return (data, {"raw_control_char": _count_control_char_lines(text)}, None)
    except json.JSONDecodeError:
        pass
    repaired, repairs = _repair_gc_json_text(text)
    if not repairs:
        return (None, {}, "json_decode_error")
    try:
        data = _json_loads(repaired, strict=False)
    except json.JSONDecodeError:
        return (None, {}, "json_decode_error_after_repair")
    _check_repair(text, repaired)
    try:
        _json_loads(repaired)
    except json.JSONDecodeError:
        repairs["raw_control_char"] = _count_control_char_lines(repaired)
    return (data, repairs, None)


def _parse_ride(ride: dict) -> tuple[dict, set[str]]:
    metrics = ride.get("METRICS", {})
    missing: set[str] = set()
    date_status: str | None = None
    value_defect: str | None = None

    def defect(status: str) -> None:
        nonlocal value_defect
        value_defect = value_defect or status

    date_str = ride.get("date", None)
    year = None
    if date_str is None:
        missing.add("date")
        date_status = "date_missing"
    else:
        try:
            if len(date_str) < 4:
                raise ValueError(f"date too short: {date_str!r}")
            if not (date_str[:4].isascii() and date_str[:4].isdigit()):
                raise ValueError(f"year is not 4 ASCII digits: {date_str[:4]!r}")
            year = int(date_str[:4])
        except (TypeError, ValueError):
            year = None
            date_status = "year_parse_error"

    def number(key: str, type_status: str) -> float | None:
        raw = metrics.get(key, None)
        if raw is None:
            missing.add(key)
            return None
        v, kind = _coerce_number(raw)
        if kind is not None:
            defect(_KIND_STATUS.get(kind, type_status))
        return v

    weight = number("athlete_weight", "weight_parse_error")
    workout_time = number("workout_time", "workout_time_parse_error")
    sport_type = ride.get("sport", None)
    if sport_type is None:
        missing.add("sport")
    elif not isinstance(sport_type, str):
        sport_type = None
        defect("sport_parse_error")
    gc_data_flags = ride.get("data", None)
    if gc_data_flags is None:
        missing.add("data")
        gc_data_flags = ""
    elif not isinstance(gc_data_flags, str):
        gc_data_flags = None
        defect("data_flags_parse_error")
    lists = {}
    for key, type_status in (
        ("power_mmp", "mmp_parse_error"),
        ("power_mmp_secs", "secs_parse_error"),
    ):
        raw = metrics.get(key, None)
        if raw is None:
            missing.add(key)
        vals, present, kind = _coerce_float_list(raw)
        if vals is None:
            defect(_KIND_STATUS.get(kind, type_status))
            vals = []
        lists[key] = (vals, present)
    (power_mmp, mmp_present), (secs, secs_present) = (
        lists["power_mmp"],
        lists["power_mmp_secs"],
    )
    if value_defect is None and len(power_mmp) != len(secs):
        defect("mmp_len_mismatch")
        power_mmp, secs = ([], [])
    status = value_defect or date_status
    if status is None:
        if "data" in missing:
            status = "data_missing"
        elif not mmp_present and (not secs_present):
            status = "both_empty"
        elif "workout_time" in missing:
            status = "workout_time_missing"
        elif "athlete_weight" in missing:
            status = "weight_missing"
        elif "sport" in missing:
            status = "sport_missing"
        else:
            status = "ok"
    return (
        {
            "year": year,
            "athlete_weight_kg": weight,
            "workout_time_s": workout_time,
            "date": date_str,
            "sport_type": sport_type,
            "gc_data_flags": gc_data_flags,
            "power_mmp_w": power_mmp,
            "power_mmp_durations_s": secs,
            "parse_status": status,
            "has_json_mmp": len(power_mmp) > 0,
            "data_key_present": "data" not in missing,
        },
        missing,
    )


def _parse_zip(zip_path: Path) -> dict:
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            json_names = [n for n in zf.namelist() if n.endswith(".json")]
            if not json_names:
                return {"failed": "no_json_in_zip"}
            raw = zf.read(json_names[0])
    except (zipfile.BadZipFile, OSError, KeyError):
        return {"failed": "bad_zip"}
    data, json_repairs, failure = _load_gc_json(raw)
    if data is None:
        return {"failed": failure}
    athlete_block = data.get("ATHLETE", {})
    raw_id = athlete_block.get("id", None)
    if raw_id is None:
        athlete_id, id_status = (None, "absent")
    elif not isinstance(raw_id, str):
        athlete_id, id_status = (None, "parse_error")
    else:
        athlete_id, id_status = (raw_id.strip("{}"), "ok")
    raw_yob = athlete_block.get("yob", None)
    yob, yob_status = _parse_yob(raw_yob)
    raw_gender = athlete_block.get("gender", None)
    if raw_gender is None:
        gender, gender_status = (None, "missing")
    elif not isinstance(raw_gender, str):
        gender, gender_status = (None, "parse_error")
    else:
        gender, gender_status = (raw_gender, "ok")
    raw_rides = data.get("RIDES", None)
    if raw_rides is None:
        rides_status, rides_in = ("rides_missing", [])
    elif not isinstance(raw_rides, list):
        rides_status, rides_in = ("rides_parse_error", [])
    else:
        rides_status, rides_in = ("ok", raw_rides)
    rides = []
    missing_counts = {k: 0 for k in MISSING_KEY_FIELDS}
    for ride in rides_in:
        row, missing = _parse_ride(ride)
        for k in missing:
            missing_counts[k] += 1
        rides.append(row)
    athlete_defect = (
        id_status == "parse_error" or gender_status == "parse_error" or rides_status != "ok"
    )
    return {
        "athlete_id": athlete_id,
        "id_status": id_status,
        "gender": gender,
        "gender_status": gender_status,
        "rides_status": rides_status,
        "athlete_raw": repr({"id": raw_id, "gender": raw_gender, "RIDES": type(raw_rides).__name__})
        if athlete_defect
        else None,
        "yob": yob,
        "yob_status": yob_status,
        "yob_raw": None if yob_status == "ok" else repr(raw_yob),
        "rides": rides,
        "json_repairs": json_repairs,
        "missing_key_counts": missing_counts,
    }


METRICS_SCHEMA = {
    "athlete_id": pl.Utf8,
    "ride_idx": pl.Int64,
    "year": pl.Int64,
    "athlete_weight_kg": pl.Float64,
    "workout_time_s": pl.Float64,
    "date": pl.Utf8,
    "sport_type": pl.Utf8,
    "gc_data_flags": pl.Utf8,
    "parse_status": pl.Utf8,
    "has_json_mmp": pl.Boolean,
    "data_key_present": pl.Boolean,
}
MMP_SCHEMA = {
    "athlete_id": pl.Utf8,
    "ride_idx": pl.Int64,
    "year": pl.Int64,
    "power_mmp_w": pl.List(pl.Float64),
    "power_mmp_durations_s": pl.List(pl.Float64),
}
ATHLETE_STATUS_SCHEMA = {
    "athlete_id": pl.Utf8,
    "yob_status": pl.Utf8,
    "yob_raw": pl.Utf8,
    "id_status": pl.Utf8,
    "gender_status": pl.Utf8,
    "rides_status": pl.Utf8,
    "athlete_raw": pl.Utf8,
    "n_rides": pl.Int64,
}
FLUSH_EVERY = 250


def extract_all(
    gcclean_path: Path, original_key: pl.DataFrame, workers: int = 8, mmp_sink=None
) -> tuple[
    pl.DataFrame,
    pl.DataFrame,
    pl.DataFrame | None,
    list[str],
    pl.DataFrame,
    pl.DataFrame,
    dict,
]:
    filenames = dict(zip(original_key["athlete_id"].to_list(), original_key["filename"].to_list()))
    meta_rows = []
    status_rows = []
    metrics_rows = []
    mmp_rows = []
    metrics_chunks = []
    mmp_chunks = []
    failed = []
    discrepancies = []
    json_log = []
    missing_totals = {k: 0 for k in MISSING_KEY_FIELDS}
    zip_paths = [(aid, gcclean_path / fname) for aid, fname in filenames.items()]
    total = len(zip_paths)

    def process(item):
        aid, path = item
        return (aid, _parse_zip(path))

    def flush():
        if metrics_rows:
            metrics_chunks.append(pl.DataFrame(metrics_rows, schema=METRICS_SCHEMA))
            metrics_rows.clear()
        if mmp_rows:
            chunk = pl.DataFrame(mmp_rows, schema=MMP_SCHEMA)
            mmp_rows.clear()
            if mmp_sink is None:
                mmp_chunks.append(chunk)
            else:
                mmp_sink(chunk)

    def in_key_order(pool):
        # Results are taken in roster order, not in the order threads finish, so every
        # table comes out sorted by athlete and ride. Only a few zips are parsed ahead,
        # which keeps memory bounded.
        ahead = deque()
        items = iter(zip_paths)
        for item in items:
            ahead.append(pool.submit(process, item))
            if len(ahead) >= 4 * workers:
                break
        while ahead:
            future = ahead.popleft()
            nxt = next(items, None)
            if nxt is not None:
                ahead.append(pool.submit(process, nxt))
            yield future

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for future in in_key_order(pool):
                done += 1
                if done % 500 == 0:
                    print(f"  Extracted {done}/{total}...")
                aid, result = future.result()
                if "failed" in result:
                    failed.append(aid)
                    json_log.append(
                        {
                            "athlete_id": aid,
                            "outcome": "failed",
                            "kind": result["failed"],
                            "n_lines": 0,
                        }
                    )
                    continue
                for kind, n in result["json_repairs"].items():
                    json_log.append(
                        {
                            "athlete_id": aid,
                            "outcome": "repaired",
                            "kind": kind,
                            "n_lines": int(n),
                        }
                    )
                for k, n in result["missing_key_counts"].items():
                    missing_totals[k] += n
                json_aid = result["athlete_id"]
                if result["id_status"] == "ok" and json_aid != aid:
                    discrepancies.append(
                        {
                            "athlete_id": aid,
                            "json_athlete_id": json_aid,
                            "filename": filenames.get(aid),
                        }
                    )
                meta_rows.append(
                    {
                        "athlete_id": aid,
                        "gender": result["gender"],
                        "yob": result["yob"],
                    }
                )
                status_rows.append(
                    {
                        "athlete_id": aid,
                        "yob_status": result["yob_status"],
                        "yob_raw": result["yob_raw"],
                        "id_status": result["id_status"],
                        "gender_status": result["gender_status"],
                        "rides_status": result["rides_status"],
                        "athlete_raw": result["athlete_raw"],
                        "n_rides": len(result["rides"]),
                    }
                )
                for i, ride in enumerate(result["rides"]):
                    base = {"athlete_id": aid, "ride_idx": i, "year": ride["year"]}
                    metrics_rows.append(
                        {
                            **base,
                            "athlete_weight_kg": ride["athlete_weight_kg"],
                            "workout_time_s": ride["workout_time_s"],
                            "date": ride["date"],
                            "sport_type": ride["sport_type"],
                            "gc_data_flags": ride["gc_data_flags"],
                            "parse_status": ride["parse_status"],
                            "has_json_mmp": ride["has_json_mmp"],
                            "data_key_present": ride["data_key_present"],
                        }
                    )
                    mmp_rows.append(
                        {
                            **base,
                            "power_mmp_w": ride["power_mmp_w"],
                            "power_mmp_durations_s": ride["power_mmp_durations_s"],
                        }
                    )
                if done % FLUSH_EVERY == 0:
                    flush()
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    flush()
    if failed:
        print(f"  WARNING: {len(failed)} zips failed to parse: {failed[:10]}")
    athlete_json_metadata = pl.DataFrame(
        meta_rows, schema={"athlete_id": pl.Utf8, "gender": pl.Utf8, "yob": pl.Int64}
    )
    ride_json_metrics = (
        pl.concat(metrics_chunks, how="vertical", rechunk=True)
        if metrics_chunks
        else pl.DataFrame(schema=METRICS_SCHEMA)
    )
    if mmp_sink is None:
        ride_json_power_mmp = (
            pl.concat(mmp_chunks, how="vertical", rechunk=True)
            if mmp_chunks
            else pl.DataFrame(schema=MMP_SCHEMA)
        )
    else:
        ride_json_power_mmp = None
    athlete_id_discrepancies = pl.DataFrame(
        discrepancies,
        schema={"athlete_id": pl.Utf8, "json_athlete_id": pl.Utf8, "filename": pl.Utf8},
    )
    json_parse_log = pl.DataFrame(
        json_log,
        schema={
            "athlete_id": pl.Utf8,
            "outcome": pl.Utf8,
            "kind": pl.Utf8,
            "n_lines": pl.Int64,
        },
    ).sort(["athlete_id", "kind"])
    extract_report = {
        "athlete_status": pl.DataFrame(status_rows, schema=ATHLETE_STATUS_SCHEMA).sort(
            "athlete_id"
        ),
        "missing_key_counts": missing_totals,
    }
    return (
        athlete_json_metadata,
        ride_json_metrics,
        ride_json_power_mmp,
        failed,
        athlete_id_discrepancies,
        json_parse_log,
        extract_report,
    )
