"""fig_io -- inputs, outputs and text sizing of the figures.

Figures are presentation: they draw outputs the pipeline already wrote and compute no reported
number. A figure script's `main()` reads through `FigureRun(contract).read(source, relpath)`,
which takes the frame from the session the caller opened (`session(frames, out_dir,
contracts)`), so the same script draws from plain files (gcclean.presentation.run) or from
frames a caller checked first. `frames` maps "<source>:outputs/<file>" to a polars DataFrame;
<source> is phase_a, phase_b or build.

  - `FigureRun.number(key, value)` records a number the figure prints. The contract's
    `printed_numbers:` names each one's source; an unrecorded or undeclared number refuses
    at save.
  - `FigureRun.save(fig)` writes <stem>.png and .tiff at 300 DPI and <stem>.numbers.json (each
    printed value with its source) into the session's out_dir.
  - All text prints at one size per role in the manuscript, in FONT_FAMILY (PRINT_PT), scaled
    to the text width PRINT_WIDTH_IN from the measured saved width. `typeset_text(fig)`
    before tight_layout lets the layout make room.
"""
from __future__ import annotations

import contextlib
import json
import posixpath
from pathlib import Path

DPI = 300

PRINT_WIDTH_IN = 5.83         # manuscript text width each saved image is scaled to
PRINT_PT = {                  # printed size of each text role
    "figure_title": 11.0,
    "panel_title": 9.0,
    "axis_label": 8.0,
    "tick_label": 7.0,
    "legend": 7.0,
    "annotation": 7.0,
}
FONT_FAMILY = "DejaVu Sans"
FIGURE_TITLE_GID = "figure_title"
SAVE_PAD_IN = 0.1             # savefig's pad_inches with bbox_inches="tight"


def _text_roles(fig) -> dict[str, list]:
    """Every text artist of a figure, by role. Tick labels are set through tick_params."""
    roles: dict[str, list] = {r: [] for r in PRINT_PT}
    seen: set[int] = set()

    def add(role, t):
        if t is not None and id(t) not in seen:
            seen.add(id(t))
            roles[role].append(t)

    if fig._suptitle is not None and fig._suptitle.get_text():
        add("figure_title", fig._suptitle)
    for t in fig.findobj(lambda a: hasattr(a, "get_gid") and a.get_gid() == FIGURE_TITLE_GID):
        add("figure_title", t)
    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes]
    for leg in legends:
        if leg is not None:
            for t in list(leg.get_texts()) + [leg.get_title()]:
                add("legend", t)
    for ax in fig.axes:
        for t in (ax.title, ax._left_title, ax._right_title):
            if t.get_text():
                add("panel_title", t)
        add("axis_label", ax.xaxis.label)
        add("axis_label", ax.yaxis.label)
        for t in ax.texts:
            add("annotation", t)
    for t in fig.texts:
        add("annotation", t)
    return roles


def _set_text_sizes(fig, saved_width_in: float) -> None:
    k = saved_width_in / PRINT_WIDTH_IN
    for role, texts in _text_roles(fig).items():
        for t in texts:
            t.set_fontsize(PRINT_PT[role] * k)
            t.set_fontfamily(FONT_FAMILY)
    for ax in fig.axes:
        ax.tick_params(axis="both", which="both", labelsize=PRINT_PT["tick_label"] * k,
                       labelfontfamily=FONT_FAMILY)


def typeset_text(fig) -> None:
    """Size all text from the figure width. Call before tight_layout so the layout makes
    room; save() then corrects the sizes to the measured saved width."""
    _set_text_sizes(fig, fig.get_figwidth())


def _fit_text(fig) -> dict:
    """Set every text size from the saved (tight-bbox) width, iterating because text can
    widen the box. Returns the record the sidecar carries."""
    w = fig.get_figwidth()
    for _ in range(8):
        _set_text_sizes(fig, w)
        fig.canvas.draw()
        new_w = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * SAVE_PAD_IN
        if abs(new_w - w) < 1e-3:
            break
        w = new_w
    else:
        raise SystemExit(f"[fig_io] text sizing did not settle on a saved width ({w:.3f} in)")
    return {"print_width_in": PRINT_WIDTH_IN, "saved_width_in": round(w, 3),
            "font_family": FONT_FAMILY, "print_pt": dict(PRINT_PT),
            "n_texts": {r: len(v) for r, v in _text_roles(fig).items()}}


# The output folders a figure may read, by source name (each under the --out folder).
SOURCES = ("phase_a", "phase_b", "build")

_SESSION: dict = {}


@contextlib.contextmanager
def session(frames: dict, out_dir: Path, contracts: Path):
    """Run figure scripts against `frames`, writing into `out_dir`, with contracts read
    from `contracts`."""
    _SESSION.update(frames=frames, out_dir=Path(out_dir), contracts=Path(contracts))
    try:
        yield
    finally:
        _SESSION.clear()


class FigureError(RuntimeError):
    """A figure cannot be written under its contract."""


def _norm(relpath: str) -> str:
    return posixpath.normpath(str(relpath).replace("\\", "/"))


def _key(source: str, relpath: str) -> str:
    return f"{source}:{_norm(relpath)}"


def load_contract(name: str) -> tuple[dict, bytes, Path]:
    import yaml
    path = _SESSION["contracts"] / f"{name}.yml"
    if not path.is_file():
        raise FigureError(f"no contract {path}")
    raw = path.read_bytes()
    return yaml.safe_load(raw.decode("utf-8")), raw, path


def contract_problems(contract: dict) -> list[str]:
    """Every way a figure contract fails to say what the figure reads and prints."""
    out: list[str] = []
    for key in ("stage", "script", "stem", "inputs", "outputs"):
        if not contract.get(key):
            out.append(f"no `{key}`")
    for i, inp in enumerate(contract.get("inputs") or []):
        if not isinstance(inp, dict) or not inp.get("source") or not inp.get("path"):
            out.append(f"input {i + 1}: needs `source` and `path`")
            continue
        if inp["source"] not in SOURCES:
            out.append(f"input {i + 1}: source {inp['source']!r} is not one of "
                       f"{sorted(SOURCES)}")
        if not _norm(inp["path"]).startswith("outputs/"):
            out.append(f"input {i + 1}: {inp['path']!r} is not under outputs/")
    for i, num in enumerate(contract.get("printed_numbers") or []):
        if not isinstance(num, dict) or not num.get("key"):
            out.append(f"printed number {i + 1}: no `key`")
            continue
        if not num.get("source_file"):
            out.append(f"printed number {num['key']!r}: no `source_file`")
        if not (num.get("source_column") or num.get("count_of")):
            out.append(f"printed number {num['key']!r}: needs `source_column` or `count_of`")
    return out


def contract_inputs(contracts: Path) -> set[str]:
    """Every "<source>:outputs/<file>" any contract in `contracts` reads."""
    import yaml
    keys = set()
    for p in sorted(contracts.glob("*.yml")):
        c = yaml.safe_load(p.read_text("utf-8")) or {}
        for inp in c.get("inputs") or []:
            keys.add(_key(inp["source"], inp["path"]))
    return keys


class FigureRun:
    """One figure's read-and-save session. Reads are the only way in."""

    def __init__(self, contract_name: str):
        if not _SESSION:
            raise FigureError("no figure session open (gcclean.presentation.fig_io.session)")
        self.contract, self._contract_bytes, self.contract_path = load_contract(contract_name)
        bad = contract_problems(self.contract)
        if bad:
            raise FigureError(f"{self.contract_path.name} refused:\n  - " + "\n  - ".join(bad))
        self.stem = self.contract["stem"]
        self.inputs: dict[str, int] = {}
        self.numbers: dict[str, object] = {}

    def read(self, source: str, relpath: str, columns=None):
        """The polars DataFrame for `relpath` (under outputs/) of `source`, projected to
        `columns` when given."""
        if source not in SOURCES:
            raise FigureError(f"unknown source {source!r}")
        key = _key(source, relpath)
        frames = _SESSION["frames"]
        if key not in frames:
            raise FigureError(f"the session has no frame for {key}")
        df = frames[key]
        if columns is not None:
            df = df.select(columns)
        self.inputs[key] = df.height
        return df

    def number(self, key: str, value):
        """Record a number the figure prints; returns it, so it can be used inline."""
        if key in self.numbers and self.numbers[key] != value:
            raise FigureError(f"printed number {key!r} recorded twice with different values")
        self.numbers[key] = value
        return value

    def _check(self) -> None:
        declared = {_key(i["source"], i["path"]) for i in self.contract["inputs"]}
        never_read = sorted(declared - set(self.inputs))
        if never_read:
            raise FigureError("contract names input(s) this script never read: "
                              + ", ".join(never_read))
        undeclared = sorted(set(self.inputs) - declared)
        if undeclared:
            raise FigureError("script read input(s) the contract does not declare: "
                              + ", ".join(undeclared))
        spec = {n["key"] for n in self.contract.get("printed_numbers") or []}
        missing = sorted(spec - set(self.numbers))
        extra = sorted(set(self.numbers) - spec)
        if missing or extra:
            raise FigureError(f"printed numbers differ from the contract: not recorded "
                              f"{missing}, not declared {extra}")

    def save(self, fig, out_dir: Path | None = None) -> list[Path]:
        """Write PNG + TIFF at 300 DPI, then the printed-numbers record."""
        self._check()
        out_dir = Path(out_dir) if out_dir is not None else _SESSION["out_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        _fit_text(fig)
        written: list[Path] = []
        for ext in ("png", "tiff"):
            path = out_dir / f"{self.stem}.{ext}"
            fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
            written.append(path)
        spec = {n["key"]: n for n in self.contract.get("printed_numbers") or []}
        numbers = {
            "figure": self.stem,
            "stage": self.contract["stage"],
            "inputs": sorted(self.inputs),
            "numbers": [
                {"key": k, "value": _plain(self.numbers[k]),
                 **{f: spec[k][f] for f in ("source_file", "source_column", "count_of",
                                            "display", "note") if spec[k].get(f)}}
                for k in sorted(self.numbers)
            ],
        }
        (out_dir / f"{self.stem}.numbers.json").write_text(
            json.dumps(numbers, indent=2) + "\n", encoding="utf-8")
        return written


def _plain(v):
    """JSON-safe scalar or list (numpy / polars values become Python values)."""
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if hasattr(v, "item"):
        return v.item()
    return v
