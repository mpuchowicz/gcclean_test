"""table_io -- inputs and outputs of the tables.

Tables report numbers the pipeline already wrote: they select, filter, format and round, and
compute none. A table script's `main()` reads through `TableRun(project, name).read(relpath)`
and writes once with `.write(filename, content)`. The data come from the session the caller
opened (`session(frames, out_dir, contracts, source)`); `frames` maps
"<source>:outputs/<file>" to a polars DataFrame. The contract's `columns:` name each displayed
column's source file; a file the script reads that no column names, or a named file it never
reads, refuses at write.
"""
from __future__ import annotations

import contextlib
import io
import posixpath
from pathlib import Path

_SESSION: dict = {}


@contextlib.contextmanager
def session(frames: dict, out_dir: Path, contracts: Path, source: str):
    _SESSION.update(frames=frames, out_dir=Path(out_dir), contracts=Path(contracts),
                    source=source)
    try:
        yield
    finally:
        _SESSION.clear()


class TableError(RuntimeError):
    """A table cannot be written under its contract."""


def _norm(relpath: str) -> str:
    return posixpath.normpath(str(relpath).replace("\\", "/"))


class TableRun:
    """One table's read-and-write session. Reads are the only way in. `project` is accepted
    so every table script calls it the same way, and is not used: the session names the source."""

    def __init__(self, project, name: str):
        import yaml
        if not _SESSION:
            raise TableError("no table session open (gcclean.presentation.table_io.session)")
        path = _SESSION["contracts"] / f"{name}.yml"
        if not path.is_file():
            raise TableError(f"no contract {path}")
        self.contract = yaml.safe_load(path.read_text("utf-8"))
        bad = [c.get("display") for c in self.contract.get("columns") or []
               if not c.get("source_file") or not c.get("rounding")]
        if not self.contract.get("columns") or bad:
            raise TableError(f"{path.name}: every column needs source_file and rounding ({bad})")
        self.name = name
        self.inputs: set[str] = set()

    def read(self, relpath: str) -> bytes:
        """The parquet bytes of `relpath` (under outputs/) from the session's frames."""
        rel = _norm(relpath)
        key = f"{_SESSION['source']}:{rel}"
        if key not in _SESSION["frames"]:
            raise TableError(f"the session has no frame for {key}")
        self.inputs.add(rel)
        buf = io.BytesIO()
        _SESSION["frames"][key].write_parquet(buf)
        return buf.getvalue()

    def write(self, filename: str, content) -> Path:
        declared = {_norm(c["source_file"]) for c in self.contract["columns"]}
        never_read = sorted(declared - self.inputs)
        if never_read:
            raise TableError("contract names source file(s) this script never read: "
                             + ", ".join(never_read))
        unnamed = sorted(self.inputs - declared)
        if unnamed:
            raise TableError("script read file(s) no displayed column names in the contract: "
                             + ", ".join(unnamed))
        out_dir = _SESSION["out_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        target = out_dir / filename
        target.write_bytes(content.encode("utf-8") if isinstance(content, str)
                           else bytes(content))
        return target


def contract_inputs(contracts: Path, source: str) -> set[str]:
    """Every "<source>:outputs/<file>" the table contracts in `contracts` read."""
    import yaml
    keys = set()
    for p in sorted(contracts.glob("tbl_*.yml")):
        for c in (yaml.safe_load(p.read_text("utf-8")) or {}).get("columns") or []:
            keys.add(f"{source}:{_norm(c['source_file'])}")
    return keys
