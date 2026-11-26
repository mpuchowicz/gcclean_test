"""Command line: `python -m gcclean <stage> --gcod <zips dir> --out <out dir>`."""

from __future__ import annotations

import os
import subprocess
import sys

# Polars splits some group means and standard deviations across threads, and the split can
# change the last bit of a floating-point result; so can a BLAS thread count. Each stage runs at
# the thread counts the published outputs were made with, set before polars and numpy load: the
# build at 10 polars threads; phase A at 4 (step 03's stratified statistics differ in the last bit
# at 10); phase B's fit steps (07-13) at 10 polars and 1 BLAS
# thread, its ride steps (15a, 15b) at 4 and 4, and its cumulative curves (15c) at 1 and 1.
# The validation analyses run at 1 and 1 (cohort-flow-sex, hmm-review) and 4 and 4
# (work-parity). `phase-b`, `validation` and `all` run each part in its own process.
STAGE_POLARS_THREADS = {"build": "10", "phase-a": "4", "phase-b-fit": "10",
                        "phase-b-rides": "4", "phase-b-cumulative": "1",
                        "cohort-flow-sex": "1", "hmm-review": "1", "work-parity": "4",
                        "presentation": "10", "reader-copies": "1"}
STAGE_BLAS_THREADS = {"phase-b-fit": "1", "phase-b-rides": "4", "phase-b-cumulative": "1",
                      "cohort-flow-sex": "1", "hmm-review": "1", "work-parity": "4"}
BLAS_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS")
_stage = next((x for x in sys.argv[1:] if x in STAGE_POLARS_THREADS), "build")
# The thread variables this process set from its own tables, so a group's child stages get
# their own tables' values, not this process's defaults.
_SET_HERE = [v for v in ("POLARS_MAX_THREADS", "RAYON_NUM_THREADS", *BLAS_THREAD_VARS)
             if v not in os.environ]
# setdefault: a value already set in the environment wins, so a caller can pin the counts
# itself. The polars count is checked against the table before a stage runs; the BLAS counts
# are set only for the stages listed in STAGE_BLAS_THREADS.
os.environ.setdefault("POLARS_MAX_THREADS", STAGE_POLARS_THREADS[_stage])
if _stage in STAGE_BLAS_THREADS:
    os.environ.setdefault("RAYON_NUM_THREADS", STAGE_POLARS_THREADS[_stage])
    for _v in BLAS_THREAD_VARS:
        os.environ.setdefault(_v, STAGE_BLAS_THREADS[_stage])

import argparse  # noqa: E402
from pathlib import Path  # noqa: E402

from gcclean.build import run as build  # noqa: E402
from gcclean.phase_a import run as phase_a  # noqa: E402
from gcclean.phase_b import run as phase_b  # noqa: E402
from gcclean.validation import run as validation  # noqa: E402


def _build(a) -> None:
    if a.start == "01" and a.gcod is None:
        raise SystemExit("gcclean build from step 01 needs --gcod")
    if a.start == "01" and a.until is None:
        build.run_in_two_processes(a.gcod, a.out, a.workers)
        return
    build.run(a.gcod, a.out / "build", a.start)


STAGES = {
    "build": _build,
    "phase-a": lambda a: phase_a.run(a.out),
    "phase-b-fit": lambda a: phase_b.run(a.out, "fit"),
    "phase-b-rides": lambda a: phase_b.run(a.out, "rides"),
    "phase-b-cumulative": lambda a: phase_b.run(a.out, "cumulative"),
    "cohort-flow-sex": lambda a: validation.run(a.out, "cohort-flow-sex"),
    # step_01 (the review record), then the calibration of the deposited HMM (deposited.py).
    "hmm-review": lambda a: (validation.run(a.out, "hmm-review"),
                             __import__("gcclean.validation.hmm_review.deposited",
                                        fromlist=["run"]).run(a.out, a.gcod)),
    "work-parity": lambda a: validation.run(a.out, "work-parity"),
    # The hand-marked HMM review files keyed on activity_id for deposit readers.
    "reader-copies": lambda a: __import__("gcclean.reader_copies.run",
                                          fromlist=["run"]).run(a.out),
    # Tables and figures: drawn from the outputs above; they compute no number.
    "presentation": lambda a: __import__("gcclean.presentation.run",
                                         fromlist=["run"]).run(a.out),
}
# Stages that run their parts each in its own process.
GROUPS = {
    "phase-b": ["phase-b-fit", "phase-b-rides", "phase-b-cumulative"],
    # hmm-review reads reader-copies' output, so reader-copies runs first.
    "validation": ["cohort-flow-sex", "reader-copies", "hmm-review", "work-parity"],
    "all": ["build", "phase-a", "phase-b-fit", "phase-b-rides", "phase-b-cumulative",
            "cohort-flow-sex", "reader-copies", "hmm-review", "work-parity"],
}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="gcclean")
    ap.add_argument("stage", choices=[*STAGES, *GROUPS])
    ap.add_argument(
        "--gcod", type=Path,
        help="folder of the GCOD athlete zips, <athlete_id>.zip (read by build and hmm-review)",
    )
    ap.add_argument("--out", type=Path, required=True,
                    help="output folder: build/, data/ (the deposit), phase_a/, phase_b/, ...")
    ap.add_argument(
        "--from",
        dest="start",
        default="01",
        choices=build.STARTS,
        help="resume the build at this step, reading the earlier steps' files from --out",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=None,
        help="worker processes for the build's per-athlete steps (10a, 20d, 20e, 20g; default 1); "
        "results do not depend on it, memory grows with it",
    )
    ap.add_argument("--until", choices=["16", "20f"], default=None,
                    help="stop the build after this step")
    a = ap.parse_args(argv)
    build.UNTIL = a.until
    if a.workers:
        from gcclean.build import pool

        pool.WORKERS = a.workers
    sys.stdout.reconfigure(line_buffering=True)
    if a.stage in GROUPS:
        rest = [x for x in (argv if argv is not None else sys.argv[1:]) if x != a.stage]
        child_env = {k: v for k, v in os.environ.items() if k not in _SET_HERE}
        for name in GROUPS[a.stage]:
            subprocess.run([sys.executable, "-m", "gcclean", name, *rest], check=True,
                           env=child_env)
        return
    import polars as pl

    if str(pl.thread_pool_size()) != STAGE_POLARS_THREADS[a.stage]:
        raise SystemExit(f"polars runs {pl.thread_pool_size()} threads; stage {a.stage} needs "
                         f"{STAGE_POLARS_THREADS[a.stage]}")
    STAGES[a.stage](a)


if __name__ == "__main__":
    main()
