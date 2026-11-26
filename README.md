# gcclean

This code builds and characterizes **GCclean**, a cleaned cycling power dataset of 1,869
athletes made from the Golden Cheetah Open Data (GCOD) athlete archives. It produces every
number, table and figure in the dataset's Data Descriptor.

- Code: https://github.com/mpuchowicz/gcclean (MIT licence, see `LICENSE`)
- Data: the deposit this code writes to `<out>/data` (CC0)

## Running it

Python 3.14.3 and [uv](https://docs.astral.sh/uv/); `uv sync` fetches that interpreter if it is
missing. `uv.lock` pins every package to the version the published outputs were made with. Run
the commands from this folder (the package is not installed, so `python -m gcclean` finds it
here).

**Input.** `--gcod` is a flat folder of the Golden Cheetah Open Data (GCOD) athlete archives
(Liversedge 2018, OSF, doi:[10.17605/OSF.IO/6HFPZ](https://doi.org/10.17605/OSF.IO/6HFPZ)), one
`<athlete_id>.zip` per athlete: 6,581 files, about 115 GB. The build records each zip's sha256
(`build/original_key.parquet`, and `gcod_zip_sha256` in `data/manifest`); these hashes identify the
snapshot, so compare them with the published manifest to confirm you built from the same
archives.

```
uv sync --frozen
uv run --frozen python -m gcclean all          --gcod <folder of GCOD athlete zips> --out <out>
uv run --frozen python -m gcclean presentation --out <out>
```

`all` runs, in order: `build`, `phase-a`, `phase-b-fit`, `phase-b-rides`, `phase-b-cumulative`,
`cohort-flow-sex`, `reader-copies`, `hmm-review` and `work-parity`, each in its own process.
Any stage can also be run by name once the stages it reads have run (`hmm-review` needs `--gcod`
as well). Phase A, validation, reader-copies and hmm-review refuse an output folder that already
exists, and the build refuses a non-empty `data/`: delete the stage's folder (for the build,
`data/`) before running it again. `presentation` overwrites its files. `presentation` draws the figures,
and the cohort-flow and derived-model tables, from those outputs and computes no number; the
other manuscript tables are the parquet outputs named below.

Options:

- `--workers N` (default 1): worker processes for the build's per-athlete steps (10a, 20d, 20e,
  20g). The results do not depend on it; memory does. Each worker holds one athlete at a time,
  and the largest athlete takes about 7.5 GB in 20g.
- `--from STEP`: resume a build at step 12, 06, 08, 13, 16, 20d, 20e, 20f or 20g, reading the
  earlier steps' files from `<out>/build` (`--gcod` is needed only from 01). `--from thresholds`
  only rewrites `build/artifact_thresholds.json` from the step-12 MMP table.
- `--until 16` or `--until 20f`: stop the build after that step.

Each stage sets its polars thread count, and the BLAS thread count for phase B and validation
(`gcclean/__main__.py`), unless the environment already sets them, because a different count can
change the last bit of some floating-point results. The polars count is checked before a stage
runs.

The build is the long stage. It reads every athlete zip and writes the deposit. It runs as two
child processes, steps 01-16 (`--until 16`) and then steps 20d-20g (`--from 20d`, reading the
tables the first wrote), so the second starts with none of the first's memory. The later stages
read the deposit and the build's records in `<out>/build` (the activity map, the screening
tables and the 1 Hz working files), so they need the build's full output, not only the
published deposit. `hmm-review` also reads the zips, to recover the raw recordings the
annotator saw.

### Machine

Measured on a 16-thread Windows machine with `--workers 1`:

- **Memory:** the build's first process peaks at about 17 GB and its second at about 12.5 GB
  (the largest athlete's deposit partition alone takes about 7.5 GB); use a machine with 32 GB.
- **Disk:** the GCOD zips are about 115 GB; `<out>` takes about 65 GB (`build/` about 40 GB,
  `data/` about 23 GB), plus a few GB for the later stages.
- **Time:** the build takes about 4.5 hours (01-16 about 1.6 h, 20d-20g about 2.9 h); the
  later stages and `presentation` add about an hour.

### Output

```
<out>/
  data/            the deposit: timeseries/athlete_id=<id>/part.parquet, athletes/, athlete_years/,
                   activities/, manifest/ (one <table>.parquet each), data_dictionary.md
  build/           screening records (excl/, tk_ay/, manifest_*.parquet, cut_log/, summaries)
                   and the 1 Hz working files (gcworking/)
  phase_a/  phase_b/  validation/  reader_copies/  presentation/
```

A run that finishes has passed every check the code makes (see *Errors and checks*); any failed
check stops it with an exception.

## Pipeline

```mermaid
flowchart LR
  GCOD[(GCOD athlete zips)] --> B[build<br/>screen, clean,<br/>write the deposit]
  B --> D[(deposit<br/>out/data)]
  B --> BR[(screening records<br/>out/build)]
  D --> A[phase A: characterization<br/>MMP, descriptives, cohort flow]
  BR --> A
  A --> PB[phase B: modelling<br/>FPCA, OmPD, reference percentiles,<br/>ride metrics, cumulative intensity]
  D --> PB
  BR --> P
  BR --> RC[reader-copies<br/>hand-marked review files<br/>keyed by activity_id]
  A --> V[validation<br/>cohort-flow-sex, hmm-review,<br/>work-parity]
  RC --> V
  GCOD --> V
  A --> P[presentation<br/>tables and figures]
  PB --> P
```

`phase A` and `phase B` are the stage names used on the command line and in the output
folders. Phase A **characterizes** the deposit (describes it), and phase B **models** it (fits
curves and models to it).

## Stage → outputs → manuscript

Output paths are relative to `<out>`. Step numbers follow the steps' file names
(`gcclean/<stage>/step_NN.py`). The numbering has gaps because steps of the original analysis
that are not in this release were left out. The remaining numbers are kept because output and
record names carry them.

| Stage | Steps | Main outputs | Manuscript |
|---|---|---|---|
| build | 01 parse the archives; drop non-cycling and duplicate rides; pair each ride's CSV with its JSON; Cut 0 (body mass); Cut 1 (ride count: a ride counts as powered by GoldenCheetah's P data flag); 10a 1 Hz power (samples timed before second 0 dropped). 12 MMP audit and plausibility recount. Cut 2 (MMP floor) and Cut 3 (volatility). 13 Cut 4 (ceiling), Cut 3 recheck, Cut 5 (high volatility), spike recheck. 16 post-clean audit. 20d HMM active windows; 20e mean-floor gate; 20f cuts applied; 20f2 Cuts 2, 3 and 5 re-applied to the final rides with their fixed thresholds until a pass cuts nothing; 20g deposit written | `data/timeseries/athlete_id=*/part.parquet`, `data/{athletes,athlete_years,activities,manifest}/*.parquet`, `data/data_dictionary.md`; screening records in `build/` (`excl/`, `tk_ay/`, `manifest_cut*.parquet`, `mean_floor_gate_summary.json`, `pairing_unconfirmed.parquet`) | Methods: source dataset and screening; Data Records: Parquet structure and companion tables |
| phase A | 01 per-ride and per-AY MMP at GCOD's native durations; 02 the delivered cohort and its clean MMP; 03 descriptive statistics; 04 the 28-duration grid; 06 MMP at the 28 durations per AY and per athlete; 16a GCOD's own MMP before cleaning; 19a cohort flow; 24 status of every athlete-year | `phase_a/cohort_flow_table`, `cohort_mmp_before_gcod`, `per_ay_mmp_wkg_native`, `descr_athlete_characteristics`, `descr_ay_characteristics_per_ay`, `descr_ride_metrics(_per_ride)`, `descr_corpus_totals`, `mmp_grid_canonical`, `per_athlete_mmp_wkg_28anchor`, `cohort_status_athlete_years` | Figure 1 (screening yield), Figure 2 (MMP before vs after cleaning), Table 1; Methods: MMP grid; Data Records: composition |
| phase B, fit | 07 FPCA fit and scores; 08 reference percentiles of scores and W/kg, score descriptives; 09 OmPD fit per athlete; 10 OmPD percentiles and descriptives; 13 derived-model summaries beside published values | `phase_b/fpca_basis`, `fpca_variance_explained`, `fpc_scores_per_athlete`, `reference_fpc_score_percentiles`, `reference_wkg_pointwise_percentiles`, `per_athlete_fpc_score_descriptives`, `per_athlete_ompd_params`, `reference_ompd_param_percentiles`, `per_athlete_ompd_param_descriptives`, `v3_param_range_check`, `v3_published_reference_values`, `v3_report_values` | Figures 4, 5, 7, 8; Table 2; deposited reference Tables A–C; Data Records: FPCA basis and OmPD fits; Technical Validation: derived-model summaries vs published references |
| phase B, rides | 15a FPCA-modelled curve per athlete, power metrics per ride; 15b cohort descriptives of the rides | `phase_b/per_athlete_modelled_curve`, `per_ride_metrics`, `descr_rides_per_ay`, `descr_ride_power`, `modelled_curve_disclosure` | Figure 6; Table 1 (live time and work per ride); Data Records: composition |
| phase B, cumulative | 15c cumulative time and work from the hardest intensity to the easiest | `phase_b/cumulative_duration_{per_athlete,athletes,cohort}` | Figure 3; Data Records: composition; Supplementary Methods: intensity distribution |
| validation: cohort-flow-sex | 01 female and male removal rates at each screening stage | `validation/cohort_flow_sex/cohort_flow_sex_tests` | Supplementary Table S2; Data Records: composition |
| reader-copies | the hand-marked review files, keyed on (athlete_id, activity_id) | `reader_copies/hmm_review/*` | read by hmm-review; shipped for readers |
| validation: hmm-review | 01 the human review of the HMM active windows; `deposited.py` the hand marks against the deposited HMM windows | `validation/hmm_review/hmm_calibration_deposited(_rides)`, `hmm_review_verdicts`, `hmm_annotator_icc` | Supplementary Table S1; Supplementary Figure S1; Technical Validation: active-window review |
| validation: work-parity | 01 work per ride, integrated from the 1 Hz records, against the deposit's activities table | `validation/work_parity/{work_parity_summary,ride_work_parity}` | Technical Validation: work in the deposited records |
| presentation | one script per table or figure (`gcclean/presentation/phase_a`, `phase_b`), each reading the files its contract (`contracts/*.yml`) names | `presentation/` | the figures and tables above |

## Glossary

- **Build step ids** in file and record names (`build/cut_log/<id>.json`, `loo_influence_step14`,
  `ay_median_weights_step20f`): 04 Cut 0, 05 Cut 1, 06 plausibility recount, 08 Cut 2, 09 Cut 3,
  10b ride-count recount after the dispositions, 13 Cut 4, 14 Cut 3 recheck, 15 Cut 5, 15b
  spike recheck, 20f the HMM cuts, 20f2 the final recheck. `tk_ay/` and `excl/` files are
  numbered in the order they are written.
- **V3 tables** (`phase_b/v3_*`): the derived-model summaries set beside published reference
  values.
- **Method 2 FPCA**: the functional principal component analysis with constrained scores
  (`gcclean/phase_b/method2_fpca.py`).
- **AY, athlete-year**: one athlete's rides in one calendar year (also "season"). Screening
  keeps or removes whole AYs or single rides.
- **MMP, mean maximal power**: the highest mean power over any window of a given duration, in
  W/kg when divided by the AY's body mass.
- **28-duration grid**: the 28 durations from 1 s to 2 h (`T_JOIN_S` = 7200 s) at which
  phases A and B evaluate MMP.
- **Cut 0–5**: the screening operations that remove AYs or rides, in the order the build
  applies them. Each cut's removals are listed in `build/manifest_cut*.parquet`, and the
  running state after each operation is in `build/excl/` (rides) and `build/tk_ay/` (AYs).
- **HMM active window**: the span of a ride that a hidden Markov model marks as riding, as
  opposed to the recording before and after. The deposit holds the 1 Hz records inside it.
- **Hand-marked review sample**: rides an annotator marked by hand to check the HMM. The files
  `april_*_manifest.parquet` (in `gcclean/reader_copies/inputs`) list them. They are named
  for April 2026, when the sample was drawn.
- **FPCA, FPC**: functional principal component analysis of the athletes' MMP curves, and its
  component scores.
- **OmPD**: the omni-domain power-duration model (Puchowicz, Baker & Clarke 2020), fitted per
  athlete.
- **Failure-mode notes**: many modules open with a list of ways the code could produce a
  plausible-looking wrong value, each followed by how the code prevents it.

## Errors and checks

The code never substitutes a fallback value. A check that fails stops the run with an
exception: `gcclean.common.halt` (which raises `DataHalt`), or a `SystemExit`, `ValueError` or
`RuntimeError` raised at the check itself (a few are `assert`s, so do not run Python with `-O`).
There is no unit-test suite. Among the checks the run makes itself: the final recheck (20f2)
leaves no athlete-year failing Cuts 2, 3 or 5, the step 16 consistency checks are repeated on
the final screening state, no shipped athlete-year is over the ceiling,
and the manifest records each partition's sha256.

The published run was also checked from outside this code against its own records: the
screening chain reconciles with each cut's manifest and log, every season maximum and
leave-one-out table a cut reads equals the one rebuilt from the rides live at that cut, nothing
excluded reappears, the deposit's tables match the final screening state, and every partition
matches its manifest row and sha256 second by second (timing, power per kg). Its output hashes
are published with the deposit: a rerun reproduces the deposit when its
`data/manifest/manifest.parquet` `part_sha256` values equal the published ones.

The `inputs/` folders hold small fixed files the code reads: GCOD's native MMP durations and
the hand-marked review records. Each is checked against its recorded sha256 before use.
