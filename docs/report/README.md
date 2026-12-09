# Final report

`report.md` is the final report (course template sections), written in pandoc Markdown. Every result number in
it is a tag of the form `<!--num:EXPR-->VALUE`. A script computes VALUE from the result files. Never type or edit
a result number by hand.

## 1. One-time setup: expand the results tables

    .venv/bin/python docs/report/make_tables.py docs/report/report.md

This replaces the marker lines `@@TABLE_COVERAGE@@`, `@@TABLE_VICTIMS@@`, `@@TABLE_STL@@` and `@@TABLE_FALSIFY@@`
with grid tables of tags. The tags contain `|`, which breaks pipe tables, so grid tables are used. Inside tables,
write a tag's filter pipe with no space before it, e.g. `max(deadline_s| map_size=small)`, so that
`realign_tables.py` can tell it apart from a cell border.

## 2. Fill the numbers (after results/matrix.csv exists)

    .venv/bin/python -m swarm.experiments.stats_check docs/report/report.md \
      --csv matrix=results/matrix.csv --csv falsify=results/falsification.csv \
      --csv detector=results/detector_test.csv --csv detector_s=results/detector_test_yolo11s.csv \
      --csv falsify_prefix=results/falsification_prefix/falsification.csv \
      --csv falsify_cex=results/falsification_counterexamples.csv \
      --csv falsify_nodrift=results/falsification_nodrift.csv \
      --csv modes=swarm/experiments/fitted/mode_comparison.csv --fill

Sources: `falsify` is the final falsification run (after the safety fixes), `falsify_prefix` the first run
(before them), `falsify_cex` the classified counterexamples of the final run, `falsify_nodrift` the run with
silent drift removed from the search space, `detector` the HERIDAL val/test rows, `detector_s` the second detector's (YOLO11s) val/test rows, `modes` the detector-mode and
rendering comparison on tuning seeds. Drop a `--csv` and every tag that uses that source fails.
    .venv/bin/python docs/report/realign_tables.py docs/report/report.md

- The number of decimals in each placeholder sets the rounding: `0`, `0.0`, `0.00` or `0.000`.
- Always run `realign_tables.py` after a fill. Filled values change width, and pandoc then merges grid-table
  cells.
- If a filled value changes the meaning of a sentence (see the TODO(after fill) comments), rewrite the sentence.
  Never change the number.
- Tag grammar: `.venv/bin/python -m swarm.experiments.stats_check --format-help`.

## 3. Check

    make -o test report-check          # numbers and figures against the CSVs
    .venv/bin/python scripts/verify_plan.py S9

The check fails if a source CSV is missing, a tag cannot be computed, a number differs from the CSV, or a figure
is missing or stale. A figure is stale when its `.json` sidecar does not match the current CSV. Static diagrams
are marked `<!--fig:static-->`.

## 4. Build the PDF

From the repository root:

    pandoc docs/report/report.md --resource-path=docs/report -o docs/report/report.pdf --pdf-engine=tectonic

pdflatex and xelatex are not installed on this Mac; tectonic is.

## 5. Figures

- `figures/architecture.png` is a static diagram. Regenerate it with
  `.venv/bin/python docs/report/make_architecture.py`.
- `../../results/plots/*.png` are drawn by `make eval` (swarm/experiments/plots.py). Each has a provenance sidecar.
