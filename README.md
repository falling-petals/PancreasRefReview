# PancreasRefReview

PancreasRefReview evaluates closed-set cell-type mapping across whole-study
holdouts in human pancreatic single-cell RNA sequencing. It fits a
reference-only marker projection, reviews close prototype decisions using
within-donor directions, and checks proposed changes into low-frequency
classes against a study-vote classifier.

## Run the Python benchmark

Use Python 3.14.6 and run from the repository root on Linux.

~~~bash
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-benchmark.txt
python pancreas_rare_corroboration_pilot.py --help
~~~

Rebuild the development inputs with the first preparation block in
[REPRODUCE.md](REPRODUCE.md#development-and-enge). Then run:

~~~bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python pancreas_paper_benchmark.py data/pancreas_pilot runs/primary-review
python pancreas_rare_corroboration_pilot.py data/pancreas_pilot runs/primary-corroboration
~~~

The first command evaluates the marker-and-review variants and ensemble
controls. The second evaluates the low-frequency corroboration rule. Each
writes fold-level scores and indexed predictions to its output directory.

## Reproduce the cohort analyses

[REPRODUCE.md](REPRODUCE.md) gives the commands for all cohort preparations,
Python and R comparisons, donor bootstrap intervals, and follow-up analyses.
[DATA_SOURCES.md](DATA_SOURCES.md) lists the public counts and label revisions.
The checkout contains code and provenance files. Reproduction downloads the
public inputs and regenerates model output locally in the ignored `data/`
and `runs/` directories.
