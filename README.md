# PancreasRefReview

Fit the paper's reference-based cell-type model, then load the fitted model
to reproduce the predictions for a held-out human pancreas study.

## Setup

Use Python 3.14.6 and the pinned numerical dependencies.

~~~bash
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
~~~

## Train and save a model

Use the paper's aligned input directory for the desired cohort. It contains
`expression.npz` (a SciPy CSR matrix of nonnegative counts, cells by genes),
`genes.txt` (one gene per column in matrix order), and `metadata.csv`
(columns `study`, `donor` and `cell_type`, one row per cell in matrix order).
For the external evaluation, the directory contains the three development
references and the held-out query on their shared gene axis.

~~~bash
DATA=/path/to/fasolino/aligned
mkdir -p models
python pancreasrefreview.py train --data "$DATA" --holdout GSE148073 --model models/fasolino.npz
~~~

Training fits markers, the projection, and the aggregate decision rules
using only reference cells. The NPZ saves the fitted parameters and the
ordered input genes.

## Load a trained model and test

In a fresh Python process, point `--model` at the saved NPZ. Testing loads
the frozen parameters for that holdout and generates predictions without
refitting. Use the aligned input with the same gene order.

~~~bash
python pancreasrefreview.py test --data "$DATA" --model models/fasolino.npz --output runs/fasolino
~~~

The output directory contains `predictions.csv` (one-based aligned query
row indices and the four model outputs) and `results.json` (scores against
the released labels). In the Fasolino benchmark, unfiltered review reports
20 epsilon true positives and 102 false positives. Corroborated review reports
20 true positives and 73 false positives.

## Reproduce the other paper cohorts

Use the commands above with the aligned inputs for each study, the
corresponding `--holdout` in training, and a separate NPZ and output
directory. The development evaluation fits one checkpoint per held-out
study. External cohorts use their own ordered shared gene axes.

| Aligned input | Holdout ID |
| --- | --- |
| Development studies | `GSE84133`, `GSE85241`, `E-MTAB-5061`, one at a time |
| [Enge](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81547) | `GSE81547` |
| [Bandesh](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221156) | `GSE221156` |
| [Endocrine enrichment](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150724) | `GSE150724` |
| [Fasolino](https://cellxgene.cziscience.com/collections/51544e44-293b-4c2b-8c26-560678423380) | `GSE148073` |

The commands reproduce the paper's PancreasRefReview predictions from
prepared inputs. They report the marker prototype, unfiltered review,
ordinary study vote and corroborated review.

The saved-model path was checked against the archived predictions for all
seven folds and 46,579 query rows. All four prediction columns matched exactly.
