# PancreasRefReview

## Test the pretrained Fasolino model

Clone the repository and install the pinned dependencies with Python 3.14.6.
Run the commands in Bash.

~~~bash
git clone https://github.com/falling-petals/PancreasRefReview.git
cd PancreasRefReview
python3.14 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
~~~

Point `DATA` at your aligned Fasolino input directory and choose a new output
directory. The checkpoint stores the fitted parameters and ordered gene list.
Testing also needs the aligned counts and metadata as described below.

~~~bash
DATA=/path/to/fasolino/aligned
python pancreasrefreview.py test --data "$DATA" \
  --model checkpoints/fasolino-GSE148073.npz --output runs/fasolino
~~~

Testing loads the checkpoint and writes `predictions.csv` with the one-based
query row indices and four model predictions, plus `results.json` with scores
against the released labels.

## Aligned benchmark inputs

Each input directory contains `expression.npz` (a SciPy CSR matrix of
nonnegative counts, cells by genes), `genes.txt` (one gene per matrix column,
in order), and `metadata.csv` (one row per cell, in matrix row order, with
`study`, `donor` and `cell_type` columns). The gene order must match the
checkpoint. For training an external holdout, use the aligned directory
containing the three development studies and the query study on their shared
gene axis.

To build the aligned inputs from the original datasets, check out the pinned
preparation code in a separate directory. From the main repository root,
with the Python environment above active, run the following.

~~~bash
git worktree add --detach ../pancreas-input-prep 24ecc7f86171aa4cd904ef50dab1b305498a367d
cd ../pancreas-input-prep
python -m pip install -r requirements-benchmark.txt
~~~

Run the development preparation there, followed by the section for your
cohort. Then return to the main checkout and set `DATA` to the full path of
the aligned output directory. For Fasolino, run the extraction and alignment
commands to produce `runs/fasolino-evaluation/aligned`. The later Matrix
Market export and benchmark-wide checksum commands are optional for this
test. [Development and Enge](https://github.com/falling-petals/PancreasRefReview/blob/24ecc7f86171aa4cd904ef50dab1b305498a367d/REPRODUCE.md#development-and-enge) · [Bandesh](https://github.com/falling-petals/PancreasRefReview/blob/24ecc7f86171aa4cd904ef50dab1b305498a367d/REPRODUCE.md#bandesh-external-evaluation) · [GSE150724 enrichment](https://github.com/falling-petals/PancreasRefReview/blob/24ecc7f86171aa4cd904ef50dab1b305498a367d/REPRODUCE.md#gse150724-enrichment-stress-test) · [Fasolino adult controls](https://github.com/falling-petals/PancreasRefReview/blob/24ecc7f86171aa4cd904ef50dab1b305498a367d/REPRODUCE.md#fasolino-adult-controls)

## Train and save a model

Training is optional. It fits one checkpoint per holdout using only reference
cells. Run the following from the current checkout with the same `DATA`
setting as above.

~~~bash
python pancreasrefreview.py train --data "$DATA" --holdout GSE148073 \
  --model models/fasolino.npz
python pancreasrefreview.py test --data "$DATA" --model models/fasolino.npz \
  --output runs/fasolino-retrained
~~~

## Cohort checkpoints

Use the corresponding aligned input and checkpoint for each test. For
training, pass the listed study ID to `--holdout`.

| Aligned input | Holdout | File in `checkpoints/` |
| --- | --- | --- |
| Development studies | `GSE84133` | [development-GSE84133.npz](checkpoints/development-GSE84133.npz) |
| Development studies | `GSE85241` | [development-GSE85241.npz](checkpoints/development-GSE85241.npz) |
| Development studies | `E-MTAB-5061` | [development-E-MTAB-5061.npz](checkpoints/development-E-MTAB-5061.npz) |
| Enge | `GSE81547` | [enge-GSE81547.npz](checkpoints/enge-GSE81547.npz) |
| Bandesh | `GSE221156` | [bandesh-GSE221156.npz](checkpoints/bandesh-GSE221156.npz) |
| Endocrine enrichment | `GSE150724` | [enrichment-GSE150724.npz](checkpoints/enrichment-GSE150724.npz) |
| Fasolino | `GSE148073` | [fasolino-GSE148073.npz](checkpoints/fasolino-GSE148073.npz) |

The seven saved checkpoints matched all four archived prediction columns
across 46,579 query rows.

Verify the files from the repository root with the following command.

~~~bash
sha256sum -c checkpoints/SHA256SUMS
~~~
