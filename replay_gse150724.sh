#!/usr/bin/env bash
# Score the fixed GSE150724 models in a new output directory.
set -euo pipefail
if [[ "$#" != 2 ]]; then
    printf 'Usage: %s ALIGNED_INPUT_DIR NEW_OUTPUT_DIR\n' "$0" >&2
    exit 2
fi
root="$(cd -- "$(dirname -- "$0")" && pwd)"
data="$(cd -- "$1" && pwd)"
out="$2"
mkdir -p -- "$(dirname -- "$out")"
mkdir -- "$out"
out="$(cd -- "$out" && pwd)"
cd "$root"
p=python3
rscript=Rscript
if [[ -v BIOINFO_PYTHON ]]; then p="$BIOINFO_PYTHON"; fi
if [[ -v BIOINFO_RSCRIPT ]]; then rscript="$BIOINFO_RSCRIPT"; fi
holdout=GSE150724
export CUDA_VISIBLE_DEVICES=""
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
date -Is
sha256sum "$data"/{expression.npz,expression.mtx,metadata.csv,genes.txt} > "$out/input-sha256.txt"
"$p" -u pancreas_rare_corroboration_pilot.py "$data" "$out/candidate" --holdout-only "$holdout"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for setting in 1000:50 500:10; do
  genes=${setting%:*}
  levels=${setting#*:}
  output="$out/coralysis-$genes-$levels"
  mkdir "$output"
  export CORALYSIS_HVG="$genes" CORALYSIS_L="$levels"
  "$rscript" coralysis_pancreas.R "$data" "$output/predictions.csv" "$holdout" > "$output/run.log" 2>&1
  "$p" -u score_coralysis.py --metadata "$data/metadata.csv" --predictions "$output/predictions.csv" \
    --output "$output/results.json" --holdout-only "$holdout"
done

"$p" - "$out" "$data/metadata.csv" <<'PY'
from pathlib import Path
import json
import sys
import pandas as pd
from donor_cell_pilot import score

out=Path(sys.argv[1])
predictions=pd.read_csv(out/"candidate/predictions.csv")
metadata=pd.read_csv(sys.argv[2])
keys=["held_out_study","query_index"]
for baseline in ("coralysis-1000-50","coralysis-500-10"):
    pred=pd.read_csv(out/baseline/"predictions.csv").rename(columns={"predicted":baseline.replace("-","_")})
    predictions=predictions.merge(pred, how="outer", on=keys, validate="one_to_one", indicator=True)
    if not predictions["_merge"].eq("both").all():
        raise ValueError(f"Misaligned query cells for {baseline}")
    predictions=predictions.drop(columns="_merge")
meta=metadata.iloc[predictions.query_index-1].reset_index(drop=True)
if not meta.study.eq("GSE150724").all() or not meta.cell_type.equals(predictions.true_cell_type):
    raise ValueError("GSE150724 predictions do not match the aligned query order")
methods=["stable_markers","stable_markers_direction","stable_markers_study_vote",
         "stable_markers_rare_corroboration","coralysis_1000_50","coralysis_500_10"]
tail=json.loads((out/"candidate/results.json").read_text())["folds"][0]["low_frequency_types"]
major=meta.loc[meta.cell_type.eq("epsilon"),"donor"].value_counts().idxmax()
remainder=meta.donor.ne(major)
sensitivity={"excluded_donor":str(major),"retained_query_cells":int(remainder.sum()),
             "remaining_epsilon_cells":int((remainder & meta.cell_type.eq("epsilon")).sum()),
             "scores":{m:score(meta.cell_type[remainder].to_numpy(),
                               predictions[m][remainder].to_numpy(),tail) for m in methods}}
donors={}
for donor in sorted(meta.donor.unique()):
    members=meta.donor.eq(donor)
    observed=meta.cell_type.eq("epsilon")
    donors[donor]={}
    for name in methods:
        predicted=predictions[name].eq("epsilon")
        donors[donor][name]={
            "true_positive":int((members & observed & predicted).sum()),
            "false_positive":int((members & ~observed & predicted).sum()),
            "false_negative":int((members & observed & ~predicted).sum())
        }
predictions.to_csv(out/"paired-predictions.csv",index=False)
(out/"fixed-prediction-sensitivity.json").write_text(
    json.dumps({"omit_largest_epsilon_donor":sensitivity,"epsilon_by_donor":donors},indent=2)+"\n"
)
PY

for baseline in stable_markers stable_markers_direction stable_markers_study_vote coralysis_1000_50; do
  for endpoint in all low; do
    flags=()
    if [[ "$endpoint" = low ]]; then flags+=(--low-frequency); fi
    "$p" -u bootstrap_annotation.py --metadata "$data/metadata.csv" \
      --predictions "$out/paired-predictions.csv" --candidate stable_markers_rare_corroboration \
      --baseline "$baseline" --holdout-only "$holdout" "${flags[@]}" \
      --output "$out/interval-$endpoint-vs-$baseline.json"
  done
done
date -Is
