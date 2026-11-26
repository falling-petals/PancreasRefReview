# Reproduce the benchmark

Run each block from the repository root in the same Bash session. Use the
Python environment in [README.md](README.md), curl, GNU coreutils, and the
two R environments described below. Downloaded inputs and generated
predictions stay in `data/` and `runs/`. Use a clean checkout for a fresh
replay. Matrix Market export reuses an existing expression file.

## Development and Enge

The input sources are the pinned human Baron scRNAseq Gypsum record, the CELLxGENE Muraro and Enge versions, and MuSiC's Segerstolpe healthy-donor export. [Gypsum dataset instructions](https://github.com/BiocPy/scrnaseq#fetch-datasets) · [Muraro collection](https://cellxgene.cziscience.com/collections/6e8c5415-302c-492a-a5f9-f29c57ff18fb) · [Segerstolpe export](https://xuranw.github.io/MuSiC/articles/MuSiC.html) · [Enge accession](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81547)

Run this preparation in a fresh project copy before exporting any Matrix Market files. The export script reuses an existing expression.mtx.

~~~bash
set -e
python=python
mkdir -p data/source
baron_url='https://gypsum.artifactdb.com/file/scRNAseq%2Fbaron-pancreas-2016%2F2023-12-14%2Fhuman%2F'
curl -fsSL --retry 4 --retry-all-errors "${baron_url}assays%2F0%2Fmatrix.h5" -o data/source/baron-matrix.h5
curl -fsSL --retry 4 --retry-all-errors "${baron_url}row_data%2Fbasic_columns.h5" -o data/source/baron-rows.h5
curl -fsSL --retry 4 --retry-all-errors "${baron_url}column_data%2Fbasic_columns.h5" -o data/source/baron-columns.h5
curl -fsSL --retry 4 --retry-all-errors 'https://datasets.cellxgene.cziscience.com/ac56150b-add4-4336-9059-6d3d3ce17f3b.h5ad' -o data/source/muraro.h5ad
curl -fsSL --retry 4 --retry-all-errors 'https://xuranw.github.io/MuSiC/data/EMTABsce_healthy.rds' -o data/source/EMTABsce_healthy.rds
curl -fsSL --retry 4 --retry-all-errors 'https://datasets.cellxgene.cziscience.com/08d4b9cf-3425-4413-a30f-8f97fe87b1e1.h5ad' -o data/source/enge.h5ad
sha256sum -c <<'HASHES'
be67946bc01a567a0dbf69f2d87ebc23553e0750bd6afd7a38b51cae8ae21ac3  data/source/baron-matrix.h5
e7e9a57c22d268559338b3a6e31a03c977f907316f437c340de3e01b2aed5700  data/source/baron-rows.h5
1037249a72581c0af3411bcbe2948af02c3e718415c60eb207c0959b1e2124d8  data/source/baron-columns.h5
183673651cfa8c473a26641d42011d43be44eb2fea44e6e6ab8e2b0065d07483  data/source/muraro.h5ad
83e28865bb11e322d198fb10a3486f3644f17a2c09ad16f327d88a43ed11e94e  data/source/EMTABsce_healthy.rds
0def9dbb226bd77b4725751047ee0d4ebe38499aff032ce9f8a20b5b26ffd831  data/source/enge.h5ad
HASHES
"$python" prepare_baron_gypsum.py data/baron \
  --matrix-file data/source/baron-matrix.h5 \
  --row-file data/source/baron-rows.h5 \
  --column-file data/source/baron-columns.h5
"$python" convert_segerstolpe_music.py --rds data/source/EMTABsce_healthy.rds --out-dir data/segerstolpe
mv data/segerstolpe/matrix.npz data/segerstolpe/expression.npz
"$python" prepare_pancreas_counts.py --baron-dir data/baron \
  --muraro data/source/muraro.h5ad --segerstolpe data/segerstolpe \
  --output data/pancreas_pilot
"$python" prepare_enge_cellxgene.py data/source/enge.h5ad data/enge
"$python" align_external_pancreas.py --reference data/pancreas_pilot \
  --external data/enge --output data/pancreas_enge
~~~

The development matrix contains 9,832 cells and 14,503 genes. The Enge evaluation matrix includes those reference cells, 2,229 external cells, and 13,939 genes shared with Enge.

The recorded clean rebuild regenerated both compressed matrices, gene lists and metadata byte for byte. The expected digests are in `aligned-benchmark-inputs.sha256`.

## Bandesh external evaluation

The Bandesh evaluation uses the published non-diabetic primary donor pool from GEO GSE221156. The pinned CELLxGENE H5AD version is d45ff50f-90e1-4983-9388-c5b2ca1f2866. Sampling selects 600 cells without replacement within each of the 17 eligible donors, uses NumPy seed 20261125, and does not consult the labels. After sampling, align_external_pancreas.py restricts the evaluation to the eight fixed types. The same development studies supply the reference. [Source publication](https://doi.org/10.1038/s44318-026-00744-w) · [CELLxGENE data collection](https://cellxgene.cziscience.com/collections/58e85c2f-d52e-4c19-8393-b854b84d516e)

The preparation requires h5py 3.16.0 and requests 2.34.2. The byte plan binds the source URL, archive ETag and sampled row digest. After an interrupted transfer, replace --fast-tree with --use-plan and point it at the generated plan to reuse verified ranges. The H5AD preflight agreed with the pinned 2025-11-08 Census query on all 12 sampled type counts, the total of 10,200 sampled cells, and the count of 13,963 shared gene symbols. The SHA-256 of the ordered source row indices as little-endian int64 bytes is 77c674a23b90a3728add1d622841c2eee31b044ee480467db6aef9494d53438c. The script records the immutable source URL, archive ETag and matrix dimensions.

~~~bash
mkdir -p runs/reproduction-bandesh-data
"$python" prepare_bandesh_h5ad.py data/pancreas_pilot/genes.txt data/bandesh_h5ad \
  --fast-tree --plan-json runs/reproduction-bandesh-data/transfer-byte-plan.json \
  --range-cache runs/reproduction-bandesh-data/cache --workers 12
"$python" align_external_pancreas.py --reference data/pancreas_pilot \
  --external data/bandesh_h5ad --output data/pancreas_bandesh
~~~

## GSE150724 enrichment stress test

GSE150724 provides count matrices from three non-diabetic donors with enrichment for rare endocrine populations. The analysis uses the published scPancMeta annotations, verified against all 15,487 GEO cell barcodes in accession order. After applying the pre-existing label mapping, 12,322 cells with five endocrine labels are evaluated. The original eight reference labels remain prediction candidates. The frozen candidate code and protocol were hashed before any method was scored on this dataset. [GEO record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150724) · [Source paper](https://doi.org/10.1038/s41467-022-29588-8) · [Pinned annotation source](https://gitlab.com/kaddis-lab/scpancmeta/-/blob/1667a2901770fb59dd1b41578c2ac8980d2958a0/data/UMAP.rds)

Download the three matrix and six axis files from GEO. The range downloader can resume with --reuse-partials and uses requests. The label converter was verified on the benchmark server using rdata 1.1.0, pandas 3.0.3 and xarray 2026.7.0. An earlier standalone label conversion using pandas 3.0.6 produced the same CSV hash. To regenerate it from the source files, run the commands below from the repository root, with the development input already reconstructed.

~~~bash
source_dir=data/gse150724-source
geo=https://ftp.ncbi.nlm.nih.gov/geo/series/GSE150nnn/GSE150724/suppl
gitlab=https://gitlab.com/kaddis-lab/scpancmeta/-/raw/1667a2901770fb59dd1b41578c2ac8980d2958a0/data/UMAP.rds
mkdir -p "$source_dir"
"$python" download_gse150724_ranges.py "$source_dir" --reuse-partials
for donor in 1 2 3; do
  for axis in genes barcodes; do
    name=GSE150724_Donor"$donor"_"$axis".tsv.gz
    curl -fsSL --retry 4 --retry-all-errors "$geo/$name" -o "$source_dir/$name"
  done
done
curl -fsSL --retry 4 --retry-all-errors "$gitlab" -o "$source_dir/author-annotations.rds"
sha256sum -c reproducibility/gse150724-inputs.sha256
"$python" match_gse150724_annotations.py "$source_dir" "$source_dir/metadata.csv"
printf '%s  %s\n' \
  315a8d540ff6e109d359aac775cd369e2af3476fe1d8f1eed6b7c5c36645f674 \
  "$source_dir/metadata.csv" | sha256sum -c
"$python" prepare_gse150724.py "$source_dir" data/gse150724
"$python" align_external_pancreas.py --reference data/pancreas_pilot \
  --external data/gse150724 --output data/pancreas_gse150724
~~~

## Fasolino adult controls

This evaluation uses all eligible adult autoantibody-negative controls from
the pinned author-curated GSE148073 CELLxGENE asset. The count extraction
validates the public source and the ordered query rows. The re-evaluation
uses the development studies as reference.
[Source paper](https://doi.org/10.1038/s42255-022-00531-x) ·
[CELLxGENE collection](https://cellxgene.cziscience.com/collections/51544e44-293b-4c2b-8c26-560678423380)

~~~bash
aligned=runs/fasolino-evaluation/aligned
"$python" prepare_fasolino_cellxgene.py range data/pancreas_pilot/genes.txt \
  runs/fasolino-evaluation/selected --cache data/fasolino-source/selected-ranges
"$python" align_external_pancreas.py --reference data/pancreas_pilot \
  --external runs/fasolino-evaluation/selected --output "$aligned"
sha256sum -c reproducibility/fasolino-metadata.sha256
for input in data/pancreas_{pilot,enge,bandesh,gse150724} "$aligned"; do
  "$python" export_benchmark_mtx.py "$input"
done
sha256sum -c aligned-benchmark-inputs.sha256
~~~

## Python candidates and Coralysis

The recorded Python version was 3.14.6. The marker protocol uses
`log1p(CP10K)`, at most 1,000 genes, and 32 SVD coordinates. All feature
selection and fitting use reference cells. Coralysis 1.0.0 uses 500 genes
with L=10 and 1,000 genes with L=50, and returns unpruned mapping labels.
[Coralysis reference mapping](https://bioconductor.posit.co/packages/3.22/bioc/vignettes/Coralysis/inst/doc/RefMap.html)

~~~bash
conda create --yes --prefix "$PWD/envs/coralysis" --file reproducibility/coralysis-linux-64.txt
coralysis="$PWD/envs/coralysis/bin/Rscript"
base=runs/rare-corroboration

export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
"$python" pancreas_rare_corroboration_pilot.py data/pancreas_pilot "$base/development"
"$python" pancreas_rare_corroboration_pilot.py data/pancreas_enge "$base/enge" --holdout-only GSE81547
"$python" pancreas_rare_corroboration_pilot.py data/pancreas_bandesh "$base/bandesh" --holdout-only GSE221156
"$python" pancreas_rare_corroboration_pilot.py "$aligned" runs/fasolino-evaluation/candidate --holdout-only GSE148073

BIOINFO_PYTHON="$python" BIOINFO_RSCRIPT="$coralysis" \
  bash replay_gse150724.sh data/pancreas_gse150724 "$base/gse150724"

run_coralysis() {
  local input="$1" out="$2" setting genes levels
  shift 2
  for setting in 500:10 1000:50; do
    genes=${setting%:*}
    levels=${setting#*:}
    local prefix="$out/coralysis-$genes-$levels"
    mkdir -p "$prefix"
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
      CORALYSIS_HVG="$genes" CORALYSIS_L="$levels" \
      "$coralysis" coralysis_pancreas.R "$input" "$prefix/predictions.csv" "$@"
    local holdout=()
    if (( $# )); then holdout=(--holdout-only "$1"); fi
    "$python" score_coralysis.py --metadata "$input/metadata.csv" \
      --predictions "$prefix/predictions.csv" --output "$prefix/results.json" "${holdout[@]}"
  done
}

run_coralysis data/pancreas_pilot runs/development-coralysis
run_coralysis data/pancreas_enge runs/enge-coralysis GSE81547
run_coralysis data/pancreas_bandesh runs/bandesh-paper-evaluation GSE221156
run_coralysis "$aligned" runs/fasolino-evaluation GSE148073
"$python" score_fasolino_external.py "$aligned/metadata.csv" runs/fasolino-evaluation
~~~

The GSE150724 replay also reports fixed-prediction donor omission and runs
the eight paired donor-bootstrap comparisons. The Fasolino scorer writes
paired predictions plus the cohort summary and donor omission results.

## RankMap

The recorded Linux x86-64 comparator used R 4.6.2, Matrix 1.7-6, glmnet
5.2, and the RankMap 1.0.0 numeric-matrix functions (Bioconductor 3.23,
commit 4a49131). The wrapper selects the 500 highest-variance genes from
the reference and uses k=300. Point `RANKMAP_RSCRIPT` at the R 4.6.2
executable if that version is outside PATH.
[RankMap source](https://www.bioconductor.org/packages/3.23/bioc/src/contrib/RankMap_1.0.0.tar.gz) ·
[Benchmark scripts](https://github.com/jinming-cheng/Rcodes_for_RankMap_ms/tree/main/source_code/single_cell_datasets)

~~~bash
rankmap_rscript="${RANKMAP_RSCRIPT:-Rscript}"
repo=envs/rankmap46/dist/core-repo
mkdir -p "$repo/src/contrib" third-party runs/rankmap-external/{bandesh,gse150724}
while IFS= read -r asset; do
  curl -fsSL --retry 4 --retry-all-errors "$asset" -o "$repo/src/contrib/$(basename "$asset")"
done < reproducibility/rankmap-core-dependencies.urls
sha256sum -c reproducibility/rankmap-core-packages.sha256
export BIOINFO_RANKMAP_REPO="$PWD/$repo"
"$rankmap_rscript" --vanilla -e 'p <- Sys.getenv("BIOINFO_RANKMAP_REPO"); tools::write_PACKAGES(file.path(p,"src","contrib"),type="source"); install.packages(c("Matrix","glmnet"),repos=paste0("file://",p),type="source",dependencies=NA)'
curl -fsSL --retry 4 --retry-all-errors \
  https://www.bioconductor.org/packages/3.23/bioc/src/contrib/RankMap_1.0.0.tar.gz \
  -o third-party/RankMap_1.0.0.tar.gz
printf '%s  %s\n' 528d590194282e71c7a1a615d9ed4a99968b049b5bd579fa43d7c60b20a7dddd \
  third-party/RankMap_1.0.0.tar.gz | sha256sum -c
tar -xzf third-party/RankMap_1.0.0.tar.gz -C third-party
export RANKMAP_SOURCE_DIR="$PWD/third-party/RankMap"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LC_ALL=C.UTF-8
"$rankmap_rscript" --vanilla rankmap_pancreas.R data/pancreas_bandesh \
  runs/rankmap-external/bandesh/predictions.csv GSE221156
"$rankmap_rscript" --vanilla rankmap_pancreas.R data/pancreas_gse150724 \
  runs/rankmap-external/gse150724/predictions.csv GSE150724
~~~

## Linear and donor relinking controls

Both SVMs use the original marker projection. The class-balanced variant
applies reference-cell weights N/(K n_c). The relinking diagnostic
uses 128 permutations with seed 20261125.

~~~bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
linear=runs/linear-baseline
"$python" pancreas_linear_baseline.py data/pancreas_pilot "$linear/development" "$base/development/predictions.csv"
"$python" pancreas_linear_baseline.py data/pancreas_enge "$linear/enge" "$base/enge/predictions.csv" --holdout-only GSE81547
"$python" pancreas_linear_baseline.py data/pancreas_bandesh "$linear/bandesh" "$base/bandesh/predictions.csv" --holdout-only GSE221156
"$python" pancreas_linear_baseline.py data/pancreas_gse150724 "$linear/gse150724" "$base/gse150724/candidate/predictions.csv" --holdout-only GSE150724
"$python" pancreas_module_benchmark.py --matrix data/pancreas_pilot/expression.npz \
  --metadata data/pancreas_pilot/metadata.csv --stage full --output runs/original-paired.json
"$python" pancreas_pairing_control.py --matrix data/pancreas_pilot/expression.npz \
  --metadata data/pancreas_pilot/metadata.csv --frozen-results runs/original-paired.json \
  --output runs/pairing-control.json --permutations 128 --seed 20261125
~~~

## Paired donor intervals

Pair the model and matched-budget R comparator by study and one-based
query index. Run the 2,000 donor bootstrap draws with seed 20261125.

~~~bash
paired="$base/paired-comparators"
mkdir -p "$paired"
"$python" - "$base" "$paired" <<'PY'
from pathlib import Path
import sys
import pandas as pd

base, out = map(Path, sys.argv[1:])
keys = ["held_out_study", "query_index"]
for cohort, comparator in {
    "development": "development-coralysis",
    "enge": "enge-coralysis",
    "bandesh": "bandesh-paper-evaluation",
}.items():
    model = pd.read_csv(base / cohort / "predictions.csv")
    r = pd.read_csv(Path("runs") / comparator / "coralysis-1000-50/predictions.csv")
    joined = model.merge(
        r.rename(columns={"predicted": "coralysis_1000_50"}),
        on=keys, how="outer", validate="one_to_one", indicator=True,
    )
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Different query coverage for {cohort}")
    joined.drop(columns="_merge").to_csv(out / f"{cohort}.csv", index=False)
PY

paired_intervals() {
  local cohort="$1" input="$2" candidate="$3" baseline
  shift 3
  local endpoint=all
  if [[ " $* " == *" --low-frequency "* ]]; then endpoint=low; fi
  for baseline in stable_markers coralysis_1000_50; do
    "$python" bootstrap_annotation.py --metadata "$input/metadata.csv" \
      --predictions "$paired/$cohort.csv" --candidate "$candidate" --baseline "$baseline" \
      --seed 20261125 --replicates 2000 --output "$paired/$cohort-$endpoint-vs-$baseline.json" "$@"
  done
}
paired_intervals development data/pancreas_pilot stable_markers_direction
paired_intervals enge data/pancreas_enge stable_markers_direction --holdout-only GSE81547
paired_intervals bandesh data/pancreas_bandesh stable_markers_direction --holdout-only GSE221156
paired_intervals bandesh data/pancreas_bandesh stable_markers_direction --holdout-only GSE221156 --low-frequency
~~~

## Epsilon diagnostics

The first program reads regenerated local counts and calls. The historical
fraction and veto scripts accept a ZIP input. Build that ZIP locally from
the requested predictions after replay, then pass the local metadata root.

~~~bash
"$python" epsilon_error_profile.py . runs/epsilon-error-profile.json
mkdir -p .build
"$python" - <<'PY'
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

runs = Path("runs")
base = runs / "rare-corroboration"
paths = [Path("aligned-benchmark-inputs.sha256")]
paths.extend(base / cohort / "predictions.csv" for cohort in ("development", "enge", "bandesh"))
paths.append(base / "gse150724/candidate/predictions.csv")
for cohort, prefix in {
    "bandesh": runs / "bandesh-paper-evaluation",
    "gse150724": base / "gse150724",
}.items():
    paths.extend(prefix / setting / "predictions.csv" for setting in ("coralysis-500-10", "coralysis-1000-50"))
    for method in ("linear-baseline", "rankmap-external"):
        paths.append(runs / method / cohort / "predictions.csv")
with ZipFile(".build/replayed-predictions.zip", "w", ZIP_DEFLATED) as archive:
    for path in paths:
        archive.write(path, path.as_posix())
PY
"$python" epsilon_abundance.py .build/replayed-predictions.zip runs/epsilon-abundance --metadata-root .
"$python" rare_destination_veto.py .build/replayed-predictions.zip runs/rare-destination-veto.json --metadata-root .
"$python" epsilon_candidate_replay.py "$aligned" runs/fasolino-evaluation/candidate/predictions.csv \
  runs/fasolino-evaluation/epsilon-candidate-replay.json
~~~

## Matched retention and Fasolino marker check

The matched-retention control checks exact reproducibility against the
generated candidate labels. The marker check rebuilds the ranked gene panel
from the version-of-record Bandesh Dataset EV2 workbook and excludes genes
used by the fitted Fasolino model. See the [follow-up protocol](mgg-followup/PROTOCOL.md).

~~~bash
export PYTHONPATH="$PWD"
mkdir -p runs/mgg-followup
"$python" mgg-followup/mgg_matched_margin.py data/pancreas_bandesh \
  "$base/bandesh/predictions.csv" runs/mgg-followup/bandesh --holdout-only GSE221156
"$python" mgg-followup/mgg_matched_margin.py data/pancreas_gse150724 \
  "$base/gse150724/candidate/predictions.csv" runs/mgg-followup/enrichment --holdout-only GSE150724
"$python" mgg-followup/mgg_matched_margin.py "$aligned" \
  runs/fasolino-evaluation/candidate/predictions.csv runs/mgg-followup/fasolino --holdout-only GSE148073
curl -fsSL --retry 4 --retry-all-errors \
  'https://static-content.springer.com/esm/art%3A10.1038%2Fs44318-026-00744-w/MediaObjects/44318_2026_744_MOESM5_ESM.xlsx' \
  -o data/source/bandesh-ev2.xlsx
"$python" mgg-followup/mgg_build_marker_panel.py data/source/bandesh-ev2.xlsx runs/mgg-followup/marker-panel.tsv
"$python" mgg-followup/mgg_marker_check.py "$aligned" \
  runs/fasolino-evaluation/candidate/predictions.csv runs/mgg-followup/fasolino-markers \
  --panel runs/mgg-followup/marker-panel.tsv
~~~
