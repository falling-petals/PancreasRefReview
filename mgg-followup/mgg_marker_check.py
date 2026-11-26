"""Check held-out RNA expression for archived Fasolino changes to epsilon."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

from donor_cell_pilot import MAX_GENES, load_inputs, log_normalize


STUDY = "GSE148073"
TYPES = ("alpha", "beta", "epsilon")
SOURCE_TYPES = TYPES[:2]
BASELINE = "stable_markers"
REVIEW = "stable_markers_direction"
VOTE = "stable_markers_study_vote"
GUARD = "stable_markers_rare_corroboration"
GARNETT = {
    "INS", "IAPP", "GCG", "GC", "TTR", "LEPR", "PRG4", "SST", "CARTPT", "PCDH10",
    "PLAC8", "PPY", "GHRL", "CPA1", "CPA2", "SFRP5", "MMP7", "RGS10", "THY1", "VWF", "PTPRC",
}
# Fasolino Methods also names these genes in its post-classification cluster checks.
EXTRA_LABEL_MARKERS = {"KRT19", "RSG10"}
# Exclude genes encoding recognized hormones or neuropeptide precursors.
HORMONES = {
    "ADCYAP1", "ADM", "AGT", "AGRP", "AMH", "CALCA", "CALCB", "CCK", "CGA", "CGB1", "CGB2",
    "CGB3", "CGB5", "CGB7", "CGB8", "CRH", "DDT", "DLK1", "EDN1", "EDN2", "EDN3", "FAM19A1",
    "FAM19A2", "FAM19A3", "FAM19A4", "FAM19A5", "FGF19", "FGF21", "FGF23", "FSHB", "FST", "FSTL3",
    "GAL", "GAST", "GCG", "GH1", "GH2", "GHRH", "GHRL", "GIP", "GNRH1", "GNRH2",
    "GRP", "HAMP", "IAPP", "IGF1", "IGF2", "INHA", "INHBA", "INHBB", "INSL3", "INSL4",
    "INSL5", "INSL6", "INS", "INS-IGF2", "KISS1", "LHB", "LEP", "MIF", "MLN", "NMB",
    "NMU", "NMS", "NPB", "NPFF", "NPPA", "NPPB", "NPPC", "NPVF", "NPW", "NPY", "NPS",
    "NTS", "OXT", "PENK", "PDYN", "POMC", "PNOC", "PPY", "PRL", "PRLH", "PTH", "PTHLH",
    "PYY", "RLN1", "RLN2", "RLN3", "SCT", "SST", "TAC1", "TAC3", "TRH",
    "TSHB", "UCN", "UCN2", "UCN3", "UTS2", "UTS2B", "VIP", "VGF", "AVP", "CARTPT",
}
BANDESH = "https://doi.org/10.1038/s44318-026-00744-w"
BANDESH_EV2 = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs44318-026-00744-w/"
    "MediaObjects/44318_2026_744_MOESM5_ESM.xlsx"
)
FASOLINO_GARNETT = (
    "https://static-content.springer.com/esm/art%3A10.1038%2Fs42255-022-00531-x/"
    "MediaObjects/42255_2022_531_MOESM19_ESM.csv"
)
GARNETT_SHA256 = "d5c986e01f008b13c79915d462d3a0865a76410389b441108e61188bd0535f3c"
GENES_PER_PANEL = 12
MIN_PANEL_GENES = 3
MIN_DETECTED = 2
MAX_MATCHES = 20
MIN_SOURCE_MATCHES = 5
MIN_POSITIVE_MATCHES = 3
MAX_LOG2_DEPTH_GAP = 0.5


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def panel_audit(path: Path, genes: pd.Index, model_genes: set[str]) -> pd.DataFrame:
    panel = pd.read_csv(path, sep="\t", keep_default_na=False)
    fields = {"panel", "gene", "published_rank", "source_row", "source_gene_id", "avg_log_cpm",
              "log2_fold_change", "adjusted_p", "source_sha256"}
    if fields - set(panel) or set(panel.panel) != set(TYPES) or panel.duplicated(["panel", "gene"]).any():
        raise ValueError("The published candidates must have one row per gene within each of three panels.")
    if (panel.source_sha256.nunique() != 1 or panel.duplicated(["panel", "published_rank"]).any()
            or not panel.gene.eq(panel.gene.str.strip().str.upper()).all()):
        raise ValueError("Invalid published candidate ranks, symbols or source hash.")
    audit = panel.sort_values(["panel", "published_rank"]).reset_index(drop=True)
    audit["fasolino_label_marker"] = audit.gene.isin(GARNETT | EXTRA_LABEL_MARKERS)
    audit["hormone_or_neuropeptide"] = audit.gene.isin(HORMONES)
    audit["fitted_model_gene"] = audit.gene.isin(model_genes)
    audit["available_umi_column"] = audit.gene.isin(genes)
    audit["multiple_panel_signature"] = audit.gene.duplicated(keep=False)
    eligible = (audit.available_umi_column & ~audit.hormone_or_neuropeptide
                & ~audit.fasolino_label_marker & ~audit.fitted_model_gene & ~audit.multiple_panel_signature)
    avail_rank = audit.loc[eligible].groupby("panel").cumcount() + 1
    audit["panel_rank"] = avail_rank.reindex(audit.index).astype("Int64")
    audit["used"] = audit.panel_rank.le(GENES_PER_PANEL).fillna(False)
    audit["disposition"] = np.select(
        [audit.fasolino_label_marker, audit.hormone_or_neuropeptide, audit.fitted_model_gene,
         ~audit.available_umi_column, audit.multiple_panel_signature, audit.used.to_numpy(dtype=bool)],
        ["fasolino_label_marker", "hormone_or_neuropeptide", "fitted_model_gene",
         "missing_count_column", "multiple_panel_signature", "used"],
        default="below_prespecified_panel_rank",
    )
    return audit


def archive_query(
    metadata: pd.DataFrame, path: Path, query_rows: np.ndarray, expected: int,
) -> tuple[pd.DataFrame, pd.Index]:
    archive = pd.read_csv(path, dtype={"query_index": int}, keep_default_na=False)
    fields = {"held_out_study", "query_index", "true_cell_type", BASELINE, REVIEW, VOTE, GUARD}
    if fields - set(archive) or set(archive.held_out_study) != {STUDY} or not archive.query_index.is_unique:
        raise ValueError("The archived predictions must cover one Fasolino fold with unique query indices.")
    ids = pd.Index(query_rows + 1, name="query_index")
    if set(archive.query_index) != set(ids):
        raise ValueError("Archived predictions disagree with the aligned one-based query rows.")
    query = archive.set_index("query_index").loc[ids, [BASELINE, REVIEW, VOTE, GUARD]].copy()
    source = metadata.iloc[query_rows].set_axis(ids)
    if not archive.set_index("query_index").loc[ids, "true_cell_type"].eq(source.cell_type).all():
        raise ValueError("Archived source labels disagree with aligned metadata.")
    if not source.cell_barcode.is_unique or source.cell_barcode.eq("").any():
        raise ValueError("Expected unique, nonempty archived source cell barcodes.")
    query["source_donor"] = source.donor
    query["source_type"] = source.cell_type
    query["cell_barcode"] = source.cell_barcode
    proposed = query[BASELINE].ne("epsilon") & query[REVIEW].eq("epsilon")
    cases = query.index[proposed & query.source_type.ne("epsilon")]
    if len(cases) != expected:
        raise ValueError(f"Expected {expected} source-discordant changes to epsilon, found {len(cases)}.")
    if not query.loc[cases, GUARD].eq(query.loc[cases, REVIEW].where(
        query.loc[cases, VOTE].eq("epsilon"), query.loc[cases, BASELINE],
    )).all():
        raise ValueError("Archived corroboration disagrees with the epsilon destination rule.")
    query["guard_status"] = ""
    query.loc[cases, "guard_status"] = np.where(query.loc[cases, GUARD].eq("epsilon"), "retained", "blocked")
    query["unchanged_source"] = query[[BASELINE, REVIEW, GUARD]].eq(query.source_type, axis=0).all(axis=1)
    return query, cases


def add_panel_scores(
    query: pd.DataFrame, counts, genes: pd.Index, audit: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    depths = np.asarray(counts.sum(axis=1)).ravel()
    if (depths <= 0).any():
        raise ValueError("An aligned Fasolino count row has no reads in the shared gene universe.")
    query["shared_umi"] = depths.astype(np.int64)
    query["shared_detected_genes"] = counts.getnnz(axis=1)
    query["log2_shared_umi"] = np.log2(depths)
    selected = audit.loc[audit.used, ["panel", "gene"]]
    panel_counts = counts[:, genes.get_indexer(selected.gene)].toarray()
    score = np.log1p(10_000 * panel_counts / depths[:, None])
    columns = query.copy()
    coverage = {}
    for name in TYPES:
        keep = selected.panel.eq(name).to_numpy()
        coverage[name] = int(keep.sum())
        columns[f"{name}_panel_mean"] = score[:, keep].mean(axis=1) if coverage[name] else np.nan
        columns[f"{name}_detected"] = (panel_counts[:, keep] > 0).sum(axis=1)
    raw = pd.DataFrame(
        panel_counts.astype(np.int64), index=query.index, columns=[f"count_{gene}" for gene in selected.gene],
    )
    return columns.join(raw), coverage


def closest(query: pd.DataFrame, index: int, pool: pd.Index) -> pd.DataFrame:
    controls = query.loc[pool]
    distances = (controls.log2_shared_umi - query.at[index, "log2_shared_umi"]).abs()
    return (
        controls.assign(log2_depth_gap=distances)
        .loc[(distances <= MAX_LOG2_DEPTH_GAP) & (controls.index != index)]
        .sort_index()
        .sort_values("log2_depth_gap", kind="stable")
        .head(MAX_MATCHES)
    )


def quantile(controls: pd.DataFrame, column: str, q: float, required: int) -> float:
    values = controls[column].dropna()
    return float(values.quantile(q)) if len(values) >= required else np.nan


def evidence(source: bool | None, epsilon: bool | None) -> str:
    if source and epsilon:
        return "mixed_panel_support"
    if source:
        return "source_panel_support" if epsilon is False else "source_panel_support_epsilon_unresolved"
    if epsilon:
        return "epsilon_panel_support" if source is False else "epsilon_panel_support_source_unresolved"
    return "ambiguous"


def analyze_cases(
    query: pd.DataFrame, cases: pd.Index, cohort: str, coverage: dict[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    unchanged = query[query.unchanged_source]
    source_groups = unchanged.groupby(["source_donor", "source_type"]).groups
    epsilon_cells = query[query.source_type.eq("epsilon")]
    positives_by_donor = epsilon_cells.groupby("source_donor").groups
    empty = query.index[:0]
    rows, links = [], []
    for case_id, case in query.loc[cases].iterrows():
        donor, source_type = case.source_donor, case.source_type
        local_epsilon = positives_by_donor.get(donor, empty)
        pools = {
            "unchanged_source_type": source_groups.get((donor, source_type), empty),
            "source_epsilon_same_donor": local_epsilon,
            "source_epsilon_other_donors": epsilon_cells.index.difference(local_epsilon),
        }
        matched = {role: closest(query, case_id, pool) for role, pool in pools.items()}
        negatives = matched["unchanged_source_type"]
        same_donor = matched["source_epsilon_same_donor"]
        across_donor = matched["source_epsilon_other_donors"]
        has_source_panel = source_type in SOURCE_TYPES and coverage[source_type] >= MIN_PANEL_GENES
        source_score_col = f"{source_type}_panel_mean" if has_source_panel else "epsilon_panel_mean"
        background_epsilon_q90 = quantile(negatives, "epsilon_panel_mean", 0.9, MIN_SOURCE_MATCHES)
        source_q25 = quantile(negatives, source_score_col, 0.25, MIN_SOURCE_MATCHES) if has_source_panel else np.nan
        same_donor_q25 = quantile(same_donor, "epsilon_panel_mean", 0.25, MIN_POSITIVE_MATCHES)
        across_donor_q25 = quantile(across_donor, "epsilon_panel_mean", 0.25, MIN_POSITIVE_MATCHES)
        source_score = float(case[source_score_col]) if has_source_panel else np.nan
        source_detected = int(case[f"{source_type}_detected"]) if has_source_panel else None
        source_supported = None
        if np.isfinite(source_q25) and source_detected is not None:
            source_supported = bool(source_detected >= MIN_DETECTED and source_score >= source_q25)

        destination_support = []
        for cutoff in (same_donor_q25, across_donor_q25):
            supported = None
            if (coverage["epsilon"] >= MIN_PANEL_GENES and np.isfinite(background_epsilon_q90)
                    and np.isfinite(cutoff) and cutoff > background_epsilon_q90):
                supported = bool(
                    case.epsilon_detected >= MIN_DETECTED and case.epsilon_panel_mean >= cutoff
                )
            destination_support.append(supported)
        epsilon_supported, epsilon_supported_across_donor = destination_support
        rows.append({
            "cohort": cohort,
            "query_index": case_id,
            "source_donor": donor,
            "source_type": source_type,
            "guard_status": case.guard_status,
            "shared_umi": int(case.shared_umi),
            "source_mean": source_score,
            "source_detected": source_detected,
            "epsilon_mean": case.epsilon_panel_mean,
            "epsilon_detected": int(case.epsilon_detected),
            "n_unchanged_source_type": len(negatives),
            "n_source_epsilon_same_donor": len(same_donor),
            "n_source_epsilon_other_donors": len(across_donor),
            "source_q25_matched_unchanged": source_q25,
            "source_median_matched_unchanged": (
                quantile(negatives, source_score_col, 0.5, MIN_SOURCE_MATCHES) if has_source_panel else np.nan
            ),
            "epsilon_median_matched_unchanged": quantile(negatives, "epsilon_panel_mean", 0.5, MIN_SOURCE_MATCHES),
            "epsilon_q90_matched_unchanged": background_epsilon_q90,
            "epsilon_q25_matched_source_epsilon_same_donor": same_donor_q25,
            "epsilon_q25_matched_source_epsilon_other_donors": across_donor_q25,
            "source_panel_supported": source_supported,
            "epsilon_panel_supported_same_donor": epsilon_supported,
            "epsilon_panel_supported_other_donors": epsilon_supported_across_donor,
            "expression_support": evidence(source_supported, epsilon_supported),
            "expression_support_other_donor_calibration": evidence(source_supported, epsilon_supported_across_donor),
        })
        for role, controls in matched.items():
            links.extend(
                {"cohort": cohort, "query_index": case_id, "control_role": role,
                 "control_query_index": control_id, "log2_depth_gap": gap}
                for control_id, gap in controls.log2_depth_gap.items()
            )
    return pd.DataFrame(rows), pd.DataFrame(links, columns=[
        "cohort", "query_index", "control_role", "control_query_index", "log2_depth_gap",
    ])


def summary_row(cases: pd.DataFrame) -> dict:
    def median(values: pd.Series) -> float | None:
        return float(values.median()) if values.notna().any() else None

    return {
        "cases": len(cases),
        "donors": int(cases.source_donor.nunique()),
        "guard_status_counts": dict(Counter(cases.guard_status)),
        "evidence": dict(Counter(cases.expression_support)),
        "evidence_other_donor_calibration": dict(Counter(cases.expression_support_other_donor_calibration)),
        "source_controls_adequate": int(cases.n_unchanged_source_type.ge(MIN_SOURCE_MATCHES).sum()),
        "source_panel_supported": int(cases.source_panel_supported.eq(True).sum()),
        "epsilon_panel_supported_same_donor": int(cases.epsilon_panel_supported_same_donor.eq(True).sum()),
        "epsilon_panel_supported_other_donors": int(cases.epsilon_panel_supported_other_donors.eq(True).sum()),
        "epsilon_comparison_resolved_same_donor": int(cases.epsilon_panel_supported_same_donor.notna().sum()),
        "epsilon_comparison_resolved_other_donors": int(cases.epsilon_panel_supported_other_donors.notna().sum()),
        "source_epsilon_same_donor_adequate": int(cases.n_source_epsilon_same_donor.ge(MIN_POSITIVE_MATCHES).sum()),
        "source_epsilon_other_donors_adequate": int(cases.n_source_epsilon_other_donors.ge(MIN_POSITIVE_MATCHES).sum()),
        "median_shared_umi": median(cases.shared_umi),
        "median_epsilon_detected": median(cases.epsilon_detected),
        "median_source_detected": median(cases.source_detected),
        "median_epsilon_score_minus_matched_unchanged": median(
            cases.epsilon_mean - cases.epsilon_median_matched_unchanged
        ),
        "median_source_score_minus_matched_unchanged": median(
            cases.source_mean - cases.source_median_matched_unchanged
        ),
    }


def summarize(query: pd.DataFrame, cases: pd.DataFrame) -> dict:
    epsilon = query[query.source_type.eq("epsilon")]
    positive_rows = []
    for donor, group in epsilon.groupby("source_donor"):
        measured = group.epsilon_panel_mean.dropna()
        positive_rows.append({
            "donor": donor,
            "cells": len(group),
            "median_shared_umi": float(group.shared_umi.median()),
            "median_epsilon_panel_mean": float(measured.median()) if len(measured) else None,
            "cells_detecting_two_epsilon_panel_genes": int(group.epsilon_detected.ge(MIN_DETECTED).sum()),
            "unchanged_source_epsilon_cells": int(group.unchanged_source.sum()),
        })
    groups = {}
    for columns in (["source_donor"], ["guard_status"], ["source_type", "guard_status"],
                    ["source_donor", "source_type", "guard_status"]):
        groups["by_" + "_and_".join(columns)] = [
            {**dict(zip(columns, key, strict=True)), **summary_row(group)}
            for key, group in cases.groupby(columns)
        ]
    return {
        "all_cases": summary_row(cases),
        "alpha_beta_cases": summary_row(cases[cases.source_type.isin(SOURCE_TYPES)]),
        "source_epsilon_controls_by_donor": positive_rows,
        **groups,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aligned", type=Path, help="Frozen benchmark directory for the Fasolino fold.")
    parser.add_argument("archived_predictions", type=Path)
    parser.add_argument("output", type=Path, help="New analysis directory.")
    parser.add_argument("--panel", type=Path, required=True, help="Ranked panel generated from the published Bandesh Dataset EV2 workbook.")
    parser.add_argument("--expected-changed", type=int, default=33)
    args = parser.parse_args()

    from bioinfo_stable_markers import select_stable_genes

    args.output.mkdir(parents=True, exist_ok=False)
    counts_path, metadata_path, genes_path = [
        args.aligned / name for name in ("expression.npz", "metadata.csv", "genes.txt")
    ]
    counts, (study, _, labels) = load_inputs(counts_path, metadata_path)
    genes = pd.Index(genes_path.read_text(encoding="utf-8-sig").splitlines()).str.strip().str.upper()
    if len(genes) != counts.shape[1] or not genes.is_unique or "" in genes:
        raise ValueError("Gene symbols must uniquely identify the aligned count columns.")
    reference = study != STUDY
    if not reference.any() or reference.all():
        raise ValueError("Expected reference data and a Fasolino holdout.")
    normalized_reference, zero_reference = log_normalize(counts[reference])
    if zero_reference.any():
        raise ValueError("Zero-library reference cells are outside the frozen benchmark.")
    fitted = genes[select_stable_genes(normalized_reference, labels[reference], study[reference], MAX_GENES)]
    audit = panel_audit(args.panel, genes, set(fitted))
    audit.to_csv(args.output / "panel-audit.tsv", sep="\t", index=False)
    (args.output / "fitted-model-genes.txt").write_text("\n".join(fitted) + "\n", encoding="utf-8")
    print("Available panel genes:", audit[audit.used].groupby("panel").size().to_dict(), flush=True)

    metadata = pd.read_csv(metadata_path, dtype=str, keep_default_na=False)
    query_rows = np.flatnonzero(~reference)
    query_counts = counts[query_rows]
    # Only the Fasolino query contributes to this raw-UMI expression check.
    if not np.equal(query_counts.data, np.floor(query_counts.data)).all():
        raise ValueError("Fasolino query expression must contain raw integer UMI counts.")
    query, cases = archive_query(metadata, args.archived_predictions, query_rows, args.expected_changed)
    query, coverage = add_panel_scores(query, query_counts, genes, audit)
    query["role"] = np.select(
        [query.index.isin(cases), query.source_type.eq("epsilon")],
        ["review_change_to_epsilon", "source_epsilon_control"],
        default="matched_unchanged_source_type",
    )

    epsilon_donors = query.loc[query.source_type.eq("epsilon"), "source_donor"].value_counts().sort_index()
    if epsilon_donors.empty:
        raise ValueError("The aligned cohort contains no source-epsilon control.")
    omitted_donor = epsilon_donors.idxmax()
    branches = {
        "all_donors": query,
        "omit_largest_source_epsilon_donor": query[query.source_donor.ne(omitted_donor)],
    }
    case_tables, match_tables, summaries = [], [], {}
    for cohort, cells in branches.items():
        case_table, match_table = analyze_cases(cells, cases.intersection(cells.index), cohort, coverage)
        case_tables.append(case_table)
        match_tables.append(match_table)
        summaries[cohort] = summarize(cells, case_table) if not case_table.empty else {"all_cases": {"cases": 0}}
    figures = pd.concat(case_tables, ignore_index=True)
    matches = pd.concat(match_tables, ignore_index=True)
    report_cells = query.index.isin(cases.union(pd.Index(matches.control_query_index))) | query.source_type.eq("epsilon")
    query.loc[report_cells].to_csv(args.output / "marker-cells.csv", index_label="query_index")
    figures.to_csv(args.output / "marker-figure.csv", index=False)
    matches.to_csv(args.output / "marker-matches.csv", index=False)
    report = {
        "study": STUDY,
        "analysis": "Retrospective non-hormone RNA expression comparison using frozen predictions and adult Fasolino source labels.",
        "interpretation": (
            "The modules measure expression support conditional on the shared assay, published panels and available controls. "
            "Source labels also use this RNA assay, with separately published marker inputs and trained classifier features. "
            "Insufficient capture or comparison coverage leaves the expression evidence unresolved."
        ),
        "sources": {
            "bandesh_version_of_record": BANDESH,
            "bandesh_dataset_ev2": BANDESH_EV2,
            "bandesh_dataset_ev2_sha256": audit.source_sha256.iloc[0],
            "fasolino_garnett_supplementary_table_17": FASOLINO_GARNETT,
            "fasolino_garnett_sha256": GARNETT_SHA256,
            "fasolino_garnett_input_markers": sorted(GARNETT),
            "fasolino_cluster_marker_additions": sorted(EXTRA_LABEL_MARKERS),
            "hormone_and_neuropeptide_exclusions": sorted(HORMONES),
        },
        "inputs": {path.name: sha256(path) for path in (
            counts_path, metadata_path, genes_path, args.panel, args.archived_predictions,
        )},
        "alignment": {"query_cells": len(query), "query_donors": int(query.source_donor.nunique()),
                      "source_epsilon_cells": int(epsilon_donors.sum()), "archive_changed_cases": len(cases)},
        "reference_only_fitted_genes": len(fitted),
        "panel": {
            "candidate_selection": (
                "Rank the published Bandesh EV2 edgeR one-vs-other rows by decreasing average logCPM, decreasing "
                "log2 fold change, increasing FDR, then gene symbol and source row. Retain protein-coding "
                "transcripts with FDR < 0.05 and log2 fold change >= 3. Exclude genes qualifying for "
                "multiple target panels. "
                "Within each ranking, take up to twelve eligible genes after symbol availability, model and marker exclusions."
            ),
            "coverage": coverage,
            "genes": {name: audit.loc[audit.used & audit.panel.eq(name), "gene"].tolist() for name in TYPES},
            "min_panel_genes_for_support": MIN_PANEL_GENES,
            "score": "Mean log1p(CP10K) across all included genes, including zeros.",
            "depth_universe": "Raw UMI sum over genes shared by the Fasolino counts and development reference.",
        },
        "matching": {
            "unchanged_source_type": "Same donor and author label, with baseline, review and corroborated predictions unchanged and all equal to the author label.",
            "source_epsilon": "Source annotation epsilon regardless of frozen predictions. Same-donor matches are primary. Other-donor matches are descriptive sensitivity.",
            "nearest": MAX_MATCHES,
            "caliper_abs_log2_umi": MAX_LOG2_DEPTH_GAP,
            "tie_break": "Ascending archived one-based query index. Controls may be reused across cases.",
            "min_unchanged_controls": MIN_SOURCE_MATCHES,
            "min_positive_controls": MIN_POSITIVE_MATCHES,
        },
        "expression_support_rules": {
            "source": "For alpha/beta, detect at least two source-panel genes and reach the matched unchanged controls' score quartile 1.",
            "epsilon": (
                "Detect at least two epsilon-panel genes and reach the matched source-epsilon score quartile 1 "
                "when that quartile exceeds the matched unchanged source controls' 90th percentile."
            ),
            "evidence_convention": (
                "The primary expression result uses the same-donor epsilon comparison. A small panel, too few eligible "
                "controls or overlapping epsilon calibration leaves a comparison unresolved. Unseen counts may reflect dropout."
            ),
        },
        "excluded_largest_source_epsilon_donor": {
            "donor": omitted_donor,
            "source_epsilon_cells": int(epsilon_donors.loc[omitted_donor]),
        },
        "cohorts": summaries,
    }
    with (args.output / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()

