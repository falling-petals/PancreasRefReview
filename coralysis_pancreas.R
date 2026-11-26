#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2L || length(args) > 3L) {
    stop("Usage: Rscript coralysis_pancreas.R <input-dir> <predictions.csv> [holdout-study]",
         call. = FALSE)
}

positive_setting <- function(name, default) {
    value <- suppressWarnings(as.integer(Sys.getenv(name, as.character(default))))
    if (is.na(value) || value < 1L) stop("Invalid positive integer for ", name, call. = FALSE)
    value
}

n_hvg <- positive_setting("CORALYSIS_HVG", 500L)
n_runs <- positive_setting("CORALYSIS_L", 10L)
message("Coralysis reference mapping settings | HVGs ", n_hvg, " | L ", n_runs)

suppressPackageStartupMessages({
    library(Matrix)
    library(SingleCellExperiment)
})

validate_strings <- function(values, field) {
    if (anyNA(values) || any(!nzchar(trimws(values)))) {
        stop("Missing or empty values in ", field, ".", call. = FALSE)
    }
}

read_inputs <- function(input_dir) {
    metadata <- utils::read.csv(
        file.path(input_dir, "metadata.csv"),
        colClasses = "character", check.names = FALSE
    )
    fields <- c("study", "donor", "cell_type")
    if (any(vapply(fields, function(field) sum(names(metadata) == field) != 1L, logical(1)))) {
        stop("metadata.csv requires one column each named study, donor, and cell_type.",
             call. = FALSE)
    }
    for (field in fields) {
        validate_strings(metadata[[field]], field)
    }

    genes <- readLines(file.path(input_dir, "genes.txt"), encoding = "UTF-8")
    validate_strings(genes, "genes.txt")
    if (anyDuplicated(genes)) {
        stop("genes.txt must contain unique gene identifiers.", call. = FALSE)
    }
    raw <- Matrix::readMM(file.path(input_dir, "expression.mtx"))
    if (any(dim(raw) == 0L) || !identical(dim(raw), c(nrow(metadata), length(genes)))) {
        stop("expression.mtx must be cells by genes, with rows aligned to metadata.csv ",
             "and columns aligned to genes.txt.", call. = FALSE)
    }
    counts <- methods::as(t(raw), "CsparseMatrix")
    if (!inherits(counts, "dgCMatrix")) {
        counts <- methods::as(methods::as(counts, "dMatrix"), "generalMatrix")
    }
    if (any(!is.finite(counts@x) | counts@x < 0)) {
        stop("expression.mtx must contain finite nonnegative raw expression.", call. = FALSE)
    }

    # Compute each cell's size from all shared genes before any fold-specific filtering.
    library_size <- Matrix::colSums(counts)
    if (any(!is.finite(library_size))) {
        stop("A cell has a nonfinite library size.", call. = FALSE)
    }
    zero_libraries <- library_size == 0
    library_size[zero_libraries] <- 1
    counts@x <- log1p(10000 * (counts@x / rep.int(library_size, diff(counts@p))))
    if (any(zero_libraries)) {
        message("Zero-library cells retained as zeros: ", sum(zero_libraries))
    }
    dimnames(counts) <- list(genes, paste0("cell_", seq_len(nrow(metadata))))
    list(logcounts = counts, metadata = metadata)
}

predict_fold <- function(holdout, inputs) {
    metadata <- inputs$metadata
    query_indices <- which(metadata$study == holdout)
    reference_indices <- which(metadata$study != holdout)
    ref_metadata <- metadata[reference_indices, , drop = FALSE]
    ref <- SingleCellExperiment(
        assays = list(logcounts = inputs$logcounts[, reference_indices, drop = FALSE]),
        colData = S4Vectors::DataFrame(
            label = ref_metadata$cell_type,
            study = ref_metadata$study,
            donor = ref_metadata$donor,
            row.names = colnames(inputs$logcounts)[reference_indices]
        )
    )
    query <- SingleCellExperiment(
        assays = list(logcounts = inputs$logcounts[, query_indices, drop = FALSE])
    )
    query_names <- colnames(query)

    set.seed(123)
    hvgs <- scran::getTopHVGs(ref, n = n_hvg)
    if (!length(hvgs) || anyNA(hvgs) || !all(hvgs %in% rownames(ref))) {
        stop("Coralysis reference HVG selection failed for ", holdout, ".", call. = FALSE)
    }
    ref <- ref[hvgs, ]
    query <- query[hvgs, ]
    message("Held out ", holdout, " | reference cells ", ncol(ref),
            " | query cells ", ncol(query), " | reference HVGs ", length(hvgs))

    set.seed(123)
    ref <- Coralysis::RunParallelDivisiveICP(
        object = ref, batch.label = "study", L = n_runs, k = 8L,
        build.train.params = list(nhvg = length(hvgs)), scale.by = NULL,
        threads = 4L, RNGseed = 123L
    )
    ref <- Coralysis::RunPCA(ref, return.model = TRUE, pca.method = "stats")

    set.seed(1024)
    mapped <- Coralysis::ReferenceMapping(
        ref = ref, query = query, ref.label = "label",
        scale.query.by = NULL, project.umap = FALSE, k.nn = 5L,
        label.prune.cutoff = 0
    )
    predicted <- as.character(mapped$coral_labels)
    if (!identical(colnames(mapped), query_names) ||
        length(predicted) != length(query_indices) || anyNA(predicted) ||
        !all(predicted %in% ref_metadata$cell_type)) {
        stop("Coralysis failed to return aligned closed-set predictions for ", holdout, ".",
             call. = FALSE)
    }
    data.frame(held_out_study = holdout, query_index = query_indices, predicted = predicted)
}

if (!requireNamespace("Coralysis", quietly = TRUE) ||
    as.character(utils::packageVersion("Coralysis")) != "1.0.0") {
    stop("This runner requires Coralysis 1.0.0 from Bioconductor 3.22.", call. = FALSE)
}
inputs <- read_inputs(args[[1L]])
studies <- sort(unique(inputs$metadata$study), method = "radix")
if (length(studies) < 2L) {
    stop("At least two studies are required.", call. = FALSE)
}
if (length(args) == 3L) {
    if (!args[[3L]] %in% studies) {
        stop("Unknown held-out study: ", args[[3L]], call. = FALSE)
    }
    studies <- args[[3L]]
}
predictions <- do.call(rbind, lapply(studies, predict_fold, inputs = inputs))
utils::write.csv(predictions, args[[2L]], row.names = FALSE, fileEncoding = "UTF-8")

