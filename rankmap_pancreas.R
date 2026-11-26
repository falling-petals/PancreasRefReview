#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3L) {
    stop("Usage: rankmap_pancreas.R <input-dir> <predictions.csv> <holdout-study>",
         call. = FALSE)
}
input_dir <- args[[1L]]
output <- args[[2L]]
holdout <- args[[3L]]

suppressPackageStartupMessages(library(Matrix))
rankmap_source <- Sys.getenv("RANKMAP_SOURCE_DIR")
if (nzchar(rankmap_source)) {
    description <- read.dcf(file.path(rankmap_source, "DESCRIPTION"))
    if (description[1L, "Version"] != "1.0.0" || description[1L, "git_last_commit"] != "4a49131") {
        stop("Unexpected RankMap source release.", call. = FALSE)
    }
    upstream <- new.env()
    upstream$glmnet <- glmnet::glmnet
    upstream$cv.glmnet <- glmnet::cv.glmnet
    for (script in c("compute_ranked_matrix.R", "rank_model.R")) {
        sys.source(file.path(rankmap_source, "R", script), envir = upstream)
    }
    train_rank <- upstream$trainRankModel
    predict_rank <- upstream$predictRankModel
    message("Using the unchanged Bioconductor 3.23 RankMap source functions for numeric matrices.")
} else {
    if (as.character(utils::packageVersion("RankMap")) != "1.0.0") {
        stop("The fixed comparator is RankMap 1.0.0.", call. = FALSE)
    }
    train_rank <- RankMap::trainRankModel
    predict_rank <- RankMap::predictRankModel
}

metadata <- utils::read.csv(file.path(input_dir, "metadata.csv"),
                            colClasses = "character", check.names = FALSE)
genes <- readLines(file.path(input_dir, "genes.txt"), encoding = "UTF-8")
raw <- Matrix::readMM(file.path(input_dir, "expression.mtx"))
if (!identical(dim(raw), c(nrow(metadata), length(genes))) ||
    anyDuplicated(genes) || anyNA(genes) || any(!nzchar(genes))) {
    stop("Expression rows and columns must match metadata and unique gene symbols.", call. = FALSE)
}
reference <- which(metadata$study != holdout)
query <- which(metadata$study == holdout)
if (!length(reference) || length(query) < 2L ||
    anyNA(metadata$cell_type[reference]) || any(!nzchar(metadata$cell_type[reference]))) {
    stop("A valid labeled reference and held-out study are required.", call. = FALSE)
}
counts <- methods::as(t(raw), "CsparseMatrix")
rm(raw)
if (any(!is.finite(counts@x) | counts@x < 0)) {
    stop("Counts must contain finite nonnegative values.", call. = FALSE)
}
library_size <- pmax(Matrix::colSums(counts), 1)
counts@x <- log1p(1e4 * counts@x / rep.int(library_size, diff(counts@p)))
rownames(counts) <- genes

# The official wrapper retains the 500 most variable genes in the
# reference. Compute the same ordering without densifying the full matrix.
ref <- counts[, reference, drop = FALSE]
n <- ncol(ref)
variance <- (Matrix::rowSums(ref ^ 2) - n * Matrix::rowMeans(ref) ^ 2) / (n - 1)
features <- order(variance, decreasing = TRUE)[seq_len(min(500L, length(genes)))]
ref <- ref[features, , drop = FALSE]
target <- counts[features, query, drop = FALSE]
rm(counts)

# The RankMap scaling step is undefined for all-zero feature vectors.
if (any(Matrix::colSums(ref) == 0)) {
    stop("A reference cell has zero expression on the selected genes.", call. = FALSE)
}
scorable <- Matrix::colSums(target) > 0
if (sum(scorable) < 2L) {
    stop("RankMap v1.0.0 needs at least two query cells with selected expression.", call. = FALSE)
}
set.seed(20261125L)
message("RankMap 1.0.0 | holdout ", holdout, " | ", length(reference), " reference | ",
        length(query), " query | ", length(features), " reference variance features | k=300")
fit <- train_rank(data = ref, labels = metadata$cell_type[reference],
                               alpha = 0.1, cv = FALSE, k = 300L)
labels <- rep.int("unknown", length(query))
labels[scorable] <- as.vector(predict_rank(
    model = fit, new_data = target[, scorable, drop = FALSE], lambda = 0.01, k = 300L
))
if (anyNA(labels) || !all(labels %in% c(metadata$cell_type[reference], "unknown"))) {
    stop("Unexpected classifier labels.", call. = FALSE)
}
message("Query rows with zero selected expression counted as unknown: ", sum(!scorable))
utils::write.csv(data.frame(held_out_study = holdout, query_index = query, predicted = labels),
                 output, row.names = FALSE)

