# MGG follow-up analyses

2026-11-26. We specified these analyses after the original cohort scores were known and before running the two new analyses. The inputs, data selection, representation, and original decisions remain frozen. Both analyses are retrospective. Author annotations are the reference labels for scoring.

## Fasolino expression support

Use the original adult-control aligned count matrix and frozen predictions. Select proposed changes from a non-epsilon prototype into epsilon. Retain whether corroboration vetoed the change. Use alpha and beta as the main source-type comparisons and report every candidate. Fix the externally published alpha, beta and epsilon signature inputs and all matching and analysis rules before scoring. Exclude hormone and known label markers and genes used in the fitted marker representation. Compare to available annotated epsilon controls and to unchanged controls of the original type from the same donor at comparable library depth. Report unavailable controls, all gene exclusions, donor-level variation, and results with the dominant epsilon donor omitted. Expression signatures provide evidence about resemblance to annotated classes, with identity requiring independent assays.

## Same-count relative margin control

Use the frozen Fasolino, GSE150724 and Bandesh cohorts. Reconstruct each candidate's original predictions from the reference-only pipeline and require exact agreement with archived labels before scoring. Among original proposed changes into each low-frequency destination, retain exactly as many as corroboration retained, in ascending order of the original relative prototype margin and then query-row order. Leave unrelated decisions unchanged. Match counts without looking at source labels. Compare useful and harmful changes, changes between two incorrect labels, low-frequency macro-F1, and epsilon TP, FP, FN and donor fraction discrepancy. Treat the result as a count-matched retrospective control. In cohorts where all incoming epsilon changes disagree with source labels, compare selection across other low-frequency destinations.
