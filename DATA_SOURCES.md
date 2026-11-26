# Data provenance and attribution

Each row names the study, the archive or curator, and the exact artifact to
fetch. REPRODUCE.md gives the download commands. The aligned benchmark input
digests are in aligned-benchmark-inputs.sha256.

| Study | Source used for the benchmark | Archive and citation |
|---|---|---|
| Baron | Human pancreas counts and annotation axes from the 2023-12-14 Gypsum release, non-diabetic human donors. | [GSE84133](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE84133) · [Bioconductor scRNAseq dataset inventory](https://github.com/BiocPy/scrnaseq#fetch-datasets) · [Baron et al.](https://doi.org/10.1016/j.cels.2016.08.011) |
| Muraro | CELLxGENE raw-count H5AD pinned to asset ac56150b-add4-4336-9059-6d3d3ce17f3b. | [Collection](https://cellxgene.cziscience.com/collections/6e8c5415-302c-492a-a5f9-f29c57ff18fb) · [Muraro et al.](https://doi.org/10.1016/j.cels.2016.09.002) |
| Segerstolpe | MuSiC healthy-donor export EMTABsce_healthy.rds, using published counts and annotations. | [MuSiC dataset vignette](https://xuranw.github.io/MuSiC/articles/MuSiC.html) · [E-MTAB-5061](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-5061) · [Segerstolpe et al.](https://doi.org/10.1016/j.cmet.2016.08.020) |
| Enge | CELLxGENE curated raw-count H5AD 08d4b9cf-3425-4413-a30f-8f97fe87b1e1, with author-inferred labels. | [GSE81547](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81547) · [Enge et al.](https://doi.org/10.1016/j.cell.2017.09.004) |
| Bandesh | CELLxGENE raw-count H5AD d45ff50f-90e1-4983-9388-c5b2ca1f2866, sampled by non-diabetic donor. | [GSE221156](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE221156) · [CELLxGENE collection](https://cellxgene.cziscience.com/collections/58e85c2f-d52e-4c19-8393-b854b84d516e) · [Bandesh et al.](https://doi.org/10.1038/s44318-026-00744-w) |
| Fasolino | CELLxGENE raw-count H5AD b984e7ba-cc0f-4fb4-a18d-af7f4aff55a7 and author annotations for adult autoantibody-negative controls. | [GSE148073](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE148073) · [CELLxGENE collection](https://cellxgene.cziscience.com/collections/51544e44-293b-4c2b-8c26-560678423380) · [Fasolino et al.](https://doi.org/10.1038/s42255-022-00531-x) |
| van Gurp | GSE150724 count matrices and barcodes, joined to published scPancMeta labels from commit 1667a2901770fb59dd1b41578c2ac8980d2958a0. | [GSE150724](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE150724) · [Pinned scPancMeta annotation](https://gitlab.com/kaddis-lab/scpancmeta/-/blob/1667a2901770fb59dd1b41578c2ac8980d2958a0/data/UMAP.rds) · [van Gurp et al.](https://doi.org/10.1038/s41467-022-29588-8) |

The files are fetched from the cited archives during reproduction. The
published Bandesh Dataset EV2 workbook supplies the ranked marker panel in the
Fasolino follow-up. [Bandesh Dataset EV2](https://static-content.springer.com/esm/art%3A10.1038%2Fs44318-026-00744-w/MediaObjects/44318_2026_744_MOESM5_ESM.xlsx)
