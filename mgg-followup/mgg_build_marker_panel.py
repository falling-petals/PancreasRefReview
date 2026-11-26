"""Extract ranked candidate rows from the version-of-record Bandesh Dataset EV2."""

import argparse
import csv
from hashlib import file_digest
from pathlib import Path
import xml.etree.ElementTree as ET
from zipfile import ZipFile


WORKBOOK_SHA256 = "55e74f822c215e39a8954b262052205d661c8436768bf8cd327422704b681426"
XML_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
SHEETS = {"alpha": 1, "beta": 3, "epsilon": 5}
HEADERS = ("GeneID", "BioType", "logFC_edgeR", "avg_logCPM_edgeR", "PValue_edgeR", "FDR_edgeR", "Comparison")
OUTPUT_COLUMNS = (
    "panel", "gene", "published_rank", "source_row", "source_gene_id",
    "avg_log_cpm", "log2_fold_change", "adjusted_p", "source_sha256",
)


def sheet_candidates(book: ZipFile, strings: list[str], panel: str, sheet: int) -> list[dict]:
    rows = []
    with book.open(f"xl/worksheets/sheet{sheet}.xml") as source:
        for _, item in ET.iterparse(source, events=("end",)):
            if item.tag != f"{{{XML_NS}}}row":
                continue
            number = int(item.attrib["r"])
            values = {}
            for cell in item:
                value = cell.findtext(f"{{{XML_NS}}}v")
                if value is not None:
                    column = cell.attrib["r"].rstrip("0123456789")
                    values[column] = strings[int(value)] if cell.get("t") == "s" else value
            item.clear()
            if number == 2 and tuple(values.values()) != HEADERS:
                raise ValueError(f"Unexpected Bandesh EV2 worksheet header in {panel}.")
            if number < 3 or values.get("B") != "protein_coding":
                continue
            if values["G"] != f"{panel.title()}-Other":
                raise ValueError(f"Unexpected comparison at {panel}:{number}.")
            logfc, logcpm, fdr = (float(values[column]) for column in ("C", "D", "F"))
            if logfc >= 3.0 and fdr < 0.05:
                gene_id = values["A"]
                rows.append({
                    "panel": panel,
                    "gene": gene_id.split(":", 1)[1].strip().upper(),
                    "source_row": number,
                    "source_gene_id": gene_id,
                    "avg_log_cpm": logcpm,
                    "log2_fold_change": logfc,
                    "adjusted_p": fdr,
                    "source_sha256": WORKBOOK_SHA256,
                })
    ranked = sorted(rows, key=lambda row: (-row["avg_log_cpm"], -row["log2_fold_change"],
                                           row["adjusted_p"], row["gene"], row["source_row"]))
    unique = {}
    for row in ranked:
        unique.setdefault(row["gene"], row)
    return [
        {**row, "published_rank": rank}
        for rank, row in enumerate(unique.values(), start=1)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, help="Published Dataset EV2 XLSX.")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.workbook.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != WORKBOOK_SHA256:
            raise ValueError("The workbook is not the version-of-record Bandesh EV2 source.")
    with ZipFile(args.workbook) as book, args.output.open("x", encoding="utf-8", newline="") as output:
        strings = ["".join(item.itertext()) for item in ET.fromstring(book.read("xl/sharedStrings.xml"))]
        writer = csv.DictWriter(output, fieldnames=OUTPUT_COLUMNS, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        for panel, sheet in SHEETS.items():
            writer.writerows(sheet_candidates(book, strings, panel, sheet))


if __name__ == "__main__":
    main()

