"""Verify the zero-variance Norman target columns using original GEO UMI counts.

Use the raw matrix and barcode order from GSE133344, not a subset of filtered
barcodes. This audit never supplies features or exclusions to model fitting.
"""

import argparse
import csv
import gzip
import json
from pathlib import Path
from subprocess import PIPE, Popen, run

import h5py
import numpy as np

from scripts.verify_scp_fm_001 import column, require, source, target_coverage


def geo_counts(folder, genes, barcodes):
    def geo(suffix):
        return folder / f"GSE133344_raw_{suffix}.gz"

    with gzip.open(geo("genes.tsv"), "rt") as handle:
        rows = {
            row: name
            for row, (identifier, name) in enumerate(
                csv.reader(handle, delimiter="\t"), 1
            )
            if genes.get(name) == identifier
        }
    require(
        len(rows) == len(genes) and set(rows.values()) == set(genes),
        "Unmatched gene ID",
    )
    # Stream the multi-GB sparse file without loading all 442 million entries.
    pattern = "^(" + "|".join(map(str, rows)) + ") "
    with Popen(["gzip", "-cd", geo("matrix.mtx")], stdout=PIPE, bufsize=0) as reader:
        # Consume the dimension record before matching row IDs. Unbuffered I/O
        # keeps the next data record in the pipe for the search process.
        header = reader.stdout.readline()
        require(
            header.startswith(b"%%MatrixMarket matrix coordinate integer"),
            "Unexpected matrix format",
        )
        while header.startswith(b"%"):
            header = reader.stdout.readline()
        n_genes, n_barcodes, _ = map(int, header.split())
        require(max(rows) <= n_genes, "Missing GEO rows")
        selected = run(
            ["grep", "-E", pattern],
            stdin=reader.stdout,
            capture_output=True,
            check=False,
        )
        require(
            reader.wait() == 0 and selected.returncode in (0, 1),
            "Cannot read GEO matrix",
        )
    positions = {bc: i for i, bc in enumerate(barcodes)}
    require(len(positions) == len(barcodes), "Duplicate cell barcodes")
    index = {}
    with gzip.open(geo("barcodes.tsv"), "rt") as handle:
        total = 0
        for total, line in enumerate(handle, 1):
            bc = line.strip()
            if bc in positions:
                index[total] = positions[bc]
    require(total == n_barcodes, "GEO barcode count mismatch")
    require(
        len(set(index.values())) == len(index) == len(positions),
        "Unmatched raw barcode",
    )
    counts = {name: np.zeros(len(barcodes), dtype="i8") for name in genes}
    for line in selected.stdout.splitlines():
        k, j, umi = map(int, line.split())
        if j in index:
            counts[rows[k]][index[j]] += umi
    with gzip.open(geo("cell_identities.csv"), "rt") as handle:
        controls = {
            row["cell_barcode"]
            for row in csv.DictReader(handle)
            if all(
                g.startswith("NegCtrl")
                for g in row["guide_identity"].split("__")[0].split("_")
            )
        }
    return counts, controls


def check(project, geo):
    root = project / "outputs/scp_fm/exp_001"
    cfg = json.loads((root / "config.json").read_text())
    archive = project / cfg["runtime"]["archive"]
    expression, labels, _, held, symbols = source(archive)
    n, missing = target_coverage(expression, labels, held, symbols)
    require(missing, "No zero-variance targets")
    with h5py.File(archive) as h:
        barcodes = column(h["obs/cell_barcode"])
        ids = column(h["var/gene_id"])
        genes = {g: ids[symbols.index(g)] for g in sorted(missing)}
        counts = {g: h["layers/counts"][:, symbols.index(g)] for g in genes}
    original, controls = geo_counts(geo, genes, barcodes)
    control = labels == "ctrl"
    require(set(barcodes[control]).issubset(controls), "Unexpected control labels")
    report = {
        "source": "GSE133344_raw_matrix.mtx.gz",
        "matched_barcodes": len(barcodes),
        "confirmed_controls": int(control.sum()),
        "target_genes": n,
        "targets": {},
    }
    for gene, gene_id in genes.items():
        raw = original[gene]
        require(np.array_equal(raw, counts[gene]), f"Counts differ for {gene}")
        values = expression[:, symbols.index(gene)].toarray().ravel()
        require(np.array_equal(values > 0, raw > 0), f"Detection differs for {gene}")
        single = np.isin(labels, [f"{gene}+ctrl", f"ctrl+{gene}"])
        report["targets"][gene] = {
            "ensembl": gene_id,
            "controls_detected": int(np.count_nonzero(raw[control])),
            "single_perturbation_cells": int(single.sum()),
            "single_perturbation_detected": int(np.count_nonzero(raw[single])),
            "all_detected": int(np.count_nonzero(raw)),
            "count_mismatches": int(np.count_nonzero(counts[gene] != raw)),
            "detection_mismatches": int(np.count_nonzero((values > 0) != (raw > 0))),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--geo", type=Path, required=True)
    args = parser.parse_args()
    dest = args.project / "outputs/scp_fm/exp_001/qc"
    dest.mkdir(parents=True, exist_ok=True)
    result = json.dumps(check(args.project, args.geo), indent=2, allow_nan=False)
    (dest / "geo.json").write_text(result + "\n")
    print(result)
