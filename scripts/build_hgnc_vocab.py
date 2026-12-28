"""Build standardized human protein-coding HGNC vocabulary JSON for SCP-FM."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import h5py

from src.preprocess.pop_fm.pop_fm_preprocess import _decode_str_array
from src.preprocess.scp_fm.gene_vocab import build_vocab_from_hgnc_tsv

HGNC_URL = "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/locus_groups/protein-coding_gene.txt"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build standardized protein-coding HGNC vocabulary.")
    parser.add_argument("--out", default="resources/cellgemma_hgnc_vocab.json")
    parser.add_argument("--tsv", default="/tmp/hgnc_protein_coding.txt")
    parser.add_argument("--vcc-genes", default="/archives/datasets/ai4bio_dataset/sc_perturbation/VCC_25/H1/gene_names.csv")
    parser.add_argument("--kolf-h5ad", default="/archives/datasets/ai4bio_dataset/sc_perturbation/Kolf_26/KOLF_Strong_Perturbations.h5ad")
    args = parser.parse_args(argv)

    tsv_path = Path(args.tsv)
    if not tsv_path.exists():
        subprocess.run(["curl", "-fsSL", HGNC_URL, "-o", str(tsv_path)], check=True)

    extra: list[str] = []
    vcc_path = Path(args.vcc_genes)
    if vcc_path.exists():
        extra.extend([line.strip() for line in vcc_path.read_text(encoding="utf-8").splitlines() if line.strip()])

    # Build initial HGNC approved + alias map to filter Kolf non-coding features cleanly.
    base_vocab = build_vocab_from_hgnc_tsv(tsv_path, extra_symbols=extra)
    vocab = base_vocab

    kolf_path = Path(args.kolf_h5ad)
    if kolf_path.exists():
        with h5py.File(kolf_path, "r") as f:
            k_syms = _decode_str_array(f["var"]["_index"][:])
        resolved_kolf = {vocab.resolve(s) or s for s in k_syms if vocab.resolve(s) is not None}
        print(f"Kolf coverage in standardized vocab: {len(resolved_kolf)} / {len(k_syms)}")

    out_path = vocab.save(args.out)
    print(f"Saved standardized protein-coding vocabulary: {vocab.size} symbols, {len(vocab.alias_to_symbol)} aliases -> {out_path}")


if __name__ == "__main__":
    main()
