import gzip

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from scripts.verify_scp_fm_001 import (
    expected_group,
    independent_metrics,
    pairwise,
    summary,
    target_coverage,
)
from scripts.verify_norman_controls import geo_counts


def test_barcode_order_and_gene_identifiers(tmp_path):
    files = {
        "barcodes.tsv": "z\nb\na\n",
        "genes.tsv": "e1\tg1\ne2\tg2\n",
        "matrix.mtx": "%%MatrixMarket matrix coordinate integer general\n%\n2 3 3\n1 1 1\n1 2 4\n2 3 2\n",
        "cell_identities.csv": "cell_barcode,guide_identity\nb,g1_NegCtrl0__g1_NegCtrl0\na,NegCtrl1_NegCtrl0__NegCtrl1_NegCtrl0\n",
    }
    for name, text in files.items():
        with gzip.open(tmp_path / f"GSE133344_raw_{name}.gz", "wt") as f:
            f.write(text)
    counts, ctrl = geo_counts(tmp_path, {"g1": "e1", "g2": "e2"}, ["a", "b"])
    assert ctrl == {"a"}
    np.testing.assert_array_equal(counts["g1"], [0, 4])
    np.testing.assert_array_equal(counts["g2"], [2, 0])
    with pytest.raises(ValueError, match="gene ID"):
        geo_counts(tmp_path, {"g1": "e2"}, ["a"])
    with pytest.raises(ValueError, match="barcode"):
        geo_counts(tmp_path, {"g1": "e1"}, ["missing"])


def test_guides_and_control_variance():
    matrix = csr_matrix([[1, 1], [0, 1], [1, 2], [0, 0]])
    labels = np.array(["ctrl", "ctrl", "ctrl", "A+B"])
    assert target_coverage(matrix, labels, [2], ["A", "B"]) == (2, {"B"})
    assert expected_group("ctrl+A", set()) == "S"
    assert expected_group("B+A", {"A"}) == "D1"


def test_independent_energy_and_aggregation():
    rng = np.random.default_rng(8253)
    a, b = rng.normal(size=(80, 10)), rng.normal(size=(43, 10))
    result = independent_metrics(a.mean(0), b.mean(0), np.eye(10))
    assert result[1] == pytest.approx(pairwise(a, b), abs=1e-10)
    values = {(17, 0, "S"): [(0, 12), (0.5, 8), (0.6, 1)], (17, 1, "S"): [(0.9, 2)]}
    assert summary(values) == pytest.approx({"r2_S": 0.7, "e_S": 5.0})
