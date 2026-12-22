import numpy as np
import pandas as pd
import pytest

from protein_fp import preprocess, split, train
from protein_fp.config import FEATURE_VERSION, get_paths
from protein_fp.features import FEATURE_NAMES, extract_features
from protein_fp.predict import (EXAMPLE_SEQUENCE, ModelLoadError, Predictor, parse_fasta,
                                safe_filename, sequence_entropy_bits, validate_sequence)
from protein_fp.synthetic import make_synthetic_raw

SEQ = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEK"


# ---------- features / validation / parsing ----------

def test_feature_vector_shape_and_normalisation():
    x = extract_features(SEQ)
    assert x.shape == (len(FEATURE_NAMES),)
    assert x[0] == len(SEQ)
    assert x[1:21].sum() == pytest.approx(1.0)
    assert x[21:421].sum() == pytest.approx(1.0)


def test_validation():
    assert validate_sequence(" mktay\n" + SEQ + "*")[0].startswith("MKTAY")
    for bad in ["", "MKT", SEQ + "X", SEQ + "123", "A" * 10001]:
        with pytest.raises(ValueError):
            validate_sequence(bad)


def test_fasta_parser():
    assert parse_fasta(">a desc\nMKT\nAYI\n>b\nGGG") == [("a", "MKTAYI"), ("b", "GGG")]
    assert parse_fasta("MKT") == [("query_1", "MKT")]
    assert parse_fasta("  \n ") == []


def test_fasta_parser_duplicate_ids_and_crlf():
    recs = parse_fasta(">x\r\nAAA\r\n>x\r\nCCC\r\n>x\r\nGGG")
    assert [r[0] for r in recs] == ["x", "x_2", "x_3"]
    assert recs[0][1] == "AAA"


def test_fasta_text_before_header_is_rejected():
    with pytest.raises(ValueError, match="before the first header"):
        parse_fasta("hello\n>x\nMKT")


def test_safe_filename():
    assert safe_filename("sp|P12345|NAME_HUMAN") == "sp_P12345_NAME_HUMAN"
    assert safe_filename("../../etc/passwd") == "etc_passwd"
    assert safe_filename("???") == "report"


def test_entropy_separates_real_from_junk():
    assert sequence_entropy_bits("A" * 100) == 0.0
    assert sequence_entropy_bits(EXAMPLE_SEQUENCE) > 3.8


# ---------- preprocessing / splitting ----------

def test_preprocess_filters_multi_class_and_nonstandard():
    raw = pd.DataFrame({"Entry": ["a", "b", "c", "d"],
                        "Sequence": [SEQ, SEQ[::-1], SEQ + "X", SEQ + "W"],
                        "EC number": ["1.1.1.1", "1.1.1.1; 2.7.1.1", "3.1.1.1", "7.1.1.1"],
                        "Length": [0] * 4})
    df, _ = preprocess.preprocess(raw)
    assert list(df["accession"]) == ["a"]


def test_preprocess_drops_sequences_with_conflicting_labels():
    raw = pd.DataFrame({"Entry": ["a", "b"], "Sequence": [SEQ, SEQ],
                        "EC number": ["1.1.1.1", "2.1.1.1"], "Length": [0, 0]})
    df, _ = preprocess.preprocess(raw)
    assert df.empty


def test_cluster_aware_split_has_no_leakage():
    df, _ = preprocess.preprocess(make_synthetic_raw(families_per_class=15))
    y = df["label"].to_numpy()
    groups = split.cluster_kmer(df["sequence"].tolist())
    s = split.make_splits(y, groups)
    assert split.leakage_fraction(groups, *s["cluster"]) == 0.0
    assert split.leakage_fraction(groups, *s["random"]) > 0.3  # random split leaks


# ---------- end to end, in a temp folder ----------

@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("proj")
    paths = get_paths("synthetic", root)
    paths.ensure()
    make_synthetic_raw(families_per_class=10).to_csv(paths.raw_tsv, sep="\t", index=False)
    preprocess.run(paths)
    train.run(paths, cluster_method="align")      # the default, pure-Python path (no MMseqs2)
    return paths


def test_pipeline_writes_expected_outputs(trained):
    for f in ("metrics.csv", "confusion_matrix.png", "summary.json", "leakage_comparison.csv"):
        assert (trained.reports / f).exists(), f
    assert trained.model.exists()


def test_predictor_end_to_end_and_provenance(trained):
    p = Predictor(trained.model)
    assert p.info["data_source"] == "synthetic"
    assert any("FAKE" in w for w in p.load_warnings)      # fake model is always flagged
    r = p.predict(EXAMPLE_SEQUENCE, "demo")
    assert r["predicted_class"] in p.classes
    assert sum(r["scores"].values()) == pytest.approx(1.0)


def test_junk_sequence_gets_a_warning(trained):
    r = Predictor(trained.model).predict("A" * 120)
    assert any("low-complexity" in w for w in r["warnings"])


def test_predict_many_reports_errors_per_record_and_caps_size(trained):
    p = Predictor(trained.model)
    out = p.predict_many([("ok", EXAMPLE_SEQUENCE), ("bad", "MKT")])
    assert "error" not in out[0] and "error" in out[1]
    with pytest.raises(ValueError, match="Too many"):
        p.predict_many([("s%d" % i, SEQ) for i in range(501)])


def test_feature_cache_is_invalidated_when_sequences_change(tmp_path):
    df = pd.DataFrame({"accession": ["a", "b"], "sequence": [SEQ, SEQ[::-1]]})
    f = tmp_path / "f.npz"
    X1 = train.load_features(df, f)
    df2 = df.copy()
    df2.loc[1, "sequence"] = SEQ[:-5]            # same accessions, different sequence
    X2 = train.load_features(df2, f)
    assert not np.array_equal(X1[1], X2[1])


def test_corrupt_or_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(ModelLoadError, match="run_pipeline"):
        Predictor(tmp_path / "nope.joblib")
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelLoadError):
        Predictor(bad)


def test_synthetic_run_never_touches_real_files(tmp_path):
    import run_pipeline
    real = get_paths("uniprot", tmp_path)
    real.ensure()
    real.raw_tsv.write_text("REAL DATA")
    real.model.write_bytes(b"REAL MODEL")
    run_pipeline.main(["--synthetic", "--synthetic-families", "6", "--cluster-method", "kmer"], root=tmp_path)
    assert real.raw_tsv.read_text() == "REAL DATA"
    assert real.model.read_bytes() == b"REAL MODEL"
    assert get_paths("synthetic", tmp_path).model.exists()


def test_feature_version_is_int():
    assert isinstance(FEATURE_VERSION, int)


# ---------- PDF report ----------

def _pdf_text(data):
    import io
    from pypdf import PdfReader
    return "\n".join(p.extract_text() for p in PdfReader(io.BytesIO(data)).pages)


def test_pdf_report_single(trained):
    from protein_fp.report_pdf import build_pdf_report
    p = Predictor(trained.model)
    r = p.predict(EXAMPLE_SEQUENCE, "demo<b>&id")      # markup characters in the ID must not break it
    data = build_pdf_report(r, p.info)
    assert data.startswith(b"%PDF")
    text = _pdf_text(data)
    assert r["predicted_class"] in text and "demo<b>&id" in text
    assert "fake synthetic data" in text                                # synthetic model is flagged in the PDF


def test_pdf_report_batch_with_errors_and_long_sequence(trained):
    from protein_fp.report_pdf import build_pdf_report
    p = Predictor(trained.model)
    long_seq = (EXAMPLE_SEQUENCE * 20)[:3000]
    results = p.predict_many([("a", EXAMPLE_SEQUENCE), ("bad", "MKT"), ("long", long_seq)])
    text = _pdf_text(build_pdf_report(results, p.info))
    assert "Batch Report" in text and "ERROR" in text and "long" in text


# ---------- alignment clustering / homology / confidence / auth ----------

def _rnd(rng, n):
    return "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY"), size=n))


def _mutate(rng, s, p):
    return "".join(rng.choice(list("ACDEFGHIKLMNPQRSTVWY")) if rng.random() < p else c for c in s)


def test_alignment_clustering_groups_relatives_and_keeps_unrelated_apart():
    from protein_fp import homology
    rng = np.random.default_rng(0)
    base = [_rnd(rng, 250) for _ in range(30)]
    seqs = base + [_mutate(rng, b, 0.3) for b in base]            # ~75% identical relatives
    g = homology.cluster_align(seqs, progress=False)
    assert all(g[i] == g[30 + i] for i in range(30))              # relatives together
    assert len(set(g[:30])) == 30                                 # unrelated apart


def test_independent_leakage_check():
    from protein_fp import homology
    rng = np.random.default_rng(1)
    base = [_rnd(rng, 200) for _ in range(20)]
    rel = [_mutate(rng, b, 0.2) for b in base]
    other = [_rnd(rng, 200) for _ in range(20)]
    assert homology.independent_leakage(base, rel) > 0.9
    assert homology.independent_leakage(base, other) == 0.0


def test_confidence_blend_and_reliability():
    from protein_fp import confidence
    cls = ["A", "B", "C"]
    p = np.array([0.4, 0.35, 0.25])
    assert confidence.blend(p, cls, "B", 0.2, 0.9) == pytest.approx(p)          # too distant: ignored
    close = confidence.blend(p, cls, "B", 0.9, 0.95)
    assert close.argmax() == 1 and close.sum() == pytest.approx(1.0) and close[1] > 0.8
    assert confidence.blend(p, cls, "B", 0.9, 0.3) == pytest.approx(p)          # low coverage: ignored
    assert confidence.reliability(0.9, 0.5) == "High"
    assert confidence.reliability(0.4, 0.1) == "Low"
    assert confidence.reliability(0.9, 0.5, low_complexity=True) == "Low"
    assert confidence.reliability(0.6, 0.3) == "Medium"


def test_prediction_includes_closest_relative(trained):
    p = Predictor(trained.model)
    seq = p.art["index_seqs"][0]
    r = p.predict(seq, "self")
    assert r["homology"] and r["homology"]["identity"] > 0.99
    assert r["predicted_class"] == p.art["index_labels"][0]
    assert r["reliability"] in ("High", "Medium", "Low")
    assert (trained.reports / "confidence_report.csv").exists()


def test_auth_register_login_lockout(tmp_path):
    from protein_fp import auth
    db = tmp_path / "u.db"
    auth.register("alice", "Password1", "a@b.co", path=db)
    assert auth.authenticate("ALICE", "Password1", path=db) == "alice"
    with pytest.raises(auth.AuthError, match="taken"):
        auth.register("Alice", "Password1", path=db)
    for bad in ["short1A", "alllowercase1", "NoDigitsHere", ""]:
        with pytest.raises(auth.AuthError):
            auth.register("bob", bad, path=db)
    with pytest.raises(auth.AuthError):
        auth.register("a b", "Password1", path=db)
    for _ in range(5):
        with pytest.raises(auth.AuthError, match="Wrong"):
            auth.authenticate("alice", "nope", path=db)
    with pytest.raises(auth.AuthError, match="Too many"):          # locked even for the right password
        auth.authenticate("alice", "Password1", path=db)


def test_auth_stores_no_plain_password_and_admin_seed(tmp_path):
    import sqlite3
    from protein_fp import auth
    db = tmp_path / "u.db"
    auth.ensure_admin("root", "S3cretPassw0rd", path=db)
    auth.ensure_admin("root", "S3cretPassw0rd", path=db)           # idempotent
    assert auth.user_count(path=db) == 1
    assert auth.authenticate("root", "S3cretPassw0rd", path=db) == "root"
    raw = sqlite3.connect(db).execute("select * from users").fetchall()
    assert b"S3cretPassw0rd" not in repr(raw).encode()
