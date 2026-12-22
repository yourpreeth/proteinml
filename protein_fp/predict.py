# input checking + prediction + report text
import re
from datetime import datetime

import joblib
import numpy as np
import sklearn

from . import confidence, homology
from .config import (AMINO_ACIDS, CLOSE_CALL_MARGIN, FEATURE_VERSION, HARD_MAX_LEN,
                     HARD_MIN_LEN, HOMOLOGY_MIN_COV, HOMOLOGY_MIN_ID, LOW_COMPLEXITY_BITS,
                     LOW_CONFIDENCE, MAX_RECORDS, get_paths)
from .explain import local_explanation
from .features import FEATURE_NAMES, PHYSCHEM, extract_features

STANDARD = set(AMINO_ACIDS)

# random sequence just to test the app, not a real protein
EXAMPLE_SEQUENCE = ("MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVV"
                    "HSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIW"
                    "AGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRH"
                    "DVRAPDYDDWSTPSELGHAGLNGDILVWNPVLEDAFELSSMGIRVDADTLKHQLALTGDEDRLELEWHQA"
                    "LLRGEMPQTIGGGIGQSRLTMLLLQLPHIGQVQAGVWPAAVRESVAGLL")


def clean_sequence(raw):
    return re.sub(r"\s+", "", raw).upper().rstrip("*")


def validate_sequence(raw):
    seq = clean_sequence(raw)
    if not seq:
        raise ValueError("The sequence is empty.")
    bad = sorted(set(seq) - STANDARD)
    if bad:
        raise ValueError("Invalid characters: %s. Only the 20 standard amino-acid letters (%s) "
                         "are allowed. Remove numbers, gaps and codes like B, J, O, U, X, Z."
                         % (", ".join(bad), AMINO_ACIDS))
    if len(seq) < HARD_MIN_LEN:
        raise ValueError("Sequence is too short (%d aa). Minimum is %d." % (len(seq), HARD_MIN_LEN))
    if len(seq) > HARD_MAX_LEN:
        raise ValueError("Sequence is too long (%d aa). Maximum is %d." % (len(seq), HARD_MAX_LEN))
    return seq, []


def parse_fasta(text):
    """Plain sequence -> one record. FASTA text -> one record per '>' header.
    Duplicate IDs get a _2, _3 ... suffix so results can't be mixed up."""
    text = text.strip()
    if not text:
        return []
    if not text.startswith(">"):
        if any(line.lstrip().startswith(">") for line in text.splitlines()):
            raise ValueError("FASTA input must start with a '>' header line, "
                             "but there is text before the first header.")
        return [("query_1", text)]
    records, header, buf = [], None, []
    seen = {}

    def flush():
        if header is None:
            return
        n = seen.get(header, 0) + 1
        seen[header] = n
        records.append((header if n == 1 else "%s_%d" % (header, n), "".join(buf)))

    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            flush()
            name = line[1:].split()
            header = name[0] if name else "seq_%d" % (len(records) + 1)
            buf = []
        else:
            buf.append(line)
    flush()
    return records


def sequence_entropy_bits(seq):
    # Shannon entropy of amino-acid composition: ~4.1-4.2 bits for real proteins,
    # ~0 for "AAAAAA...". Very low values mean the input is not protein-like.
    counts = np.array([seq.count(a) for a in AMINO_ACIDS], dtype=float)
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def safe_filename(name, default="report"):
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", str(name)).strip("._")[:60]
    return cleaned or default


class ModelLoadError(RuntimeError):
    pass


class Predictor:
    def __init__(self, path=None):
        path = path or get_paths().model
        try:
            self.art = joblib.load(path)
        except FileNotFoundError:
            raise ModelLoadError("No trained model at %s. Run `python run_pipeline.py` first." % path)
        except Exception as e:   # corrupt file, sklearn too old/new for the pickle, ...
            raise ModelLoadError("Could not load the model (%s). Re-train it with "
                                 "`python run_pipeline.py --skip-download`." % e)
        if self.art.get("feature_version") != FEATURE_VERSION:
            raise ModelLoadError("This model was trained with a different feature definition. "
                                 "Re-train it with `python run_pipeline.py --skip-download`.")
        self.pipe = self.art["pipeline"]
        self.classes = list(self.pipe.classes_)
        self.load_warnings = []
        # closest-relative lookup (built once at load, ~seconds)
        self.index, self.index_labels, self.index_acc = None, [], []
        if self.art.get("index_seqs"):
            self.index = homology.SeqIndex()
            for q in self.art["index_seqs"]:
                self.index.add(q)
            self.index_labels = self.art["index_labels"]
            self.index_acc = self.art.get("index_acc", [""] * len(self.index_labels))
        trained_with = self.art.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            self.load_warnings.append(
                "Model was trained with scikit-learn %s but %s is installed; results may differ."
                % (trained_with, sklearn.__version__))
        if self.art.get("data_source") == "synthetic":
            self.load_warnings.append("This model was trained on FAKE synthetic data. "
                                      "Its predictions are meaningless.")

    @property
    def info(self):
        a = self.art
        return {"model": a["model_name"], "split": a["split_method"], "n_train": a["n_train"],
                "n_test": a["n_test"], "metrics": a["metrics"],
                "data_source": a.get("data_source", "uniprot"),
                "metrics_with_relative": a.get("metrics_with_relative"),
                "metrics_typical": a.get("metrics_typical"),
                "metrics_typical_model_only": a.get("metrics_typical_model_only"),
                "n_reference": len(self.index_labels),
                "trained_at": a.get("trained_at", "unknown")}

    def predict(self, raw, record_id="query"):
        seq, warnings = validate_sequence(raw)
        lo, hi = self.art["length_range"]
        if not lo <= len(seq) <= hi:
            warnings.append("Length %d is outside the training range (%d-%d aa), so the "
                            "prediction may be less reliable." % (len(seq), lo, hi))
        bits = sequence_entropy_bits(seq)
        if bits < LOW_COMPLEXITY_BITS:
            warnings.append("Very low-complexity sequence (composition entropy %.2f bits, real "
                            "proteins are ~4). This does not look like a natural protein, so the "
                            "prediction is not meaningful." % bits)
        x = extract_features(seq)
        model_proba = confidence.apply_temperature(
            self.pipe.predict_proba(x.reshape(1, -1))[0], self.art.get("temperature", 1.0))

        # evidence from the closest training protein (alignment-verified)
        hit_info, hit_label = None, None
        if self.index is not None:
            h = self.index.best_hit(seq, min_cov=HOMOLOGY_MIN_COV)
            if h is not None and h[1] >= HOMOLOGY_MIN_ID:
                hit_label = self.index_labels[h[0]]
                hit_info = {"accession": self.index_acc[h[0]], "class": hit_label,
                            "identity": float(h[1]), "coverage": float(h[2])}
        proba = confidence.blend(model_proba, self.classes, hit_label,
                                 hit_info["identity"] if hit_info else None,
                                 hit_info["coverage"] if hit_info else 0.0)
        order = np.argsort(proba)[::-1]
        pred = self.classes[order[0]]
        conf = float(proba[order[0]])
        model_pred = self.classes[int(np.argmax(model_proba))]
        if hit_info:
            if hit_info["class"] != model_pred:
                warnings.append("The ML model alone favours %s, but the closest known protein (%s, "
                                "%.0f%% identical) is %s." % (model_pred, hit_info["accession"],
                                                              hit_info["identity"] * 100, hit_info["class"]))
        else:
            warnings.append("No close relative (>=%d%% identity) found among the reference proteins, "
                            "so this score comes from the ML model alone." % (HOMOLOGY_MIN_ID * 100))
        if conf < LOW_CONFIDENCE:
            warnings.append("Low confidence (%.0f%%). Treat this prediction as weak." % (conf * 100))
        margin = float(proba[order[0]] - proba[order[1]])
        if margin < CLOSE_CALL_MARGIN:
            warnings.append("Close call between %s (%.0f%%) and %s (%.0f%%)."
                            % (pred, conf * 100, self.classes[order[1]], proba[order[1]] * 100))
        tier = confidence.reliability(conf, margin, low_complexity=bits < LOW_COMPLEXITY_BITS)
        idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
        props = {"length": len(seq)}
        for n in PHYSCHEM:
            props[n] = float(x[idx[n]])
        return {
            "id": record_id, "sequence": seq, "length": len(seq), "predicted_class": pred,
            "confidence": conf, "reliability": tier, "homology": hit_info,
            "model_only_confidence": float(model_proba.max()), "scores": {self.classes[i]: float(proba[i]) for i in order},
            "properties": props, "warnings": warnings,
            "explanation": local_explanation(x, pred, self.art["train_stats"], self.art["importance"]),
        }

    def predict_many(self, records):
        if len(records) > MAX_RECORDS:
            raise ValueError("Too many sequences (%d). The limit is %d per run." % (len(records), MAX_RECORDS))
        out = []
        for rid, raw in records:
            try:
                out.append(self.predict(raw, rid))
            except ValueError as e:
                out.append({"id": rid, "error": str(e)})
        return out


def _hit_line(result):
    h = result.get("homology")
    if not h:
        return "Closest known protein: none found at >=30% identity"
    return "Closest known protein: %s (%s, %.0f%% identity over %.0f%% of the sequence)" % (
        h["accession"], h["class"], h["identity"] * 100, h["coverage"] * 100)


def build_report(result, info):
    m = info["metrics"]
    try:
        expl = result["explanation"].round(3).to_markdown(index=False)
    except ImportError:
        expl = result["explanation"].round(3).to_string(index=False)

    lines = ["# Protein Function Prediction Report",
             "Generated: " + datetime.now().strftime("%Y-%m-%d %H:%M"), "",
             "Sequence ID: %s  " % result["id"],
             "Length: %d aa" % result["length"], "",
             "## Predicted class: " + result["predicted_class"],
             "Model score for this class: %.1f%% (reliability: %s)" % (result["confidence"] * 100, result.get("reliability", "-")),
             _hit_line(result), "",
             "### Class scores", "| Class | Score |", "|---|---|"]
    for c, p in result["scores"].items():
        lines.append("| %s | %.1f%% |" % (c, p * 100))
    lines += ["", "### Sequence properties", "| Property | Value |", "|---|---|"]
    for k, v in result["properties"].items():
        lines.append("| %s | %s |" % (k, ("%.3f" % v) if isinstance(v, float) else v))
    lines += ["", "### This sequence vs. training averages",
              "(most important single features; dipeptide features are not listed individually)", expl, ""]
    if result["warnings"]:
        lines += ["### Warnings"] + ["- " + w for w in result["warnings"]] + [""]
    lines += ["### Model used",
              "%s, trained on %d sequences and tested on %d held-out sequences "
              "(cluster-aware split, %s)." % (info["model"], info["n_train"], info["n_test"], info["split"]),
              "Strict test accuracy %.1f%%, macro F1 %.3f." % (m["accuracy"] * 100, m["f1_macro"]), "",
              "Note: this is a computational prediction, not experimental confirmation. "
              "The model only knows the six enzyme classes, so a non-enzyme protein is still "
              "forced into one of them. Scores are model outputs; see the model-performance report for how well they match real accuracy."]
    if info.get("data_source") == "synthetic":
        lines.insert(1, "**WARNING: model trained on fake synthetic data - ignore this report.**")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="python -m protein_fp.predict")
    ap.add_argument("sequence", nargs="?", help="sequence or FASTA text")
    ap.add_argument("--fasta", help="path to a FASTA file")
    ap.add_argument("--pdf", help="also write a PDF report to this path")
    ap.add_argument("--source", default="uniprot", choices=["uniprot", "synthetic"],
                    help="which trained model to use (default: uniprot)")
    a = ap.parse_args()
    text = (open(a.fasta, encoding="utf-8-sig").read() if a.fasta
            else (a.sequence or EXAMPLE_SEQUENCE))
    try:
        p = Predictor(get_paths(a.source).model)
        results = p.predict_many(parse_fasta(text))
    except (ModelLoadError, ValueError) as e:
        raise SystemExit("error: %s" % e)
    if a.pdf:
        from .report_pdf import build_pdf_report
        with open(a.pdf, "wb") as fh:
            fh.write(build_pdf_report(results, p.info))
        print("PDF report written to", a.pdf)
    for r in results:
        if "error" in r:
            print("%s: ERROR %s" % (r["id"], r["error"]))
        else:
            print(build_report(r, p.info))
            print("\n" + "=" * 60 + "\n")
