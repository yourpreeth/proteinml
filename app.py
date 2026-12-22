# streamlit run app.py
import pandas as pd
import streamlit as st

from protein_fp.auth_ui import login_gate
from protein_fp.config import get_paths
from protein_fp.report_pdf import build_pdf_report
from protein_fp.predict import (EXAMPLE_SEQUENCE, ModelLoadError, Predictor, parse_fasta,
                                safe_filename)

st.set_page_config(page_title="Protein Function Prediction", layout="wide")
login_gate()          # nothing below is shown until the user has signed in
st.title("Protein Function Prediction")
st.write("Predicts the enzyme class (EC 1-6) of a protein from its amino-acid sequence. "
         "This is only a prediction from a machine-learning model, not lab confirmation.")


def find_paths():
    # prefer the real model; fall back to the synthetic demo model (clearly flagged below)
    for source in ("uniprot", "synthetic"):
        p = get_paths(source)
        if p.model.exists():
            return p
    return None


@st.cache_resource
def load_predictor(path, mtime):
    # mtime is part of the cache key, so re-training is picked up without restarting the app
    return Predictor(path)


paths = find_paths()
if paths is None:
    st.error("No trained model found. Run `python run_pipeline.py` first.")
    st.stop()
try:
    with st.spinner("Loading model ..."):
        predictor = load_predictor(str(paths.model), paths.model.stat().st_mtime)
except ModelLoadError as e:
    st.error(str(e))
    st.stop()

info = predictor.info
for w in predictor.load_warnings:
    (st.error if "FAKE" in w else st.warning)(w)
if info["split"] == "kmer-heuristic":
    st.warning("The train/test split used a quick approximate method (only meant for tests), so "
               "the reported accuracy is probably optimistic. Re-train with the default settings.")


def show_single(r):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted class", r["predicted_class"])
    c2.metric("Confidence score", "%.1f%%" % (r["confidence"] * 100))
    c3.metric("Reliability", r["reliability"])
    c4.metric("Length", "%d aa" % r["length"])
    h = r["homology"]
    if h:
        link = "https://www.uniprot.org/uniprotkb/%s" % h["accession"]
        st.success("Closest known protein: [%s](%s) - %s, %.0f%% identical over %.0f%% of the sequence."
                   % (h["accession"], link, h["class"], h["identity"] * 100, h["coverage"] * 100))
    else:
        st.info("No close relative (30%% identity or more) among the %d reference proteins. The score "
                "comes from the machine-learning model alone, so it is less certain." % info["n_reference"])
    for w in r["warnings"]:
        st.warning(w)
    st.subheader("Class scores")
    st.bar_chart(pd.Series(r["scores"], name="score"))
    a, b = st.columns(2)
    with a:
        st.subheader("Sequence properties")
        st.dataframe(pd.Series(r["properties"], name="value").to_frame(), width="stretch")
    with b:
        st.subheader("Compared with training data")
        st.dataframe(r["explanation"].round(3), width="stretch", hide_index=True)
        st.caption("Shows how this sequence compares with the training averages on the most "
                   "important single features (dipeptide features are not listed one by one). "
                   "It describes, it doesn't prove.")
    st.download_button("Download PDF report", build_pdf_report(r, info), on_click="ignore",
                       file_name="%s_report.pdf" % safe_filename(r["id"]), mime="application/pdf",
                       type="primary")


def show_many(results):
    rows = []
    for r in results:
        if "error" in r:
            rows.append({"id": r["id"], "status": "error", "length": None, "predicted_class": "",
                         "score": None, "reliability": "", "notes": r["error"]})
        else:
            rows.append({"id": r["id"], "status": "ok", "length": r["length"],
                         "predicted_class": r["predicted_class"], "score": round(r["confidence"], 3),
                         "reliability": r["reliability"],
                         "notes": "; ".join(r["warnings"])})
    table = pd.DataFrame(rows)
    n_err = int((table["status"] == "error").sum())
    st.write("%d sequences: %d predicted, %d with errors." % (len(table), len(table) - n_err, n_err))
    st.dataframe(table, width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    c1.download_button("Download PDF report (all sequences)", build_pdf_report(results, info),
                       on_click="ignore", file_name="predictions_report.pdf",
                       mime="application/pdf", type="primary")
    c2.download_button("Download results (CSV)", table.to_csv(index=False), on_click="ignore",
                       file_name="predictions.csv", mime="text/csv")


tab_pred, tab_perf = st.tabs(["Predict", "Model performance"])

with tab_pred:
    left, right = st.columns([3, 1])
    with right:
        upload = st.file_uploader("Or upload a FASTA file", type=["fasta", "fa", "faa", "txt"])
        if st.button("Use example sequence"):
            st.session_state["seq_text"] = EXAMPLE_SEQUENCE
    with left:
        typed = st.text_area("Protein sequence (plain text or FASTA)", key="seq_text", height=180)
    if upload is not None:
        text = upload.getvalue().decode("utf-8-sig", errors="replace")
        st.caption("Using the uploaded file; the text box is ignored.")
    else:
        text = typed

    if st.button("Predict", type="primary"):
        st.session_state.pop("error", None)
        st.session_state.pop("results", None)
        try:
            records = parse_fasta(text or "")
            if not records:
                st.session_state["error"] = "Enter or upload a sequence first."
            else:
                with st.spinner("Predicting %d sequence(s) ..." % len(records)):
                    st.session_state["results"] = predictor.predict_many(records)
        except ValueError as e:
            st.session_state["error"] = str(e)

    # results live in session_state so they survive reruns (e.g. clicking a download button)
    if "error" in st.session_state:
        st.warning(st.session_state["error"])
    results = st.session_state.get("results")
    if results:
        ok = [r for r in results if "error" not in r]
        if len(results) == 1 and ok:
            show_single(ok[0])
        elif len(results) == 1:
            st.error("%s: %s" % (results[0]["id"], results[0]["error"]))
        else:
            show_many(results)
    st.caption("The model only knows the six enzyme classes. A protein that is not an enzyme "
               "will still be assigned to one of them.")

with tab_perf:
    m = info["metrics"]
    st.write("Model: **%s** | data: **%s** | split: %s | train %d / test %d | trained %s"
             % (info["model"], info["data_source"], info["split"], info["n_train"],
                info["n_test"], info["trained_at"]))
    c = st.columns(4)
    c[0].metric("Accuracy", "%.1f%%" % (m["accuracy"] * 100))
    c[1].metric("Macro precision", "%.3f" % m["precision_macro"])
    c[2].metric("Macro recall", "%.3f" % m["recall_macro"])
    c[3].metric("Macro F1", "%.3f" % m["f1_macro"])
    st.caption("Strict test: held-out sequences with no close relative (30% identity / 80% coverage) in "
               "the training data, scored by the ML model alone. This is the hardest, most honest number.")
    mt, mr = info.get("metrics_typical"), info.get("metrics_typical_model_only")
    mw = info.get("metrics_with_relative")
    if mt and mw:
        d = st.columns(3)
        d[0].metric("Strict test, model + closest relative", "%.1f%%" % (mw["accuracy"] * 100))
        d[1].metric("Typical query, model only", "%.1f%%" % (mr["accuracy"] * 100))
        d[2].metric("Typical query, model + closest relative", "%.1f%%" % (mt["accuracy"] * 100))
        st.caption("'Typical query' = a protein that has relatives in the reference set (what most real "
                   "queries look like). Accuracy there is higher because homology is very informative.")
    for f, cap in [("model_comparison.png", "Model comparison"),
                   ("confusion_matrix.png", "Confusion matrix"),
                   ("feature_importance.png", "Feature importance"),
                   ("class_distribution.png", "Class distribution")]:
        if (paths.reports / f).exists():
            st.image(str(paths.reports / f), caption=cap)
    for f, cap in [("confidence_report.csv", "How much to trust the confidence score"),
                   ("metrics.csv", "All models"), ("leakage_comparison.csv", "Leakage check"),
                   ("confused_pairs.csv", "Most confused classes")]:
        if (paths.reports / f).exists():
            st.subheader(cap)
            st.dataframe(pd.read_csv(paths.reports / f), width="stretch", hide_index=True)
            if f == "leakage_comparison.csv":
                st.caption("The last column is measured directly with sequence alignments against all "
                           "training sequences. The cluster-aware split should be close to 0.")
            if f == "confidence_report.csv":
                st.caption("Accuracy among the predictions whose confidence is at least the given value, "
                           "and the share of sequences that pass. 'ece' is the average gap between stated "
                           "confidence and real accuracy (lower = more trustworthy).")
