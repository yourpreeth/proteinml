# trains and compares the models, saves the best one
import hashlib
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import sklearn

from . import confidence, explain, homology, split
from .config import (FEATURE_VERSION, HOMOLOGY_MIN_COV, HOMOLOGY_MIN_ID, MAX_LEN, MIN_LEN,
                     RANDOM_STATE)
from .features import FEATURE_NAMES, build_feature_matrix

LR, RF, SVM = "Logistic Regression", "Random Forest", "SVM (RBF)"
GB, ENS = "Gradient Boosting", "Ensemble (LR+SVM+GB)"

# only used when --tune is passed
GRIDS = {
    LR: {"clf__C": [0.01, 0.1, 1.0]},
    RF: {"clf__max_features": ["sqrt", 0.2], "clf__min_samples_leaf": [1, 3]},
    SVM: {"clf__C": [1, 10]},
    GB: {"clf__learning_rate": [0.05, 0.1]},
    ENS: {},
}


def make_model(name, probability=True, params=None):
    """Build a fresh pipeline. `params` are GridSearch-style names ("clf__C").
    SVC(probability=True) is deprecated in scikit-learn, so for probabilities the SVM is wrapped
    in CalibratedClassifierCV; its parameters then live one level deeper (clf__estimator__C)."""
    params = dict(params or {})
    if name == LR:
        pipe = Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=3000, class_weight="balanced"))])
    elif name == RF:
        pipe = Pipeline([("clf", RandomForestClassifier(
            n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=RANDOM_STATE))])
    elif name == SVM:
        base = SVC(kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)
        if probability:
            clf = CalibratedClassifierCV(base, method="sigmoid", cv=3, ensemble=False)
            params = {k.replace("clf__", "clf__estimator__", 1): v for k, v in params.items()}
        else:
            clf = base
        pipe = Pipeline([("scale", StandardScaler()), ("clf", clf)])
    elif name == GB:
        pipe = Pipeline([("clf", HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, l2_regularization=1.0, class_weight="balanced",
            random_state=RANDOM_STATE))])
    elif name == ENS:
        # soft vote of three different model families; averaging their probabilities is more
        # accurate and better calibrated than any single one. (compact: no Random Forest here,
        # so the saved model stays well under GitHub's 100 MB file limit)
        return VotingClassifier([(LR, make_model(LR)), (SVM, make_model(SVM, True)),
                                 (GB, make_model(GB))], voting="soft", n_jobs=1)
    else:
        raise ValueError(name)
    return pipe.set_params(**params)


def evaluate(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }


def plot_confusion(y_true, y_pred, classes, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, "%d\n(%.0f%%)" % (cm[i, j], norm[i, j] * 100), ha="center",
                    va="center", fontsize=8, color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_comparison(results, path):
    cols = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    ax = results.set_index("model")[cols].plot.bar(figsize=(8, 4.5), rot=0)
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison (test set)")
    ax.figure.tight_layout()
    ax.figure.savefig(path, dpi=150)
    plt.close(ax.figure)


def dataset_key(df):
    # cache key: feature version + every accession AND sequence, so any change invalidates it
    h = hashlib.sha1(("v%d\n" % FEATURE_VERSION).encode())
    for acc, seq in zip(df["accession"], df["sequence"]):
        h.update(("%s:%s\n" % (acc, seq)).encode())
    return h.hexdigest()


def load_features(df, features_path, refresh=False):
    key = dataset_key(df)
    if features_path.exists() and not refresh:
        try:
            cached = np.load(features_path, allow_pickle=False)
            if str(cached["key"]) == key and len(cached["X"]) == len(df):
                print("using saved features")
                return cached["X"]
        except (KeyError, ValueError, OSError):
            pass   # old or damaged cache -> just rebuild
    print("extracting features ...")
    X = build_feature_matrix(df["sequence"].tolist())
    np.savez_compressed(features_path, X=X, key=np.array(key))
    return X


def homology_hits(train_seqs, test_seqs):
    """Best verified relative of each test sequence among the training sequences."""
    idx = homology.SeqIndex()
    for q in train_seqs:
        idx.add(q)
    return [idx.best_hit(q, min_cov=HOMOLOGY_MIN_COV) for q in test_seqs]


def related_fraction(hits):
    return float(np.mean([h is not None and h[1] >= HOMOLOGY_MIN_ID for h in hits]))


def apply_homology(proba, classes, train_labels, hits):
    out = np.empty_like(proba)
    for i, h in enumerate(hits):
        lab, ident, cov = (None, 0.0, 0.0) if h is None else (train_labels[h[0]], h[1], h[2])
        out[i] = confidence.blend(proba[i], classes, lab, ident, cov)
    return out


def score_report(y_true, proba, classes, title):
    """Accuracy / calibration, and accuracy when only trusting high-confidence predictions."""
    classes = np.asarray(classes)
    pred = classes[proba.argmax(axis=1)]
    conf = proba.max(axis=1)
    correct = pred == np.asarray(y_true)
    rows = confidence.coverage_table(conf, correct)
    for r in rows:
        r["setting"] = title
        r["ece"] = confidence.calibration_error(conf, correct)
        r["mean_confidence"] = float(conf.mean())
    return rows


def run(paths, tune=False, cluster_method="auto", threshold=0.05, refresh_features=False):
    paths.ensure()
    REPORTS = paths.reports
    df = pd.read_csv(paths.dataset_csv)
    y = df["label"].to_numpy()
    X = load_features(df, paths.features_npz, refresh_features)
    classes = sorted(set(y))

    groups, cluster_tool = split.cluster_sequences(df["sequence"], cluster_method, threshold)
    splits = split.make_splits(y, groups)
    tr, te = splits["cluster"]
    Xtr, Xte, ytr, yte, gtr = X[tr], X[te], y[tr], y[te], groups[tr]
    seqs_all = df["sequence"].tolist()
    print("\ntrain %d / test %d, %d clusters (%s)" % (len(tr), len(te), len(set(groups)), cluster_tool))
    tr_r, te_r = splits["random"]
    # homology evidence + leakage, both measured directly with alignments against ALL training
    # sequences (not through the clustering that built the split), so it is a real check
    print("aligning test sequences to their training sets (leakage check, ~1-3 min) ...")
    hits_cl = homology_hits([seqs_all[i] for i in tr], [seqs_all[i] for i in te])
    hits_rn = homology_hits([seqs_all[i] for i in tr_r], [seqs_all[i] for i in te_r])
    leak = {"cluster": related_fraction(hits_cl), "random": related_fraction(hits_rn)}
    print("test seqs with a relative (>=%d%% id, >=%d%% cov) in train: random split %.1f%%, cluster split %.1f%%"
          % (HOMOLOGY_MIN_ID * 100, HOMOLOGY_MIN_COV * 100, leak["random"] * 100, leak["cluster"] * 100))

    # models are picked using cross-validation on the training part only
    cv = list(StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
              .split(Xtr, ytr, gtr))
    results = []
    fitted = {}
    best_params = {}
    for name in (LR, RF, SVM, GB, ENS):
        t0 = time.time()
        grid = GRIDS[name] if tune else {}
        search = GridSearchCV(make_model(name, probability=(name == ENS)), grid or {}, scoring="f1_macro",
                              cv=cv, n_jobs=1 if name in (RF, GB, ENS) else -1, refit=False)
        search.fit(Xtr, ytr)
        params = search.best_params_
        model = make_model(name, True, params).fit(Xtr, ytr)
        m = evaluate(yte, model.predict(Xte))
        results.append({"model": name, "cv_f1_macro": search.best_score_, **m,
                        "seconds": round(time.time() - t0, 1), "params": json.dumps(params)})
        fitted[name] = model
        best_params[name] = params
        print("  %-20s cv f1 %.3f | test acc %.3f | test macro f1 %.3f"
              % (name, search.best_score_, m["accuracy"], m["f1_macro"]))

    res = pd.DataFrame(results)
    res.to_csv(REPORTS / "metrics.csv", index=False)
    plot_comparison(res, REPORTS / "model_comparison.png")

    best = res.sort_values("cv_f1_macro", ascending=False).iloc[0]["model"]
    pipe = fitted[best]
    print("\nbest model (by cv score):", best)

    # calibration: fit one "temperature" on out-of-fold predictions of the TRAINING data only,
    # so the confidence score matches real accuracy (raw soft-vote scores are usually too timid)
    oof = cross_val_predict(make_model(best, True, best_params[best]), Xtr, ytr, cv=cv,
                            method="predict_proba", n_jobs=1)
    classes_arr = np.asarray(pipe.classes_)
    T = confidence.fit_temperature(oof, np.searchsorted(classes_arr, ytr))
    print("calibration temperature: %.2f (below 1 = raw scores were under-confident)" % T)

    pred = pipe.predict(Xte)
    proba = confidence.apply_temperature(pipe.predict_proba(Xte), T)
    report_txt = classification_report(yte, pred, labels=classes, zero_division=0)
    (REPORTS / "classification_report.txt").write_text(best + "\n\n" + report_txt)
    pd.DataFrame(classification_report(yte, pred, labels=classes, output_dict=True,
                                       zero_division=0)).T.to_csv(REPORTS / "per_class_metrics.csv")
    print(report_txt)
    plot_confusion(yte, pred, classes, best + " - confusion matrix", REPORTS / "confusion_matrix.png")

    # look at the mistakes
    te_df = df.iloc[te].reset_index(drop=True)
    te_df["predicted"] = pred
    te_df["confidence"] = proba.max(axis=1)
    errors = te_df[te_df["label"] != te_df["predicted"]].drop(columns=["sequence"])
    errors.sort_values("confidence", ascending=False).to_csv(REPORTS / "errors.csv", index=False)
    pairs = errors.groupby(["label", "predicted"]).size().sort_values(ascending=False)
    pairs = pairs.rename("count").reset_index()
    pairs.to_csv(REPORTS / "confused_pairs.csv", index=False)
    print("most confused (true -> predicted):")
    print(pairs.head(5).to_string(index=False))

    # same model on a normal random split, to show the effect of leakage
    rnd = make_model(best, True, best_params[best]).fit(X[tr_r], y[tr_r])
    rnd_proba = confidence.apply_temperature(rnd.predict_proba(X[te_r]), T)
    rnd_m = evaluate(y[te_r], rnd.predict(X[te_r]))
    cl_m = evaluate(yte, pred)
    comp = pd.DataFrame({"random_split": rnd_m, "cluster_aware_split": cl_m}).T
    comp["test_with_relative_in_train"] = [leak["random"], leak["cluster"]]
    comp.to_csv(REPORTS / "leakage_comparison.csv")
    print("\naccuracy random split %.3f vs cluster split %.3f" % (rnd_m["accuracy"], cl_m["accuracy"]))

    # ---- confidence: model alone vs model + closest-relative evidence --------------------
    cls = list(pipe.classes_)
    y_tr_labels, y_tr_r_labels = y[tr], y[tr_r]
    blend_cl = apply_homology(proba, cls, y_tr_labels, hits_cl)
    blend_rn = apply_homology(rnd_proba, cls, y_tr_r_labels, hits_rn)
    rows = (score_report(yte, proba, cls, "strict test (no close relatives), model only")
            + score_report(yte, blend_cl, cls, "strict test (no close relatives), model + relative")
            + score_report(y[te_r], rnd_proba, cls, "typical query (random split), model only")
            + score_report(y[te_r], blend_rn, cls, "typical query (random split), model + relative"))
    pd.DataFrame(rows).to_csv(REPORTS / "confidence_report.csv", index=False)
    hom_cl = evaluate(yte, np.asarray(cls)[blend_cl.argmax(axis=1)])
    hom_rn = evaluate(y[te_r], np.asarray(cls)[blend_rn.argmax(axis=1)])
    print("accuracy with closest-relative evidence: strict test %.3f (model only %.3f) | "
          "typical query %.3f (model only %.3f)" % (hom_cl["accuracy"], cl_m["accuracy"],
                                                    hom_rn["accuracy"], rnd_m["accuracy"]))

    feat_imp, grp_imp, _ = explain.permutation_importance_report(pipe, Xte, yte)
    feat_imp.to_csv(REPORTS / "feature_importance.csv", index=False)
    grp_imp.to_csv(REPORTS / "group_importance.csv", index=False)
    explain.plot_importance(feat_imp, grp_imp, REPORTS / "feature_importance.png")

    artifact = {
        "pipeline": pipe, "classes": list(pipe.classes_), "feature_names": FEATURE_NAMES,
        "model_name": best, "params": best_params[best], "metrics": cl_m, "temperature": T,
        "metrics_with_relative": hom_cl, "metrics_typical": hom_rn, "metrics_typical_model_only": rnd_m,
        # closest-relative lookup: all sequences (train + test) so the deployed app has the most evidence
        "index_seqs": seqs_all, "index_labels": [str(v) for v in y],
        "index_acc": df["accession"].astype(str).tolist(),
        "split_method": cluster_tool, "n_train": int(len(tr)), "n_test": int(len(te)),
        "train_stats": explain.compute_train_stats(Xtr, ytr), "importance": feat_imp,
        "length_range": (MIN_LEN, MAX_LEN),
        # provenance, so the app can refuse / warn instead of silently using a bad model
        "data_source": paths.source, "feature_version": FEATURE_VERSION,
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    joblib.dump(artifact, paths.model, compress=3)
    print("model file size: %.1f MB (GitHub's limit is 100 MB)" % (paths.model.stat().st_size / 1e6))
    (REPORTS / "summary.json").write_text(json.dumps({
        "data_source": paths.source, "best_model": best, "split_method": cluster_tool,
        "n_train": int(len(tr)), "n_test": int(len(te)), "test_metrics": cl_m,
        "leakage_random_vs_cluster": leak,
        "test_metrics_with_relative": hom_cl, "typical_query_metrics": hom_rn,
        "leakage_note": "measured directly with alignments against all training sequences"},
        indent=2))
    print("\nmodel saved to", paths.model)
    return artifact


if __name__ == "__main__":
    from .config import get_paths
    run(get_paths())
