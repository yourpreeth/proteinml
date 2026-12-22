# which features matter for the model.
# NOTE: single-feature importance covers INTERPRETABLE features only (dipeptides are 400 of
# the 429 inputs but are only scored as one group), so "top features" never means "all features".
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .features import FEATURE_NAMES, INTERPRETABLE, feature_group


def permutation_importance_report(pipe, X_test, y_test, seed=42, n_sub=600, n_repeats=3):
    # shuffle one feature at a time and see how much the macro F1 drops
    rng = np.random.default_rng(seed)
    sub = rng.choice(len(y_test), size=min(n_sub, len(y_test)), replace=False)
    Xs = X_test[sub]
    ys = np.asarray(y_test)[sub]
    base = f1_score(ys, pipe.predict(Xs), average="macro")
    name_to_idx = {n: i for i, n in enumerate(FEATURE_NAMES)}

    rows = []
    for name in INTERPRETABLE:
        j = name_to_idx[name]
        drops = []
        for _ in range(n_repeats):
            Xp = Xs.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            drops.append(base - f1_score(ys, pipe.predict(Xp), average="macro"))
        rows.append((name, feature_group(name), np.mean(drops), np.std(drops)))
    feat = pd.DataFrame(rows, columns=["feature", "group", "importance", "std"])
    feat = feat.sort_values("importance", ascending=False).reset_index(drop=True)

    # same thing for whole groups (dipeptides are only looked at as a group)
    groups = {}
    for n, i in name_to_idx.items():
        groups.setdefault(feature_group(n), []).append(i)
    grows = []
    for g, cols in groups.items():
        drops = []
        for _ in range(n_repeats + 2):
            Xp = Xs.copy()
            Xp[:, cols] = Xs[rng.permutation(len(Xs))][:, cols]
            drops.append(base - f1_score(ys, pipe.predict(Xp), average="macro"))
        grows.append((g, np.mean(drops), np.std(drops)))
    grp = pd.DataFrame(grows, columns=["group", "importance", "std"])
    grp = grp.sort_values("importance", ascending=False).reset_index(drop=True)
    return feat, grp, float(base)


def plot_importance(feat, grp, out_path, top=15):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    g = grp.iloc[::-1]
    axes[0].barh(g["group"], g["importance"], xerr=g["std"], color="seagreen")
    axes[0].set_title("Feature groups")
    f = feat.head(top).iloc[::-1]
    axes[1].barh(f["feature"], f["importance"], xerr=f["std"], color="steelblue")
    axes[1].set_title("Top %d features" % top)
    for ax in axes:
        ax.set_xlabel("drop in macro F1 when shuffled")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_train_stats(X_train, y_train):
    df = pd.DataFrame(X_train, columns=FEATURE_NAMES)[INTERPRETABLE]
    return {"overall_mean": df.mean(),
            "overall_std": df.std().replace(0, 1.0),
            "class_means": df.groupby(np.asarray(y_train)).mean()}


def local_explanation(x_vec, predicted_class, stats, importance_df, top_n=8):
    # compares one sequence to the training averages. it only describes, it does not prove anything
    idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
    rows = []
    for feat in importance_df["feature"].head(top_n):
        v = float(x_vec[idx[feat]])
        om = float(stats["overall_mean"][feat])
        sd = float(stats["overall_std"][feat])
        cm = float(stats["class_means"].loc[predicted_class, feat])
        rows.append({"feature": feat, "value": v,
                     predicted_class + " mean": cm, "all-protein mean": om,
                     "z-score vs all": (v - om) / sd,
                     "closer to predicted class": abs(v - cm) < abs(v - om)})
    return pd.DataFrame(rows)
