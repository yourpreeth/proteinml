"""Turns model probabilities + homology evidence into a final score and a reliability tier.

Why: a plain feature-based model is uncertain for most proteins, but if the query has a close
relative (>= 30% identity over most of its length) among the training proteins, that relative's
enzyme class is strong evidence. We blend the two, weighting the relative more the closer it is.
This is a heuristic; train.py measures what it really does on held-out data
(reports/confidence_report.csv) so the numbers shown to users are never just assumed.
"""
import numpy as np

from .config import (HIGH_CONFIDENCE, HOMOLOGY_FULL_ID, HOMOLOGY_MAX_WEIGHT, HOMOLOGY_MIN_COV,
                     HOMOLOGY_MIN_ID, LOW_CONFIDENCE)


def homology_weight(identity, coverage):
    if identity is None or coverage < HOMOLOGY_MIN_COV or identity < HOMOLOGY_MIN_ID:
        return 0.0
    frac = (identity - HOMOLOGY_MIN_ID) / (HOMOLOGY_FULL_ID - HOMOLOGY_MIN_ID)
    return float(HOMOLOGY_MAX_WEIGHT * min(max(frac, 0.0), 1.0))


def blend(proba, classes, hit_label, identity, coverage):
    """proba: model probabilities (aligned with `classes`). Returns blended probabilities."""
    proba = np.asarray(proba, dtype=float)
    if hit_label is None:
        return proba
    w = homology_weight(identity, coverage)
    if w == 0.0:
        return proba
    onehot = np.array([1.0 if c == hit_label else 0.0 for c in classes])
    out = (1 - w) * proba + w * onehot
    return out / out.sum()


def reliability(top, margin, low_complexity=False):
    if low_complexity or top < LOW_CONFIDENCE:
        return "Low"
    if top >= HIGH_CONFIDENCE and margin >= 0.10:
        return "High"
    return "Medium"


def calibration_error(conf, correct, bins=10):
    """Expected calibration error: average gap between stated confidence and real accuracy."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def coverage_table(conf, correct, thresholds=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9)):
    """Accuracy you get if you only trust predictions with confidence >= threshold."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    rows = []
    for t in thresholds:
        m = conf >= t
        rows.append({"min_confidence": t, "share_of_sequences": float(m.mean()),
                     "accuracy_of_those": float(correct[m].mean()) if m.any() else float("nan")})
    return rows


def apply_temperature(proba, T):
    """Sharpen (T<1) or soften (T>1) probabilities without ever changing which class is on top."""
    if T is None or abs(T - 1.0) < 1e-9:
        return np.asarray(proba, dtype=float)
    p = np.clip(np.asarray(proba, dtype=float), 1e-9, 1.0)
    z = np.log(p) / T
    z -= z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def fit_temperature(oof_proba, y_idx):
    """Pick T that minimises log-loss on out-of-fold predictions (data the model never fit on)."""
    from scipy.optimize import minimize_scalar
    oof_proba, y_idx = np.asarray(oof_proba, float), np.asarray(y_idx)
    rows = np.arange(len(y_idx))

    def nll(logT):
        p = apply_temperature(oof_proba, float(np.exp(logT)))
        return float(-np.log(np.clip(p[rows, y_idx], 1e-9, 1)).mean())

    r = minimize_scalar(nll, bounds=(np.log(0.05), np.log(5.0)), method="bounded")
    return float(np.exp(r.x))
