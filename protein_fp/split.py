# train/test split that keeps similar sequences together.
# if similar proteins end up in both train and test the accuracy looks better than it is.
import shutil
import subprocess
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from . import homology
from .config import RANDOM_STATE


def cluster_kmer(seqs, k=4, threshold=0.05):
    # simple greedy clustering using shared 4-mers (approximate, not real % identity)
    order = np.argsort([-len(s) for s in seqs], kind="stable")
    index = defaultdict(list)
    rep_sizes = []
    groups = np.full(len(seqs), -1, dtype=np.int64)
    for i in order:
        s = seqs[i]
        kmers = {s[j:j + k] for j in range(len(s) - k + 1)}
        counts = Counter()
        for km in kmers:
            for cid in index.get(km, ()):
                counts[cid] += 1
        cid = None
        if counts:
            best, c = counts.most_common(1)[0]
            if c / min(len(kmers), rep_sizes[best]) >= threshold:
                cid = best
        if cid is None:
            cid = len(rep_sizes)
            rep_sizes.append(len(kmers))
            for km in kmers:
                index[km].append(cid)
        groups[i] = cid
    return groups


def cluster_mmseqs(seqs, min_seq_id=0.3, coverage=0.8):
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with open(tmp / "in.fasta", "w") as fh:
            for i, s in enumerate(seqs):
                fh.write(">%d\n%s\n" % (i, s))
        subprocess.run(["mmseqs", "easy-cluster", str(tmp / "in.fasta"), str(tmp / "out"),
                        str(tmp / "work"), "--min-seq-id", str(min_seq_id),
                        "-c", str(coverage), "--cov-mode", "1"],
                       check=True, capture_output=True)
        pairs = pd.read_csv(tmp / "out_cluster.tsv", sep="\t", header=None, names=["rep", "member"])
    gid = {r: g for g, r in enumerate(pairs["rep"].unique())}
    groups = np.full(len(seqs), -1, dtype=np.int64)
    for rep, member in zip(pairs["rep"], pairs["member"]):
        groups[int(member)] = gid[rep]
    if (groups < 0).any():
        raise RuntimeError("MMseqs2 output did not cover every sequence")
    return groups


def cluster_sequences(seqs, method="auto", threshold=0.05):
    """auto = MMseqs2 if it happens to be installed, otherwise the built-in alignment method
    (pure Python, 30% identity / 80% coverage, works on Windows/Mac/Linux)."""
    seqs = list(seqs)
    if method in ("auto", "mmseqs") and shutil.which("mmseqs"):
        print("clustering with MMseqs2")
        return cluster_mmseqs(seqs), "mmseqs2"
    if method == "mmseqs":
        raise RuntimeError("mmseqs is not installed / not on PATH")
    if method in ("auto", "align"):
        print("clustering with built-in alignment clustering (30% identity, 80% coverage)")
        return homology.cluster_align(seqs), "alignment-30%id"
    print("clustering with the built-in k-mer method (approximate, only for quick tests)")
    return cluster_kmer(seqs, threshold=threshold), "kmer-heuristic"


def leakage_fraction(groups, train_idx, test_idx):
    # how many test sequences have a similar sequence in train.
    # NOTE: measured with the same clustering that built the split, so for the cluster
    # split this is 0 by construction. It is only meaningful for the random split.
    train_groups = set(groups[train_idx])
    return float(np.mean([g in train_groups for g in groups[test_idx]]))


def make_splits(y, groups, test_size=0.2, seed=RANDOM_STATE):
    y = np.asarray(y)
    idx = np.arange(len(y))
    n_splits = max(2, round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_c, te_c = next(sgkf.split(idx, y, groups))
    tr_r, te_r = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    if set(groups[tr_c]) & set(groups[te_c]):   # explicit check, survives python -O
        raise RuntimeError("cluster split put one cluster in both train and test")
    return {"cluster": (tr_c, te_c), "random": (tr_r, te_r)}
