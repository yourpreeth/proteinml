"""Pure-Python sequence similarity (no MMseqs2, no Ubuntu, works on Windows/Mac/Linux).

Two steps, like BLAST/MMseqs but small:
  1. find candidate relatives quickly with shared k-mers in a *reduced* amino-acid alphabet
     (similar residues share a letter, so distant relatives still share k-mers)
  2. confirm each candidate with a real Smith-Waterman alignment (BLOSUM62, Biopython's C code)
     and measure identity and coverage.

Used for (a) clustering for the train/test split, (b) an independent leakage check and
(c) the "closest training protein" evidence shown next to each prediction.
"""
from collections import Counter, defaultdict

import numpy as np
from Bio.Align import PairwiseAligner, substitution_matrices

# Murphy et al. 10-letter reduced alphabet: similar residues share a letter
_GROUPS = ["LVIM", "C", "A", "G", "ST", "P", "FYW", "EDNQ", "KR", "H"]
_MAP = np.zeros(256, dtype=np.int64)
for _i, _g in enumerate(_GROUPS):
    for _a in _g:
        _MAP[ord(_a)] = _i

K = 5            # reduced k-mer length (10^5 possible words)
MAX_CAND = 8     # alignments per query
MIN_SHARED = 2   # shared reduced k-mers needed to become a candidate


def _aligner():
    al = PairwiseAligner()
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score = -11, -1
    al.mode = "local"
    return al


def _kmers(seq, k=K):
    r = _MAP[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    if len(r) < k:
        return set()
    code = np.zeros(len(r) - k + 1, dtype=np.int64)
    for j in range(k):
        code = code * 10 + r[j:len(r) - k + 1 + j]
    return set(code.tolist())


def identity_and_coverage(aligner, a, b):
    """Local alignment of a and b -> (identity over aligned columns, coverage of the SHORTER seq)."""
    aln = aligner.align(a, b)[0]
    counts = aln.counts()
    cols = counts.identities + counts.mismatches
    if cols == 0:
        return 0.0, 0.0
    ident = counts.identities / cols
    cov = cols / min(len(a), len(b))
    return ident, min(cov, 1.0)


class SeqIndex:
    """Reduced k-mer index over a set of sequences, with alignment-verified lookup."""

    def __init__(self):
        self.seqs = []
        self.words = defaultdict(list)
        self.aligner = _aligner()

    def __len__(self):
        return len(self.seqs)

    def add(self, seq):
        sid = len(self.seqs)
        self.seqs.append(seq)
        for w in _kmers(seq):
            self.words[w].append(sid)
        return sid

    def candidates(self, seq, n=MAX_CAND):
        counts = Counter()
        for w in _kmers(seq):
            for sid in self.words.get(w, ()):
                counts[sid] += 1
        return [sid for sid, c in counts.most_common(n) if c >= MIN_SHARED]

    def best_hit(self, seq, min_cov=0.0, exclude=None):
        """Best verified relative -> (index, identity, coverage) or None."""
        best = None
        for sid in self.candidates(seq):
            if sid == exclude:
                continue
            ident, cov = identity_and_coverage(self.aligner, seq, self.seqs[sid])
            if cov >= min_cov and (best is None or ident * cov > best[1] * best[2]):
                best = (sid, ident, cov)
        return best

    def first_relative(self, seq, min_id, min_cov):
        """First candidate that is a relative at >= min_id identity and >= min_cov coverage."""
        for sid in self.candidates(seq):
            ident, cov = identity_and_coverage(self.aligner, seq, self.seqs[sid])
            if ident >= min_id and cov >= min_cov:
                return sid
        return None


def cluster_align(seqs, min_id=0.30, min_cov=0.80, progress=True):
    """Greedy clustering (longest first). A sequence joins the cluster of the first
    representative it matches at >= min_id identity over >= min_cov of the shorter sequence."""
    seqs = list(seqs)
    order = np.argsort([-len(s) for s in seqs], kind="stable")
    idx = SeqIndex()
    rep_cluster = []
    groups = np.full(len(seqs), -1, dtype=np.int64)
    for n, i in enumerate(order, 1):
        sid = idx.first_relative(seqs[i], min_id, min_cov)
        if sid is None:
            rep_cluster.append(len(rep_cluster))
            idx.add(seqs[i])
            groups[i] = rep_cluster[-1]
        else:
            groups[i] = rep_cluster[sid]
        if progress and n % 2000 == 0:
            print("  clustered %d / %d (%d clusters)" % (n, len(seqs), len(rep_cluster)))
    return groups


def independent_leakage(train_seqs, test_seqs, min_id=0.30, min_cov=0.80):
    """Fraction of test sequences that have a relative (>= min_id identity, >= min_cov
    coverage) among ALL training sequences. Unlike the cluster-based number this is measured
    directly with alignments, so it is not zero 'by construction'."""
    idx = SeqIndex()
    for s in train_seqs:
        idx.add(s)
    hits = sum(idx.first_relative(s, min_id, min_cov) is not None for s in test_seqs)
    return hits / max(len(test_seqs), 1)
