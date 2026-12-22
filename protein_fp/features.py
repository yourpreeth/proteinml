# converts a sequence into numbers the model can use
from itertools import product

import numpy as np
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from .config import AMINO_ACIDS

AA = list(AMINO_ACIDS)
DIPEPTIDES = ["".join(p) for p in product(AA, repeat=2)]
PHYSCHEM = ["molecular_weight", "isoelectric_point", "aromaticity",
            "instability_index", "gravy",
            "helix_fraction", "turn_fraction", "sheet_fraction"]

# reduced 10-letter alphabet (similar residues share a letter): 10^3 = 1000 "tripeptide-class"
# frequencies capture short motifs while staying robust to conservative substitutions
RED_GROUPS = ["LVIM", "C", "A", "G", "ST", "P", "FYW", "EDNQ", "KR", "H"]
RED_TRIPLETS = ["%d%d%d" % t for t in product(range(10), repeat=3)]

FEATURE_NAMES = (["length"]
                 + ["aac_" + a for a in AA]
                 + ["dipep_" + d for d in DIPEPTIDES]
                 + PHYSCHEM
                 + ["red3_" + t for t in RED_TRIPLETS])

# dipeptide / reduced-triplet features are too many to explain one by one
INTERPRETABLE = [n for n in FEATURE_NAMES if not n.startswith(("dipep_", "red3_"))]

# letter -> index lookup table (-1 means not a standard amino acid)
LOOKUP = np.full(256, -1, dtype=np.int64)
for i, a in enumerate(AA):
    LOOKUP[ord(a)] = i

RED_LOOKUP = np.zeros(20, dtype=np.int64)       # amino-acid index -> reduced group
for g, letters in enumerate(RED_GROUPS):
    for a in letters:
        RED_LOOKUP[AA.index(a)] = g


def feature_group(name):
    if name == "length":
        return "Length"
    if name.startswith("aac_"):
        return "Amino-acid composition"
    if name.startswith("dipep_"):
        return "Dipeptide composition"
    if name.startswith("red3_"):
        return "Reduced-alphabet triplets"
    return "Physicochemical"


def extract_features(seq):
    idx = LOOKUP[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    if (idx < 0).any():
        raise ValueError("sequence has non-standard letters")
    n = len(idx)
    aac = np.bincount(idx, minlength=20) / n
    pairs = idx[:-1] * 20 + idx[1:]
    dip = np.bincount(pairs, minlength=400) / max(n - 1, 1)
    pa = ProteinAnalysis(seq)
    helix, turn, sheet = pa.secondary_structure_fraction()
    phys = [pa.molecular_weight(), pa.isoelectric_point(), pa.aromaticity(),
            pa.instability_index(), pa.gravy(), helix, turn, sheet]
    r = RED_LOOKUP[idx]
    if n >= 3:
        trip = np.bincount(r[:-2] * 100 + r[1:-1] * 10 + r[2:], minlength=1000) / (n - 2)
    else:
        trip = np.zeros(1000)
    return np.concatenate([[n], aac, dip, phys, trip]).astype(np.float64)


def build_feature_matrix(seqs):
    rows = []
    for i, s in enumerate(seqs, 1):
        rows.append(extract_features(s))
        if i % 2000 == 0:
            print("  features done:", i, "/", len(seqs))
    return np.vstack(rows)
