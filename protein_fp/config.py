"""Central settings and file locations.

All file locations come from a `Paths` object, one per data source ("uniprot" or
"synthetic"). Keeping the sources apart means a synthetic smoke test can never
overwrite real data, real reports or the real model.
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# first number of the EC code decides the class
CLASS_NAMES = {1: "Oxidoreductase", 2: "Transferase", 3: "Hydrolase",
               4: "Lyase", 5: "Isomerase", 6: "Ligase"}
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# length range used for training data, and hard limits for user input
MIN_LEN, MAX_LEN = 50, 1000
HARD_MIN_LEN, HARD_MAX_LEN = 20, 10000

RANDOM_STATE = 42
MAX_RECORDS = 500            # max sequences per prediction run (keeps the app responsive)
LOW_CONFIDENCE = 0.5         # below this top-class score the prediction is flagged as weak
HIGH_CONFIDENCE = 0.80       # at or above this (and no close call) the prediction is "high"
HOMOLOGY_MIN_ID = 0.30       # a training protein is only used as evidence at >= 30% identity ...
HOMOLOGY_MIN_COV = 0.80      # ... over >= 80% of the shorter sequence
HOMOLOGY_FULL_ID = 0.60      # at >= 60% identity the nearest relative gets its maximum weight
HOMOLOGY_MAX_WEIGHT = 0.90
CLOSE_CALL_MARGIN = 0.10     # top-2 scores closer than this are flagged
LOW_COMPLEXITY_BITS = 3.0    # amino-acid entropy below this is not protein-like (real: ~4.0-4.2)

# bump when features.py changes, so old cached features / models are rejected
FEATURE_VERSION = 2

SOURCES = ("uniprot", "synthetic")


@dataclass(frozen=True)
class Paths:
    source: str
    raw_tsv: Path
    dataset_csv: Path
    features_npz: Path
    model: Path
    reports: Path

    def ensure(self):
        for p in (self.raw_tsv, self.dataset_csv, self.features_npz, self.model):
            p.parent.mkdir(parents=True, exist_ok=True)
        self.reports.mkdir(parents=True, exist_ok=True)


def get_paths(source="uniprot", root=ROOT):
    if source not in SOURCES:
        raise ValueError("unknown data source: %r" % source)
    root = Path(root)
    raw, proc = root / "data" / "raw", root / "data" / "processed"
    if source == "uniprot":
        return Paths(source, raw / "uniprot_ec.tsv", proc / "dataset.csv",
                     proc / "features.npz", root / "models" / "best_model.joblib",
                     root / "reports")
    return Paths(source, raw / "synthetic_ec.tsv", proc / "synthetic_dataset.csv",
                 proc / "synthetic_features.npz", root / "models" / "synthetic_model.joblib",
                 root / "reports" / "synthetic")
