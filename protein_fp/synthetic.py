# fake sequences, only to check that the code runs without internet.
# do NOT use results from this data anywhere.
import numpy as np
import pandas as pd

from .config import AMINO_ACIDS, CLASS_NAMES


def make_synthetic_raw(families_per_class=40, members=(3, 12), seed=42):
    rng = np.random.default_rng(seed)
    aa = np.array(list(AMINO_ACIDS))
    rows = []
    n = 0
    for digit in CLASS_NAMES:
        class_p = rng.dirichlet(np.ones(20) * 8)
        for fam in range(families_per_class):
            fam_p = rng.dirichlet(class_p * 200 + 1)
            length = int(rng.integers(80, 500))
            founder = rng.choice(aa, size=length, p=fam_p)
            for _ in range(int(rng.integers(*members))):
                s = founder.copy()
                mut = rng.random(length) < 0.08
                s[mut] = rng.choice(aa, size=int(mut.sum()), p=fam_p)
                n += 1
                rows.append({"Entry": "SYN%05d" % n, "Sequence": "".join(s),
                             "EC number": "%d.1.1.%d" % (digit, fam + 1), "Length": length})
    return pd.DataFrame(rows)
