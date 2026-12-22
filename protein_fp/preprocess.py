# cleaning the raw uniprot data
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import AMINO_ACIDS, CLASS_NAMES, MAX_LEN, MIN_LEN

AA_SET = set(AMINO_ACIDS)


def top_level_classes(ec_string):
    # "1.1.1.1; 2.7.1.1" -> {1, 2}
    out = set()
    for ec in str(ec_string).split(";"):
        ec = ec.strip()
        if ec and ec[0].isdigit():
            out.add(int(ec.split(".")[0]))
    return out


def preprocess(raw):
    df = raw.rename(columns={"Entry": "accession", "Sequence": "sequence",
                             "EC number": "ec", "Length": "length_raw"}).copy()
    log = [("raw records", len(df))]

    df = df.dropna(subset=["sequence", "ec"]).copy()
    df["sequence"] = df["sequence"].str.upper().str.strip()
    log.append(("has sequence and EC", len(df)))

    # keep only proteins that belong to exactly one of the 6 classes
    classes = df["ec"].map(top_level_classes)
    keep = classes.map(lambda s: len(s) == 1 and next(iter(s)) in CLASS_NAMES)
    df = df[keep].copy()
    df["label"] = classes[keep].map(lambda s: CLASS_NAMES[next(iter(s))])
    log.append(("single class only", len(df)))

    df = df[df["sequence"].map(lambda s: set(s) <= AA_SET)].copy()
    log.append(("standard amino acids only", len(df)))

    df = df[df["sequence"].str.len().between(MIN_LEN, MAX_LEN)].copy()
    log.append(("length %d-%d" % (MIN_LEN, MAX_LEN), len(df)))

    # same sequence with different labels is confusing, drop it completely
    nlab = df.groupby("sequence")["label"].transform("nunique")
    df = df[nlab == 1].drop_duplicates(subset="sequence").copy()
    log.append(("duplicates removed", len(df)))

    df["length"] = df["sequence"].str.len()
    df = df[["accession", "sequence", "length", "label", "ec"]].reset_index(drop=True)
    return df, log


def plot_class_distribution(df, out_path):
    counts = df["label"].value_counts().sort_index()
    ax = counts.plot.bar(figsize=(7, 4), color="steelblue")
    ax.set_ylabel("number of sequences")
    ax.set_title("Class distribution")
    for i, v in enumerate(counts.values):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.figure.tight_layout()
    ax.figure.savefig(out_path, dpi=150)
    plt.close(ax.figure)


def run(paths):
    paths.ensure()
    raw = pd.read_csv(paths.raw_tsv, sep="\t", keep_default_na=False, na_values=[""])
    df, log = preprocess(raw)
    if df.empty:
        raise SystemExit("no sequences left after cleaning - check %s" % paths.raw_tsv)
    print("\ncleaning steps:")
    for step, n in log:
        print("  %-28s %d" % (step, n))
    print("\nclass counts:")
    print(df["label"].value_counts().sort_index().to_string())
    df.to_csv(paths.dataset_csv, index=False)
    pd.DataFrame(log, columns=["step", "records"]).to_csv(paths.reports / "cleaning_log.csv", index=False)
    plot_class_distribution(df, paths.reports / "class_distribution.png")
    print("\nsaved", len(df), "sequences to", paths.dataset_csv)
    return df


if __name__ == "__main__":
    from .config import get_paths
    run(get_paths())
