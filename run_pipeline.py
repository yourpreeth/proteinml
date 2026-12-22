# runs everything: download -> clean -> features -> train -> save
#
#   python run_pipeline.py                  real data (needs internet)
#   python run_pipeline.py --skip-download  reuse data/raw/uniprot_ec.tsv
#   python run_pipeline.py --tune           small hyperparameter search
#   python run_pipeline.py --synthetic      fake data, only to test the code. Everything it
#                                           writes is kept apart (synthetic_* files and
#                                           reports/synthetic/) so real results are never touched.
import argparse

from protein_fp import data_download, preprocess, train
from protein_fp.config import ROOT, get_paths


def main(argv=None, root=ROOT):
    ap = argparse.ArgumentParser(description=__doc__ or "Protein function pipeline")
    ap.add_argument("--max-per-class", type=int, default=2000)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--cluster-method", default="auto", choices=["auto", "align", "mmseqs", "kmer"])
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--synthetic-families", type=int, default=40, help=argparse.SUPPRESS)
    ap.add_argument("--refresh-features", action="store_true")
    a = ap.parse_args(argv)
    if a.synthetic and a.skip_download:
        ap.error("--synthetic and --skip-download cannot be combined")

    paths = get_paths("synthetic" if a.synthetic else "uniprot", root)
    paths.ensure()

    if a.synthetic:
        from protein_fp.synthetic import make_synthetic_raw
        print("USING FAKE DATA - do not report these results")
        make_synthetic_raw(families_per_class=a.synthetic_families).to_csv(paths.raw_tsv, sep="\t", index=False)
    elif not a.skip_download:
        data_download.download_all(paths, a.max_per_class)
    elif not paths.raw_tsv.exists():
        raise SystemExit("no raw file found at %s, run without --skip-download first" % paths.raw_tsv)

    preprocess.run(paths)
    train.run(paths, tune=a.tune, cluster_method=a.cluster_method, threshold=a.threshold,
              refresh_features=a.refresh_features)
    print("\ndone. start the app with: streamlit run app.py")


if __name__ == "__main__":
    main()
