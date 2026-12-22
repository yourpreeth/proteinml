# Version 3

- **No MMseqs2 needed:** `homology.py` clusters and searches with reduced k-mers + Smith-Waterman
  alignment (Biopython). Runs on Windows. The leakage check is now measured independently with
  alignments instead of being 0 by construction.
- **Login:** sign-up / sign-in with PBKDF2 password hashes, lockout, admin account from secrets.
- **Confidence:** 1,429 features (FEATURE_VERSION 2), Gradient Boosting + soft-vote ensemble,
  temperature calibration, closest-relative evidence, reliability tiers, confidence report.
- **Deploy:** GitHub Actions (tests, train-model), Dockerfile, Streamlit config and secrets example.
- Fixed: a failed-login record was rolled back with its transaction, so lockout never triggered.

# Review fixes

## Bugs
- `--synthetic` overwrote the real downloaded data and trained a fake model into the same
  `best_model.joblib` the app loads, with no warning. Real and synthetic outputs are now separate.
- Feature cache was keyed on accession IDs only; stale features could be reused after the
  data or feature code changed. Now keyed on a hash of all sequences + a feature version.
- `SVC(probability=True)` is deprecated (removed in scikit-learn 1.11); replaced with
  `CalibratedClassifierCV`. The warning had only been hidden.
- Report download is now a PDF (single sequence, or one combined PDF for a batch; CSV still available). Built with reportlab in `protein_fp/report_pdf.py`; also `python -m protein_fp.predict --fasta x.fasta --pdf out.pdf`.
- Streamlit: results disappeared when clicking a download button (results lived inside the
  Predict-button block). They are now kept in session state.
- Streamlit: uploaded file was read with `.read()` and decoded with `errors="ignore"`
  (silently dropped bad bytes); now `getvalue()` + visible errors.
- FASTA: duplicate IDs were not distinguished; text before the first `>` gave a confusing
  error; header IDs were used unsanitised as download file names.
- Nonsense input such as `AAAA...` got a normal prediction. Now warns (low-complexity check)
  and also warns on close calls between the top two classes.
- No limit on number of sequences per run; now 500.
- `assert` used for a real check in `split.py` (disabled by `python -O`); now an explicit error.
- Partial UniProt download could be saved; now all-or-nothing and written atomically.
- Misleading wording: "features the model depends on most" actually excluded the 400
  dipeptide features. Relabelled.
- Model artifact now stores data source, feature version, sklearn version and train time;
  incompatible models are rejected with a clear message instead of a traceback.

## Tests
5 -> 18 tests, including an end-to-end train + predict run in a temp folder and a test that a
synthetic run cannot touch real files.
