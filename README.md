# Protein Function Prediction using Machine Learning

College project. Takes a protein sequence and predicts which enzyme class it belongs to
(oxidoreductase, transferase, hydrolase, lyase, isomerase or ligase). The result is only
a prediction, it does not prove what the protein actually does.

## Use it on any laptop

**Easiest - no install:** deploy once (see "Deploy" below) and share the web link. It works in any
browser on any laptop or phone; people just sign in.

**Run locally:** install Python 3.11+ (python.org; on Windows tick "Add python.exe to PATH"), then
- Windows: double-click `run_app.bat`
- Mac/Linux: `./run_app.sh`

The first run installs the packages and opens the app in the browser. If the repo already contains
`models/best_model.joblib` (committed by the *train-model* workflow) it starts straight away;
otherwise it trains once (30-60 min, internet needed). Nothing else is required - no Ubuntu, MMseqs2,
Docker or admin rights.

## How to run (Windows, Mac or Linux - no Ubuntu, no MMseqs2)

**Easiest:** Windows - double-click `run_app.bat`; Mac/Linux - `./run_app.sh`. It installs everything,
trains the model if none exists, and opens the app. (Needs Python 3.11+.) Or do it by hand:

```
python -m venv .venv
.venv\Scripts\activate        (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python run_pipeline.py --tune        # downloads UniProt data, trains, saves model + reports
streamlit run app.py                 # web app (asks you to sign in)
pip install -r requirements-dev.txt && python -m pytest     # tests (no internet needed)
python -m protein_fp.predict --fasta my.fasta               # command-line prediction
```

`run_pipeline.py` needs internet the first time. Expect 30-60 minutes for the full run on a laptop
(`--max-per-class 500` for a quick one, `--skip-download` to re-train on data you already have).
No MMseqs2 is needed: similar sequences are found with a built-in pure-Python alignment method
(see "Similarity" below). If MMseqs2 happens to be installed, `--cluster-method mmseqs` uses it.

## Login

The app shows a sign-in / create-account screen before anything else. Passwords are stored only as
salted PBKDF2 hashes; 5 wrong passwords lock that username for 10 minutes. Settings (environment
variables or Streamlit secrets, see `.streamlit/secrets.toml.example`):

| Setting | Meaning |
|---|---|
| `ADMIN_USERNAME` / `ADMIN_PASSWORD` | an account that is re-created at every start |
| `ALLOW_SIGNUP` | `false` = nobody can register themselves |
| `AUTH_DB_PATH` | where accounts are stored (default `data/users.db`) |

Accounts are kept in a SQLite file. On hosts with a temporary disk (Streamlit Community Cloud) that
file is wiped when the app restarts, so self-registered accounts disappear; the admin account from
the secrets does not. For permanent accounts use a host with a persistent disk (Dockerfile included).

## Deploy so anyone can use it

1. **Push to GitHub** (once): create an empty repo on github.com, then in this folder
   ```
   git init && git add . && git commit -m "Protein function predictor"
   git branch -M main
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```
2. **Train the real model on GitHub**: repo -> Actions -> *train-model* -> Run workflow. It downloads
   UniProt, trains and commits `models/best_model.joblib` and `reports/`. (Or run
   `python run_pipeline.py --tune` locally and commit those files yourself.)
3. **Host it**: go to share.streamlit.io, sign in with GitHub, *New app*, pick the repo, main file
   `app.py`, Python 3.12 under *Advanced settings*, paste your secrets (copy of
   `.streamlit/secrets.toml.example`). You get a public URL that redeploys on every push.
   Alternative: any Docker host (`docker build -t pfp . && docker run -p 8501:8501 pfp`).

## Confidence score

The score shown is built in three steps, each measured on held-out data in `reports/confidence_report.csv`:

1. **Better model:** 1,429 features (adds reduced-alphabet tripeptide frequencies) and five models
   compared, including an ensemble that averages Logistic Regression, SVM and Gradient Boosting.
2. **Calibration:** the scores are rescaled (one temperature, fitted on out-of-fold training
   predictions) so that "90%" should really mean about 90% right.
3. **Closest relative:** the query is aligned to the reference proteins. A relative with 30%+
   identity over 80%+ of the sequence is strong evidence of the same enzyme class and raises
   (or, if it disagrees with the model, lowers) the score. The app shows the accession and identity.

Each prediction also gets a reliability tier (High / Medium / Low). The Model performance tab shows
accuracy for a *strict* test (no close relatives in training) and for a *typical* query (has relatives).
Those two numbers differ a lot, and the honest one for new, unrelated proteins is the strict one.

## Design

```
UniProt -> data_download -> preprocess -> features -> split -> train -> models/ + reports/
                                                                          |
                                      app.py / predict.py  <--------------+
```

| Module | Job |
|---|---|
| `config.py` | settings, plus `get_paths(source)` - the only place file locations are defined |
| `data_download.py` | reviewed (Swiss-Prot) sequences with EC numbers from UniProt (atomic save, no partial files) |
| `preprocess.py` | removes bad sequences, duplicates and proteins with more than one class |
| `features.py` | length, amino-acid, dipeptide and reduced-alphabet tripeptide composition, physicochemical values (1,429 features) |
| `homology.py` | pure-Python similarity search + clustering (reduced k-mers, then Smith-Waterman alignment) |
| `confidence.py` | calibration, closest-relative blending, reliability tiers |
| `auth.py`, `auth_ui.py` | accounts, password hashing, lockout, Streamlit login screen |
| `split.py` | train/test split where similar sequences stay together (avoids data leakage) |
| `train.py` | Logistic Regression, Random Forest, SVM, Gradient Boosting, Ensemble; chosen by cross-validation on training data only |
| `explain.py` | permutation feature importance, comparison of one sequence with training averages |
| `predict.py` | input validation, FASTA parsing, prediction with warnings, report text |
| `report_pdf.py` | builds the downloadable PDF report (single or batch) |
| `app.py` | Streamlit app (prediction + model performance tabs, PDF report download) |

Safety features: real and synthetic runs are stored separately (`synthetic_*` files,
`reports/synthetic/`), the saved model records its data source / feature version /
scikit-learn version, and the app and CLI refuse a model with a different feature definition
and loudly flag a synthetic one. The feature cache is keyed on the full sequences, not just IDs.

## Limitations (please read before reporting results)

- **Non-enzymes:** the model only knows the six classes. A protein that is not an enzyme is
  still forced into one of them. Scores are calibrated on held-out data, but they cannot be right about proteins outside the six classes.
- **EC 7 (translocases)** and proteins that belong to more than one class are excluded.
- **Similarity / leakage:** sequences closer than 30% identity (over 80% coverage) are kept on one
  side of the split. This is done with the built-in alignment method, not MMseqs2, which is slower
  and less sensitive for very distant relatives. The leakage number in the reports is measured
  directly by aligning every test sequence against all training sequences, so it is a real check
  (it can be above 0%; the greedy clustering is not perfect).
- Downloads take the first N records UniProt returns per class, not a random sample.
- Test metrics come from one train/test split; they have no confidence interval.
- The login screen protects the app, not the data: the reference sequences are public UniProt records.
- `--synthetic` makes fake data only to check the code runs. Never use its results.
- `.joblib` model files are pickles: only load models you trained yourself.
