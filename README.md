# EV Charging Demand Prediction (ACN-Data)

ECE 5831 Final Project, 2026.

We predict electric-vehicle charging demand at two workplace charging sites (Caltech and JPL) using the public
Caltech ACN-Data. We cover two tasks:

1. **Session level:** when a car plugs in, predict how much energy it will take (kWh) and how long it will stay (hours).
   Models: linear regression and LightGBM baselines, an MLP, a GRU over each driver's past sessions, and an ensemble.
2. **Hourly site demand:** forecast each site's total energy demand 1 hour and 24 hours ahead.
   Models: naive baselines, LightGBM, an MLP and an LSTM, plus their average.

We also test how the models hold up after the COVID-19 shutdown (a large distribution shift), and show a
smart-charging demo where the predictions are used to schedule charging under a site power cap.

## Links

- **Presentation slides:** https://drive.google.com/drive/folders/1vQMaxOZAq3-teUj4E88dAe1-p8T8QrVH?usp=sharing
- **Final report:** https://drive.google.com/drive/folders/1FTYjK2KfK_uMTF1-kshCYFc8Tdyvewol?usp=sharing
- **Dataset:** https://drive.google.com/drive/folders/1we5x8j6bXnIhGGOgF-qO-LllLKEwm0Bf?usp=sharing
- **Google Drive project folder:** https://drive.google.com/drive/folders/12yd6F-b3NJzN9Yv3oYnvWkMyFgsTgbr3?usp=sharing

Original data source: Caltech ACN-Data, https://ev.caltech.edu/dataset

## Repository structure

```
ece5831-2026-final-project/
├── README.md
├── final-project.ipynb   # how to run the project, with all results shown
├── requirements.txt
├── src/                  # all code (data download, features, models, experiments, figures)
└── reports/              # saved results: CSV tables, predictions, RESULTS.md, figures/
```

## How to run

`final-project.ipynb` walks through the whole project and shows every result table and figure.
The saved results are already in `reports/`, so you can read them without rerunning anything.
To rerun the code, follow the steps below (tested with Python 3.11).

### 1. Set up the environment

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install jupyterlab               # only needed to open final-project.ipynb
```

### 2. Get the data (choose one option)

The `data/` folder is not stored in this repository because of its size.

**Option A (quickest): use the prepared files from the Dataset folder on Google Drive** (link above).
It contains the cleaned data and the compressed raw data. Download the files and place them like this:

```
data/processed/sessions.parquet      # cleaned sessions with features (Caltech + JPL)
data/processed/hourly.parquet        # hourly energy demand per site
data/raw/caltech_2018-01-01_2022-01-01.json.gz    # optional: raw API data
data/raw/jpl_2018-01-01_2022-01-01.json.gz        # optional: raw API data
```

With the two `.parquet` files in `data/processed/`, you can skip straight to step 3. The `.gz` files are only
needed to rebuild the parquet files; unzip them first (keep the file names) and then run `features.py`:

```bash
gunzip data/raw/*.json.gz            # Windows: extract with 7-Zip
python src/features.py data/raw/caltech_2018-01-01_2022-01-01.json data/raw/jpl_2018-01-01_2022-01-01.json
```

**Option B: download the raw data yourself from the ACN-Data API** (free token from https://ev.caltech.edu/dataset;
falls back to `DEMO_TOKEN`), then build the features:

```bash
export ACN_API_TOKEN=<your token>
for s in caltech jpl; do python src/download_acn.py --site $s --start 2018-01-01 --end 2022-01-01; done
python src/features.py data/raw/caltech_2018-01-01_2022-01-01.json data/raw/jpl_2018-01-01_2022-01-01.json
```

The API only has data up to September 2021. Newly downloaded data may differ slightly from the files on Drive,
so exact numbers can change a little; use Option A to reproduce the reported results.

### 3. Run the experiments

Run all commands from the repository root. Each script writes its results to `reports/`:

- Session level: `baselines.py`, `mlp.py`, `seqmodel.py`, `ablation.py`, `exp_session.py`, `shift.py`, `ensemble2.py`
- Hourly demand: `hourly_baselines.py`, `hourly_exp.py`, `hourly_mlp.py`, `hourly_lstm.py`, `hourly_ens.py`
- Scheduling demo and figures: `scheduling.py`, `figures.py`

For example: `python src/baselines.py`.

- The scripts that train neural networks (`mlp.py`, `seqmodel.py`, `hourly_mlp.py`, `hourly_lstm.py`) are the slow
  ones, especially on a CPU. You can skip them: their predictions are already saved in `reports/`, and the scripts
  that depend on them (`ensemble2.py`, `hourly_ens.py`, `scheduling.py`, `figures.py`) read those saved files.
- `hourly_lstm.py` reads the LSTM settings in `reports/lstm_configs.json`, which come from `lstm.py` (the original
  hyperparameter search). The file is already included, so running `lstm.py` is optional.
- Run the PyTorch scripts and the LightGBM scripts as separate processes (one `python` command each, never in the
  same Python session): loading both libraries in one process hangs on macOS.

Evaluation always uses a chronological split (train on earlier months, test on later ones), never a random split.

## Main results (test period: Jan to mid-Mar 2020)

| Task | Best model | MAE |
|---|---|---|
| Session energy | LightGBM + GRU ensemble | 2.91 kWh (predict-mean baseline 7.76) |
| Session duration | LightGBM + GRU ensemble | 1.30 h (predict-mean baseline 3.03) |
| Hourly demand, 1 h ahead | LSTM | 2.11 kWh/h (last-hour baseline 4.34) |
| Hourly demand, 24 h ahead | Average of LightGBM, MLP, LSTM | 4.61 kWh/h (last-week baseline 8.39) |

Full tables, the COVID-shift results, the scheduling demo and the limitations are in
[`reports/RESULTS.md`](reports/RESULTS.md) and in the notebook.
