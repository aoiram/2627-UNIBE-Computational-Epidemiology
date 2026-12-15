# High-risk wine regions: batch simulation of Flavescence dorée (FD) spread

This folder holds a Monte Carlo study built on the two-level FD model in `../src/`. It answers one question: **which Swiss wine regions are at highest risk**, given realistic first-outbreak locations near the border?

Only the scripts are versioned. All outputs (CSV, PNG, TXT) are **generated** and ignored by git (see `.gitignore`), so recreate them with the steps below.

## Folder layout

```
<repo>/
├── src/
│   ├── model.py        # run_spatial_simulation, build_vineyard_graph, ...
│   ├── data.py         # load_swiss_vineyards, calibrate_params_from_data, ...
│   └── app.py
└── high_risk_analysis/
    ├── README.md
    ├── .gitignore
    ├── fast_model.py   # fast copy of the simulation loop (bit-identical results)
    ├── verify.py       # checks fast_model against src/model.py
    ├── run_batch.py    # runs the simulations -> results.csv
    └── analyse.py      # statistics + plots from results.csv
```

The scripts add `../src` to `sys.path` when `../src/model.py` exists. If not, they import `model.py`/`data.py` from their own folder, so the folder also works stand-alone. All default input/output paths are relative to the script folder, so you can launch the scripts from any working directory.

## Quick start (step by step)

Run these from the repository root. Python ≥ 3.10 is required (tested with 3.13).

**1. Create and activate a virtual environment**

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
```

**2. Install the dependencies**

```bash
pip install numpy pandas scipy statsmodels networkx matplotlib
```

Tested with numpy 2.5, pandas 3.0, scipy 1.18, statsmodels 0.15, networkx 3.7, matplotlib 3.11.

**3. (Optional) Check that the fast simulation matches the original model**

```bash
python high_risk_analysis/verify.py
```

This should end with `ALL IDENTICAL`, after comparing 4 start locations × 5 seeds, every step and every S/I/R value.

**4. Run the simulations** (about 5 s)

```bash
python high_risk_analysis/run_batch.py
```

This writes `high_risk_analysis/results.csv` (38,000 rows).

**5. Run the analysis and create the plots** (about 10 s)

```bash
python high_risk_analysis/analyse.py
```

This writes the tables and the four PNG plots into `high_risk_analysis/`.

**6. (Optional) Run the two sensitivity analyses**

Without the random long-distance jumps, so only spread along graph edges remains:

```bash
python high_risk_analysis/run_batch.py --noise 0 --out high_risk_analysis/results_noise0.csv
python high_risk_analysis/analyse.py results_noise0.csv sensitivity_noise0/
```

With the calibrated 50 km edge threshold instead of the 75 km used in the main analysis:

```bash
python high_risk_analysis/run_batch.py --max-km 50 --out high_risk_analysis/sensitivity_50km/results.csv
python high_risk_analysis/analyse.py sensitivity_50km/results.csv sensitivity_50km/
python high_risk_analysis/run_batch.py --max-km 50 --noise 0 --out high_risk_analysis/sensitivity_50km/results_noise0.csv
python high_risk_analysis/analyse.py sensitivity_50km/results_noise0.csv sensitivity_50km/noise0/
```

`analyse.py` reads the edge threshold back from the `max_km` column of the CSV, so it always rebuilds the same graph the simulation used. In the runs without jumps the logit model is not estimable, because whole cells are exactly 0 (perfect separation). This is reported in `logit.txt` rather than raised as an error.

## Command-line options

| Script | Argument | Default | Meaning |
|---|---|---|---|
| `run_batch.py` | `--runs N` | `500` | runs per start location |
| | `--out PATH` | `high_risk_analysis/results.csv` | output CSV |
| | `--noise P` | from calibration (0.008) | override `random_noise_prob` (sensitivity analysis) |
| | `--max-km D` | `75` | edge threshold `max_connection_km` in km (the calibrated value is 50) |
| `analyse.py` | 1st positional | `results.csv` | input CSV (resolved relative to the script folder if not found) |
| | 2nd positional | *(script folder)* | output subfolder, e.g. `sensitivity_noise0/` |

## Outputs (generated, not versioned)

| File | Content |
|---|---|
| `results.csv` | one row per start × run × region: `start_id, start_name, run, seed, region_id, region_name, is_start, infected, first_step, max_I, final_I, final_R, final_affected` |
| `region_start_stats.csv` | per region × start: infection probability `p` with Wilson 95% CI, Kaplan-Meier quartiles of arrival time, observed quartiles, mean `max_I`, `final_R`, `final_affected` |
| `spearman_start_locations.csv` | Spearman rank correlation of regional infection probabilities between start locations |
| `logit.txt` | logistic regression `infected ~ region + start` (odds ratios, LR test for the region × start interaction) |
| `network_vs_risk.csv`, `network_correlation.csv` | network measures per region and their Spearman correlation with mean risk |
| `heatmap_infection_probability.png` | P(infected) per region × start location |
| `heatmap_severity.png` | mean affected share at the end (I+R) and mean peak I |
| `boxplot_arrival_time.png` | first infection step per region, one panel per start location |
| `network_vs_risk.png` | risk vs. weighted degree, betweenness and component size |
| `verify_output.txt`, `sensitivity_noise0/`, `sensitivity_50km/` | optional, from steps 3 and 6 |

## Methodology

- **Model**: `run_spatial_simulation` in mode *Two-Level (Cluster SIR + Graph)*, `n_steps = 40`. Parameters come from `calibrate_params_from_data(df)`, edges from `build_vineyard_graph(df, max_connection_km)`.
- **Edge threshold**: the main analysis uses **75 km** (40 edges), not the calibrated 50 km (24 edges). At 50 km the graph falls into five components and two of the four start locations have no edges at all, which makes those runs impossible to interpret: an outbreak there can only spread through the random long-distance jump, which hits every region regardless of the start. At 75 km there are two components, mainland Switzerland (16 regions) and Ticino (3, still cut off by the Alpine barrier). All other parameters stay at their calibrated values. The 50 km variant is kept as a sensitivity analysis.
- **Start locations** (single first outbreak, chosen for proximity to the border):
  Genève (id 9, FR), Bündner Herrschaft (18, AT/LI/IT), Basel-Landschaft & Fricktal (14, FR/DE), Sottoceneri (0, IT).
- **Runs**: 500 per start location. Run *r* uses `seed = 10000 + r` for every start location (common random numbers), so results are reproducible and paired across start locations.
- **Fast simulation**: `fast_model.py` repeats the simulation loop exactly, but skips building the per-step `history` DataFrame. Random draws and floating-point operations happen in the same order, so the results are bit-identical (`verify.py`).
- **Per run and region**: infected (I ≥ 0.01 at any step), first infection step, maximum I, final I and R.
- **Statistics** (the start region itself is excluded from all tests):
  - infection probability per region × start with Wilson 95% CI,
  - arrival time as median/IQR, plus Kaplan-Meier estimates that treat non-infected runs as censored at step 40,
  - Spearman rank correlation of the regional risk profiles between start locations,
  - logistic regression `infected ~ region + start` with an LR test against the full region × start interaction,
  - comparison with network measures (degree, weighted degree, betweenness, closeness, component size) and region attributes (vector suitability, area).

**Note on the network**: the 75 km threshold is a modelling choice, not a calibrated quantity, and it changes the results noticeably (at 50 km the mean risk per region ranges from 0.27 to 0.82, at 75 km from 0.33 to 0.90). Report both variants rather than the main analysis alone.

## Pushing only the scripts

The `.gitignore` in this folder excludes all generated outputs. If outputs were already committed, untrack them first (the files stay on disk):

```bash
git rm -r --cached high_risk_analysis
git add high_risk_analysis          # now respects .gitignore
git status                          # only scripts, README.md and .gitignore should be staged
git commit -m "high_risk_analysis: track scripts only"
```
