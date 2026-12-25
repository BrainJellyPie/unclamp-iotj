# UNCLAMP

Label-free estimation of behind-the-meter (BTM) photovoltaic (PV) generation from smart-meter net load in regions
where some or all homes have batteries. A battery under self-consumption control holds the net load near zero for
hours (a *clamp*). UNCLAMP detects battery homes, decodes the daily battery phase from the net load, turns every
interval into an exact observation, a one-sided constraint, or an excluded interval, and fits a regional clear-sky
model with home-specific orientation weights and load profiles. It uses no PV measurements and no battery
specifications.

This repository contains the code that prepares the data and runs all experiments. It contains no data and no results.

## Contents

| File | Purpose |
|---|---|
| `prep_data.py` | Builds the region arrays `data/*.npz` from the downloaded source files |
| `common.py` | Region loading, clear-sky and plane-of-array basis, battery simulation, metrics |
| `method.py` | UNCLAMP (battery detection, phase decoding, regional solar and load model, estimation) |
| `baselines.py` | Label-free baselines, Neighbor PV, and supervised models |
| `run_all_btm_experiments.py` | Experiment driver |
| `reference.py` | Objective of the estimation step and the reference updates with proved convergence |
| `analyses.py` | Validation of the decoded types, convergence, starting values, and conditions of use |
| `run_all.sh` | Runs data preparation and every experiment in sequence |
| `tuning/` | Hyper-parameter selection on the NextGen development homes |
| `scripts/download_data.sh` | Downloads the NextGen and Cyprus source files |

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Data

All data sets are public. Place the source files under `raw/` (or set `UNCLAMP_RAW_DIR`):

```
raw/
  nextgen/<k>-id_<id>.csv           NextGen energy storage trial, ACT, Australia, 2018, 5 min
  cyprus/cyprus20.xlsx              energy community of 20 prosumers in Cyprus, 2016, 30 min
  ukpv/metadata.csv                 UK PV data set, system metadata
  ukpv/bad_data.csv                 UK PV data set, periods of bad data
  ukpv/2013_<MM>.parquet            UK PV data set, 30_minutely/year=2013/month=<MM>/data.parquet
  lcl/lcl0.parquet                  Low Carbon London household loads, half-hourly
```

| Region | Source |
|---|---|
| NextGen (ACT) | https://doi.org/10.5281/zenodo.14885589 |
| Cyprus | https://doi.org/10.5281/zenodo.23043383 |
| UK PV (Great Britain) | https://doi.org/10.57967/hf/0878 (gated data set on Hugging Face, `openclimatefix/uk_pv`) |
| Low Carbon London | https://doi.org/10.5255/UKDA-SN-7857-1 |

`scripts/download_data.sh` fetches the NextGen and Cyprus files. The UK PV files require a Hugging Face access token.
The Low Carbon London loads are read from a Parquet file with one row per household and the columns `item_id`,
`start` (format `%Y-%m-%d %H-%M-%S`), `freq`, and `target` (half-hourly energy in kWh), which is the common
time-series layout of the London smart-meter series on Hugging Face.

```bash
bash scripts/download_data.sh
python prep_data.py            # writes data/nextgen{5,15,30,60}.npz, data/cyprus30.npz, data/uk30.npz
```

## Running the experiments

```bash
bash run_all.sh
```

or one experiment at a time, optionally split over several processes:

```bash
python run_all_btm_experiments.py main            # 4 settings x 5 adoption levels (5 scenarios at 25%, 50%, 75%)
python run_all_btm_experiments.py main 0 4        # worker 0 of 4 (start workers 0..3)
```

| Experiment | Content |
|---|---|
| `main` | All label-free methods and Neighbor PV in every setting and adoption level |
| `supervised` | LightGBM and Seq2Point with in-region labels (3-fold over homes) and with cross-region transfer |
| `ablation` | Reduced variants of UNCLAMP |
| `region_size` | Number of homes in the region |
| `history` | Length of the smart-meter history |
| `battery_size` | Scaling of the simulated battery capacities |
| `controller` | Backup reserve, off-peak grid charging, aggregator events, and export limit |
| `resolution` | Metering intervals of 5, 15, 30, and 60 min |
| `examples` | Full estimates and decoded phases on NextGen with measured batteries, and detection scores |

Every task writes one JSON file to `results/<experiment>/`, and finished tasks are skipped, so runs can be resumed.
Clear-sky profiles, simulated batteries, and the per-home convex baselines are cached in `cache/`.

### Validation and convergence analyses

```bash
python analyses.py phases                         # act-real, act-sim, and cyprus at 100% adoption
python analyses.py updates cyprus                 # one setting
```

| Analysis | Content |
|---|---|
| `phases` | Battery operation, battery energy, state of charge, and validity of the one-sided constraints in each decoded type |
| `corrected` | NMAE with decoded types corrected by the battery power |
| `quantiles` | Validity of the constraints and NMAE for different quantiles of the night load |
| `updates` | Effect of each approximation in the updates, and objective and NMAE along the iterations for UNCLAMP and the reference updates |
| `starts` | Dependence on the starting values |
| `conditions` | Full-charge test for smaller PV systems, and both load losses with London loads |

Each analysis writes one JSON file per setting to `results/analyses/`.

### Names used in the code

| Code | Name | | Code | Setting |
|---|---|---|---|---|
| `Ours` | UNCLAMP | | `ng-real` | ACT real (measured batteries) |
| `PH` | Per-home CS | | `ng-sim` | ACT sim (simulated batteries) |
| `LR` | Shared LR | | `cyp-sim` | Cyprus |
| `LRM` | Masked LR | | `uk-sim` | GB |
| `CSSS` | Contextually supervised source separation | | | |
| `OSD` | Optimal signal decomposition | | | |
| `PRX` | Neighbor PV | | | |
| `LGBM`, `S2P` | LightGBM, Seq2Point | | | |

## Hyper-parameter selection

All settings of UNCLAMP and of the low-rank and Neighbor PV baselines are selected on the even-indexed NextGen homes.
The other NextGen homes, Cyprus, and Great Britain are not used for tuning. The selected values are the defaults in
`method.DEFAULT` and `baselines.py`.

```bash
python tuning/tune_unclamp.py '[{"tau_q": 0.3}, {"tau_q": 0.4}]' tune_unclamp.json
python tuning/tune_baselines.py 2 tune_baselines.json
```
