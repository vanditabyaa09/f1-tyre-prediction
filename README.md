# F1 Lap Time & Tyre Degradation Model

Predict how fast a Formula 1 car will lap as its tyres wear out, and use the model
to compare one-stop vs two-stop pit strategies.

**Stack:** Python, OpenF1 API, pandas, scikit-learn, matplotlib

## Project structure

```
notebooks/   exploration & modelling notebooks
figures/     charts used in this README
tests/       unit tests (python -m unittest discover -s tests -t .)
src/         reusable code (data loading, features, model, strategy sim)
data/        processed lap datasets (git-ignored)
cache/       OpenF1 API response cache (git-ignored)
```

## Setup

```bash
python3.12 -m venv .venv   # Python 3.12 recommended
source .venv/bin/activate
pip install -r requirements.txt
```

## Exploration (Step 2)

From 50,975 laps across 46 races (41 dry) — see [`notebooks/01_explore.ipynb`](notebooks/01_explore.ipynb).

![Tyre strategy, Bahrain 2024](figures/01_tyre_strategy_bahrain_2024.png)

![Lap times, Bahrain 2024](figures/02_lap_times_bahrain_2024.png)

**Key finding:** raw lap times barely rise with tyre age, because the car burns
~1.5 kg of fuel per lap at the same time. Within a stint, lap times change by a
median of only +0.04 s/lap on Softs, +0.01 on Mediums and ~0 on Hards. The model
therefore needs fuel load (lap number) as well as tyre age to separate the two.

![Degradation by compound](figures/03_degradation_by_compound.png)

![Stint slopes](figures/04_stint_slopes.png)

Compound colours: Soft red, Medium gold, Hard blue (not F1's white, so it shows on
a white background), Intermediate green, Wet purple.

## Tests

```bash
python -m unittest discover -s tests -t . -v
```

The data loader is tested against fake API responses (tyre age, pit and
safety-car flags, weather matching); the plots against a synthetic race with a
known degradation rate; plus sanity checks on the downloaded dataset.

## Roadmap

- [x] Step 0: Project setup
- [x] Step 1: Load race laps from OpenF1 (laps, tyres, stints, pit & SC flags, weather)
- [x] Step 2: Plot tyre strategies and lap times
- [ ] Step 3: Clean data (pit laps, safety car laps, outliers)
- [ ] Step 4: Feature engineering
- [ ] Step 5: Train & evaluate regression models
- [ ] Step 6: Simulate one-stop vs two-stop strategies
- [ ] Step 7: README results, plots, optional Streamlit app

## Data

Lap timing comes from the free [OpenF1 API](https://openf1.org) (no login, data from 2023 on).
FastF1 was the original plan, but F1's live-timing server now requires an F1 TV account.

```bash
python -m src.data --seasons 2023 2024        # all 46 races -> data/all_laps.parquet (~51k laps)
python -m src.data --year 2024 --gp Bahrain   # one race   -> data/2024_bahrain_R.parquet
```
