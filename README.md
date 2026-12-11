# F1 Lap Time & Tyre Degradation Model

Predict how fast a Formula 1 car will lap as its tyres wear out, and use the model
to compare one-stop vs two-stop pit strategies.

**Stack:** Python, OpenF1 API, pandas, scikit-learn, matplotlib

## Project structure

```
notebooks/   exploration & modelling notebooks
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

## Roadmap

- [x] Step 0: Project setup
- [x] Step 1: Load race laps from OpenF1 (laps, tyres, stints, pit & SC flags, weather)
- [ ] Step 2: Plot tyre strategies and lap times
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
