# F1 Lap Time & Tyre Degradation Model

Predict how fast a Formula 1 car will lap as its tyres wear out, and use the model
to compare one-stop vs two-stop pit strategies.

**Stack:** Python, FastF1, pandas, scikit-learn, matplotlib

## Project structure

```
notebooks/   exploration & modelling notebooks
src/         reusable code (data loading, features, model, strategy sim)
data/        processed lap datasets (git-ignored)
cache/       FastF1 download cache (git-ignored)
```

## Setup

```bash
python3.12 -m venv .venv   # Python 3.12 recommended
source .venv/bin/activate
pip install -r requirements.txt
```

## Roadmap

- [x] Step 0: Project setup
- [ ] Step 1: Load race sessions with FastF1 (laps, tyres, stints, weather)
- [ ] Step 2: Plot tyre strategies and lap times
- [ ] Step 3: Clean data (pit laps, safety car laps, outliers)
- [ ] Step 4: Feature engineering
- [ ] Step 5: Train & evaluate regression models
- [ ] Step 6: Simulate one-stop vs two-stop strategies
- [ ] Step 7: README results, plots, optional Streamlit app
