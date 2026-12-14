# F1 Lap Time & Tyre Degradation Model

Predict how fast a Formula 1 car will lap as its tyres wear out, and use the model
to compare one-stop vs two-stop pit strategies.

**Stack:** Python, OpenF1 API, pandas, scikit-learn, matplotlib

## Project structure

```
notebooks/   exploration & modelling notebooks
figures/     charts used in this README
models/      trained model (git-ignored) + metrics.json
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

## Cleaning (Step 3)

```bash
python -m src.clean    # data/all_laps.parquet -> data/clean_laps.parquet
```

Rules run in order; each one's effect is reported so nothing disappears silently.

| Rule | Laps removed | % of raw |
|---|---:|---:|
| Missing lap time | 71 | 0.1 |
| Wet race (Intermediate/Wet tyres used) | 6,211 | 12.2 |
| Lap 1 (standing start) | 753 | 1.5 |
| Pit-in lap | 1,226 | 2.4 |
| Pit-out lap (incl. red-flag restarts) | 1,420 | 2.8 |
| Safety Car / VSC / red flag | 1,401 | 2.7 |
| First lap after a Safety Car | 598 | 1.2 |
| > 105% of the race's median lap | 318 | 0.6 |
| Spike vs. neighbouring laps in the stint | 1,281 | 2.5 |
| **Clean laps kept** | **37,696 of 50,975** | **73.9** |

Two design choices, both checked against real stints:

- **Slow laps are judged against the race median, not 107% of the fastest lap.**
  The fastest lap is usually a late push on new Softs; 107% of it removed 2,435
  normal heavy-fuel laps the model needs.
- **Outliers are judged against a rolling 5-lap median, not a straight line.**
  A straight-line fit flagged the real tyre "cliff" at the end of long stints as
  outliers, which would hide exactly the wear we want to measure.

## Features (Step 4)

```bash
python -m src.features   # data/clean_laps.parquet -> data/features.parquet
```

**Target:** `LapDelta` = lap time minus the driver's average lap in that race, so
car, driver and circuit speed cancel out and the model learns only what tyres,
fuel and temperature do.

| Feature | Meaning |
|---|---|
| `IsSoft` / `IsMedium` / `IsHard` | tyre compound |
| `TyreLife`, `TyreLife_<compound>` | tyre age, and a separate wear rate per compound |
| `FuelLoad` | `1 − lap / total laps`: 1 = full tank, 0 = empty (comparable across race lengths) |
| `TrackTemp`, `TrackTempDelta` | track temperature, and its change from the race average |
| `Circuit_<name>` | one column per circuit (24) |

**Pitfall found and fixed:** subtracting each driver's average (or median) lap
is not enough, because that average depends on their own strategy. On synthetic
races with a known 3.0 s fuel effect it estimated 3.8 s (4.3 s with the median).
Centring the features within each driver-race as well (a fixed-effects fit)
recovers 3.03 s. The tests lock this in.

**Separation check** (fixed-effects linear fit on the real data):

| Effect | Estimate |
|---|---|
| Full fuel tank vs empty | +3.4 s per lap (≈ 0.06 s per lap of fuel carried) |
| Soft wear | +0.066 s per lap of tyre age |
| Medium wear | +0.041 s per lap of tyre age |
| Hard wear | +0.037 s per lap of tyre age |

Tyre age and fuel load are only moderately correlated (−0.51), because drivers
pit on different laps, which is what lets the model tell them apart.

## Model (Step 5)

```bash
python -m src.model   # data/features.parquet -> models/lap_model.joblib, models/metrics.json
```

| Model | What it is |
|---|---|
| Baseline | every lap at the driver's race-average pace |
| Linear | fixed-effects regression: fuel load + a wear rate per compound + track temperature |
| Linear + circuit wear | adds an extra wear rate per circuit, ridge-shrunk towards the average (strength picked by cross-validation) |
| Linear + boosted trees | linear + circuit wear, plus gradient boosting (scikit-learn `HistGradientBoostingRegressor`) on what the lines miss: tyre cliffs, temperature effects |

Scored only on races the model never saw. Predictions are centred per driver-race
like the target, so the score measures how lap time *changes* through a race.

| Model | MAE, 5-fold by race | MAE, train 2023 → test 2024 | R² (5-fold) |
|---|---:|---:|---:|
| Baseline | 0.804 s | 0.820 s | 0.00 |
| Linear | 0.457 s (−43%) | 0.462 s (−44%) | 0.61 |
| Linear + circuit wear | 0.446 s (−45%) | 0.456 s (−44%) | 0.62 |
| **Linear + boosted** | **0.433 s (−46%)** | **0.451 s (−45%)** | **0.64** |

**Circuits differ a lot.** Fitted on its own, Bahrain wears Hards at ~0.11 s/lap,
three times the 0.037 average; Jeddah and Silverstone are far gentler. The
per-circuit term captures this (shrunk, so circuits with little data stay near
the average). It was added after the strategy simulator (Step 6) kept
recommending too few stops at high-wear tracks.

![Model comparison](figures/05_model_comparison.png)

![Predicted degradation](figures/06_predicted_degradation.png)

**What the model learned** (linear coefficients, all 41 races):

| Effect | Estimate |
|---|---|
| Full fuel tank vs empty | +3.3 s per lap |
| Soft wear | +0.067 s per lap of tyre age |
| Medium wear | +0.041 s per lap |
| Hard wear | +0.037 s per lap |
| Soft vs Hard on new tyres | 0.31 s faster |
| Track temperature (within a race) | +0.03 s per °C |

The boosted model adds what a straight line can't: new tyres lose ~0.2 s over
their first 3 laps, then wear more slowly. Curves stop where 95% of each
compound's laps end, so nothing is extrapolated past the data.

**Limitations:** no traffic or dirty-air effect; fuel is modelled as linear in
laps remaining; Pirelli's compound choice (C1–C5) differs by race but the data
only says Soft/Medium/Hard; 7 of 24 circuits appear in only one season.

## Strategy simulator (Step 6)

```bash
python -m src.strategy --year 2024 --gp Sakhir     # one race, with charts
python -m src.strategy --year 2024 --backtest      # every dry 2024 race vs the real winner
```

For a race, the simulator tries every legal plan: one stop (two different
compounds) and two stops (at least two compounds), at every pit lap, with each
stint between 5 laps and the tyre age 99% of real laps fall under. Race time =
predicted lap times + stops × pit loss.

- **Lap times** come from the boosted model trained on every race *except* the
  one being simulated, so its advice is not fitted to the answer.
- **Pit loss** is measured from the race itself: pit-in lap + pit-out lap minus
  two normal laps, median over green-flag stops (18–30 s across circuits;
  25.1 s at Bahrain 2024).

**Bahrain 2024:** the best one-stop (Hard 33 → Soft 24) and the best two-stop
are only 1.5 s apart over 57 laps, and Verstappen's actual Soft → Hard → Soft
plan is rated 1.6 s off the best: within the model's uncertainty.

![Race trace, Bahrain 2024](figures/07_strategy_trace_2024_sakhir.png)

![One-stop pit window, Bahrain 2024](figures/08_one_stop_pit_window_2024_sakhir.png)

**Backtest on all 21 dry 2024 races** (model's preferred stop count vs the winner's):

| Race | Model | Margin | Winner | Winner's plan vs model's best | SC/VSC laps | Match |
|---|---|---:|---|---:|---:|:---:|
| Sakhir | 1-stop | 1.5 s | VER 2-stop | +1.6 s | 0 | ✗ |
| Jeddah | 1-stop | 13.6 s | VER 1-stop | +6.3 s | 3 | ✓ |
| Melbourne | 1-stop | 11.4 s | SAI 2-stop | +14.8 s | 2 | ✗ |
| Suzuka | 1-stop | 3.9 s | VER 2-stop | — | 2 | ✗ |
| Shanghai | 1-stop | 8.9 s | VER 2-stop | +18.4 s | 10 | ✗ |
| Miami | 1-stop | 10.2 s | NOR 1-stop | +0.0 s | 6 | ✓ |
| Imola | 1-stop | 12.1 s | VER 1-stop | +1.9 s | 0 | ✓ |
| Monaco | 2-stop | 6.3 s | HAM 1-stop | +11.7 s | 1 | ✗ |
| Barcelona | 1-stop | 9.1 s | VER 2-stop | +11.1 s | 0 | ✗ |
| Spielberg | 2-stop | 3.1 s | RUS 2-stop | +0.7 s | 1 | ✓ |
| Budapest | 2-stop | 1.8 s | PIA 2-stop | +1.7 s | 0 | ✓ |
| Spa-Francorchamps | 1-stop | 2.9 s | RUS 1-stop | +10.1 s | 0 | ✓ |
| Zandvoort | 1-stop | 4.2 s | NOR 1-stop | +2.1 s | 0 | ✓ |
| Monza | 1-stop | 9.6 s | LEC 1-stop | +8.7 s | 0 | ✓ |
| Baku | 1-stop | 15.8 s | PIA 1-stop | +1.7 s | 0 | ✓ |
| Marina Bay | 1-stop | 11.2 s | NOR 1-stop | +0.4 s | 0 | ✓ |
| Austin | 1-stop | 3.7 s | LEC 1-stop | +0.9 s | 3 | ✓ |
| Mexico City | 2-stop | 0.1 s | SAI 1-stop | +0.6 s | 6 | ✗ |
| Las Vegas | 1-stop | 15.9 s | RUS 2-stop | +17.0 s | 0 | ✗ |
| Lusail | 1-stop | 11.0 s | VER 1-stop | — | 12 | ✓ |
| Yas Island | 1-stop | 7.3 s | NOR 1-stop | +0.2 s | 2 | ✓ |

The model matches the winner's stop count in **13 of 21 races**
(7 of 10 without a safety car), and rates the winner's actual plan a
median **1.9 s** off its best. Where it misses, it mostly picks
one stop where winners stopped twice (Bahrain, Melbourne, Barcelona, Las Vegas):
the model still underestimates wear at high-degradation races.

**Limitations of the simulator:** no safety cars (a cheap stop under a safety car
changes the answer, as in Shanghai and Lusail), no traffic or track position,
every stint on new tyres, the same base pace for every plan. "Winner" is
reconstructed from lap times; after a red flag that can be wrong (Monaco 2024
shows Hamilton; Leclerc won). Official results would fix this.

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
- [x] Step 3: Clean data (pit laps, safety car laps, outliers)
- [x] Step 4: Feature engineering
- [x] Step 5: Train & evaluate regression models
- [x] Step 6: Simulate one-stop vs two-stop strategies
- [ ] Step 7: README results, plots, optional Streamlit app

## Data

Lap timing comes from the free [OpenF1 API](https://openf1.org) (no login, data from 2023 on).
FastF1 was the original plan, but F1's live-timing server now requires an F1 TV account.

```bash
python -m src.data --seasons 2023 2024        # all 46 races -> data/all_laps.parquet (~51k laps)
python -m src.data --year 2024 --gp Bahrain   # one race   -> data/2024_bahrain_R.parquet
```
