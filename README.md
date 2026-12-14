# F1 Lap Time & Tyre Degradation Model

Predicts how fast a Formula 1 car will lap as its tyres wear out — the question
every pit wall answers live — and uses the model to compare one-stop and two-stop
pit strategies. Built on **37,696 clean laps from 41 races** of real
2023–24 timing data.

**Stack:** Python 3.12 · pandas · scikit-learn · matplotlib · [OpenF1 API](https://openf1.org)

## Results at a glance

- **Lap-time model:** predicts lap times on races it has never seen to within
  **0.43 s per lap** (mean absolute error), **46% better than the
  baseline**; trained on 2023 and tested on 2024 it scores 0.45 s.
- **Tyre wear, separated from fuel burn-off:** Soft **+0.067 s/lap**, Medium
  **+0.041**, Hard **+0.037**; a full fuel tank costs **+3.3 s/lap**. Bahrain
  wears Hards about 3× faster than the average circuit.
- **Strategy simulator:** tries every legal one- and two-stop plan for a race
  (~17,000 for Bahrain) in a few seconds. Backtested on all 21 dry 2024
  races, it rates the winner's actual strategy a median **1.8 s** off its
  optimum over a whole race.
- **94 unit tests**, and the full pipeline reruns from cached data in ~25 s,
  reproducing every number and chart in this README.

![Predicted tyre degradation by compound](figures/06_predicted_degradation.png)

## How it works

```
OpenF1 API ──► src/data.py ──► src/clean.py ──► src/features.py ──► src/model.py ──► src/strategy.py
 laps, tyres,    50,975 laps     37,696 clean     fuel, tyre age,     lap-time model    best 1- vs 2-stop
 pit stops,      46 races        laps, 41 dry     compound, temp,     (fixed effects    plan for a race,
 weather,                        races            circuit             + boosting)       2024 backtest
 results
```

## Quick start

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m src.data --seasons 2023 2024           # download (cached in cache/), ~5 min first time
python -m src.clean                              # -> data/clean_laps.parquet
python -m src.features                           # -> data/features.parquet
python -m src.model                              # -> models/, figures 05-06
python -m src.strategy --year 2024 --gp Sakhir   # one race, figures 07-08
python -m src.strategy --year 2024 --backtest    # every dry 2024 race

python -m unittest discover -s tests -t . -v     # 94 tests
```

Exploration charts: [`notebooks/01_explore.ipynb`](notebooks/01_explore.ipynb).

## Key decisions and pitfalls

Things that went wrong on the way, and how they were caught — each is covered
by a test.

1. **Fuel hides tyre wear.** Raw lap times barely rise with tyre age because the
   car gets ~1.5 kg lighter every lap. The model includes fuel load
   (`1 − lap / total laps`) to separate the two.
2. **Centring only the target biases the fit.** Lap time is measured relative to
   each driver's race average, but that average depends on their own strategy.
   On synthetic races with a known 3.0 s fuel effect, the naive fit said 4.3 s; a
   fixed-effects fit (centring the features too) recovers 3.03 s.
3. **Standard outlier rules delete real data.** "107% of the fastest lap"
   removed 2,435 normal heavy-fuel laps, and a straight-line outlier fit removed
   the tyre "cliff" at the end of long stints. Both were replaced (race median,
   rolling 5-lap median) after checking real stints.
4. **One wear rate doesn't fit every circuit.** The simulator kept recommending
   too few stops at high-wear tracks. A per-circuit wear term, ridge-shrunk and
   tuned by cross-validation, fixed part of it.
5. **No leakage.** Every score is on races the model never saw (split by race,
   never by lap), and the simulator's model is retrained without the race it
   simulates.

## 1 · Data

Lap timing, stints, pit stops, race-control messages, weather and official
results from the free [OpenF1 API](https://openf1.org) (no login, data from 2023
on). FastF1 was the original plan, but F1's live-timing server now requires an
F1 TV account. Raw responses are cached, so reruns don't download again.

![Tyre strategy, Bahrain 2024](figures/01_tyre_strategy_bahrain_2024.png)

## 2 · Exploration

![Lap times, Bahrain 2024](figures/02_lap_times_bahrain_2024.png)

Within a stint, raw lap times change by a median of only +0.04 s/lap on Softs,
+0.01 on Mediums and ~0 on Hards: tyre wear and fuel burn-off nearly cancel.

![Degradation by compound](figures/03_degradation_by_compound.png)

## 3 · Cleaning

Rules run in order, and each reports what it removed:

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

## 4 · Features

**Target:** lap time minus the driver's average lap in that race, so car, driver
and circuit speed cancel out.

| Feature | Meaning |
|---|---|
| `IsSoft` / `IsMedium` / `IsHard` | tyre compound |
| `TyreLife`, `TyreLife_<compound>` | tyre age, and a wear rate per compound |
| `FuelLoad` | `1 − lap / total laps`: 1 = full tank, 0 = empty |
| `TrackTemp`, `TrackTempDelta` | track temperature, and its change within the race |
| circuit, per-circuit wear | 24 circuits |

## 5 · Model

| Model | What it is | MAE, 5-fold by race | MAE, 2023 → 2024 | R² |
|---|---|---:|---:|---:|
| Baseline | every lap at the driver's average pace | 0.804 s | 0.820 s | 0.00 |
| Linear | fixed effects: fuel + wear per compound + temperature | 0.457 s (-43%) | 0.462 s | 0.61 |
| Linear + circuit wear | + ridge-shrunk wear rate per circuit | 0.446 s (-45%) | 0.456 s | 0.62 |
| **Linear + boosted trees** | + `HistGradientBoostingRegressor` on the residuals | **0.433 s (-46%)** | **0.451 s** | **0.64** |

![Model comparison](figures/05_model_comparison.png)

| What the linear model learned | Estimate |
|---|---|
| Full fuel tank vs empty | +3.3 s per lap |
| Soft / Medium / Hard wear | +0.067 / +0.041 / +0.037 s per lap of tyre age |
| Soft vs Hard on new tyres | 0.31 s faster |
| Track temperature (within a race) | +0.03 s per °C |

The boosted model adds what a straight line can't: new tyres lose ~0.2 s over
their first 3 laps, then wear more slowly.

## 6 · Strategy simulator

For a race, every legal plan is tried — one stop (two different compounds) and
two stops (at least two compounds), at every pit lap, each stint between 5 laps
and the tyre age 99% of real laps fall under. Race time = predicted lap times +
stops × pit loss, where pit loss is measured from the race itself (pit-in +
pit-out lap minus two normal laps: 18–30 s across circuits).

**Bahrain 2024:** the best one-stop (Hard 33 → Soft 24) and best two-stop are
only 1.5 s apart over 57 laps; Verstappen's winning Soft → Hard → Soft is rated
1.6 s off the best.

![Race trace, Bahrain 2024](figures/07_strategy_trace_2024_sakhir.png)

![One-stop pit window, Bahrain 2024](figures/08_one_stop_pit_window_2024_sakhir.png)

**Backtest, all 21 dry 2024 races** (winners from the official results):

| Race | Model prefers | Margin | Winner | Winner's plan vs model's best | SC/VSC laps | Same stops |
|---|---|---:|---|---:|---:|:---:|
| Sakhir | 1-stop | 1.5 s | VER 2-stop | +1.6 s | 0 | ✗ |
| Jeddah | 1-stop | 13.6 s | VER 1-stop | +6.3 s | 3 | ✓ |
| Melbourne | 1-stop | 11.4 s | SAI 2-stop | +14.8 s | 2 | ✗ |
| Suzuka | 1-stop | 3.9 s | VER 2-stop | — | 2 | ✗ |
| Shanghai | 1-stop | 8.9 s | VER 2-stop | +18.4 s | 10 | ✗ |
| Miami | 1-stop | 10.2 s | NOR 1-stop | +0.0 s | 6 | ✓ |
| Imola | 1-stop | 12.1 s | VER 1-stop | +1.9 s | 0 | ✓ |
| Monaco | 2-stop | 6.3 s | LEC 0-stop | — | 1 | ✗ |
| Barcelona | 1-stop | 9.1 s | VER 2-stop | +11.1 s | 0 | ✗ |
| Spielberg | 2-stop | 3.1 s | RUS 2-stop | +0.7 s | 1 | ✓ |
| Budapest | 2-stop | 1.8 s | PIA 2-stop | +1.7 s | 0 | ✓ |
| Spa-Francorchamps | 1-stop | 2.9 s | HAM 2-stop | +6.4 s | 0 | ✗ |
| Zandvoort | 1-stop | 4.2 s | NOR 1-stop | +2.1 s | 0 | ✓ |
| Monza | 1-stop | 9.6 s | LEC 1-stop | +8.7 s | 0 | ✓ |
| Baku | 1-stop | 15.8 s | PIA 1-stop | +1.7 s | 0 | ✓ |
| Marina Bay | 1-stop | 11.2 s | NOR 1-stop | +0.4 s | 0 | ✓ |
| Austin | 1-stop | 3.7 s | LEC 1-stop | +0.9 s | 3 | ✓ |
| Mexico City | 2-stop | 0.1 s | SAI 1-stop | +0.6 s | 6 | ✗ |
| Las Vegas | 1-stop | 15.9 s | RUS 2-stop | +17.0 s | 0 | ✗ |
| Lusail | 1-stop | 11.0 s | VER 1-stop | — | 12 | ✓ |
| Yas Island | 1-stop | 7.3 s | NOR 1-stop | +0.2 s | 2 | ✓ |

The model picks the winner's number of stops in **12 of 21 races**
(6 of 10 without a safety car) and rates the winner's plan a median
**1.8 s** off its optimum. "—" means the winner's plan can't be compared,
because tyres were changed under a red flag (Suzuka, Monaco) or stints don't
match stops (Lusail). Where the model misses, it mostly prefers one stop where
winners stopped twice (Bahrain, Melbourne, Barcelona, Las Vegas): it still
underestimates wear at the highest-degradation races.

## Limitations

- **No safety cars, traffic or track position** in the simulator; a cheap stop
  under a safety car changes the answer (Shanghai, Lusail).
- Every simulated stint starts on new tyres, with the same base pace for every plan.
- Fuel burn is linear in laps; Pirelli's compound allocation (C1–C5) differs by
  race but the data only says Soft/Medium/Hard.
- Dry races only; 7 of 24 circuits appear in just one season.

## Project structure

```
src/data.py        OpenF1 download + cache: laps, stints, pits, weather, results
src/clean.py       11 ordered cleaning rules with a per-rule report
src/features.py    target, features, fixed-effects separation check
src/model.py       baseline, linear, linear + circuit wear, boosted; race-based CV
src/strategy.py    plan search, pit loss, race trace, 2024 backtest
src/plots.py       charts (colour-blind-checked compound colours)
tests/             94 unit tests: fake API, synthetic races with known answers, real-data checks
notebooks/         exploration notebook
figures/           every chart in this README
models/            metrics.json, strategy_backtest_2024.csv (trained model is git-ignored)
```

Compound colours: Soft red, Medium gold, Hard blue (F1 uses white, which
disappears on a white page), Intermediate green, Wet purple.

Data: [OpenF1](https://openf1.org), an unofficial, free API. Not affiliated with
Formula 1.
