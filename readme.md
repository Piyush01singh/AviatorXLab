# AviatorXLab

A local research dashboard for checking whether past crash-game multipliers improve probability forecasts. It estimates the chance of reaching 1.5×, 2×, 3×, 5× and 10×. It cannot reliably identify the next outcome or place wagers. Training and inference run locally without a paid service, API key or GPU.

## Run the dashboard

Use Python 3.13 with a virtual environment. From the repository root on Windows, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -B run_app.py
```

On Linux or macOS activate with `source .venv/bin/activate`. Open [the dashboard](http://127.0.0.1:8000). The default site is served by FastAPI. The separate Streamlit `app.py` is a legacy viewer for older experiments.

- **Overview** shows the saved overnight session. Select a target and 25, 50 or 100 recent results. Export downloads the JSON report.
- **Models** compares the same 425 test rounds across methods. The highlighted row is the development choice. Review the combined archive before launching a separate training run.
- **Live** shows verified estimates during the waiting phase. Use sample replay for an offline demonstration. The observer, session controls, diagnostics and ledger summary are in this view.
- **Import** checks a local CSV with `round_id`, `timestamp` and `multiplier`. Use at least 51 rows. Recurrent models need 60 completed rounds to fill both lookback windows. Shorter imports show unavailable sequence estimates as dashes.

## Overnight evaluation

The 13–14 October 2026 UTC session `stake_session_1791929809_6fff1a7c` contains 851 recorded rounds. The replay excludes one round ID that also occurs in quarantine. Three other round IDs are absent from the sequence. Lags count observed rounds and missing outcomes are never filled in. The input is the JSONL log because the older CSV mirror stops two rounds early. The original logs remain unchanged.

The full historical ledger contains duplicate forecast IDs across sessions. The replay checks each record against the matching forecast and resolution hashes, model outputs, recording times and round identity. It excludes duplicate IDs within the chosen session. These checks establish internal consistency, not independent verification of the source.

The first 425 eligible rounds were used for development. The next 425 were used for testing, starting at round 8049969. Each threshold is scored equally. Lower Brier scores and log losses are better. The accuracy column shows the percentage of correct yes/no calls for 2× at a probability cutoff of 0.5.

| Method | Mean Brier score | 2× accuracy | Correct 2× calls |
| --- | ---: | ---: | ---: |
| Previous MLP | 0.18390 | 48.9% | 208 |
| Fixed baseline | 0.18320 | 51.5% | 219 |
| XGBoost refit | 0.18295 | 52.0% | 221 |

The baseline uses the project's original assumption of 0.97 divided by each multiplier. At 2× it always estimates 48.5% and predicts below 2× for every round. It has no round-by-round discrimination. A development candidate needs lower log loss and a Brier gain greater than three standard errors to replace it in this report. None passed.

The six refits were explored after inspecting the original comparison. They trained on development data only. After 50 warm-up rows, 300 examples were available for fitting and 75 for early stopping. The recurrent models use ten additional rows for sequence history. The new loss leaves outcomes unweighted to preserve probability interpretation. The fitted blend also uses development data only. The expanding estimates update after each resolved round.

The exploratory XGBoost refit improved the mean Brier score versus the baseline by 0.00025. Its paired 95% block bootstrap interval spans −0.00029 to +0.00080. These are individual, unadjusted intervals from 5,000 resamples with ten-round blocks. The two extra correct calls do not establish an advantage. Test the frozen candidates on a new session before drawing conclusions.

The fixed baseline remains the headline estimate. The comparison models in `models/` include the new XGBoost, LSTM and GRU checkpoints. The other three are the previous comparison models. The report distinguishes recorded forecasts from refits. The stored ensemble weights predate the refits and are for comparison only.

## Reproduce and test

```bash
python -B -m src.evaluation.stake --refit
python -B -m pytest -q
```

The replay writes [the session report](results/reports/stake_replay.json) without replacing active models. Omit `--refit` for a faster replay that omits the six exploratory fits. Use `--export-dir scratch/refits` with `--refit` to stage the three comparison model types. For a different session, supply `--session SESSION_ID --output scratch/other-session.json`. The replay needs at least 200 verified rows, or 600 for refitting.

The separate overnight training workflow uses the combined historical archive and eligible session records. It fits preprocessing on earlier rows, selects one candidate on validation data and tests that candidate against the fixed baseline on the final block. It retains a non-baseline incumbent when a paired comparison with it is unavailable. Training and rollback change local model files. The test suite uses temporary copies to keep test events and checkpoints out of the real collection.
