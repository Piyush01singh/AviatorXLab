# AviatorXLab

AviatorXLab is a local dashboard that tests whether past crash-game results can help predict the next round. It estimates the chance of reaching 1.5×, 2×, 3×, 5× and 10×. It runs on a CPU without paid services or API keys.

## Latest 2× results

The overnight Stake session recorded 851 rounds. One failed the data checks. We used the first 425 valid rounds for development and the next 425 to check whether each round reached 2×.

| Method | Correct calls | Accuracy |
| --- | ---: | ---: |
| Fixed baseline (always below 2×) | 219 of 425 | 51.5% |
| XGBoost | 221 of 425 | 52.0% |
| Histogram gradient boosting | 224 of 425 | 52.7% |

**The dashboard still uses the fixed baseline.** The best model got five more calls right, but its probability estimates had more error. We also reused the same test rounds to compare models. These results do not show a reliable advantage on new rounds.

The **Models** page tracks a separate test of XGBoost against the baseline. It counts only verified forecasts made before each new Stake round with the same saved XGBoost model. Scores stay hidden until 10,000 rounds qualify. Retraining with different model files stops new forecasts from counting toward this test.

[Read the test plan](results/reports/two_x_protocol.md) · [View the overnight results](results/reports/stake_replay.json) · [Compare all six sites](results/reports/two_x.json)

## Run the dashboard

Use Python 3.13. From the project folder, run these commands in Windows PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python run_app.py
```

On macOS or Linux, use `source .venv/bin/activate` for the second step.

Open [the dashboard](http://127.0.0.1:8000). If port 8000 is busy, run `python run_app.py --port 8001` and open [port 8001](http://127.0.0.1:8001).

## Explore the dashboard

- **Overview** shows the saved Stake session. Choose a multiplier to see how often rounds reached it.
- **Models** compares forecasts by site and tracks the new Stake test. You can also review training data and retrain models locally.
- **Live** lets you try a sample replay or connect the browser observer to collect new rounds. Sample rounds do not count toward the new test.
- **Import** checks a CSV with `round_id`, `timestamp` and `multiplier` columns. Use at least 51 rows, or 60 for all models.

## Rebuild reports and run tests

The first two commands overwrite the saved reports. They leave the active models unchanged.

```bash
python -m src.evaluation.stake --refit
python -m src.evaluation.two_x
python -m pytest -q
```
