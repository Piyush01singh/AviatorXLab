# Can previous outcomes predict 2×?

## Evidence before the follow-up experiment

[Stake's Aviator description](https://stake.com/id/casino/games/spribe-aviator) describes random generation at round start. [Spribe](https://spribe.co/games/aviator) publishes a 97% theoretical return. Neither supplies a pre-round predictor. The lab's 48.5% estimate is an assumption derived from 0.97 / 2. A payout percentage alone does not prove a particular distribution or independence.

The previous XGBoost refit made 221 correct calls in 425 trials. Always calling below 2× made 219. A simple independent-binomial 95% interval for 221/425 is 47.1% to 56.8%, before considering selection. [Cawley and Talbot](https://jmlr.org/papers/volume11/cawley10a/cawley10a.pdf) explain how choosing a model based on noisy scores biases reported performance. The Stake test block has already been inspected. This follow-up is exploratory.

The existing objective averages five thresholds. A model can reduce that loss while making worse 2× calls. Switching to an easier threshold or skipping difficult rounds would also change the question. The archived 22bet hit rate is 51.7%, while four other archives are near 48.5%. Some archive timestamps are less than a second apart, suggesting batched collection. We cannot assume those records form exact consecutive game sequences. No other site's record should be counted as a new Stake observation.

## Fixed evaluation plan

- Predict multiplier ≥ 2.00 on every row in the second half of each series. Classify at probability ≥ 0.50. Keep each site separate, with five expanding training windows following [rolling-origin validation](https://otexts.com/fpptr/tscv.html).
- Compare a fixed rate, source-specific rate, smoothed three-outcome Markov model, regularized logistic regression, Extra Trees, histogram gradient boosting and a sequential blend. Use only prior observed multipliers. Compare both constant decisions. Track accuracy, pairwise wins and losses versus below 2×, balanced accuracy, AUC and [Brier loss](https://scikit-learn.org/stable/modules/calibration.html).
- Report all methods. Do not promote from this reused sample. For a genuinely new evaluation, freeze the existing XGBoost challenger and compare the first 10,000 eligible future Stake forecasts against below 2×. Use paired differences by round and require a positive lower 95% confidence bound on accuracy gain and lower Brier loss. Keep inconclusive results visible. At 50% accuracy, 10,000 independent calls give a rough ±1 percentage point precision for a single accuracy estimate. Paired precision depends on disagreement and dependence.

## Results and follow-up

Run `python -m src.evaluation.two_x` with the original archives to regenerate [the scores](two_x.json). Histogram boosting scored 224/425 on Stake. On the 209 calls where it disagreed with always below, it won 107 and lost 102. Its Brier loss was 0.25089 versus 0.24977 for the fixed forecast. It trailed the fixed forecast in accuracy on all five external archives. There is no basis here for replacing the live baseline.

The Models page reads the local ledger on entry or refresh. The follow-up requires a named Stake session, a round ID after 8050394, the recorded fingerprint of the original XGBoost files, and successful timing and outcome checks. Retraining with different files stops eligibility. Earlier sessions with higher IDs lack the fingerprint and are excluded. Interim results stay sealed. At completion the test resamples 1,000 consecutive ten-round blocks with replacement for 2,000 replicates and uses the central 95% of mean gains. This accounts for short runs within blocks, but longer dependence could make the interval too narrow. No result automatically replaces the live forecast.
