# Shop demand forecasting with stockouts

[![CI](https://github.com/mitra02ayan/payg-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/mitra02ayan/payg-demand-forecasting/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Data: synthetic](https://img.shields.io/badge/data-synthetic-lightgrey)

Weekly demand forecasts, calibrated prediction intervals and reorder levels for 200 shops of a fictional
pay-as-you-go solar retailer (1,200 shop × product series, 3 years). The hard part is that **stockouts hide demand**:
when a shelf runs empty, sales understate what customers wanted, and every model trained on sales learns to
forecast low. This project measures that problem, fixes most of it, and shows what the fix is worth in stock and
lost sales.

> **All data is synthetic.** A simulator generates demand, stock and stockouts and keeps the **true demand**, so
> every method is graded against what customers actually wanted, which real data never allows. Every number in this
> README and the docs is produced by code and checked by tests; CI rebuilds everything from scratch.

## Results

| | |
|---|---|
| Demand hidden by stockouts | **11.1%** of all demand never shows up in sales |
| Bias of an 8-week average of sales | **-12.2%** (the same average of true demand: -1.2%) |
| Best model | global gradient boosting with stockouts treated as censored: WAPE **67.6%** against a noise floor of 67.4% |
| Bias of the forecast | **-13.1%** (trained on sales) → **-7.8%** (censored training) → **-1.7%** (calibrated distribution) |
| Weeks inside the 80% prediction interval | **79.9%** |
| Lost sales at today's stock level | **11.4%** with the current restocking rule → **8.5%** with forecast-based reorder levels |
| Stock the current rule would need to match | **20%** more |

![Frontier](reports/decisions/frontier.png)

## The story, step by step

1. **[Exploration](docs/exploration.md):** stockouts hide 11.1% of demand, twice as much in promotion weeks; a
   forecast built on sales is 12.2% low; 63% of series are intermittent; the stockout flag raises many false alarms.
2. **[Backtest and baselines](docs/backtest.md):** 13 forecast dates over the last 52 weeks, scored against true
   demand, with a test that changing future data never changes a forecast. Every baseline under-forecasts, and WAPE
   alone picks the wrong winner because forecasting low lowers WAPE on intermittent data.
3. **[Models and stockout handling](docs/models.md):** one boosting model for all series beats every baseline.
   Dropping stockout weeks makes the bias worse (-32.0%); treating them as censored (EM with a Poisson model of
   demand above the shelf level) cuts it from -13.1% to -7.8%.
4. **[Prediction intervals](docs/intervals.md):** a negative binomial fitted with stockouts as censored observations
   is calibrated (79.9% inside the 80% interval) and lands on almost the same parameters as a fit on true demand.
   Fitted on sales instead, it would run out about 1.5 times as often as planned.
5. **[Reorder levels](docs/decisions.md):** replaying the test year week by week, forecast quantiles lose 8.5% of
   demand instead of 11.4% with the same stock on the shelves.

![Accuracy vs bias](reports/models/accuracy_vs_bias.png)

## Methods used

| Area | Methods |
|---|---|
| Simulation | Gamma-Poisson demand with seasonality, promotions, price elasticity, shop ramp-up; censoring by an order-up-to restocking rule |
| Forecasting | Seasonal naive, moving average, Croston (SBA), exponential smoothing, global gradient boosting (scikit-learn HistGradientBoosting, Poisson loss, 26 features) |
| Censored demand | EM correction of stockout weeks; censored negative binomial maximum likelihood |
| Evaluation | Rolling-origin backtest, WAPE, bias, MASE, pinball loss, randomized PIT calibration, shop-level bootstrap intervals |
| Decisions | Order-up-to policy at forecast quantiles, newsvendor service levels, simulation of the stock vs lost-sales frontier |

## Run it

```bash
git clone https://github.com/mitra02ayan/payg-demand-forecasting.git
cd payg-demand-forecasting
python3.12 -m venv .venv && source .venv/bin/activate
make install
make all     # simulate, explore, baselines, models, intervals, decisions (about 2-3 minutes)
make test    # every number in the docs checked against the analysis
make app     # Streamlit dashboard: forecasts, intervals and reorder levels by shop
```

## Repository layout

```
simulator/   synthetic shops, demand, stock and stockouts (true demand kept)
forecast/    backtest framework, baselines, features, models, intervals
analysis/    one script per step; each writes reports/<step>/ and a generated doc in docs/
app/         Streamlit dashboard
docs/        design, exploration, backtest, models, intervals, decisions
reports/     JSON results and charts
tests/       look-ahead checks, method unit tests, and tests that every quoted number matches the reports
```

## Limitations

- The simulator decides what is learnable. Real demand has shocks and patterns it does not.
- The censoring correction assumes Poisson demand above the shelf level; it closes about half of the bias, and the
  calibration step closes most of the rest.
- Shops that open during the test year are not covered; they need a cold-start rule.
- Costs are invented. The comparison at equal stock does not depend on them; the cost-optimal service levels do.

Companion projects: [payg-experimentation-platform](https://github.com/mitra02ayan/payg-experimentation-platform)
(A/B testing) · [payg-risk-platform](https://github.com/mitra02ayan/payg-risk-platform) (credit risk and collections)
· [payg-flexible-topups](https://github.com/mitra02ayan/payg-flexible-topups) (PM case study).

## License

MIT
