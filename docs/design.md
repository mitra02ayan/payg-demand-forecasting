# Design: shop-level demand forecasting and reorder levels

## 1. Problem

A fictional pay-as-you-go (PAYG) solar company sells lanterns, home systems, TVs and phones through about 200 shops across three countries. Each week, each shop is restocked from a regional warehouse.

- **Too little stock:** the shop runs out, the sale is lost, and the agent's commission with it.
- **Too much stock:** money sits on the shelf, and slow products age in the shop.

The question: **how much of each product should each shop hold next week?** That needs a forecast of demand, not just a single number but its spread, and a rule that turns the spread into a reorder level.

## 2. Why this is harder than it looks

| Problem | Why it matters | How the project handles it |
|---|---|---|
| **Stockouts hide demand** | When a shop runs out, recorded sales are lower than real demand. Training on sales teaches the model to forecast low, which causes more stockouts. | The simulator records both true demand and sales. Models are trained with stockout weeks flagged, and are scored against true demand. |
| **Many small, intermittent series** | About 1,200 shop × product series; many sell 0–3 units a week. | One global model across all series (gradient boosting), with intermittent-demand baselines (Croston-style) for comparison. |
| **Seasonality and events** | Harvest income, school terms, holidays and promotions move demand. | Calendar and promotion features; known future promotions are inputs. |
| **New shops** | No history to learn from. | Cold-start rules from similar shops; reported separately. |
| **Hierarchy** | Warehouses plan by region, shops by product; the numbers must add up. | Forecasts reconciled from shop to area, region and country. |
| **The forecast is not the decision** | Lost sales and excess stock cost different amounts per product. | Reorder levels from forecast quantiles (newsvendor rule), compared on cost. |

## 3. Data (synthetic)

A simulator generates 3 years of weekly data with a **known true demand** for every shop, product and week. The truth lets every method be graded exactly, which real data never allows.

- **Shops:** about 200 in 3 countries, each with a size, an urban or rural type and an opening date (some open during the period).
- **Products:** 6, from fast-moving lanterns to slow-moving TVs, each with a price, a margin and a holding cost.
- **Demand drivers:** shop size, product, trend, yearly seasonality, harvest months, school-fee months, holidays, promotions and price changes, with random noise.
- **Stock:** each shop is restocked weekly by a simple, imperfect rule, so stockouts happen at realistic rates.
- **Recorded:** sales = the smaller of demand and stock on hand, plus a stockout flag.

## 4. Methods

1. **Baselines:** last week, seasonal naive, moving average, Croston-style for intermittent series.
2. **Statistical:** exponential smoothing per series.
3. **Machine learning:** one global gradient-boosting model (scikit-learn, LightGBM-style histogram trees, Poisson loss) across all series, with lag, rolling, calendar, promotion and shop features.
4. **Stockout handling:** compare training on raw sales against excluding or correcting stockout weeks.
5. **Probabilistic forecasts:** quantile models, with prediction intervals checked for coverage.
6. **Reconciliation:** forecasts that add up from shop to country.
7. **Decision layer:** reorder levels from the forecast quantile set by each product's cost of a lost sale against the cost of holding stock, compared on lost sales, excess stock and total cost against the current rule.

## 5. Evaluation

- **Rolling-origin backtest:** train up to week t, forecast the next 1–4 weeks, move forward, repeat. Never shuffle time.
- **Accuracy:** WAPE and MASE, plus bias (do we forecast too low on average?).
- **Intervals:** coverage of the 80% and 95% intervals, and pinball loss.
- **Business:** units of lost sales, units of excess stock and total cost of each reorder policy.
- **Breakdowns:** by product, by fast or slow series, by shop age, and in stockout weeks.

## 6. Honesty rules

- Synthetic data only; no real company data, code or business rules.
- Every number in the docs and README is produced by code and checked by tests.
- Results are reported as they come out, including methods that lose.

## 7. Build plan

1. Repo scaffold and this design doc.
2. Simulator with true demand, stockouts and data tests.
3. Data exploration: intermittency, seasonality and how much demand stockouts hide.
4. Backtesting framework and baselines.
5. Statistical and gradient-boosting models; stockout handling.
6. Probabilistic forecasts, interval coverage and reconciliation.
7. Decision layer: reorder levels and cost comparison.
8. Streamlit dashboard, README and CI.

## 8. Success criteria

- The best model beats seasonal naive on WAPE in the backtest, by a margin reported with its uncertainty.
- 80% intervals cover true demand within a few points of 80%.
- Stockout-aware training reduces under-forecasting compared with training on raw sales.
- The reorder policy lowers total cost against the current rule, with the trade-off between lost sales and excess stock shown.
