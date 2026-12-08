# Model card: California house price predictor

**Model:** `HistGradientBoostingRegressor` (500 iterations, lr 0.05) with one-hot `ocean_proximity`. Exported as `model.skops`.
**Data:** California Housing (Pace & Barry, 1997), 20,640 census block groups from the **1990** census, version with `ocean_proximity` from Géron's *Hands-On ML*. Target is the block group's median house value.
**Split:** random 80/20 (16,512 / 4,128), seed 42. 5-fold CV on train.

## Results (held-out test)

| Metric | Model | Baseline (predict train median) |
|---|---|---|
| MAE | $30,709 (CV $31,232 ± $826) | $87,404 |
| RMSE | $46,045 | |
| R² | 0.838 | |

## Limitations
- Prices are from 1990. This predicts a 1990 block-group median, not what a house sells for today.
- The census capped values at $500,001, so the model can never predict above that and is worst for expensive areas.
- Rows are areas, not individual houses. A random split lets neighbouring block groups appear in train and test, which flatters the score; a geographic split would be stricter.
