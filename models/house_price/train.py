"""California house prices (1990 census block groups): gradient-boosted trees."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from common.tabular import fetch, run

# Pace & Barry (1997) California housing, with the ocean_proximity column added by Géron.
path = fetch(
    "https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv",
    "housing.csv",
    "8a3727f4cf54ac1a327f69b1d5b4db54c5834ea81c6e4efc0d163300022a685e",
)
df = pd.read_csv(path)
X, y = df.drop(columns="median_house_value"), df.median_house_value

pre = ColumnTransformer(
    [("ocean", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["ocean_proximity"])],
    remainder="passthrough",
)
# HGB handles the missing total_bedrooms values natively.
model = make_pipeline(pre, HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, random_state=42))

run("house_price", X, y, model, "regression",
    notes="1990 prices, target capped at $500,001 by the census. Not usable for real valuations today.")
