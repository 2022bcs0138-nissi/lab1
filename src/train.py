from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

def get_model(model_type, params=None):
    if params is None:
        params = {}

    if model_type == "linear":
        return LinearRegression(**params)

    if model_type == "ridge":
        return Ridge(**params)

    if model_type == "random_forest":
        return RandomForestRegressor(**params)

    raise ValueError("Unknown model type")
