"""Train and evaluate one-step forecasts on historical energy measurements."""

from datetime import datetime
from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
SOURCE = "https://archive.ics.uci.edu/dataset/374/appliances-energy-prediction"
STEP = pd.Timedelta(minutes=10)
MEASUREMENTS = {
    "T1": "kitchen_temp",
    "RH_1": "kitchen_humidity",
    "T_out": "outdoor_temp",
    "RH_out": "outdoor_humidity",
    "lights": "lights_wh",
}
LAGS = ["current_wh", "previous_wh", "earlier_wh"]
FEATURES = [*MEASUREMENTS.values(), *LAGS, "time_sin", "time_cos", "weekend"]
MODEL_LABELS = {
    "ridge": "Ridge",
    "forest": "Random Forest",
    "boosting": "Gradient Boosting",
    "ensemble": "Ансамбль",
    "baseline": "Останній показ",
}
LEARNED_MODELS = ("ridge", "forest", "boosting")
PREDICTION_FIELDS = ["observed_at", *MEASUREMENTS.values(), *LAGS]


@dataclass(frozen=True)
class TrainingConfig:
    models: tuple[str, ...] = LEARNED_MODELS
    ridge_alpha: float = 10.0
    forest_trees: int = 120
    boosting_iterations: int = 200


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    observed_at: datetime
    kitchen_temp: float = Field(ge=0, le=50)
    kitchen_humidity: float = Field(ge=0, le=100)
    outdoor_temp: float = Field(ge=-50, le=60)
    outdoor_humidity: float = Field(ge=0, le=100)
    lights_wh: float = Field(ge=0, le=2000)
    current_wh: float = Field(ge=0, le=5000)
    previous_wh: float = Field(ge=0, le=5000)
    earlier_wh: float = Field(ge=0, le=5000)

    @model_validator(mode="after")
    def validate_time(self) -> Self:
        time = self.observed_at
        if time.tzinfo is not None or time.minute % 10 or time.second or time.microsecond:
            raise ValueError("Використай локальний час із кроком 10 хвилин, наприклад 18:20.")
        if not 2000 <= time.year <= 2100:
            raise ValueError("Рік має бути в межах 2000–2100.")
        return self


def feature_frame(measured: pd.DataFrame, target_times: pd.Series) -> pd.DataFrame:
    frame = measured.copy()
    phase = 2 * np.pi * (target_times.dt.hour * 60 + target_times.dt.minute) / 1440
    frame["time_sin"], frame["time_cos"] = np.sin(phase), np.cos(phase)
    frame["weekend"] = (target_times.dt.dayofweek >= 5).astype(int)
    return frame[FEATURES]


class Dataset:
    def __init__(self, path: Path = ROOT / "data" / "appliances.csv"):
        self.raw = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
        if not self.raw.date.diff().iloc[1:].eq(STEP).all():
            raise ValueError("Очікується безперервна послідовність із кроком 10 хвилин.")

        measurements = self.raw[list(MEASUREMENTS)].rename(columns=MEASUREMENTS)
        for lag, shift in zip(LAGS, range(3)):
            measurements[lag] = self.raw.Appliances.shift(shift)

        # At time t only measurements up to t are inputs. The target is t + 10 min.
        self.target_times = (self.raw.date + STEP).iloc[2:-1].reset_index(drop=True)
        self.x = feature_frame(measurements.iloc[2:-1].reset_index(drop=True), self.target_times)
        self.y = self.raw.Appliances.iloc[3:].reset_index(drop=True)
        self.split = int(len(self.x) * 0.8)

    def metadata(self) -> dict:
        return {
            "rows": len(self.raw),
            "features": len(FEATURES),
            "train_rows": self.split,
            "test_rows": len(self.x) - self.split,
            "start": self.raw.date.iloc[0].isoformat(),
            "end": self.raw.date.iloc[-1].isoformat(),
            "test_start": self.target_times.iloc[self.split].isoformat(),
            "min_wh": int(self.raw.Appliances.min()),
            "max_wh": int(self.raw.Appliances.max()),
            "source": SOURCE,
        }

    def scenario(self) -> dict:
        # An actual historical scenario chosen at the beginning of the test period.
        index = self.split
        data = self.x.iloc[index][[*MEASUREMENTS.values(), *LAGS]].to_dict()
        return {"observed_at": (self.target_times.iloc[index] - STEP).isoformat(timespec="minutes"), **data}

    def actuals(self, rows: int) -> pd.DataFrame:
        return pd.DataFrame({"timestamp": self.target_times, "actual": self.y}).tail(rows)


def scores(actual, predicted) -> dict:
    mae = mean_absolute_error(actual, predicted)
    return {
        "mae": float(mae),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def fit_models(dataset: Dataset, config: TrainingConfig = TrainingConfig()) -> dict:
    if not config.models or not set(config.models).issubset(LEARNED_MODELS):
        raise ValueError("Вибери щонайменше одну доступну модель.")
    candidates = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=config.ridge_alpha)),
        "forest": RandomForestRegressor(
            n_estimators=config.forest_trees, max_depth=13, min_samples_leaf=6,
            random_state=42, n_jobs=2,
        ),
        "boosting": HistGradientBoostingRegressor(
            max_iter=config.boosting_iterations, learning_rate=0.06, max_leaf_nodes=20, early_stopping=False,
            random_state=42,
        ),
    }
    models = {name: candidates[name] for name in config.models}
    train_x, test_x = dataset.x.iloc[:dataset.split], dataset.x.iloc[dataset.split:]
    train_y, test_y = dataset.y.iloc[:dataset.split], dataset.y.iloc[dataset.split:]
    with threadpool_limits(limits=2):
        for model in models.values():
            model.fit(train_x, train_y)
    predictions = predict_features(models, test_x, ensemble=len(models) > 1)
    comparison = [{"id": name, "label": MODEL_LABELS[name], **scores(test_y, values)}
                  for name, values in predictions.items()]
    comparison.sort(key=lambda item: item["mae"])
    best = next(item["id"] for item in comparison if item["id"] != "baseline")
    validation = dataset.actuals(len(test_x)).assign(**predictions)
    return {"models": models, "metrics": comparison, "best": best, "validation": validation}


def predict_features(models: dict, features: pd.DataFrame, *, ensemble: bool) -> dict:
    with threadpool_limits(limits=2):
        predictions = {
            name: np.maximum(model.predict(features), 0) for name, model in models.items()
        }
    if ensemble:
        predictions["ensemble"] = np.mean(list(predictions.values()), axis=0)
    predictions["baseline"] = features["current_wh"].to_numpy()
    return predictions


def forecast_scenarios(bundle: dict, scenarios: list[Scenario]) -> pd.DataFrame:
    data = pd.DataFrame([scenario.model_dump() for scenario in scenarios])
    targets = pd.to_datetime(data.pop("observed_at")) + STEP
    features = feature_frame(data, targets)
    predictions = predict_features(bundle["models"], features, ensemble="ensemble" in bundle["validation"])
    return pd.DataFrame({"timestamp": targets, **predictions})
