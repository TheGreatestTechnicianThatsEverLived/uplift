from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from fastapi import Request
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from app.schemas import REFERENCE_DATE, ForwardRequest
from ml_checkpoint import feature_sets


@dataclass(frozen=True)
class UpliftModel:
    preprocessing: Pipeline
    sms_model: LogisticRegression
    control_model: LogisticRegression

    def predict(self, profiles: list[ForwardRequest]) -> list[tuple[float, float]]:
        features = request_features(profiles)
        matrix = self.preprocessing.transform(features.to_numpy(dtype=np.float64, na_value=np.nan))
        sms = self.sms_model.predict_proba(matrix)[:, 1]
        control = self.control_model.predict_proba(matrix)[:, 1]
        return list(zip(sms.tolist(), control.tolist(), strict=True))


def request_features(profiles: list[ForwardRequest]) -> pd.DataFrame:
    clients = pd.DataFrame([profile.model_dump(exclude={"purchases"}) for profile in profiles])
    histories = [profile.purchases for profile in profiles]
    purchases = pd.DataFrame([{
        "receipt_count": history.receipt_count if history else 0,
        "total_spend": history.total_spend if history else 0.0,
        "mean_receipt": history.total_spend / history.receipt_count if history else 0.0,
        "first_purchase": history.first_purchase if history else pd.NaT,
        "last_purchase": history.last_purchase if history else pd.NaT,
    } for history in histories])
    return feature_sets(clients, purchases, pd.Timestamp(REFERENCE_DATE))["profile_rfm"]


def fit_model(features: pd.DataFrame, treatment: np.ndarray, target: np.ndarray) -> UpliftModel:
    preprocessing = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    matrix = preprocessing.fit_transform(features.to_numpy(dtype=np.float64, na_value=np.nan))
    sms = treatment == 1
    control = treatment == 0
    sms_model = LogisticRegression(C=0.001, solver="lbfgs", max_iter=500).fit(matrix[sms], target[sms])
    control_model = LogisticRegression(C=0.001, solver="lbfgs", max_iter=500).fit(matrix[control], target[control])
    return UpliftModel(preprocessing, sms_model, control_model)


def load_model(path: Path) -> UpliftModel:
    if not path.is_file():
        raise FileNotFoundError(f"Model not found at {path}. Run python -m app.train first.")
    model = joblib.load(path)
    if not isinstance(model, UpliftModel):
        raise TypeError(f"Unexpected model artifact at {path}")
    return model


def get_model(request: Request) -> UpliftModel:
    return request.app.state.model
