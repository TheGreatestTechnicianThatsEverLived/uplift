from datetime import datetime, timedelta, timezone

import joblib
import jwt
import numpy as np
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.auth import ALGORITHM, ISSUER
from app.config import Settings
from app.db import Prediction
from app.inference import fit_model, request_features
from app.main import create_app
from app.schemas import MODEL_NAME, ForwardRequest


PROFILE = {
    "age": 31,
    "gender": "F",
    "first_issue_date": "2018-01-03T08:30:00",
    "first_redeem_date": "2018-03-01T12:00:00",
    "purchases": {
        "first_purchase": "2018-11-25T10:00:00",
        "last_purchase": "2019-03-01T10:00:00",
        "receipt_count": 8,
        "total_spend": 500.0,
    },
}
USERNAME = "test-user"
PASSWORD = "fixtures-only-password"
SECRET = "fixtures-only-secret-at-least-32-bytes"


@pytest.fixture(scope="session")
def model_file(tmp_path_factory):
    features = request_features([ForwardRequest.model_validate(PROFILE)])
    # Identical feature vectors keep the prediction equal to each arm's observed rate.
    samples = pd.concat([features] * 8, ignore_index=True)
    treatment = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    target = np.array([1, 1, 1, 0, 1, 0, 0, 0])
    model_path = tmp_path_factory.mktemp("model") / "fixture.joblib"
    joblib.dump(fit_model(samples, treatment, target), model_path)
    return model_path


@pytest.fixture
def settings(tmp_path, model_file, monkeypatch):
    database_url = f"sqlite:///{(tmp_path / 'history.sqlite3').as_posix()}"
    monkeypatch.setenv("DATABASE_URL", database_url)
    monkeypatch.setenv("API_USERNAME", USERNAME)
    monkeypatch.setenv("API_PASSWORD", PASSWORD)
    monkeypatch.setenv("JWT_SECRET", SECRET)
    monkeypatch.setenv("JWT_TTL_MINUTES", "30")
    command.upgrade(Config("alembic.ini"), "head")
    return Settings(_env_file=None, model_path=model_file)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_info(client):
    response = client.get("/info")
    assert response.status_code == 200
    assert response.json()["name"] == "RetailHero Uplift API"
    assert "purchase probability" in response.json()["description"]
    assert response.json()["model"] == MODEL_NAME


def test_frontend_serves_page_assets_and_example(client):
    index = client.get("/")
    assert index.status_code == 200
    assert index.headers["content-type"].startswith("text/html")
    for path in ("/assets/uplift.css", "/assets/uplift.js"):
        assert path in index.text
        assert client.get(path).status_code == 200

    example = client.get("/examples/forward.json")
    assert example.status_code == 200
    assert ForwardRequest.model_validate(example.json()).purchases is not None


def test_forward(client):
    response = client.post("/forward", json=PROFILE)
    assert response.status_code == 201
    prediction = response.json()
    assert prediction["id"] > 0
    assert prediction["model"] == MODEL_NAME
    assert prediction["p_sms"] == pytest.approx(0.75, abs=1e-4)
    assert prediction["p_control"] == pytest.approx(0.25, abs=1e-4)
    assert prediction["uplift"] == pytest.approx(prediction["p_sms"] - prediction["p_control"])
    assert client.get("/history").json() == [prediction]


def test_forward_accepts_missing_history_and_profile(client):
    assert client.post("/forward", json={}).status_code == 201


def test_forward_accepts_batch_and_saves_predictions(client):
    response = client.post("/forward", json=[PROFILE, {}])
    assert response.status_code == 201
    first, second = response.json()
    assert first["id"] < second["id"]
    assert first["p_sms"] == pytest.approx(0.75, abs=1e-4)
    assert second["p_control"] == pytest.approx(0.25, abs=1e-4)
    assert client.get("/history").json() == [first, second]


@pytest.mark.parametrize("body", [
    {"age": 500},
    {"gender": "other"},
    {"purchases": {**PROFILE["purchases"], "receipt_count": 0}},
    {"purchases": {**PROFILE["purchases"], "last_purchase": "2019-03-20T08:00:00"}},
    [],
    [PROFILE, {"age": 500}],
])
def test_invalid_forward_returns_422(client, body):
    assert client.post("/forward", json=body).status_code == 422
    assert client.get("/history").json() == []


def test_history_filters_before_pagination(client):
    expected_ids = []
    for _ in range(4):
        response = client.post("/forward", json=PROFILE)
        assert response.status_code == 201
        expected_ids.append(response.json()["id"])
        with client.app.state.session_factory() as session:
            session.add(Prediction(model="other-model", p_sms=0.5, p_control=0.5, uplift=0.0))
            session.commit()

    ids_by_page = []
    for offset in (0, 2):
        response = client.get("/history", params={"model": MODEL_NAME, "limit": 2, "offset": offset})
        assert response.status_code == 200
        assert len(response.json()) == 2
        ids_by_page.extend(row["id"] for row in response.json())
    assert ids_by_page == expected_ids
    assert client.get("/history", params={"model": "missing"}).json() == []


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": -1}, {"offset": -1}])
def test_invalid_pagination_returns_422(client, params):
    assert client.get("/history", params=params).status_code == 422


def test_wrong_login_returns_401(client):
    response = client.post("/token", json={"username": USERNAME, "password": "wrong"})
    assert response.status_code == 401


def test_delete_requires_valid_token_and_persists_after_restart(settings):
    with TestClient(create_app(settings)) as client:
        prediction = client.post("/forward", json=PROFILE).json()
        survivor = client.post("/forward", json=PROFILE).json()

    with TestClient(create_app(settings)) as client:
        assert client.get("/history").json() == [prediction, survivor]
        endpoint = f"/history/{prediction['id']}"
        login = client.post("/token", json={"username": USERNAME, "password": PASSWORD})
        assert login.status_code == 200
        token = login.json()["access_token"]
        claims = jwt.decode(token, SECRET, algorithms=[ALGORITHM], issuer=ISSUER)
        assert claims["sub"] == USERNAME
        assert claims["exp"] - claims["iat"] == login.json()["expires_in"] == 1800

        expired_at = datetime.now(timezone.utc) - timedelta(minutes=1)
        expired = jwt.encode(
            {"sub": USERNAME, "iss": ISSUER, "iat": expired_at - timedelta(minutes=30), "exp": expired_at},
            SECRET,
            algorithm=ALGORITHM,
        )
        bad_signature = jwt.encode(claims, "different-fixtures-only-secret-value", algorithm=ALGORITHM)
        for headers in ({}, {"Authorization": "Bearer invalid"},
                        {"Authorization": f"Bearer {expired}"}, {"Authorization": f"Bearer {bad_signature}"}):
            response = client.delete(endpoint, headers=headers)
            assert response.status_code == 401
            assert response.headers["WWW-Authenticate"] == "Bearer"
            assert client.get("/history").json() == [prediction, survivor]

        auth = {"Authorization": f"Bearer {token}"}
        response = client.delete(endpoint, headers=auth)
        assert response.status_code == 204
        assert response.content == b""
        assert client.delete(endpoint, headers=auth).status_code == 404

    with TestClient(create_app(settings)) as client:
        assert client.get("/history").json() == [survivor]
