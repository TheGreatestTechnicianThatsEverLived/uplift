from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Response
from sqlalchemy.orm import Session

from app import service
from app.auth import get_settings, issue_token, require_user
from app.config import Settings
from app.db import get_session
from app.inference import UpliftModel, get_model
from app.schemas import (
    MODEL_NAME,
    REFERENCE_DATE,
    ErrorResponse,
    ForwardBatch,
    ForwardRequest,
    LoginRequest,
    PredictionResponse,
    ServiceInfo,
    TokenResponse,
)


router = APIRouter()


@router.get("/info", tags=["Service"])
def info() -> ServiceInfo:
    return ServiceInfo(
        name="RetailHero Uplift API",
        description="Estimates the change in purchase probability from sending an SMS.",
        model=MODEL_NAME,
        reference_date=REFERENCE_DATE,
    )


@router.post("/token", tags=["Authentication"], responses={401: {"model": ErrorResponse}})
def login(credentials: LoginRequest, settings: Annotated[Settings, Depends(get_settings)]) -> TokenResponse:
    return issue_token(credentials, settings)


@router.post(
    "/forward",
    tags=["Predictions"],
    response_model=list[PredictionResponse] | PredictionResponse,
    status_code=201,
    description="Predict for a non-empty list of profiles in input order, or for a single profile.",
)
def forward(
    request: ForwardBatch | ForwardRequest,
    session: Annotated[Session, Depends(get_session)],
    model: Annotated[UpliftModel, Depends(get_model)],
):
    if isinstance(request, list):
        return service.make_predictions(session, model, request)
    return service.make_predictions(session, model, [request])[0]


@router.get("/history", tags=["Predictions"], response_model=list[PredictionResponse])
def history(
    session: Annotated[Session, Depends(get_session)],
    model: Annotated[str | None, Query(min_length=1, max_length=100)] = None,
    limit: Annotated[int, Query(gt=0, le=100)] = 20,
    offset: Annotated[int, Query(ge=0, le=2**63 - 1)] = 0,
):
    return service.list_predictions(session, model, limit, offset)


@router.delete(
    "/history/{prediction_id}",
    tags=["Predictions"],
    status_code=204,
    responses={401: {"model": ErrorResponse}, 404: {"model": ErrorResponse}},
)
def remove_prediction(
    prediction_id: Annotated[int, Path(gt=0, le=2**31 - 1)],
    session: Annotated[Session, Depends(get_session)],
    _user: Annotated[str, Depends(require_user)],
) -> Response:
    if not service.delete_prediction(session, prediction_id):
        raise HTTPException(status_code=404, detail="Prediction not found")
    return Response(status_code=204)
