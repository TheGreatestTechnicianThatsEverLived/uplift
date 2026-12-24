from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.db import Prediction
from app.inference import UpliftModel
from app.schemas import MODEL_NAME, ForwardRequest


def make_predictions(session: Session, model: UpliftModel, profiles: list[ForwardRequest]) -> list[Prediction]:
    records = [
        Prediction(model=MODEL_NAME, p_sms=p_sms, p_control=p_control, uplift=p_sms - p_control)
        for p_sms, p_control in model.predict(profiles)
    ]
    session.add_all(records)
    session.commit()
    return records


def list_predictions(session: Session, model: str | None, limit: int, offset: int) -> list[Prediction]:
    query = select(Prediction)
    if model is not None:
        query = query.where(Prediction.model == model)
    query = query.order_by(Prediction.id).limit(limit).offset(offset)
    return list(session.scalars(query))


def delete_prediction(session: Session, prediction_id: int) -> bool:
    statement = delete(Prediction).where(Prediction.id == prediction_id).returning(Prediction.id)
    if session.execute(statement).scalar_one_or_none() is None:
        return False
    session.commit()
    return True
