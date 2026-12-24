from datetime import datetime, timezone
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime, SecretStr, field_validator, model_validator


REFERENCE_DATE = datetime(2019, 3, 19)
EARLIEST_DATE = datetime(1900, 1, 1)
MODEL_NAME = "retailhero-logit-rfm-v1"


class PurchaseHistory(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    first_purchase: NaiveDatetime = Field(ge=EARLIEST_DATE)
    last_purchase: NaiveDatetime = Field(lt=REFERENCE_DATE)
    receipt_count: int = Field(gt=0, le=2**31 - 1)
    total_spend: float

    @model_validator(mode="after")
    def validate_period(self) -> Self:
        if self.first_purchase > self.last_purchase:
            raise ValueError("The first purchase must precede or equal the last purchase")
        return self


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    age: int | None = Field(default=None, ge=10, le=90)
    gender: Literal["M", "F", "U"] = "U"
    first_issue_date: NaiveDatetime | None = None
    first_redeem_date: NaiveDatetime | None = None
    purchases: PurchaseHistory | None = Field(default=None, description="Aggregates over unique receipts")


ForwardBatch = Annotated[list[ForwardRequest], Field(min_length=1)]


class PredictionResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    model: str
    p_sms: float = Field(ge=0, le=1)
    p_control: float = Field(ge=0, le=1)
    uplift: float = Field(ge=-1, le=1, description="p_sms minus p_control")
    created_at: datetime

    @field_validator("created_at")
    @classmethod
    def use_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)


class ServiceInfo(BaseModel):
    name: str
    description: str
    model: str
    reference_date: datetime


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    username: str = Field(min_length=1, max_length=128)
    password: SecretStr = Field(min_length=1, max_length=256)


class TokenResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_in: int


class ErrorResponse(BaseModel):
    detail: str
