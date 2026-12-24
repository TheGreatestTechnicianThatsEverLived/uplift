from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL


class DatabaseSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", hide_input_in_errors=True
    )

    database_url: str | None = None
    postgres_password: SecretStr | None = None

    @model_validator(mode="after")
    def check_database(self) -> Self:
        if self.database_url is None and not self.postgres_password:
            raise ValueError("Set DATABASE_URL or POSTGRES_PASSWORD")
        return self

    def sqlalchemy_url(self) -> str | URL:
        if self.database_url is not None:
            return self.database_url
        return URL.create(
            "postgresql+psycopg",
            username="uplift",
            password=self.postgres_password.get_secret_value(),
            host="db",
            database="uplift",
        )


class Settings(DatabaseSettings):
    model_path: Path = Path("artifacts/retailhero.joblib")
    api_username: str = Field(default="admin", min_length=1, max_length=128)
    api_password: SecretStr = Field(min_length=12, max_length=256)
    jwt_secret: SecretStr = Field(min_length=32)
    jwt_ttl_minutes: int = Field(default=30, gt=0)
