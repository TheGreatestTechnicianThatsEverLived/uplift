from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.config import Settings
from app.inference import load_model
from app.routes import router


WEB_DIR = Path(__file__).resolve().parent / "web"
EXAMPLE_FILE = WEB_DIR.parent.parent / "examples" / "forward.json"


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.settings = settings if settings is not None else Settings()
        app.state.model = load_model(app.state.settings.model_path)
        engine = create_engine(app.state.settings.sqlalchemy_url(), pool_pre_ping=True)
        app.state.session_factory = sessionmaker(bind=engine, expire_on_commit=False)
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(title="RetailHero Uplift API", lifespan=lifespan)
    app.include_router(router)
    app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="assets")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html", media_type="text/html")

    @app.get("/examples/forward.json", include_in_schema=False)
    def example() -> FileResponse:
        return FileResponse(EXAMPLE_FILE, media_type="application/json")

    return app
