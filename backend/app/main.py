"""FastAPI application entry point."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.api.routes import router
from backend.app.core.config import get_settings
from backend.app.core.logging import configure_logging
from backend.app.db.database import SessionLocal, init_db
from backend.app.schemas.prediction import ErrorResponse
from backend.app.services.prediction_service import PredictionService
from src.inference.predictor import EDUCATIONAL_DISCLAIMER


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize SQLite metadata DB and load SHA-256-verified model bundle on startup."""
    settings = get_settings()
    logger = configure_logging(settings.log_level)

    init_db()
    service = PredictionService(models_dir=settings.models_dir)
    with SessionLocal() as db:
        service.sync_metadata_to_db(db)

    app.state.prediction_service = service
    logger.info(
        "Loaded verified model bundle version=%s name=%s",
        service.engine.bundle.model_version,
        service.engine.bundle.model_name,
    )
    yield


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=(
            "Educational and ML research API for symptom-to-disease pattern exploration. "
            "Not a medical device or diagnostic service."
        ),
        debug=settings.debug,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.allowed_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Never echo raw health inputs back in error logs or responses
        err = ErrorResponse(
            code="validation_error",
            detail="Invalid request payload. Provide 1 to 30 symptom strings.",
            disclaimer=EDUCATIONAL_DISCLAIMER,
        )
        return JSONResponse(status_code=422, content=err.model_dump())

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        err = ErrorResponse(
            code="internal_error",
            detail="An unexpected server error occurred.",
            disclaimer=EDUCATIONAL_DISCLAIMER,
        )
        return JSONResponse(status_code=500, content=err.model_dump())

    app.include_router(router)
    return app


app = create_app()
