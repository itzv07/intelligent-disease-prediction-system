"""SQLAlchemy ORM models (application & model metadata only; zero patient data)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import DateTime, Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.db.database import Base


class ModelRunMetadata(Base):
    """Stores offline model artifact provenance and benchmark metrics."""

    __tablename__ = "model_run_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    dataset_fingerprint: Mapped[str] = mapped_column(String(128), nullable=False)
    trained_at_utc: Mapped[str] = mapped_column(String(64), nullable=False)
    n_classes: Mapped[int] = mapped_column(Integer, nullable=False)
    vocabulary_size: Mapped[int] = mapped_column(Integer, nullable=False)
    val_accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    val_macro_f1: Mapped[float] = mapped_column(Float, nullable=False)
    test_accuracy: Mapped[float] = mapped_column(Float, nullable=False)
    test_macro_f1: Mapped[float] = mapped_column(Float, nullable=False)
    recorded_at_utc: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
